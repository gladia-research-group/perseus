//! Batched NTT over ciphertext rows (seam `Ntt<W, M>`: the 4-step register-pass kernel, one launch per row
//! chunk of 128 rows inside the launcher). Rows are addressed by tables `(roff, rprime)` in device memory (limb
//! offset in units of N from the buffer base, prime id), built at setup: `RowTables` for the spans every op needs,
//! `RowList` for anything else (key-switching digit sets). Optional: an out-of-place first pass (`Src`) and a forward
//! epilogue stored in place of the transform (`Epi`: the ModDown and rescale last steps).
use crate::bconv::BconvPlan;
use crate::context::{Context, DevStrategy, DevWord};
use crate::error::{shape, Result};
use crate::poly::{CtBuf, Layout};
use pc_cuda::{launch_result, Arena, Compute, ConstBuf, DBuf, Lane, Stream};
use pc_kernels::{ntt_epi, ConvNttArgs, NttArgs, PolyRef, RescaleArgs, NTT_EOUTS, NTT_HALVES};
use std::sync::OnceLock;
use std::ffi::c_void;

/// Rows per launch chunk (both passes of a chunk run back to back, so the intermediate stays in L2).
pub const NTT_CHUNK: i32 = 128;

/// The live rows of every ciphertext in a span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Span {
    /// Q rows `0..=top`.
    Q { top: usize },
    /// Q rows `0..=top` and every special row.
    QP { top: usize },
    /// Special rows only.
    P,
}

/// Which polynomials of each ciphertext.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parts {
    Both,
    C0,
    C1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dir {
    Forward,
    Inverse,
}

/// Row tables for every `Span` of up to `k_max` ciphertexts of one layout. Per span two sections: `[part][c <
/// k_max][live row]` (the rows of one part of the first `k` ciphertexts are a contiguous prefix of that part's half)
/// and `[c < k_max][part][live row]` (both parts of the first `k` ciphertexts are a prefix: one launch for any k).
pub struct RowTables<'a> {
    roff: ConstBuf<'a, u32>,
    rprime: ConstBuf<'a, i32>,
    /// `rprime` on the host
    host: Vec<i32>,
    /// (start entry, live rows per ciphertext) by span key (`Q{top}` -> top, `QP{top}` -> nq + top, `P` -> 2 nq)
    index: Vec<(usize, usize)>,
    lay: Layout,
    k_max: usize,
}

impl<'a> RowTables<'a> {
    fn spans(lay: &Layout) -> impl Iterator<Item = Span> + '_ {
        (0..lay.nq).map(|top| Span::Q { top }).chain((0..lay.nq).map(|top| Span::QP { top })).chain([Span::P])
    }
    fn ids(lay: &Layout, span: Span) -> Vec<usize> {
        match span {
            Span::Q { top } => (0..=top).collect(),
            Span::QP { top } => (0..=top).chain(lay.nq..lay.rows()).collect(),
            Span::P => (lay.nq..lay.rows()).collect(),
        }
    }
    fn key(&self, span: Span) -> Result<usize> {
        let nq = self.lay.nq;
        match span {
            Span::Q { top } | Span::QP { top } if top >= nq => Err(shape("ntt span", format!("top {top} >= |Q| = {nq}"))),
            Span::Q { top } => Ok(top),
            Span::QP { top } => Ok(nq + top),
            Span::P => Ok(2 * nq),
        }
    }
    /// Table entries for `lay` and `k_max` (MemPlan).
    pub fn entries(lay: &Layout, k_max: usize) -> usize {
        Self::spans(lay).map(|s| 4 * k_max * Self::ids(lay, s).len()).sum()
    }
    pub fn new<S: Lane>(arena: &'a Arena, s: &Stream<S>, lay: Layout, k_max: usize) -> Result<Self> {
        let (mut roff, mut rprime, mut index) = (Vec::new(), Vec::new(), Vec::new());
        let rows = lay.rows();
        for span in Self::spans(&lay) {
            let ids = Self::ids(&lay, span);
            index.push((roff.len(), ids.len()));
            for part in 0..2 {
                for c in 0..k_max {
                    for &id in &ids {
                        roff.push(((c * 2 + part) * rows + id) as u32);
                        rprime.push(id as i32);
                    }
                }
            }
            for c in 0..k_max {
                for part in 0..2 {
                    for &id in &ids {
                        roff.push(((c * 2 + part) * rows + id) as u32);
                        rprime.push(id as i32);
                    }
                }
            }
        }
        Ok(RowTables {
            roff: ConstBuf::new(arena, "ctx.rows.roff", s, &roff)?,
            rprime: ConstBuf::new(arena, "ctx.rows.rprime", s, &rprime)?,
            host: rprime,
            index,
            lay,
            k_max,
        })
    }
    /// The launches `(first entry, rows)` covering `parts` of the first `k` ciphertexts over `span`.
    pub fn launches(&self, span: Span, parts: Parts, k: usize) -> Result<Vec<(usize, usize)>> {
        if k == 0 || k > self.k_max {
            return Err(shape("ntt k", format!("{k} ciphertexts, row tables cover 1..={} (MemCfg::k_max)", self.k_max)));
        }
        let (start, live) = self.index[self.key(span)?];
        let sec = self.k_max * live;
        Ok(match parts {
            Parts::Both if k == self.k_max => vec![(start, 2 * sec)],
            // one launch (the by-ciphertext section) instead of one per part
            Parts::Both => vec![(start + 2 * sec, 2 * k * live)],
            Parts::C0 => vec![(start, k * live)],
            Parts::C1 => vec![(start + sec, k * live)],
        })
    }
}

/// The prime ids of a launch's rows: the device table and whether the second half of the rows repeats the first's
/// (`NTT_HALVES`; false where nobody looked).
#[derive(Clone, Copy)]
pub(crate) struct Primes {
    ptr: *const i32,
    halves: bool,
}

/// PC_TUNE_NTT_PAIR (kernels/ntt_pair.cuh): row passes that take the two polynomials of a ciphertext together; default off,
/// the tables are not looked at then.
fn halves(ids: &[i32]) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var("PC_TUNE_NTT_PAIR").ok().and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(0) > 0);
    on && ids.len() % 2 == 0 && ids[..ids.len() / 2] == ids[ids.len() / 2..]
}

impl RowTables<'_> {
    fn primes(&self, start: usize, n: usize) -> Result<Primes> {
        Ok(Primes { ptr: self.rprime.dptr_at(start)?, halves: self.host.get(start..start + n).is_some_and(halves) })
    }
    /// The rows of both parts of the first `k` ciphertexts over `span`, ciphertext by ciphertext and part by part: (first
    /// entry, rows).
    pub(crate) fn by_ct(&self, span: Span, k: usize) -> Result<(usize, usize)> {
        if k == 0 || k > self.k_max {
            return Err(shape("ntt k", format!("{k} ciphertexts, row tables cover 1..={} (MemCfg::k_max)", self.k_max)));
        }
        let (start, live) = self.index[self.key(span)?];
        Ok((start + 2 * self.k_max * live, 2 * k * live))
    }
    /// `n` entries from `e` on.
    pub(crate) fn rows_at(&self, e: usize, n: usize) -> Result<Rows> {
        Ok((self.roff.dptr_at(e)?, self.primes(e, n)?, n))
    }
}

/// An arbitrary row list `(limb offset in units of N, prime id)` for buffers other than the canonical ciphertext
/// layout (built at setup by its owner).
pub struct RowList<'a> {
    pub roff: ConstBuf<'a, u32>,
    pub rprime: ConstBuf<'a, i32>,
    /// `rprime` on the host
    host: Vec<i32>,
    /// Largest limb offset + 1 (bounds check against the buffer).
    pub span_limbs: usize,
}

impl<'a> RowList<'a> {
    pub fn new<S: Lane>(arena: &'a Arena, s: &Stream<S>, rows: &[(u32, i32)]) -> Result<Self> {
        let roff: Vec<u32> = rows.iter().map(|r| r.0).collect();
        let rprime: Vec<i32> = rows.iter().map(|r| r.1).collect();
        let span_limbs = roff.iter().map(|&o| o as usize + 1).max().unwrap_or(0);
        Ok(RowList {
            roff: ConstBuf::new(arena, "rowlist.roff", s, &roff)?,
            rprime: ConstBuf::new(arena, "rowlist.rprime", s, &rprime)?,
            host: rprime,
            span_limbs,
        })
    }
    pub fn len(&self) -> usize {
        self.roff.len()
    }
    pub fn is_empty(&self) -> bool {
        self.roff.is_empty()
    }
    /// The first `n` entries as a launch's rows.
    pub(crate) fn first(&self, n: usize) -> Rows {
        (self.roff.dptr(), self.primes(n), n)
    }
    fn primes(&self, n: usize) -> Primes {
        Primes { ptr: self.rprime.dptr(), halves: self.host.get(..n).is_some_and(halves) }
    }
}

/// The first pass reads row i at `base + soff[i] N` of another buffer (the transform lands in the row list's buffer):
/// the sum mod p of `n` such rows `stride` words apart.
#[derive(Clone, Copy, Debug)]
pub struct Src {
    pub base: *const c_void,
    pub soff: *const u32,
    pub n: usize,
    pub stride: usize,
}

/// What the forward transform stores instead of v (rows at the row list's offsets from `out` / `x`; scalars by prime
/// id with Shoup companions).
#[derive(Clone, Copy, Debug)]
pub enum Epi {
    /// out = (x - v) s
    SubMul { out: *mut c_void, x: *const c_void, s: *const c_void, ss: *const c_void },
    /// out = d + (x - v) s (d at out's offsets; null: out itself)
    SubMulAcc { out: *mut c_void, x: *const c_void, s: *const c_void, ss: *const c_void, d: *const c_void },
    /// out = x s + v
    MulAdd { out: *mut c_void, x: *const c_void, s: *const c_void, ss: *const c_void },
    /// out = d + (x_0 + .. + x_(n-1) - v) s, the x_j `stride` words apart (d as in SubMulAcc)
    SubMulAccSum { out: *mut c_void, x: *const c_void, n: usize, stride: usize, s: *const c_void, ss: *const c_void, d: *const c_void },
    /// `MulAdd` with an output and an x per ciphertext, `rows` rows of the launch each: `at[c]`, `at[NTT_EOUTS / 2 + c]`, each
    /// biased by its rows' place in the transform's buffer
    MulAddEach { at: [*mut c_void; NTT_EOUTS], rows: usize, s: *const c_void, ss: *const c_void },
    /// out = (x_0 + .. + x_(n-1) - v) s, the x_j `stride` words apart
    SubMulSum { out: *mut c_void, x: *const c_void, n: usize, stride: usize, s: *const c_void, ss: *const c_void },
    /// out = f (out w + (x - v) s) + k: w and k per prime id (null: 1 and 0), f = 2 when `dbl`, k on the launch's first `nk`
    /// rows (`ntt_epi::LIN`; u32 words)
    Lin { out: *mut c_void, x: *const c_void, s: *const c_void, ss: *const c_void, w: *const c_void, ws: *const c_void, dbl: bool, k: *const c_void, nk: usize },
}

impl Epi {
    /// (mode, out, x, x rows summed, their stride, s, ss, d)
    #[allow(clippy::type_complexity)]
    fn args(self) -> (i32, *mut c_void, *const c_void, usize, usize, *const c_void, *const c_void, *const c_void) {
        let nul = std::ptr::null();
        match self {
            Epi::SubMul { out, x, s, ss } => (ntt_epi::SUB_MUL, out, x, 1, 0, s, ss, nul),
            Epi::SubMulAcc { out, x, s, ss, d } => (ntt_epi::SUB_MUL_ACC, out, x, 1, 0, s, ss, d),
            Epi::MulAdd { out, x, s, ss } => (ntt_epi::MUL_ADD, out, x, 1, 0, s, ss, nul),
            Epi::Lin { out, x, s, ss, dbl, nk, .. } => (ntt_epi::LIN, out, x, 1 + dbl as usize, nk, s, ss, nul),
            Epi::MulAddEach { s, ss, .. } => (ntt_epi::MUL_ADD_EACH, std::ptr::null_mut(), nul, 1, 0, s, ss, nul),
            Epi::SubMulAccSum { out, x, n, stride, s, ss, d } => (ntt_epi::SUB_MUL_ACC, out, x, n, stride, s, ss, d),
            Epi::SubMulSum { out, x, n, stride, s, ss } => (ntt_epi::SUB_MUL, out, x, n, stride, s, ss, nul),
        }
    }
}

fn launch<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    dir: Dir,
    base: *mut c_void,
    roff: *const u32,
    rprime: Primes,
    nrows: usize,
) -> Result<()> {
    launch_ex(ctx, s, dir, base, roff, rprime, nrows, None, None)
}

#[allow(clippy::too_many_arguments)]
fn launch_ex<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    dir: Dir,
    base: *mut c_void,
    roff: *const u32,
    rprime: Primes,
    nrows: usize,
    src: Option<Src>,
    epi: Option<Epi>,
) -> Result<()> {
    if nrows == 0 {
        return Ok(());
    }
    if epi.is_some() && dir == Dir::Inverse {
        return Err(shape("ntt epilogue", "the epilogues are forward-only"));
    }
    let a = args_ex(ctx, base, roff, rprime, nrows, src, epi);
    let (f, name) = match dir {
        Dir::Forward => (ctx.table.ntt_fwd, "ntt_fwd"),
        Dir::Inverse => (ctx.table.ntt_inv, "ntt_inv"),
    };
    // SAFETY: the tables are context constants of this chain; the row tables address rows inside `base`'s buffer
    // (checked by the callers); `base` is exclusively borrowed by the caller for the launch's duration on `s`.
    launch_result(name, unsafe { f(&a, s.raw()) })?;
    Ok(())
}

/// The launch arguments of a transform of `nrows` rows (both directions; the epilogue is forward-only).
#[allow(clippy::too_many_arguments)]
fn args_ex<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    base: *mut c_void,
    roff: *const u32,
    rprime: Primes,
    nrows: usize,
    src: Option<Src>,
    epi: Option<Epi>,
) -> NttArgs {
    let (mode, eout, ex, xn, xs, es, ess, ed) =
        epi.map(Epi::args).unwrap_or((0, std::ptr::null_mut(), std::ptr::null(), 1, 0, std::ptr::null(), std::ptr::null(), std::ptr::null()));
    NttArgs {
        base,
        roff,
        rprime: rprime.ptr,
        fw: ctx.ntt.fw.vptr(),
        fws: ctx.ntt.fws.vptr(),
        iw: ctx.ntt.iw.vptr(),
        iws: ctx.ntt.iws.vptr(),
        ninv: ctx.ntt.ninv.vptr(),
        ninvs: ctx.ntt.ninvs.vptr(),
        pr: ctx.pr(),
        nrows: nrows as i32,
        chunk: NTT_CHUNK,
        src: src.map(|x| x.base).unwrap_or(std::ptr::null()),
        soff: src.map(|x| x.soff).unwrap_or(std::ptr::null()),
        eout,
        ex,
        es,
        ess,
        epi: mode,
        snum: src.map(|x| x.n.max(1)).unwrap_or(1) as i32,
        sstride: src.map(|x| x.stride).unwrap_or(0) as u64,
        xnum: xn.max(1) as i32,
        lazy: if rprime.halves && ctx.ntt.lazy == 2 { ctx.ntt.lazy | NTT_HALVES } else { ctx.ntt.lazy },
        xstride: xs as u64,
        ed,
        eouts: match epi {
            Some(Epi::MulAddEach { at, .. }) => at,
            Some(Epi::Lin { w, ws, k, .. }) => {
                let mut e = [std::ptr::null_mut(); NTT_EOUTS];
                (e[0], e[1], e[2]) = (w as *mut c_void, ws as *mut c_void, k as *mut c_void);
                e
            }
            _ => [std::ptr::null_mut(); NTT_EOUTS],
        },
        erows: match epi {
            Some(Epi::MulAddEach { rows, .. }) => rows as i32,
            _ => 0,
        },
        erow0: 0,
    }
}

/// The forward transform of both parts of ciphertexts `[c0, c0 + outs.len())` of `ct` over Q rows `0..=top` in one launch,
/// ciphertext c0 + j stored as `outs[j]` = (x - v) s: `x` = ciphertext c0's place in a buffer of the same layout, `outs`
/// one ciphertext of the layout each, anywhere (at most `NTT_EOUTS`). The words of `forward_k_at` one by one with
/// `Epi::SubMul`.
#[allow(clippy::too_many_arguments)]
pub fn forward_each<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    ct: &mut CtBuf<'_, Compute, W>,
    c0: usize,
    top: usize,
    outs: &[*mut c_void],
    x: *const c_void,
    sc: (*const c_void, *const c_void),
) -> Result<()> {
    let k = outs.len();
    if ct.lay != ctx.lay || c0 + k > ct.k || k == 0 || k > NTT_EOUTS {
        return Err(shape("ntt forward_each", format!("cts [{c0}, {}) of {}, at most {NTT_EOUTS} outputs, buffer layout {:?}, context {:?}", c0 + k, ct.k, ct.lay, ctx.lay)));
    }
    let cw = ct.lay.ct_words();
    let base = (ct.buf.vptr_mut() as *mut W).wrapping_add(c0 * cw) as *mut c_void;
    let (start, n) = ctx.rows.by_ct(Span::Q { top }, k)?;
    let (roff, _, n) = ctx.rows.rows_at(start, n)?;
    let rprime = ctx.rows.primes(start, n)?;
    let mut a = args_ex(ctx, base, roff, rprime, n, None, Some(Epi::SubMul { out: outs[0], x, s: sc.0, ss: sc.1 }));
    // the kernel adds a row's offset in `ct`, ciphertext j's rows start j ciphertexts in
    for (j, &o) in outs.iter().enumerate() {
        a.eouts[j] = (o as *mut W).wrapping_sub(j * cw) as *mut c_void;
    }
    a.erows = (n / k) as i32;
    // SAFETY: as `launch_ex`; the caller's outputs are distinct ciphertexts of the layout it borrows exclusively
    launch_result("ntt_fwd", unsafe { (ctx.table.ntt_fwd)(&a, s.raw()) })?;
    Ok(())
}

/// The forward arguments of entries `[0, nrows)` of `list` over `buf` with `epi`, for a pipeline that runs the
/// transform itself (`rescale_fwd`).
pub fn forward_args<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    buf: &mut DBuf<'_, Compute, W>,
    list: &RowList<'_>,
    nrows: usize,
    epi: Option<Epi>,
) -> Result<NttArgs> {
    if nrows > list.len() || list.span_limbs * ctx.lay.n > buf.len() {
        return Err(shape("ntt rows", format!("{nrows} of {} rows; list spans {} limbs, buffer holds {}", list.len(), list.span_limbs, buf.len() / ctx.lay.n)));
    }
    Ok(args_ex(ctx, buf.vptr_mut(), list.roff.dptr(), list.primes(nrows), nrows, None, epi))
}

/// What a one-launch path (`conv_ntt`) computes between its transforms.
pub(crate) enum Mid<'a> {
    /// The first jobs of a conversion plan whose jobs all have this path's (sources, targets), prescaled.
    Conv(&'a BconvPlan<'a>),
    /// The same with jobs of different shapes: the largest (sources, targets).
    Uneven(&'a BconvPlan<'a>, usize, usize),
    /// A rescale's correction (`RescaleArgs::ndrop` sources).
    Rescale(RescaleArgs),
}

/// Whether a conversion (`rescale`: a rescale) of `jobs` jobs, `ns` sources to `nt` targets each, may run in one launch with
/// its transforms (PC_TUNE_CNTT, PC_TUNE_RS1), or its column passes in one with it (PC_TUNE_SLAB, PC_TUNE_SLAB_RS; the forward one alone: PC_TUNE_CCOLS): the most
/// target rows of such a launch; default 0 = never. `conv_ntt` still decides.
pub(crate) fn one_launch<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, rescale: bool, jobs: usize, ns: usize, nt: usize) -> bool {
    let v = launch_rows();
    lazy_u32(ctx) && ns > 0 && jobs * nt > 0 && ((ns <= 9 && jobs * nt <= v[rescale as usize]) || slab_takes(rescale, ns, jobs * nt))
}

/// `one_launch` for jobs of different shapes, at most `ns` sources, `rows` targets together: PC_TUNE_SLAB and PC_TUNE_CCOLS alone take them.
pub(crate) fn one_launch_uneven<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, ns: usize, rows: usize) -> bool {
    lazy_u32(ctx) && ns > 0 && rows > 0 && slab_takes(false, ns, rows)
}

pub(crate) fn lazy_u32<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>) -> bool {
    std::mem::size_of::<W>() == 4 && ctx.ntt.lazy >= 1
}

fn slab_takes(rescale: bool, ns: usize, rows: usize) -> bool {
    ns <= if rescale { 2 } else { 15 } && (rows <= launch_rows()[2 + rescale as usize] || (!rescale && rows <= launch_rows()[4]))
}

fn launch_rows() -> &'static [usize; 5] {
    static V: OnceLock<[usize; 5]> = OnceLock::new();
    V.get_or_init(|| ["PC_TUNE_CNTT", "PC_TUNE_RS1", "PC_TUNE_SLAB", "PC_TUNE_SLAB_RS", "PC_TUNE_CCOLS"].map(|k| std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)))
}

/// Rows of a transform by their tables: (first offset, prime ids, rows).
pub(crate) type Rows = (*const u32, Primes, usize);

/// Transform arguments over no rows.
pub(crate) fn no_rows<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>) -> NttArgs {
    args_ex(ctx, std::ptr::null_mut(), std::ptr::null(), Primes { ptr: std::ptr::null(), halves: false }, 0, None, None)
}

/// The arguments of `conv_ntt`, which see.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_args<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    inv: (*mut c_void, Rows),
    src: Option<Src>,
    scale: Option<(*const c_void, *const c_void)>,
    mid: Mid<'_>,
    fwd: (*mut c_void, Rows),
    epi: Option<Epi>,
    njobs: usize,
) -> ConvNttArgs {
    let ((ib, (iro, irp, ni)), (fb, (fro, frp, nf))) = (inv, fwd);
    let mut i = args_ex(ctx, ib, iro, irp, ni, src, None);
    if let Some(v) = scale {
        (i.es, i.ess) = v;
    }
    let nul = std::ptr::null();
    let (ns, nt) = match mid {
        Mid::Uneven(..) => (0, 0),
        _ => ((ni / njobs) as i32, (nf / njobs) as i32),
    };
    let (kind, rs, jobs, pool) = match mid {
        Mid::Conv(p) | Mid::Uneven(p, ..) => {
            let (ndrop, nrows) = if let Mid::Uneven(_, ns, nt) = mid { (ns as i32, nt as i32) } else { (0, 0) };
            let z = PolyRef { base: std::ptr::null_mut(), ct_stride: 0, part_stride: 0 };
            let rs = RescaleArgs { x: z, tmp: z, a: nul, b: nul, a_s: nul, b_s: nul, qam: nul, qbm: nul, pr: ctx.pr(), qinv_ab: 0, c_ab: 0, ca: 1, cb: 1, top: 0, nrows, k: 0, ndrop };
            let (j, p) = p.tables();
            (0, rs, j, p)
        }
        Mid::Rescale(rs) => (1, rs, std::ptr::null(), nul),
    };
    ConvNttArgs { inv: i, fwd: args_ex(ctx, fb, fro, frp, nf, None, epi), rs, jobs, pool, kind, ns, nt, njobs: njobs as i32 }
}

/// The inverse transforms of `inv.1` (rows of `inv.0`, or of `src` read out of place; `scale` in place of N^-1), `mid`, and
/// the forward transforms of `fwd.1` (rows of `fwd.0`, or stored through `epi`) in one launch; both row tables job by job.
/// The inverse's and the conversion's rows are scratch afterwards. False: not taken, nothing was written that the separate
/// launches do not write again.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_ntt<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    inv: (*mut c_void, Rows),
    src: Option<Src>,
    scale: Option<(*const c_void, *const c_void)>,
    mid: Mid<'_>,
    fwd: (*mut c_void, Rows),
    epi: Option<Epi>,
    njobs: usize,
) -> Result<bool> {
    let a = conv_args(ctx, inv, src, scale, mid, fwd, epi, njobs);
    // SAFETY: as `launch_ex` for both transforms and `BconvPlan::run_prefix` / `rescale_fwd` for the step between them: the
    // callers checked the same rows, jobs and buffers for the separate launches
    match unsafe { (ctx.table.conv_ntt)(&a, s.raw()) } {
        -2 => Ok(false),
        rc => launch_result("conv_ntt", rc).map(|_| true).map_err(Into::into),
    }
}

/// In-place NTT of `parts` over `span` of every ciphertext in `ct` (one or two launches).
pub fn transform<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    dir: Dir,
    ct: &mut CtBuf<'_, Compute, W>,
    span: Span,
    parts: Parts,
) -> Result<()> {
    let k = ct.k;
    transform_k(ctx, s, dir, ct, span, parts, k)
}

/// `transform` over the first `k` ciphertexts of `ct` only.
pub fn transform_k<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    dir: Dir,
    ct: &mut CtBuf<'_, Compute, W>,
    span: Span,
    parts: Parts,
    k: usize,
) -> Result<()> {
    if ct.lay != ctx.lay || k > ct.k {
        return Err(shape("ntt", format!("{k} of {} cts, buffer layout {:?}, context {:?}", ct.k, ct.lay, ctx.lay)));
    }
    let base = ct.buf.vptr_mut();
    for (start, n) in ctx.rows.launches(span, parts, k)? {
        launch(ctx, s, dir, base, ctx.rows.roff.dptr_at(start)?, ctx.rows.primes(start, n)?, n)?;
    }
    Ok(())
}

/// Forward `transform_k` storing `epi` of the transform instead (`ct`'s rows hold the intermediate only); the
/// epilogue's buffers share `ct`'s layout (row offsets).
pub fn forward_k_epi<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    ct: &mut CtBuf<'_, Compute, W>,
    span: Span,
    parts: Parts,
    k: usize,
    epi: Epi,
) -> Result<()> {
    if ct.lay != ctx.lay || k > ct.k {
        return Err(shape("ntt", format!("{k} of {} cts, buffer layout {:?}, context {:?}", ct.k, ct.lay, ctx.lay)));
    }
    let base = ct.buf.vptr_mut();
    for (start, n) in ctx.rows.launches(span, parts, k)? {
        launch_ex(ctx, s, Dir::Forward, base, ctx.rows.roff.dptr_at(start)?, ctx.rows.primes(start, n)?, n, None, Some(epi))?;
    }
    Ok(())
}

/// Forward `transform_k` of ciphertexts `[c0, c0 + k)` of `ct`, storing `epi` of the transform when given (its
/// buffers at the same row offsets from their own bases, as `forward_k_epi`).
#[allow(clippy::too_many_arguments)]
pub fn forward_k_at<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    ct: &mut CtBuf<'_, Compute, W>,
    c0: usize,
    span: Span,
    parts: Parts,
    k: usize,
    epi: Option<Epi>,
) -> Result<()> {
    if ct.lay != ctx.lay || c0 + k > ct.k {
        return Err(shape("ntt", format!("cts [{c0}, {}) of {}, buffer layout {:?}, context {:?}", c0 + k, ct.k, ct.lay, ctx.lay)));
    }
    let base = (ct.buf.vptr_mut() as *mut W).wrapping_add(c0 * ct.lay.ct_words()) as *mut c_void;
    for (start, n) in ctx.rows.launches(span, parts, k)? {
        launch_ex(ctx, s, Dir::Forward, base, ctx.rows.roff.dptr_at(start)?, ctx.rows.primes(start, n)?, n, None, epi)?;
    }
    Ok(())
}

/// `transform_k` with an out-of-place (summing) first pass from `src` at the row tables' offsets (`Src::soff` unused:
/// the context's own row offsets are the source offsets) and an optional forward epilogue.
#[allow(clippy::too_many_arguments)]
pub fn transform_k_ex<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    dir: Dir,
    ct: &mut CtBuf<'_, Compute, W>,
    span: Span,
    parts: Parts,
    k: usize,
    src: Option<Src>,
    epi: Option<Epi>,
) -> Result<()> {
    if ct.lay != ctx.lay || k > ct.k {
        return Err(shape("ntt", format!("{k} of {} cts, buffer layout {:?}, context {:?}", ct.k, ct.lay, ctx.lay)));
    }
    let base = ct.buf.vptr_mut();
    for (start, n) in ctx.rows.launches(span, parts, k)? {
        let roff = ctx.rows.roff.dptr_at(start)?;
        let src = src.map(|x| Src { soff: roff, ..x });
        launch_ex(ctx, s, dir, base, roff, ctx.rows.primes(start, n)?, n, src, epi)?;
    }
    Ok(())
}

/// Inverse `transform_k_ex` with row i's last-pass scale `scale.0[i]` (Shoup `scale.1[i]`) in place of N^-1: the
/// tables hold one entry per row of the span's launches, periodic in the span's live rows (any launch start).
#[allow(clippy::too_many_arguments)]
pub fn inverse_k_scaled<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    ct: &mut CtBuf<'_, Compute, W>,
    span: Span,
    parts: Parts,
    k: usize,
    src: Option<Src>,
    scale: (*const c_void, *const c_void),
) -> Result<()> {
    if ct.lay != ctx.lay || k > ct.k {
        return Err(shape("ntt", format!("{k} of {} cts, buffer layout {:?}, context {:?}", ct.k, ct.lay, ctx.lay)));
    }
    let base = ct.buf.vptr_mut();
    for (start, n) in ctx.rows.launches(span, parts, k)? {
        let roff = ctx.rows.roff.dptr_at(start)?;
        let mut a = args_ex(ctx, base, roff, ctx.rows.primes(start, n)?, n, src.map(|x| Src { soff: roff, ..x }), None);
        (a.es, a.ess) = scale;
        // SAFETY: as `launch_ex`; the scale tables hold an entry for every row of the launch
        launch_result("ntt_inv", unsafe { (ctx.table.ntt_inv)(&a, s.raw()) })?;
    }
    Ok(())
}

pub fn forward<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    ct: &mut CtBuf<'_, Compute, W>,
    span: Span,
    parts: Parts,
) -> Result<()> {
    transform(ctx, s, Dir::Forward, ct, span, parts)
}

pub fn inverse<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    ct: &mut CtBuf<'_, Compute, W>,
    span: Span,
    parts: Parts,
) -> Result<()> {
    transform(ctx, s, Dir::Inverse, ct, span, parts)
}

/// In-place NTT of the rows of `list` in an arbitrary compute buffer (limb offsets relative to `buf`).
pub fn transform_rows<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    dir: Dir,
    buf: &mut DBuf<'_, Compute, W>,
    list: &RowList<'_>,
) -> Result<()> {
    if list.span_limbs * ctx.lay.n > buf.len() {
        return Err(shape("ntt rows", format!("row list spans {} limbs, buffer holds {}", list.span_limbs, buf.len() / ctx.lay.n)));
    }
    launch(ctx, s, dir, buf.vptr_mut(), list.roff.dptr(), list.primes(list.len()), list.len())
}

/// `transform_rows_prefix` over a list whose first `nrows` entries stay within `span_limbs` limbs of `buf` (a list
/// built for more ciphertexts than `buf` holds, run on a prefix that fits).
pub fn transform_rows_within<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    dir: Dir,
    buf: &mut DBuf<'_, Compute, W>,
    list: &RowList<'_>,
    nrows: usize,
    span_limbs: usize,
) -> Result<()> {
    if nrows > list.len() || span_limbs * ctx.lay.n > buf.len() {
        return Err(shape("ntt rows", format!("{nrows} of {} rows within {span_limbs} limbs, buffer holds {}", list.len(), buf.len() / ctx.lay.n)));
    }
    launch(ctx, s, dir, buf.vptr_mut(), list.roff.dptr(), list.primes(nrows), nrows)
}

/// `transform_rows` over the first `nrows` entries of `list` only (lists ordered by ciphertext serve every k).
pub fn transform_rows_prefix<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    dir: Dir,
    buf: &mut DBuf<'_, Compute, W>,
    list: &RowList<'_>,
    nrows: usize,
) -> Result<()> {
    if nrows > list.len() || list.span_limbs * ctx.lay.n > buf.len() {
        return Err(shape("ntt rows", format!("{nrows} of {} rows; list spans {} limbs, buffer holds {}", list.len(), list.span_limbs, buf.len() / ctx.lay.n)));
    }
    launch(ctx, s, dir, buf.vptr_mut(), list.roff.dptr(), list.primes(nrows), nrows)
}

/// Inverse `transform_rows_prefix_ex` with row i's last-pass scale `scale.0[i]` (Shoup `scale.1[i]`, W words of one
/// entry per row of `list`) in place of N^-1.
pub fn inverse_rows_prefix_scaled<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    buf: &mut DBuf<'_, Compute, W>,
    list: &RowList<'_>,
    nrows: usize,
    src: Option<Src>,
    scale: (*const c_void, *const c_void),
) -> Result<()> {
    inverse_rows_within_scaled(ctx, s, buf, list, nrows, list.span_limbs, src, scale)
}

/// `inverse_rows_prefix_scaled` over a list whose first `nrows` entries stay within `span_limbs` limbs of `buf` (as
/// `transform_rows_within`).
#[allow(clippy::too_many_arguments)]
pub fn inverse_rows_within_scaled<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    buf: &mut DBuf<'_, Compute, W>,
    list: &RowList<'_>,
    nrows: usize,
    span_limbs: usize,
    src: Option<Src>,
    scale: (*const c_void, *const c_void),
) -> Result<()> {
    if nrows > list.len() || span_limbs * ctx.lay.n > buf.len() {
        return Err(shape("ntt rows", format!("{nrows} of {} rows within {span_limbs} limbs, buffer holds {}", list.len(), buf.len() / ctx.lay.n)));
    }
    if nrows == 0 {
        return Ok(());
    }
    let mut a = args_ex(ctx, buf.vptr_mut(), list.roff.dptr(), list.primes(nrows), nrows, src, None);
    (a.es, a.ess) = scale;
    // SAFETY: as `launch_ex`; the scale tables hold one W word per row of `list` (>= nrows)
    launch_result("ntt_inv", unsafe { (ctx.table.ntt_inv)(&a, s.raw()) })?;
    Ok(())
}

/// The arguments of an in-place `inverse_rows_prefix_scaled`.
pub(crate) fn inverse_args<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, buf: &mut DBuf<'_, Compute, W>, list: &RowList<'_>, nrows: usize, scale: (*const c_void, *const c_void)) -> Result<NttArgs> {
    if nrows > list.len() || list.span_limbs * ctx.lay.n > buf.len() {
        return Err(shape("ntt rows", format!("{nrows} of {} rows within {} limbs, buffer holds {}", list.len(), list.span_limbs, buf.len() / ctx.lay.n)));
    }
    let mut a = args_ex(ctx, buf.vptr_mut(), list.roff.dptr(), list.primes(nrows), nrows, None, None);
    (a.es, a.ess) = scale;
    Ok(a)
}

/// `transform_rows_prefix` with an out-of-place first pass (`src`: one offset per entry of `list`, read before any
/// row of `buf` is written) and an optional forward epilogue.
#[allow(clippy::too_many_arguments)]
pub fn transform_rows_prefix_ex<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    dir: Dir,
    buf: &mut DBuf<'_, Compute, W>,
    list: &RowList<'_>,
    nrows: usize,
    src: Option<Src>,
    epi: Option<Epi>,
) -> Result<()> {
    if nrows > list.len() || list.span_limbs * ctx.lay.n > buf.len() {
        return Err(shape("ntt rows", format!("{nrows} of {} rows; list spans {} limbs, buffer holds {}", list.len(), list.span_limbs, buf.len() / ctx.lay.n)));
    }
    launch_ex(ctx, s, dir, buf.vptr_mut(), list.roff.dptr(), list.primes(nrows), nrows, src, epi)
}
