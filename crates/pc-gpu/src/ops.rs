//! Leaf ops: add / sub / negate / scalar and plaintext products / tensor (ct x ct) / mult_i / fused sums, each
//! executing the `pc_shadow::Recipe` of the op: the preludes first (`Rescale`, `DropTo`, `ScalarAdjust`; operand A in
//! place, operand B on a copy, as FIDESlib copies `b`), then the op's kernel, then `meta = recipe.out`. Kernels are
//! The element-wise kernel set on `Executor::compute`.
//!
//! K-batching: a `Ct` is a batch of `k` ciphertexts sharing one `CtMeta`, and every op runs ONE launch per batch
//! (the kernels take `K` and a ciphertext stride). The slice arguments (`&[&Ct]`, `&mut [Ct]`) are independent
//! batches, one launch each. A plaintext operand is broadcast over the `k` ciphertexts of its batch (stride 0).
//!
//! Per-call constants (`ElemForEvalMult` / `ElemForEvalAddOrSub` rows, wsum weights, folded alphas) go through the
//! `ConstRing`: pinned host units copied to device units on the compute lane, in stream order with the kernels that
//! read them (no host sync except when pinned units are reused before their copy a lap ago ran).
/// ct x ct = tensor + relinearization; the Recipe preludes run in front of it.
pub use crate::relin::mult;

use crate::context::{Context, DevStrategy, DevWord};
use crate::error::{shape, Error, Result};
use crate::executor::Executor;
use crate::mem::MemPlan;
use crate::poly::{CtBuf, Layout};
use crate::rescale::{RescaleKind, Rescaler};
use crate::ct::Ct;
use pc_core::encode::Complex;
use pc_core::modmul::{addmod, mulmod, shoup, submod};
use pc_cuda::{launch_result, Arena, Compute, ConstBuf, DBuf, Device, Event, Lane, PinnedBuf, Stream};
use pc_kernels::{AddConstArgs, EwArgs, MulAddArgs, MulAddNArgs, MulTableArgs, PolyRef, RowSet, TensorArgs, TensorMultiArgs, TensorSeededArgs, TensorSumArgs, WsumArgs, WsumKArgs, TMULTI_OUT, TMULTI_PAIRS, TSEED_OUT, TSEED_PAIRS, TSEED_Q, TSEED_QOUT, TSUM_MAX};
use pc_shadow::group::msum_rows;
pub use pc_shadow::group::{rs_rows, GroupBy, GROUP_ROWS};
use pc_shadow::meta::top_limb;
use pc_shadow::{tag, CtMeta, Operand, Prelude, PtMeta, Recipe, Shadow};
use rayon::prelude::*;
use std::ffi::c_void;

/// Knobs of the op layer (the `exec` part of the typed Config).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpsCfg {
    /// Constant-ring size, in per-call constant vectors of the largest kind (a wsum of `WSUM_MAX` weights; a
    /// one-table scalar row takes an eighth of one): what is in flight before pinned units are reused.
    pub const_slots: usize,
    pub rescale: RescaleKind,
    /// Fold a `ScalarAdjust` into the following `Rescale` (composite one-pass only; exact).
    pub fold_scalar: bool,
    /// Out-of-place ops read their A operand where it is (no copy into the output first) and an A `Rescale` prelude
    /// rescales into the output (exact: the same words).
    pub out_of_place: bool,
}

impl Default for OpsCfg {
    fn default() -> Self {
        OpsCfg { const_slots: 256, rescale: RescaleKind::CompositeOnePass, fold_scalar: true, out_of_place: true }
    }
}

/// `PC_MSUM_COPY=1`: scattered operands of `PC_MSUM_GROUP` are copied together before their rescales (0, the default: read
/// where they lie). Same words.
fn msum_copy() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_MSUM_COPY").is_ok_and(|v| v.trim() == "1"))
}

/// `PC_MSUM_GROUP=<n>` (default 0 = off; at most 8): the rescales in front of a product sum's operands (`Ops::mult_sum`)
/// run up to n ciphertexts a launch and the sum's tensors up to n pairs a launch. Same words.
pub fn msum_group() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_MSUM_GROUP").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&k| k > 1).map_or(0, |k| k.min(8)))
}

static MSUM_GROUPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Operand rescales of product sums that ran in a batch of two or more since the process started (`msum_group`).
pub fn msum_grouped() -> usize {
    MSUM_GROUPED.load(std::sync::atomic::Ordering::Relaxed)
}

/// PC_MSUM_GROUP on: one line per process at the end of the first program with product sums, whether they grouped.
pub fn say_msum(label: &str) {
    static SAID: std::sync::Once = std::sync::Once::new();
    if msum_group() > 0 {
        SAID.call_once(|| match msum_grouped() {
            0 => eprintln!("[perseus] PC_MSUM_GROUP={} grouped nothing: {label}'s product sums ran pair by pair", msum_group()),
            n => eprintln!("[perseus] PC_MSUM_GROUP={}: {n} operand rescales of product sums in batches by the end of {label}", msum_group()),
        });
    }
}

/// wsum takes at most this many sources per launch (`WsumArgs::src`).
pub const WSUM_MAX: usize = 8;

/// An operand of an affine step (`Ops::affine`): source `i` of the group, or the value of the group's step `i`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffRef {
    Src(u16),
    Val(u16),
}

/// The element-wise ops an affine group fuses, each as the op layer runs it alone (`mult_scalar` of a real constant,
/// `negate`, `add_scalar`, `add`, `sub`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AffOp {
    MultConst(f64),
    Negate,
    AddConst(f64),
    Add,
    Sub,
}

/// One step of an affine group: `op` on `a` (and `b` for an add or sub).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AffStep {
    pub op: AffOp,
    pub a: AffRef,
    pub b: Option<AffRef>,
}

/// A group value as an affine form of the sources: per source its weight rows (residues mod each prime), the constant
/// rows added to part 0, the bookkeeping.
#[derive(Clone)]
struct AffVal {
    w: Vec<(u16, Vec<u64>)>,
    k: Option<Vec<u64>>,
    meta: CtMeta,
}

/// Per-call constant vectors on the device: a ring of `units` of `unit_words` words (one prime-row table, rounded up to
/// 64 bytes), with its pinned host mirror. A push takes the next run of free units its words need (a one-table scalar
/// row two, a wsum of 8 sources sixteen), writes them on the host, enqueues their H2D copy on the compute lane and
/// returns the device pointer; the kernels reading it are issued later on the same lane, and the next copy into the
/// same units is ordered after them by the stream. The ring is cut into chunks, each with an event recorded after its
/// latest copy: the first push into a chunk on a new lap of the ring waits for that event (the copies a lap ago out of
/// the pinned units it rewrites), so the host never waits on recent work.
///
/// Graph capture (`lease_begin` .. `lease_end`): a captured graph reads the device units its constants were pushed
/// to. Pushes while leasing take their units out of the rotation (`leased`) until `release` and record no copy (it
/// would be replayed at every launch); `lease_end`, after the capture, uploads them once (leased units are never
/// rewritten). A lease is the list of its pushes' first units.
pub struct ConstRing<'a, W: DevWord> {
    dev: DBuf<'a, Compute, W>,
    host: PinnedBuf<W>,
    unit_words: usize,
    units: usize,
    /// per unit: held by a captured graph
    leased: Vec<bool>,
    /// leased pushes: first unit -> units
    held: std::collections::HashMap<usize, usize>,
    /// Pushes of the open lease, by first unit (None: not leasing).
    lease: Option<Vec<usize>>,
    next: usize,
    lap: u64,
    chunk_units: usize,
    /// per chunk: the event recorded after its latest copy and that copy's lap (None: no copy in flight)
    chunk_ev: Vec<Event>,
    chunk_lap: Vec<Option<u64>>,
    /// per unit: the push that wrote it last
    owner: Vec<u64>,
    pushes: u64,
    /// `const_memo`: a push's words -> (its first unit, its id, the stream it was uploaded on)
    memo: std::collections::HashMap<Box<[W]>, (usize, u64, pc_cuda::RawStream)>,
    scratch: Vec<W>,
}

/// A push whose words are still on the device from an earlier push on the same stream returns that address: no
/// copy, no event (the constants of a program repeat every token). Exact: the kernel reads the same words.
/// PC_CONST_MEMO=0 turns it off (read once).
pub fn const_memo() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_CONST_MEMO").map_or(true, |v| v != "0"))
}

/// Chunks of a constant ring (events the host may wait on).
const RING_CHUNKS: usize = 1024;

impl<'a, W: DevWord> ConstRing<'a, W> {
    /// Words of the largest push (`WSUM_MAX` tables and their Shoup companions): the size unit of `bytes` / `new`.
    pub fn slot_words(lay: &Layout) -> usize {
        2 * WSUM_MAX * Self::unit_words(lay)
    }
    /// One prime-row table (`lay.rows()` words), rounded up to 64 bytes.
    pub fn unit_words(lay: &Layout) -> usize {
        let align = (64 / std::mem::size_of::<W>()).max(1);
        lay.rows().div_ceil(align) * align
    }
    /// Device bytes of a ring with room for `slots` of the largest push (many more of the usual one-table rows).
    pub fn bytes(lay: &Layout, slots: usize) -> usize {
        Arena::bytes_for::<W>(slots * Self::slot_words(lay))
    }
    pub fn new(arena: &'a Arena, dev: &Device, lay: &Layout, slots: usize) -> Result<Self> {
        if slots == 0 {
            return Err(Error::Mem { knob: "OpsCfg::const_slots", value: 0, msg: "must be >= 1".into() });
        }
        let uw = Self::unit_words(lay);
        let units = slots * 2 * WSUM_MAX;
        let nc = RING_CHUNKS.min(units);
        let chunk_units = units.div_ceil(nc);
        let chunk_ev = (0..units.div_ceil(chunk_units)).map(|_| Event::new(dev)).collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(ConstRing {
            dev: arena.alloc("ops.const_ring", units * uw)?,
            host: PinnedBuf::new(dev, units * uw)?,
            unit_words: uw,
            units,
            leased: vec![false; units],
            held: Default::default(),
            lease: None,
            next: 0,
            lap: 0,
            chunk_units,
            chunk_lap: vec![None; chunk_ev.len()],
            chunk_ev,
            owner: vec![0; units],
            pushes: 0,
            memo: Default::default(),
            scratch: Vec::new(),
        })
    }

    /// The first unit of a free run of `n` units from `next` on (wrapping once), and whether it wrapped.
    fn find(&self, n: usize) -> Option<(usize, bool)> {
        let start = self.next;
        let (mut p, mut wrapped) = (start, false);
        loop {
            if p + n > self.units {
                if wrapped {
                    return None;
                }
                (p, wrapped) = (0, true);
            }
            if wrapped && p >= start {
                return None;
            }
            match (p..p + n).find(|&u| self.leased[u]) {
                None => return Some((p, wrapped)),
                Some(q) => p = q + 1,
            }
        }
    }

    /// Upload `words` words written by `fill` (it gets exactly that many) and return their device base pointer.
    pub fn push(&mut self, s: &Stream<Compute>, words: usize, fill: impl FnOnce(&mut [W])) -> Result<*const W> {
        // a leased push is its graph's own (units out of the rotation until `release`): never shared
        if self.lease.is_some() || !const_memo() {
            return self.push_new(s, words, fill);
        }
        let n = words.div_ceil(self.unit_words).max(1);
        let mut w = std::mem::take(&mut self.scratch);
        w.clear();
        w.resize(words, W::ZERO);
        fill(&mut w);
        let hit = self.memo.get(&w[..]).copied().filter(|&(u, id, on)| on == s.raw() && self.owner[u..u + n].iter().all(|&o| o == id));
        let p = match hit {
            // SAFETY: the push's units, inside the ring
            Some((u, ..)) => Ok(unsafe { self.dev.dptr().add(u * self.unit_words) }),
            None => self.push_new(s, words, |h| h.copy_from_slice(&w)).inspect(|_| {
                if self.memo.len() >= self.units {
                    self.memo.clear();
                }
                self.memo.insert(w[..].into(), (self.next - n, self.pushes, s.raw()));
            }),
        };
        self.scratch = w;
        p
    }

    fn push_new(&mut self, s: &Stream<Compute>, words: usize, fill: impl FnOnce(&mut [W])) -> Result<*const W> {
        let n = words.div_ceil(self.unit_words).max(1);
        let (u, wrapped) = self.find(n).ok_or_else(|| Error::Mem {
            knob: "OpsCfg::const_slots",
            value: self.units / (2 * WSUM_MAX),
            msg: format!("no {n} free constant units: the ring is leased by captured graphs (release graphs or raise the knob)"),
        })?;
        if wrapped {
            self.lap += 1;
        }
        self.next = u + n;
        self.pushes += 1;
        self.owner[u..u + n].fill(self.pushes);
        let (c0, c1) = (u / self.chunk_units, (u + n - 1) / self.chunk_units);
        if self.lease.is_none() {
            // the copies out of these pinned units a lap ago must have run before the host rewrites them (a lease
            // begins with a stream sync, so this never waits inside a capture)
            for c in c0..=c1 {
                if self.chunk_lap[c].is_some_and(|l| l < self.lap) {
                    self.chunk_ev[c].sync()?;
                    self.chunk_lap[c] = None;
                }
            }
        }
        let off = u * self.unit_words;
        fill(&mut self.host.as_mut_slice()[off..off + words]);
        if let Some(l) = self.lease.as_mut() {
            self.leased[u..u + n].iter_mut().for_each(|x| *x = true);
            self.held.insert(u, n);
            l.push(u);
        } else {
            // SAFETY: the pinned units are not rewritten before the chunk events recorded after this copy complete
            unsafe { self.dev.upload_pinned_range_async(s, off, &self.host, off, words)? };
            for c in c0..=c1 {
                self.chunk_ev[c].record(s)?;
                self.chunk_lap[c] = Some(self.lap);
            }
        }
        // SAFETY: off + words <= units * unit_words
        Ok(unsafe { self.dev.dptr().add(off) })
    }

    /// Start a lease (before a capture): waits for the lane, so no unit of the rotation has a copy in flight.
    pub fn lease_begin(&mut self, s: &Stream<Compute>) -> Result<()> {
        if self.lease.is_some() {
            return Err(shape("ConstRing::lease_begin", "a lease is already open"));
        }
        s.sync()?;
        self.chunk_lap.iter_mut().for_each(|l| *l = None);
        self.lease = Some(Vec::new());
        Ok(())
    }
    /// End the open lease (after the capture): upload the pushes made since `lease_begin` and wait for the copies;
    /// returns them (their units stay out of the rotation until `release`). A failed upload releases them.
    pub fn lease_end(&mut self, s: &Stream<Compute>) -> Result<Vec<usize>> {
        let pushes = self.lease.take().unwrap_or_default();
        let mut up = Ok(());
        for &u in &pushes {
            let (off, words) = (u * self.unit_words, self.held.get(&u).copied().unwrap_or(0) * self.unit_words);
            // SAFETY: leased pinned units are not rewritten before `release`; the copies are waited for below
            up = unsafe { self.dev.upload_pinned_range_async(s, off, &self.host, off, words) };
            if up.is_err() {
                break;
            }
        }
        if let Err(e) = up.and_then(|()| s.sync()) {
            self.release(&pushes);
            return Err(e.into());
        }
        Ok(pushes)
    }
    /// Return leased pushes to the rotation (every graph reading them has been dropped and its last launch has
    /// completed).
    pub fn release(&mut self, pushes: &[usize]) {
        for &u in pushes {
            if let Some(n) = self.held.remove(&u) {
                self.leased[u..u + n].iter_mut().for_each(|x| *x = false);
            }
        }
    }
    /// Whether a lease is open (a graph is being captured).
    pub fn leasing(&self) -> bool {
        self.lease.is_some()
    }
    /// Pushes currently leased.
    pub fn leased(&self) -> usize {
        self.held.len()
    }
    /// Units currently leased, and the ring's units.
    pub fn leased_units(&self) -> (usize, usize) {
        (self.held.values().sum(), self.units)
    }

    /// `nt` tables of per-prime values (`vals[j]`, by prime id, rows `0..len`), laid out as `[j][rows]` values then
    /// `[j][rows]` Shoup companions: the `sc/scs` (one table) or `w/ws` (wsum, `rowstride = rows`) form.
    pub fn push_rows(&mut self, s: &Stream<Compute>, primes: &[u64], vals: &[&[u64]]) -> Result<(*const c_void, *const c_void)> {
        let rows = primes.len();
        let nt = vals.len();
        if nt > WSUM_MAX || rows > self.unit_words {
            return Err(shape("ConstRing::push_rows", format!("{nt} tables of {rows} rows: at most {WSUM_MAX} of {} rows", self.unit_words)));
        }
        let base = self.push(s, 2 * nt * rows, |h| {
            for (j, v) in vals.iter().enumerate() {
                for (i, &p) in primes.iter().enumerate() {
                    let c = shoup(W::from_u64(v.get(i).copied().unwrap_or(0) % p), W::from_u64(p));
                    h[j * rows + i] = c.w;
                    h[(nt + j) * rows + i] = c.w_prime;
                }
            }
        })?;
        // SAFETY: inside the push's 2 nt rows words
        Ok((base as *const c_void, unsafe { base.add(nt * rows) } as *const c_void))
    }

    /// Raw per-prime words (no Shoup), e.g. add_const's `k` (values may equal `p`: the kernel reduces them).
    pub fn push_plain(&mut self, s: &Stream<Compute>, vals: &[u64]) -> Result<*const c_void> {
        if vals.len() > 2 * WSUM_MAX * self.unit_words {
            return Err(shape("ConstRing::push_plain", format!("{} words exceed the largest push", vals.len())));
        }
        Ok(self.push(s, vals.len(), |h| {
            for (o, &v) in h.iter_mut().zip(vals) {
                *o = W::from_u64(v);
            }
        })? as *const c_void)
    }
}

/// A device plaintext operand: rows by prime id `0..=top` of `meta.level`, `[row][N]` words in the NTT domain.
#[derive(Clone, Copy, Debug)]
pub struct Pt<'r> {
    pub meta: PtMeta,
    /// Device address of row 0 (rows at a stride of N words).
    pub rows: *const c_void,
    _r: std::marker::PhantomData<&'r ()>,
}

impl<'r> Pt<'r> {
    /// A view of rows owned by a buffer that outlives `'r` (PtStore slot, import buffer).
    pub fn of<W: DevWord, S: Lane>(meta: PtMeta, buf: &'r DBuf<'_, S, W>) -> Pt<'r> {
        Pt { meta, rows: buf.vptr(), _r: std::marker::PhantomData }
    }
    /// # Safety
    /// `rows` must address live device rows `0..=top(meta.level)` for as long as `'r`.
    pub unsafe fn from_raw(meta: PtMeta, rows: *const c_void) -> Pt<'r> {
        Pt { meta, rows, _r: std::marker::PhantomData }
    }
    fn poly(&self) -> PolyRef {
        PolyRef { base: self.rows as *mut c_void, ct_stride: 0, part_stride: 0 }
    }
}

/// The degree-2 result of a tensor product before relinearization: `(c0, c1)` in `c` (its meta is the recipe's
/// output: the relinearized product has the same bookkeeping) and `d2` in part 1 of `d2` (part 0 unused; the
/// `tensor` kernel's layout). `ops::mult = tensor + relin`.
pub struct Triple<'t, 'a, W: DevWord> {
    pub c: &'t mut Ct<'a, W>,
    pub d2: &'t mut CtBuf<'a, Compute, W>,
}

/// The op layer's device state (setup-carved): constant ring, NTT(X^{N/2}) rows, the rescaler.
pub struct Ops<'a, W: DevWord> {
    pub cfg: OpsCfg,
    pub ring: ConstRing<'a, W>,
    /// `mono[id][i]` = NTT of the monomial X^{N/2} mod q_id (Q ids): `mult_i` multiplies by it.
    mono: ConstBuf<'a, W>,
    pub rescaler: Rescaler<'a, W>,
    primes: Vec<u64>,
    lay: Layout,
    /// The relinearization fused with its rescale (`mult_rescale`); None: not built (setup's choice).
    pub rr: Option<crate::relin::RelinRescaler<'a, W>>,
}

/// OpenFHE ForwardTransformToBitReverse (`w[i] = psi^brev(i)`), for the setup-time monomial table.
fn host_ntt(a: &mut [u64], w: &[u64], p: u64) {
    let n = a.len();
    let (mut t, mut m) = (n, 1);
    while m < n {
        t /= 2;
        for i in 0..m {
            let s = w[m + i];
            for j in 2 * i * t..2 * i * t + t {
                let u = a[j];
                let v = mulmod(a[j + t], s, p);
                a[j] = addmod(u, v, p);
                a[j + t] = submod(u, v, p);
            }
        }
        m *= 2;
    }
}

fn mono_row(p: u64, psi: u64, n: usize, power: usize) -> Vec<u64> {
    let logn = n.trailing_zeros();
    let mut pw = vec![1u64; n];
    for i in 1..n {
        pw[i] = mulmod(pw[i - 1], psi, p);
    }
    let w: Vec<u64> = (0..n).map(|i| pw[(i as u32).reverse_bits() as usize >> (32 - logn)]).collect();
    let mut a = vec![0u64; n];
    a[power] = 1;
    host_ntt(&mut a, &w, p);
    a
}

fn rows_q(lay: &Layout, top: usize) -> RowSet {
    lay.rs_q(top)
}

/// Bookkeeping view of an operand while its preludes run.
struct Track {
    meta: CtMeta,
}

impl<'a, W: DevWord> Ops<'a, W> {
    /// Device bytes of the op layer (`MemPlan` sections "ops" and "rescale").
    pub fn reserve(plan: &mut MemPlan, cfg: &OpsCfg) {
        let lay = plan.lay;
        plan.reserve("ops", ConstRing::<W>::bytes(&lay, cfg.const_slots) + Arena::bytes_for::<W>(lay.nq * lay.n));
        let r = Rescaler::<W>::bytes(plan);
        plan.reserve("rescale", r);
    }

    pub fn new<S: Lane, M: DevStrategy<W>>(arena: &'a Arena, dev: &Device, s: &Stream<S>, ctx: &Context<'_, W, M>, cfg: OpsCfg) -> Result<Self> {
        let lay = ctx.lay;
        let ring = ConstRing::new(arena, dev, &lay, cfg.const_slots)?;
        let roots = ctx.chain.roots();
        let n = lay.n;
        let mono_v: Vec<W> = ctx.chain.q
            .par_iter()
            .zip(roots.par_iter())
            .flat_map_iter(|(&p, &psi)| mono_row(p, psi, n, n / 2).into_iter().map(W::from_u64))
            .collect();
        let mono = ConstBuf::new(arena, "ops.mono_i", s, &mono_v)?;
        let rescaler = Rescaler::new(arena, s, ctx, cfg.rescale)?;
        Ok(Ops { cfg, ring, mono, rescaler, primes: ctx.chain.primes(), lay, rr: None })
    }

    // ── launch helpers (raw PolyRefs: views into Ct batches, scratch, plaintext rows) ─────────────────────────────

    #[allow(clippy::too_many_arguments)]
    fn ew<M: DevStrategy<W>>(
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        name: &'static str,
        out: PolyRef,
        a: PolyRef,
        b: PolyRef,
        rs: RowSet,
        k: usize,
        nparts: usize,
        sub: bool,
        sc: (*const c_void, *const c_void),
    ) -> Result<()> {
        let args = EwArgs { out, a, b, rs, sc: sc.0, scs: sc.1, pr: ctx.pr(), k: k as i32, nparts: nparts as i32, sub: sub as i32, zero_p: 0 };
        let f = match name {
            "ew_add" => ctx.table.ew_add,
            "ew_scale" => ctx.table.ew_scale,
            "ew_copy" => ctx.table.ew_copy,
            _ => ctx.table.ew_sub_mul,
        };
        // SAFETY: the callers build the PolyRefs from buffers of the context layout holding >= k cts (or a
        // plaintext broadcast at stride 0) over rows of rs; outputs are exclusively borrowed
        launch_result(name, unsafe { f(&args, s.raw()) })?;
        Ok(())
    }

    fn mul_table<M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, out: PolyRef, inp: PolyRef, t: *const c_void, rows: usize, k: usize) -> Result<()> {
        let args = MulTableArgs { out, inp, t, pr: ctx.pr(), n: rows as i32, k: k as i32 };
        // SAFETY: as `ew`; t holds `rows` rows of N words
        launch_result("mul_table", unsafe { (ctx.table.mul_table)(&args, s.raw()) })?;
        Ok(())
    }

    fn top(&self, ctx_shape: pc_shadow::ChainShape, m: &CtMeta) -> Result<usize> {
        Ok(top_limb(ctx_shape, m.level)? as usize)
    }

    fn check_k(what: &'static str, a: usize, b: usize) -> Result<()> {
        if a != b {
            return Err(shape(what, format!("batch sizes differ: {a} vs {b}")));
        }
        Ok(())
    }

    /// Copy the live rows of `src` (k cts) into `dst`.
    fn copy_ct<M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, dst: PolyRef, src: PolyRef, k: usize, top: usize) -> Result<()> {
        Self::ew(ctx, s, "ew_copy", dst, src, src, ctx.lay.rs_q(top), k, 2, false, (std::ptr::null(), std::ptr::null()))
    }

    /// Run the preludes of `who` on `x` (k cts, in place), tracking `t.meta`. A `ScalarAdjust` directly followed by
    /// a `Rescale` rides the rescale when the rescaler folds (exact).
    fn run_pre<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        x: &mut CtBuf<'_, Compute, W>,
        t: &mut Track,
        pre: &[Prelude],
        who: Operand,
    ) -> Result<()> {
        self.run_pre_from(ctx, s, x, None, t, pre, who).map(|_| ())
    }

    /// `run_pre` when `x` does not hold the operand yet (`src` = Some: it is still at `src`): `DropTo`s
    /// move no data; a leading `Rescale` (or a folded `ScalarAdjust; Rescale`) rescales from `src` into `x` (the
    /// rescaler's out-of-place form: no full copy); any other data prelude copies `src` into `x` first. Returns the
    /// operand's view after the preludes: `src` itself when none of them touched data (no copy at all), else `x`.
    #[allow(clippy::too_many_arguments)]
    fn run_pre_from<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        x: &mut CtBuf<'_, Compute, W>,
        mut src: Option<PolyRef>,
        t: &mut Track,
        pre: &[Prelude],
        who: Operand,
    ) -> Result<PolyRef> {
        let mine: Vec<Prelude> = pre
            .iter()
            .copied()
            .filter(|p| matches!(p, Prelude::Rescale(o) | Prelude::DropTo(o, _) | Prelude::ScalarAdjust(o, _) if *o == who))
            .collect();
        let shape_ = ctx.shape;
        let unit = shape_.unit;
        let out_of_place = self.cfg.out_of_place && self.rescaler.can_fold();
        let mut i = 0;
        while i < mine.len() {
            let top = self.top(shape_, &t.meta)?;
            // the one-pass (out-of-place, folded) rescale: a composite level's, and an alternating user region's
            // one-prime drop (`Rescaler::one_pass_at`)
            let comp = self.rescaler.one_pass_at(ctx, top);
            if let (Some(sv), false) = (src, matches!(mine[i], Prelude::DropTo(..))) {
                // the first data prelude: it reads `src` (a rescale on a composite level, or a scalar adjust: folded
                // into the rescale after it, else the scaling reads `src`), or `src` is copied into x now
                if !(out_of_place && (comp && matches!(mine[i], Prelude::Rescale(_)) || matches!(mine[i], Prelude::ScalarAdjust(..)))) {
                    Self::copy_ct(ctx, s, x.w(), sv, x.k, top)?;
                    src = None;
                }
            }
            match mine[i] {
                Prelude::Rescale(_) => {
                    match src.take() {
                        Some(sv) => self.rescaler.rescale_to(ctx, s, sv, x, top, None)?,
                        None => self.rescaler.rescale(ctx, s, x, top, None)?,
                    }
                    t.meta.level += unit;
                    t.meta.deg = t.meta.deg.saturating_sub(1);
                }
                Prelude::DropTo(_, l) => {
                    if l < t.meta.level {
                        return Err(shape("DropTo", format!("target level {l} is above the operand's {}", t.meta.level)));
                    }
                    t.meta.level = l;
                }
                Prelude::ScalarAdjust(_, c) => {
                    let fold = self.cfg.fold_scalar && self.rescaler.can_fold() && comp && matches!(mine.get(i + 1), Some(Prelude::Rescale(_)));
                    let rows = ctx.scale.elem_for_eval_mult(top as i32, c, -1)?;
                    let q = &ctx.chain.q;
                    let one = ctx.chain.drop_at(top) == Some(1);
                    let foldable = fold && (one || !(rows[top] % q[top] == 1 && rows[top - 1] % q[top - 1] != 1));
                    if foldable {
                        let al = if one { self.rescaler.folded_alpha_one(ctx, top, &rows) } else { self.rescaler.folded_alpha(top, &rows, q)? };
                        let (av, als) = self.ring.push_rows(s, &self.primes, &[&al])?;
                        match src.take() {
                            Some(sv) => self.rescaler.rescale_to(ctx, s, sv, x, top, Some((&rows, av, als)))?,
                            None => self.rescaler.rescale(ctx, s, x, top, Some((&rows, av, als)))?,
                        }
                        t.meta.level += unit;
                        i += 2;
                        continue;
                    }
                    // not folded: x = c * (`src`, or x itself)
                    let sc = self.ring.push_rows(s, &self.primes, &[&rows])?;
                    let r = x.w();
                    let a = src.take().unwrap_or(r);
                    Self::ew(ctx, s, "ew_scale", r, a, a, ctx.lay.rs_q(top), x.k, 2, false, sc)?;
                    t.meta.deg += 1;
                }
            }
            i += 1;
        }
        Ok(src.unwrap_or_else(|| x.r()))
    }

    /// The B operand's copy: `b`'s live rows in `ex.scratch` (first `k` cts), its preludes run there.
    fn prep_b<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        ex: &mut Executor<'_, W>,
        b_ref: PolyRef,
        b_meta: CtMeta,
        k: usize,
        pre: &[Prelude],
    ) -> Result<Option<(PolyRef, CtMeta)>> {
        if !pre.iter().any(|p| matches!(p, Prelude::Rescale(Operand::B) | Prelude::DropTo(Operand::B, _) | Prelude::ScalarAdjust(Operand::B, _))) {
            return Ok(None);
        }
        if k > ex.scratch.k {
            return Err(Error::Mem { knob: "MemCfg::scratch_cts", value: ex.scratch.k, msg: format!("operand copy of {k} cts") });
        }
        let kfull = ex.scratch.k;
        ex.scratch.k = k;
        let mut t = Track { meta: b_meta };
        let r = if self.cfg.out_of_place {
            // the preludes read `b` where it is (an out-of-place rescale into the scratch copy)
            self.run_pre_from(ctx, &ex.compute, &mut ex.scratch, Some(b_ref), &mut t, pre, Operand::B)
        } else {
            let top = self.top(ctx.shape, &b_meta)?;
            Self::copy_ct(ctx, &ex.compute, ex.scratch.w(), b_ref, k, top).and_then(|_| self.run_pre(ctx, &ex.compute, &mut ex.scratch, &mut t, pre, Operand::B).map(|_| ex.scratch.r()))
        };
        ex.scratch.k = kfull;
        Ok(Some((r?, t.meta)))
    }

    /// Operand A into `out`: copy (when the op is out of place) and run A's preludes there.
    fn prep_a<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        out: &mut Ct<'_, W>,
        a: Option<&Ct<'_, W>>,
        pre: &[Prelude],
    ) -> Result<Track> {
        let meta = match a {
            Some(a) => {
                Self::check_k("op", out.k(), a.k())?;
                let top = self.top(ctx.shape, &a.meta)?;
                Self::copy_ct(ctx, s, out.buf.w(), a.buf.r(), a.k(), top)?;
                a.meta
            }
            None => out.meta,
        };
        let mut t = Track { meta };
        self.run_pre(ctx, s, &mut out.buf, &mut t, pre, Operand::A)?;
        Ok(t)
    }

    /// Operand A of an op whose kernel can read its input from another buffer than `out`: no copy when
    /// the op is out of place and A has no data prelude (the kernel reads `a`), an out-of-place rescale into `out`
    /// for a leading Rescale prelude, copy + preludes otherwise. Returns the view the kernel reads A from.
    fn prep_a_view<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        out: &mut Ct<'_, W>,
        a: Option<&Ct<'_, W>>,
        pre: &[Prelude],
    ) -> Result<(Track, PolyRef)> {
        let Some(a) = a else {
            let mut t = Track { meta: out.meta };
            self.run_pre(ctx, s, &mut out.buf, &mut t, pre, Operand::A)?;
            return Ok((t, out.buf.r()));
        };
        Self::check_k("op", out.k(), a.k())?;
        if !self.cfg.out_of_place {
            let t = self.prep_a(ctx, s, out, Some(a), pre)?;
            return Ok((t, out.buf.r()));
        }
        let mut t = Track { meta: a.meta };
        let v = self.run_pre_from(ctx, s, &mut out.buf, Some(a.buf.r()), &mut t, pre, Operand::A)?;
        Ok((t, v))
    }

    fn finish(out: &mut Ct<'_, W>, r: &Recipe, t: &Track) -> Result<()> {
        if t.meta.level != r.out.level {
            return Err(shape("recipe", format!("preludes left level {} but the recipe's output is at {}", t.meta.level, r.out.level)));
        }
        out.meta = r.out;
        Ok(())
    }

    // ── additive ─────────────────────────────────────────────────────────────────────────────────────────────────

    fn add_like<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        ex: &mut Executor<'_, W>,
        sh: &Shadow,
        out: &mut Ct<'_, W>,
        a: Option<&Ct<'_, W>>,
        b: &Ct<'_, W>,
        sub: bool,
    ) -> Result<()> {
        let am = a.map_or(out.meta, |a| a.meta);
        let r = if sub { sh.sub(&am, &b.meta)? } else { sh.add(&am, &b.meta)? };
        Self::check_k("add", out.k(), b.k())?;
        let bp = self.prep_b(ctx, ex, b.buf.r(), b.meta, b.k(), &r.pre)?;
        let s = &ex.compute;
        let (t, av) = self.prep_a_view(ctx, s, out, a, &r.pre)?;
        let top = self.top(ctx.shape, &t.meta)?;
        let bref = bp.map_or(b.buf.r(), |x| x.0);
        let o = out.buf.w();
        Self::ew(ctx, s, "ew_add", o, av, bref, rows_q(&ctx.lay, top), out.k(), 2, sub, (std::ptr::null(), std::ptr::null()))?;
        Self::finish(out, &r, &t)
    }

    /// `out[j] = a[j] + b[j]` (`Ciphertext::add`).
    pub fn add<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut [Ct<'_, W>], a: &[&Ct<'_, W>], b: &[&Ct<'_, W>]) -> Result<()> {
        lens("add", out.len(), &[a.len(), b.len()])?;
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            self.add_like(ctx, ex, sh, o, Some(a), b, false)?;
        }
        Ok(())
    }
    /// `out[j] = a[j] - b[j]`.
    pub fn sub<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut [Ct<'_, W>], a: &[&Ct<'_, W>], b: &[&Ct<'_, W>]) -> Result<()> {
        lens("sub", out.len(), &[a.len(), b.len()])?;
        for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
            self.add_like(ctx, ex, sh, o, Some(a), b, true)?;
        }
        Ok(())
    }
    /// `a[j] += b[j]`.
    pub fn add_inplace<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, a: &mut [Ct<'_, W>], b: &[&Ct<'_, W>]) -> Result<()> {
        lens("add_inplace", a.len(), &[b.len()])?;
        for (o, b) in a.iter_mut().zip(b) {
            self.add_like(ctx, ex, sh, o, None, b, false)?;
        }
        Ok(())
    }
    /// `a[j] -= b[j]`.
    pub fn sub_inplace<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, a: &mut [Ct<'_, W>], b: &[&Ct<'_, W>]) -> Result<()> {
        lens("sub_inplace", a.len(), &[b.len()])?;
        for (o, b) in a.iter_mut().zip(b) {
            self.add_like(ctx, ex, sh, o, None, b, true)?;
        }
        Ok(())
    }

    /// `x += x` (`sub`: `x -= x`) when its recipe has no prelude (both operands are one ciphertext): the kernel reads
    /// `x` as both operands (element-wise in place), the add `add_inplace(x, &[copy of x])` makes; false (nothing
    /// issued) when the recipe has preludes.
    pub fn add_self_inplace<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, x: &mut Ct<'_, W>, sub: bool) -> Result<bool> {
        let r = if sub { sh.sub(&x.meta, &x.meta)? } else { sh.add(&x.meta, &x.meta)? };
        if !r.pre.is_empty() {
            return Ok(false);
        }
        let t = Track { meta: x.meta };
        let top = self.top(ctx.shape, &t.meta)?;
        let o = x.buf.w();
        Self::ew(ctx, &ex.compute, "ew_add", o, o, o, rows_q(&ctx.lay, top), x.k(), 2, sub, (std::ptr::null(), std::ptr::null()))?;
        Self::finish(x, &r, &t)?;
        Ok(true)
    }

    /// `out[j] = a[j] + c[j]` (`addScalar`: the constant at the ciphertext's top and degree, no level change).
    pub fn add_scalar<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut [Ct<'_, W>], a: &[&Ct<'_, W>], c: &[f64]) -> Result<()> {
        lens("add_scalar", out.len(), &[a.len(), c.len()])?;
        for ((o, a), &c) in out.iter_mut().zip(a).zip(c) {
            self.add_scalar1(ctx, &ex.compute, sh, o, Some(a), c)?;
        }
        Ok(())
    }
    pub fn add_scalar_inplace<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, a: &mut [Ct<'_, W>], c: &[f64]) -> Result<()> {
        lens("add_scalar_inplace", a.len(), &[c.len()])?;
        for (o, &c) in a.iter_mut().zip(c) {
            self.add_scalar1(ctx, &ex.compute, sh, o, None, c)?;
        }
        Ok(())
    }
    fn add_scalar1<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, sh: &Shadow, out: &mut Ct<'_, W>, a: Option<&Ct<'_, W>>, c: f64) -> Result<()> {
        let am = a.map_or(out.meta, |a| a.meta);
        let r = sh.add_scalar(&am, c)?;
        let t = self.prep_a(ctx, s, out, a, &r.pre)?;
        let top = self.top(ctx.shape, &t.meta)?;
        if let Some(pc_shadow::Consts::Add(rows)) = &r.consts {
            let k = self.ring.push_plain(s, rows)?;
            let args = AddConstArgs { x: out.buf.w(), k, pr: ctx.pr(), n: (top + 1) as i32, kk: out.k() as i32 };
            // SAFETY: k cts of the context layout, rows 0..=top; k is a ring slot written earlier on this stream
            launch_result("add_const", unsafe { (ctx.table.add_const)(&args, s.raw()) })?;
        } else if c != 0.0 {
            return Err(shape("add_scalar", "the Shadow has no scale tables (no constant rows)"));
        }
        Self::finish(out, &r, &t)
    }

    /// `out[j] = a[j] + pt[j]` (`Ciphertext::addPt`; the plaintext broadcast over the batch).
    pub fn add_pt<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut [Ct<'_, W>], a: &[&Ct<'_, W>], pt: &[Pt<'_>]) -> Result<()> {
        lens("add_pt", out.len(), &[a.len(), pt.len()])?;
        for ((o, a), p) in out.iter_mut().zip(a).zip(pt) {
            self.add_pt1(ctx, ex, sh, o, Some(a), p)?;
        }
        Ok(())
    }
    pub fn add_pt_inplace<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, a: &mut [Ct<'_, W>], pt: &[Pt<'_>]) -> Result<()> {
        lens("add_pt_inplace", a.len(), &[pt.len()])?;
        for (o, p) in a.iter_mut().zip(pt) {
            self.add_pt1(ctx, ex, sh, o, None, p)?;
        }
        Ok(())
    }
    fn add_pt1<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, a: Option<&Ct<'_, W>>, pt: &Pt<'_>) -> Result<()> {
        let am = a.map_or(out.meta, |a| a.meta);
        let r = sh.add_pt(&am, &pt.meta)?;
        let pr = self.pt_operand(ctx, ex, pt, &r.pre)?;
        let s = &ex.compute;
        let (t, av) = self.prep_a_view(ctx, s, out, a, &r.pre)?;
        let top = self.top(ctx.shape, &t.meta)?;
        let o = out.buf.w();
        if av.base != o.base {
            // only part 0 gets the plaintext: part 1 is copied
            let c1 = |r: PolyRef| PolyRef { base: (r.base as *mut W).wrapping_add(r.part_stride as usize) as *mut c_void, ..r };
            Self::ew(ctx, s, "ew_copy", c1(o), c1(av), c1(av), rows_q(&ctx.lay, top), out.k(), 1, false, (std::ptr::null(), std::ptr::null()))?;
        }
        Self::ew(ctx, s, "ew_add", o, av, pr, rows_q(&ctx.lay, top), out.k(), 1, false, (std::ptr::null(), std::ptr::null()))?;
        Self::finish(out, &r, &t)
    }

    /// A plaintext operand after its B preludes (on a scratch copy, broadcast at stride 0), or the rows as they are.
    fn pt_operand<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, pt: &Pt<'_>, pre: &[Prelude]) -> Result<PolyRef> {
        let m = CtMeta { level: pt.meta.level, deg: pt.meta.deg, nf: pt.meta.nf, slots: 0, tag: pt.meta.tag };
        // both parts of the copy read the plaintext, so the rescale of the copy works on defined words
        Ok(match self.prep_b(ctx, ex, pt.poly(), m, 1, pre)? {
            Some((r, _)) => PolyRef { ct_stride: 0, ..r },
            None => pt.poly(),
        })
    }

    // ── multiplicative ───────────────────────────────────────────────────────────────────────────────────────────

    /// `out[j] = a[j] * c[j]` (`multScalar`; a complex scalar `re + i im` is `re * a + im * (X^{N/2} a)`, both
    /// scalars as ElemForEvalMult rows at the operand's top, one wsum launch).
    pub fn mult_scalar<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut [Ct<'_, W>], a: &[&Ct<'_, W>], c: &[Complex]) -> Result<()> {
        lens("mult_scalar", out.len(), &[a.len(), c.len()])?;
        for ((o, a), &c) in out.iter_mut().zip(a).zip(c) {
            self.mult_scalar1(ctx, ex, sh, o, Some(a), c)?;
        }
        Ok(())
    }
    pub fn mult_scalar_inplace<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, a: &mut [Ct<'_, W>], c: &[Complex]) -> Result<()> {
        lens("mult_scalar_inplace", a.len(), &[c.len()])?;
        for (o, &c) in a.iter_mut().zip(c) {
            self.mult_scalar1(ctx, ex, sh, o, None, c)?;
        }
        Ok(())
    }
    fn mult_scalar1<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, a: Option<&Ct<'_, W>>, c: Complex) -> Result<()> {
        let am = a.map_or(out.meta, |a| a.meta);
        let mut r = sh.mult_scalar(&am, c.re)?;
        if c.im != 0.0 {
            // a complex scalar mixes the real and imaginary lanes
            if r.out.tag.field != tag::F_UNKNOWN {
                r.out.tag = tag::with_field(&r.out.tag, tag::F_COMPLEX);
            }
        }
        let (t, av) = self.prep_a_view(ctx, &ex.compute, out, a, &r.pre)?;
        let top = self.top(ctx.shape, &t.meta)?;
        let s = &ex.compute;
        let o = out.buf.w();
        if c.im == 0.0 {
            let rows = match &r.consts {
                Some(pc_shadow::Consts::Mult(rows)) => rows.clone(),
                _ => ctx.scale.elem_for_eval_mult(top as i32, c.re, -1)?,
            };
            let sc = self.ring.push_rows(s, &self.primes, &[&rows])?;
            Self::ew(ctx, s, "ew_scale", o, av, av, rows_q(&ctx.lay, top), out.k(), 2, false, sc)?;
        } else {
            let k = out.k();
            if k > ex.scratch.k {
                return Err(Error::Mem { knob: "MemCfg::scratch_cts", value: ex.scratch.k, msg: format!("complex scalar of {k} cts") });
            }
            let re = ctx.scale.elem_for_eval_mult(top as i32, c.re, -1)?;
            let im = ctx.scale.elem_for_eval_mult(top as i32, c.im, -1)?;
            let tmp = ex.scratch.w();
            Self::mul_table(ctx, s, tmp, av, self.mono.vptr(), top + 1, k)?;
            let (w, ws) = self.ring.push_rows(s, &self.primes, &[&re, &im])?;
            let mut src = [PolyRef::default(); WSUM_MAX];
            src[0] = av;
            src[1] = tmp;
            let args = WsumArgs { out: o, src, w, ws, pr: ctx.pr(), nsrc: 2, rowstride: self.primes.len() as i32, n: (top + 1) as i32, k: k as i32 };
            // SAFETY: element-wise per (ct, row, i): out aliases src[0] but each thread reads its sources before
            // writing the same index
            launch_result("wsum", unsafe { (ctx.table.wsum)(&args, s.raw()) })?;
        }
        Self::finish(out, &r, &t)
    }

    /// `out[j] = -a[j]` (`EvalNegate` on the GPU = `multScalar(-1.0)`: costs the pending rescale, degree 2).
    pub fn negate<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut [Ct<'_, W>], a: &[&Ct<'_, W>]) -> Result<()> {
        lens("negate", out.len(), &[a.len()])?;
        for (o, a) in out.iter_mut().zip(a) {
            let r = sh.negate(&a.meta)?;
            let s = &ex.compute;
            let (t, av) = self.prep_a_view(ctx, s, o, Some(a), &r.pre)?;
            let top = self.top(ctx.shape, &t.meta)?;
            if let Some(pc_shadow::Consts::Mult(rows)) = &r.consts {
                let sc = self.ring.push_rows(s, &self.primes, &[rows])?;
                let ob = o.buf.w();
                Self::ew(ctx, s, "ew_scale", ob, av, av, rows_q(&ctx.lay, top), o.k(), 2, false, sc)?;
            } else {
                // levels-only Shadow (FakeNegateFree or no tables): -x = (p - 1) x
                let m1: Vec<u64> = self.primes.iter().map(|p| p - 1).collect();
                let sc = self.ring.push_rows(s, &self.primes, &[&m1])?;
                let ob = o.buf.w();
                Self::ew(ctx, s, "ew_scale", ob, av, av, rows_q(&ctx.lay, top), o.k(), 2, false, sc)?;
            }
            Self::finish(o, &r, &t)?;
        }
        Ok(())
    }

    /// `out[j] = a[j] * pt[j]` (`Ciphertext::multPt`: rescale first, the plaintext adjusted on a copy).
    pub fn mult_pt<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut [Ct<'_, W>], a: &[&Ct<'_, W>], pt: &[Pt<'_>]) -> Result<()> {
        lens("mult_pt", out.len(), &[a.len(), pt.len()])?;
        for ((o, a), p) in out.iter_mut().zip(a).zip(pt) {
            self.mult_pt1(ctx, ex, sh, o, Some(a), p)?;
        }
        Ok(())
    }
    pub fn mult_pt_inplace<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, a: &mut [Ct<'_, W>], pt: &[Pt<'_>]) -> Result<()> {
        lens("mult_pt_inplace", a.len(), &[pt.len()])?;
        for (o, p) in a.iter_mut().zip(pt) {
            self.mult_pt1(ctx, ex, sh, o, None, p)?;
        }
        Ok(())
    }
    fn mult_pt1<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, a: Option<&Ct<'_, W>>, pt: &Pt<'_>) -> Result<()> {
        let am = a.map_or(out.meta, |a| a.meta);
        let r = sh.mult_pt(&am, &pt.meta)?;
        let pr = self.pt_operand(ctx, ex, pt, &r.pre)?;
        let s = &ex.compute;
        let (t, av) = self.prep_a_view(ctx, s, out, a, &r.pre)?;
        let top = self.top(ctx.shape, &t.meta)?;
        let o = out.buf.w();
        Self::mul_table(ctx, s, o, av, pr.base, top + 1, out.k())?;
        Self::finish(out, &r, &t)
    }

    /// The add / sub recipe of `mult_pt_add` (the product as operand A when `product_first`).
    fn mac_recipes(sh: &Shadow, a: &CtMeta, pt: &PtMeta, y: &CtMeta, sub: bool, product_first: bool) -> Result<(Recipe, Recipe)> {
        let r1 = sh.mult_pt(a, pt)?;
        let (x, z) = if product_first { (r1.out, *y) } else { (*y, r1.out) };
        let r2 = if sub { sh.sub(&x, &z)? } else { sh.add(&x, &z)? };
        Ok((r1, r2))
    }

    /// Whether `mult_pt_add` runs `y +- a * pt` as one pass (metadata only, a bind-time check): the add's recipe has
    /// no prelude and the product's has none on the plaintext. With preludes on `a`, `out` must not alias `y`.
    pub fn mult_pt_add_fusable(sh: &Shadow, a: &CtMeta, pt: &PtMeta, y: &CtMeta, sub: bool, product_first: bool) -> Result<bool> {
        let (r1, r2) = Self::mac_recipes(sh, a, pt, y, sub, product_first)?;
        let on_pt = r1.pre.iter().any(|p| matches!(p, Prelude::Rescale(Operand::B) | Prelude::DropTo(Operand::B, _) | Prelude::ScalarAdjust(Operand::B, _)));
        Ok(r2.pre.is_empty() && !on_pt)
    }

    /// `out = y + a * pt` (`sub`: `y - a * pt`, or `a * pt - y` when `product_first`): exactly `mult_pt` into a
    /// temporary, then `add` / `sub` of it with `y` (the product as the add's operand A when `product_first`), as one
    /// pass (the plaintext products of BSGS baby sums, consumed once by an add). Needs `mult_pt_add_fusable`; `a`'s
    /// preludes run into `out` as in `mult_pt`.
    #[allow(clippy::too_many_arguments)]
    pub fn mult_pt_add<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        ex: &mut Executor<'_, W>,
        sh: &Shadow,
        out: &mut Ct<'_, W>,
        a: &Ct<'_, W>,
        pt: &Pt<'_>,
        y: &Ct<'_, W>,
        sub: bool,
        product_first: bool,
    ) -> Result<()> {
        if !Self::mult_pt_add_fusable(sh, &a.meta, &pt.meta, &y.meta, sub, product_first)? {
            return Err(shape("mult_pt_add", "the add has preludes or the plaintext needs one: run mult_pt then add"));
        }
        let (r1, r2) = Self::mac_recipes(sh, &a.meta, &pt.meta, &y.meta, sub, product_first)?;
        Self::check_k("mult_pt_add", out.k(), y.k())?;
        if !r1.pre.is_empty() && out.buf.r().base == y.buf.r().base {
            return Err(shape("mult_pt_add", "the product's preludes run in `out`, which must not alias y"));
        }
        let s = &ex.compute;
        let (t, av) = self.prep_a_view(ctx, s, out, Some(a), &r1.pre)?;
        if t.meta.level != r1.out.level {
            return Err(shape("mult_pt_add", format!("preludes left level {} but the product is at {}", t.meta.level, r1.out.level)));
        }
        let top = self.top(ctx.shape, &t.meta)?;
        let m = MulTableArgs { out: out.buf.w(), inp: av, t: pt.poly().base, pr: ctx.pr(), n: (top + 1) as i32, k: out.k() as i32 };
        let args = MulAddArgs { m, y: y.buf.r(), sub: if !sub { 0 } else if product_first { 2 } else { 1 }, pad: 0 };
        // SAFETY: k cts of the context layout over rows 0..=top (the plaintext broadcast); element-wise, so out may
        // alias y or a's view (each thread reads its operands before writing the same index)
        launch_result("mul_add", unsafe { (ctx.table.mul_add)(&args, s.raw()) })?;
        out.meta = r2.out;
        Ok(())
    }

    /// Whether `mult_pt_add_inplace` runs: `mult_pt_add_fusable` and no prelude on `a` either (it would run in `acc`).
    pub fn mult_pt_add_inplace_fusable(sh: &Shadow, a: &CtMeta, pt: &PtMeta, acc: &CtMeta, sub: bool, product_first: bool) -> Result<bool> {
        let (r1, _) = Self::mac_recipes(sh, a, pt, acc, sub, product_first)?;
        Ok(r1.pre.is_empty() && Self::mult_pt_add_fusable(sh, a, pt, acc, sub, product_first)?)
    }

    /// In place: `acc = acc + a * pt` (`sub`: `acc - a * pt`, or `a * pt - acc` when `product_first`), `mult_pt_add`
    /// with out = y = acc (an add landing in its other operand's slot); the same words and output meta. Needs
    /// `mult_pt_add_inplace_fusable`.
    #[allow(clippy::too_many_arguments)]
    pub fn mult_pt_add_inplace<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        ex: &mut Executor<'_, W>,
        sh: &Shadow,
        acc: &mut Ct<'_, W>,
        a: &Ct<'_, W>,
        pt: &Pt<'_>,
        sub: bool,
        product_first: bool,
    ) -> Result<()> {
        if !Self::mult_pt_add_inplace_fusable(sh, &a.meta, &pt.meta, &acc.meta, sub, product_first)? {
            return Err(shape("mult_pt_add_inplace", "a prelude on a, the plaintext or the add: run mult_pt then add"));
        }
        let (r1, r2) = Self::mac_recipes(sh, &a.meta, &pt.meta, &acc.meta, sub, product_first)?;
        Self::check_k("mult_pt_add_inplace", acc.k(), a.k())?;
        if a.meta.level != r1.out.level {
            return Err(shape("mult_pt_add_inplace", format!("a at level {} but the product is at {}", a.meta.level, r1.out.level)));
        }
        let top = self.top(ctx.shape, &a.meta)?;
        let y = acc.buf.r();
        let m = MulTableArgs { out: acc.buf.w(), inp: a.buf.r(), t: pt.poly().base, pr: ctx.pr(), n: (top + 1) as i32, k: acc.k() as i32 };
        let args = MulAddArgs { m, y, sub: if !sub { 0 } else if product_first { 2 } else { 1 }, pad: 0 };
        // SAFETY: as in mult_pt_add; out == y is the element-wise in-place form (each thread reads before it writes)
        launch_result("mul_add", unsafe { (ctx.table.mul_add)(&args, ex.compute.raw()) })?;
        acc.meta = r2.out;
        Ok(())
    }

    /// The output metadata of `mult_pt_add_chain` when it runs as one pass: the head product (if any) and every pair
    /// take no prelude (none on the operand, the plaintext or the add), every product sits at one level; None otherwise.
    pub fn mult_pt_add_chain_meta(sh: &Shadow, head: Option<(&CtMeta, &PtMeta)>, y: Option<&CtMeta>, terms: &[(&CtMeta, &PtMeta, bool)]) -> Result<Option<CtMeta>> {
        let (mut m, level) = match (head, y) {
            (Some((a, p)), None) => {
                let r = sh.mult_pt(a, p)?;
                if !r.pre.is_empty() || r.out.level != a.level {
                    return Ok(None);
                }
                (r.out, a.level)
            }
            (None, Some(y)) => (*y, y.level),
            _ => return Ok(None),
        };
        for &(a, p, pf) in terms {
            if a.level != level {
                return Ok(None);
            }
            let (r1, r2) = Self::mac_recipes(sh, a, p, &m, false, pf)?;
            if !r1.pre.is_empty() || !r2.pre.is_empty() || r1.out.level != level || r2.out.level != level {
                return Ok(None);
            }
            m = r2.out;
        }
        Ok(Some(m))
    }

    /// `out = x0 * pt0 + sum_j a_j * pt_j` (`head` = (x0, pt0)) or `out = y + sum_j a_j * pt_j` (`y`: its rows and
    /// metadata; it may be `out` itself): a product and the chain of `mult_pt_add`s summing onto it (no subtraction;
    /// `product_first` orders each add's operands) in launches of up to 8 terms, the products summed in the double word
    /// and reduced once. The same words and metadata as the steps one by one. Needs `mult_pt_add_chain_meta`; `out`
    /// must not be any term's operand.
    #[allow(clippy::too_many_arguments)]
    pub fn mult_pt_add_chain<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        ex: &mut Executor<'_, W>,
        sh: &Shadow,
        out: &mut Ct<'_, W>,
        head: Option<(&Ct<'_, W>, &Pt<'_>)>,
        y: Option<(PolyRef, CtMeta)>,
        terms: &[(&Ct<'_, W>, &Pt<'_>, bool)],
    ) -> Result<()> {
        let tm: Vec<(&CtMeta, &PtMeta, bool)> = terms.iter().map(|(a, p, pf)| (&a.meta, &p.meta, *pf)).collect();
        let m = Self::mult_pt_add_chain_meta(sh, head.map(|(a, p)| (&a.meta, &p.meta)), y.as_ref().map(|(_, m)| m), &tm)?
            .ok_or_else(|| shape("mult_pt_add_chain", "a product or an add takes a prelude: run the steps one by one"))?;
        let k = out.k();
        let ob = out.buf.r().base;
        for (a, _, _) in terms {
            Self::check_k("mult_pt_add_chain", a.k(), k)?;
            if a.buf.r().base == ob {
                return Err(shape("mult_pt_add_chain", "the sum lands on a term's operand"));
            }
        }
        if let Some((a, _)) = head {
            Self::check_k("mult_pt_add_chain", a.k(), k)?;
        }
        let top = self.top(ctx.shape, &m)?;
        let xs: Vec<(PolyRef, *const c_void)> = head.into_iter().map(|(a, p)| (a.buf.r(), p.rows)).chain(terms.iter().map(|(a, p, _)| (a.buf.r(), p.rows))).collect();
        // lazy: 8 products of the largest prime's residues fit the double word
        let bits = 8 * std::mem::size_of::<W>() as u32;
        let pm = self.primes.iter().take(top + 1).copied().max().unwrap_or(0).saturating_sub(1) as u128;
        let lazy = pm.checked_mul(pm).and_then(|x| x.checked_mul(8)).is_some_and(|x| bits >= 64 || x < 1u128 << (2 * bits));
        let s = &ex.compute;
        let mut yr = y.map(|(r, _)| r).unwrap_or_default();
        for c in xs.chunks(8) {
            let mut a = MulAddNArgs { out: out.buf.w(), y: yr, pr: ctx.pr(), n: (top + 1) as i32, k: k as i32, nterm: c.len() as i32, lazy: lazy as i32, ..Default::default() };
            for (j, &(x, t)) in c.iter().enumerate() {
                a.x[j] = x;
                a.t[j] = t;
            }
            // SAFETY: k cts of the context layout over rows 0..=top (the plaintexts broadcast); element-wise, so out may
            // alias y or the head's operand (each thread reads its operands before writing the same index); a later
            // launch adds onto out, which no term reads
            launch_result("mul_add_n", unsafe { (ctx.table.mul_add_n)(&a, s.raw()) })?;
            yr = out.buf.r();
        }
        out.meta = m;
        Ok(())
    }

    /// `out[j] = i * a[j]`: the monomial X^{N/2} (level and degree kept; exact).
    pub fn mult_i<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut [Ct<'_, W>], a: &[&Ct<'_, W>]) -> Result<()> {
        lens("mult_i", out.len(), &[a.len()])?;
        for (o, a) in out.iter_mut().zip(a) {
            Self::check_k("mult_i", o.k(), a.k())?;
            let r = sh.mult_i(&a.meta);
            let top = self.top(ctx.shape, &a.meta)?;
            Self::mul_table(ctx, &ex.compute, o.buf.w(), a.buf.r(), self.mono.vptr(), top + 1, a.k())?;
            o.meta = r.out;
        }
        Ok(())
    }
    pub fn mult_i_inplace<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, a: &mut [Ct<'_, W>]) -> Result<()> {
        for o in a.iter_mut() {
            let r = sh.mult_i(&o.meta);
            let top = self.top(ctx.shape, &o.meta)?;
            let b = o.buf.w();
            Self::mul_table(ctx, &ex.compute, b, b, self.mono.vptr(), top + 1, o.k())?;
            o.meta = r.out;
        }
        Ok(())
    }

    // ── i * a added ──────────────────────────────────────────────────────────────────────────────────────────────

    /// The add / sub recipe of `mult_i_add` (the product as operand A when `product_first`).
    fn iadd_recipe(sh: &Shadow, a: &CtMeta, y: &CtMeta, sub: bool, product_first: bool) -> Result<Recipe> {
        let m = sh.mult_i(a).out;
        let (x, z) = if product_first { (m, *y) } else { (*y, m) };
        Ok(if sub { sh.sub(&x, &z)? } else { sh.add(&x, &z)? })
    }

    /// Whether `mult_i_add` runs `y +- i a` as one pass: the add's recipe takes no prelude but limb drops.
    pub fn mult_i_add_fusable(sh: &Shadow, a: &CtMeta, y: &CtMeta, sub: bool, product_first: bool) -> Result<bool> {
        Ok(Self::iadd_recipe(sh, a, y, sub, product_first)?.pre.iter().all(|p| matches!(p, Prelude::DropTo(..))))
    }

    /// `out = y + i a` (`sub`: `y - i a`, or `i a - y` when `product_first`): exactly `mult_i` into a temporary, then
    /// `add` / `sub` of it with `y`, as one pass (`mul_add` with the X^{N/2} rows `mult_i` multiplies by). `a`, `y`:
    /// rows, metadata, batch size (`out` may share either's rows). Needs `mult_i_add_fusable`.
    #[allow(clippy::too_many_arguments)]
    pub fn mult_i_add<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, a: (PolyRef, CtMeta, usize), y: (PolyRef, CtMeta, usize), sub: bool, product_first: bool) -> Result<()> {
        let r = Self::iadd_recipe(sh, &a.1, &y.1, sub, product_first)?;
        if r.pre.iter().any(|p| !matches!(p, Prelude::DropTo(..))) {
            return Err(shape("mult_i_add", "the add takes a data prelude: run mult_i then add"));
        }
        let k = out.k();
        if a.2 != k || y.2 != k {
            return Err(shape("mult_i_add", "operands and output of different batch sizes"));
        }
        let top = self.top(ctx.shape, &r.out)?;
        let m = MulTableArgs { out: out.buf.w(), inp: a.0, t: self.mono.vptr(), pr: ctx.pr(), n: (top + 1) as i32, k: k as i32 };
        let args = MulAddArgs { m, y: y.0, sub: if !sub { 0 } else if product_first { 2 } else { 1 }, pad: 0 };
        // SAFETY: k cts of the context layout over rows 0..=top for out, a and y (the monomial rows cover every Q row);
        // element-wise, so out may share a's or y's rows (each thread reads its operands before writing the same index)
        launch_result("mul_add", unsafe { (ctx.table.mul_add)(&args, ex.compute.raw()) })?;
        out.meta = r.out;
        Ok(())
    }

    // ── affine groups ────────────────────────────────────────────────────────────────────────────────────────────

    /// The output metadata of `affine` when it runs as one pass: every step's recipe (the op's own, on the metadata the
    /// steps before it leave) takes element-wise preludes only (limb drops, scalar adjusts not folded into a rescale),
    /// except on at most one operand that is a group source (its preludes, a rescale among them, run into the
    /// executor's scratch first), and a constant add has its constant rows; None otherwise.
    pub fn affine_meta(sh: &Shadow, srcs: &[CtMeta], steps: &[AffStep]) -> Result<Option<CtMeta>> {
        let mut vals: Vec<CtMeta> = Vec::with_capacity(steps.len());
        let get = |r: AffRef, vals: &[CtMeta]| match r {
            AffRef::Src(i) => srcs.get(i as usize).copied(),
            AffRef::Val(i) => vals.get(i as usize).copied(),
        };
        let mut mats = 0;
        for st in steps {
            let Some(a) = get(st.a, &vals) else { return Ok(None) };
            let b = match (st.op, st.b) {
                (AffOp::Add | AffOp::Sub, Some(b)) => match get(b, &vals) {
                    Some(m) => Some(m),
                    None => return Ok(None),
                },
                (AffOp::Add | AffOp::Sub, None) => return Ok(None),
                _ => None,
            };
            let Some(r) = Self::aff_recipe(sh, st.op, &a, b.as_ref())? else { return Ok(None) };
            for (who, x) in [(Operand::A, Some(st.a)), (Operand::B, st.b)] {
                let Some(x) = x else { continue };
                if r.pre.iter().any(|p| matches!(p, Prelude::Rescale(o) if *o == who)) {
                    mats += 1;
                    if mats > 1 || !matches!(x, AffRef::Src(_)) {
                        return Ok(None);
                    }
                }
            }
            vals.push(r.out);
        }
        Ok(vals.last().copied())
    }

    /// The recipe of one affine step on its operands' metadata; None when a constant add has no constant rows.
    fn aff_recipe(sh: &Shadow, op: AffOp, a: &CtMeta, b: Option<&CtMeta>) -> Result<Option<Recipe>> {
        Ok(Some(match op {
            AffOp::MultConst(c) => sh.mult_scalar(a, c)?,
            AffOp::Negate => sh.negate(a)?,
            AffOp::AddConst(c) => {
                let r = sh.add_scalar(a, c)?;
                if c != 0.0 && !matches!(r.consts, Some(pc_shadow::Consts::Add(_))) {
                    return Ok(None);
                }
                r
            }
            AffOp::Add | AffOp::Sub => {
                let b = b.ok_or_else(|| shape("affine", "add without operand b"))?;
                if op == AffOp::Sub {
                    sh.sub(a, b)?
                } else {
                    sh.add(a, b)?
                }
            }
        }))
    }

    /// The last step of an affine group (constant products, negations, constant adds, adds and subs, each value but the
    /// last read only by a later step of the group) written to `out` in one pass over the sources: per prime, the
    /// value is sum_s w_s x_s (+ k on part 0) with the weights and constant composed from the steps' own constant
    /// rows (their scalar-adjust preludes' too) mod the prime; every op is exact mod the prime and every kernel leaves
    /// residues in [0, p), so the words are those of the steps run one by one. The one source operand whose preludes
    /// hold a rescale has them run first, as the op would (`run_pre_from`, into the executor's scratch). Needs
    /// `affine_meta`; `srcs`: each source's rows, metadata and batch size (`out` may share a source's rows).
    pub fn affine<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, srcs: &[(PolyRef, CtMeta, usize)], steps: &[AffStep]) -> Result<()> {
        let np = self.primes.len();
        let k = out.k();
        if srcs.iter().any(|x| x.2 != k) {
            return Err(shape("affine", "sources and output of different batch sizes"));
        }
        let primes = self.primes.clone();
        let mul = |a: u64, b: u64, p: u64| ((a as u128 * b as u128) % p as u128) as u64;
        let scaled = |v: &mut AffVal, rows: &[u64]| {
            for (_, w) in v.w.iter_mut() {
                for (i, x) in w.iter_mut().enumerate() {
                    *x = mul(*x, rows.get(i).copied().unwrap_or(0) % primes[i], primes[i]);
                }
            }
            if let Some(kv) = v.k.as_mut() {
                for (i, x) in kv.iter_mut().enumerate() {
                    *x = mul(*x, rows.get(i).copied().unwrap_or(0) % primes[i], primes[i]);
                }
            }
        };
        // the materialized source (its preludes run into the scratch): view, metadata
        let mut mat: Option<(PolyRef, CtMeta)> = None;
        let nsrc = srcs.len() as u16;
        let mut vals: Vec<AffVal> = Vec::with_capacity(steps.len());
        for st in steps {
            let fetch = |r: AffRef, vals: &[AffVal]| -> Result<AffVal> {
                match r {
                    AffRef::Src(i) => {
                        let m = srcs.get(i as usize).ok_or_else(|| shape("affine", format!("source {i} of {}", srcs.len())))?.1;
                        Ok(AffVal { w: vec![(i, vec![1; np])], k: None, meta: m })
                    }
                    AffRef::Val(i) => vals.get(i as usize).cloned().ok_or_else(|| shape("affine", format!("value {i} before its step"))),
                }
            };
            let mut a = fetch(st.a, &vals)?;
            let mut b = match st.b {
                Some(x) if matches!(st.op, AffOp::Add | AffOp::Sub) => Some(fetch(x, &vals)?),
                _ => None,
            };
            let r = Self::aff_recipe(sh, st.op, &a.meta, b.as_ref().map(|v| &v.meta))?.ok_or_else(|| shape("affine", "a constant add without constant rows"))?;
            // each operand's preludes: element-wise ones on the affine form, a rescale (with what precedes it) by
            // `run_pre_from` on the source into the scratch, as the op runs its preludes
            for (who, x, v) in [(Operand::A, Some(st.a), Some(&mut a)), (Operand::B, st.b, b.as_mut())] {
                let (Some(x), Some(v)) = (x, v) else { continue };
                let mine: Vec<Prelude> = r.pre.iter().copied().filter(|p| matches!(p, Prelude::Rescale(o) | Prelude::DropTo(o, _) | Prelude::ScalarAdjust(o, _) if *o == who)).collect();
                if mine.iter().any(|p| matches!(p, Prelude::Rescale(_))) {
                    let AffRef::Src(i) = x else { return Err(shape("affine", "a rescale on a group value: run the steps one by one")) };
                    if mat.is_some() {
                        return Err(shape("affine", "two rescaled sources: run the steps one by one"));
                    }
                    if k > ex.scratch.k {
                        return Err(Error::Mem { knob: "MemCfg::scratch_cts", value: ex.scratch.k, msg: format!("rescaled source of {k} cts") });
                    }
                    let kfull = ex.scratch.k;
                    ex.scratch.k = k;
                    let mut t = Track { meta: srcs[i as usize].1 };
                    let view = self.run_pre_from(ctx, &ex.compute, &mut ex.scratch, Some(srcs[i as usize].0), &mut t, &r.pre, who);
                    ex.scratch.k = kfull;
                    mat = Some((view?, t.meta));
                    *v = AffVal { w: vec![(nsrc, vec![1; np])], k: None, meta: t.meta };
                    continue;
                }
                for p in mine {
                    match p {
                        Prelude::DropTo(_, l) => {
                            if l < v.meta.level {
                                return Err(shape("affine", format!("DropTo {l} above the operand's level {}", v.meta.level)));
                            }
                            v.meta.level = l;
                        }
                        Prelude::ScalarAdjust(_, c) => {
                            let top = top_limb(ctx.shape, v.meta.level)? as i32;
                            let rows = ctx.scale.elem_for_eval_mult(top, c, -1)?;
                            scaled(v, &rows);
                            v.meta.deg += 1;
                        }
                        Prelude::Rescale(_) => {}
                    }
                }
            }
            match st.op {
                AffOp::MultConst(c) => {
                    let top = top_limb(ctx.shape, a.meta.level)? as i32;
                    let rows = match &r.consts {
                        Some(pc_shadow::Consts::Mult(rows)) => rows.clone(),
                        _ => ctx.scale.elem_for_eval_mult(top, c, -1)?,
                    };
                    scaled(&mut a, &rows);
                }
                AffOp::Negate => {
                    let rows: Vec<u64> = match &r.consts {
                        Some(pc_shadow::Consts::Mult(rows)) => rows.clone(),
                        _ => primes.iter().map(|p| p - 1).collect(),
                    };
                    scaled(&mut a, &rows);
                }
                AffOp::AddConst(_) => {
                    if let Some(pc_shadow::Consts::Add(rows)) = &r.consts {
                        let kv = a.k.get_or_insert_with(|| vec![0; np]);
                        for (i, x) in kv.iter_mut().enumerate() {
                            *x = (*x + rows.get(i).copied().unwrap_or(0) % primes[i]) % primes[i];
                        }
                    }
                }
                AffOp::Add | AffOp::Sub => {
                    let b = b.take().ok_or_else(|| shape("affine", "add without operand b"))?;
                    let neg = |x: u64, p: u64| if x == 0 { 0 } else { p - x };
                    for (sb, wb) in b.w {
                        let wb: Vec<u64> = if st.op == AffOp::Sub { wb.iter().zip(&primes).map(|(&x, &p)| neg(x, p)).collect() } else { wb };
                        match a.w.iter().position(|t| t.0 == sb) {
                            Some(x) => a.w[x].1.iter_mut().zip(&wb).zip(&primes).for_each(|((x, &y), &p)| *x = (*x + y) % p),
                            None => a.w.push((sb, wb)),
                        }
                    }
                    if let Some(kb) = b.k {
                        let kb: Vec<u64> = if st.op == AffOp::Sub { kb.iter().zip(&primes).map(|(&x, &p)| neg(x, p)).collect() } else { kb };
                        let ka = a.k.get_or_insert_with(|| vec![0; np]);
                        ka.iter_mut().zip(&kb).zip(&primes).for_each(|((x, &y), &p)| *x = (*x + y) % p);
                    }
                }
            }
            a.meta = r.out;
            vals.push(a);
        }
        let v = vals.pop().ok_or_else(|| shape("affine", "no steps"))?;
        let top = top_limb(ctx.shape, v.meta.level)? as usize;
        // the sources (a weight of 0 on every live row reads nothing), the one sharing out's rows first (the first
        // launch writes out before a later launch would read it)
        let ob = out.buf.r().base;
        let view = |i: u16| if i < nsrc { srcs[i as usize].0 } else { mat.map(|m| m.0).unwrap_or_default() };
        let mut terms: Vec<(PolyRef, Vec<u64>)> = v.w.into_iter().filter(|(_, w)| w[..=top].iter().any(|&x| x != 0)).map(|(i, w)| (view(i), w)).collect();
        terms.sort_by_key(|t| t.0.base != ob);
        let s = &ex.compute;
        let o = out.buf.w();
        let ones = vec![1u64; np];
        let mut next = 0;
        let mut first = true;
        while first || next < terms.len() {
            let mut src = [PolyRef::default(); WSUM_MAX];
            let mut rows: Vec<&[u64]> = Vec::with_capacity(WSUM_MAX);
            if !first {
                src[0] = out.buf.r();
                rows.push(&ones);
            }
            while rows.len() < WSUM_MAX && next < terms.len() {
                src[rows.len()] = terms[next].0;
                rows.push(&terms[next].1);
                next += 1;
            }
            let (w, ws) = self.ring.push_rows(s, &primes, &rows)?;
            let args = WsumArgs { out: o, src, w, ws, pr: ctx.pr(), nsrc: rows.len() as i32, rowstride: np as i32, n: (top + 1) as i32, k: k as i32 };
            match (&v.k, first) {
                (Some(kv), true) => {
                    let kp = self.ring.push_plain(s, kv)?;
                    // SAFETY: k cts of the context layout over rows 0..=top for out and every source (sources hold their
                    // rows through every live level); element-wise per (ct, row, i): out may share a source's rows, each
                    // thread reads its sources before writing the same index; w / ws / kp are ring slots pushed above
                    launch_result("wsum_k", unsafe { (ctx.table.wsum_k)(&WsumKArgs { w: args, k: kp }, s.raw()) })?;
                }
                // SAFETY: as above
                _ => launch_result("wsum", unsafe { (ctx.table.wsum)(&args, s.raw()) })?,
            }
            first = false;
        }
        out.meta = v.meta;
        Ok(())
    }

    /// The tensor half of `a * b` (`Ciphertext::mult` before relinearization): the recipe's preludes, then
    /// `(a0 b0, a0 b1 + a1 b0, a1 b1)`; `out.c.meta` = the product's bookkeeping. Relinearization is `relin`'s.
    pub fn tensor<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Triple<'_, '_, W>, a: &Ct<'_, W>, b: &Ct<'_, W>) -> Result<()> {
        let r = sh.mult(&a.meta, &b.meta)?;
        Self::check_k("tensor", a.k(), b.k())?;
        let bp = self.prep_b(ctx, ex, b.buf.r(), b.meta, b.k(), &r.pre)?;
        let s = &ex.compute;
        let t = self.prep_a(ctx, s, out.c, Some(a), &r.pre)?;
        let top = self.top(ctx.shape, &t.meta)?;
        let bref = bp.map_or(b.buf.r(), |x| x.0);
        let x = out.c.buf.r();
        self.tensor_launch(ctx, s, out.c.buf.w(), Self::d2_of(out)?, &[(x, bref)], 0, top, out.c.k())?;
        Self::finish(out.c, &r, &t)
    }

    /// The tensor half of `a^2` (`Ciphertext::square`: rescale first).
    pub fn square_tensor<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Triple<'_, '_, W>, a: &Ct<'_, W>) -> Result<()> {
        let r = sh.square(&a.meta)?;
        let s = &ex.compute;
        let t = self.prep_a(ctx, s, out.c, Some(a), &r.pre)?;
        let top = self.top(ctx.shape, &t.meta)?;
        let x = out.c.buf.r();
        self.tensor_launch(ctx, s, out.c.buf.w(), Self::d2_of(out)?, &[(x, x)], 0, top, out.c.k())?;
        Self::finish(out.c, &r, &t)
    }

    /// Sum of tensors `sum_j a_j * b_j` (the tensor half of `mult_add_many` over ciphertext pairs, one relin later):
    /// every pair must share the bookkeeping (no preludes), `out.c.meta` = the product's.
    pub fn tensor_sum<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Triple<'_, '_, W>, a: &[&Ct<'_, W>], b: &[&Ct<'_, W>]) -> Result<()> {
        let (top, r) = self.sum_recipe(ctx, sh, a, b, "tensor_sum")?;
        let d2 = Self::d2_of(out)?;
        self.tensor_pairs(ctx, &ex.compute, out.c.buf.w(), d2, &Self::views(a, b), false, top, out.c.k())?;
        out.c.meta = r.out;
        Ok(())
    }

    /// `sum_j a_j * b_j` relinearized once (degree 2, rescale pending): the tensors accumulate (d2 too) in the
    /// key-switching workspace, then one `relin::relin_staged`. Pairs as `tensor_sum`.
    #[allow(clippy::too_many_arguments)]
    pub fn mult_sum_ab<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, kc: crate::rotate::KsCfg<'_, '_>, sh: &Shadow, key: &crate::ks::KeyGroup<'_>, out: &mut Ct<'_, W>, a: &[&Ct<'_, W>], b: &[&Ct<'_, W>]) -> Result<()> {
        let (top, r) = self.sum_recipe(ctx, sh, a, b, "mult_sum_ab")?;
        if a.iter().chain(b).any(|x| x.buf.seeds) {
            return Err(shape("mult_sum_ab", "seeded operands are read by mult_sum_many only"));
        }
        let k = out.k();
        if k > ex.ks.k_max || a.iter().chain(b).any(|x| x.k() != k) {
            return Err(shape("mult_sum_ab", format!("batch of {k} (k_max {}) with every operand of the same k", ex.ks.k_max)));
        }
        let d2 = crate::ks::View::of(&ex.ks.ext, 0).r();
        self.tensor_pairs(ctx, &ex.compute, out.buf.w(), d2, &Self::views(a, b), false, top, k)?;
        crate::relin::relin_staged(ctx, ex, kc, key, out, top)?;
        out.meta = r.out;
        Ok(())
    }

    /// Several `mult_sum`s in one pass: output g = `sum_j a[g][j] * b[g][j]` relinearized once (single ciphertexts, every
    /// group at the same level; groups may differ in length). The tensors run several outputs per launch, so an operand
    /// the groups share at the same j (a query, a corpus ciphertext) is read once; each group's d2 accumulates in part 1
    /// of its `d2s[g]` (scratch ciphertexts) and is relinearized from there. Seeded first operands (every one or none)
    /// have their c1 drawn in the tensor (`tensor_seeded`): up to `TSEED_OUT` consecutive groups per launch that share
    /// their second operands over the launch's pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn mult_sum_many<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, kc: crate::rotate::KsCfg<'_, '_>, sh: &Shadow, key: &crate::ks::KeyGroup<'_>, outs: &mut [&mut Ct<'_, W>], d2s: &mut [&mut Ct<'_, W>], a: &[Vec<&Ct<'_, W>>], b: &[Vec<&Ct<'_, W>>]) -> Result<()> {
        let g = outs.len();
        if g == 0 || a.len() != g || b.len() != g {
            return Err(shape("mult_sum_many", format!("{g} outputs, {} / {} operand groups", a.len(), b.len())));
        }
        let mut recipe = None;
        for i in 0..g {
            let (top, r) = self.sum_recipe(ctx, sh, &a[i], &b[i], "mult_sum_many")?;
            if recipe.as_ref().is_some_and(|(t, x): &(usize, Recipe)| *t != top || x.out != r.out) {
                return Err(shape("mult_sum_many", "every group at the same level"));
            }
            recipe = Some((top, r));
        }
        let (top, r) = recipe.expect("one group");
        let (seeded, packed) = (a[0][0].buf.seeds, a[0][0].buf.packed);
        if a.iter().flatten().any(|x| x.buf.seeds != seeded || x.buf.packed != packed) || b.iter().flatten().any(|x| x.buf.seeds) {
            return Err(shape("mult_sum_many", "seeded (packed) operands: every first operand or none, no second operand"));
        }
        if seeded && std::mem::size_of::<W>() != 4 {
            return Err(shape("mult_sum_many", "seeded operands need 32-bit words"));
        }
        // every seeded slot of a session has the same layout: its seeds at one offset from its c0
        let seed_off = a[0][0].buf.r().part_stride;
        if seeded && a.iter().flatten().any(|x| x.buf.r().part_stride != seed_off) {
            return Err(shape("mult_sum_many", "seeded operands of one layout"));
        }
        if outs.iter().map(|o| o.k()).chain(d2s.iter().map(|d| d.k())).chain(a.iter().chain(b).flatten().map(|x| x.k())).any(|k| k != 1) {
            return Err(shape("mult_sum_many", "single ciphertexts only (k = 1)"));
        }
        let rows = top + 1;
        // seeded: d2 in the executor's workspace, a wave of TSEED_OUT outputs at a time; else the caller's scratch
        let ws = match &ex.seeded_d2 {
            Some((buf, r)) if seeded && *r >= rows => Some(buf.dptr() as *mut W),
            _ => None,
        };
        if ws.is_none() && d2s.len() != g {
            return Err(shape("mult_sum_many", format!("{g} outputs, {} scratch", d2s.len())));
        }
        let wave = if ws.is_some() { TSEED_OUT } else { g };
        for w0 in (0..g).step_by(wave) {
            let w1 = (w0 + wave).min(g);
            let d2: Vec<PolyRef> = (0..w1)
                .map(|o| match ws {
                    Some(p) if o >= w0 => PolyRef { base: p.wrapping_add((o - w0) * rows * self.lay.n) as *mut std::ffi::c_void, ct_stride: 0, part_stride: 0 },
                    Some(_) => PolyRef::default(),
                    None => d2s[o].buf.w(),
                })
                .collect();
            let ow: Vec<PolyRef> = outs.iter_mut().map(|o| o.buf.w()).collect();
            self.tensor_wave(ctx, ex, &ow, &d2, a, b, w0..w1, (seeded, packed, seed_off), top)?;
            if ws.is_some() {
                let src = crate::ks::View { base: d2[w0].base, ct_stride: (rows * self.lay.n) as u64, part_stride: 0 };
                crate::relin::relin_many(ctx, ex, kc, key, &mut outs[w0..w1], top, src)?;
            }
            for o in w0..w1 {
                if ws.is_none() {
                    let src = crate::ks::View::of(&d2s[o].buf, 0).part::<W>(1);
                    crate::relin::relin_staged_from(ctx, ex, kc, key, outs[o], top, src)?;
                }
                outs[o].meta = r.out;
            }
        }
        Ok(())
    }

    /// `mult_sum_many` of unseeded operands with every output then read at degree 1 (`settle`), divided by its `drops`
    /// top primes one at a time (`rescale_one`) and, with `raise` = a level, raised back to it (`raise_rows`): the same
    /// words as those ops output by output. Batches of up to `k_max` outputs (half the executor scratch) share each
    /// step: the tensors write into the scratch, one relinearization, the rescales and the raise run there over the
    /// batch, one copy lands the live rows in `outs` (single ciphertexts, low slots admitted).
    #[allow(clippy::too_many_arguments)]
    pub fn mult_sum_settle<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, kc: crate::rotate::KsCfg<'_, '_>, sh: &Shadow, key: &crate::ks::KeyGroup<'_>, outs: &mut [&mut Ct<'_, W>], a: &[Vec<&Ct<'_, W>>], b: &[Vec<&Ct<'_, W>>], drops: usize, raise: Option<u32>) -> Result<()> {
        use crate::ks::View;
        let g = outs.len();
        if g == 0 || a.len() != g || b.len() != g {
            return Err(shape("mult_sum_settle", format!("{g} outputs, {} / {} operand groups", a.len(), b.len())));
        }
        let mut recipe = None;
        for i in 0..g {
            let (top, r) = self.sum_recipe(ctx, sh, &a[i], &b[i], "mult_sum_settle")?;
            if recipe.as_ref().is_some_and(|(t, x): &(usize, Recipe)| *t != top || x.out != r.out) {
                return Err(shape("mult_sum_settle", "every group at the same level"));
            }
            recipe = Some((top, r));
        }
        let (top, r) = recipe.expect("one group");
        if a.iter().chain(b).flatten().any(|x| x.buf.seeds || x.k() != 1) {
            return Err(shape("mult_sum_settle", "unseeded single ciphertexts"));
        }
        if drops > top {
            return Err(shape("mult_sum_settle", format!("{drops} primes dropped from top limb {top}")));
        }
        let mut meta = CtMeta { deg: 1, ..r.out };
        for j in 0..drops {
            meta = CtMeta { level: meta.level + 1, nf: meta.nf / ctx.chain.q[top - j] as f64, ..meta };
        }
        let low = top - drops;
        let end = match raise {
            Some(l) => {
                meta.level = l;
                ctx.top_of(l)?
            }
            None => low,
        };
        if end < low || outs.iter().any(|o| o.k() != 1 || o.buf.lay.nq <= end) {
            return Err(shape("mult_sum_settle", format!("single outputs holding {} rows", end + 1)));
        }
        let (cw, pw) = (self.lay.ct_words(), self.lay.poly_words());
        let km = ex.ks.k_max.min(kc.plans.k_max).min(ctx.k_max).min(ex.scratch.k / 2).max(1);
        let s0 = View::of(&ex.scratch, 0).base as *mut W;
        let at = |c: usize, p: usize| s0.wrapping_add(c * cw + p * pw) as *mut c_void;
        // the batch's (c0, c1) in scratch[0, k), its d2 in part 0 of scratch[km, km + k)
        let ow: Vec<PolyRef> = (0..g).map(|o| PolyRef { base: at(o % km, 0), ct_stride: cw as u64, part_stride: pw as u64 }).collect();
        let d2: Vec<PolyRef> = (0..g).map(|o| PolyRef { base: at(km + o % km, 0), ct_stride: 0, part_stride: 0 }).collect();
        let nul = std::ptr::null::<c_void>();
        for w0 in (0..g).step_by(km) {
            let w1 = (w0 + km).min(g);
            let k = w1 - w0;
            self.tensor_wave(ctx, ex, &ow, &d2, a, b, w0..w1, (false, false, 0), top)?;
            let src = View { base: at(km, 0), ct_stride: cw as u64, part_stride: pw as u64 };
            let dst = View::of(&ex.scratch, 0);
            crate::relin::relin_staged_view(ctx, ex, kc, key, dst, k, top, src)?;
            // the rescaler reads the batch size off the buffer
            let whole = std::mem::replace(&mut ex.scratch.k, k);
            let mut done = Ok(());
            for j in 0..drops {
                done = self.rescaler.rescale_one(ctx, &ex.compute, &mut ex.scratch, top - j);
                if done.is_err() {
                    break;
                }
            }
            ex.scratch.k = whole;
            done?;
            if end > low {
                crate::bts::raise::raise_rows(ctx, &ex.compute, &mut ex.scratch, k, low + 1, end)?;
            }
            let polys: Vec<_> = (0..2 * k).map(|i| [View::of(&outs[w0 + i / 2].buf, 0).part::<W>(i % 2).base as *const c_void, at(i / 2, i % 2) as *const c_void, nul, nul]).collect();
            crate::ks::ew_many(ctx, &ex.compute, &polys, end + 1)?;
        }
        for o in outs.iter_mut() {
            o.meta = meta;
        }
        Ok(())
    }

    /// `mult_sum_many`'s tensors of outputs `wave` (d2 at `d2[o]`, part 1): launches over pairs j0..j0 + per, runs
    /// of consecutive outputs still that long, as many pairs left (up to per), all accumulating or none, sharing their
    /// second operands when seeded.
    #[allow(clippy::too_many_arguments)]
    fn tensor_wave<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, ex: &Executor<'_, W>, outs: &[PolyRef], d2: &[PolyRef], a: &[Vec<&Ct<'_, W>>], b: &[Vec<&Ct<'_, W>>], wave: std::ops::Range<usize>, (seeded, packed, seed_off): (bool, bool, u64), top: usize) -> Result<()> {
        let pm = self.primes[..=top].iter().copied().max().unwrap_or(2) as u128 - 1;
        let bits = 8 * std::mem::size_of::<W>() as u32;
        let (max_out, max_pairs) = if seeded { (TSEED_OUT, TSEED_PAIRS) } else { (TMULTI_OUT, TMULTI_PAIRS) };
        let per = if bits >= 64 { max_pairs } else { ((((1u128 << (2 * bits)) - 1) / (2 * pm * pm)) as usize).clamp(1, max_pairs) };
        let rows = top + 1;
        let same = |x: PolyRef, y: PolyRef| x.base == y.base && x.ct_stride == y.ct_stride && x.part_stride == y.part_stride;
        let g = wave.end;
        let mut started = vec![false; g];
        let np_max = a[wave.clone()].iter().map(|x| x.len()).max().unwrap_or(0);
        for j0 in (0..np_max).step_by(per) {
            let mut o0 = wave.start;
            while o0 < g {
                if a[o0].len() <= j0 {
                    o0 += 1;
                    continue;
                }
                let nj = (a[o0].len() - j0).min(per);
                let mut run = vec![o0];
                let mut o = o0 + 1;
                while o < g && run.len() < max_out {
                    if a[o].len() > j0 {
                        let fits = (a[o].len() - j0).min(per) == nj
                            && started[o] == started[o0]
                            && (!seeded || (j0..j0 + nj).all(|j| same(b[o][j].buf.r(), b[o0][j].buf.r())));
                        if !fits {
                            break;
                        }
                        run.push(o);
                    }
                    o += 1;
                }
                let acc = if started[o0] { 3 } else { 0 };
                if seeded {
                    let mut args = TensorSeededArgs {
                        out: [PolyRef::default(); TSEED_QOUT],
                        d2: [PolyRef::default(); TSEED_QOUT],
                        b: [PolyRef::default(); TSEED_PAIRS],
                        a: [[std::ptr::null(); TSEED_PAIRS]; TSEED_OUT],
                        pr: ctx.pr(),
                        seed_off,
                        nout: run.len() as i32,
                        npairs: nj as i32,
                        acc,
                        n: rows as i32,
                        packed: packed as i32,
                        pad: 0,
                        bq: [[std::ptr::null(); TSEED_PAIRS]; TSEED_Q - 1],
                        nq: 1,
                        cout: 0,
                        swords: 0,
                        qpad: 0,
                    };
                    for j in 0..nj {
                        args.b[j] = b[o0][j0 + j].buf.r();
                    }
                    for (u, &o) in run.iter().enumerate() {
                        args.out[u] = outs[o];
                        args.d2[u] = d2[o];
                        for j in 0..nj {
                            args.a[u][j] = a[o][j0 + j].buf.r().base as *const std::ffi::c_void;
                        }
                    }
                    // SAFETY: per (row, word) the kernel reads every operand before writing its outputs; outputs and
                    // scratch are distinct pool slots (not operands); rows 0..=top of seeded slots (c0, then the seeds at
                    // seed_off) and of b's own strides
                    launch_result("tensor_seeded", unsafe { (ctx.table.tensor_seeded)(&args, ex.compute.raw()) })?;
                } else {
                    let mut args = TensorMultiArgs {
                        out: [PolyRef::default(); TMULTI_OUT],
                        d2: [PolyRef::default(); TMULTI_OUT],
                        a: [[PolyRef::default(); TMULTI_PAIRS]; TMULTI_OUT],
                        b: [[PolyRef::default(); TMULTI_PAIRS]; TMULTI_OUT],
                        pr: ctx.pr(),
                        nout: run.len() as i32,
                        npairs: nj as i32,
                        acc,
                        n: rows as i32,
                        k: 1,
                        pad: 0,
                    };
                    for (u, &o) in run.iter().enumerate() {
                        args.out[u] = outs[o];
                        args.d2[u] = d2[o];
                        for j in 0..nj {
                            args.a[u][j] = a[o][j0 + j].buf.r();
                            args.b[u][j] = b[o][j0 + j].buf.r();
                        }
                    }
                    // SAFETY: per (row, word) the kernel reads every operand before writing its outputs; outputs and
                    // scratch are distinct pool slots (not operands); rows 0..=top, each operand with its own strides
                    launch_result("tensor_multi", unsafe { (ctx.table.tensor_multi)(&args, ex.compute.raw()) })?;
                }
                for &o in &run {
                    started[o] = true;
                }
                o0 = o;
            }
        }
        Ok(())
    }

    fn sum_recipe<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, sh: &Shadow, a: &[&Ct<'_, W>], b: &[&Ct<'_, W>], what: &'static str) -> Result<(usize, Recipe)> {
        lens(what, a.len(), &[b.len()])?;
        if a.is_empty() {
            return Err(shape(what, "no pairs"));
        }
        let r = sh.mult(&a[0].meta, &b[0].meta)?;
        if !r.pre.is_empty() || a.iter().zip(b).any(|(x, y)| x.meta.level != a[0].meta.level || y.meta.level != a[0].meta.level || x.meta.deg != 1 || y.meta.deg != 1) {
            return Err(shape(what, "pairs must share level and degree 1 (no preludes); use tensor + add"));
        }
        Ok((self.top(ctx.shape, &a[0].meta)?, r))
    }

    /// `tensor_sum` launches of up to `TSUM_MAX` pairs (fewer when the lazy c1 sum would overflow the double word:
    /// 2 npairs (max p - 1)^2 < 2^(2 BITS)); every launch after the first (`onto`: the first too) accumulates c0, c1 and
    /// d2 (acc = 3).
    #[allow(clippy::too_many_arguments)]
    fn tensor_pairs<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, out: PolyRef, d2: PolyRef, pairs: &[(PolyRef, PolyRef)], onto: bool, top: usize, k: usize) -> Result<()> {
        let pm = self.primes[..=top].iter().copied().max().unwrap_or(2) as u128 - 1;
        let bits = 8 * std::mem::size_of::<W>() as u32;
        let per = if bits >= 64 { TSUM_MAX } else { ((((1u128 << (2 * bits)) - 1) / (2 * pm * pm)) as usize).clamp(1, TSUM_MAX) };
        for (i, ch) in pairs.chunks(per).enumerate() {
            let mut args = TensorSumArgs {
                out,
                d2,
                a: [PolyRef::default(); TSUM_MAX],
                b: [PolyRef::default(); TSUM_MAX],
                pr: ctx.pr(),
                npairs: ch.len() as i32,
                acc: if i > 0 || onto { 3 } else { 0 },
                n: (top + 1) as i32,
                k: k as i32,
            };
            for (j, &(x, y)) in ch.iter().enumerate() {
                args.a[j] = x;
                args.b[j] = y;
            }
            // SAFETY: per (ct, row, word) the kernel reads every pair before writing out parts 0/1 and d2 part 1, so out
            // aliasing an operand is element-wise safe; rows 0..=top of k cts, each operand with its own strides
            launch_result("tensor_sum", unsafe { (ctx.table.tensor_sum)(&args, s.raw()) })?;
        }
        Ok(())
    }

    fn views(a: &[&Ct<'_, W>], b: &[&Ct<'_, W>]) -> Vec<(PolyRef, PolyRef)> {
        a.iter().zip(b).map(|(x, y)| (x.buf.r(), y.buf.r())).collect()
    }

    fn d2_of(out: &mut Triple<'_, '_, W>) -> Result<PolyRef> {
        let k = out.c.k();
        if out.d2.k < k {
            return Err(shape("tensor d2", format!("d2 buffer holds {} cts, the batch {k}", out.d2.k)));
        }
        Ok(out.d2.w())
    }

    #[allow(clippy::too_many_arguments)]
    fn tensor_launch<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, out: PolyRef, d2: PolyRef, pairs: &[(PolyRef, PolyRef)], acc: i32, top: usize, k: usize) -> Result<()> {
        let (a0, b0) = pairs[0];
        let (a1, b1) = pairs.get(1).copied().unwrap_or(pairs[0]);
        let args = TensorArgs {
            out,
            d2,
            a0,
            b0,
            a1,
            b1,
            coef: std::ptr::null_mut(),
            coef_ct_stride: 0,
            pr: ctx.pr(),
            npairs: pairs.len() as i32,
            acc: acc & 1,
            n: (top + 1) as i32,
            k: k as i32,
            dbl: 0,
            acc_d2: acc >> 1 & 1,
        };
        // SAFETY: per (ct, row, i) the kernel reads all inputs before writing out[c] parts 0/1 and d2[c] part 1, so
        // out aliasing an input is element-wise safe; rows 0..=top of k cts
        launch_result("tensor", unsafe { (ctx.table.tensor)(&args, s.raw()) })?;
        Ok(())
    }

    /// The tensor half of `a * b` (`b = None`: `a^2`) staged for relinearization: the recipe's preludes (A copied
    /// into `out` and adjusted there, B on a scratch copy), then `(c0, c1)` into `out` and d2 into `ex.ks.ext` part 1
    /// (where `relin::relin_staged` expects it). Returns the live top and the recipe; `out.meta` is left to the caller
    /// (the relinearized product takes `recipe.out`).
    pub fn tensor_for_relin<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, a: &Ct<'_, W>, b: Option<&Ct<'_, W>>) -> Result<(usize, Recipe)> {
        self.tensor_for_relin_of(ctx, ex, sh, out, Some(a), b, false)
    }

    /// `tensor_for_relin` with `a = None`: A is `out` itself (its preludes run in place, no copy); `b` must not alias it.
    fn tensor_for_relin_of<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, a: Option<&Ct<'_, W>>, b: Option<&Ct<'_, W>>, dbl: bool) -> Result<(usize, Recipe)> {
        let am = a.map_or(out.meta, |a| a.meta);
        let r = match b {
            Some(b) => sh.mult(&am, &b.meta)?,
            None => sh.square(&am)?,
        };
        let k = a.map_or(out.k(), |a| a.k());
        if k > ex.ks.k_max {
            return Err(shape("mult", format!("batch of {k} > the key-switching k_max {}", ex.ks.k_max)));
        }
        let bp = match b {
            Some(b) => {
                Self::check_k("mult", k, b.k())?;
                self.prep_b(ctx, ex, b.buf.r(), b.meta, k, &r.pre)?
            }
            None => None,
        };
        let (t, x) = self.prep_a_view(ctx, &ex.compute, out, a, &r.pre)?;
        if t.meta.level != r.out.level {
            return Err(shape("mult", format!("preludes left level {} but the recipe's output is at {}", t.meta.level, r.out.level)));
        }
        if let Some((_, bm)) = bp {
            if bm.level != t.meta.level {
                return Err(shape("mult", format!("operand preludes left levels {} / {}", t.meta.level, bm.level)));
            }
        }
        let top = self.top(ctx.shape, &t.meta)?;
        let y = match (b, bp) {
            (_, Some((p, _))) => p,
            (Some(b), None) => b.buf.r(),
            (None, None) => x,
        };
        let lay = ctx.lay;
        let args = TensorArgs {
            out: out.buf.w(),
            d2: crate::ks::View::of(&ex.ks.ext, 0).r(),
            a0: x,
            b0: y,
            a1: x,
            b1: y,
            coef: std::ptr::null_mut(),
            coef_ct_stride: lay.poly_words() as u64,
            pr: ctx.pr(),
            npairs: 1,
            acc: 0,
            n: (top + 1) as i32,
            k: k as i32,
            dbl: dbl as i32,
            acc_d2: 0,
        };
        // SAFETY: per (ct, row, i) the kernel reads all inputs before writing out[c] parts 0/1, so out aliasing the A
        // operand (it holds A's adjusted copy) is element-wise safe; ext is distinct from out and the scratch copy of
        // B; rows 0..=top of k cts
        launch_result("tensor", unsafe { (ctx.table.tensor)(&args, ex.compute.raw()) })?;
        Ok((top, r))
    }

    /// `a * b` relinearized (FIDESlib `Ciphertext::mult`): the Recipe preludes (Rescale / DropTo / ScalarAdjust; A
    /// on its copy in `out`, B on a scratch copy — the operands themselves are untouched, unlike perseus' wrapper,
    /// which rescaled `a` in place), the tensor, then `relin::relin_staged`. Degree 2 out (rescale pending).
    #[allow(clippy::too_many_arguments)]
    pub fn mult<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, kc: crate::rotate::KsCfg<'_, '_>, sh: &Shadow, key: &crate::ks::KeyGroup<'_>, out: &mut Ct<'_, W>, a: &Ct<'_, W>, b: &Ct<'_, W>) -> Result<()> {
        let (top, r) = self.tensor_for_relin(ctx, ex, sh, out, a, Some(b))?;
        crate::relin::relin_staged(ctx, ex, kc, key, out, top)?;
        out.meta = r.out;
        Ok(())
    }

    /// What `mult_sum` needs of one operand (`who` of a pair whose recipe is `r`), as (rows it is read at, scalar): None
    /// inside: the operand as it lies; Some: one composite rescale from that top, of the operand times the scalar. None
    /// outside: preludes of another form (the sum runs pair by pair).
    #[allow(clippy::type_complexity)]
    fn one_rescale<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, m: &CtMeta, r: &Recipe, who: Operand) -> Result<Option<Option<(usize, Option<f64>)>>> {
        let (mut level, mut scalar, mut at) = (m.level, None, None);
        for p in &r.pre {
            match *p {
                Prelude::DropTo(o, l) if o == who => {
                    if at.is_some() || scalar.is_some() || l < level {
                        return Ok(None);
                    }
                    level = l;
                }
                Prelude::ScalarAdjust(o, c) if o == who => {
                    if at.is_some() || scalar.is_some() {
                        return Ok(None);
                    }
                    scalar = Some(c);
                }
                Prelude::Rescale(o) if o == who => {
                    let top = top_limb(ctx.shape, level)? as usize;
                    if at.is_some() || ctx.chain.drop_at(top) != Some(2) {
                        return Ok(None);
                    }
                    at = Some(top);
                    level += ctx.shape.unit;
                }
                _ => {}
            }
        }
        if level != r.out.level || (scalar.is_some() && at.is_none()) {
            return Ok(None);
        }
        Ok(Some(at.map(|t| (t, scalar))))
    }

    /// The tensors of `mult_sum` with the operands' rescales in batches (`by`): the rescales of the pairs of one `tensor_sum`
    /// launch are independent, so those of one level and scalar run together, read where they lie (consecutive slots as one
    /// operand, scattered ones by `Rescaler::rescale_each`; gathered first where that cannot take them). (c0, c1) in `out`, d2 where
    /// `relin_staged` reads it: the words of the pairs one by one (the sums are exact residues in any order). Returns
    /// (top, output metadata); None = nothing launched (off, or operands this form does not cover).
    fn mult_sum_grouped<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, pairs: &[(&Ct<'_, W>, &Ct<'_, W>)], by: GroupBy) -> Result<Option<(usize, CtMeta)>> {
        let by = GroupBy { k: by.k.min(ctx.k_max), ..by };
        let g = by.k;
        let cap = ex.scratch.k;
        if g < 2 || cap < 2 || !self.cfg.out_of_place || !self.cfg.fold_scalar || !self.rescaler.can_fold() || out.k() != 1 {
            return Ok(None);
        }
        // per operand (A and B of pair j at 2j, 2j + 1): the view the tensor reads, once known; the rescales to run
        struct Item {
            who: usize,
            top: usize,
            scalar: Option<f64>,
            base: usize,
        }
        let flat: Vec<&Ct<'_, W>> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
        let mut need: Vec<Option<(usize, Option<f64>)>> = Vec::with_capacity(flat.len());
        let mut o0: Option<CtMeta> = None;
        for &(a, b) in pairs {
            let r = sh.mult(&a.meta, &b.meta)?;
            let o = *o0.get_or_insert(r.out);
            if r.out.level != o.level || r.out.deg != o.deg || (r.out.nf - o.nf).abs() > 1e-9 * o.nf.abs() || [a, b].iter().any(|x| x.k() != 1 || x.buf.seeds || x.buf.packed) {
                return Ok(None);
            }
            for (x, who) in [(a, Operand::A), (b, Operand::B)] {
                let Some(n) = self.one_rescale(ctx, &x.meta, &r, who)? else { return Ok(None) };
                if let Some((top, Some(c))) = n {
                    // the fold's kernel form (`run_pre_from`)
                    let rows = ctx.scale.elem_for_eval_mult(top as i32, c, -1)?;
                    let q = &ctx.chain.q;
                    if rows[top] % q[top] == 1 && rows[top - 1] % q[top - 1] != 1 {
                        return Ok(None);
                    }
                }
                need.push(n);
            }
        }
        let Some(o0) = o0 else { return Ok(None) };
        if need.iter().flatten().count() < 2 {
            return Ok(None);
        }
        // as many pairs a launch as the widest rescale has ciphertexts; none two at a time: pair by pair
        let g = need.iter().flatten().map(|&(t, _)| by.of(2 * (t - 1))).min().unwrap_or(g);
        if g < 2 {
            return Ok(None);
        }
        let each = g.min(self.rescaler.each_max());
        let top = self.top(ctx.shape, &o0)?;
        let (cw, wb) = (self.lay.ct_words(), std::mem::size_of::<W>());
        let s0 = crate::ks::View::of(&ex.scratch, 0).base as *mut W;
        let d2 = crate::ks::View::of(&ex.ks.ext, 0).r();
        let nul = std::ptr::null::<c_void>();
        let mut j0 = 0;
        while j0 < pairs.len() {
            // the pairs of this launch: up to g whose rescaled operands fit the scratch
            let mut j1 = j0;
            let mut held = 0;
            while j1 < pairs.len() && j1 - j0 < g {
                let n = need[2 * j1..2 * j1 + 2].iter().flatten().count();
                if held + n > cap {
                    break;
                }
                held += n;
                j1 += 1;
            }
            let mut items: Vec<Item> = (2 * j0..2 * j1).filter_map(|w| need[w].map(|(top, scalar)| Item { who: w, top, scalar, base: flat[w].buf.buf.dptr() as usize })).collect();
            let key = |i: &Item| (i.top, i.scalar.map(f64::to_bits));
            items.sort_by_key(|i| (key(i), i.base));
            // runs of consecutive slots, then the lone ones by g
            let mut runs: Vec<Vec<Item>> = vec![];
            for i in items {
                match runs.last_mut() {
                    Some(r) if r.len() < g && key(&r[0]) == key(&i) && r[r.len() - 1].base + cw * wb == i.base => r.push(i),
                    _ => runs.push(vec![i]),
                }
            }
            let (lone, runs): (Vec<_>, Vec<_>) = runs.into_iter().partition(|r| r.len() == 1);
            let mut batches: Vec<(Vec<Item>, bool)> = runs.into_iter().map(|r| (r, true)).collect();
            for i in lone.into_iter().flatten() {
                match batches.last_mut() {
                    Some((r, false)) if r.len() < each && key(&r[0]) == key(&i) => r.push(i),
                    _ => batches.push((vec![i], false)),
                }
            }
            let mut view: Vec<PolyRef> = flat[2 * j0..2 * j1].iter().map(|x| x.buf.r()).collect();
            let mut at = 0;
            for (b, run) in &batches {
                let (k, (from, _)) = (b.len(), key(&b[0]));
                let cts: Vec<&Ct<'_, W>> = b.iter().map(|i| flat[i.who]).collect();
                // SAFETY: cts at..at + k of the scratch (held <= its k): written by this batch, read by the tensor below
                let mut dst = CtBuf { buf: unsafe { DBuf::from_raw(s0.wrapping_add(at * cw), k * cw) }, k, lay: self.lay, seeds: false, packed: false };
                let rows = match b[0].scalar {
                    Some(c) => Some(ctx.scale.elem_for_eval_mult(from as i32, c, -1)?),
                    None => None,
                };
                let fold = match &rows {
                    Some(c) => {
                        let al = self.rescaler.folded_alpha(from, c, &ctx.chain.q)?;
                        let (v, vs) = self.ring.push_rows(&ex.compute, &self.primes, &[&al])?;
                        Some((c.as_slice(), v, vs))
                    }
                    None => None,
                };
                // SAFETY: operands of the sum, only read while the view lives
                let whole = if *run { unsafe { crate::ct::run_view(self.lay, &cts) } } else { None };
                let src = whole.as_ref().map(|v| v.buf.r()).or_else(|| (k == 1).then(|| cts[0].buf.r()));
                let srcs: Vec<PolyRef> = cts.iter().map(|x| x.buf.r()).collect();
                let lying = if src.is_none() && !msum_copy() && k <= each && std::mem::size_of::<W>() == 4 { self.rescaler.each_rows(ctx, &srcs, from) } else { None };
                match (src, lying) {
                    (Some(src), _) => self.rescaler.rescale_to(ctx, &ex.compute, src, &mut dst, from, fold)?,
                    (None, Some((base, off))) => {
                        let soff = self.ring.push_plain(&ex.compute, &off.iter().map(|&o| o as u64).collect::<Vec<_>>())? as *const u32;
                        let outs: Vec<PolyRef> = (0..k).map(|c| crate::ks::View::of(&dst, c).r()).collect();
                        self.rescaler.rescale_each(ctx, &ex.compute, &srcs, &outs, (base, soff), from, fold)?
                    }
                    (None, None) => {
                        let polys: Vec<[*const c_void; 4]> = cts
                            .iter()
                            .enumerate()
                            .flat_map(|(c, x)| {
                                let (o, x) = (crate::ks::View::of(&dst, c), crate::ks::View::of(&x.buf, 0));
                                [[o.base as *const c_void, x.base as *const c_void, nul, nul], [o.part::<W>(1).base as *const c_void, x.part::<W>(1).base as *const c_void, nul, nul]]
                            })
                            .collect();
                        crate::ks::ew_many(ctx, &ex.compute, &polys, from + 1)?;
                        self.rescaler.rescale(ctx, &ex.compute, &mut dst, from, fold)?
                    }
                }
                for (c, i) in b.iter().enumerate() {
                    view[i.who - 2 * j0] = crate::ks::View::of(&dst, c).r();
                }
                if k > 1 {
                    MSUM_GROUPED.fetch_add(k, std::sync::atomic::Ordering::Relaxed);
                }
                at += k;
            }
            let v: Vec<(PolyRef, PolyRef)> = view.chunks(2).map(|p| (p[0], p[1])).collect();
            self.tensor_pairs(ctx, &ex.compute, out.buf.w(), d2, &v, j0 > 0, top, 1)?;
            j0 = j1;
        }
        Ok(Some((top, o0)))
    }

    /// `sum_j a_j * b_j` relinearized once (lazy relinearization): pair 0 as `mult`'s tensor (its preludes, `out` and
    /// the staged d2 written), every later pair's tensor accumulated onto both (its Recipe preludes on copies: B in the
    /// executor scratch, A in `tmp`), then one `relin_staged`. Every pair's recipe must land on one meta (level,
    /// degree, scale). The same value as the sum of the `mult`s up to the key-switching error. PC_MSUM_GROUP: the
    /// operands' preludes in batches (`mult_sum_grouped`, the same words). `out` and `tmp` are
    /// none of the operands.
    #[allow(clippy::too_many_arguments)]
    pub fn mult_sum<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, kc: crate::rotate::KsCfg<'_, '_>, sh: &Shadow, key: &crate::ks::KeyGroup<'_>, out: &mut Ct<'_, W>, tmp: &mut Ct<'_, W>, pairs: &[(&Ct<'_, W>, &Ct<'_, W>)]) -> Result<()> {
        self.mult_sum_by(ctx, ex, kc, sh, key, out, tmp, pairs, GroupBy { k: msum_group(), rows: msum_rows() })
    }

    /// `mult_sum` with batches of `group` operands (`k` 0: pair by pair).
    #[allow(clippy::too_many_arguments)]
    pub fn mult_sum_by<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, kc: crate::rotate::KsCfg<'_, '_>, sh: &Shadow, key: &crate::ks::KeyGroup<'_>, out: &mut Ct<'_, W>, tmp: &mut Ct<'_, W>, pairs: &[(&Ct<'_, W>, &Ct<'_, W>)], group: GroupBy) -> Result<()> {
        let Some(&(a0, b0)) = pairs.first() else {
            return Err(shape("mult_sum", "no pairs"));
        };
        if let Some((top, m)) = self.mult_sum_grouped(ctx, ex, sh, out, pairs, group)? {
            crate::relin::relin_staged(ctx, ex, kc, key, out, top)?;
            out.meta = m;
            return Ok(());
        }
        let (top, r0) = self.tensor_for_relin_of(ctx, ex, sh, out, Some(a0), Some(b0), false)?;
        let k = a0.k();
        for (j, &(a, b)) in pairs.iter().enumerate().skip(1) {
            let r = sh.mult(&a.meta, &b.meta)?;
            if r.out.level != r0.out.level || r.out.deg != r0.out.deg || (r.out.nf - r0.out.nf).abs() > 1e-9 * r0.out.nf.abs() {
                return Err(shape("mult_sum", format!("pair {j} lands at ({}, {}, {}) , pair 0 at ({}, {}, {})", r.out.level, r.out.deg, r.out.nf, r0.out.level, r0.out.deg, r0.out.nf)));
            }
            Self::check_k("mult_sum", k, a.k())?;
            Self::check_k("mult_sum", k, b.k())?;
            let bp = self.prep_b(ctx, ex, b.buf.r(), b.meta, k, &r.pre)?;
            let a_pre = r.pre.iter().any(|p| matches!(p, Prelude::Rescale(Operand::A) | Prelude::DropTo(Operand::A, _) | Prelude::ScalarAdjust(Operand::A, _)));
            let (am, aref) = if a_pre {
                let t = self.prep_a(ctx, &ex.compute, tmp, Some(a), &r.pre)?;
                (t.meta, tmp.buf.r())
            } else {
                (a.meta, a.buf.r())
            };
            let bm = bp.map_or(b.meta, |x| x.1);
            if am.level != r.out.level || bm.level != r.out.level {
                return Err(shape("mult_sum", format!("pair {j}: preludes left levels {} / {}, the recipe's output is at {}", am.level, bm.level, r.out.level)));
            }
            let bref = bp.map_or(b.buf.r(), |x| x.0);
            let args = TensorArgs {
                out: out.buf.w(),
                d2: crate::ks::View::of(&ex.ks.ext, 0).r(),
                a0: aref,
                b0: bref,
                a1: aref,
                b1: bref,
                coef: std::ptr::null_mut(),
                coef_ct_stride: ctx.lay.poly_words() as u64,
                pr: ctx.pr(),
                npairs: 1,
                acc: 1,
                n: (top + 1) as i32,
                k: k as i32,
                dbl: 0,
                acc_d2: 1,
            };
            // SAFETY: out (the running (c0, c1)) and ext part 1 (the running d2) are read before the thread's stores;
            // A / B are the operands or their prelude copies (tmp, the scratch), distinct from out and ext
            launch_result("tensor", unsafe { (ctx.table.tensor)(&args, ex.compute.raw()) })?;
        }
        crate::relin::relin_staged(ctx, ex, kc, key, out, top)?;
        out.meta = r0.out;
        Ok(())
    }

    /// `rescale([2] a * b)` (`b = None`: a^2; `a = None`: `out` holds A), the relinearization's ModDown fused with the
    /// rescale (`relin::RelinRescaler`): degree 1 out, one unit of levels down. The same value as `mult` [+ the
    /// doubling add] + `Rescale` up to one rounding in place of two. Errs when the tables do not serve the top.
    #[allow(clippy::too_many_arguments)]
    pub fn mult_rescale<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, kc: crate::rotate::KsCfg<'_, '_>, sh: &Shadow, key: &crate::ks::KeyGroup<'_>, out: &mut Ct<'_, W>, a: Option<&Ct<'_, W>>, b: Option<&Ct<'_, W>>, dbl: bool) -> Result<()> {
        let am = a.map_or(out.meta, |a| a.meta);
        let r0 = match b {
            Some(b) => sh.mult(&am, &b.meta)?,
            None => sh.square(&am)?,
        };
        let top = self.top(ctx.shape, &r0.out)?;
        if !self.rr.as_ref().is_some_and(|rr| rr.serves(top, out.k())) {
            // no fused tables at this top (an alternating user region's one-prime drop; the compile's eager rescales
            // emit the op wherever a product is rescaled): the relinearization and the rescale one after the other
            let (top, r) = self.tensor_for_relin_of(ctx, ex, sh, out, a, b, dbl)?;
            crate::relin::relin_staged(ctx, ex, kc, key, out, top)?;
            let mut m = r.out;
            if dbl {
                m = sh.add(&m, &m)?.out;
            }
            self.rescaler.rescale(ctx, &ex.compute, &mut out.buf, top, None)?;
            out.meta = sh.realize(&m)?.out;
            return Ok(());
        }
        let (top, r) = self.tensor_for_relin_of(ctx, ex, sh, out, a, b, dbl)?;
        let rr = self.rr.as_ref().ok_or_else(|| shape("mult_rescale", "no tables"))?;
        rr.relin_rescale(ctx, ex, kc, key, out, top)?;
        let mut m = r.out;
        if dbl {
            m = sh.add(&m, &m)?.out;
        }
        out.meta = sh.realize(&m)?.out;
        Ok(())
    }

    /// `a^2` relinearized (FIDESlib `square`: rescale first), preludes as `mult`.
    #[allow(clippy::too_many_arguments)]
    pub fn square<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, kc: crate::rotate::KsCfg<'_, '_>, sh: &Shadow, key: &crate::ks::KeyGroup<'_>, out: &mut Ct<'_, W>, a: &Ct<'_, W>) -> Result<()> {
        let (top, r) = self.tensor_for_relin(ctx, ex, sh, out, a, None)?;
        crate::relin::relin_staged(ctx, ex, kc, key, out, top)?;
        out.meta = r.out;
        Ok(())
    }

    // ── fused sums ───────────────────────────────────────────────────────────────────────────────────────────────

    /// `acc += sum_j a[j] * pt[j]` with the loop's bookkeeping (`mult_pt` then `add_inplace` per term). When every
    /// term needs no prelude and lands on `acc`'s meta, the products accumulate on the device without per-term
    /// metadata work; otherwise the loop runs as written.
    pub fn mult_add_many<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, acc: &mut Ct<'_, W>, a: &[&Ct<'_, W>], pt: &[Pt<'_>]) -> Result<()> {
        lens("mult_add_many", a.len(), &[pt.len()])?;
        let k = acc.k();
        if k > ex.scratch.k {
            return Err(Error::Mem { knob: "MemCfg::scratch_cts", value: ex.scratch.k, msg: format!("mult_add_many of {k} cts") });
        }
        for (x, p) in a.iter().zip(pt) {
            Self::check_k("mult_add_many", x.k(), k)?;
            let r = sh.mult_pt(&x.meta, &p.meta)?;
            let fast = r.pre.is_empty() && sh.add(&acc.meta, &r.out)?.pre.is_empty();
            if !fast {
                // the general loop: product into scratch with its recipe, then the add recipe
                return self.mult_add_many_loop(ctx, ex, sh, acc, a, pt);
            }
        }
        let s = &ex.compute;
        for (x, p) in a.iter().zip(pt) {
            let r = sh.mult_pt(&x.meta, &p.meta)?;
            let top = self.top(ctx.shape, &r.out)?;
            let tmp = ex.scratch.w();
            Self::mul_table(ctx, s, tmp, x.buf.r(), p.rows, top + 1, k)?;
            let o = acc.buf.w();
            Self::ew(ctx, s, "ew_add", o, o, tmp, rows_q(&ctx.lay, top), k, 2, false, (std::ptr::null(), std::ptr::null()))?;
            acc.meta = sh.add(&acc.meta, &r.out)?.out;
        }
        Ok(())
    }

    fn mult_add_many_loop<M: DevStrategy<W>>(&mut self, _ctx: &Context<'_, W, M>, _ex: &mut Executor<'_, W>, _sh: &Shadow, _acc: &mut Ct<'_, W>, _a: &[&Ct<'_, W>], _pt: &[Pt<'_>]) -> Result<()> {
        // the product needs its own ciphertext slot (scratch holds only the operand copies); the eager session
        // (pc-py) runs the loop with pool slots
        Err(shape("mult_add_many", "terms need preludes: run mult_pt + add_inplace with pool slots (fused path needs equal metas)"))
    }

    /// `out = sum_j a[j] * c[j]` (`mult_scalar` + `add_inplace` per term): when every term shares level and degree
    /// 1 the products are one wsum launch per 8 terms (`evalLinearWSum` form, ElemForEvalMult at the common top).
    pub fn mult_scalar_sum<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, a: &[&Ct<'_, W>], c: &[f64]) -> Result<()> {
        lens("mult_scalar_sum", a.len(), &[c.len()])?;
        if a.is_empty() {
            return Err(shape("mult_scalar_sum", "no terms"));
        }
        let m0 = a[0].meta;
        if a.iter().any(|x| x.meta.level != m0.level || x.meta.deg != 1) {
            return Err(shape("mult_scalar_sum", "terms must share level at degree 1 (realize first)"));
        }
        let mut r = sh.mult_scalar(&m0, c[0])?;
        for (x, &ci) in a.iter().zip(c).skip(1) {
            let ri = sh.mult_scalar(&x.meta, ci)?;
            r.out = sh.add(&r.out, &ri.out)?.out;
        }
        let top = self.top(ctx.shape, &m0)?;
        let rows: Vec<Vec<u64>> = c.iter().map(|&ci| ctx.scale.elem_for_eval_mult(top as i32, ci, -1)).collect::<std::result::Result<_, _>>()?;
        self.wsum_launches(ctx, &ex.compute, out, a, &rows, top)?;
        out.meta = r.out;
        Ok(())
    }

    /// FIDESlib `evalLinearWSumMutable`: `out = sum_j w[j] * a[j]`, every input at degree 1; weights are
    /// `ElemForEvalMult(top, w_j, top_j)` at the first input's top (richer inputs are scaled onto it); out at degree
    /// 2 with NoiseFactor `sf(top)^2`.
    pub fn eval_linear_wsum<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, out: &mut Ct<'_, W>, a: &[&Ct<'_, W>], w: &[f64]) -> Result<()> {
        lens("eval_linear_wsum", a.len(), &[w.len()])?;
        if a.is_empty() {
            return Err(shape("eval_linear_wsum", "no inputs"));
        }
        let top = self.top(ctx.shape, &a[0].meta)?;
        let mut rows = Vec::with_capacity(a.len());
        let mut tg = tag::t_mult_scalar(&a[0].meta.tag, w[0]);
        for (j, (x, &wj)) in a.iter().zip(w).enumerate() {
            let tj = self.top(ctx.shape, &x.meta)?;
            if x.meta.deg != 1 || tj < top {
                return Err(shape("eval_linear_wsum", format!("input {j}: degree {} top {tj} (need degree 1, top >= {top})", x.meta.deg)));
            }
            rows.push(ctx.scale.elem_for_eval_mult(top as i32, wj, tj as i32)?);
            if j > 0 {
                tg = tag::t_add(&tg, &tag::t_mult_scalar(&x.meta.tag, wj));
            }
        }
        self.wsum_launches(ctx, &ex.compute, out, a, &rows, top)?;
        let sf = ctx.scale.sf(top as i32)?;
        let slots = a.iter().map(|x| x.meta.slots).max().unwrap_or(0);
        out.meta = CtMeta { level: a[0].meta.level, deg: 2, nf: sf * sf, slots, tag: tg };
        Ok(())
    }

    /// `out = sum_j rows[j] * a[j]` in launches of up to 8 sources (later launches carry `out` with weight 1).
    fn wsum_launches<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, out: &mut Ct<'_, W>, a: &[&Ct<'_, W>], rows: &[Vec<u64>], top: usize) -> Result<()> {
        let k = out.k();
        for x in a {
            Self::check_k("wsum", x.k(), k)?;
        }
        let ones: Vec<u64> = vec![1; self.primes.len()];
        let o = out.buf.w();
        let mut j = 0;
        let mut first = true;
        while j < a.len() {
            let room = if first { WSUM_MAX } else { WSUM_MAX - 1 };
            let end = (j + room).min(a.len());
            let mut src = [PolyRef::default(); WSUM_MAX];
            let mut w: Vec<&[u64]> = Vec::with_capacity(WSUM_MAX);
            let mut n = 0;
            if !first {
                src[0] = o;
                w.push(&ones);
                n = 1;
            }
            for i in j..end {
                src[n] = a[i].buf.r();
                w.push(&rows[i]);
                n += 1;
            }
            let (wv, ws) = self.ring.push_rows(s, &self.primes, &w)?;
            let args = WsumArgs { out: o, src, w: wv, ws, pr: ctx.pr(), nsrc: n as i32, rowstride: self.primes.len() as i32, n: (top + 1) as i32, k: k as i32 };
            // SAFETY: element-wise; when `out` is a source each thread reads it before writing the same index
            launch_result("wsum", unsafe { (ctx.table.wsum)(&args, s.raw()) })?;
            first = false;
            j = end;
        }
        Ok(())
    }

    // ── level ops ────────────────────────────────────────────────────────────────────────────────────────────────

    /// Explicit rescale (`Ciphertext::rescale`).
    pub fn rescale<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, x: &mut [Ct<'_, W>]) -> Result<()> {
        for c in x.iter_mut() {
            let r = sh.rescale(&c.meta)?;
            let top = self.top(ctx.shape, &c.meta)?;
            self.rescaler.rescale(ctx, &ex.compute, &mut c.buf, top, None)?;
            c.meta = r.out;
        }
        Ok(())
    }
    /// Divide by the top prime alone and drop it (one level of the chain, on or off its composite grid): a pending
    /// rescale is paid by that one prime (degree 1), a degree-1 ciphertext just carries the smaller scale.
    pub fn rescale_one<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, x: &mut [Ct<'_, W>]) -> Result<()> {
        for c in x.iter_mut() {
            let top = self.top(ctx.shape, &c.meta)?;
            self.rescaler.rescale_one(ctx, &ex.compute, &mut c.buf, top)?;
            c.meta = CtMeta { level: c.meta.level + 1, deg: 1, nf: c.meta.nf / ctx.chain.q[top] as f64, ..c.meta };
        }
        Ok(())
    }
    /// Pay a pending rescale now (the plan's `rescale_after` anchor / the wrapper's realize).
    pub fn realize<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, x: &mut [Ct<'_, W>]) -> Result<()> {
        for c in x.iter_mut() {
            let r = sh.realize(&c.meta)?;
            let mut t = Track { meta: c.meta };
            self.run_pre(ctx, &ex.compute, &mut c.buf, &mut t, &r.pre, Operand::A)?;
            Self::finish(c, &r, &t)?;
        }
        Ok(())
    }
    /// `out = realize(a)` out of place: the realize rescales from `a` into `out` (no copy first), or
    /// copies when the realize is a no-op on the data.
    pub fn realize_to<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, a: &Ct<'_, W>) -> Result<()> {
        Self::check_k("realize", out.k(), a.k())?;
        let r = sh.realize(&a.meta)?;
        self.pre_into(ctx, ex, out, a, &r)
    }
    /// `out` = `a` at `level` on that level's own scale (`Shadow::level_to`).
    pub fn level_to<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, a: &Ct<'_, W>, level: u32) -> Result<()> {
        Self::check_k("level_to", out.k(), a.k())?;
        let r = sh.level_to(&a.meta, level)?;
        self.pre_into(ctx, ex, out, a, &r)
    }
    /// `out` = `a` at `like`'s level, degree and scale (`Shadow::level_like`).
    pub fn level_like<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, out: &mut Ct<'_, W>, a: &Ct<'_, W>, like: &CtMeta, muls: u32) -> Result<()> {
        Self::check_k("level_like", out.k(), a.k())?;
        let r = sh.level_like(&a.meta, like, muls)?;
        self.pre_into(ctx, ex, out, a, &r)
    }
    /// Whether `rescale_group` takes these operands: one recipe (an optional limb drop, scalar and one rescale) from one level
    /// and degree, one ciphertext each.
    pub fn rescale_group_ok(sh: &Shadow, xs: &[CtMeta], levels: &[RescaleTo]) -> bool {
        let Some((Ok(r0), x0)) = xs.first().zip(levels.first()).map(|(x, l)| (Self::rescale_recipe(sh, x, l), x)) else { return false };
        let shape_ok = matches!(r0.pre.iter().filter(|p| !matches!(p, Prelude::DropTo(..))).collect::<Vec<_>>()[..], [Prelude::Rescale(_)] | [Prelude::ScalarAdjust(..), Prelude::Rescale(_)]);
        shape_ok && xs.len() == levels.len() && xs.iter().zip(levels).all(|(x, l)| (x.level, x.deg) == (x0.level, x0.deg) && Self::rescale_recipe(sh, x, l).is_ok_and(|r| data_pre(&r.pre) == data_pre(&r0.pre)))
    }
    fn rescale_recipe(sh: &Shadow, a: &CtMeta, to: &RescaleTo) -> Result<Recipe> {
        Ok(match to {
            RescaleTo::Level(l) => sh.level_to(a, *l)?,
            RescaleTo::Like(b, n) => sh.level_like(a, b, *n)?,
            RescaleTo::Pay => sh.realize(a)?,
        })
    }

    /// `realize_to`, `level_to` or `level_like` (`levels[c]`) of several ciphertexts, in launches of `by` (at most
    /// `Rescaler::each_max`) of them: `outs[c]` (its rows and where its metadata goes) from `xs[c]`, an output on its own operand or on none. Needs
    /// `rescale_group_ok`; the words and metadata of the ops one by one. Returns the metadata, or None (nothing launched) when
    /// the operands' places or this configuration do not allow it.
    pub fn rescale_group<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, sh: &Shadow, outs: &[PolyRef], xs: &[(PolyRef, CtMeta)], levels: &[RescaleTo], by: GroupBy) -> Result<Option<Vec<CtMeta>>> {
        let metas: Vec<CtMeta> = xs.iter().map(|x| x.1).collect();
        if std::mem::size_of::<W>() != 4 || !self.cfg.out_of_place || !self.cfg.fold_scalar || outs.len() != xs.len() || !Self::rescale_group_ok(sh, &metas, levels) {
            return Ok(None);
        }
        let rec: Vec<Recipe> = metas.iter().zip(levels).map(|(m, l)| Self::rescale_recipe(sh, m, l)).collect::<Result<_>>()?;
        let (mut level, mut scalar) = (metas[0].level, None);
        for p in &rec[0].pre {
            match *p {
                Prelude::DropTo(_, l) => level = l,
                // the scalar's rows are the level's it is applied at, a limb drop may follow
                Prelude::ScalarAdjust(_, c) => scalar = Some((top_limb(ctx.shape, level)?, c)),
                Prelude::Rescale(_) => break,
            }
        }
        let top = top_limb(ctx.shape, level)? as usize;
        if !self.rescaler.one_pass_at(ctx, top) {
            return Ok(None);
        }
        let g = self.rescaler.each_max().min(by.of(2 * (top + 1 - ctx.chain.drop_at(top).unwrap_or(1))));
        let srcs: Vec<PolyRef> = xs.iter().map(|x| x.0).collect();
        let Some(rows) = srcs.chunks(g).map(|c| self.rescaler.each_rows(ctx, c, top)).collect::<Option<Vec<_>>>() else { return Ok(None) };
        let c = scalar.map(|(t, c)| ctx.scale.elem_for_eval_mult(t as i32, c, -1)).transpose()?;
        let q = &ctx.chain.q;
        let one = ctx.chain.drop_at(top) == Some(1);
        let s = &ex.compute;
        let fold = match &c {
            // the fold's kernel form (`run_pre_from`)
            Some(c) if !one && c[top] % q[top] == 1 && c[top - 1] % q[top - 1] != 1 => return Ok(None),
            Some(c) => {
                let al = if one { self.rescaler.folded_alpha_one(ctx, top, c) } else { self.rescaler.folded_alpha(top, c, q)? };
                let (v, vs) = self.ring.push_rows(s, &self.primes, &[&al])?;
                Some((c.as_slice(), v, vs))
            }
            None => None,
        };
        for ((x, o), (from, off)) in srcs.chunks(g).zip(outs.chunks(g)).zip(rows) {
            let soff = self.ring.push_plain(s, &off.iter().map(|&o| o as u64).collect::<Vec<_>>())? as *const u32;
            self.rescaler.rescale_each(ctx, s, x, o, (from, soff), top, fold)?;
        }
        Ok(Some(rec.into_iter().map(|r| r.out).collect()))
    }

    /// `out` = `a` after the recipe's preludes, nothing else.
    fn pre_into<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, out: &mut Ct<'_, W>, a: &Ct<'_, W>, r: &Recipe) -> Result<()> {
        let mut t = Track { meta: a.meta };
        let s = &ex.compute;
        let v = if self.cfg.out_of_place {
            self.run_pre_from(ctx, s, &mut out.buf, Some(a.buf.r()), &mut t, &r.pre, Operand::A)?
        } else {
            let top = self.top(ctx.shape, &a.meta)?;
            Self::copy_ct(ctx, s, out.buf.w(), a.buf.r(), a.k(), top)?;
            self.run_pre(ctx, s, &mut out.buf, &mut t, &r.pre, Operand::A)?;
            out.buf.r()
        };
        if v.base != out.buf.r().base {
            let top = self.top(ctx.shape, &t.meta)?;
            Self::copy_ct(ctx, s, out.buf.w(), v, a.k(), top)?;
        }
        Self::finish(out, r, &t)
    }
    /// `out = a * pt` with `a`'s meta kept, for a plaintext of integer coefficients at scale 1 (a monomial: an exact
    /// negacyclic shift of the coefficients, no rescale owed).
    pub fn mult_pt_exact<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ex: &mut Executor<'_, W>, out: &mut Ct<'_, W>, a: &Ct<'_, W>, pt: &Pt<'_>) -> Result<()> {
        Self::check_k("mult_pt_exact", out.k(), a.k())?;
        let top = self.top(ctx.shape, &a.meta)?;
        Self::mul_table(ctx, &ex.compute, out.buf.w(), a.buf.r(), pt.poly().base, top + 1, out.k())?;
        out.meta = a.meta;
        Ok(())
    }

    /// `drop_to_level(t)`: `max(cur, t)`, degree and scale kept; rows above the new top become dead (no data moves).
    pub fn drop_to_level(&self, sh: &Shadow, x: &mut [Ct<'_, W>], level: u32) {
        for c in x.iter_mut() {
            c.meta = sh.drop_to_level(&c.meta, level).out;
        }
    }

    /// The op layer's context layout (tests).
    pub fn layout(&self) -> Layout {
        self.lay
    }
}

/// Where a rescale of `Ops::rescale_group` lands.
#[derive(Clone, Copy, Debug)]
pub enum RescaleTo {
    /// The pending rescale paid (`realize_to`).
    Pay,
    /// This level on its own scale (`level_to`).
    Level(u32),
    /// The level, degree and scale of this value after so many scalar products (`level_like`).
    Like(CtMeta, u32),
}

/// A recipe's preludes up to its rescale, without the limb drops after it (they move no data).
fn data_pre(pre: &[Prelude]) -> &[Prelude] {
    &pre[..pre.iter().position(|p| matches!(p, Prelude::Rescale(_))).map_or(pre.len(), |i| i + 1)]
}

fn lens(what: &'static str, n: usize, others: &[usize]) -> Result<()> {
    if others.iter().any(|&m| m != n) {
        return Err(shape(what, format!("argument slices differ in length: {n} vs {others:?}")));
    }
    Ok(())
}

/// Counts, on the device, where the live rows of two ciphertexts differ (tests, benches): one slot of counters per call, read
/// back together. The launch is a plain one: it runs after everything before it on the lane is done.
pub struct DiffCount<'a> {
    buf: DBuf<'a, Compute, u32>,
    rows: usize,
    slots: usize,
}
/// One slot that found a difference: (part, row, words, first slot of N, one past the last).
pub type DiffRows = Vec<(usize, usize, u32, u32, u32)>;
impl<'a> DiffCount<'a> {
    fn len(rows: usize, slots: usize) -> usize {
        slots * 2 * rows * 4
    }
    pub fn bytes(rows: usize, slots: usize) -> usize {
        pc_cuda::Arena::bytes_for::<u32>(Self::len(rows, slots))
    }
    pub fn new(arena: &'a pc_cuda::Arena, rows: usize, slots: usize) -> Result<Self> {
        Ok(DiffCount { buf: arena.alloc("diff.count", Self::len(rows, slots))?, rows, slots })
    }
    pub fn slots(&self) -> usize {
        self.slots
    }
    /// Every slot empty.
    pub fn clear(&mut self, s: &Stream<Compute>) -> Result<()> {
        let v: Vec<u32> = (0..self.buf.len()).map(|i| if i % 4 == 1 { u32::MAX } else { 0 }).collect();
        self.buf.upload(s, &v)?;
        Ok(())
    }
    /// Compare rows 0..=top of `a` and `b` (one ciphertext each) into `slot`.
    pub fn check<W: DevWord, M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, a: &Ct<'_, W>, b: &Ct<'_, W>, top: usize, slot: usize) -> Result<()> {
        if slot >= self.slots || top >= self.rows {
            return Err(shape("DiffCount", format!("slot {slot} of {}, row {top} of {}", self.slots, self.rows)));
        }
        let base = self.buf.dptr_mut().wrapping_add(slot * 2 * self.rows * 4) as *mut c_void;
        let null = std::ptr::null();
        let args = EwArgs { out: PolyRef { base, ct_stride: 0, part_stride: 0 }, a: a.buf.r(), b: b.buf.r(), rs: ctx.lay.rs_q(top), sc: null, scs: null, pr: ctx.pr(), k: 1, nparts: 2, sub: 2, zero_p: 0 };
        // SAFETY: the slot holds 4 words for each of 2 parts x rows; a and b are live ciphertexts of the context's layout
        launch_result("ew_diff", unsafe { (ctx.table.ew_copy)(&args, s.raw()) })?;
        Ok(())
    }
    /// The slots' findings for comparisons at `top` (syncs the lane).
    pub fn read(&self, s: &Stream<Compute>, top: usize) -> Result<Vec<DiffRows>> {
        let v = self.buf.download(s)?;
        Ok(v.chunks(2 * self.rows * 4).map(|c| {
            c[..2 * (top + 1) * 4].chunks(4).enumerate().filter(|(_, r)| r[0] > 0).map(|(i, r)| (i / (top + 1), i % (top + 1), r[0], r[1], r[2])).collect()
        }).collect())
    }
}
