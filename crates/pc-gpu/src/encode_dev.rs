//! Encoding into device plaintext rows (seam `Encoder`; the payload kind and the slot count are arguments, never a
//! global scope): `HostFft` (`pc_core::encode`, exact i128 rounding, rows uploaded), `DeviceFft` (the `encode`
//! kernel, FIDESlib encodeOnDevice: Stockham FFT in double, llround, 2^61 split), `CoeffRows` (host-scaled
//! coefficients, no FFT), `CoeffRowsDevice` (float32 coefficient rows of a streamed weight expanded inside their
//! consumer, `CoeffRowsDevice::sum`, FIDESlib multCoeffRowsSum).
//!
//! Every path ends with the rows `0..=top` (prime id = row) in a `[row][N]` device buffer, NTT'd unless the caller
//! asks for coefficient form. Host and device FFT differ only where the two FFTs' double errors (<= ~1e-5
//! coefficient units) straddle a .5 boundary (one coefficient off by 1); `pc-check leaf --ops encode` counts them.
use crate::context::{Context, DevStrategy, DevWord};
use crate::ct::Ct;
use crate::error::{shape, Result};
use crate::ntt::{self, Dir, RowList};
use crate::ops::ConstRing;
use crate::poly::Layout;
use pc_core::encode::{Complex, Encoder, Payload};
use pc_core::modmul::mulmod;
use pc_cuda::{launch_result, Arena, Compute, DBuf, Device, Event, Lane, PinnedBuf, Stream};
use pc_kernels::{pack_row_words, CoeffArgs, EncodeArgs, COEFF_MAXL, COEFF_MAXM, COEFF_MAXT, COEFF_PAD_NTT, COEFF_PAD_PACKED, COEFF_PAD_STORE, PACK_BITS};
use std::collections::{HashMap, HashSet};
use pc_shadow::meta::top_limb;
use pc_shadow::{CtMeta, PtMeta, Shadow};
use std::ffi::c_void;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncoderKind {
    HostFft,
    DeviceFft,
    CoeffRows,
    /// Device expansion of float32 coefficient rows, fused into the weight sum (`CoeffRowsDevice`).
    CoeffRowsDevice,
}

/// Output form of encoded rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtForm {
    /// NTT domain (what ciphertext products read).
    Eval,
    /// Coefficient domain.
    Coeff,
}

/// What to encode: slot values (`HostFft`, `DeviceFft`) or coefficient values (`CoeffRows`).
#[derive(Clone, Copy, Debug)]
pub enum Payload2<'v> {
    Slots { values: &'v [Complex], slots: usize, payload: Payload },
    Coeffs(&'v [f64]),
}

/// Encoding parameters: rows `0..=top`, `scale` (the level's scaling factor for degree 1), degree (degree 2 rows
/// are multiplied by `round(scale)` mod p, FIDESlib's `deg_factor`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EncodeAt {
    pub top: usize,
    pub scale: f64,
    pub deg: u8,
    pub form: PtForm,
}

/// Device workspace of the device FFT and the row lists every encoder NTTs through.
pub struct DevEncoder<'a, W: DevWord> {
    lay: Layout,
    /// N/2 complex slots (re, im) as 2 doubles each.
    v: DBuf<'a, Compute, f64>,
    a: DBuf<'a, Compute, f64>,
    b: DBuf<'a, Compute, f64>,
    c: DBuf<'a, Compute, f64>,
    cmax: DBuf<'a, Compute, u64>,
    pin: PinnedBuf<f64>,
    pin_ev: Event,
    pin_used: bool,
    /// host-encoded rows staging (eager HostFft / CoeffRows): one plaintext of words
    pin_w: PinnedBuf<W>,
    pin_w_ev: Event,
    pin_w_used: bool,
    /// `lists[top]`: rows `(l, l)` for `l <= top` of a `[row][N]` buffer
    lists: Vec<RowList<'a>>,
    host: Encoder,
    primes: Vec<u64>,
}

impl<'a, W: DevWord> DevEncoder<'a, W> {
    /// Device bytes (`MemPlan` section "encode").
    pub fn bytes(lay: &Layout) -> usize {
        let n = lay.n;
        let f = |k: usize| Arena::bytes_for::<f64>(k);
        let lists: usize = (0..lay.nq).map(|t| Arena::bytes_for::<u32>(t + 1) + Arena::bytes_for::<i32>(t + 1)).sum();
        f(n) + 3 * f(2 * n) + Arena::bytes_for::<u64>(1) + lists
    }

    pub fn new<S: Lane, M: DevStrategy<W>>(arena: &'a Arena, dev: &Device, s: &Stream<S>, ctx: &Context<'_, W, M>) -> Result<Self> {
        let lay = ctx.lay;
        let n = lay.n;
        let lists = (0..lay.nq)
            .map(|t| RowList::new(arena, s, &(0..=t).map(|l| (l as u32, l as i32)).collect::<Vec<_>>()))
            .collect::<Result<Vec<_>>>()?;
        Ok(DevEncoder {
            lay,
            v: arena.alloc("encode.v", n)?,
            a: arena.alloc("encode.a", 2 * n)?,
            b: arena.alloc("encode.b", 2 * n)?,
            c: arena.alloc("encode.c", 2 * n)?,
            cmax: arena.alloc("encode.cmax", 1)?,
            pin: PinnedBuf::new(dev, n)?,
            pin_ev: Event::new(dev)?,
            pin_used: false,
            pin_w: PinnedBuf::new(dev, lay.nq * n)?,
            pin_w_ev: Event::new(dev)?,
            pin_w_used: false,
            lists,
            host: Encoder::new(&ctx.chain),
            primes: ctx.chain.primes(),
        })
    }

    /// The host encoder (pc-core) this device encoder compares against and stages with.
    pub fn host(&self) -> &Encoder {
        &self.host
    }

    fn check(&self, at: &EncodeAt, out: &DBuf<'_, Compute, W>) -> Result<()> {
        if at.top >= self.lay.nq {
            return Err(shape("encode", format!("top limb {} beyond the chain", at.top)));
        }
        if out.len() < (at.top + 1) * self.lay.n {
            return Err(shape("encode", format!("output holds {} words, rows 0..={} need {}", out.len(), at.top, (at.top + 1) * self.lay.n)));
        }
        if !(1..=2).contains(&at.deg) {
            return Err(shape("encode", format!("degree {} (1 or 2)", at.deg)));
        }
        Ok(())
    }

    /// Encode with `kind` into `out` (rows `0..=at.top`, `[row][N]`), on the compute lane.
    pub fn encode<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        ring: &mut ConstRing<'_, W>,
        kind: EncoderKind,
        what: Payload2<'_>,
        at: EncodeAt,
        out: &mut DBuf<'_, Compute, W>,
    ) -> Result<()> {
        self.check(&at, out)?;
        match (kind, what) {
            (EncoderKind::DeviceFft, Payload2::Slots { values, slots, payload }) => self.device_fft(ctx, s, ring, values, slots, payload, &at, out)?,
            (EncoderKind::HostFft, Payload2::Slots { .. }) | (EncoderKind::CoeffRows, Payload2::Coeffs(_)) => {
                let rows = self.host_rows(what, &at)?;
                return self.encode_rows(ctx, s, &rows, &at, out);
            }
            (k, _) => return Err(shape("encode", format!("{k:?} does not take this payload"))),
        }
        if at.form == PtForm::Eval {
            ntt::transform_rows(ctx, s, Dir::Forward, out, &self.lists[at.top])?;
        }
        Ok(())
    }

    /// `encode` of host-encoded rows (`host_rows`): uploaded, then transformed to `at.form`.
    pub fn encode_rows<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, rows: &[Vec<u64>], at: &EncodeAt, out: &mut DBuf<'_, Compute, W>) -> Result<()> {
        self.encode_rows_many(ctx, s, &mut [(rows, *at, out)])
    }

    /// `encode_rows` of several plaintexts: their live rows staged side by side in the pinned buffer (one wait for its
    /// previous uploads per buffer's worth, not per plaintext: a wait sits behind whatever the stream has queued),
    /// each uploaded and transformed in order.
    pub fn encode_rows_many<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, items: &mut [(&[Vec<u64>], EncodeAt, &mut DBuf<'_, Compute, W>)]) -> Result<()> {
        let (n, cap) = (self.lay.n, self.pin_w.len());
        let mut i = 0;
        while i < items.len() {
            if self.pin_w_used {
                self.pin_w_ev.sync()?;
            }
            let mut off = 0;
            while i < items.len() && off + (items[i].1.top + 1) * n <= cap {
                let (rows, at, out) = &mut items[i];
                self.check(at, out)?;
                let words = (at.top + 1) * n;
                for (l, r) in rows.iter().enumerate().take(at.top + 1) {
                    for (o, &x) in self.pin_w.as_mut_slice()[off + l * n..off + (l + 1) * n].iter_mut().zip(r) {
                        *o = W::from_u64(x);
                    }
                }
                // SAFETY: the pinned buffer is not rewritten before pin_w_ev (recorded after these copies) completes
                unsafe { out.upload_pinned_range_async(s, 0, &self.pin_w, off, words)? };
                if at.form == PtForm::Eval {
                    ntt::transform_rows(ctx, s, Dir::Forward, out, &self.lists[at.top])?;
                }
                off += words;
                i += 1;
            }
            self.pin_w_ev.record(s)?;
            self.pin_w_used = true;
        }
        Ok(())
    }

    /// Host rows (coefficient form, words already reduced) of `what` at `at` (the staging worker's encoder).
    pub fn host_rows(&self, what: Payload2<'_>, at: &EncodeAt) -> Result<Vec<Vec<u64>>> {
        host_rows(&self.host, &self.primes, what, at)
    }

    #[allow(clippy::too_many_arguments)]
    fn device_fft<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        ring: &mut ConstRing<'_, W>,
        values: &[Complex],
        slots: usize,
        payload: Payload,
        at: &EncodeAt,
        out: &mut DBuf<'_, Compute, W>,
    ) -> Result<()> {
        let nh = self.lay.n / 2;
        if slots == 0 || !slots.is_power_of_two() || slots > nh || values.len() > slots {
            return Err(shape("encode", format!("{} values in {slots} slots (power of two <= {nh})", values.len())));
        }
        if self.pin_used {
            self.pin_ev.sync()?;
        }
        {
            // a sparse vector of `slots` values is the dense encoding of its periodic extension
            let h = self.pin.as_mut_slice();
            for j in 0..nh {
                let x = values.get(j % slots).copied().unwrap_or_default();
                h[2 * j] = x.re;
                h[2 * j + 1] = if payload == Payload::Real { 0.0 } else { x.im };
            }
        }
        // SAFETY: as in upload_rows (pin_ev)
        unsafe { self.v.upload_pinned_async(s, 0, &self.pin)? };
        self.pin_ev.record(s)?;
        self.pin_used = true;
        self.fft_v(ctx, s, ring, at, out)
    }

    /// The slot values of a plaintext as the device FFT takes them: N/2 (re, im) pairs, a shorter vector extended
    /// periodically, the imaginary parts zeroed on a real payload.
    pub fn fill_slots(h: &mut [f64], values: &[Complex], slots: usize, payload: Payload) {
        for j in 0..h.len() / 2 {
            let x = values.get(j % slots).copied().unwrap_or_default();
            h[2 * j] = x.re;
            h[2 * j + 1] = if payload == Payload::Real { 0.0 } else { x.im };
        }
    }

    /// `encode` by the device FFT from slot values the caller keeps in pinned memory (`fill_slots`, N doubles): no
    /// host copy and no wait on the lane.
    ///
    /// # Safety
    /// `src` must stay alive and unwritten until the lane has passed this encode.
    pub unsafe fn encode_pinned<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, ring: &mut ConstRing<'_, W>, src: &PinnedBuf<f64>, at: EncodeAt, out: &mut DBuf<'_, Compute, W>) -> Result<()> {
        self.check(&at, out)?;
        if src.len() != self.lay.n {
            return Err(shape("encode", format!("{} pinned doubles, the device FFT takes {}", src.len(), self.lay.n)));
        }
        self.v.upload_pinned_async(s, 0, src)?;
        self.fft_v(ctx, s, ring, &at, out)?;
        if at.form == PtForm::Eval {
            ntt::transform_rows(ctx, s, Dir::Forward, out, &self.lists[at.top])?;
        }
        Ok(())
    }

    /// The device FFT of the slot values in `v` into `out` (coefficient form).
    fn fft_v<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, ring: &mut ConstRing<'_, W>, at: &EncodeAt, out: &mut DBuf<'_, Compute, W>) -> Result<()> {
        let df: Vec<u64> = self.primes[..=at.top]
            .iter()
            .map(|&p| if at.deg == 2 { (at.scale.round() as u128 % p as u128) as u64 } else { 1 % p })
            .collect();
        let deg_factor = ring.push_plain(s, &df)?;
        let args = EncodeArgs {
            v: self.v.vptr(),
            a: self.a.vptr_mut(),
            b: self.b.vptr_mut(),
            c: self.c.vptr_mut(),
            cmax: self.cmax.dptr_mut(),
            out: out.vptr_mut(),
            deg_factor,
            pr: ctx.pr(),
            scale: at.scale,
            nl: (at.top + 1) as i32,
            pad: 0,
        };
        // SAFETY: workspaces sized by `bytes` (v N doubles, a/b 2N doubles = N double2, c >= N doubles, cmax 1);
        // out holds rows 0..=top (checked)
        launch_result("encode", unsafe { (ctx.table.encode)(&args, s.raw()) })?;
        Ok(())
    }
}

/// Host encoding of `what` at `at`: coefficient-form rows `0..=top` (degree 2 multiplied by round(scale) mod p).
pub fn host_rows(enc: &Encoder, primes: &[u64], what: Payload2<'_>, at: &EncodeAt) -> Result<Vec<Vec<u64>>> {
    let mut rows = match what {
        Payload2::Slots { values, slots, payload } => enc.encode_slots(values, slots, at.top, payload, at.scale)?,
        Payload2::Coeffs(c) => enc.encode_coeff_rows(c, at.top, at.scale)?,
    };
    if at.deg == 2 {
        for (l, r) in rows.iter_mut().enumerate() {
            let p = primes[l];
            let f = (at.scale.round() as u128 % p as u128) as u64;
            r.iter_mut().for_each(|x| *x = mulmod(*x, f, p));
        }
    }
    Ok(rows)
}

/// Raw device pointer of a plaintext buffer (kernel argument form).
pub fn rows_ptr<W: DevWord, S: Lane>(b: &DBuf<'_, S, W>) -> *const c_void {
    b.vptr()
}

/// The device coefficient-row expander (seam `Encoder`, impl `CoeffRowsDevice`), fused into its consumer: `sum`
/// computes `out = sum_r cts[r] * pt_r` where `pt_r[k] = round(rows[r][k] * scale)` at the ciphertexts' level (the
/// scale a plaintext encoded like the ciphertext carries: `PtStore::encode_like`), in chunks of `COEFF_MAXT` terms
/// (two launches each: expansion + NTT column pass into the scratch, NTT row pass + products + sum in registers).
/// Rows are device float32 arrays of N coefficients (a weight frame the copy lane filled). Bookkeeping = the
/// loop's: `mult_pt` of the first term, `add` of the others (all at one level, degree 1: no preludes).
pub struct CoeffRowsDevice<'a, W: DevWord> {
    scratch: DBuf<'a, Compute, W>,
    max_rows: usize,
    overflow: DBuf<'a, Compute, u64>,
    /// Terms per launch pair (<= COEFF_MAXT): small chunks keep the expanded rows (chunk x limbs x N words) in L2
    /// between the two kernels.
    pub chunk: usize,
    /// The weight rows kept on the device (None: the caller's frames hold them).
    pub held: Option<HeldRows<'a>>,
    /// CoeffArgs::pad: bit 0 the one-pass rounding (PC_COEFF_ONEPASS=1), bits 1-2 1 + log2 of the product pass's
    /// warps per segment (PC_COEFF_SPLIT=1|2|4; unset = by the term count), bits 3-4 the limbs per column-pass block
    /// (PC_COEFF_LIMBS=2|3|6; unset = 1). Every pad gives the same words.
    pub flags: i32,
    /// Terms per launch of a `sum_group` (PC_COEFF_GROUP_CHUNK, default 16; at most COEFF_MAXT / `multi`): a chunk's
    /// ciphertexts and expanded rows stay in L2 across the group's members.
    pub group_chunk: usize,
    /// Members of a `sum_group` per launch (PC_COEFF_MULTI, default 1 = one launch per member, at most COEFF_MAXM):
    /// each term ciphertext's words loaded once for all of them (CoeffArgs::m; ResNet-18: 4 a launch +5 % e2e, the
    /// M accumulators' registers cost more than the loads save).
    pub multi: usize,
    /// PC_COEFF_CHECK=1: every chunk of a `sum` also runs the one-pass, one-warp kernel (pad 3), and every member of a
    /// `sum_group` is recomputed as a `sum` of that kernel; the call fails unless the output words and the overflow
    /// counts agree (synchronous; eager runs only). The chunks / members checked so far.
    check: Option<u64>,
    /// exec.coeff_ntt_gb: stored NTT rows (`attach_ntt`, `fill_ntt`).
    ntt: Option<NttRows<'a, W>>,
}

/// Where a block's streamed weights are on the host: its tag, and per linear its first row, its rows, its pinned floats.
#[derive(Clone, Debug, Default)]
pub struct HostRows {
    pub tag: usize,
    pub linears: Vec<(u32, u32, *const PinnedBuf<f32>)>,
}

impl HostRows {
    /// The linear of row `r`.
    fn of(&self, r: u32) -> Option<usize> {
        self.linears.iter().position(|l| (l.0..l.0 + l.1).contains(&r))
    }
    /// Row `r` whatever block reads it: its linear's floats and its place there.
    pub fn key(&self, r: u32) -> Option<(usize, u32)> {
        self.of(r).map(|i| (self.linears[i].2 as usize, r - self.linears[i].0))
    }
}

/// Weight rows (N float32 coefficients each) uploaded the first time a sum reads them, then kept.
pub struct HeldRows<'a> {
    pool: DBuf<'a, Compute, f32>,
    n: usize,
    rows: usize,
    at: std::collections::HashMap<(usize, u32), u32>,
}

impl<'a> HeldRows<'a> {
    pub fn bytes(n: usize, rows: usize) -> usize {
        Arena::bytes_for::<f32>(rows.max(1) * n)
    }
    pub fn new(arena: &'a Arena, n: usize, rows: usize) -> Result<Self> {
        Ok(HeldRows { pool: arena.alloc("stream.held", rows.max(1) * n)?, n, rows, at: Default::default() })
    }
    /// The rows held so far.
    pub fn held(&self) -> usize {
        self.at.len()
    }
    /// The device addresses of rows `rows` of `src`; those not held yet uploaded on `s`, before whatever `s` runs next.
    pub fn get(&mut self, s: &Stream<Compute>, src: &HostRows, rows: &[u32]) -> Result<Vec<*const f32>> {
        let mut out = Vec::with_capacity(rows.len());
        for &r in rows {
            let key = src.key(r).ok_or_else(|| shape("held weight rows", format!("block {} has no row {r}", src.tag)))?;
            if let Some(&i) = self.at.get(&key) {
                out.push(unsafe { self.pool.dptr().add(i as usize * self.n) });
                continue;
            }
            let i = self.at.len();
            if i == self.rows {
                return Err(shape("held weight rows", format!("block {} row {r}: all {i} device rows taken (PC_STREAM_HELD)", src.tag)));
            }
            // SAFETY: the session's pinned weights, alive and unwritten while it runs
            unsafe { self.pool.upload_pinned_range_async(s, i * self.n, &*(key.0 as *const PinnedBuf<f32>), key.1 as usize * self.n, self.n)? };
            self.at.insert(key, i as u32);
            out.push(unsafe { self.pool.dptr().add(i * self.n) });
        }
        Ok(out)
    }
}

/// A stored row's key: (float row address, scale bits, limbs).
type RowKey = (usize, u64, usize);

/// The stored NTT rows of a `CoeffRowsDevice` (MemPlan section "encode.coeff_ntt", exec.coeff_ntt_gb): a float row's
/// expansion at a scale and limb count (the words the products take: CoeffArgs::pad COEFF_PAD_STORE), kept so a launch
/// whose every row is stored reads them in place of the expansion (COEFF_PAD_NTT; the same output words). Rows are
/// keyed by their device address: the rows a sum reads must not change while stored (one weight frame, staged once:
/// the session refuses other shapes). The sums of a run collect the rows they expand (first use order) until
/// `fill_ntt` stores the launches that fit whole (from the end of the run by default; PC_COEFF_NTT_ORDER=start from
/// its start), between a block's eager run and its capture; rows are added, never moved or dropped. Then the float rows
/// no launch reads any more (every launch with the row stored whole; the weight frame is staged once) hold more stored
/// launches, round after round while they free whole rows (PC_COEFF_NTT_REUSE=0: not; never under PC_COEFF_CHECK,
/// whose reference reads the floats).
struct NttRows<'a, W: DevWord> {
    buf: DBuf<'a, Compute, W>,
    words: usize,
    used: usize,
    /// key -> the stored row's device address
    map: HashMap<RowKey, usize>,
    /// reuse the stored rows' float rows; those given over (address, bytes), and the rows stored there
    reuse: bool,
    dead: Vec<(usize, usize)>,
    reused: usize,
    /// bytes of a float row (N float32)
    float_bytes: usize,
    /// rows stored packed (COEFF_PAD_PACKED: 28 bits a word), and the words of a stored limb
    packed: bool,
    limb_words: usize,
    /// the launches collected since the last fill (their rows; each launch once, first use order)
    seen: Vec<Vec<RowKey>>,
    seen_set: HashSet<Vec<RowKey>>,
    from_end: bool,
    /// launches served from the stored rows, and the others while some are stored
    hits: u64,
    misses: u64,
}

/// Chunks of `ch` terms over `n`, the remainder first: the last chunk is whole (the next sum's first chunk, its
/// ciphertexts in L2 when it reads the same terms first: pc-program bind `term_order`).
fn chunk_bounds(n: usize, ch: usize) -> Vec<(usize, usize)> {
    let r0 = n % ch;
    (r0 > 0).then_some((0, r0)).into_iter().chain((r0..n).step_by(ch).map(|a| (a, (a + ch).min(n)))).collect()
}

/// The scratch words past the expanded rows: COEFF_MAXT x N int64 (the two-pass path's rounded coefficients).
fn rounded_words<W>(lay: &Layout) -> usize {
    COEFF_MAXT * lay.n * 8 / std::mem::size_of::<W>()
}

fn coeff_flags() -> i32 {
    let one = matches!(std::env::var("PC_COEFF_ONEPASS").as_deref().map(str::trim), Ok("1") | Ok("on"));
    let split = match std::env::var("PC_COEFF_SPLIT").as_deref().map(str::trim) {
        Ok("1") => 1,
        Ok("2") => 2,
        Ok("4") => 3,
        _ => 0,
    };
    let limbs = match std::env::var("PC_COEFF_LIMBS").as_deref().map(str::trim) {
        Ok("2") => 1,
        Ok("3") => 2,
        Ok("6") => 3,
        _ => 0,
    };
    one as i32 | (split << 1) | (limbs << 3)
}

impl<'a, W: DevWord> CoeffRowsDevice<'a, W> {
    /// Device bytes (MemPlan section "encode.coeff"): the scratch of one chunk at `max_rows` limbs + the counter.
    pub fn bytes(lay: &Layout, max_rows: usize) -> usize {
        Arena::bytes_for::<W>(COEFF_MAXT * max_rows.max(1) * lay.n + rounded_words::<W>(lay)) + Arena::bytes_for::<u64>(1)
    }

    pub fn new(arena: &'a Arena, s: &Stream<Compute>, lay: Layout, max_rows: usize) -> Result<Self> {
        if max_rows == 0 || max_rows > COEFF_MAXL.min(lay.nq) {
            return Err(shape("CoeffRowsDevice", format!("max_rows {max_rows} (1..={})", COEFF_MAXL.min(lay.nq))));
        }
        let mut overflow = arena.alloc("encode.coeff.overflow", 1)?;
        overflow.zero(s)?;
        let words = COEFF_MAXT * max_rows * lay.n + rounded_words::<W>(&lay);
        let check = matches!(std::env::var("PC_COEFF_CHECK").as_deref().map(str::trim), Ok("1") | Ok("on")).then_some(0);
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d);
        let (group_chunk, multi) = (env("PC_COEFF_GROUP_CHUNK", 16), env("PC_COEFF_MULTI", 1).clamp(1, COEFF_MAXM));
        Ok(CoeffRowsDevice { scratch: arena.alloc("encode.coeff", words)?, max_rows, overflow, chunk: COEFF_MAXT, flags: coeff_flags(), group_chunk, multi, check, ntt: None, held: None })
    }

    /// Device bytes of `gb` GB of stored NTT rows (MemPlan section "encode.coeff_ntt"): whole rows of `max_rows` limbs.
    pub fn ntt_bytes(lay: &Layout, max_rows: usize, gb: f64) -> usize {
        let row = max_rows.max(1) * lay.n * std::mem::size_of::<W>();
        let rows = (gb.max(0.0) * 1e9 / row as f64).floor() as usize;
        if rows == 0 {
            0
        } else {
            Arena::bytes_for::<W>(rows * max_rows.max(1) * lay.n)
        }
    }

    /// Store NTT rows in `bytes` of the section "encode.coeff_ntt" (`ntt_bytes`; see `NttRows`). `primes`: the
    /// chain's, by limb. The rows are packed 28 bits a word (COEFF_PAD_PACKED) when the words are u32 and every prime of
    /// the `max_rows` limbs is below 2^28 (PC_COEFF_NTT_PACK unset), always (=1: refused otherwise) or never (=0).
    pub fn attach_ntt(&mut self, arena: &'a Arena, lay: &Layout, bytes: usize, primes: &[u64]) -> Result<()> {
        let fits = std::mem::size_of::<W>() == 4 && primes.len() >= self.max_rows && primes[..self.max_rows].iter().all(|&p| p < 1u64 << PACK_BITS);
        let packed = match std::env::var("PC_COEFF_NTT_PACK").as_deref().map(str::trim) {
            Ok("0") | Ok("off") => false,
            Ok("1") | Ok("on") => {
                if !fits {
                    let big: Vec<String> = primes.iter().take(self.max_rows).enumerate().filter(|(_, &p)| p >= 1u64 << PACK_BITS).map(|(l, p)| format!("limb {l}: {p}")).collect();
                    return Err(shape("CoeffRowsDevice::attach_ntt", format!("PC_COEFF_NTT_PACK=1: {}-byte words or primes not below 2^{PACK_BITS} ({})", std::mem::size_of::<W>(), big.join(", "))));
                }
                true
            }
            _ => fits,
        };
        let words = bytes / std::mem::size_of::<W>() / lay.n * lay.n;
        if words < lay.n {
            return Err(shape("CoeffRowsDevice::attach_ntt", format!("{bytes} bytes: not one row")));
        }
        let from_end = !matches!(std::env::var("PC_COEFF_NTT_ORDER").as_deref().map(str::trim), Ok("start"));
        let reuse = self.check.is_none() && !matches!(std::env::var("PC_COEFF_NTT_REUSE").as_deref().map(str::trim), Ok("0") | Ok("off"));
        self.ntt = Some(NttRows { buf: arena.alloc("encode.coeff_ntt", words)?, words, used: 0, map: HashMap::new(), reuse, dead: vec![], reused: 0, float_bytes: lay.n * 4, packed, limb_words: if packed { pack_row_words(lay.n) } else { lay.n }, seen: vec![], seen_set: HashSet::new(), from_end, hits: 0, misses: 0 });
        Ok(())
    }

    /// Whether the stored NTT rows are packed (28 bits a word).
    pub fn ntt_packed(&self) -> Option<bool> {
        self.ntt.as_ref().map(|c| c.packed)
    }

    /// Stored NTT rows: (rows stored, of them in reused float rows, bytes of the section stored, its capacity bytes,
    /// launches served from them, other launches; launches as issued: eager runs and captures).
    pub fn ntt_stats(&self) -> Option<(usize, usize, usize, usize, u64, u64)> {
        let w = std::mem::size_of::<W>();
        self.ntt.as_ref().map(|c| (c.map.len(), c.reused, c.used * w, c.words * w, c.hits, c.misses))
    }

    /// `a` (an expanding launch) on stored NTT rows when every row of it is stored; else None, and the rows are
    /// collected for `fill_ntt` while there is room. A launch that would read a float row given over to stored rows
    /// fails.
    fn ntt_args(&mut self, a: &CoeffArgs, n: usize) -> Result<Option<CoeffArgs>> {
        let Some(c) = self.ntt.as_mut() else { return Ok(None) };
        let sb = a.scale.to_bits();
        let l = a.l as usize;
        let mut x = *a;
        let mut all = true;
        for q in 0..n {
            match c.map.get(&(a.rows[q] as usize, sb, l)) {
                Some(&at) => x.rows[q] = at as *const f32,
                None => {
                    all = false;
                    break;
                }
            }
        }
        if all {
            x.pad = a.pad | COEFF_PAD_NTT | if c.packed { COEFF_PAD_PACKED } else { 0 };
            c.hits += 1;
            return Ok(Some(x));
        }
        if !c.map.is_empty() {
            c.misses += 1;
        }
        if !c.dead.is_empty() {
            for q in 0..n {
                let p = a.rows[q] as usize;
                if c.dead.iter().any(|&(d, b)| p < d + b && d < p + c.float_bytes) {
                    return Err(shape("coeff_sum", format!("row {p:#x} (not stored at scale 2^{:.3}, {l} limbs) lies in float rows given over to stored NTT rows", a.scale.log2())));
                }
            }
        }
        if c.used < c.words || c.reuse {
            let ks: Vec<RowKey> = (0..n).map(|q| (a.rows[q] as usize, sb, l)).collect();
            if c.seen_set.insert(ks.clone()) {
                c.seen.push(ks);
            }
        }
        Ok(None)
    }

    /// Store the launches the sums collected since the last fill (see `NttRows`) that fit whole: one expanding launch
    /// per COEFF_MAXT rows of a scale and limb count (COEFF_PAD_STORE; clamped coefficients counted there, once per
    /// row), into the section, then (reuse) round after round into the float rows no launch expands any more.
    /// Asynchronous on `s` (each round's stores write only float rows the launches before it last read). Returns the
    /// rows stored (0 without stored rows or with nothing collected).
    pub fn fill_ntt<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>) -> Result<usize> {
        let Some(c) = self.ntt.as_mut() else { return Ok(0) };
        let mut launches = std::mem::take(&mut c.seen);
        c.seen_set.clear();
        if c.from_end {
            launches.reverse();
        }
        let lw = c.limb_words;
        let w = std::mem::size_of::<W>();
        let base = c.buf.vptr_mut() as usize;
        // a launch's rows not stored yet, and the bytes they need
        let todo = |c: &NttRows<'a, W>, ks: &[RowKey]| -> Vec<RowKey> {
            let mut v: Vec<RowKey> = ks.iter().copied().filter(|k| !c.map.contains_key(k)).collect();
            v.sort_unstable();
            v.dedup();
            v
        };
        // round 0: whole launches into the section
        let mut round: Vec<(RowKey, usize)> = vec![];
        let mut planned: HashSet<RowKey> = HashSet::new();
        for ks in &launches {
            let t: Vec<RowKey> = todo(c, ks).into_iter().filter(|k| !planned.contains(k)).collect();
            let need: usize = t.iter().map(|k| k.2 * lw).sum();
            if t.is_empty() || c.used + need > c.words {
                continue;
            }
            for k in t {
                round.push((k, base + c.used * w));
                c.used += k.2 * lw;
                planned.insert(k);
            }
        }
        let mut total = 0;
        loop {
            if round.is_empty() {
                break;
            }
            self.store_rows(ctx, s, &round)?;
            let c = self.ntt.as_mut().expect("checked above");
            for &(k, at) in &round {
                c.map.insert(k, at);
            }
            total += round.len();
            if !c.reuse {
                break;
            }
            // the float rows of this round's rows that no launch still expands, as runs of whole rows
            let pending: HashSet<usize> = launches.iter().filter(|ks| ks.iter().any(|k| !c.map.contains_key(k))).flat_map(|ks| ks.iter().map(|k| k.0)).collect();
            let mut freed: Vec<usize> = round.iter().map(|(k, _)| k.0).filter(|p| !pending.contains(p)).collect();
            freed.sort_unstable();
            freed.dedup();
            let fb = c.float_bytes;
            let mut runs: Vec<(usize, usize)> = vec![];
            for p in freed {
                match runs.last_mut() {
                    Some((a, b)) if *a + *b == p => *b += fb,
                    _ => runs.push((p, fb)),
                }
            }
            c.dead.extend(runs.iter().copied());
            // the next round: the launches not stored, whole, first fit into the runs
            let mut next: Vec<(RowKey, usize)> = vec![];
            let mut planned: HashSet<RowKey> = HashSet::new();
            for ks in &launches {
                let t: Vec<RowKey> = todo(c, ks).into_iter().filter(|k| !planned.contains(k)).collect();
                if t.is_empty() {
                    continue;
                }
                let mut trial = runs.clone();
                let mut at = vec![];
                for k in &t {
                    let need = k.2 * lw * w;
                    match trial.iter_mut().find(|(_, b)| *b >= need) {
                        Some((a, b)) => {
                            at.push(*a);
                            *a += need;
                            *b -= need;
                        }
                        None => break,
                    }
                }
                if at.len() < t.len() {
                    continue;
                }
                runs = trial;
                for (k, a) in t.into_iter().zip(at) {
                    planned.insert(k);
                    next.push((k, a));
                }
            }
            c.reused += next.len();
            round = next;
        }
        Ok(total)
    }

    /// One COEFF_PAD_STORE launch per COEFF_MAXT of `rows` (key, destination address) of a scale and limb count.
    fn store_rows<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, rows: &[(RowKey, usize)]) -> Result<()> {
        let packed = if self.ntt.as_ref().is_some_and(|c| c.packed) { COEFF_PAD_PACKED } else { 0 };
        let mut groups: Vec<((u64, usize), Vec<(RowKey, usize)>)> = vec![];
        for &(k, at) in rows {
            match groups.iter_mut().find(|g| g.0 == (k.1, k.2)) {
                Some(g) => g.1.push((k, at)),
                None => groups.push(((k.1, k.2), vec![(k, at)])),
            }
        }
        for ((sb, l), ks) in &groups {
            if *l > self.max_rows {
                return Err(shape("coeff_sum fill_ntt", format!("{l} limbs, the scratch holds {}", self.max_rows)));
            }
            for ch in ks.chunks(COEFF_MAXT) {
                let mut a = CoeffArgs {
                    scratch: self.scratch.vptr_mut(),
                    out: std::ptr::null_mut(),
                    fw: ctx.ntt.fw.vptr(),
                    fws: ctx.ntt.fws.vptr(),
                    pr: ctx.pr(),
                    overflow: self.overflow.dptr_mut(),
                    part_stride: ctx.lay.poly_words() as u64,
                    scale: f64::from_bits(*sb),
                    n: ch.len() as i32,
                    l: *l as i32,
                    accumulate: 0,
                    pad: (self.flags & !(COEFF_PAD_NTT | COEFF_PAD_STORE | COEFF_PAD_PACKED)) | COEFF_PAD_STORE | packed,
                    rows: [std::ptr::null(); COEFF_MAXT],
                    ct: [std::ptr::null(); COEFF_MAXT],
                    outs: [std::ptr::null_mut(); COEFF_MAXM],
                    m: 0,
                    pad2: 0,
                };
                for (q, &(k, at)) in ch.iter().enumerate() {
                    a.rows[q] = k.0 as *const f32;
                    a.ct[q] = at as *const c_void;
                }
                Self::launch(ctx, s, &a)?;
            }
        }
        Ok(())
    }

    pub fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// The output metadata of the sum over `ins` and the expansion scale (the plaintext's), as the loop records it.
    pub fn sum_meta(sh: &Shadow, ins: &[CtMeta]) -> Result<(CtMeta, f64)> {
        let m0 = *ins.first().ok_or_else(|| shape("coeff_sum", "no terms"))?;
        let st = sh.tables.as_ref().ok_or_else(|| shape("coeff_sum", "the Shadow has no scale tables"))?;
        let level = m0.effective_level(sh.unit());
        let top = top_limb(sh.cfg.chain, level)? as i32;
        let scale = st.sf(top)?;
        let pm = PtMeta { level, deg: 1, nf: scale, tag: Default::default() };
        let mut acc: Option<CtMeta> = None;
        for (i, m) in ins.iter().enumerate() {
            if (m.level, m.deg) != (m0.level, 1) || m.nf != m0.nf {
                return Err(shape("coeff_sum", format!("term {i} at level {} deg {} nf 2^{:.3}; term 0 at level {} deg {} nf 2^{:.3} (one level, degree 1)", m.level, m.deg, m.nf.log2(), m0.level, m0.deg, m0.nf.log2())));
            }
            let r = sh.mult_pt(m, &pm)?;
            if !r.pre.is_empty() {
                return Err(shape("coeff_sum", format!("term {i}: the product needs preludes {:?}", r.pre)));
            }
            acc = Some(match acc {
                None => r.out,
                Some(a) => {
                    let s = sh.add(&a, &r.out)?;
                    if !s.pre.is_empty() {
                        return Err(shape("coeff_sum", format!("term {i}: the sum needs preludes {:?}", s.pre)));
                    }
                    s.out
                }
            });
        }
        Ok((acc.ok_or_else(|| shape("coeff_sum", "no terms"))?, scale))
    }

    /// `out = sum_r cts[r] * pt_r` (see the type). `out` must not be one of `cts`. Asynchronous on `s`.
    #[allow(clippy::too_many_arguments)]
    pub fn sum<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, sh: &Shadow, out: &mut Ct<'_, W>, cts: &[&Ct<'_, W>], rows: &[*const f32]) -> Result<()> {
        if cts.len() != rows.len() || cts.is_empty() {
            return Err(shape("coeff_sum", format!("{} ciphertexts, {} rows", cts.len(), rows.len())));
        }
        let metas: Vec<CtMeta> = cts.iter().map(|c| c.meta).collect();
        let (meta, scale) = Self::sum_meta(sh, &metas)?;
        let l = top_limb(ctx.shape, metas[0].level)? as usize + 1;
        if l > self.max_rows {
            return Err(shape("coeff_sum", format!("{l} limbs, the scratch holds {} (CoeffRowsDevice::max_rows)", self.max_rows)));
        }
        let ob = out.buf.w().base;
        if cts.iter().any(|c| c.buf.r().base == ob) || rows.iter().any(|r| r.is_null()) {
            return Err(shape("coeff_sum", "the output aliases a term, or a row pointer is null"));
        }
        for (j, &(b0, b1)) in chunk_bounds(cts.len(), self.chunk.clamp(1, COEFF_MAXT)).iter().enumerate() {
            let (cc, rc) = (&cts[b0..b1], &rows[b0..b1]);
            let a = self.args(ctx, ob, scale, l, cc, rc, j > 0);
            // the launch on stored NTT rows when they hold all of its rows (the same words)
            let x = self.ntt_args(&a, cc.len())?;
            let ovf = x.is_none();
            if let Some(done) = self.check.as_mut() {
                // the reference (pad 3) first, then this path from the same input words
                let rl: Vec<usize> = (0..l).collect();
                let before = [out.buf.download_rows(s, 0, 0, &rl)?, out.buf.download_rows(s, 0, 1, &rl)?];
                let o0 = self.overflow.download(s)?[0];
                let mut r = a;
                r.pad = 3;
                // SAFETY: as below
                launch_result("coeff_sum", unsafe { (ctx.table.coeff_sum)(&r, s.raw()) })?;
                let want = [out.buf.download_rows(s, 0, 0, &rl)?, out.buf.download_rows(s, 0, 1, &rl)?];
                let o1 = self.overflow.download(s)?[0];
                out.buf.upload_rows(s, 0, 0, &rl, &before[0])?;
                out.buf.upload_rows(s, 0, 1, &rl, &before[1])?;
                // SAFETY: as below
                launch_result("coeff_sum", unsafe { (ctx.table.coeff_sum)(x.as_ref().unwrap_or(&a), s.raw()) })?;
                let got = [out.buf.download_rows(s, 0, 0, &rl)?, out.buf.download_rows(s, 0, 1, &rl)?];
                let o2 = self.overflow.download(s)?[0];
                let bad: usize = (0..2).map(|p| want[p].iter().zip(&got[p]).filter(|(x, y)| x != y).count()).sum();
                // (stored rows count no clamped coefficients: their fill did)
                if bad > 0 || (ovf && o2 - o1 != o1 - o0) {
                    return Err(shape("coeff_sum", format!("PC_COEFF_CHECK: pad {} vs the reference: {bad} words differ, overflow +{} vs +{} ({} terms, {l} limbs, chunk {j})", self.flags, o2 - o1, o1 - o0, cc.len())));
                }
                *done += 1;
                if done.is_power_of_two() || *done % 1000 == 0 {
                    eprintln!("[coeff_check] {done} chunks equal to the reference (pad {} vs 3)", self.flags);
                }
                continue;
            }
            Self::launch(ctx, s, x.as_ref().unwrap_or(&a))?;
        }
        out.meta = meta;
        Ok(())
    }

    /// One launch's arguments: the terms `cc` times the rows `rc` (at most COEFF_MAXT) into the output at `ob`.
    #[allow(clippy::too_many_arguments)]
    fn args<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, ob: *mut c_void, scale: f64, l: usize, cc: &[&Ct<'_, W>], rc: &[*const f32], accumulate: bool) -> CoeffArgs {
        let mut a = CoeffArgs {
            scratch: self.scratch.vptr_mut(),
            out: ob,
            fw: ctx.ntt.fw.vptr(),
            fws: ctx.ntt.fws.vptr(),
            pr: ctx.pr(),
            overflow: self.overflow.dptr_mut(),
            part_stride: ctx.lay.poly_words() as u64,
            scale,
            n: cc.len() as i32,
            l: l as i32,
            accumulate: accumulate as i32,
            pad: self.flags,
            rows: [std::ptr::null(); COEFF_MAXT],
            ct: [std::ptr::null(); COEFF_MAXT],
            outs: [std::ptr::null_mut(); COEFF_MAXM],
            m: 0,
            pad2: 0,
        };
        for (i, (c, r)) in cc.iter().zip(rc).enumerate() {
            a.ct[i] = c.buf.r().base as *const c_void;
            a.rows[i] = *r;
        }
        a
    }

    fn launch<M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, a: &CoeffArgs) -> Result<()> {
        // SAFETY: scratch holds COEFF_MAXT x max_rows >= n x l rows (+ the rounded coefficients); every term
        // ciphertext and the output are full-layout single ciphertexts (rows 0..l of both parts); the rows point at N
        // device floats each (callers check l and the pointers)
        Ok(launch_result("coeff_sum", unsafe { (ctx.table.coeff_sum)(a, s.raw()) })?)
    }

    /// `outs[k] = sum_r cts[r] * pt_kr` for every k (`rows[k]`: member k's rows, term order of `cts`): the sums of a
    /// group over one term set, run chunk by chunk (`group_chunk` terms) across the members, so a chunk's term
    /// ciphertexts and expanded rows are read from memory once. The same words as one `sum` per member. No output
    /// may be a term or another output. Asynchronous on `s` (but PC_COEFF_CHECK).
    #[allow(clippy::too_many_arguments)]
    pub fn sum_group<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, sh: &Shadow, outs: &mut [&mut Ct<'_, W>], cts: &[&Ct<'_, W>], rows: &[Vec<*const f32>]) -> Result<()> {
        if outs.is_empty() || outs.len() != rows.len() || cts.is_empty() || rows.iter().any(|r| r.len() != cts.len()) {
            return Err(shape("coeff_sum_group", format!("{} outputs, {} row lists, {} ciphertexts", outs.len(), rows.len(), cts.len())));
        }
        let metas: Vec<CtMeta> = cts.iter().map(|c| c.meta).collect();
        let (meta, scale) = Self::sum_meta(sh, &metas)?;
        let l = top_limb(ctx.shape, metas[0].level)? as usize + 1;
        if l > self.max_rows {
            return Err(shape("coeff_sum_group", format!("{l} limbs, the scratch holds {} (CoeffRowsDevice::max_rows)", self.max_rows)));
        }
        let obs: Vec<*mut c_void> = outs.iter_mut().map(|o| o.buf.w().base).collect();
        if obs.iter().enumerate().any(|(k, &ob)| cts.iter().any(|c| c.buf.r().base == ob) || obs[..k].contains(&ob)) || rows.iter().flatten().any(|r| r.is_null()) {
            return Err(shape("coeff_sum_group", "an output aliases a term or another output, or a row pointer is null"));
        }
        let o0 = match self.check {
            Some(_) => self.overflow.download(s)?[0],
            None => 0,
        };
        // `multi` members per launch (the last launch of a chunk takes the rest), chunks of at most MAXT / multi terms
        let mm = self.multi.clamp(1, COEFF_MAXM).min(obs.len());
        let mut stored = false;
        for (j, &(b0, b1)) in chunk_bounds(cts.len(), self.group_chunk.clamp(1, COEFF_MAXT / mm)).iter().enumerate() {
            for k0 in (0..obs.len()).step_by(mm) {
                let k1 = (k0 + mm).min(obs.len());
                let mut a = self.args(ctx, obs[k0], scale, l, &cts[b0..b1], &rows[k0][b0..b1], j > 0);
                if k1 - k0 > 1 {
                    let c = b1 - b0;
                    a.m = (k1 - k0) as i32;
                    for k in k0..k1 {
                        a.outs[k - k0] = obs[k];
                        a.rows[(k - k0) * c..(k - k0 + 1) * c].copy_from_slice(&rows[k][b0..b1]);
                    }
                }
                // on stored NTT rows when they hold every row of the launch (the same words)
                let nr = (b1 - b0) * (k1 - k0);
                let x = self.ntt_args(&a, nr)?;
                stored |= x.is_some();
                Self::launch(ctx, s, x.as_ref().unwrap_or(&a))?;
            }
        }
        for o in outs.iter_mut() {
            o.meta = meta;
        }
        if self.check.is_some() {
            // every member again as one sum of the reference kernel (pad 3, MAXT chunks), over its group result
            let o1 = self.overflow.download(s)?[0];
            let rl: Vec<usize> = (0..l).collect();
            let flags = std::mem::replace(&mut self.flags, 3);
            let mut bad = 0;
            for (k, o) in outs.iter_mut().enumerate() {
                let got = [o.buf.download_rows(s, 0, 0, &rl)?, o.buf.download_rows(s, 0, 1, &rl)?];
                for (j, &(b0, b1)) in chunk_bounds(cts.len(), COEFF_MAXT).iter().enumerate() {
                    let a = self.args(ctx, obs[k], scale, l, &cts[b0..b1], &rows[k][b0..b1], j > 0);
                    Self::launch(ctx, s, &a)?;
                }
                let want = [o.buf.download_rows(s, 0, 0, &rl)?, o.buf.download_rows(s, 0, 1, &rl)?];
                bad += (0..2).map(|p| want[p].iter().zip(&got[p]).filter(|(x, y)| x != y).count()).sum::<usize>();
            }
            self.flags = flags;
            let o2 = self.overflow.download(s)?[0];
            if bad > 0 || (!stored && o2 - o1 != o1 - o0) {
                return Err(shape("coeff_sum_group", format!("PC_COEFF_CHECK: the group ({} members, {} terms, {l} limbs) vs one reference sum per member: {bad} words differ, overflow +{} vs +{}", outs.len(), cts.len(), o1 - o0, o2 - o1)));
            }
            let done = self.check.as_mut().map_or(0, |d| {
                *d += outs.len() as u64;
                *d
            });
            eprintln!("[coeff_check] group of {} sums x {} terms equal to the reference ({done} checked)", outs.len(), cts.len());
        }
        Ok(())
    }

    /// Coefficients clamped since setup (nonzero = a row past the int64 range at its scale: a wrong result).
    /// Synchronous on `s`.
    pub fn overflows(&self, s: &Stream<Compute>) -> Result<u64> {
        Ok(self.overflow.download(s)?.first().copied().unwrap_or(0))
    }
}
