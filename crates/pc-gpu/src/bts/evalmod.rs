//! Seam `ModEval`, implementation: the EvalMod program executor. The program is `pc_shadow::evalmod` (FIDESlib
//! btsEvalMod / approxModReduction / evalChebyshevSeries with lazy Paterson-Stockmeyer / double angle replayed on
//! metadata, device ops recorded with their integer constants), peephole-fused (`EmProgram::fused`); every op runs
//! once for a batch of `kk` ciphertexts. Complex payload (dense route): Re and Im chains as ONE batch of 2K when it
//! fits a launch; real payload (`Route::real`): one chain. Relinearizations use `KskSource::Regen` or `Cached`;
//! rescales are composite one-pass kernels with a preceding MulConst folded in (exact); a Regen relinearization the
//! program rescales next has its ModDown fused with that rescale (`RelinRescale`). Details: docs/ARCHITECTURE.md
//! "pc-gpu EvalMod".
use super::cts::{md_plan, md_plan_bytes, MdPlan};
use super::BtsCx;
use crate::context::{Context, DevStrategy, DevWord};
use crate::error::{shape, Result};
use crate::ks::{self, DotIo, DotRows, KeyGroup, KskSource, View};
use crate::ntt::{self, Dir, RowList};
use crate::poly::{CtBuf, Layout};
use pc_core::modmul::{invmod, mulmod, shoup};
use pc_cuda::{launch_result, Arena, Compute, ConstBuf, Lane, Stream};
use pc_kernels::{AddConstArgs, EwArgs, MdEpiArgs, MulTableArgs, PolyRef, RescaleArgs, TensorArgs, WsumArgs, WsumKArgs, MdEpiToArgs};
use pc_shadow::evalmod::{build_evalmod, build_evalmod_opts, EmOp, EmProgram, Epi, PsPlan};
use pc_shadow::fides::FMeta;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::ffi::c_void;

/// Which EvalMod.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmMode {
    /// Re / Im chains (FIDESlib approxModReduction).
    Complex,
    /// One chain on x + conj(x) (approxModReductionReal).
    Real,
}

/// Composite rescale tables of one top (composite one-pass rescale plan) and row lists for kk_max cts.
struct RescalePlan<'a, W: DevWord> {
    top: usize,
    /// primes dropped (the chain's composite degree, 1 or 2)
    d: usize,
    a: ScalarPair<'a, W>,
    b: ScalarPair<'a, W>,
    alpha: ScalarPair<'a, W>,
    qam: ConstBuf<'a, W>,
    qbm: ConstBuf<'a, W>,
    qinv_ab: u64,
    c_ab: u64,
    /// alpha_i by row (host, for folds)
    alpha_host: Vec<u64>,
    intt: RowList<'a>,
    ntt: RowList<'a>,
}

struct ScalarPair<'a, W: DevWord> {
    v: ConstBuf<'a, W>,
    s: ConstBuf<'a, W>,
}

impl<'a, W: DevWord> ScalarPair<'a, W> {
    fn new<S: Lane>(arena: &'a Arena, s: &Stream<S>, primes: &[u64], vals: &[u64]) -> Result<Self> {
        let (v, sh): (Vec<W>, Vec<W>) = vals
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let p = primes[i % primes.len()];
                let c = shoup(W::from_u64(x % p), W::from_u64(p));
                (c.w, c.w_prime)
            })
            .unzip();
        Ok(ScalarPair { v: ConstBuf::new(arena, "bts.em", s, &v)?, s: ConstBuf::new(arena, "bts.em", s, &sh)? })
    }
}

/// Rows of a dot over a stored dense key at limb top `top` with special prime ids `specials` (ascending), and how many
/// of them sit at slot = prime id (Q ids: 0..=top, then a level key's idle ones); the rest are P rows.
fn cached_rows(top: usize, specials: &[usize], nq: usize) -> (Vec<u32>, usize) {
    let r: Vec<u32> = (0..=top).chain(specials.iter().copied()).map(|t| t as u32).collect();
    let q = r.iter().filter(|&&t| (t as usize) < nq).count();
    (r, q)
}

/// Slots a P row of a key stored up to Q id `q_top` sits below its prime id.
fn slot_shift(q_top: usize, nq: usize) -> usize {
    nq - 1 - q_top
}

/// Weights of `alpha c + beta dot - beta conv` on rows 0..lo (wsum: 3 blocks of lo).
fn cached_epi_weights(al: &[u64], be: &[u64], primes: &[u64], lo: usize) -> Vec<u64> {
    let neg = (0..lo).map(|i| (primes[i] - be[i]) % primes[i]);
    al[..lo].iter().chain(&be[..lo]).copied().chain(neg).collect()
}

/// The fused relinearization-rescale's dot over a stored key (`KskSource::Cached`, `ks::em_fuse_cached`): every row in
/// one `ks_dot` (two for a level key, whose P rows are read through base pointers moved by `slot_shift`), and the
/// weights of the Q-row epilogue, a `wsum`. The same words as the regen dots and their fused epilogue.
struct CachedDot<'a, W: DevWord> {
    /// per run: key base pointers (tables of one key)
    kb: [ConstBuf<'a, u64>; 2],
    ka: [ConstBuf<'a, u64>; 2],
    rows: ConstBuf<'a, u32>,
    /// rows of each run
    n: [usize; 2],
    /// words between digits
    stride: u64,
    wq: ScalarPair<'a, W>,
}

impl<'a, W: DevWord> CachedDot<'a, W> {
    #[allow(clippy::too_many_arguments)]
    fn new<M: DevStrategy<W>>(arena: &'a Arena, s: &Stream<Compute>, ctx: &Context<'_, W, M>, key: &dyn crate::ks::KsKeyRef, top: usize, specials: &[usize], al: &[u64], be: &[u64]) -> Result<Option<Self>> {
        let Some(sl) = key.dense_slots() else { return Ok(None) };
        let (nq, n) = (ctx.lay.nq, ctx.lay.n);
        let idle = specials.iter().copied().filter(|&t| t < nq).max().unwrap_or(top);
        if top > sl.q_top || idle > sl.q_top || sl.srows != sl.q_top + 1 + ctx.lay.kp {
            return Err(shape("evalmod stored key", format!("top {top}, idle to {idle}, key to {} with {} slots", sl.q_top, sl.srows)));
        }
        let (rows, q) = cached_rows(top, specials, nq);
        let shift = slot_shift(sl.q_top, nq) * n;
        // one run when the slots are the prime ids
        let cut = if shift == 0 { rows.len() } else { q };
        let at = |p: *const c_void, w: usize| (p as *const W).wrapping_sub(w) as u64;
        let tab = |p: *const c_void| -> Result<[ConstBuf<'a, u64>; 2]> { Ok([ConstBuf::new(arena, "bts.em", s, &[at(p, 0)])?, ConstBuf::new(arena, "bts.em", s, &[at(p, shift)])?]) };
        let primes = ctx.chain.primes();
        let lo = top - 1;
        Ok(Some(CachedDot {
            kb: tab(sl.b)?,
            ka: tab(sl.a)?,
            n: [cut, rows.len() - cut],
            rows: ConstBuf::new(arena, "bts.em", s, &rows)?,
            stride: (sl.srows * n) as u64,
            wq: ScalarPair::new(arena, s, &primes[..lo], &cached_epi_weights(al, be, &primes, lo))?,
        }))
    }

    /// Arena bytes of `new` at `top` with `nsp` special rows.
    fn bytes(top: usize, nsp: usize) -> usize {
        4 * Arena::bytes_for::<u64>(1) + Arena::bytes_for::<u32>(top + 1 + nsp) + 2 * Arena::bytes_for::<W>(3 * (top - 1))
    }
}

/// The relinearization key's tables for the fused Q-row regen dot with the program's x2 / + constant / + buffer
/// epilogue (`ks_dot_regen` with `EpiArgs::dbl/k` and `add`; `ks::dot_regen` itself fixes them to 0): the seed and
/// either dense prime-id `b` rows or the key's in-place table (packed / banded `b`).
struct RegenEpi<'a> {
    kb: ConstBuf<'a, u64>,
    autok: ConstBuf<'a, u32>,
    seed: *const u32,
    digit_of: ConstBuf<'a, i32>,
    /// Q rows 0..=top by top
    rows: BTreeMap<usize, ConstBuf<'a, u32>>,
    key_digit_stride: u64,
    /// packed / banded relin key: its `b` read in place (ABI 7); default (null) = the dense rows of `kb`
    key: pc_kernels::KeyTab,
}

/// The ModDown of a Regen relinearization at `top` fused with the rescale the program runs right after it (`Mult;
/// Rescale` of the product, with the program's x2 and + k): the extended product is `V = P c + dot + P k` (c the
/// tensor and dot the key inner product, both doubled by the tensor on x2; k the raw constant), and the result is
/// round(V / (P q_a q_b)) = (V - conv) (P q_a q_b)^-1 with conv the exact centred conversion of V from P and the two
/// tops (the CtS stages' fused end), i.e. `(c + k) (q_a q_b)^-1 + (dot - conv) (P q_a q_b)^-1` on rows 0..top-2: one
/// rounding (<= 1/2), as the record's relinearize, x2, + k, rescale up to its ModDown's approximation. One NTT of the
/// remaining rows instead of the ModDown's and the rescale's.
struct RelinRescale<'a, W: DevWord> {
    /// dot rows: top - 1, top, then the special rows
    rows: ConstBuf<'a, u32>,
    /// INTT of those rows of `ks.ext`, the exact conversion into rows 0..top-2 of `ks.conv`, their NTT
    md: MdPlan<'a>,
    /// (q_a q_b)^-1 and (P q_a q_b)^-1 by prime id
    alpha: ScalarPair<'a, W>,
    beta: ScalarPair<'a, W>,
    /// wsum weights of `P c + dot` on the two tops: P mod q_(top-1), P mod q_top, 1, 1
    wtop: ScalarPair<'a, W>,
    /// the stored key's dot (`ks::em_fuse_cached`)
    cached: Option<CachedDot<'a, W>>,
}

/// A fused relinearization-rescale at a top over a level relinearization key (`keys::LevelRelinSpec`): fewer
/// digits, special modulus P' = P x the Q primes idle above the level (`attach_level_keys`).
struct LevelKs<'a, W: DevWord> {
    lv: crate::ks::LevelPlan<'a>,
    digit_of: ConstBuf<'a, i32>,
    /// dot rows: top - 1, top, then the specials
    rows: ConstBuf<'a, u32>,
    nsp: usize,
    md: MdPlan<'a>,
    beta: ScalarPair<'a, W>,
    wtop: ScalarPair<'a, W>,
    /// the level key (None: the relinearization key's words stand in; timing experiments only)
    key: Option<LevelKey<'a>>,
    /// P' k on the two tops by epilogue constant index (the fused rescale's `RrConst::tops` over P')
    ktops: BTreeMap<usize, ConstBuf<'a, W>>,
    /// `Lazy::into` over P', by op
    lazy: BTreeMap<usize, LazyIn<'a, W>>,
    /// the stored level key's dot (`ks::em_fuse_cached`)
    cached: Option<CachedDot<'a, W>>,
}

/// A level relinearization key as the regen dots read it.
struct LevelKey<'a> {
    kb: ConstBuf<'a, u64>,
    seed: *const u32,
    tab: pc_kernels::KeyTab,
    stride: u64,
    _group: KeyGroup<'a>,
}

/// The plan of a fused relinearization-rescale at `top` over a level key's digits and P' (`keys::LevelRelinSpec`).
#[allow(clippy::too_many_arguments)]
fn level_ks<'a, W: DevWord, M: DevStrategy<W>>(
    arena: &'a Arena,
    s: &Stream<Compute>,
    ctx: &Context<'_, W, M>,
    top: usize,
    kk_max: usize,
    digs: Vec<Vec<usize>>,
    specials: Vec<usize>,
    consts: &[Vec<u64>],
    ks: &[usize],
    key: Option<LevelKey<'a>>,
    stored: Option<&dyn crate::ks::KsKeyRef>,
) -> Result<LevelKs<'a, W>> {
    let lay = ctx.lay;
    let nq = lay.nq;
    let primes = ctx.chain.primes();
    let a = digs.iter().map(|g| g.len()).max().unwrap_or(1);
    let lv = crate::ks::custom_level(arena, s, ctx, top, kk_max, digs, specials.clone())?;
    let digit_of: Vec<i32> = (0..lay.rows()).map(|t| if t <= top { (t / a) as i32 } else { -1 }).collect();
    let mut src = specials.clone();
    src.extend([top - 1, top]);
    let rws: Vec<u32> = [top - 1, top].into_iter().chain(specials.iter().copied()).map(|t| t as u32).collect();
    let pp: Vec<u64> = (0..nq).map(|i| specials.iter().fold(1u64, |acc, &x| mulmod(acc, primes[x] % primes[i], primes[i]))).collect();
    let qab = |i: usize| mulmod(primes[top] % primes[i], primes[top - 1] % primes[i], primes[i]);
    let be: Vec<u64> = (0..nq).map(|i| if i + 2 <= top { invmod(mulmod(qab(i), pp[i], primes[i]), primes[i]) } else { 0 }).collect();
    let mut ktops = BTreeMap::new();
    for &k in ks {
        let c = &consts[k];
        let t: Vec<W> = [top - 1, top].iter().map(|&t| W::from_u64(mulmod(c[t] % primes[t], pp[t], primes[t]))).collect();
        ktops.insert(k, ConstBuf::new(arena, "bts.em", s, &t)?);
    }
    let cached = match stored {
        Some(k) => {
            let al: Vec<u64> = (0..nq).map(|i| if i + 2 <= top { invmod(qab(i), primes[i]) } else { 0 }).collect();
            CachedDot::new(arena, s, ctx, k, top, &specials, &al, &be)?
        }
        None => None,
    };
    Ok(LevelKs {
        cached,
        lv,
        digit_of: ConstBuf::new(arena, "bts.em", s, &digit_of)?,
        rows: ConstBuf::new(arena, "bts.em", s, &rws)?,
        nsp: specials.len(),
        md: md_plan::<_, W>(arena, s, &lay, &primes, &(0..kk_max).collect::<Vec<_>>(), &[0, 1], &src, top - 1, true)?,
        beta: ScalarPair::new(arena, s, &primes[..nq], &be)?,
        wtop: ScalarPair::new(arena, s, &[primes[top - 1], primes[top]], &[pp[top - 1], pp[top], 1, 1])?,
        key,
        ktops,
        lazy: BTreeMap::new(),
    })
}

/// A constant k of the fused relinearization-rescale at one top: k (q_a q_b)^-1 by prime id (rows 0..top-2, the
/// epilogue's part-0 term) and P k on the two tops (the extended product's).
struct RrConst<'a, W: DevWord> {
    q: ConstBuf<'a, W>,
    tops: ConstBuf<'a, W>,
}

/// Primes the rescale from limb top `top` drops: the level unit, but one at a single-prime level of a chain with an
/// alternating user region (`ScaleTables::drop`).
/// PC_FBS_MD (experiments; the exponential form's ModDown conversions): unset / `centre` = the mean-centred fast
/// conversion (`JobSpec::centre`: no bias, the exact one's precision measured to 3 digits, no double estimate),
/// `exact` = the HPS-exact one, `fast` = FIDESlib's fast one (its bias on slot 0).
fn md_mode() -> u8 {
    static M: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *M.get_or_init(|| match std::env::var("PC_FBS_MD").as_deref() {
        Ok("exact") => 0,
        Ok("fast") => 2,
        _ => 1,
    })
}

fn md_centre() -> bool {
    md_mode() == 1
}

pub fn em_drop(st: &pc_core::scale::ScaleTables, top: usize) -> usize {
    st.drop.get(top).copied().filter(|&g| g > 0).unwrap_or(st.d)
}

/// The program's `Mult; Rescale` pairs `RelinRescale` serves: (top, the epilogue's constant index) per pair. Its
/// conversion drops two primes (q_a q_b): only the rescales that drop two (none on a chain of level unit 1, the
/// two-prime levels of an alternating user region).
fn relin_rescale_pairs(ops: &[EmOp], st: &pc_core::scale::ScaleTables) -> Vec<(usize, Option<usize>)> {
    (0..ops.len()).filter_map(|i| fused_rescale_at(ops, i).map(|(n, k, _)| (n - 1, k))).filter(|&(t, _)| em_drop(st, t) == 2).collect()
}

/// The `Mult; Rescale` (or `Mult; Add dst += / -= y; Rescale`) at op `i` that `RelinRescale` serves: (rows, the
/// epilogue's constant index, the addend (y, sub)).
fn fused_rescale_at(ops: &[EmOp], i: usize) -> Option<(usize, Option<usize>, Option<(usize, bool)>)> {
    let (dst, n, epi) = match ops.get(i)? {
        EmOp::Mult { dst, n, epi, .. } | EmOp::MultAcc { dst, n, epi, .. } => (*dst, *n, *epi),
        _ => return None,
    };
    if n < 3 {
        return None;
    }
    match (ops.get(i + 1), ops.get(i + 2)) {
        (Some(EmOp::Rescale { x, n: n2, k: None }), _) if *x == dst && *n2 == n => Some((n, epi.k, None)),
        (Some(EmOp::Add { dst: d, a, b, n: n2, sub }), Some(EmOp::Rescale { x, n: n3, k: None })) if *d == dst && *a == dst && *b != dst && *n2 == n && *x == dst && *n3 == n => {
            Some((n, epi.k, Some((*b, *sub))))
        }
        _ => None,
    }
}

/// Program values an op reads and writes.
fn reads_writes(op: &EmOp) -> (Vec<usize>, Vec<usize>) {
    match op {
        EmOp::Copy { dst, src, .. } => (vec![*src], vec![*dst]),
        EmOp::Add { dst, a, b, .. } => (vec![*a, *b], vec![*dst]),
        EmOp::MulConst { x, .. } | EmOp::AddConst { x, .. } | EmOp::Rescale { x, .. } => (vec![*x], vec![*x]),
        EmOp::Mult { dst, a, b, .. } => (vec![*a, *b], vec![*dst]),
        EmOp::MultAcc { dst, pairs, .. } => (std::iter::once(*dst).chain(pairs.iter().flat_map(|p| [p.0, p.1])).collect(), vec![*dst]),
        EmOp::WSum { dst, srcs, .. } => (srcs.clone(), vec![*dst]),
        EmOp::MulI { x, .. } => (vec![*x], vec![*x]),
        EmOp::ConjSplit { x, d, .. } => (vec![*x], vec![*x, *d]),
    }
}

/// Two ops whose order does not matter (neither writes what the other reads or writes).
fn commute(a: &EmOp, b: &EmOp) -> bool {
    let ((ra, wa), (rb, wb)) = (reads_writes(a), reads_writes(b));
    !wa.iter().any(|v| rb.contains(v) || wb.contains(v)) && !wb.iter().any(|v| ra.contains(v))
}

/// Value `x` is not read after op `i` before it is written again.
fn dead_after(ops: &[EmOp], i: usize, x: usize) -> bool {
    for op in &ops[i + 1..] {
        let (r, w) = reads_writes(op);
        if r.contains(&x) {
            return false;
        }
        if w.contains(&x) {
            return true;
        }
    }
    x != 0
}

/// `PC_EM_MERGE_TAIL=1` (default off; read when a program is planned): the inner product that feeds the series' final
/// sum joins that sum's relinearization (`merge_tail`).
pub fn em_merge_tail() -> bool {
    std::env::var("PC_EM_MERGE_TAIL").is_ok_and(|v| v.trim() == "1")
}

/// `d = a b; d += y; .. d += p + q` (one relinearization for the first product, one for the sum) as
/// `y += a b + p + q` under one: the first product's tensor is taken where the sum's are, on the same rows, so the
/// value is the same and one key switch with its rounding goes. Only where a, b and y stay as they are up to the sum,
/// nothing else reads d or y, and d is d until the ops after the sum write it again (there y takes its name).
/// Works on a program before its buffers are assigned.
pub fn merge_tail(mut ops: Vec<EmOp>) -> Vec<EmOp> {
    let mut j = 0;
    while j < ops.len() {
        if let Some((i, y, first)) = tail_product(&ops, j) {
            let EmOp::MultAcc { dst: d, .. } = ops[j] else { unreachable!() };
            // d's reads and writes from the sum on are y's, up to d's next definition from other values
            for op in &mut ops[j..] {
                let (r, w) = reads_writes(op);
                if w.contains(&d) && !r.contains(&d) {
                    break;
                }
                for v in ids_mut(op) {
                    if *v == d {
                        *v = y;
                    }
                }
            }
            if let EmOp::MultAcc { pairs, .. } = &mut ops[j] {
                pairs.push(first);
            }
            ops.drain(i..i + 2);
            j -= 2;
        }
        j += 1;
    }
    ops
}

/// The product at op i (its add at i + 1) that `merge_tail` moves into the two-pair sum at op j: (i, the addend, the pair).
fn tail_product(ops: &[EmOp], j: usize) -> Option<(usize, usize, (usize, usize))> {
    let EmOp::MultAcc { dst: d, pairs, n, epi } = &ops[j] else { return None };
    let plain = |e: &Epi| !e.dbl && e.k.is_none();
    if pairs.len() > 2 || !plain(epi) || pairs.iter().any(|p| p.0 == *d || p.1 == *d) {
        return None;
    }
    let i = (0..j).rev().find(|&t| reads_writes(&ops[t]).1.contains(d))?.checked_sub(1)?;
    let (EmOp::Mult { dst, a, b, n: n1, epi: e1 }, EmOp::Add { dst: d2, a: a2, b: y, n: n2, sub: false }) = (&ops[i], &ops[i + 1]) else { return None };
    if dst != d || d2 != d || a2 != d || n1 != n || n2 != n || !plain(e1) || y == d || pairs.iter().any(|p| p.0 == *y || p.1 == *y) {
        return None;
    }
    // a or b may be d itself (`d *= b`): the name then stands for the operand up to the sum
    let between = |x: usize, reads: bool| ops[i + 2..j].iter().any(|o| { let (r, w) = reads_writes(o); w.contains(&x) || (reads && r.contains(&x)) });
    if between(*d, true) || between(*y, true) || between(*a, false) || between(*b, false) || a == y || b == y {
        return None;
    }
    // y ends in the sum and d is not the output (value 0), so y can carry the sum
    let after = ops[j + 1..].iter().any(|o| { let (r, w) = reads_writes(o); r.contains(y) || w.contains(y) });
    (*y != 0 && *d != 0 && !after).then_some((i, *y, (*a, *b)))
}

/// Moves the ops between a relinearization and the rescale of its result out of the way (before the Mult, or
/// after the rescale, where they commute), keeping one `dst +/-= y` between them, so the pair runs as one fused
/// relinearization-rescale (`RelinRescale`); a `Copy z <- dst; Rescale z` with dst dead after becomes
/// `Rescale dst; Copy z <- dst`. The same values in the same buffers: without the fusion the program computes
/// what the unscheduled one does, word for word.
pub fn schedule_relin_rescales(mut ops: Vec<EmOp>, st: &pc_core::scale::ScaleTables) -> Vec<EmOp> {
    let mut i = 0;
    // a transform may move other relinearizations ahead of this one: they are visited again (bounded)
    let mut budget = 4 * ops.len();
    while i < ops.len() {
        let (dst, n) = match &ops[i] {
            EmOp::Mult { dst, n, .. } | EmOp::MultAcc { dst, n, .. } if *n >= 3 => (*dst, *n),
            _ => {
                i += 1;
                continue;
            }
        };
        if fused_rescale_at(&ops, i).is_some() {
            i += 1;
            continue;
        }
        // the rescale of dst (or of its copy z, dst dead after) with only commuting ops and at most one add between
        let mut r = None;
        for j in i + 1..ops.len() {
            match &ops[j] {
                EmOp::Rescale { x, n: n2, k: None } if *x == dst && *n2 == n => {
                    r = Some((j, None));
                    break;
                }
                EmOp::Copy { dst: z, src, n: n2 } if *src == dst && *n2 == n && *z != dst => {
                    if let Some(EmOp::Rescale { x, n: n3, k: None }) = ops.get(j + 1) {
                        if x == z && *n3 == n && dead_after(&ops, j + 1, dst) {
                            r = Some((j, Some(*z)));
                        }
                    }
                    break;
                }
                op => {
                    let (rd, wr) = reads_writes(op);
                    if rd.contains(&dst) || wr.contains(&dst) {
                        let ok = matches!(op, EmOp::Add { dst: dd, a, b, n: n2, .. } if *dd == dst && *a == dst && *b != dst && *n2 == n);
                        if !ok {
                            break;
                        }
                    }
                }
            }
        }
        let Some((j, copy_to)) = r else {
            i += 1;
            continue;
        };
        let mid: Vec<usize> = (i + 1..j).collect();
        let adds: Vec<usize> = mid.iter().copied().filter(|&m| reads_writes(&ops[m]).1.contains(&dst)).collect();
        if adds.len() > 1 {
            i += 1;
            continue;
        }
        let add = adds.first().copied();
        let (mut before, mut after) = (Vec::new(), Vec::new());
        let mut ok = true;
        for &m in &mid {
            if Some(m) == add {
                continue;
            }
            let o = &ops[m];
            let past_add = add.is_some_and(|a| m > a);
            let jumps_after = after.iter().all(|&a: &usize| commute(&ops[a], o));
            if commute(&ops[i], o) && jumps_after && (!past_add || commute(&ops[add.unwrap()], o)) {
                before.push(m);
            } else if add.map_or(true, |a| m > a || commute(&ops[a], o)) && copy_to.map_or(true, |z| !reads_writes(o).0.contains(&z) && !reads_writes(o).1.contains(&z)) {
                after.push(m);
            } else {
                ok = false;
                break;
            }
        }
        if !ok {
            i += 1;
            continue;
        }
        let mut sched: Vec<EmOp> = before.iter().map(|&m| ops[m].clone()).collect();
        sched.push(ops[i].clone());
        if let Some(a) = add {
            sched.push(ops[a].clone());
        }
        match copy_to {
            None => sched.push(ops[j].clone()),
            Some(z) => {
                sched.push(EmOp::Rescale { x: dst, n, k: None });
                sched.push(EmOp::Copy { dst: z, src: dst, n: n - em_drop(st, n - 1) });
            }
        }
        sched.extend(after.iter().map(|&m| ops[m].clone()));
        let end = if copy_to.is_some() { j + 2 } else { j + 1 };
        ops.splice(i..end, sched);
        budget = budget.saturating_sub(1);
        if budget == 0 {
            i += before.len() + 1;
        }
    }
    ops
}

/// `PC_EM_GROUP=<n>` (default 0 = off; at most 4): up to n independent products of an EvalMod at one level (the Chebyshev
/// powers of one depth, the giant steps') run as one fused relinearization-rescale, one launch per key-switching stage,
/// and a value rescaled twice is rescaled once. Same words.
pub fn em_group() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_EM_GROUP").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&g| g > 1).map_or(1, |g| g.min(ks::REGEN_KMAX)))
}

/// `PC_EM_RS_GROUP=<n>` (default 0 = off; at most 4): up to n independent rescales of an EvalMod at one level, without a
/// constant, run as one launch sequence; at most `PC_EM_RS_ROWS` rows of the forward transform (default 256). Same words.
/// Read when a program is planned.
pub fn em_rs_group() -> usize {
    std::env::var("PC_EM_RS_GROUP").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&g| g > 1).map_or(1, |g| g.min(pc_kernels::NTT_EOUTS / 2))
}

fn em_rs_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_EM_RS_ROWS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256))
}

/// Ciphertexts per EvalMod buffer (`BtsWorkShape::em_kk`) the grouped rescales have source tables for.
const RS_STRIDES: usize = 4;

static GROUPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Products that ran in a batch of two or more since the process started (PC_EM_GROUP).
pub fn em_grouped() -> usize {
    GROUPED.load(std::sync::atomic::Ordering::Relaxed)
}

static RS_GROUPED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Lone rescales that ran in a batch since the process started (PC_EM_RS_GROUP).
pub fn em_rs_grouped() -> usize {
    RS_GROUPED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Ciphertexts the relinearization-rescale plans cover for programs of up to `kk_max`: groups of `g` products, at most 6.
fn group_kk(kk_max: usize, g: usize) -> usize {
    if g > 1 { kk_max.max((kk_max * g).min(6)) } else { kk_max }
}

/// Ops of the fused relinearization-rescale at op `i` (a drop of two primes): (its length, its rows).
fn fused_len(ops: &[EmOp], i: usize, st: &pc_core::scale::ScaleTables) -> Option<(usize, usize)> {
    fused_rescale_at(ops, i).filter(|&(n, _, _)| em_drop(st, n - 1) == 2).map(|(n, _, add)| (2 + add.is_some() as usize, n))
}

/// `b` may run in one batch after `a` started: it neither reads nor writes what `a` writes. It may write what `a` reads,
/// factors and addend: a product's tensor and its addition are issued before the next product's tensor.
fn batches_after(a: &[EmOp], b: &[EmOp]) -> bool {
    let w: Vec<usize> = a.iter().flat_map(|o| rw(o).1).collect();
    !b.iter().any(|o| {
        let (r, x) = rw(o);
        r.iter().chain(&x).any(|v| w.contains(v))
    })
}

/// `Copy z <- x; Rescale z` a second time (same rows and constant, x and the first z unchanged up to the second's last
/// read): the second is dropped and the first read for it.
fn dedup_rescales(mut ops: Vec<EmOp>) -> Vec<EmOp> {
    let at = |ops: &[EmOp], i: usize| match (ops.get(i), ops.get(i + 1)) {
        (Some(EmOp::Copy { dst, src, n }), Some(EmOp::Rescale { x, n: m, k })) if x == dst && m == n && dst != src => Some((*dst, *src, *n, *k)),
        _ => None,
    };
    let mut i = 0;
    while i < ops.len() {
        if let Some((z1, x, n, k)) = at(&ops, i) {
            for b in i + 2..ops.len() {
                let Some((z2, x2, n2, k2)) = at(&ops, b) else { continue };
                if (x2, n2, k2) != (x, n, k) || z2 == z1 || z2 == 0 || z1 == 0 {
                    continue;
                }
                let last = (b + 2..ops.len()).rev().find(|&t| rw(&ops[t]).0.contains(&z2)).unwrap_or(b + 1);
                let once = !ops.iter().enumerate().any(|(t, o)| t != b && t != b + 1 && rw(o).1.contains(&z2));
                // (an op at `last` may write z1: it reads its operands first)
                if once && unwritten(&ops, i + 2, b, x) && unwritten(&ops, i + 2, last, z1) {
                    for o in ops[b + 2..].iter_mut() {
                        for v in ids_mut(o) {
                            if *v == z2 {
                                *v = z1;
                            }
                        }
                    }
                    ops.drain(b..b + 2);
                    break;
                }
            }
        }
        i += 1;
    }
    ops
}

/// `ops[head..end]` and then `ops[j..j + lj]` in a row, the ops between them before or after where they commute: how many
/// went before. None: some op does neither.
fn pull_next(ops: &mut Vec<EmOp>, head: usize, end: usize, j: usize, lj: usize) -> Option<usize> {
    let (mut before, mut after): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
    for m in end..j {
        if (head..end).chain(after.iter().copied()).all(|x| commute(&ops[x], &ops[m])) {
            before.push(m);
        } else if (j..j + lj).all(|x| commute(&ops[x], &ops[m])) {
            after.push(m);
        } else {
            return None;
        }
    }
    let order = before.iter().copied().chain(head..end).chain(j..j + lj).chain(after.iter().copied());
    let new: Vec<EmOp> = order.map(|x| ops[x].clone()).collect();
    ops.splice(head..j + lj, new);
    Some(before.len())
}

/// A rescale of its own by two primes without a constant at op `i`, `Copy x <- src; Rescale x` or `Rescale x`:
/// (its ops, its rows, x, src).
fn lone_rescale(ops: &[EmOp], i: usize, st: &pc_core::scale::ScaleTables) -> Option<(usize, usize, usize, usize)> {
    let (len, n, x, src) = match (&ops[i], ops.get(i + 1)) {
        (EmOp::Copy { dst, src, n }, Some(EmOp::Rescale { x, n: m, k: None })) if x == dst && m == n && dst != src => (2, *n, *x, *src),
        (EmOp::Rescale { x, n, k: None }, _) => (1, *n, *x, *x),
        _ => return None,
    };
    let of_product = (i.saturating_sub(2)..i).any(|h| fused_len(ops, h, st).is_some_and(|(l, _)| h + l > i));
    (em_drop(st, n - 1) == 2 && !of_product).then_some((len, n, x, src))
}

/// What the executor saves on `ops` by its fusions: the ops it skips, the products it batches and (`lazy`) the transforms
/// it puts off, with the plan of the last.
fn fusions_of(ops: &[EmOp], consts: &[Vec<u64>], st: &pc_core::scale::ScaleTables, g: usize, lazy: bool) -> ([usize; 3], Lazy) {
    let (ops, _) = assign_buffers(ops.to_vec());
    let fz = plan_fusions(&ops, consts, &st.q);
    let groups = if g > 1 { product_groups(&ops, &fz, st, g) } else { BTreeMap::new() };
    let lz = if lazy { plan_lazy(&ops, &fz, &groups, st) } else { Lazy::default() };
    ([fz.skip_a.iter().filter(|&&x| x).count(), groups.values().map(|c| c - 1).sum(), lz.from.len()], lz)
}

/// Moves independent lone rescales of one level next to each other, up to `r` in a row and `max_rows` rows, where no
/// fusion of the executor is lost (`g`: `group_products`' groups) and no transform put off is computed after all (`lazy`): a
/// rescale that takes part in one (`Lazy`) stays out of the batches. By the B200 fits, the put-off transform
/// they compete for saves 32 to 38 us (at any number of ciphertexts), the further rescale in a batch about 30 (of single
/// ciphertexts only). The same values.
fn group_rescales(mut ops: Vec<EmOp>, consts: &[Vec<u64>], st: &pc_core::scale::ScaleTables, g: usize, r: usize, max_rows: usize, lazy: bool) -> Vec<EmOp> {
    let (have, mut lz) = fusions_of(&ops, consts, st, g, lazy);
    let mut i = 0;
    while i < ops.len() {
        let Some((len, n, ..)) = lone_rescale(&ops, i, st).filter(|r| !lz.takes(i, r.0)) else {
            i += 1;
            continue;
        };
        let (mut head, mut end, mut count) = (i, i + len, 1);
        'grow: while count < r && (count + 1) * 2 * (n - 2) <= max_rows {
            for j in end..ops.len() {
                let Some((lj, nj, ..)) = lone_rescale(&ops, j, st) else { continue };
                if nj != n || lz.takes(j, lj) || (head..end).any(|a| (j..j + lj).any(|b| !commute(&ops[a], &ops[b]))) {
                    continue;
                }
                let mut t = ops.clone();
                let Some(before) = pull_next(&mut t, head, end, j, lj) else { continue };
                let (now, plan) = fusions_of(&t, consts, st, g, lazy);
                if now.iter().zip(&have).any(|(a, b)| a < b) {
                    continue;
                }
                (ops, lz) = (t, plan);
                head += before;
                end += before + lj;
                count += 1;
                continue 'grow;
            }
            break;
        }
        i = end;
    }
    ops
}

/// The runs of at most `r` adjacent lone rescales of one level that may share launches (no output is another's source or
/// output, none takes part in a fusion or in a transform put off), by first op: (rows, (x, source) of each, ops).
#[allow(clippy::type_complexity)]
fn rescale_groups(ops: &[EmOp], fz: &Fuse, lz: &Lazy, st: &pc_core::scale::ScaleTables, r: usize, max_rows: usize) -> BTreeMap<usize, (usize, Vec<(usize, usize)>, usize)> {
    let at = |i: usize| {
        let (len, n, x, src) = (i < ops.len()).then(|| lone_rescale(ops, i, st)).flatten()?;
        (!lz.takes(i, len) && !(i..i + len).any(|o| fz.skip_a[o] || fz.rfold.contains_key(&o))).then_some((len, n, x, src))
    };
    let mut out = BTreeMap::new();
    let mut i = 0;
    while i < ops.len() {
        let Some((len, n, x, src)) = at(i) else {
            i += 1;
            continue;
        };
        let (mut end, mut items) = (i + len, vec![(x, src)]);
        while items.len() < r && (items.len() + 1) * 2 * (n - 2) <= max_rows {
            let Some((lj, nj, y, from)) = at(end) else { break };
            if nj != n || items.iter().any(|&(a, b)| y == a || y == b || from == a) {
                break;
            }
            items.push((y, from));
            end += lj;
        }
        if items.len() > 1 {
            out.insert(i, (n, items, end - i));
        }
        i = end;
    }
    out
}

/// Moves independent fused relinearization-rescales of one level next to each other, up to `g` in a row: the ops between
/// two of them go before the first or after the second, where they commute. The same values.
pub fn group_products(mut ops: Vec<EmOp>, st: &pc_core::scale::ScaleTables, g: usize) -> Vec<EmOp> {
    let mut i = 0;
    while i < ops.len() {
        let Some((len, n)) = fused_len(&ops, i, st) else {
            i += 1;
            continue;
        };
        let (mut head, mut end, mut count) = (i, i + len, 1);
        'grow: while count < g {
            for j in end..ops.len() {
                let Some((lj, nj)) = fused_len(&ops, j, st) else { continue };
                if nj != n || !batches_after(&ops[head..end], &ops[j..j + lj]) {
                    continue;
                }
                let Some(before) = pull_next(&mut ops, head, end, j, lj) else { continue };
                head += before;
                end += before + lj;
                count += 1;
                continue 'grow;
            }
            break;
        }
        i = end;
    }
    ops
}

/// The runs of at most `g` adjacent fused relinearization-rescales of one level that may share launches, by first op.
fn product_groups(ops: &[EmOp], fz: &Fuse, st: &pc_core::scale::ScaleTables, g: usize) -> BTreeMap<usize, usize> {
    let mut out = BTreeMap::new();
    let mut i = 0;
    while i < ops.len() {
        let Some((len, n)) = fused_len(ops, i, st) else {
            i += 1;
            continue;
        };
        let (mut end, mut count) = (i + len, 1);
        while count < g {
            let Some((lj, nj)) = fused_len(ops, end, st) else { break };
            let y = fz.addend.get(&end).map(|a| a.0);
            if nj != n || !batches_after(&ops[i..end], &ops[end..end + lj]) || y.is_some_and(|y| ops[i..end].iter().any(|o| rw(o).1.contains(&y))) {
                break;
            }
            end += lj;
            count += 1;
        }
        if count > 1 {
            out.insert(i, count);
        }
        i = end;
    }
    out
}

/// One product of a (grouped) fused relinearization-rescale: `dst = rescale(relin(sum of pairs) [x2] [+ const] [+- add])`.
struct RrItem {
    dst: usize,
    pairs: Vec<(usize, usize)>,
    acc: bool,
    epi: Epi,
    /// `dst +/-= y` before the rescale
    add: Option<(usize, bool)>,
    /// `dst +/-= c y` in the tensor (`Fuse::addend`)
    ya: Option<(usize, usize, bool)>,
    /// its op in `Lazy::into`
    put: Option<usize>,
}

/// Lone rescales that run together: their rows before the drop, (output, source) buffers, ops, and per ciphertexts of a
/// buffer (1..=RS_STRIDES) the first pass's source rows from the program's first buffer.
struct RsGroup<'a> {
    n: usize,
    items: Vec<(usize, usize)>,
    ops: usize,
    soff: Vec<ConstBuf<'a, u32>>,
    /// The dropped and the kept rows of one ciphertext per item in the rescale workspace.
    tops: RowList<'a>,
    kept: RowList<'a>,
}

/// The host tables of an `RsGroup`: source rows per buffer size, dropped rows, kept rows.
#[allow(clippy::type_complexity)]
fn rs_group_rows(n: usize, items: &[(usize, usize)], np: usize) -> (Vec<Vec<u32>>, Vec<(u32, i32)>, Vec<(u32, i32)>) {
    let at = |c: usize, part: usize, t: usize| ((2 * c + part) * np + t) as u32;
    let rows = |lo: usize, hi: usize| -> Vec<(u32, i32)> { (0..items.len()).flat_map(|c| (0..2).flat_map(move |p| (lo..hi).map(move |t| (at(c, p, t), t as i32)))).collect() };
    let soff = (1..=RS_STRIDES).map(|e| items.iter().flat_map(|&(_, src)| (0..2).flat_map(move |p| (n - 2..n).map(move |t| at(src * e, p, t)))).collect()).collect();
    (soff, rows(n - 2, n), rows(0, n - 2))
}

/// An EvalMod program with its device constants, rescale plans and keys.
pub struct EvalModPlan<'a, W: DevWord> {
    pub mode: EmMode,
    pub ops: Vec<EmOp>,
    pub nslots: usize,
    pub in_meta: FMeta,
    pub out_meta: FMeta,
    /// constant rows by index: value + Shoup (by prime id; WSum rows are nsrc blocks of |Q|), raw (add_const)
    consts: Vec<ScalarPair<'a, W>>,
    raw: Vec<ConstBuf<'a, W>>,
    consts_host: Vec<Vec<u64>>,
    /// alpha_i c_i of the MulConst folded into a Rescale, by constant index
    fused_alpha: BTreeMap<usize, ScalarPair<'a, W>>,
    rescale: BTreeMap<usize, RescalePlan<'a, W>>,
    mono_3n2: ConstBuf<'a, W>,
    mono_n2: ConstBuf<'a, W>,
    conj: KeyGroup<'a>,
    relin: KeyGroup<'a>,
    /// Ciphertexts per op launch the plans cover.
    pub kk_max: usize,
    /// Ciphertexts the relinearization-rescale plans cover (`group_kk`), and the grouped products by first op.
    grp_kk: usize,
    groups: BTreeMap<usize, usize>,
    /// Lone rescales that share a launch sequence, by first op (PC_EM_RS_GROUP).
    rs_groups: BTreeMap<usize, RsGroup<'a>>,
    pub relin_source: KskSource,
    regen_epi: Option<RegenEpi<'a>>,
    /// Regen relinearizations fused with the rescale after them, by top (`RelinRescale`), and the epilogue constants
    /// rescaled for them, by (constant index, top); off: relinearize then rescale.
    rr: BTreeMap<usize, RelinRescale<'a, W>>,
    rr_k: BTreeMap<(usize, usize), RrConst<'a, W>>,
    pub fuse_rescale: bool,
    /// Exact executor fusions (`plan_fusions`) and their device tables: the wsum_multi weights by group head (one
    /// pair per output), the folded rescale constants by rescale op (index into `consts_host` / `fused_alpha`).
    fz: Fuse,
    levelks: BTreeMap<usize, LevelKs<'a, W>>,
    wmulti: BTreeMap<usize, Vec<ScalarPair<'a, W>>>,
    rfold_k: BTreeMap<usize, usize>,
    /// The transforms put off (`PC_EM_LAZY_NTT`): the plan, the weights of `d += E` by op of `from`, those of `into`.
    lz: Lazy,
    lz_e: BTreeMap<usize, ScalarPair<'a, W>>,
    lz_in: BTreeMap<usize, LazyIn<'a, W>>,
    /// The exponential form's key switches outside `RelinRescale` (the conjugations, the relinearizations at tops
    /// without a fused rescale) by top: the ModDown conversion with its bias removed (`ks::moddown_exact_specs`, the
    /// mean-centred one by default, `md_mode`). The fast one's bias sits on slot 0 of every ciphertext, which
    /// z = a e^(i th) turns into an amplitude / phase error (measured: GELU [-24.6, 24.6] complex 1.25e-4 -> 8.4e-6).
    /// Every other program: none (unchanged).
    md_exact: BTreeMap<usize, crate::bconv::BconvPlan<'a>>,
    bytes: usize,
    nq: usize,
}

/// The tops of a program's key switches that run `ks::moddown_conv` (conjugations: the complex entry and every
/// `ConjSplit`; relinearizations: every product's top).
fn md_tops(ops: &[EmOp], mode: EmMode, input: FMeta) -> std::collections::BTreeSet<usize> {
    let mut t = std::collections::BTreeSet::new();
    if mode == EmMode::Complex {
        t.insert(input.top as usize);
    }
    for op in ops {
        match op {
            EmOp::ConjSplit { n, .. } | EmOp::Mult { n, .. } | EmOp::MultAcc { n, .. } => {
                t.insert(n - 1);
            }
            _ => {}
        }
    }
    t
}

/// The exponential form of a trigonometric FBS (a `ConjSplit` in the program) runs its key switches over the exact
/// ModDown; every other program (plain tables, the sine and paired forms) keeps the fast one, unchanged.
fn exact_md_program(ops: &[EmOp]) -> bool {
    md_mode() != 2 && ops.iter().any(|o| matches!(o, EmOp::ConjSplit { .. }))
}

/// NTT of X^power on every Q prime (rows = prime id).
fn monomial_rows<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, power: usize) -> Vec<W> {
    let n = ctx.lay.n;
    let logn = n.trailing_zeros();
    let roots = ctx.chain.roots();
    ctx.chain
        .q
        .par_iter()
        .zip(roots.par_iter())
        .flat_map_iter(|(&p, &psi)| {
            let step = pc_core::modmul::powmod(psi, power as u64, p);
            let s2 = mulmod(step, step, p);
            let mut pw = vec![0u64; n];
            let mut v = step;
            for x in pw.iter_mut() {
                *x = v;
                v = mulmod(v, s2, p);
            }
            (0..n).map(move |i| W::from_u64(pw[(i as u32).reverse_bits() as usize >> (32 - logn)]))
        })
        .collect()
}

/// Program buffers referenced by `ops`.
fn slots_of(ops: &[EmOp]) -> usize {
    let mut m = 0;
    for op in ops {
        let ids: Vec<usize> = match op {
            EmOp::Copy { dst, src, .. } => vec![*dst, *src],
            EmOp::Add { dst, a, b, .. } => vec![*dst, *a, *b],
            EmOp::MulConst { x, .. } | EmOp::AddConst { x, .. } | EmOp::Rescale { x, .. } => vec![*x],
            EmOp::Mult { dst, a, b, .. } => vec![*dst, *a, *b],
            EmOp::MultAcc { dst, pairs, .. } => std::iter::once(*dst).chain(pairs.iter().flat_map(|p| [p.0, p.1])).collect(),
            EmOp::WSum { dst, srcs, .. } => std::iter::once(*dst).chain(srcs.iter().copied()).collect(),
            EmOp::MulI { x, .. } => vec![*x],
            EmOp::ConjSplit { x, d, .. } => vec![*x, *d],
        };
        m = ids.into_iter().fold(m, |m, i| m.max(i + 1));
    }
    m
}

fn ids_mut(op: &mut EmOp) -> Vec<&mut usize> {
    match op {
        EmOp::Copy { dst, src, .. } => vec![dst, src],
        EmOp::Add { dst, a, b, .. } => vec![dst, a, b],
        EmOp::MulConst { x, .. } | EmOp::AddConst { x, .. } | EmOp::Rescale { x, .. } => vec![x],
        EmOp::Mult { dst, a, b, .. } => vec![dst, a, b],
        EmOp::MultAcc { dst, pairs, .. } => std::iter::once(dst).chain(pairs.iter_mut().flat_map(|p| [&mut p.0, &mut p.1])).collect(),
        EmOp::WSum { dst, srcs, .. } => std::iter::once(dst).chain(srcs.iter_mut()).collect(),
        EmOp::MulI { x, .. } => vec![x],
        EmOp::ConjSplit { x, d, .. } => vec![x, d],
    }
}

/// Buffer assignment by liveness: the builder gives every program value its own buffer; two values whose
/// live ranges [first appearance, last appearance] (op indices, inclusive) are disjoint share one. Buffer 0 is the
/// input and the output (live throughout). Ranges include the op that ends one and starts the next, so no op ever
/// reads and writes one buffer it did not before. Run on the fused ops (fusion merges neighbouring ops' operands).
pub fn assign_buffers(mut ops: Vec<EmOp>) -> (Vec<EmOp>, usize) {
    let nv = slots_of(&ops).max(1);
    let (mut first, mut last) = (vec![usize::MAX; nv], vec![0usize; nv]);
    for (i, op) in ops.iter_mut().enumerate() {
        for v in ids_mut(op) {
            first[*v] = first[*v].min(i);
            last[*v] = last[*v].max(i);
        }
    }
    first[0] = 0;
    last[0] = usize::MAX;
    let mut order: Vec<usize> = (0..nv).filter(|&v| first[v] != usize::MAX).collect();
    order.sort_by_key(|&v| (first[v], v));
    let mut map = vec![usize::MAX; nv];
    let mut busy_until: Vec<usize> = Vec::new();
    for v in order {
        let p = match (v != 0).then(|| busy_until.iter().position(|&b| b < first[v])).flatten() {
            Some(p) => p,
            None => {
                busy_until.push(0);
                busy_until.len() - 1
            }
        };
        busy_until[p] = last[v];
        map[v] = p;
    }
    for op in ops.iter_mut() {
        for v in ids_mut(op) {
            *v = map[*v];
        }
    }
    (ops, busy_until.len().max(1))
}

/// Exact executor rewrites of the fused program (same residues, fewer launches), on program value ids:
/// * `Copy d <- s` followed only by `d = d +- s` steps (n rows each): one `WSum d = m s` with m = 1 +- 1 ... as a new
///   constant row (m mod q_i; FIDESlib's double-angle `x - 3y` prologue);
/// * `Copy d <- s` where s is never referenced again (and d is not the output value 0): renamed (later ops use s).
/// Returns the ops and the constant rows extended by the new weights.
pub fn rewrite(ops: Vec<EmOp>, consts: &[Vec<u64>], q: &[u64]) -> (Vec<EmOp>, Vec<Vec<u64>>) {
    let nq = consts.first().map(|r| r.len()).unwrap_or(q.len());
    let mut consts = consts.to_vec();
    let mut out: Vec<EmOp> = Vec::with_capacity(ops.len());
    let mut i = 0;
    while i < ops.len() {
        if let EmOp::Copy { dst, src, n } = ops[i] {
            let mut m: i64 = 1;
            let mut j = i + 1;
            while let Some(EmOp::Add { dst: d, a, b, n: n2, sub }) = ops.get(j) {
                if *d != dst || *a != dst || *b != src || *n2 != n || src == dst {
                    break;
                }
                m += if *sub { -1 } else { 1 };
                j += 1;
            }
            if j > i + 1 {
                let row: Vec<u64> = (0..nq).map(|t| m.rem_euclid(q[t % q.len()] as i64) as u64).collect();
                consts.push(row);
                out.push(EmOp::WSum { dst, srcs: vec![src], n, k: consts.len() - 1 });
                i = j;
                continue;
            }
        }
        out.push(ops[i].clone());
        i += 1;
    }
    // copy renaming to a fixpoint (each pass removes one copy)
    loop {
        let mut hit = None;
        for (i, op) in out.iter().enumerate() {
            if let EmOp::Copy { dst, src, .. } = *op {
                if dst != 0 && dst != src && !out[i + 1..].iter().any(|o| ids(o).contains(&src)) {
                    hit = Some((i, dst, src));
                    break;
                }
            }
        }
        let Some((i, d, s)) = hit else { break };
        out.remove(i);
        for op in out[i..].iter_mut() {
            for v in ids_mut(op) {
                if *v == d {
                    *v = s;
                }
            }
        }
    }
    sink_copies(&mut out);
    (out, consts)
}

/// (read, written) value ids of an op (MultAcc accumulates onto dst's tensor: it reads dst).
fn rw(op: &EmOp) -> (Vec<usize>, Vec<usize>) {
    match op {
        EmOp::Copy { dst, src, .. } => (vec![*src], vec![*dst]),
        EmOp::Add { dst, a, b, .. } | EmOp::Mult { dst, a, b, .. } => (vec![*a, *b], vec![*dst]),
        EmOp::MulConst { x, .. } | EmOp::AddConst { x, .. } | EmOp::Rescale { x, .. } => (vec![*x], vec![*x]),
        EmOp::MultAcc { dst, pairs, .. } => (std::iter::once(*dst).chain(pairs.iter().flat_map(|p| [p.0, p.1])).collect(), vec![*dst]),
        EmOp::WSum { dst, srcs, .. } => (srcs.clone(), vec![*dst]),
        EmOp::MulI { x, .. } => (vec![*x], vec![*x]),
        EmOp::ConjSplit { x, d, .. } => (vec![*x], vec![*x, *d]),
    }
}

/// Sink every `Copy d <- s` down to the first op that writes d or s; the ops it passes read s for d. When it lands on
/// an in-place `Rescale d` / `MulConst d` / `Add d = d +- b`, the executor runs that op out of place from s (no copy).
fn sink_copies(ops: &mut Vec<EmOp>) {
    let mut i = 0;
    while i < ops.len() {
        let EmOp::Copy { dst: d, src: s, .. } = ops[i] else {
            i += 1;
            continue;
        };
        let mut j = i + 1;
        while j < ops.len() {
            let (r, w) = rw(&ops[j]);
            let _ = r;
            if w.contains(&d) || w.contains(&s) {
                break;
            }
            j += 1;
        }
        if j == i + 1 {
            i += 1;
            continue;
        }
        let copy = ops.remove(i);
        for op in ops[i..j - 1].iter_mut() {
            // these ops only read d (none writes d or s): read s instead
            for v in ids_mut(op) {
                if *v == d {
                    *v = s;
                }
            }
        }
        ops.insert(j - 1, copy);
        i = j;
    }
}

fn ids(op: &EmOp) -> Vec<usize> {
    let mut o = op.clone();
    ids_mut(&mut o).into_iter().map(|x| *x).collect()
}

/// One output of a `wsum_multi` group: (dst, rows, weights by group source (|srcs| blocks of |Q| rows), the AddConst
/// folded in (raw constant index)).
#[derive(Clone, Debug)]
pub struct WOut {
    pub dst: usize,
    pub n: usize,
    pub w: Vec<u64>,
    pub k: Option<usize>,
}

/// Exact executor fusions of the final program (buffer ids), decided at build (`plan_fusions`):
/// * `addend` (relinearization-rescale path only): a `Mult d; Add d -+= y; Rescale d` whose y is `c * s` (a MulConst on
///   y, in place or right after a `Copy y <- s`; y read by nothing else): the scaled add rides the tensor (`tensor_y`)
///   reading s (through earlier copies when their source is unchanged), the MulConst / Copy are skipped (`skip_a`);
/// * `wgroups`: up to three WSum (+ AddConst) ops over <= 8 distinct sources whose later members commute with the ops
///   between: one `wsum_multi` launch at the first, the rest skipped (`skip_w`);
/// * `rfold`: `WSum z = [s] w; Rescale z (folded c)`: the rescale out of place from s with c w (the WSum skipped).
/// Copies whose value no executed op reads any more are skipped too. Every value is computed with the same modular
/// operations as before: the outputs are the same words.
#[derive(Clone, Debug, Default)]
pub struct Fuse {
    pub skip_w: Vec<bool>,
    pub skip_a: Vec<bool>,
    pub addend: BTreeMap<usize, (usize, usize, bool)>,
    pub wgroups: BTreeMap<usize, (Vec<usize>, Vec<WOut>)>,
    pub rfold: BTreeMap<usize, (usize, Vec<u64>)>,
}

fn writes_of(op: &EmOp) -> Vec<usize> {
    rw(op).1
}

/// The last op before `before` (exclusive) writing `v`, or None.
fn last_writer(ops: &[EmOp], before: usize, v: usize) -> Option<usize> {
    (0..before).rev().find(|&t| writes_of(&ops[t]).contains(&v))
}

/// No op in [from, to) writes `v`.
fn unwritten(ops: &[EmOp], from: usize, to: usize, v: usize) -> bool {
    (from..to.min(ops.len())).all(|t| !writes_of(&ops[t]).contains(&v))
}

/// The buffer holding at op `at` the value `v` holds right before op `before`, through copies whose source is unchanged
/// in between (`v` itself when it is not a copy).
fn resolve_copy(ops: &[EmOp], skip: &[bool], mut v: usize, mut before: usize, at: usize) -> usize {
    for _ in 0..4 {
        match last_writer(ops, before, v) {
            Some(c) if !skip[c] => match ops[c] {
                EmOp::Copy { dst, src, .. } if dst == v && src != v && unwritten(ops, c + 1, at + 1, src) => {
                    v = src;
                    before = c;
                }
                _ => break,
            },
            _ => break,
        }
    }
    v
}

/// The fusions of `ops` (see `Fuse`); `consts`: the program's constant rows; `nq`: |Q|; `fusing_addend`: whether the
/// relinearization-rescale path runs (the addends and the copies they free apply only then).
pub fn plan_fusions(ops: &[EmOp], consts: &[Vec<u64>], q: &[u64]) -> Fuse {
    let n = ops.len();
    let nq = q.len();
    let mut f = Fuse { skip_w: vec![false; n], skip_a: vec![false; n], ..Default::default() };
    // rescale folds: WSum z = [s] (one source) then Rescale z (k folded)
    for i in 0..n.saturating_sub(1) {
        if let (EmOp::WSum { dst, srcs, n: wn, k: kw }, EmOp::Rescale { x, n: rn, k: Some(kc) }) = (&ops[i], &ops[i + 1]) {
            if srcs.len() == 1 && x == dst && wn == rn && srcs[0] != *dst {
                let c = &consts[*kc];
                let w = &consts[*kw];
                let row: Vec<u64> = (0..nq).map(|t| pc_core::modmul::mulmod(c[t] % q[t], w[t] % q[t], q[t])).collect();
                let src = resolve_copy(ops, &f.skip_w, srcs[0], i, i + 1);
                f.skip_w[i] = true;
                f.rfold.insert(i + 1, (src, row));
            }
        }
    }
    // WSum groups (hoisted to the first member)
    let wsum = |t: usize| match &ops[t] {
        EmOp::WSum { dst, srcs, n, k } => Some((*dst, srcs.clone(), *n, *k)),
        _ => None,
    };
    let addk = |t: usize, dst: usize, wn: usize| match ops.get(t) {
        Some(EmOp::AddConst { x, n, k }) if *x == dst && *n == wn => Some(*k),
        _ => None,
    };
    let mut grouped = vec![false; n];
    for i in 0..n {
        if grouped[i] || f.skip_w[i] {
            continue;
        }
        let Some((d0, s0, n0, k0)) = wsum(i) else { continue };
        let mut members = vec![(i, d0, s0.clone(), n0, k0, addk(i + 1, d0, n0))];
        let mut srcs: Vec<usize> = s0.clone();
        let mut covered: Vec<usize> = vec![i];
        if members[0].5.is_some() {
            covered.push(i + 1);
        }
        let mut t = i + 1;
        while t < n && t <= i + 12 && members.len() < 3 {
            if covered.contains(&t) || f.skip_w[t] {
                t += 1;
                continue;
            }
            if let Some((d, s, wn, kw)) = wsum(t) {
                let mut u: Vec<usize> = srcs.clone();
                for &x in &s {
                    if !u.contains(&x) {
                        u.push(x);
                    }
                }
                let dsts: Vec<usize> = members.iter().map(|m| m.1).collect();
                let ak = addk(t + 1, d, wn);
                // hoistable: the ops in (i, t) outside the group neither write its sources nor touch its dst
                let ok = u.len() <= 8
                    && !s.contains(&d)
                    && !dsts.contains(&d)
                    && !s.iter().any(|x| dsts.contains(x))
                    && !srcs.contains(&d)
                    && (i + 1..t).filter(|x| !covered.contains(x)).all(|x| {
                        let (r, w) = rw(&ops[x]);
                        !r.contains(&d) && !w.contains(&d) && !s.iter().any(|y| w.contains(y))
                    });
                if ok {
                    srcs = u;
                    covered.push(t);
                    if ak.is_some() {
                        covered.push(t + 1);
                    }
                    members.push((t, d, s, wn, kw, ak));
                    t += if ak.is_some() { 2 } else { 1 };
                    continue;
                }
            }
            t += 1;
        }
        if members.len() < 2 {
            continue;
        }
        let mut outs = Vec::new();
        for (_, d, s, wn, kw, ak) in &members {
            let mut w = vec![0u64; srcs.len() * nq];
            for (j, x) in s.iter().enumerate() {
                let pos = srcs.iter().position(|y| y == x).unwrap_or(0);
                w[pos * nq..(pos + 1) * nq].copy_from_slice(&consts[*kw][j * nq..(j + 1) * nq]);
            }
            outs.push(WOut { dst: *d, n: *wn, w, k: *ak });
        }
        for &c in &covered {
            grouped[c] = true;
            if c != i {
                f.skip_w[c] = true;
            }
        }
        f.wgroups.insert(i, (srcs, outs));
    }
    // copies nothing executed reads any more (without the addends)
    dead_copies(ops, &mut f, false);
    // addends (relinearization-rescale path)
    let mut skip_a = f.skip_w.clone();
    for i in 0..n {
        let Some((_, _, Some((y, sub)))) = fused_rescale_at(ops, i) else { continue };
        let (dst, operands) = match &ops[i] {
            EmOp::Mult { dst, a, b, .. } => (*dst, vec![*a, *b]),
            EmOp::MultAcc { dst, pairs, .. } => (*dst, pairs.iter().flat_map(|p| [p.0, p.1]).collect()),
            _ => continue,
        };
        let Some(j) = last_writer(ops, i, y) else { continue };
        let EmOp::MulConst { x, k, .. } = ops[j] else { continue };
        if x != y || skip_a[j] || operands.contains(&y) || !dead_after(ops, i + 1, y) {
            continue;
        }
        // y read by nothing between the MulConst and the add
        if (j + 1..i).any(|t| rw(&ops[t]).0.contains(&y)) {
            continue;
        }
        let copy = match ops.get(j.wrapping_sub(1)) {
            Some(EmOp::Copy { dst: cd, src, .. }) if j > 0 && *cd == y && !skip_a[j - 1] => Some(*src),
            _ => None,
        };
        let (src0, before) = match copy {
            Some(s0) if unwritten(ops, j, i + 1, s0) => (s0, j - 1),
            Some(_) => continue,
            None => (y, j),
        };
        let src = resolve_copy(ops, &skip_a, src0, before, i);
        if src == dst {
            continue;
        }
        skip_a[j] = true;
        if copy.is_some() {
            skip_a[j - 1] = true;
        }
        f.addend.insert(i, (src, k, sub));
    }
    f.skip_a = skip_a;
    dead_copies(ops, &mut f, true);
    f
}

/// Values op `t` reads when it runs under the fusions (`addend`: with the addends applied).
fn eff_reads(ops: &[EmOp], f: &Fuse, t: usize, addend: bool) -> Vec<usize> {
    let skip = if addend { &f.skip_a } else { &f.skip_w };
    if skip[t] {
        return vec![];
    }
    if let Some((srcs, _)) = f.wgroups.get(&t) {
        return srcs.clone();
    }
    if let Some((src, _)) = f.rfold.get(&t) {
        return vec![*src];
    }
    let mut r = rw(&ops[t]).0;
    if addend {
        if let Some((src, _, _)) = f.addend.get(&t) {
            r.push(*src);
        }
        // the add a relinearization-rescale's addend replaces reads nothing on its own
        if t > 0 && f.addend.contains_key(&(t - 1)) && matches!(ops[t], EmOp::Add { .. }) {
            return vec![];
        }
    }
    r
}

/// Values op `t` writes when it runs under the fusions.
fn eff_writes(ops: &[EmOp], f: &Fuse, t: usize, addend: bool) -> Vec<usize> {
    let skip = if addend { &f.skip_a } else { &f.skip_w };
    if skip[t] {
        return vec![];
    }
    if let Some((_, outs)) = f.wgroups.get(&t) {
        return outs.iter().map(|o| o.dst).collect();
    }
    rw(&ops[t]).1
}

/// A forward transform put off: `d += y` (or `-=`) where y ends in the transform of a coefficient-form correction, whose
/// rows stay in program buffer `hold` until the rescale of d transforms them with its own (`Lazy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PutOff {
    pub d: usize,
    pub hold: usize,
    pub sub: bool,
    /// the ModDown of a relinearization into d (else: a rescale of `hold`, added to d)
    pub down: bool,
}

/// `PC_EM_LAZY_NTT=1` (default off): forward transforms the program computes only to add their result to a value that is
/// rescaled next. With y = E - NTT(C) (a rescale's or a ModDown's last step), the sum takes E, and the rescale of the sum
/// takes C in coefficient form: from its top rows after their inverse transform, before the centred lifts, and from the
/// rows of its own forward transform. The transform is linear and every row holds the canonical residue, so the words are
/// those of the program run op by op; each entry saves one forward transform of y's rows.
#[derive(Clone, Debug, Default)]
pub struct Lazy {
    /// by the op that puts its transform off
    pub from: BTreeMap<usize, PutOff>,
    /// by the op that rescales the sum (a `Rescale`, or the product of a fused relinearization-rescale): the ops it serves
    pub into: BTreeMap<usize, Vec<usize>>,
    /// the adds the entries of `from` make themselves
    pub skip: std::collections::BTreeSet<usize>,
}

impl Lazy {
    /// Whether one of the `len` ops from `i` on puts a transform off or takes one in.
    fn takes(&self, i: usize, len: usize) -> bool {
        self.from.range(i..i + len).next().is_some() || self.into.range(i..i + len).next().is_some()
    }
}

/// `PC_EM_LAZY_NTT` (read when a program is planned).
pub fn em_lazy_ntt() -> bool {
    std::env::var("PC_EM_LAZY_NTT").is_ok_and(|v| v.trim() == "1")
}

/// The transforms `ops` can put off (see `Lazy`) under the fusions `f` with the addends applied; `groups`: the products
/// that run in one batch (`product_groups`), left as they are.
pub fn plan_lazy(ops: &[EmOp], f: &Fuse, groups: &BTreeMap<usize, usize>, st: &pc_core::scale::ScaleTables) -> Lazy {
    let mut l = Lazy::default();
    let two = |n: usize| n >= 3 && em_drop(st, n - 1) == 2;
    // x is read by nothing that runs after op i before it is written again
    let dead = |i: usize, x: usize| {
        dead_after(ops, i, x)
            && (i + 1..ops.len()).find_map(|t| if eff_reads(ops, f, t, true).contains(&x) { Some(false) } else { eff_writes(ops, f, t, true).contains(&x).then_some(true) }).unwrap_or(true)
    };
    let mut batched = std::collections::BTreeSet::new();
    for (&i, &c) in groups {
        let mut t = i;
        for _ in 0..c {
            batched.insert(t);
            t += fused_len(ops, t, st).map_or(1, |x| x.0);
        }
    }
    let product = |j: usize| -> Option<(usize, usize, Vec<usize>, Option<(usize, bool)>)> {
        let EmOp::MultAcc { dst, pairs, .. } = ops.get(j)? else { return None };
        let (n, _, add) = fused_rescale_at(ops, j)?;
        (two(n) && !f.skip_a[j] && !batched.contains(&j)).then(|| (*dst, n, pairs.iter().flat_map(|p| [p.0, p.1]).collect(), add))
    };
    for i in 0..ops.len() {
        let EmOp::Rescale { x: y, n, .. } = ops[i] else { continue };
        if f.skip_a[i] || f.rfold.contains_key(&i) || l.into.contains_key(&i) || !two(n) {
            continue;
        }
        let m = n - 2;
        // Rescale y; Add d += y; Rescale d
        if let (Some(&EmOp::Add { dst: d, a, b, n: na, sub }), Some(&EmOp::Rescale { x, n: n2, k: None })) = (ops.get(i + 1), ops.get(i + 2)) {
            let run = !f.skip_a[i + 1] && !f.skip_a[i + 2] && !f.rfold.contains_key(&(i + 2));
            if run && d == a && b == y && y != d && na == m && x == d && n2 == m && two(m) && dead(i + 1, y) {
                l.from.insert(i, PutOff { d, hold: y, sub, down: false });
                l.into.insert(i + 2, vec![i]);
                l.skip.insert(i + 1);
                continue;
            }
        }
        // Rescale y; MultAcc d; Add d += y; Rescale d
        if let Some((d, n2, reads, Some((b, sub)))) = product(i + 1) {
            if b == y && y != d && n2 == m && !reads.contains(&y) && !f.addend.contains_key(&(i + 1)) && dead(i + 2, y) {
                l.from.insert(i, PutOff { d, hold: y, sub, down: false });
                l.into.entry(i + 1).or_default().push(i);
            }
        }
    }
    // Mult d; .. Add d += _ ..; MultAcc d [; Add]; Rescale d
    for j in 0..ops.len() {
        let Some((d, n, reads, _)) = product(j) else { continue };
        let Some(i) = last_writer_but_adds(ops, j, d, n) else { continue };
        let (z, epi) = match &ops[i] {
            EmOp::Mult { dst, a, b, n: ni, epi } if *dst == d && *ni == n => ([*b, *a], epi),
            _ => continue,
        };
        if epi.dbl || f.skip_a[i] || reads.contains(&d) || fused_rescale_at(ops, i).is_some() || (i > 0 && matches!(ops[i - 1], EmOp::Copy { .. })) {
            continue;
        }
        let free = |x: usize| {
            x != d && x != 0 && dead(i, x) && (i + 1..=j).all(|t| {
                let (r, w) = rw(&ops[t]);
                !r.contains(&x) && !w.contains(&x) && !eff_reads(ops, f, t, true).contains(&x) && !eff_writes(ops, f, t, true).contains(&x)
            })
        };
        // (d itself: only the adds in between, whenever they run)
        let kept = (i + 1..j).all(|t| {
            let adds = matches!(ops[t], EmOp::Add { dst, a, b, .. } if dst == d && a == d && b != d);
            adds || (!eff_reads(ops, f, t, true).contains(&d) && !eff_writes(ops, f, t, true).contains(&d))
        });
        if let (true, Some(&hold)) = (kept, z.iter().find(|&&x| free(x))) {
            l.from.insert(i, PutOff { d, hold, sub: false, down: true });
            l.into.entry(j).or_default().push(i);
        }
    }
    l
}

/// The op that made `d` before op `j`, with nothing but `d += y` over its `n` rows touching d in between.
fn last_writer_but_adds(ops: &[EmOp], j: usize, d: usize, n: usize) -> Option<usize> {
    for t in (0..j).rev() {
        let (r, w) = rw(&ops[t]);
        if matches!(ops[t], EmOp::Add { dst, a, b, n: m, .. } if dst == d && a == d && b != d && m == n) {
            continue;
        }
        if w.contains(&d) {
            return Some(t);
        }
        if r.contains(&d) {
            return None;
        }
    }
    None
}

/// Weights of the corrections a rescale takes in coefficient form (`Lazy::into`): onto its two top rows after their
/// inverse transform, and onto the rows of its forward transform.
struct LazyIn<'a, W: DevWord> {
    tops: ScalarPair<'a, W>,
    rows: ScalarPair<'a, W>,
}

impl<'a, W: DevWord> LazyIn<'a, W> {
    fn bytes(nq: usize, m: usize) -> usize {
        2 * Arena::bytes_for::<W>(2 * (m + 1)) + 2 * Arena::bytes_for::<W>(nq * (m + 1))
    }

    /// `specials`: the special primes of the fused relinearization-rescale's ModDown (None: a plain rescale).
    fn new<S: Lane>(arena: &'a Arena, s: &Stream<S>, primes: &[u64], nq: usize, kp: std::ops::Range<usize>, top: usize, specials: Option<&[usize]>, from: &[PutOff]) -> Result<Self> {
        let prod = |ids: &[usize], i: usize| ids.iter().fold(1u64, |a, &x| mulmod(a, primes[x] % primes[i], primes[i]));
        let all: Vec<usize> = kp.collect();
        let neg = |x: u64, i: usize| if x == 0 { 0 } else { primes[i] - x };
        // y = E + g NTT(hold): a rescale's rows are added (g = 1), a ModDown's conversion is taken off times P^-1
        let g = |y: &PutOff, i: usize| {
            let v = if y.down { neg(invmod(prod(&all, i), primes[i]), i) } else { 1 };
            if y.sub { neg(v, i) } else { v }
        };
        let (mut wt, mut wr) = (vec![1u64; 2], vec![1u64; nq]);
        // the inverse transform of a ModDown's sources leaves them times the conversion's pre factors
        let pre = specials.map(|sp| crate::bconv::pre_factors(&sp.iter().copied().chain([top - 1, top]).map(|t| primes[t]).collect::<Vec<_>>())[sp.len()..].to_vec());
        for y in from {
            for (e, i) in [top - 1, top].into_iter().enumerate() {
                wt.push(match (specials, &pre) {
                    (Some(sp), Some(pre)) => mulmod(mulmod(g(y, i), prod(sp, i), primes[i]), pre[e], primes[i]),
                    _ => g(y, i),
                });
            }
            for i in 0..nq {
                wr.push(if i + 2 > top {
                    0
                } else if let Some(sp) = specials {
                    // dst = alpha c + beta (dot - conv), alpha = P beta
                    neg(mulmod(g(y, i), prod(sp, i), primes[i]), i)
                } else {
                    let q = mulmod(primes[top] % primes[i], primes[top - 1] % primes[i], primes[i]);
                    mulmod(g(y, i), invmod(q, primes[i]), primes[i])
                });
            }
        }
        Ok(LazyIn { tops: ScalarPair::new(arena, s, &[primes[top - 1], primes[top]], &wt)?, rows: ScalarPair::new(arena, s, &primes[..nq], &wr)? })
    }
}

/// Skip the copies whose destination no executed op reads before it is written again (never the output value 0).
fn dead_copies(ops: &[EmOp], f: &mut Fuse, addend: bool) {
    for t in 0..ops.len() {
        let skipped = if addend { f.skip_a[t] } else { f.skip_w[t] };
        let EmOp::Copy { dst, .. } = ops[t] else { continue };
        if skipped || dst == 0 {
            continue;
        }
        let mut dead = true;
        for u in t + 1..ops.len() {
            if eff_reads(ops, f, u, addend).contains(&dst) {
                dead = false;
                break;
            }
            if eff_writes(ops, f, u, addend).contains(&dst) {
                break;
            }
        }
        if dead {
            if addend {
                f.skip_a[t] = true;
            } else {
                f.skip_w[t] = true;
                f.skip_a[t] = true;
            }
        }
    }
}

impl<'a, W: DevWord> EvalModPlan<'a, W> {
    /// The program of an input with metadata `input` (FIDESlib coordinates) and its buffer count (after the
    /// liveness assignment `new` runs). The returned program's ops are already fused and rewritten (`rewrite`).
    pub fn program(st: &pc_core::scale::ScaleTables, input: FMeta, ps: &PsPlan, da_its: u32) -> Result<(EmProgram, FMeta, usize)> {
        Self::program_grouped(st, input, ps, da_its, em_group(), em_rs_group(), em_lazy_ntt())
    }

    /// `program` with groups of up to `g` products (`em_group`; 1: none) and `r` lone rescales (`em_rs_group`; 1: none),
    /// which leave the transforms put off alone (`lazy`).
    fn program_grouped(st: &pc_core::scale::ScaleTables, input: FMeta, ps: &PsPlan, da_its: u32, g: usize, r: usize, lazy: bool) -> Result<(EmProgram, FMeta, usize)> {
        Self::program_opts(st, input, ps, da_its, g, r, lazy, em_merge_tail())
    }

    /// `program_grouped`, with the tail product in the final sum's relinearization when `merge` (`merge_tail`).
    #[allow(clippy::too_many_arguments)]
    fn program_opts(st: &pc_core::scale::ScaleTables, input: FMeta, ps: &PsPlan, da_its: u32, g: usize, r: usize, lazy: bool, merge: bool) -> Result<(EmProgram, FMeta, usize)> {
        let (mut prog, out) = build_evalmod_opts(st, input, ps, da_its as i32, true)?;
        let (ops, consts) = rewrite(prog.fused(), &prog.consts, &st.q);
        let ops = if merge { merge_tail(ops) } else { ops };
        let ops = schedule_relin_rescales(ops, st);
        let ops = if g > 1 { group_products(dedup_rescales(ops), st, g) } else { ops };
        let ops = if r > 1 { group_rescales(ops, &consts, st, g, r, em_rs_rows(), lazy) } else { ops };
        let (_, n) = assign_buffers(ops.clone());
        prog.ops = ops;
        prog.consts = consts;
        Ok((prog, out, n))
    }

    /// Device bytes `new` carves for this program (constants, rescale plans, monomials, keys; the fused regen-relin
    /// epilogue's tables: a dense seeded relinearization key, which the LT stages require anyway).
    /// Device bytes of `md_exact` (the exponential form's unbiased ModDown conversions; 0 for every other program), the
    /// complex mode's (a bound for the real one).
    pub fn md_exact_bytes(chain: &pc_core::params::Chain, st: &pc_core::scale::ScaleTables, lay: &Layout, input: FMeta, ps: &PsPlan, da_its: u32, kk_max: usize) -> Result<usize> {
        let (prog, _, _) = Self::program(st, input, ps, da_its)?;
        if !exact_md_program(&prog.ops) {
            return Ok(0);
        }
        let primes = chain.primes();
        let mut b = 0;
        for top in md_tops(&prog.ops, EmMode::Complex, input) {
            b += crate::bconv::BconvPlan::bytes::<W>(&primes, &crate::ks::moddown_exact_specs(chain, lay, top, kk_max, md_centre()))?;
        }
        Ok(b)
    }

    pub fn table_bytes(st: &pc_core::scale::ScaleTables, lay: &Layout, input: FMeta, ps: &PsPlan, da_its: u32, kk_max: usize) -> Result<usize> {
        let (prog, _, _) = Self::program(st, input, ps, da_its)?;
        let np = lay.rows();
        let nq = lay.nq;
        let rows_b = |k: usize| Arena::bytes_for::<W>(k);
        let mut b = 0;
        for row in &prog.consts {
            b += 3 * rows_b(row.len());
        }
        let fused = prog.ops.clone();
        let mut tops = std::collections::BTreeSet::new();
        let mut fused_k = 0;
        for op in &fused {
            if let EmOp::Rescale { n, k, .. } = op {
                tops.insert(*n);
                fused_k += k.is_some() as usize;
            }
        }
        let rl = |k: usize| Arena::bytes_for::<u32>(k) + Arena::bytes_for::<i32>(k);
        for &t in &tops {
            let d = st.d;
            b += 6 * rows_b(np) + 2 * rows_b(np) + rl(kk_max * 2 * d) + rl(kk_max * 2 * (t - d));
        }
        b += fused_k * 2 * rows_b(nq);
        // the fused regen-relin epilogue's tables (dense seeded relin key, which the LT stages require anyway): one
        // row list per Mult top, the key pointer, its automorphism (1) and the digit map
        let mut mtops = std::collections::BTreeSet::new();
        for op in &fused {
            if let EmOp::Mult { n, .. } | EmOp::MultAcc { n, .. } = op {
                mtops.insert(*n);
            }
        }
        b += mtops.iter().map(|&t| Arena::bytes_for::<u32>(t)).sum::<usize>()
            + Arena::bytes_for::<u64>(1)
            + Arena::bytes_for::<u32>(1)
            + Arena::bytes_for::<i32>(np);
        b += 2 * rows_b(nq * lay.n) + 2 * KeyGroup::bytes(1, true);
        // the fused relinearization-rescale pairs: per top the dot rows, the conversion plan, alpha / beta / the top
        // weights, the row table of rows 0..top-2; per (constant, top) the rescaled constant
        let pairs = relin_rescale_pairs(&fused, st);
        let primes = st.q.iter().chain(st.p.iter()).copied().collect::<Vec<u64>>();
        let rr_tops: std::collections::BTreeSet<usize> = pairs.iter().map(|p| p.0).collect();
        let rr_k: std::collections::BTreeSet<(usize, usize)> = pairs.iter().filter_map(|&(t, k)| k.map(|k| (k, t))).collect();
        for &top in &rr_tops {
            b += Arena::bytes_for::<u32>(2 + lay.kp) + md_plan_bytes::<W>(&primes, group_kk(kk_max, em_group()), 2, lay.kp + 2, top - 1, true)?;
            b += 2 * 2 * rows_b(nq) + 2 * rows_b(4);
            if crate::ks::em_fuse_cached() {
                b += CachedDot::<W>::bytes(top, lay.kp);
            }
        }
        // row tables 0..=top-2 of the Q-row dots (where no Mult already has one: those are keyed by n - 1)
        let mkeys: std::collections::BTreeSet<usize> = mtops.iter().map(|&n| n - 1).collect();
        b += rr_tops.iter().map(|&t| t - 2).filter(|k| !mkeys.contains(k)).collect::<std::collections::BTreeSet<_>>().iter().map(|&k| Arena::bytes_for::<u32>(k + 1)).sum::<usize>();
        b += rr_k.len() * (rows_b(nq) + rows_b(2));
        // the executor fusions' tables: wsum_multi weights per group output, the folded rescale constants
        let fz = plan_fusions(&assign_buffers(fused.clone()).0, &prog.consts, &st.q);
        for (_, outs) in fz.wgroups.values() {
            b += outs.iter().map(|o| 2 * rows_b(o.w.len())).sum::<usize>();
        }
        b += fz.rfold.len() * 2 * rows_b(nq);
        let mut lz = Lazy::default();
        if em_lazy_ntt() {
            let ops = assign_buffers(fused.clone()).0;
            lz = plan_lazy(&ops, &fz, &product_groups(&ops, &fz, st, em_group()), st);
            b += lz.from.len() * 2 * rows_b(2 * nq) + lz.into.values().map(|v| LazyIn::<W>::bytes(nq, v.len())).sum::<usize>();
        }
        if em_rs_group() > 1 {
            for (n, items, _) in rescale_groups(&assign_buffers(fused).0, &fz, &lz, st, em_rs_group(), em_rs_rows()).into_values() {
                let k = 2 * items.len();
                b += RS_STRIDES * Arena::bytes_for::<u32>(2 * k) + rl(2 * k) + rl((n - 2) * k);
            }
        }
        Ok(b)
    }

    /// Arena bytes `attach_level_keys` adds to the plan of this program when the ring carries the level keys `levels`
    /// (`table_bytes` leaves them out). `cached`: a plan of source Cached, whose stored-key dots come along.
    #[allow(clippy::too_many_arguments)]
    pub fn level_table_bytes(chain: &pc_core::params::Chain, st: &pc_core::scale::ScaleTables, input: FMeta, ps: &PsPlan, da_its: u32, kk_max: usize, levels: &[crate::keys::LevelRelinSpec], cached: bool) -> Result<usize> {
        let lay = Layout::from_chain(chain);
        let primes = chain.primes();
        let kk_max = group_kk(kk_max, em_group());
        let (prog, _, _) = Self::program(st, input, ps, da_its)?;
        let pairs = relin_rescale_pairs(&prog.ops, st);
        let tops: std::collections::BTreeSet<usize> = pairs.iter().map(|p| p.0).collect();
        let pair = |k: usize| 2 * Arena::bytes_for::<W>(k);
        let mut b = 0;
        let lz = if em_lazy_ntt() {
            let ops = assign_buffers(prog.ops.clone()).0;
            let fz = plan_fusions(&ops, &prog.consts, &st.q);
            let lz = plan_lazy(&ops, &fz, &product_groups(&ops, &fz, st, em_group()), st);
            lz.into.iter().filter_map(|(&i, v)| fused_rescale_at(&ops, i).map(|r| (r.0 - 1, v.len()))).collect::<Vec<_>>()
        } else {
            vec![]
        };
        for top in tops {
            let Some(sp) = levels.iter().find(|l| l.top == top) else { continue };
            let nsp = sp.specials.len();
            b += KeyGroup::bytes(1, true) + Arena::bytes_for::<u64>(1);
            b += crate::ks::custom_level_bytes::<W>(chain, &lay, top, kk_max, sp.digits.clone(), sp.specials.clone())?;
            b += pairs.iter().filter(|p| p.0 == top && p.1.is_some()).count() * Arena::bytes_for::<W>(2);
            if cached && crate::ks::em_fuse_cached() {
                b += CachedDot::<W>::bytes(top, nsp);
            }
            b += Arena::bytes_for::<i32>(lay.rows()) + Arena::bytes_for::<u32>(2 + nsp);
            b += md_plan_bytes::<W>(&primes, kk_max, 2, nsp + 2, top - 1, true)?;
            b += pair(lay.nq) + pair(4);
            b += lz.iter().filter(|x| x.0 == top).map(|x| LazyIn::<W>::bytes(lay.nq, x.1)).sum::<usize>();
        }
        Ok(b)
    }

    /// Build the plan. `conj`/`relin`: the conjugation and relinearization keys; `kk_max`: ciphertexts per launch.
    #[allow(clippy::too_many_arguments)]
    pub fn new<M: DevStrategy<W>>(
        arena: &'a Arena,
        s: &Stream<Compute>,
        ctx: &Context<'_, W, M>,
        mode: EmMode,
        input: FMeta,
        ps: &PsPlan,
        da_its: u32,
        conj: &dyn crate::ks::KsKeyRef,
        relin: &dyn crate::ks::KsKeyRef,
        stage_ptrs: Option<(*const c_void, *const c_void)>,
        kk_max: usize,
        relin_source: KskSource,
    ) -> Result<Self> {
        let used0 = arena.used_bytes();
        let st = &ctx.scale;
        let lay = ctx.lay;
        let primes = ctx.chain.primes();
        let nq = lay.nq;
        let (prog, out_meta, nslots) = Self::program(st, input, ps, da_its)?;
        let (ops, _) = assign_buffers(prog.ops.clone());
        let mut consts = Vec::with_capacity(prog.consts.len());
        let mut raw = Vec::with_capacity(prog.consts.len());
        for row in &prog.consts {
            consts.push(ScalarPair::new(arena, s, &primes[..nq], row)?);
            let r: Vec<W> = row.iter().map(|&x| W::from_u64(x)).collect();
            raw.push(ConstBuf::new(arena, "bts.em", s, &r)?);
        }
        let mut rescale = BTreeMap::new();
        let mut fused_alpha = BTreeMap::new();
        for op in &ops {
            if let EmOp::Rescale { n, k, .. } = op {
                let top = n - 1;
                if !rescale.contains_key(&top) {
                    rescale.insert(top, Self::rescale_plan(arena, s, ctx, top, kk_max)?);
                }
                if let Some(ki) = k {
                    let rp = &rescale[&top];
                    let c = &prog.consts[*ki];
                    let al: Vec<u64> = (0..nq).map(|i| if i + rp.d <= top { mulmod(rp.alpha_host[i], c[i] % primes[i], primes[i]) } else { 0 }).collect();
                    fused_alpha.insert(*ki, ScalarPair::new(arena, s, &primes[..nq], &al)?);
                }
            }
        }
        let n = lay.n;
        let grp_kk = group_kk(kk_max, em_group());
        let relin_group = KeyGroup::new(arena, s, n, &[relin], stage_ptrs)?;
        let in_place = relin_group.regen_tab(0)?;
        let pairs = relin_rescale_pairs(&ops, &ctx.scale);
        let regen_epi = match (relin.staging(), relin.seed_ptr()) {
            (st, Some(seed)) if (st.is_none() && relin.digit_stride() == lay.poly_words()) || in_place.is_some() => {
                let mut rows = BTreeMap::new();
                for op in &ops {
                    if let EmOp::Mult { n, .. } | EmOp::MultAcc { n, .. } = op {
                        let top = n - 1;
                        if let std::collections::btree_map::Entry::Vacant(e) = rows.entry(top) {
                            let r: Vec<u32> = (0..=top as u32).collect();
                            e.insert(ConstBuf::new(arena, "bts.em", s, &r)?);
                        }
                    }
                }
                // the fused relinearization-rescale's Q-row dots (rows 0..=top-2)
                for &(top, _) in &pairs {
                    if let std::collections::btree_map::Entry::Vacant(e) = rows.entry(top - 2) {
                        let r: Vec<u32> = (0..=(top - 2) as u32).collect();
                        e.insert(ConstBuf::new(arena, "bts.em", s, &r)?);
                    }
                }
                let digit_of: Vec<i32> = (0..lay.rows()).map(|t| ctx.chain.digit_of(t).map(|d| d as i32).unwrap_or(-1)).collect();
                Some(RegenEpi {
                    kb: ConstBuf::new(arena, "bts.em", s, &[relin.b_ptr() as u64])?,
                    autok: ConstBuf::new(arena, "bts.em", s, &[1u32])?,
                    seed,
                    digit_of: ConstBuf::new(arena, "bts.em", s, &digit_of)?,
                    rows,
                    key_digit_stride: relin.digit_stride() as u64,
                    key: in_place.unwrap_or_default(),
                })
            }
            _ => None,
        };
        let (mut rr, mut rr_k) = (BTreeMap::new(), BTreeMap::new());
        let pmod: Vec<u64> = (0..nq).map(|i| ctx.chain.p.iter().fold(1u64, |a, &x| mulmod(a, x % primes[i], primes[i]))).collect();
        for &(top, k) in &pairs {
            if let std::collections::btree_map::Entry::Vacant(e) = rr.entry(top) {
                let specials: Vec<usize> = (nq..lay.rows()).collect();
                let mut src = specials.clone();
                src.extend([top - 1, top]);
                let r: Vec<u32> = [top - 1, top].into_iter().chain(specials.iter().copied()).map(|t| t as u32).collect();
                let qab = |i: usize| mulmod(primes[top] % primes[i], primes[top - 1] % primes[i], primes[i]);
                let al: Vec<u64> = (0..nq).map(|i| if i + 2 <= top { invmod(qab(i), primes[i]) } else { 0 }).collect();
                let be: Vec<u64> = (0..nq).map(|i| if i + 2 <= top { invmod(mulmod(qab(i), pmod[i], primes[i]), primes[i]) } else { 0 }).collect();
                let cached = if crate::ks::em_fuse_cached() && relin_source == KskSource::Cached { CachedDot::new(arena, s, ctx, relin, top, &specials, &al, &be)? } else { None };
                e.insert(RelinRescale {
                    cached,
                    rows: ConstBuf::new(arena, "bts.em", s, &r)?,
                    md: md_plan::<_, W>(arena, s, &lay, &primes, &(0..grp_kk).collect::<Vec<_>>(), &[0, 1], &src, top - 1, true)?,
                    alpha: ScalarPair::new(arena, s, &primes[..nq], &al)?,
                    beta: ScalarPair::new(arena, s, &primes[..nq], &be)?,
                    wtop: ScalarPair::new(arena, s, &[primes[top - 1], primes[top]], &[pmod[top - 1], pmod[top], 1, 1])?,
                });
            }
            if let Some(ki) = k {
                if let std::collections::btree_map::Entry::Vacant(e) = rr_k.entry((ki, top)) {
                    let c = &prog.consts[ki];
                    let qab = |i: usize| mulmod(primes[top] % primes[i], primes[top - 1] % primes[i], primes[i]);
                    let q: Vec<W> = (0..nq).map(|i| if i + 2 <= top { mulmod(c[i] % primes[i], invmod(qab(i), primes[i]), primes[i]) } else { 0 }).map(W::from_u64).collect();
                    let tops: Vec<W> = [top - 1, top].iter().map(|&t| W::from_u64(mulmod(c[t] % primes[t], pmod[t], primes[t]))).collect();
                    e.insert(RrConst { q: ConstBuf::new(arena, "bts.em", s, &q)?, tops: ConstBuf::new(arena, "bts.em", s, &tops)? });
                }
            }
        }
        let levelks = BTreeMap::new();
        // the executor fusions (exact) and their tables
        let fz = plan_fusions(&ops, &prog.consts, &primes[..nq]);
        let groups = if em_group() > 1 { product_groups(&ops, &fz, st, em_group()) } else { BTreeMap::new() };
        if em_group() > 1 {
            static SAID: std::sync::Once = std::sync::Once::new();
            let (np, saved) = ((0..ops.len()).filter(|&i| fused_len(&ops, i, st).is_some()).count(), groups.values().map(|c| c - 1).sum::<usize>());
            SAID.call_once(|| eprintln!("[perseus] PC_EM_GROUP={}: the first EvalMod runs its {np} relinearization-rescales in {} batches", em_group(), np - saved));
        }
        // the transforms put off (exact), and the lone rescales that share launches
        let lz = if em_lazy_ntt() { plan_lazy(&ops, &fz, &groups, st) } else { Lazy::default() };
        let mut rs_groups = BTreeMap::new();
        if em_rs_group() > 1 {
            for (i, (n, items, len)) in rescale_groups(&ops, &fz, &lz, st, em_rs_group(), em_rs_rows()) {
                let (soff, tops, kept) = rs_group_rows(n, &items, lay.rows());
                let soff = soff.iter().map(|v| Ok(ConstBuf::new(arena, "bts.em", s, v)?)).collect::<Result<_>>()?;
                rs_groups.insert(i, RsGroup { n, items, ops: len, soff, tops: RowList::new(arena, s, &tops)?, kept: RowList::new(arena, s, &kept)? });
            }
        }
        let mut wmulti = BTreeMap::new();
        for (&h, (_, outs)) in &fz.wgroups {
            let v: Vec<ScalarPair<'a, W>> = outs.iter().map(|o| ScalarPair::new(arena, s, &primes[..nq], &o.w)).collect::<Result<_>>()?;
            wmulti.insert(h, v);
        }
        let mut consts_host = prog.consts.clone();
        let mut rfold_k = BTreeMap::new();
        for (&r, (_, row)) in &fz.rfold {
            let EmOp::Rescale { n, .. } = ops[r] else { return Err(shape("evalmod fusions", "a rescale fold on a non-rescale op")) };
            let top = n - 1;
            let rp = &rescale[&top];
            let al: Vec<u64> = (0..nq).map(|i| if i + rp.d <= top { mulmod(rp.alpha_host[i], row[i] % primes[i], primes[i]) } else { 0 }).collect();
            consts_host.push(row.clone());
            let ki = consts_host.len() - 1;
            fused_alpha.insert(ki, ScalarPair::new(arena, s, &primes[..nq], &al)?);
            rfold_k.insert(r, ki);
        }
        // the weights of the transforms put off
        let (mut lz_e, mut lz_in) = (BTreeMap::new(), BTreeMap::new());
        for (&i, y) in &lz.from {
            let e: Vec<u64> = match ops[i] {
                EmOp::Rescale { n, k, .. } => {
                    let al = &rescale[&(n - 1)].alpha_host;
                    let c = |t: usize| k.map_or(1, |k| prog.consts[k][t] % primes[t]);
                    (0..nq).map(|t| if t + 2 < n { mulmod(al[t], c(t), primes[t]) } else { 0 }).collect()
                }
                _ => (0..nq).map(|t| invmod(pmod[t], primes[t])).collect(),
            };
            let e = e.iter().enumerate().map(|(t, &v)| if y.sub && v != 0 { primes[t] - v } else { v });
            lz_e.insert(i, ScalarPair::new(arena, s, &primes[..nq], &std::iter::repeat(1u64).take(nq).chain(e).collect::<Vec<_>>())?);
        }
        for (&i, v) in &lz.into {
            let from: Vec<PutOff> = v.iter().map(|j| lz.from[j]).collect();
            let sp: Vec<usize> = (nq..lay.rows()).collect();
            let (top, sp) = match ops[i] {
                EmOp::Rescale { n, .. } => (n - 1, None),
                EmOp::Mult { n, .. } | EmOp::MultAcc { n, .. } => (n - 1, Some(&sp[..])),
                _ => return Err(shape("evalmod lazy", "neither a rescale nor a product")),
            };
            lz_in.insert(i, LazyIn::new(arena, s, &primes, nq, nq..lay.rows(), top, sp, &from)?);
        }
        let plan = EvalModPlan {
            mode,
            ops,
            nslots,
            in_meta: input,
            out_meta,
            consts,
            raw,
            consts_host,
            fused_alpha,
            rescale,
            mono_3n2: ConstBuf::new(arena, "bts.em", s, &monomial_rows(ctx, 3 * n / 2))?,
            mono_n2: ConstBuf::new(arena, "bts.em", s, &monomial_rows(ctx, n / 2))?,
            conj: KeyGroup::new(arena, s, n, &[conj], stage_ptrs)?,
            relin: relin_group,
            kk_max,
            grp_kk,
            groups,
            rs_groups,
            relin_source,
            regen_epi,
            rr,
            rr_k,
            fuse_rescale: false,
            fz,
            levelks,
            wmulti,
            rfold_k,
            lz,
            lz_e,
            lz_in,
            md_exact: BTreeMap::new(),
            bytes: 0,
            nq,
        };
        let mut plan = plan;
        if exact_md_program(&plan.ops) {
            for top in md_tops(&plan.ops, mode, input) {
                let specs = crate::ks::moddown_exact_specs(&ctx.chain, &lay, top, kk_max, md_centre());
                plan.md_exact.insert(top, crate::bconv::BconvPlan::new::<Compute, W>(arena, s, &primes, &specs)?);
            }
        }
        Ok(EvalModPlan { bytes: arena.used_bytes() - used0, ..plan })
    }

    /// `ks::moddown_conv`, over the unbiased conversion where the program has one for `top` (`md_exact`).
    #[allow(clippy::too_many_arguments)]
    fn moddown_conv<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, plans: &crate::ks::KsPlans<'_>, x: &mut CtBuf<'_, Compute, W>, conv: &mut CtBuf<'_, Compute, W>, k: usize, top: usize, join: ks::Join<'_>) -> Result<()> {
        match self.md_exact.get(&top) {
            Some(p) => {
                join.wait(s, false)?;
                ks::moddown_conv_with(ctx, s, plans, p, x, conv, k, top)
            }
            None => ks::moddown_conv_j(ctx, s, plans, x, conv, k, top, join),
        }
    }

    fn rescale_plan<M: DevStrategy<W>>(arena: &'a Arena, s: &Stream<Compute>, ctx: &Context<'_, W, M>, top: usize, kk_max: usize) -> Result<RescalePlan<'a, W>> {
        let st = &ctx.scale;
        let lay = ctx.lay;
        let primes = ctx.chain.primes();
        let np = primes.len();
        let q = &ctx.chain.q;
        let d = em_drop(st, top);
        if !(1..=2).contains(&d) || top < d {
            return Err(shape("evalmod rescale", format!("composite degree {d} at top {top} (the one-pass kernel drops 1 or 2)")));
        }
        let (ta, tb) = (top, top - 1);
        let (mut a, mut b, mut al) = (vec![0u64; np], vec![0u64; np], vec![0u64; np]);
        for i in 0..top + 1 - d {
            if d == 2 {
                a[i] = mulmod(st.q_inv[tb][i], st.qlql[ta][i], q[i]);
                b[i] = st.qlql[tb][i];
                al[i] = mulmod(st.q_inv[tb][i], st.q_inv[ta][i], q[i]);
            } else {
                a[i] = st.qlql[ta][i];
                al[i] = st.q_inv[ta][i];
            }
        }
        let qam: Vec<W> = primes.iter().map(|&p| W::from_u64(q[ta] % p)).collect();
        let qbm: Vec<W> = primes.iter().map(|&p| W::from_u64(q[tb] % p)).collect();
        let rows = lay.rows();
        let (mut intt, mut nt) = (Vec::new(), Vec::new());
        for c in 0..kk_max {
            for p in 0..2 {
                let base = (2 * c + p) * rows;
                if d == 2 {
                    intt.push(((base + tb) as u32, tb as i32));
                }
                intt.push(((base + ta) as u32, ta as i32));
                for i in 0..top + 1 - d {
                    nt.push(((base + i) as u32, i as i32));
                }
            }
        }
        Ok(RescalePlan {
            top,
            d,
            a: ScalarPair::new(arena, s, &primes, &a)?,
            b: ScalarPair::new(arena, s, &primes, &b)?,
            alpha: ScalarPair::new(arena, s, &primes, &al)?,
            qam: ConstBuf::new(arena, "bts.em", s, &qam)?,
            qbm: ConstBuf::new(arena, "bts.em", s, &qbm)?,
            qinv_ab: if d == 2 { st.q_inv[ta][tb] } else { 0 },
            c_ab: if d == 2 { st.qlql[ta][tb] } else { 0 },
            alpha_host: al,
            intt: RowList::new(arena, s, &intt)?,
            ntt: RowList::new(arena, s, &nt)?,
        })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Run the fused relinearization-rescales whose top has a level relinearization key in `ring` over that key
    /// (`keys::LevelRelinSpec`). Setup only; the plan's carved bytes grow by the level tables.
    pub fn attach_level_keys<M: DevStrategy<W>>(&mut self, arena: &'a Arena, s: &Stream<Compute>, ctx: &Context<'_, W, M>, ring: &dyn super::BtsKeyRing, stage: Option<(*const c_void, *const c_void)>) -> Result<usize> {
        let used0 = arena.used_bytes();
        let pairs = relin_rescale_pairs(&self.ops, &ctx.scale);
        let tops: Vec<usize> = self.rr.keys().copied().collect();
        let mut n = 0;
        for top in tops {
            let Some((sp, key)) = ring.relin_level(top) else { continue };
            let group = KeyGroup::new(arena, s, ctx.lay.n, &[key], stage)?;
            let tab = group.regen_tab(0)?.unwrap_or_default();
            let seed = key.seed_ptr().ok_or_else(|| shape("evalmod level key", "level relinearization keys are seeded"))?;
            let lk = LevelKey { kb: ConstBuf::new(arena, "bts.em", s, &[key.b_ptr() as u64])?, seed, tab, stride: key.digit_stride() as u64, _group: group };
            let ks: Vec<usize> = pairs.iter().filter(|p| p.0 == top).filter_map(|p| p.1).collect();
            let stored = (crate::ks::em_fuse_cached() && self.relin_source == KskSource::Cached).then_some(key);
            let mut l = level_ks(arena, s, ctx, top, self.grp_kk, sp.digits.clone(), sp.specials.clone(), &self.consts_host, &ks, Some(lk), stored)?;
            for (&i, v) in &self.lz.into {
                if fused_rescale_at(&self.ops, i).is_some_and(|r| r.0 == top + 1) {
                    let from: Vec<PutOff> = v.iter().map(|j| self.lz.from[j]).collect();
                    l.lazy.insert(i, LazyIn::new(arena, s, &ctx.chain.primes(), ctx.lay.nq, ctx.lay.nq..ctx.lay.rows(), top, Some(&sp.specials[..]), &from)?);
                }
            }
            self.levelks.insert(top, l);
            n += 1;
        }
        self.bytes += arena.used_bytes() - used0;
        Ok(n)
    }

    /// Forward transforms the program puts off (`PC_EM_LAZY_NTT`).
    pub fn put_off(&self) -> usize {
        self.lz.from.len()
    }

    /// The rescales of each batch of lone ones (`PC_EM_RS_GROUP`).
    pub fn rescale_batches(&self) -> Vec<usize> {
        self.rs_groups.values().map(|g| g.items.len()).collect()
    }

    /// The program's relinearization-rescales can run fused: a Regen key's always, a stored key's where every top has
    /// its `CachedDot` (`ks::em_fuse_cached`).
    fn fusable(&self) -> bool {
        self.regen_epi.is_some()
            && match self.relin_source {
                KskSource::Regen => self.relin.seeded(),
                KskSource::Cached => !self.rr.is_empty() && self.rr.values().all(|r| r.cached.is_some()) && self.levelks.values().all(|l| l.cached.is_some()),
            }
    }

    /// Ciphertexts per program launch for a call of k: (kk, joint).
    pub fn batch(&self, k: usize) -> (usize, bool) {
        match self.mode {
            EmMode::Complex if 2 * k <= self.kk_max => (2 * k, true),
            _ => (k, false),
        }
    }

    /// EvalMod of the first k cts of `x` (CtS output, `in_meta`): the result (`out_meta`, before EvalMod's final
    /// rescale, which the caller decides) replaces them. `em`: the program buffers (BtsWork::em; joint runs use
    /// buffers 0..nslots, split runs 0..2 nslots); `tmp`: kk_max-ct rescale workspace.
    pub fn run<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, x: &mut CtBuf<'_, Compute, W>, k: usize) -> Result<()> {
        self.run_into(cx, x, None, k)
    }

    /// Complex EvalMod whose Re and Im halves are two real payloads (a refresh pair, `StcFirstRoute::run_pair`): the
    /// Re chain's result replaces the first k cts of `x`, the Im chain's those of `y`, both at `out_meta` (`run` would
    /// return Re + i Im).
    pub fn run_split<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, x: &mut CtBuf<'_, Compute, W>, y: &mut CtBuf<'_, Compute, W>, k: usize) -> Result<()> {
        if self.mode != EmMode::Complex {
            return Err(shape("evalmod", "a split EvalMod needs the Re / Im chains (EmMode::Complex)"));
        }
        ks::check_cts(y, 0, k, "evalmod split")?;
        self.run_into(cx, x, Some(y), k)
    }

    fn run_into<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, x: &mut CtBuf<'_, Compute, W>, split: Option<&mut CtBuf<'_, Compute, W>>, k: usize) -> Result<()> {
        let ctx = cx.ctx;
        let lay = ctx.lay;
        let top_in = self.in_meta.top as usize;
        let (kk, joint) = self.batch(k);
        let sets = if self.mode == EmMode::Complex && !joint { 2 } else { 1 };
        if cx.work.em.len() < sets * self.nslots || cx.work.em.iter().any(|b| b.k < kk) || kk > self.kk_max {
            return Err(shape("evalmod", format!("bts.work holds {} EvalMod buffers of {} cts, the call needs {} of {kk} (BtsWorkShape::em_*)", cx.work.em.len(), cx.work.shape.em_kk, sets * self.nslots)));
        }
        let cw = lay.ct_words();
        let pw = lay.poly_words() as u64;
        // aux = conj(x) in ks.ext (key switch with the conjugation key; its ModDown ends in md_epilogue_to)
        {
            let ex = &mut *cx.ex;
            ks::modup(ctx, &ex.compute, cx.ks, &mut ex.ks, &mut ex.bconv_work, x, 0, k, 1, top_in)?;
            let v = View::of(x, 0);
            let io = DotIo {
                c1: v.part::<W>(1).base,
                c0: v.base,
                ct_stride: v.ct_stride,
                out: ex.ks.ext.buf.vptr_mut(),
                part_stride: pw,
                out_ct_stride: cw as u64,
                out_rot_stride: 0,
                c0_mode: 1,
            };
            // the conjugation follows the relin key source (Regen: in place, `ks_dot_key`)
            let staged = self.conj.reads_in_place(self.relin_source) || self.conj.needs_stage() || !self.conj.has_a();
            if staged {
                let ndig = cx.ks.ndig(top_in)?;
                ks::stage_key(ctx, &ex.compute, cx.ks, &mut ex.ks, &self.conj, 0, ndig, true)?;
            }
            let join = ks::dot_for_moddown(ctx, ex, cx.ks, &self.conj, 1, k, top_in, io, staged)?;
            // the ModDown's last step is fused into x +- conj(x) below (md_epilogue_to)
            self.moddown_conv(ctx, &ex.compute, cx.ks, &mut ex.ks.ext, &mut ex.ks.conv, k, top_in, join)?;
        }
        let s = &cx.ex.compute;
        let xv = View::of(x, 0);
        let av = View::of(&cx.ex.ks.ext, 0);
        let re = View::of(&cx.work.em[0], 0);
        let im = if self.mode == EmMode::Real {
            None
        } else if joint {
            Some(View::of(&cx.work.em[0], k))
        } else {
            Some(View::of(&cx.work.em[self.nslots], 0))
        };
        let cv = View::of(&cx.ex.ks.conv, 0);
        let conj_to = |out: View, sub: i32| -> Result<()> {
            let m = MdEpiArgs {
                dst: out.r(),
                x: av.r(),
                t: cv.r(),
                binv: ctx.ks.p_inv_mod_q.v.vptr(),
                binvs: ctx.ks.p_inv_mod_q.s.vptr(),
                k: std::ptr::null(),
                pr: ctx.pr(),
                dbl: 0,
                n: (top_in + 1) as i32,
                kk: k as i32,
                pad: 0,
            };
            let a = MdEpiToArgs { m, a: xv.r(), sub, pad: 0 };
            // SAFETY: k-ct views of live context-layout buffers; out (a program buffer) aliases none of x, ext, conv
            launch_result("md_epilogue_to", unsafe { (ctx.table.md_epilogue_to)(&a, s.raw()) })?;
            Ok(())
        };
        conj_to(re, 0)?;
        if let Some(im) = im {
            conj_to(im, 1)?;
            Self::mul_table(ctx, s, im, im, &self.mono_3n2, top_in + 1, k)?;
        }
        if joint || self.mode == EmMode::Real {
            self.exec(cx, 0, kk)?;
        } else {
            self.exec(cx, 0, k)?;
            self.exec(cx, self.nslots, k)?;
        }
        let s = &cx.ex.compute;
        let n_out = self.out_meta.top as usize + 1;
        let qo = lay.rs_q(n_out - 1);
        let re = View::of(&cx.work.em[0], 0);
        match (self.mode, split) {
            (EmMode::Real, _) => ks::ew(ctx, s, ks::Ew::Copy, View::of(x, 0), re, None, qo, k, 2)?,
            (EmMode::Complex, None) => {
                let im = if joint { View::of(&cx.work.em[0], k) } else { View::of(&cx.work.em[self.nslots], 0) };
                Self::mul_table(ctx, s, im, im, &self.mono_n2, n_out, k)?;
                ks::ew(ctx, s, ks::Ew::Add, View::of(x, 0), re, Some(im), qo, k, 2)?;
            }
            (EmMode::Complex, Some(y)) => {
                let im = if joint { View::of(&cx.work.em[0], k) } else { View::of(&cx.work.em[self.nslots], 0) };
                ks::ew(ctx, s, ks::Ew::Copy, View::of(x, 0), re, None, qo, k, 2)?;
                ks::ew(ctx, s, ks::Ew::Copy, View::of(y, 0), im, None, qo, k, 2)?;
            }
        }
        Ok(())
    }

    fn mul_table<M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, out: View, inp: View, t: &ConstBuf<'_, W>, n: usize, k: usize) -> Result<()> {
        let a = MulTableArgs { out: out.r(), inp: inp.r(), t: t.vptr(), pr: ctx.pr(), n: n as i32, k: k as i32 };
        // SAFETY: k-ct views; the table covers every Q row; element-wise (out may alias inp)
        launch_result("mul_table", unsafe { (ctx.table.mul_table)(&a, s.raw()) })?;
        Ok(())
    }

    /// Run the program on buffers `em[base..base + nslots]`, kk cts each.
    fn exec<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, base: usize, kk: usize) -> Result<()> {
        let ctx = cx.ctx;
        let lay = ctx.lay;
        let pr = ctx.pr();
        let slot = |cx: &BtsCx<'_, '_, W, M>, i: usize| View::of(&cx.work.em[base + i], 0);
        let mut i = 0;
        // `Copy d <- s` absorbed by the op after it (which writes d over the same rows): that op reads s for d, and
        // its in-place operand d comes from s (`from`)
        let mut from: Option<(usize, usize)> = None;
        let mut subst: EmOp;
        // the relinearization-rescale path runs: its addend fusions (and the ops they skip) apply
        let fusable = self.fusable();
        let fusing = self.fuse_rescale && fusable;
        let skip = if fusing { &self.fz.skip_a } else { &self.fz.skip_w };
        // (a Regen relinearization's Q rows are generated inside its epilogue: it puts nothing off)
        let lazy = fusing && !self.lz.from.is_empty() && self.relin_source == KskSource::Cached;
        if lazy {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| eprintln!("[perseus] PC_EM_LAZY_NTT=1: an EvalMod puts {} forward transforms off into {} rescales", self.lz.from.len(), self.lz.into.len()));
        }
        while i < self.ops.len() {
            if skip[i] {
                i += 1;
                continue;
            }
            if let Some(g) = self.rs_groups.get(&i).filter(|_| fusing && from.is_none()) {
                if self.rescale_group(cx, base, g, kk)? {
                    i += g.ops;
                    continue;
                }
            }
            let mut op = &self.ops[i];
            let absorbed = from.take();
            // transforms put off (`Lazy`)
            if lazy {
                if self.lz.skip.contains(&i) {
                    i += 1;
                    continue;
                }
                if let Some(&y) = self.lz.from.get(&i) {
                    match op {
                        EmOp::Rescale { n, k, .. } => self.rescale_put_off(cx, base, i, y, absorbed.map(|a| a.1), *n, *k, kk)?,
                        EmOp::Mult { dst, a, b, n, epi } => self.relin(cx, base, *dst, &[(*a, *b)], *n, false, *epi, None, kk, Some((i, y.hold)))?,
                        _ => return Err(shape("evalmod lazy", "neither a rescale nor a product")),
                    }
                    i += 1;
                    continue;
                }
                if let (EmOp::Rescale { x, n, .. }, Some(_)) = (op, self.lz.into.get(&i)) {
                    self.rescale_with(cx, base, *x, i, *n, kk)?;
                    i += 1;
                    continue;
                }
            }
            let from_sub = |y: usize| match absorbed {
                Some((d, s0)) if d == y => s0,
                _ => y,
            };
            if let Some((d, s0)) = absorbed {
                subst = op.clone();
                for v in ids_mut(&mut subst) {
                    if *v == d {
                        *v = s0;
                    }
                }
                // the written id stays d
                match &mut subst {
                    EmOp::Add { dst, .. } | EmOp::Mult { dst, .. } | EmOp::WSum { dst, .. } => *dst = d,
                    EmOp::MulConst { .. } | EmOp::Rescale { .. } => {}
                    _ => return Err(shape("evalmod", "absorbed copy before an unsupported op")),
                }
                match subst {
                    EmOp::MulConst { n, k, .. } => {
                        let c = &self.consts[k];
                        let args = EwArgs { out: slot(cx, d).r(), a: slot(cx, s0).r(), b: slot(cx, s0).r(), rs: lay.rs_q(n - 1), sc: c.v.vptr(), scs: c.s.vptr(), pr, k: kk as i32, nparts: 2, sub: 0, zero_p: 0 };
                        // SAFETY: kk-ct views of two distinct program buffers; element-wise
                        launch_result("ew_scale", unsafe { (ctx.table.ew_scale)(&args, cx.ex.compute.raw()) })?;
                        i += 1;
                        continue;
                    }
                    EmOp::Rescale { n, k, .. } => {
                        self.rescale_from(cx, base + d, Some(base + s0), n, k, kk)?;
                        i += 1;
                        continue;
                    }
                    _ => op = &subst,
                }
            }
            let next = self.ops.get(i + 1);
            i += 1;
            let s = &cx.ex.compute;
            match op {
                EmOp::Copy { dst, src, n } => {
                    let annotated = skip.get(i).copied().unwrap_or(false) || self.fz.wgroups.contains_key(&i) || self.fz.rfold.contains_key(&i);
                    let absorb = !annotated && match next {
                        Some(EmOp::Rescale { x, n: n2, .. }) | Some(EmOp::MulConst { x, n: n2, .. }) => x == dst && n2 == n,
                        Some(EmOp::Add { dst: d, n: n2, .. }) | Some(EmOp::Mult { dst: d, n: n2, .. }) | Some(EmOp::WSum { dst: d, n: n2, .. }) => d == dst && n2 == n,
                        _ => false,
                    };
                    if absorb && dst != src {
                        from = Some((*dst, *src));
                    } else {
                        ks::ew(ctx, s, ks::Ew::Copy, slot(cx, *dst), slot(cx, *src), None, lay.rs_q(n - 1), kk, 2)?
                    }
                }
                EmOp::Add { dst, a, b, n, sub } => {
                    let args = EwArgs {
                        out: slot(cx, *dst).r(),
                        a: slot(cx, *a).r(),
                        b: slot(cx, *b).r(),
                        rs: lay.rs_q(n - 1),
                        sc: std::ptr::null(),
                        scs: std::ptr::null(),
                        pr,
                        k: kk as i32,
                        nparts: 2,
                        sub: *sub as i32,
                        zero_p: 0,
                    };
                    // SAFETY: kk-ct views of the program buffers; element-wise
                    launch_result("ew_add", unsafe { (ctx.table.ew_add)(&args, s.raw()) })?;
                }
                EmOp::MulConst { x, n, k } => {
                    let c = &self.consts[*k];
                    let v = slot(cx, *x);
                    let args = EwArgs { out: v.r(), a: v.r(), b: v.r(), rs: lay.rs_q(n - 1), sc: c.v.vptr(), scs: c.s.vptr(), pr, k: kk as i32, nparts: 2, sub: 0, zero_p: 0 };
                    // SAFETY: as above; the scalar table covers every Q row
                    launch_result("ew_scale", unsafe { (ctx.table.ew_scale)(&args, s.raw()) })?;
                }
                EmOp::AddConst { x, n, k } => {
                    let a = AddConstArgs { x: slot(cx, *x).r(), k: self.raw[*k].vptr(), pr, n: *n as i32, kk: kk as i32 };
                    // SAFETY: as above
                    launch_result("add_const", unsafe { (ctx.table.add_const)(&a, s.raw()) })?;
                }
                EmOp::Rescale { x, n, k } => match self.fz.rfold.get(&(i - 1)) {
                    // `WSum x = [s] w; Rescale x (c)`: from s with c w
                    Some((src, _)) => self.rescale_from(cx, base + *x, Some(base + *src), *n, Some(self.rfold_k[&(i - 1)]), kk)?,
                    None => self.rescale_from(cx, base + *x, None, *n, *k, kk)?,
                },
                EmOp::Mult { dst, n, .. } | EmOp::MultAcc { dst, n, .. } => {
                    // the rescale right after the relin rides its ModDown (`RelinRescale`)
                    // (ops[i - 1] is this op, or the copy-absorbed original at the same index)
                    if let Some((_, _, add)) = fused_rescale_at(&self.ops, i - 1) {
                        if fusing && self.rr.contains_key(&(n - 1)) {
                            // the addend `c s` rides the tensor (`Fuse::addend`; s read for an absorbed copy's d as
                            // the op's other operands are)
                            let ya = self.fz.addend.get(&(i - 1)).map(|&(y, k, sub)| (from_sub(y), k, sub));
                            let item = |op: &EmOp, add: Option<(usize, bool)>, ya: Option<(usize, usize, bool)>| {
                                let add = if ya.is_some() { None } else { add };
                                match op {
                                    EmOp::Mult { dst, a, b, epi, .. } => RrItem { dst: *dst, pairs: vec![(*a, *b)], acc: false, epi: *epi, add, ya, put: None },
                                    EmOp::MultAcc { dst, pairs, epi, .. } => RrItem { dst: *dst, pairs: pairs.clone(), acc: true, epi: *epi, add, ya, put: None },
                                    _ => unreachable!(),
                                }
                            };
                            // (the program's rescale, and the add before it when there is one, ride along)
                            let count = self.groups.get(&(i - 1)).copied().unwrap_or(1);
                            let mut items = vec![item(op, add, ya)];
                            if let (true, Some(v)) = (lazy, self.lz.into.get(&(i - 1))) {
                                items[0].put = Some(i - 1);
                                if v.iter().any(|j| !self.lz.from[j].down) {
                                    // the addend is in dst (its E) and in its buffer (its correction)
                                    items[0].add = None;
                                }
                            }
                            i += 1 + add.is_some() as usize;
                            while items.len() < count {
                                let (_, _, add) = fused_rescale_at(&self.ops, i).ok_or_else(|| shape("evalmod", format!("op {i}: not the group's next product")))?;
                                items.push(item(&self.ops[i], add, self.fz.addend.get(&i).copied()));
                                i += 2 + add.is_some() as usize;
                            }
                            let most = self.grp_kk.min(cx.ex.ks.k_max).min(cx.ks.k_max) / kk;
                            for c in items.chunks(most.max(1)) {
                                self.relin_rescale(cx, base, c, *n, kk)?;
                            }
                            continue;
                        }
                    }
                    // `dst += b` right after the relin rides its fused epilogue (regen path; exact: one more add mod p)
                    let add = match next {
                        Some(EmOp::Add { dst: d, a, b, n: n2, sub: false }) if self.regen_epi.is_some() && self.relin_source == KskSource::Regen && d == dst && a == dst && b != dst && n2 == n => {
                            i += 1;
                            Some(*b)
                        }
                        _ => None,
                    };
                    match op {
                        EmOp::Mult { a, b, epi, .. } => self.relin(cx, base, *dst, &[(*a, *b)], *n, false, *epi, add, kk, None)?,
                        EmOp::MultAcc { pairs, epi, .. } => self.relin(cx, base, *dst, pairs, *n, true, *epi, add, kk, None)?,
                        _ => unreachable!(),
                    }
                }
                EmOp::WSum { .. } if self.fz.wgroups.contains_key(&(i - 1)) => {
                    // the group's sums in one pass over its sources (`Fuse::wgroups`)
                    let (srcs, outs) = &self.fz.wgroups[&(i - 1)];
                    let tabs = &self.wmulti[&(i - 1)];
                    let mut a = pc_kernels::WsumMultiArgs {
                        out: [PolyRef::default(); 3],
                        src: [PolyRef::default(); 8],
                        w: [std::ptr::null(); 3],
                        ws: [std::ptr::null(); 3],
                        k: [std::ptr::null(); 3],
                        pr,
                        nout: outs.len() as i32,
                        nsrc: srcs.len() as i32,
                        rowstride: self.nq as i32,
                        k_cts: kk as i32,
                        n: [0; 3],
                        nmax: outs.iter().map(|o| o.n).max().unwrap_or(0) as i32,
                    };
                    for (j, &x) in srcs.iter().enumerate() {
                        a.src[j] = slot(cx, from_sub(x)).r();
                    }
                    for (m, o) in outs.iter().enumerate() {
                        a.out[m] = slot(cx, o.dst).r();
                        a.w[m] = tabs[m].v.vptr();
                        a.ws[m] = tabs[m].s.vptr();
                        a.k[m] = o.k.map(|k| self.raw[k].vptr()).unwrap_or(std::ptr::null());
                        a.n[m] = o.n as i32;
                    }
                    // SAFETY: kk-ct views of the program buffers (outputs distinct from the sources, checked by
                    // `plan_fusions`), weight tables of |srcs| blocks of |Q| rows, raw constants covering every Q row
                    launch_result("wsum_multi", unsafe { (ctx.table.wsum_multi)(&a, s.raw()) })?;
                }
                EmOp::WSum { dst, srcs, n, k } => {
                    if srcs.len() > 8 {
                        return Err(shape("evalmod wsum", format!("{} sources (kernel bound 8)", srcs.len())));
                    }
                    let mut src = [PolyRef::default(); 8];
                    for (j, &x) in srcs.iter().enumerate() {
                        src[j] = slot(cx, x).r();
                    }
                    let c = &self.consts[*k];
                    let a = WsumArgs { out: slot(cx, *dst).r(), src, w: c.v.vptr(), ws: c.s.vptr(), pr, nsrc: srcs.len() as i32, rowstride: self.nq as i32, n: *n as i32, k: kk as i32 };
                    match next {
                        // a following `dst += const` (part 0) in the same launch (wsum_k = wsum + add_const)
                        Some(EmOp::AddConst { x, n: n2, k: k2 }) if x == dst && n2 == n => {
                            i += 1;
                            let ak = WsumKArgs { w: a, k: self.raw[*k2].vptr() };
                            // SAFETY: as wsum; the constant row covers every Q row
                            launch_result("wsum_k", unsafe { (ctx.table.wsum_k)(&ak, s.raw()) })?;
                        }
                        // SAFETY: as above; the weight table holds nsrc rows of |Q|
                        _ => launch_result("wsum", unsafe { (ctx.table.wsum)(&a, s.raw()) })?,
                    }
                }
                EmOp::MulI { x, n, neg } => {
                    let v = slot(cx, *x);
                    Self::mul_table(ctx, s, v, v, if *neg { &self.mono_3n2 } else { &self.mono_n2 }, *n, kk)?;
                }
                EmOp::ConjSplit { x, d, n } => self.conj_split(cx, base + *x, base + *d, *n, kk)?,
            }
        }
        Ok(())
    }

    /// `ConjSplit`: buffer `d` := x - conj(x), then x := x + conj(x) (rows 0..n, kk cts): one key switch with the
    /// conjugation key at x's level, as the entry's (its ModDown's last step fused into both sums).
    fn conj_split<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, x: usize, d: usize, n: usize, kk: usize) -> Result<()> {
        let ctx = cx.ctx;
        let lay = ctx.lay;
        let top = n - 1;
        let cw = lay.ct_words();
        let pw = lay.poly_words() as u64;
        {
            let ex = &mut *cx.ex;
            let xb = &cx.work.em[x];
            ks::modup(ctx, &ex.compute, cx.ks, &mut ex.ks, &mut ex.bconv_work, xb, 0, kk, 1, top)?;
            let v = View::of(xb, 0);
            let io = DotIo {
                c1: v.part::<W>(1).base,
                c0: v.base,
                ct_stride: v.ct_stride,
                out: ex.ks.ext.buf.vptr_mut(),
                part_stride: pw,
                out_ct_stride: cw as u64,
                out_rot_stride: 0,
                c0_mode: 1,
            };
            let staged = self.conj.reads_in_place(self.relin_source) || self.conj.needs_stage() || !self.conj.has_a();
            if staged {
                let ndig = cx.ks.ndig(top)?;
                ks::stage_key(ctx, &ex.compute, cx.ks, &mut ex.ks, &self.conj, 0, ndig, true)?;
            }
            let join = ks::dot_for_moddown(ctx, ex, cx.ks, &self.conj, 1, kk, top, io, staged)?;
            self.moddown_conv(ctx, &ex.compute, cx.ks, &mut ex.ks.ext, &mut ex.ks.conv, kk, top, join)?;
        }
        let s = &cx.ex.compute;
        let xv = View::of(&cx.work.em[x], 0);
        let av = View::of(&cx.ex.ks.ext, 0);
        let cv = View::of(&cx.ex.ks.conv, 0);
        for (out, sub) in [(View::of(&cx.work.em[d], 0), 1), (xv, 0)] {
            let m = MdEpiArgs {
                dst: out.r(),
                x: av.r(),
                t: cv.r(),
                binv: ctx.ks.p_inv_mod_q.v.vptr(),
                binvs: ctx.ks.p_inv_mod_q.s.vptr(),
                k: std::ptr::null(),
                pr: ctx.pr(),
                dbl: 0,
                n: n as i32,
                kk: kk as i32,
                pad: 0,
            };
            let a = MdEpiToArgs { m, a: xv.r(), sub, pad: 0 };
            // SAFETY: kk-ct views of live buffers; d aliases none of x, ext, conv; the second sum writes x in place
            // (element-wise: each row reads its own a and writes its own dst)
            launch_result("md_epilogue_to", unsafe { (ctx.table.md_epilogue_to)(&a, s.raw()) })?;
        }
        Ok(())
    }

    /// The rescales of `g` in one launch sequence (one ciphertext each): every source's two tops inverse transformed into the
    /// workspace, one correction and forward transform, each output's rows written by its epilogue. The words of
    /// `rescale_from` one by one. False: not launched (the buffers do not lie as the tables have them).
    fn rescale_group<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, base: usize, g: &RsGroup<'a>, kk: usize) -> Result<bool> {
        let ctx = cx.ctx;
        let (c, keep, cw) = (g.items.len(), g.n - 2, ctx.lay.ct_words());
        let Some(rp) = self.rescale.get(&(g.n - 1)).filter(|rp| rp.d == 2) else { return Ok(false) };
        let e = cx.work.shape.em_kk;
        let ptr = |cx: &BtsCx<'_, '_, W, M>, i: usize| cx.work.em[base + i].buf.vptr() as *const W;
        let b0 = ptr(cx, 0);
        let placed = |i: usize| ptr(cx, i) == b0.wrapping_add(i * e * cw);
        if kk != 1 || e == 0 || e > RS_STRIDES || cx.work.lt_tmp.k < c || cx.work.em[base].lay != ctx.lay || cx.work.lt_tmp.lay != ctx.lay || !g.items.iter().all(|&(x, y)| placed(x) && placed(y)) {
            return Ok(false);
        }
        let mut at = [std::ptr::null_mut(); pc_kernels::NTT_EOUTS];
        for (j, &(x, y)) in g.items.iter().enumerate() {
            at[j] = (ptr(cx, x) as *mut W).wrapping_sub(j * cw) as *mut c_void;
            at[pc_kernels::NTT_EOUTS / 2 + j] = (ptr(cx, y) as *mut W).wrapping_sub(j * cw) as *mut c_void;
        }
        let s = &cx.ex.compute;
        let from = ntt::Src { base: b0 as *const c_void, soff: g.soff[e - 1].dptr(), n: 1, stride: 0 };
        ntt::transform_rows_prefix_ex(ctx, s, Dir::Inverse, &mut cx.work.lt_tmp.buf, &g.tops, g.tops.len(), Some(from), None)?;
        let tmp = cx.work.lt_tmp.w();
        let rs = RescaleArgs {
            x: tmp,
            tmp,
            a: rp.a.v.vptr(),
            b: rp.b.v.vptr(),
            a_s: rp.a.s.vptr(),
            b_s: rp.b.s.vptr(),
            qam: rp.qam.vptr(),
            qbm: rp.qbm.vptr(),
            pr: ctx.pr(),
            qinv_ab: rp.qinv_ab,
            c_ab: rp.c_ab,
            ca: 1,
            cb: 1,
            top: rp.top as i32,
            nrows: keep as i32,
            k: c as i32,
            ndrop: 2,
        };
        let epi = ntt::Epi::MulAddEach { at, rows: 2 * keep, s: rp.alpha.v.vptr(), ss: rp.alpha.s.vptr() };
        let mut ntt = ntt::forward_args(ctx, &mut cx.work.lt_tmp.buf, &g.kept, g.kept.len(), Some(epi))?;
        ntt.chunk = ntt.nrows; // one launch per pass: the group is at most PC_EM_RS_ROWS rows
        // SAFETY: the workspace holds the group's tops in coefficient form (read before its rows are written, as in
        // `Rescaler::rescale_each`) and is exclusively borrowed; every output is one program buffer, no other item's source or
        // output (`rescale_groups`)
        launch_result("rescale_fwd", unsafe { (ctx.table.rescale_fwd)(&pc_kernels::RescaleNttArgs { rs, ntt }, s.raw()) })?;
        if RS_GROUPED.fetch_add(c, std::sync::atomic::Ordering::Relaxed) == 0 {
            eprintln!("[perseus] PC_EM_RS_GROUP={}: the first EvalMod with a batch runs {} of its rescales in {} launches", em_rs_group(), self.rs_groups.values().map(|g| g.items.len()).sum::<usize>(), self.rs_groups.len());
        }
        Ok(true)
    }

    /// Rescale buffer `buf` in place, or (`src = Some(s)`) buf = rescale(s) with s unchanged: s's top rows reach buf
    /// through their INTT (the conversion's input; copied first on a 1-prime unit), the combine reads s and writes buf
    /// (the program's `Copy; Rescale`). On a 2-prime unit the conversion and the NTT of its rows run as `rescale_fwd`.
    fn rescale_from<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, buf: usize, src: Option<usize>, n: usize, k: Option<usize>, kk: usize) -> Result<()> {
        let ctx = cx.ctx;
        let top = n - 1;
        let rp = self.rescale.get(&top).ok_or_else(|| shape("evalmod rescale", format!("no plan for top {top}")))?;
        let s = &cx.ex.compute;
        let d = rp.d;
        let keep = top + 1 - d; // rows left
        let from = src.map(|si| cx.work.em[si].buf.vptr());
        let (ca, cb, al, als) = match k {
            Some(ki) => {
                let c = &self.consts_host[*&ki];
                let fa = &self.fused_alpha[&ki];
                (c[top], if d == 2 { c[top - 1] } else { 1 }, fa.v.vptr(), fa.s.vptr())
            }
            None => (1, 1, rp.alpha.v.vptr(), rp.alpha.s.vptr()),
        };
        let ra = RescaleArgs {
            x: cx.work.em[buf].w(),
            tmp: cx.work.lt_tmp.w(),
            a: rp.a.v.vptr(),
            b: rp.b.v.vptr(),
            a_s: rp.a.s.vptr(),
            b_s: rp.b.s.vptr(),
            qam: rp.qam.vptr(),
            qbm: rp.qbm.vptr(),
            pr: ctx.pr(),
            qinv_ab: rp.qinv_ab,
            c_ab: rp.c_ab,
            ca,
            cb,
            top: rp.top as i32,
            nrows: keep as i32,
            k: kk as i32,
            ndrop: d as i32,
        };
        let n_words = ctx.lay.n;
        if ntt::one_launch(ctx, true, 2 * kk, d, keep) && rp.intt.span_limbs * n_words <= cx.work.em[buf].buf.len() && rp.ntt.span_limbs * n_words <= cx.work.lt_tmp.buf.len() {
            // the whole rescale in one launch (PC_TUNE_RS1): the tops read from the source, buf's kept rows written
            let out = cx.work.em[buf].buf.vptr_mut();
            let base = from.unwrap_or(out as *const c_void);
            let sv = ntt::Src { base, soff: rp.intt.roff.dptr(), n: 1, stride: 0 };
            let inv = (out, rp.intt.first(kk * 2 * d));
            let fwd = (cx.work.lt_tmp.buf.vptr_mut(), rp.ntt.first(kk * 2 * keep));
            if ntt::conv_ntt(ctx, s, inv, Some(sv), None, ntt::Mid::Rescale(ra), fwd, Some(ntt::Epi::MulAdd { out, x: base, s: al, ss: als }), 2 * kk)? {
                return Ok(());
            }
        }
        match from {
            Some(f) if d == 2 => {
                // the source's tops, inverse transformed into buf (programs buffers share their row offsets)
                let xb = &mut cx.work.em[buf];
                let sv = ntt::Src { base: f, soff: rp.intt.roff.dptr(), n: 1, stride: 0 };
                ntt::transform_rows_prefix_ex(ctx, s, Dir::Inverse, &mut xb.buf, &rp.intt, kk * 2 * d, Some(sv), None)?;
            }
            _ => {
                if let Some(si) = src {
                    // the d tops of the source into buf (the conversion reads them there, in coefficient form)
                    let off = |v: View| View { base: (v.base as *mut W).wrapping_add(keep * ctx.lay.n) as *mut c_void, ..v };
                    ks::ew(ctx, s, ks::Ew::Copy, off(View::of(&cx.work.em[buf], 0)), off(View::of(&cx.work.em[si], 0)), None, ctx.lay.rs_q(d - 1), kk, 2)?;
                }
                ntt::transform_rows_prefix(ctx, s, Dir::Inverse, &mut cx.work.em[buf].buf, &rp.intt, kk * 2 * d)?;
            }
        }
        // buf rows 0..top-2 = alpha * (buf or the source, left as it was) + NTT(tmp): the combine rides the
        // transform's epilogue (program buffers share tmp's row offsets)
        let from = from.unwrap_or(cx.work.em[buf].buf.vptr());
        let epi = ntt::Epi::MulAdd { out: cx.work.em[buf].buf.vptr_mut(), x: from, s: al, ss: als };
        if d == 2 {
            let ntt = ntt::forward_args(ctx, &mut cx.work.lt_tmp.buf, &rp.ntt, kk * 2 * keep, Some(epi))?;
            // SAFETY: as rescale_coef and the transform below; the prep writes the LT workspace's rows top-1, top
            // (scratch, past the kk * 2 * keep transform rows)
            launch_result("rescale_fwd", unsafe { (ctx.table.rescale_fwd)(&pc_kernels::RescaleNttArgs { rs: ra, ntt }, s.raw()) })?;
            return Ok(());
        }
        // SAFETY: kk cts of a program buffer and of the LT workspace (>= kk_max cts), context-layout tables
        launch_result("rescale_coef", unsafe { (ctx.table.rescale_coef)(&ra, s.raw()) })?;
        ntt::transform_rows_prefix_ex(ctx, s, Dir::Forward, &mut cx.work.lt_tmp.buf, &rp.ntt, kk * 2 * keep, None, Some(epi))
    }

    /// `out` (row 0 of the target, prime id of that row, rows) += the corrections op `i` takes in (`Lazy::into`), every row in
    /// coefficient form; `w`: their weights, one block per value.
    #[allow(clippy::too_many_arguments)]
    fn take_in<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, em: &[CtBuf<'_, Compute, W>], base: usize, i: usize, out: (PolyRef, usize, usize), w: &ScalarPair<'_, W>, kk: usize) -> Result<()> {
        let (r, id, n) = out;
        let from = &self.lz.into[&i];
        let mut src = [PolyRef::default(); 8];
        src[0] = r;
        for (j, f) in from.iter().enumerate() {
            let v = View::of(&em[base + self.lz.from[f].hold], 0).r();
            src[j + 1] = PolyRef { base: (v.base as *mut W).wrapping_add(id * ctx.lay.n) as *mut c_void, ..v };
        }
        let rowstride = if id == 0 { self.nq } else { 2 } as i32;
        let a = WsumArgs { out: r, src, w: w.v.vptr(), ws: w.s.vptr(), pr: ctx.pr().wrapping_add(id), nsrc: 1 + from.len() as i32, rowstride, n: n as i32, k: kk as i32 };
        // SAFETY: rows id..id+n of kk cts of live buffers of the context layout, element-wise, out aliasing src[0] only
        launch_result("wsum", unsafe { (ctx.table.wsum)(&a, s.raw()) })?;
        Ok(())
    }

    /// The composite rescale's arguments: tops in `x`, corrections to `tmp`.
    fn rescale_args(&self, ctx_pr: *const pc_kernels::PrimeConst, rp: &RescalePlan<'_, W>, x: PolyRef, tmp: PolyRef, k: Option<usize>, kk: usize) -> RescaleArgs {
        let (ca, cb) = k.map_or((1, 1), |ki| (self.consts_host[ki][rp.top], self.consts_host[ki][rp.top - 1]));
        RescaleArgs {
            x,
            tmp,
            a: rp.a.v.vptr(),
            b: rp.b.v.vptr(),
            a_s: rp.a.s.vptr(),
            b_s: rp.b.s.vptr(),
            qam: rp.qam.vptr(),
            qbm: rp.qbm.vptr(),
            pr: ctx_pr,
            qinv_ab: rp.qinv_ab,
            c_ab: rp.c_ab,
            ca,
            cb,
            top: rp.top as i32,
            nrows: (rp.top - 1) as i32,
            k: kk as i32,
            ndrop: 2,
        }
    }

    /// `y = rescale(src or y); d += y` with y's forward transform put off (`Lazy`): d takes alpha y over the kept rows, y
    /// keeps the correction in coefficient form.
    #[allow(clippy::too_many_arguments)]
    fn rescale_put_off<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, base: usize, i: usize, y: PutOff, src: Option<usize>, n: usize, k: Option<usize>, kk: usize) -> Result<()> {
        let ctx = cx.ctx;
        let rp = self.rescale.get(&(n - 1)).ok_or_else(|| shape("evalmod rescale", format!("no plan for top {}", n - 1)))?;
        let s = &cx.ex.compute;
        let from = View::of(&cx.work.em[base + src.unwrap_or(y.hold)], 0);
        let dv = View::of(&cx.work.em[base + y.d], 0);
        let hold = &mut cx.work.em[base + y.hold];
        let sv = src.map(|_| ntt::Src { base: from.base, soff: rp.intt.roff.dptr(), n: 1, stride: 0 });
        ntt::transform_rows_prefix_ex(ctx, s, Dir::Inverse, &mut hold.buf, &rp.intt, kk * 2 * rp.d, sv, None)?;
        let c = &self.lz_e[&i];
        let mut srcs = [PolyRef::default(); 8];
        (srcs[0], srcs[1]) = (dv.r(), from.r());
        let w = WsumArgs { out: dv.r(), src: srcs, w: c.v.vptr(), ws: c.s.vptr(), pr: ctx.pr(), nsrc: 2, rowstride: self.nq as i32, n: (n - 2) as i32, k: kk as i32 };
        // SAFETY: the kept rows of kk cts of program buffers, element-wise (d is neither y nor its source: `plan_lazy`)
        launch_result("wsum", unsafe { (ctx.table.wsum)(&w, s.raw()) })?;
        let ra = self.rescale_args(ctx.pr(), rp, hold.w(), hold.w(), k, kk);
        // SAFETY: reads rows n-2, n-1 of the buffer, writes its rows 0..n-2 (read for the last time above)
        launch_result("rescale_coef", unsafe { (ctx.table.rescale_coef)(&ra, s.raw()) })?;
        Ok(())
    }

    /// `d = rescale(d)` taking the corrections of `Lazy::into[i]` in: onto the tops before the lifts, and onto the rows of
    /// its forward transform.
    fn rescale_with<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, base: usize, d: usize, i: usize, n: usize, kk: usize) -> Result<()> {
        let ctx = cx.ctx;
        let rp = self.rescale.get(&(n - 1)).ok_or_else(|| shape("evalmod rescale", format!("no plan for top {}", n - 1)))?;
        let t = self.lz_in.get(&i).ok_or_else(|| shape("evalmod lazy", format!("no weights for op {i}")))?;
        let s = &cx.ex.compute;
        ntt::transform_rows_prefix(ctx, s, Dir::Inverse, &mut cx.work.em[base + d].buf, &rp.intt, kk * 2 * rp.d)?;
        let x = cx.work.em[base + d].w();
        let tops = PolyRef { base: (x.base as *mut W).wrapping_add((n - 2) * ctx.lay.n) as *mut c_void, ..x };
        self.take_in(ctx, s, &cx.work.em, base, i, (tops, n - 2, 2), &t.tops, kk)?;
        let ra = self.rescale_args(ctx.pr(), rp, x, cx.work.lt_tmp.w(), None, kk);
        // SAFETY: kk cts of a program buffer and of the LT workspace, as in `rescale_from`
        launch_result("rescale_coef", unsafe { (ctx.table.rescale_coef)(&ra, s.raw()) })?;
        self.take_in(ctx, s, &cx.work.em, base, i, (cx.work.lt_tmp.w(), 0, n - 2), &t.rows, kk)?;
        let epi = ntt::Epi::MulAdd { out: cx.work.em[base + d].buf.vptr_mut(), x: cx.work.em[base + d].buf.vptr(), s: rp.alpha.v.vptr(), ss: rp.alpha.s.vptr() };
        ntt::transform_rows_prefix_ex(ctx, s, Dir::Forward, &mut cx.work.lt_tmp.buf, &rp.ntt, kk * 2 * (n - 2), None, Some(epi))
    }

    /// One `ks_dot_regen` launch per <= REGEN_KMAX cts of the relinearization key over `nrows` rows of `rows`: raw
    /// into `ks.ext` (`epi` None) or through the epilogue. The kk ciphertexts start at `c0` of the key-switching workspace;
    /// the epilogue's conversion and output at their first.
    #[allow(clippy::too_many_arguments)]
    fn regen_dot<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, rows: *const u32, nrows: usize, top: usize, c0: usize, kk: usize, epi: Option<pc_kernels::EpiArgs>, lk: Option<&LevelKs<'a, W>>) -> Result<()> {
        let ctx = cx.ctx;
        let lay = ctx.lay;
        let re = self.regen_epi.as_ref().ok_or_else(|| shape("evalmod relin", "no in-place relinearization key tables"))?;
        let ex = &*cx.ex;
        let (pw, cw) = (lay.poly_words() as u64, lay.ct_words() as u64);
        let mu_ct = (cx.ks.dnum * lay.poly_words()) as u64;
        let ndig = match lk {
            Some(l) => l.lv.ndig(),
            None => cx.ks.ndig(top)?,
        };
        let digit_of = lk.map(|l| l.digit_of.dptr()).unwrap_or(re.digit_of.dptr());
        let key = lk.and_then(|l| l.key.as_ref());
        let kbp = key.map(|k| k.kb.dptr()).unwrap_or(re.kb.dptr()) as *const *const c_void;
        let seed = key.map(|k| k.seed).unwrap_or(re.seed);
        let ktab = key.map(|k| k.tab).unwrap_or(re.key);
        let kstride = key.map(|k| k.stride).unwrap_or(re.key_digit_stride);
        let ext = View::of(&ex.ks.ext, 0);
        let mut c = 0;
        while c < kk {
            let kc = (kk - c).min(ks::split_kmax(ks::REGEN_KMAX));
            let here = |p: *const c_void, stride: u64| (p as *const W).wrapping_add(c * stride as usize) as *const c_void;
            let at = |p: *const c_void, stride: u64| (p as *const W).wrapping_add((c0 + c) * stride as usize) as *const c_void;
            let out = at(ext.base, cw);
            let ka = pc_kernels::KsArgs {
                c1: at(ext.part::<W>(1).base, cw),
                modup: at(ex.ks.digits.vptr(), mu_ct),
                c0: std::ptr::null(),
                out0: out as *mut c_void,
                out1: (out as *const W).wrapping_add(pw as usize) as *mut c_void,
                kb: kbp,
                ka: kbp,
                autok: re.autok.dptr(),
                rows,
                digit_of,
                pmod: ctx.ks.p_mod_q.v.vptr(),
                pmods: ctx.ks.p_mod_q.s.vptr(),
                pr: ctx.pr(),
                ct_stride: cw,
                mu_ct_stride: mu_ct,
                mu_digit_stride: pw,
                out_ct_stride: cw,
                out_rot_stride: 0,
                key_digit_stride: kstride,
                k: kc as i32,
                r: 1,
                ndig: ndig as i32,
                c0_mode: 0,
                nq: lay.nq as i32,
                nrows: nrows as i32,
            };
            let (use_epi, e) = match epi {
                Some(e) => (1, pc_kernels::EpiArgs { dst: here(e.dst, cw) as *mut c_void, conv: here(e.conv, cw), ..e }),
                None => (0, pc_kernels::EpiArgs::default()),
            };
            let a = pc_kernels::KsRegenArgs { ks: ka, seed, epi: e, use_epi, pad: 0, key: ktab, add: std::ptr::null() };
            // SAFETY: kc-ct views of the KS workspace and the program buffers (prefix of kk <= k_max), the key's seed
            // and stored `b`, row tables built at setup over rows of the context layout
            launch_result("ks_dot_regen", unsafe { (ctx.table.ks_dot_regen)(&a, ex.compute.raw()) })?;
            c += kc;
        }
        Ok(())
    }

    /// The stored key's dot over the entries `[lo, hi)` of `CachedDot::rows`, raw into `ks.ext`: launches of at most
    /// `DOT_KMAX` cts.
    #[allow(clippy::too_many_arguments)]
    fn cached_dot<M: DevStrategy<W>>(&self, cx: &BtsCx<'_, '_, W, M>, cd: &CachedDot<'a, W>, (lo, hi): (usize, usize), top: usize, kk: usize, lk: Option<&LevelKs<'a, W>>) -> Result<()> {
        let ctx = cx.ctx;
        let lay = ctx.lay;
        let re = self.regen_epi.as_ref().ok_or_else(|| shape("evalmod relin", "no relinearization key tables"))?;
        let ex = &*cx.ex;
        let (pw, cw) = (lay.poly_words() as u64, lay.ct_words() as u64);
        let mu_ct = (cx.ks.dnum * lay.poly_words()) as u64;
        let ndig = match lk {
            Some(l) => l.lv.ndig(),
            None => cx.ks.ndig(top)?,
        };
        let ext = View::of(&ex.ks.ext, 0);
        for run in 0..2 {
            let r0 = if run == 0 { 0 } else { cd.n[0] };
            let (first, end) = (lo.max(r0), hi.min(r0 + cd.n[run]));
            if first >= end {
                continue;
            }
            let mut c = 0;
            while c < kk {
                let kc = (kk - c).min(ks::DOT_KMAX);
                let at = |p: *const c_void, stride: u64| (p as *const W).wrapping_add(c * stride as usize) as *const c_void;
                let out = at(ext.base, cw);
                let a = pc_kernels::KsArgs {
                    c1: at(ext.part::<W>(1).base, cw),
                    modup: at(ex.ks.digits.vptr(), mu_ct),
                    c0: std::ptr::null(),
                    out0: out as *mut c_void,
                    out1: (out as *const W).wrapping_add(pw as usize) as *mut c_void,
                    kb: cd.kb[run].dptr() as *const *const c_void,
                    ka: cd.ka[run].dptr() as *const *const c_void,
                    autok: re.autok.dptr(),
                    rows: cd.rows.dptr().wrapping_add(first),
                    digit_of: lk.map(|l| l.digit_of.dptr()).unwrap_or(re.digit_of.dptr()),
                    pmod: ctx.ks.p_mod_q.v.vptr(),
                    pmods: ctx.ks.p_mod_q.s.vptr(),
                    pr: ctx.pr(),
                    ct_stride: cw,
                    mu_ct_stride: mu_ct,
                    mu_digit_stride: pw,
                    out_ct_stride: cw,
                    out_rot_stride: 0,
                    key_digit_stride: cd.stride,
                    k: kc as i32,
                    r: 1,
                    ndig: ndig as i32,
                    c0_mode: 0,
                    nq: lay.nq as i32,
                    nrows: (end - first) as i32,
                };
                // SAFETY (of the launch, `KsWork::emit`): kc-ct views of the KS workspace (prefix of kk <= k_max); every row's key slot lies in the
                // stored key (`CachedDot::new`); part 1 of ks.ext is read (the row's own digit) and written at the
                // same slots by the same thread, no automorphism
                ex.ks.emit(&ex.compute, ks::DotLaunch::Stored(ctx.table.ks_dot, a))?;
                c += kc;
            }
        }
        Ok(())
    }

    /// `dst = rescale(relin(sum of pairs' tensors) [x2] [+ const])` with the ModDown fused into the rescale
    /// (`RelinRescale`), for every product of `items` (independent, one level) in one launch per key-switching stage:
    /// product m in ciphertexts m kk.. of the key-switching workspace. Rows 0..top-2 of each dst, degree 1.
    #[allow(clippy::too_many_arguments)]
    fn relin_rescale<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, base: usize, items: &[RrItem], n: usize, kk: usize) -> Result<()> {
        let ctx = cx.ctx;
        let lay = ctx.lay;
        let top = n - 1;
        let rr = self.rr.get(&top).ok_or_else(|| shape("evalmod relin-rescale", format!("no plan for top {top}")))?;
        let re = self.regen_epi.as_ref().ok_or_else(|| shape("evalmod relin-rescale", "no in-place relinearization key tables"))?;
        let qrows = re.rows.get(&(top - 2)).ok_or_else(|| shape("evalmod relin-rescale", format!("no row table for top {}", top - 2)))?;
        let (pw, nn) = (lay.poly_words() as u64, lay.n);
        let all = items.len() * kk;
        if items.len() > 1 {
            GROUPED.fetch_add(items.len(), std::sync::atomic::Ordering::Relaxed);
        }
        for (m, &RrItem { dst, ref pairs, acc, epi, add, ya, .. }) in items.iter().enumerate() {
            let dstv = View::of(&cx.work.em[base + dst], 0);
            let ex = &mut *cx.ex;
            let v = |i: usize| View::of(&cx.work.em[base + i], 0).r();
            let (a0, b0) = (v(pairs[0].0), v(pairs[0].1));
            let (a1, b1) = if pairs.len() > 1 { (v(pairs[1].0), v(pairs[1].1)) } else { (a0, b0) };
            let ext = View::of(&ex.ks.ext, m * kk);
            let t = TensorArgs { out: dstv.r(), d2: ext.r(), a0, b0, a1, b1, coef: std::ptr::null_mut(), coef_ct_stride: pw, pr: ctx.pr(), npairs: pairs.len().min(2) as i32, acc: acc as i32, n: n as i32, k: kk as i32, dbl: epi.dbl as i32, acc_d2: 0 };
            match ya {
                // (d0, d1) -+= c y in the same pass (`Fuse::addend`)
                Some((y, k, sub)) => {
                    let c = &self.consts[k];
                    let a = pc_kernels::TensorYArgs { t, y: v(y), c: c.v.vptr(), cs: c.s.vptr(), sub: sub as i32, pad: 0 };
                    // SAFETY: as in `relin`; y a program buffer other than dst (checked by `plan_fusions`), read
                    // before the thread's stores; the constant table covers every Q row
                    launch_result("tensor_y", unsafe { (ctx.table.tensor_y)(&a, ex.compute.raw()) })?;
                }
                // SAFETY: as in `relin`
                None => launch_result("tensor", unsafe { (ctx.table.tensor)(&t, ex.compute.raw()) })?,
            }
            self.tensor_rest(ctx, &ex.compute, &t, pairs, v)?;
            // the program's `dst +/-= y` between the relinearization and the rescale: onto the tensor's (d0, d1),
            // which the conversion below rescales with the key-switched d2
            if let Some((y, sub)) = add {
                let args = EwArgs { out: dstv.r(), a: dstv.r(), b: v(y), rs: lay.rs_q(top), sc: std::ptr::null(), scs: std::ptr::null(), pr: ctx.pr(), k: kk as i32, nparts: 2, sub: sub as i32, zero_p: 0 };
                // SAFETY: kk-ct views of two distinct program buffers (y != dst, checked by `fused_rescale_at`)
                launch_result("ew_add", unsafe { (ctx.table.ew_add)(&args, ex.compute.raw()) })?;
            }
        }
        // the last weighted sum (4.) in the last pass of the conversion's transform (PC_TUNE_KS_MID, PC_KS_EPI): the same words
        let stored = self.relin_source == KskSource::Cached && self.levelks.get(&top).map_or(rr.cached.is_some(), |l| l.cached.is_some());
        let lin = if stored && all == 1 && items[0].put.is_none() && ntt::lazy_u32(ctx) {
            let k = match items[0].epi.k {
                Some(ki) => self.rr_k.get(&(ki, top)).ok_or_else(|| shape("evalmod relin-rescale", format!("no constant {ki} at top {top}")))?.q.vptr(),
                None => std::ptr::null(),
            };
            let bt = self.levelks.get(&top).map(|l| &l.beta).unwrap_or(&rr.beta);
            Some(ntt::Epi::Lin { out: View::of(&cx.work.em[base + items[0].dst], 0).base, x: View::of(&cx.ex.ks.ext, 0).base, s: bt.v.vptr(), ss: bt.s.vptr(), w: rr.alpha.v.vptr(), ws: rr.alpha.s.vptr(), dbl: false, k, nk: top - 1 })
        } else {
            None
        };
        if lin.is_some() && top < ks::mid_rows() && !self.levelks.contains_key(&top) {
            let dstv = View::of(&cx.work.em[base + items[0].dst], 0);
            let ktops = items[0].epi.k.and_then(|ki| self.rr_k.get(&(ki, top))).map_or(std::ptr::null(), |c| c.tops.vptr());
            let ex = &mut *cx.ex;
            let ext = View::of(&ex.ks.ext, 0);
            let io = DotIo { c1: ext.part::<W>(1).base, c0: std::ptr::null(), ct_stride: lay.ct_words() as u64, out: ext.base, part_stride: pw, out_ct_stride: lay.ct_words() as u64, out_rot_stride: 0, c0_mode: 0 };
            let down = rr.md.args(ctx, &mut ex.ks.ext.buf, &mut ex.ks.conv.buf, lin)?;
            let it = ks::StepItem { group: &self.relin, key: 0, io };
            if let Some(a) = ks::modup_dot_tops(ctx, ex, cx.ks, self.relin_source, &it, top, top - 1, dstv, ktops, &down)? {
                return rr.md.run_mid(ctx, &ex.compute, &mut ex.ks.ext.buf, &mut ex.ks.conv.buf, (&a.0, a.1), lin);
            }
        }
        {
            let ex = &mut *cx.ex;
            let ext = View::of(&ex.ks.ext, 0);
            match self.levelks.get(&top) {
                Some(lk) => ks::modup_from_level(ctx, &ex.compute, cx.ks, &lk.lv, &mut ex.ks, &mut ex.bconv_work, ext.part::<W>(1), all, top)?,
                None => ks::modup_from(ctx, &ex.compute, cx.ks, &mut ex.ks, &mut ex.bconv_work, ext.part::<W>(1), all, top)?,
            }
        }
        let lk = self.levelks.get(&top);
        // 1. the dot over the two tops and the special rows, raw into ks.ext (a stored key: over every row, or the others
        // beside step 3's conversion, `executor::ride_refresh`)
        let mut join = ks::Join::NONE;
        let cached = if self.relin_source == KskSource::Cached { lk.map_or(rr.cached.as_ref(), |l| l.cached.as_ref()) } else { None };
        match lk {
            _ if cached.is_some() => {
                let cd = cached.expect("checked");
                let n = cd.n[0] + cd.n[1];
                if crate::executor::ride_refresh() {
                    // `CachedDot::rows`: Q ids 0..=top first
                    let ex = &*cx.ex;
                    ex.ks.fenced(&ex.compute, || self.cached_dot(cx, cd, (top - 1, n), top, all, lk))?;
                    join.late = ex.ks.deferred(|| self.cached_dot(cx, cd, (0, top - 1), top, all, lk))?;
                } else {
                    self.cached_dot(cx, cd, (0, n), top, all, lk)?
                }
            }
            Some(l) => self.regen_dot(cx, l.rows.dptr(), 2 + l.nsp, top, 0, all, None, lk)?,
            None => self.regen_dot(cx, rr.rows.dptr(), 2 + lay.kp, top, 0, all, None, None)?,
        }
        let ex = &mut *cx.ex;
        let s = &ex.compute;
        // 2. the tops of the extended product: P c + dot [+ P k]
        let konst = |epi: &Epi| -> Result<Option<&RrConst<'a, W>>> {
            epi.k.map(|ki| self.rr_k.get(&(ki, top)).ok_or_else(|| shape("evalmod relin-rescale", format!("no constant {ki} at top {top}")))).transpose()
        };
        let row = |v: View, r: usize| PolyRef { base: (v.base as *mut W).wrapping_add(r * nn) as *mut c_void, ct_stride: v.ct_stride, part_stride: v.part_stride };
        for (m, it) in items.iter().enumerate() {
            let (epi, kc) = (it.epi, konst(&it.epi)?);
            let dstv = View::of(&cx.work.em[base + it.dst], 0);
            let ext = View::of(&ex.ks.ext, m * kk);
            let mut src = [PolyRef::default(); 8];
            src[0] = row(dstv, top - 1);
            src[1] = row(ext, top - 1);
            let pr = ctx.pr().wrapping_add(top - 1);
            let wt = lk.map(|l| &l.wtop).unwrap_or(&rr.wtop);
            let w = WsumArgs { out: row(ext, top - 1), src, w: wt.v.vptr(), ws: wt.s.vptr(), pr, nsrc: 2, rowstride: 2, n: 2, k: kk as i32 };
            // SAFETY: rows top-1, top of kk cts of the program buffer and of ks.ext (the prime table offset to those
            // rows, the constant's two entries with them); element-wise, out aliasing src[1] index by index
            // a level key's P' k on the tops (its own table), else the relinearization key's P k
            let ktop = match (kc, epi.k) {
                (Some(c), Some(ki)) => Some(match lk.and_then(|l| l.ktops.get(&ki)) {
                    Some(t) => t.vptr(),
                    None => c.tops.vptr(),
                }),
                _ => None,
            };
            match ktop {
                Some(t) => launch_result("wsum_k", unsafe { (ctx.table.wsum_k)(&WsumKArgs { w, k: t }, s.raw()) })?,
                None => launch_result("wsum", unsafe { (ctx.table.wsum)(&w, s.raw()) })?,
            }
        }
        // 3. coefficient form of the 11 source rows, the exact conversion to rows 0..top-2, their NTT
        let md = lk.map(|l| &l.md).unwrap_or(&rr.md);
        match items[0].put {
            Some(i) => {
                let t = match lk {
                    Some(l) => l.lazy.get(&i),
                    None => self.lz_in.get(&i),
                };
                let t = t.ok_or_else(|| shape("evalmod lazy", format!("no weights for op {i}")))?;
                let (ext, conv) = (View::of(&ex.ks.ext, 0), View::of(&ex.ks.conv, 0));
                let em = &cx.work.em;
                let tops = || self.take_in(ctx, s, em, base, i, (row(ext, top - 1), top - 1, 2), &t.tops, kk);
                let rows = || self.take_in(ctx, s, em, base, i, (conv.r(), 0, top - 1), &t.rows, kk);
                md.run_with(ctx, s, &mut ex.ks.ext.buf, &mut ex.ks.conv.buf, all, &join, tops, rows)?
            }
            None if lin.is_some() && ks::epi_on() && !md.one_launch(ctx, all) => return md.run_epi(ctx, s, &mut ex.ks.ext.buf, &mut ex.ks.conv.buf, all, lin, &join),
            None => md.run_j(ctx, s, &mut ex.ks.ext.buf, &mut ex.ks.conv.buf, all, &join)?,
        }
        // 4. the Q-row dot into dst = alpha c + beta (dot - conv) [+ alpha k]
        for (m, it) in items.iter().enumerate() {
            let kc = konst(&it.epi)?;
            let dstv = View::of(&cx.work.em[base + it.dst], 0);
            let (ext, conv) = (View::of(&cx.ex.ks.ext, m * kk), View::of(&cx.ex.ks.conv, m * kk));
            let s = &cx.ex.compute;
            let k = kc.map(|c| c.q.vptr()).unwrap_or(std::ptr::null());
            if let Some(cd) = cached {
                let mut src = [PolyRef::default(); 8];
                (src[0], src[1], src[2]) = (dstv.r(), ext.r(), conv.r());
                let lo = (top - 1) as i32;
                let w = WsumArgs { out: dstv.r(), src, w: cd.wq.v.vptr(), ws: cd.wq.s.vptr(), pr: ctx.pr(), nsrc: 3, rowstride: lo, n: lo, k: kk as i32 };
                // SAFETY: rows 0..top-2 of kk cts of the program buffer, ks.ext and ks.conv; element-wise, out aliasing
                // src[0] index by index; the constant's table covers every Q row
                match kc {
                    Some(_) => launch_result("wsum_k", unsafe { (ctx.table.wsum_k)(&WsumKArgs { w, k }, s.raw()) })?,
                    None => launch_result("wsum", unsafe { (ctx.table.wsum)(&w, s.raw()) })?,
                }
                continue;
            }
            let bt = lk.map(|l| &l.beta).unwrap_or(&rr.beta);
            let e = pc_kernels::EpiArgs { dst: dstv.base, conv: conv.base, binv: bt.v.vptr(), binvs: bt.s.vptr(), k, part_stride: pw, dbl: 0, pad: 0, alpha: rr.alpha.v.vptr(), alphas: rr.alpha.s.vptr() };
            self.regen_dot(cx, qrows.dptr(), top - 1, top, m * kk, kk, Some(e), lk)?;
        }
        Ok(())
    }

    /// The pairs past the two a tensor launch takes (`merge_tail`), onto c0, c1 and d2 of the launch `t`.
    fn tensor_rest<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, t: &TensorArgs, pairs: &[(usize, usize)], v: impl Fn(usize) -> PolyRef) -> Result<()> {
        for p in pairs.chunks(2).skip(1) {
            if t.dbl != 0 || pairs.iter().skip(2).any(|q| v(q.0).base == t.out.base || v(q.1).base == t.out.base) {
                return Err(shape("evalmod tensor", "a sum of more than two pairs is plain and out of place"));
            }
            let (a0, b0) = (v(p[0].0), v(p[0].1));
            let (a1, b1) = p.get(1).map_or((a0, b0), |q| (v(q.0), v(q.1)));
            let t = TensorArgs { a0, b0, a1, b1, npairs: p.len() as i32, acc: 1, acc_d2: 1, ..*t };
            // SAFETY: as the launch before it: the same output, d2 and rows, sources other than the output
            launch_result("tensor", unsafe { (ctx.table.tensor)(&t, s.raw()) })?;
        }
        Ok(())
    }

    /// dst = relin(sum of pairs' tensors) [x2] [+ const] [+ buffer `add`] (Mult: one pair; MultAcc: accumulate onto
    /// dst's tensor). `add` only on the fused regen epilogue path (the caller checks).
    #[allow(clippy::too_many_arguments)]
    fn relin<M: DevStrategy<W>>(&self, cx: &mut BtsCx<'_, '_, W, M>, base: usize, dst: usize, pairs: &[(usize, usize)], n: usize, acc: bool, epi: Epi, add: Option<usize>, kk: usize, put: Option<(usize, usize)>) -> Result<()> {
        let ctx = cx.ctx;
        let lay = ctx.lay;
        let top = n - 1;
        let pw = lay.poly_words() as u64;
        let cw = lay.ct_words() as u64;
        let ex = &mut *cx.ex;
        let v = |i: usize| View::of(&cx.work.em[base + i], 0).r();
        let (a0, b0) = (v(pairs[0].0), v(pairs[0].1));
        let (a1, b1) = if pairs.len() > 1 { (v(pairs[1].0), v(pairs[1].1)) } else { (a0, b0) };
        let out = v(dst);
        let ext = View::of(&ex.ks.ext, 0);
        let t = TensorArgs {
            out,
            d2: ext.r(),
            a0,
            b0,
            a1,
            b1,
            coef: std::ptr::null_mut(),
            coef_ct_stride: pw,
            pr: ctx.pr(),
            npairs: pairs.len().min(2) as i32,
            acc: acc as i32,
            n: n as i32,
            k: kk as i32,
            dbl: 0,
            acc_d2: 0,
        };
        // SAFETY: kk-ct views of the program buffers (out may be a source: element-wise, each thread reads its
        // operands before writing), d2 into the key-switching workspace
        launch_result("tensor", unsafe { (ctx.table.tensor)(&t, ex.compute.raw()) })?;
        self.tensor_rest(ctx, &ex.compute, &t, pairs, v)?;
        let io = DotIo { c1: ext.part::<W>(1).base, c0: std::ptr::null(), ct_stride: cw, out: ext.base, part_stride: pw, out_ct_stride: cw, out_rot_stride: 0, c0_mode: 0 };
        let dstv = View::of(&cx.work.em[base + dst], 0);
        let kptr = epi.k.map(|ki| self.raw[ki].vptr()).unwrap_or(std::ptr::null());
        // `md_epilogue`'s step in the last pass of the ModDown's transform (PC_TUNE_KS_MID, PC_KS_EPI): the same words
        let lin = (self.relin_source == KskSource::Cached && put.is_none() && add.is_none() && !self.md_exact.contains_key(&top) && ntt::lazy_u32(ctx) && (kk == 1 || kptr.is_null()))
            .then(|| ntt::Epi::Lin { out: dstv.base, x: ext.base, s: ctx.ks.p_inv_mod_q.v.vptr(), ss: ctx.ks.p_inv_mod_q.s.vptr(), w: std::ptr::null(), ws: std::ptr::null(), dbl: epi.dbl, k: kptr, nk: n });
        if kk == 1 && lin.is_some() && ks::switch_steps_epi(ctx, ex, cx.ks, self.relin_source, &[ks::StepItem { group: &self.relin, key: 0, io }], dstv, ks::MdOut::Add, lin, top, false)? {
            return Ok(());
        }
        ks::modup_from(ctx, &ex.compute, cx.ks, &mut ex.ks, &mut ex.bconv_work, ext.part::<W>(1), kk, top)?;
        match self.relin_source {
            KskSource::Regen if self.relin.seeded() => {
                let ndig = cx.ks.ndig(top)?;
                ks::stage_key(ctx, &ex.compute, cx.ks, &mut ex.ks, &self.relin, 0, ndig, false)?;
                ks::dot_regen(ctx, &ex.compute, cx.ks, &ex.ks, &self.relin, kk, top, DotRows::P, io, None)?;
                self.moddown_conv(ctx, &ex.compute, cx.ks, &mut ex.ks.ext, &mut ex.ks.conv, kk, top, ks::Join::NONE)?;
                if let Some(re) = &self.regen_epi {
                    // Q rows straight into dst = f(dst + (dot - conv) P^-1) with the program's x2 / + constant
                    let rows = re.rows.get(&top).ok_or_else(|| shape("evalmod relin", format!("no row table for top {top}")))?;
                    let ndig = cx.ks.ndig(top)?;
                    let mu_ct = (cx.ks.dnum * lay.poly_words()) as u64;
                    let conv = View::of(&ex.ks.conv, 0);
                    let mut c = 0;
                    while c < kk {
                        let kc = (kk - c).min(ks::split_kmax(ks::REGEN_KMAX));
                        let at = |p: *const c_void, stride: u64| (p as *const W).wrapping_add(c * stride as usize) as *const c_void;
                        let out = at(io.out, io.out_ct_stride);
                        let ka = pc_kernels::KsArgs {
                            c1: at(io.c1, io.ct_stride),
                            modup: at(ex.ks.digits.vptr(), mu_ct),
                            c0: std::ptr::null(),
                            out0: out as *mut c_void,
                            out1: (out as *const W).wrapping_add(pw as usize) as *mut c_void,
                            kb: re.kb.dptr() as *const *const c_void,
                            ka: re.kb.dptr() as *const *const c_void,
                            autok: re.autok.dptr(),
                            rows: rows.dptr(),
                            digit_of: re.digit_of.dptr(),
                            pmod: ctx.ks.p_mod_q.v.vptr(),
                            pmods: ctx.ks.p_mod_q.s.vptr(),
                            pr: ctx.pr(),
                            ct_stride: io.ct_stride,
                            mu_ct_stride: mu_ct,
                            mu_digit_stride: pw,
                            out_ct_stride: io.out_ct_stride,
                            out_rot_stride: 0,
                            key_digit_stride: re.key_digit_stride,
                            k: kc as i32,
                            r: 1,
                            ndig: ndig as i32,
                            c0_mode: 0,
                            nq: lay.nq as i32,
                            nrows: (top + 1) as i32,
                        };
                        let e = pc_kernels::EpiArgs {
                            dst: at(dstv.base, dstv.ct_stride) as *mut c_void,
                            conv: at(conv.base, conv.ct_stride),
                            binv: ctx.ks.p_inv_mod_q.v.vptr(),
                            binvs: ctx.ks.p_inv_mod_q.s.vptr(),
                            k: kptr,
                            part_stride: pw,
                            dbl: epi.dbl as i32,
                            pad: 0,
                            alpha: std::ptr::null(),
                            alphas: std::ptr::null(),
                        };
                        let addp = add.map(|b| at(View::of(&cx.work.em[base + b], 0).base, dstv.ct_stride)).unwrap_or(std::ptr::null());
                        let a = pc_kernels::KsRegenArgs { ks: ka, seed: re.seed, epi: e, use_epi: 1, pad: 0, key: re.key, add: addp };
                        // SAFETY: kc-ct views of the program buffers / KS workspace (prefix of kk <= k_max), the key's
                        // dense rows and device seed, row tables built at setup
                        launch_result("ks_dot_regen", unsafe { (ctx.table.ks_dot_regen)(&a, ex.compute.raw()) })?;
                        c += kc;
                    }
                    return Ok(());
                }
                ks::dot_regen(ctx, &ex.compute, cx.ks, &ex.ks, &self.relin, kk, top, DotRows::Q, io, Some((dstv, View::of(&ex.ks.conv, 0))))?;
                // the program's epilogue (x2, + constant) after the fused ModDown epilogue: the same residues
                if epi.dbl {
                    ks::ew(ctx, &ex.compute, ks::Ew::Add, dstv, dstv, Some(dstv), lay.rs_q(top), kk, 2)?;
                }
                if let Some(ki) = epi.k {
                    let a = AddConstArgs { x: dstv.r(), k: self.raw[ki].vptr(), pr: ctx.pr(), n: n as i32, kk: kk as i32 };
                    // SAFETY: kk cts of a program buffer
                    launch_result("add_const", unsafe { (ctx.table.add_const)(&a, ex.compute.raw()) })?;
                }
            }
            _ => {
                let staged = self.relin.needs_stage() || !self.relin.has_a();
                if staged {
                    let ndig = cx.ks.ndig(top)?;
                    ks::stage_key(ctx, &ex.compute, cx.ks, &mut ex.ks, &self.relin, 0, ndig, true)?;
                }
                ks::dot(ctx, &ex.compute, cx.ks, &ex.ks, &self.relin, 0, 1, kk, top, DotRows::All, io, staged)?;
                if let Some((i, hold)) = put {
                    // dst += dot P^-1 [+ const]; the conversion stays in coefficient form (`Lazy`)
                    ks::moddown_conv_coef_with(ctx, &ex.compute, cx.ks, &mut ex.ks.ext, &mut cx.work.em[base + hold], kk, top, self.md_exact.get(&top))?;
                    let c = &self.lz_e[&i];
                    let mut src = [PolyRef::default(); 8];
                    (src[0], src[1]) = (dstv.r(), ext.r());
                    let w = WsumArgs { out: dstv.r(), src, w: c.v.vptr(), ws: c.s.vptr(), pr: ctx.pr(), nsrc: 2, rowstride: self.nq as i32, n: n as i32, k: kk as i32 };
                    // SAFETY: rows 0..=top of kk cts of the program buffer and of ks.ext, element-wise; tables of |Q| rows
                    match epi.k {
                        Some(_) => launch_result("wsum_k", unsafe { (ctx.table.wsum_k)(&WsumKArgs { w, k: kptr }, ex.compute.raw()) })?,
                        None => launch_result("wsum", unsafe { (ctx.table.wsum)(&w, ex.compute.raw()) })?,
                    }
                    return Ok(());
                }
                if let Some(e) = lin.filter(|_| ks::epi_on()) {
                    return ks::moddown_epi(ctx, &ex.compute, cx.ks, &mut ex.ks.ext, &mut ex.ks.conv, e, kk, top, ks::Join::NONE);
                }
                self.moddown_conv(ctx, &ex.compute, cx.ks, &mut ex.ks.ext, &mut ex.ks.conv, kk, top, ks::Join::NONE)?;
                let a = MdEpiArgs {
                    dst: dstv.r(),
                    x: ext.r(),
                    t: View::of(&ex.ks.conv, 0).r(),
                    binv: ctx.ks.p_inv_mod_q.v.vptr(),
                    binvs: ctx.ks.p_inv_mod_q.s.vptr(),
                    k: kptr,
                    pr: ctx.pr(),
                    dbl: epi.dbl as i32,
                    n: n as i32,
                    kk: kk as i32,
                    pad: 0,
                };
                // SAFETY: kk-ct views of live buffers; dst is a program buffer distinct from ext / conv
                launch_result("md_epilogue", unsafe { (ctx.table.md_epilogue)(&a, ex.compute.raw()) })?;
            }
        }
        Ok(())
    }
}

/// The program buffers a plan needs per call of up to k_max cts (BtsWork::em: count, cts each).
pub fn em_work(nslots: usize, k_max: usize, mode: EmMode) -> (usize, usize) {
    match mode {
        EmMode::Complex => (2 * nslots, k_max),
        EmMode::Real => (nslots, k_max),
    }
}

/// Layout check helper (tests).
pub fn layout_rows(lay: &Layout) -> usize {
    lay.rows()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The stored key's dot: over the chain's level keys and the full key, every row reads its own slot, Q rows in the
    /// first run; and the epilogue's weights give the regen epilogue's words.
    #[test]
    fn cached_dot_layout_and_epilogue() {
        use pc_core::params::{Chain, ChainSpec};
        let mut levels = 0;
        for preset in ["n32", "n32a4", "n32sph"] {
            let chain = Chain::generate(&ChainSpec::preset(preset).expect(preset)).expect(preset);
            let (nq, kp, primes) = (chain.q.len(), chain.p.len(), chain.primes());
            for top in (8..nq - 1).step_by(2) {
                let full = crate::keys::KskShape::full(&chain);
                let mut cases = vec![(full, (nq..nq + kp).collect::<Vec<_>>())];
                if let Some(sp) = crate::keys::level_relin_spec(&chain, top, 14) {
                    levels += 1;
                    cases.push((sp.shape, sp.specials));
                }
                for (sh, specials) in cases {
                    let (rows, q) = cached_rows(top, &specials, nq);
                    assert_eq!(rows.len(), top + 1 + specials.len());
                    let shift = slot_shift(sh.q_top, nq);
                    for (i, &t) in rows.iter().enumerate() {
                        assert_eq!((t as usize) < nq, i < q, "{preset} top {top} row {t}");
                        let read = t as usize - if i < q { 0 } else { shift };
                        assert_eq!(sh.slot_of(t as usize), Some(read), "{preset} top {top} row {t}");
                    }
                }
                let lo = top - 1;
                let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ top as u64;
                let mut rnd = |p: u64| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    (x >> 20) % p
                };
                let al: Vec<u64> = (0..nq).map(|i| rnd(primes[i])).collect();
                let be: Vec<u64> = (0..nq).map(|i| if i == 1 { 0 } else { rnd(primes[i]) }).collect();
                let w = cached_epi_weights(&al, &be, &primes, lo);
                for i in 0..lo {
                    let p = primes[i];
                    let (c, dot, conv) = (rnd(p), rnd(p), rnd(p));
                    let regen = (mulmod(c, al[i], p) + mulmod((dot + p - conv) % p, be[i], p)) % p;
                    let sum = (mulmod(c, w[i], p) + mulmod(dot, w[lo + i], p) + mulmod(conv, w[2 * lo + i], p)) % p;
                    assert!(w[2 * lo + i] < p);
                    assert_eq!(regen, sum);
                }
            }
        }
        assert!(levels > 0);
    }

    /// OpenFHE convention (c0 not halved).
    fn chebval(x: f64, c: &[f64]) -> f64 {
        let (mut b1, mut b2) = (0.0, 0.0);
        for &ck in c.iter().skip(1).rev() {
            let b0 = 2.0 * x * b1 - b2 + ck;
            b2 = b1;
            b1 = b0;
        }
        x * b1 - b2 + c[0] / 2.0
    }

    /// A functional bootstrap's EvalMod program (sine at amplitude A, then a series with a large constant) replayed
    /// exactly on a plaintext at every executor stage (recorded, fused, rewritten + scheduled, buffer-assigned)
    /// against the real-number composition it encodes.
    #[test]
    fn fbs_program_stages_exact() {
        use pc_shadow::evalmod::sim;
        let chain = pc_core::params::Chain::generate(&pc_core::params::ChainSpec::n32()).expect("n32");
        let st = pc_core::scale::ScaleTables::precompute(&chain).expect("tables");
        let base = crate::bts::BtsSetup::n32_shipped();
        let mut b2 = base.clone();
        b2.raise_drops = vec![0, 1];
        let ems: Vec<FMeta> = crate::bts::dense::DensePlan::new(&chain, &b2).expect("dense plan").variants.iter().map(|v| v.em_in).collect();
        let da = base.evalmod_da_its;
        // a GELU-like smooth series of degree 342 on the FBS warp (x sigmoid(1.702 x), X = 118, cf 9)
        let gl: Vec<f64> = {
            let (x_max, g) = (118.05f64, 512.0f64);
            let a = (2.0 * std::f64::consts::PI * x_max / g).sin();
            let n = 343usize;
            let f = |s: f64| {
                let x = g * (s * a).asin() / (2.0 * std::f64::consts::PI);
                x / (1.0 + (-1.702 * x).exp()) / 128.0
            };
            (0..n).map(|k| (0..n).map(|j| { let th = std::f64::consts::PI * (j as f64 + 0.5) / n as f64; f(th.cos()) * (k as f64 * th).cos() }).sum::<f64>() * 2.0 / n as f64).collect()
        };
        let mut ps_gl = PsPlan::fbs(&base.evalmod_coeffs, da, 1.0075, &gl).expect("gelu-like plan");
        ps_gl.post = gl.clone();
        for (name, ps_x, em_in) in [("gelu-like 342", ps_gl, ems[1])] {
            let (prog, out) = build_evalmod_opts(&st, em_in, &ps_x, da as i32, true).expect("program");
            let (rw, rc) = rewrite(prog.fused(), &prog.consts, &st.q);
            let (asg, _) = assign_buffers(schedule_relin_rescales(rw, &st));
            let a = (1.0075 * 2.0 * std::f64::consts::PI).powf(1.0 / (1u64 << da) as f64);
            let bc: Vec<f64> = base.evalmod_coeffs.iter().map(|x| x * a).collect();
            let mut emax: f64 = 0.0;
            for i in 0..=8 {
                let u = -0.12 + 0.03 * i as f64;
                let mut y = chebval(u, &bc);
                for j in 1..=da as i32 {
                    y = 2.0 * y * y - 1.0075f64.powf(2f64.powi(j - da as i32));
                }
                let want = chebval(y, &gl);
                let mut bufs = vec![sim::encode(u * em_in.nf, &st.q)];
                sim::run(&st, &asg, &rc, &mut bufs);
                emax = emax.max((sim::decode(&st, &bufs[0], out.top, out.nl, out.nf) - want).abs());
            }
            println!("fbs {name} assigned: max err {emax:.3e} (out {out:?})");
            assert!(emax < 1e-9, "{name}: {emax:.3e}");
        }
        for (deg, c0, amp, em_in) in [(16usize, 0.0, 1.0, ems[0]), (16, 1.0, 1.0, ems[0]), (16, 8.0 / 128.0, 1.07, ems[0]), (16, 8.0 / 128.0, 1.07, ems[1]), (64, 0.5, 1.0, ems[1]), (64, 2.0, 1.07, ems[0]), (284, 0.25, 1.0076, ems[1])] {
            let cf = 2f64.powi(-7);
            let mut post: Vec<f64> = (0..=deg).map(|i| cf * 0.3 * 0.97f64.powi(i as i32) * (1.0 + i as f64).sin()).collect();
            post[0] = c0;
            let ps = PsPlan::fbs(&base.evalmod_coeffs, da, amp, &post).expect("fbs plan");
            let (prog, out) = build_evalmod_opts(&st, em_in, &ps, da as i32, true).expect("program");
            let fused = prog.fused();
            let (rw, rc) = rewrite(fused.clone(), &prog.consts, &st.q);
            let sch = schedule_relin_rescales(rw, &st);
            let (asg, _) = assign_buffers(sch.clone());
            let a = (amp * 2.0 * std::f64::consts::PI).powf(1.0 / (1u64 << da) as f64);
            let bc: Vec<f64> = base.evalmod_coeffs.iter().map(|x| x * a).collect();
            for (name, ops, consts, outbuf) in [("raw", &prog.ops, &prog.consts, 0usize), ("fused", &fused, &prog.consts, 0), ("scheduled", &sch, &rc, 0), ("assigned", &asg, &rc, 0)] {
                let mut emax: f64 = 0.0;
                for i in 0..=8 {
                    let u = -0.12 + 0.03 * i as f64;
                    let mut y = chebval(u, &bc);
                    for j in 1..=da as i32 {
                        y = 2.0 * y * y - amp.powf(2f64.powi(j - da as i32));
                    }
                    let want = chebval(y, &post);
                    let mut bufs = vec![sim::encode(u * em_in.nf, &st.q)];
                    sim::run(&st, ops, consts, &mut bufs);
                    let got = sim::decode(&st, &bufs[outbuf], out.top, out.nl, out.nf);
                    emax = emax.max((got - want).abs());
                }
                println!("fbs deg {deg} c0 {c0} amp {amp} {name}: max err {emax:.3e} (out {out:?})");
                assert!(emax < 1e-9, "fbs deg {deg} c0 {c0} {name}: {emax:.3e}");
            }
        }
    }

    /// The value of every buffer after `ops` as a hash of the expression that computed it (rows included).
    fn symbolic(ops: &[EmOp], out: usize) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut v: BTreeMap<usize, u64> = BTreeMap::new();
        let h = |parts: &[u64]| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            parts.hash(&mut h);
            h.finish()
        };
        let o = |k: &Option<usize>| k.map_or(0, |k| k as u64 + 1);
        for op in ops {
            let g = |i: &usize| *v.get(i).unwrap_or(&(*i as u64));
            let (dst, val) = match op {
                EmOp::Copy { dst, src, .. } => (*dst, g(src)),
                EmOp::Add { dst, a, b, n, sub } => (*dst, h(&[1, g(a), g(b), *n as u64, *sub as u64])),
                EmOp::MulConst { x, n, k } => (*x, h(&[2, g(x), *n as u64, *k as u64])),
                EmOp::AddConst { x, n, k } => (*x, h(&[3, g(x), *n as u64, *k as u64])),
                EmOp::Rescale { x, n, k } => (*x, h(&[4, g(x), *n as u64, o(k)])),
                EmOp::Mult { dst, a, b, n, epi } => (*dst, h(&[5, g(a), g(b), *n as u64, epi.dbl as u64, o(&epi.k)])),
                EmOp::MultAcc { dst, pairs, n, epi } => {
                    let mut p = vec![6, g(dst), *n as u64, epi.dbl as u64, o(&epi.k)];
                    p.extend(pairs.iter().flat_map(|(a, b)| [g(a), g(b)]));
                    (*dst, h(&p))
                }
                EmOp::WSum { dst, srcs, n, k } => {
                    let mut p = vec![7, *n as u64, *k as u64];
                    p.extend(srcs.iter().map(g));
                    (*dst, h(&p))
                }
                other => panic!("not in a decode program: {other:?}"),
            };
            v.insert(dst, val);
        }
        v[&out]
    }

    /// PC_EM_GROUP's passes on the decode's two EvalMod series: the same expression in the output buffer, fewer batches.
    #[test]
    fn grouped_products_compute_the_same_value() {
        let chain = pc_core::params::Chain::generate(&pc_core::params::ChainSpec::preset("n32a4").expect("preset")).expect("chain");
        let st = pc_core::scale::ScaleTables::precompute(&chain).expect("tables");
        let shipped = crate::bts::BtsSetup::n32_shipped();
        let series = [("47:2", pc_shadow::evalmod::sine_base(16.0, 2, 47), 2u32), ("w14", pc_core::bts_setup::SPARSE_B_K16_W14.to_vec(), shipped.evalmod_da_its)];
        for (name, coeffs, da) in series {
            let mut setup = shipped.clone();
            setup.boot_k = 16.0;
            (setup.evalmod_coeffs, setup.evalmod_da_its) = (coeffs, da);
            let plan = crate::bts::dense::DensePlan::new(&chain, &setup).expect("dense plan");
            let (input, ps) = (plan.variants[0].em_in, &plan.ps);
            let (one, m1, b1) = EvalModPlan::<u32>::program_grouped(&st, input, ps, da, 1, 1, false).expect("program");
            for g in 2..=4 {
                let (prog, m, b) = EvalModPlan::<u32>::program_grouped(&st, input, ps, da, g, 1, false).expect("program");
                assert_eq!((m.top, m.nl, m.nf), (m1.top, m1.nl, m1.nf));
                assert_eq!(symbolic(&prog.ops, 0), symbolic(&one.ops, 0), "{name}, groups of {g}");
                let (ops, _) = assign_buffers(prog.ops.clone());
                let fz = plan_fusions(&ops, &prog.consts, &st.q);
                let groups = product_groups(&ops, &fz, &st, g);
                let rows: Vec<(usize, usize)> = groups.iter().map(|(&i, &c)| (fused_len(&ops, i, &st).expect("a product").1, c)).collect();
                let count = |ops: &[EmOp]| (0..ops.len()).filter(|&i| fused_len(ops, i, &st).is_some()).count();
                let resc = |ops: &[EmOp]| ops.iter().filter(|o| matches!(o, EmOp::Rescale { .. })).count();
                println!("{name} g={g}: {} products, groups (rows, products) {rows:?}; rescales {} -> {}; buffers {b1} -> {b}", count(&ops), resc(&one.ops), resc(&prog.ops));
                assert!(!groups.is_empty(), "{name}, groups of {g}: nothing grouped");
            }
        }
    }

    /// PC_EM_RS_GROUP's pass on the decode's two EvalMod series: the same expression in the output buffer, no fusion or product
    /// batch lost, some rescales together, each group's tables on its own rows.
    #[test]
    fn grouped_rescales_compute_the_same_value() {
        for preset in ["n32a4", "n32sph"] {
            let chain = pc_core::params::Chain::generate(&pc_core::params::ChainSpec::preset(preset).expect("preset")).expect("chain");
            let st = pc_core::scale::ScaleTables::precompute(&chain).expect("tables");
            let shipped = crate::bts::BtsSetup::n32_shipped();
            let series = [("47:2", pc_shadow::evalmod::sine_base(16.0, 2, 47), 2u32), ("w14", pc_core::bts_setup::SPARSE_B_K16_W14.to_vec(), shipped.evalmod_da_its)];
            for (name, coeffs, da) in series {
                let mut setup = shipped.clone();
                setup.boot_k = 16.0;
                (setup.evalmod_coeffs, setup.evalmod_da_its) = (coeffs, da);
                let plan = crate::bts::dense::DensePlan::new(&chain, &setup).expect("dense plan");
                let (input, ps) = (plan.variants[0].em_in, &plan.ps);
                for g in [1, 3] {
                    let (one, m1, b1) = EvalModPlan::<u32>::program_grouped(&st, input, ps, da, g, 1, false).expect("program");
                    for (r, lazy) in [(2, false), (3, false), (4, false), (3, true), (4, true)] {
                        let base = fusions_of(&one.ops, &one.consts, &st, g, lazy).0;
                        let (prog, m, b) = EvalModPlan::<u32>::program_grouped(&st, input, ps, da, g, r, lazy).expect("program");
                        assert_eq!((m.top, m.nl, m.nf), (m1.top, m1.nl, m1.nf));
                        assert_eq!(symbolic(&prog.ops, 0), symbolic(&one.ops, 0), "{name}, {g}, {r}");
                        let (ops, _) = assign_buffers(prog.ops.clone());
                        assert_eq!(symbolic(&ops, 0), symbolic(&one.ops, 0), "{name}, {g}, {r}: assigned");
                        let (now, lz) = fusions_of(&prog.ops, &prog.consts, &st, g, lazy);
                        assert!(now.iter().zip(&base).all(|(a, b)| a >= b), "{name}, {g}, {r}: {base:?} -> {now:?}");
                        let groups = rescale_groups(&ops, &plan_fusions(&ops, &prog.consts, &st.q), &lz, &st, r, em_rs_rows());
                        assert!(groups.iter().all(|(&i, x)| !lz.takes(i, x.2)));
                        let list: Vec<(usize, usize)> = groups.values().map(|g| (2 * (g.0 - 2), g.1.len())).collect();
                        println!("{preset} {name} g={g} r={r} lazy={lazy}: (rows, rescales) {list:?}; buffers {b1} -> {b}; fusions {base:?} -> {now:?}");
                        assert!(!groups.is_empty(), "{name}, {g}, {r}: nothing grouped");
                        for (n, items, _) in groups.values() {
                            let np = chain.primes().len();
                            let (soff, tops, kept) = rs_group_rows(*n, items, np);
                            assert_eq!((tops.len(), kept.len(), soff[1][2]), (4 * items.len(), 2 * (n - 2) * items.len(), ((4 * items[0].1 + 1) * np + n - 2) as u32));
                        }
                    }
                }
            }
        }
    }

    /// PC_EM_MERGE_TAIL's pass on the decode's series at every raise drop: one relinearization less where the series has the
    /// product (47:2), the same program where it has not (w14), the same landing, and the same residues out of random
    /// ones in (a scalar run of the op stream: products and sums are exact, rescales deterministic).
    #[test]
    fn merged_tail_computes_the_same_residues() {
        let chain = pc_core::params::Chain::generate(&pc_core::params::ChainSpec::preset("n32sph").expect("preset")).expect("chain");
        let st = pc_core::scale::ScaleTables::precompute(&chain).expect("tables");
        let shipped = crate::bts::BtsSetup::n32_shipped();
        // A second K exercises the PS tail even when the K16 program already accumulates the last pair.
        let series = [
            ("47:2", pc_shadow::evalmod::sine_base(16.0, 2, 47), 2u32),
            ("47:2 K15", pc_shadow::evalmod::sine_base(15.0, 2, 47), 2),
            ("w14", pc_core::bts_setup::SPARSE_B_K16_W14.to_vec(), shipped.evalmod_da_its),
        ];
        let relins = |ops: &[EmOp]| ops.iter().filter(|o| matches!(o, EmOp::Mult { .. } | EmOp::MultAcc { .. })).count();
        for (name, coeffs, da) in series {
            let mut setup = shipped.clone();
            setup.boot_k = 16.0;
            setup.raise_drops = (0..=if da == 2 { 5 } else { 3 }).collect();
            (setup.evalmod_coeffs, setup.evalmod_da_its) = (coeffs, da);
            let plan = crate::bts::dense::DensePlan::new(&chain, &setup).expect("dense plan");
            let fewer = usize::from(da == 2 && pc_shadow::evalmod::even3::table(&plan.ps, 2).is_none());
            for v in &plan.variants {
                for (g, r) in [(1, 1), (3, 4)] {
                    let (one, m1, b1) = EvalModPlan::<u32>::program_opts(&st, v.em_in, &plan.ps, da, g, r, false, false).expect("program");
                    let (two, m2, b2) = EvalModPlan::<u32>::program_opts(&st, v.em_in, &plan.ps, da, g, r, false, true).expect("program");
                    assert_eq!((m1.top, m1.nl, m1.nf.to_bits()), (m2.top, m2.nl, m2.nf.to_bits()));
                    assert_eq!(relins(&one.ops), relins(&two.ops) + fewer, "{name} drop {}", v.drop);
                    let count = |ops: &[EmOp]| (0..ops.len()).filter(|&i| fused_len(ops, i, &st).is_some()).count();
                    println!("{name} drop {} groups {g}/{r}: relinearizations {} -> {}, fused {} -> {}, buffers {b1} -> {b2}", v.drop, relins(&one.ops), relins(&two.ops), count(&one.ops), count(&two.ops));
                    let mut z = 0x9e37_79b9_7f4a_7c15u64 ^ v.drop as u64;
                    for _ in 0..4 {
                        let x: Vec<u64> = st.q.iter().map(|p| { z = z.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (z >> 20) % p }).collect();
                        let run = |p: &EmProgram| {
                            let (ops, n) = assign_buffers(p.ops.clone());
                            let mut b = vec![vec![0u64; st.q.len()]; n];
                            b[0] = x.clone();
                            pc_shadow::evalmod::sim::run(&st, &ops, &p.consts, &mut b);
                            b[0][..=m1.top as usize].to_vec()
                        };
                        assert_eq!(run(&one), run(&two), "{name} drop {}", v.drop);
                    }
                }
            }
        }
    }

    /// Probe (ignored): the decode's EvalMod programs as executed, op by op.
    #[test]
    #[ignore]
    fn dump_programs() {
        let chain = pc_core::params::Chain::generate(&pc_core::params::ChainSpec::preset("n32sph").expect("preset")).expect("chain");
        let st = pc_core::scale::ScaleTables::precompute(&chain).expect("tables");
        let shipped = crate::bts::BtsSetup::n32_shipped();
        let series = [("47:2", pc_shadow::evalmod::sine_base(16.0, 2, 47), 2u32), ("w14", pc_core::bts_setup::SPARSE_B_K16_W14.to_vec(), shipped.evalmod_da_its)];
        for (name, coeffs, da) in series {
            let mut setup = shipped.clone();
            setup.boot_k = 16.0;
            (setup.evalmod_coeffs, setup.evalmod_da_its) = (coeffs, da);
            let plan = crate::bts::dense::DensePlan::new(&chain, &setup).expect("dense plan");
            let (prog, _, _) = EvalModPlan::<u32>::program_grouped(&st, plan.variants[0].em_in, &plan.ps, da, 3, em_rs_group(), em_lazy_ntt()).expect("program");
            let (ops, _) = assign_buffers(prog.ops.clone());
            let fz = plan_fusions(&ops, &prog.consts, &st.q);
            for (i, o) in ops.iter().enumerate() {
                println!("OP {name} {i} skip={} fused={:?} wg={} rf={} {o:?}", fz.skip_a[i], fused_len(&ops, i, &st), fz.wgroups.contains_key(&i), fz.rfold.contains_key(&i));
            }
        }
    }

    /// PC_EM_LAZY_NTT's plan on the decode's two EvalMod series: which transforms are put off, and that nothing reads a
    /// correction's buffer or the sum in between.
    #[test]
    fn lazy_transforms_of_the_decode_series() {
        let chain = pc_core::params::Chain::generate(&pc_core::params::ChainSpec::preset("n32a4").expect("preset")).expect("chain");
        let st = pc_core::scale::ScaleTables::precompute(&chain).expect("tables");
        let shipped = crate::bts::BtsSetup::n32_shipped();
        // The short programs have no deferred transforms. Keep a general PS series in the check.
        let series = [
            ("47:2", pc_shadow::evalmod::sine_base(16.0, 2, 47), 2u32),
            ("47:2 K15", pc_shadow::evalmod::sine_base(15.0, 2, 47), 2),
            ("w14", pc_core::bts_setup::SPARSE_B_K16_W14.to_vec(), shipped.evalmod_da_its),
        ];
        let mut most = 0;
        for (name, coeffs, da) in series {
            let mut setup = shipped.clone();
            setup.boot_k = 16.0;
            (setup.evalmod_coeffs, setup.evalmod_da_its) = (coeffs, da);
            let plan = crate::bts::dense::DensePlan::new(&chain, &setup).expect("dense plan");
            for (g, r) in [(1, 1), (3, 1), (1, 4), (3, 4)] {
                let (prog, _, _) = EvalModPlan::<u32>::program_grouped(&st, plan.variants[0].em_in, &plan.ps, da, g, r, true).expect("program");
                let (ops, _) = assign_buffers(prog.ops.clone());
                let fz = plan_fusions(&ops, &prog.consts, &st.q);
                let groups = if g > 1 { product_groups(&ops, &fz, &st, g) } else { BTreeMap::new() };
                let lz = plan_lazy(&ops, &fz, &groups, &st);
                assert!(rescale_groups(&ops, &fz, &lz, &st, r, em_rs_rows()).iter().all(|(&i, x)| !lz.takes(i, x.2)));
                let rows: usize = lz.from.keys().map(|&i| match ops[i] { EmOp::Rescale { n, .. } => 2 * (n - 2), EmOp::Mult { n, .. } => 2 * n, _ => 0 }).sum();
                println!("{name} g={g} r={r}: {:?} into {:?}: {rows} forward rows saved", lz.from, lz.into);
                assert_eq!(lz.from.len(), lz.into.values().map(|v| v.len()).sum::<usize>());
                for (&j, v) in &lz.into {
                    assert!(!lz.from.contains_key(&j), "op {j} puts its own transform off");
                    for i in v {
                        let y = lz.from[i];
                        assert!(y.hold != y.d && y.hold != 0 && *i < j);
                        for t in i + 1..j {
                            assert!(lz.skip.contains(&t) || !eff_reads(&ops, &fz, t, true).contains(&y.hold), "op {t} reads the correction of {i}");
                            assert!(!eff_writes(&ops, &fz, t, true).contains(&y.hold), "op {t} writes the correction of {i}");
                        }
                    }
                }
                most = most.max(lz.from.len());
            }
        }
        assert_eq!(most, 3);
    }

    /// Probe (ignored): EvalMod output level of an FBS for K32 tables of other degrees / double-angle counts.
    #[test]
    #[ignore]
    fn fbs_table_depth_probe() {
        let chain = pc_core::params::Chain::generate(&pc_core::params::ChainSpec::n32()).expect("n32");
        let st = pc_core::scale::ScaleTables::precompute(&chain).expect("tables");
        let mut b2 = crate::bts::BtsSetup::n32_shipped();
        b2.raise_drops = vec![0];
        let em_in = crate::bts::dense::DensePlan::new(&chain, &b2).expect("dense plan").variants[0].em_in;
        for (deg, r) in [(14usize, 6u32), (44, 3), (52, 3), (59, 3), (88, 2), (100, 2), (119, 2), (180, 1), (247, 1), (247, 0)] {
            let n = deg + 1;
            let ang = 2.0 * std::f64::consts::PI * 32.0 / (1u64 << r) as f64;
            let f = |y: f64| (2.0 * std::f64::consts::PI).powf(-1.0 / (1u64 << r) as f64) * (ang * y - 2.0 * std::f64::consts::PI / 4.0 / (1u64 << r) as f64).cos();
            let tab: Vec<f64> = (0..n).map(|k| (0..n).map(|j| { let th = std::f64::consts::PI * (j as f64 + 0.5) / n as f64; f(th.cos()) * (k as f64 * th).cos() }).sum::<f64>() * 2.0 / n as f64).collect();
            for pd in [8usize, 16, 64] {
                let post: Vec<f64> = (0..=pd).map(|i| 0.01 / (1.0 + i as f64)).collect();
                let ps = PsPlan::fbs(&tab, r, 1.0, &post).expect("plan");
                let (_, out) = build_evalmod_opts(&st, em_in, &ps, r as i32, true).expect("program");
                // fit error of the table's sine after r double angles at amplitude 1
                let mut emax: f64 = 0.0;
                for i in 0..=2000 {
                    let y = -1.0 + i as f64 / 1000.0;
                    let mut c = chebval(y, &tab) * (2.0 * std::f64::consts::PI).powf(1.0 / (1u64 << r) as f64);
                    for _ in 0..r { c = 2.0 * c * c - 1.0; }
                    emax = emax.max((c - (2.0 * std::f64::consts::PI * 32.0 * y).sin()).abs());
                }
                println!("table deg {deg} r {r} post {pd}: in {} -> out top {} nl {} (sine err {emax:.2e})", em_in.top, out.top, out.nl);
            }
        }
    }

    /// Liveness assignment on the shipped programs: fewer buffers, and every op's operands stay distinct where they
    /// were distinct before (no new aliasing inside an op).
    #[test]
    fn liveness_shipped_programs() {
        let chain = pc_core::params::Chain::generate(&pc_core::params::ChainSpec::n32()).expect("n32");
        let setup = crate::bts::BtsSetup::n32_shipped();
        let plan = crate::bts::dense::DensePlan::new(&chain, &setup).expect("dense plan");
        let st = pc_core::scale::ScaleTables::precompute(&chain).expect("tables");
        let v = &plan.variants[0];
        let ps = PsPlan::from_coeffs(&setup.evalmod_coeffs).expect("ps");
        let (prog, _) = build_evalmod_opts(&st, v.em_in, &ps, setup.evalmod_da_its as i32, true).expect("program");
        let fused = prog.fused();
        let before = slots_of(&fused);
        let (ops, after) = assign_buffers(fused.clone());
        println!("dense EvalMod: {} ops, buffers {before} -> {after}", ops.len());
        assert!(after < before);
        let (rw, _) = rewrite(fused.clone(), &prog.consts, &st.q);
        let rw = schedule_relin_rescales(rw, &st);
        let after_rw = assign_buffers(rw.clone()).1;
        println!("dense EvalMod rewritten: {} -> {} ops, buffers {after_rw}", fused.len(), rw.len());
        assert!(after_rw <= after && after_rw == v.em_slots);
        for (a, b) in fused.iter().zip(&ops) {
            let (mut a, mut b) = (a.clone(), b.clone());
            let (ia, ib): (Vec<usize>, Vec<usize>) = (ids_mut(&mut a).into_iter().map(|x| *x).collect(), ids_mut(&mut b).into_iter().map(|x| *x).collect());
            for i in 0..ia.len() {
                for j in 0..ia.len() {
                    assert_eq!(ia[i] == ia[j], ib[i] == ib[j], "{a:?} -> {b:?}");
                }
            }
        }
        let k24 = crate::bts::sparse_b::ps_k24().expect("k24");
        let (p2, _) = build_evalmod(&st, v.em_in, &k24, 5).expect("k24 program");
        let f2 = p2.fused();
        let (r2, c2) = rewrite(f2.clone(), &p2.consts, &st.q);
        println!("K24 EvalMod: buffers {} -> {}; rewritten {} -> {} ops, buffers {}", slots_of(&f2), assign_buffers(f2.clone()).1, f2.len(), r2.len(), assign_buffers(r2.clone()).1);
        let copies = |o: &[EmOp]| o.iter().filter(|x| matches!(x, EmOp::Copy { .. })).count();
        println!("K24 copies {} -> {}, constant rows {} -> {}", copies(&f2), copies(&r2), p2.consts.len(), c2.len());
        for (i, o) in r2.iter().enumerate() {
            println!("  {i:3} {o:?}");
        }
    }
}

