//! The dense route in StC-first order (`RouteKind::StcFirst`; FIDESlib FIDESLIB_BTS_STC_FIRST, Lattigo's
//! "DecodeThenModUp"): SlotsToCoeffs runs on the INPUT ciphertext before the raise, at limbs `entry .. 2d-1`, and
//! EvalMod's output is the bootstrap output:
//!   begin -> stc_first_input (StC stages; the "split", where a PCMM/CCMM consumes it) -> mod_raise -> fold ->
//!   CtS x4 -> EvalMod -> stc_first_output (x 2^CF, slot restore)
//! Mode 2 (shipped): the last StC stage carries ModRaise's FLEXIBLEAUTO adjust, so it depends on the call (CF, input
//! scale, raise variant) and is re-levelled on the device per key into a bounded LRU `StageCache` (FIDESlib
//! `relevelPlaintext`). Inputs deeper than the entry take the shipped order. Modes, the reference CF and the cache:
//! docs/ARCHITECTURE.md "pc-gpu StC-first route". On a lean chain (`ChainSpec::lean`) the StC stages run on the single
//! primes above q0, one each, their plaintexts at the prime's scale times a factor (`THIN_SPLIT`; the last stage's per
//! call): the product keeps the input's scale but for the factors, which spread the 2^-CF reduction over the stages.
use super::cts::{diag_coeffs, fold_periodic_giants, stage_width, KeyTails, LtEnd, LtGeom, LtPts, LtStage, PtSource};
use super::dense::{DensePlan, LtHost};
use super::evalmod::{EmMode, EvalModPlan};
use super::finish::{pow2_exp, Pow2};
use super::raise::{self, small_int_tab, EncapsKeys, RaisePlan};
use super::stc_high::{StcHighPlan, StcHighSetup};
use super::{common_meta, no_stage, BtsCx, BtsKeyRing, BtsPrecomp, BtsRoute, BtsSetup, BtsState, BtsWorkShape, MemReq, PsRing, RouteKind, SparseRotRing, Staged, StcHigh};
use crate::context::{Context, DevStrategy, DevWord};
use crate::ct::Ct;
use crate::error::{shape, Error, Result};
use crate::ks::{self, DotIo, KeyGroup, KsPlans, KskSource, View};
use crate::ntt::{self, Dir, RowList};
use crate::poly::{CtBuf, Layout};
use pc_core::bts_setup::{cts_stc_factors, stc_first_mode2_factor, C64};
use pc_core::encode::Complex;
use pc_core::modmul::DevPrimeConst;
use pc_core::params::Chain;
use pc_core::scale::ScaleTables;
use pc_cuda::{launch_result, Arena, Compute, ConstBuf, DBuf, Device, Event, PinnedBuf, Stream};
use pc_kernels::{SmallIntArgs, SmallIntTab};
use pc_shadow::fides::FMeta;
use pc_shadow::{CtMeta, PtMeta, Route, Shadow};
use std::cell::RefCell;
use std::marker::PhantomData;

/// Scale of the re-levelling sources (2^60: any scale works, the division is exact; the integers stay far below the
/// 4-limb product).
pub const SRC_LOG2: i32 = 60;
/// Source limbs a re-levelled plaintext is reconstructed from (FIDESlib `relevelPlaintext`: 4).
pub const SRC_LIMBS: usize = 4;
/// A lean chain's single-prime StC stages: log2 of the fixed factors of the stages before the re-levelled last one.
/// The stages' diagonals have 64, 2048 and 65,536 nonzero coefficients (rounding 2^0.45 / 2^3.7 / 2^6.2 per unit of
/// scale), so the early stages take most of the reduction (measured against [-7, -3.5], [-8, -4], [-5, -3],
/// [-4, -2]: this split loses the least refresh precision against n32's paired stages, 0.2-0.4 bits at CF 8-13).
pub const THIN_SPLIT: [f64; 2] = [-6.0, -3.0];
/// The reference CF of a lean chain's last stage (the factors above are set for it; lower CFs are pre-scaled to it).
pub const THIN_CF_REF: u32 = 13;
/// The fixed factors of a lean chain's StC stages under a PCMM input (own CF, scaled by 1/(w_scale 2^shift), ~2^-20
/// for 16-bit weights): with `THIN_SPLIT` that reduction lands in the last stage alone, the full-period one, whose
/// 27-bit plaintexts then keep ~6 bits; spread over the three stages it costs each ~5 bits more than a refresh.
pub const THIN_SPLIT_PCMM: [f64; 2] = [-10.0, -8.0];

/// The top limb of the mode-2 split (degree 2 there, where a PCMM / CCMM consumes it): 2d - 1, or a lean chain's
/// single prime above q0 (`StcFirstRoute::split_top` for the shipped StC budget).
pub fn split_top(chain: &Chain) -> usize {
    chain.lone_top().unwrap_or(2 * chain.level_unit - 1)
}

/// StC-first mode (FIDESLIB_BTS_STC_FIRST).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StcFirstMode {
    /// Every stage fixed; the last carries 2^-deg; the raise adjusts (non-prescaled).
    Plain,
    /// The last stage per call (CF, input scale, variant) carrying the raise adjust; the raise is prescaled.
    Folded,
}

/// The StC-first part of the bootstrap configuration (names of perseus' knobs in the field docs).
#[derive(Clone, Debug, PartialEq)]
pub struct StcFirstSetup {
    /// FIDESLIB_BTS_STC_FIRST (1 / 2).
    pub mode: StcFirstMode,
    /// The reference CF of the cached last stage (FIDESlib kStcFirstCfRef).
    pub cf_ref: u32,
    /// The route's default CF (FIDESLIB_BTS_STC_FIRST_CF; None = `BtsSetup::cf_default`). A `Route::cf` wins.
    pub cf_default: Option<u32>,
    /// Last-stage cache entries (the MemPlan's; FIDESLIB_STC_LAST_CACHE, perseus default 24, ~0.2 GB each).
    pub cache_slots: usize,
    /// `own_cf` of calls through the `Staged` trait (the staged API object passes it per call).
    pub own_cf: bool,
    /// StC outside a bootstrap (`stc_high`): the shapes and cache it serves; None = no stc_high.
    pub high: Option<StcHighSetup>,
    /// A lean chain's fixed input stages once more at these factors (log2), for calls at their own CF (the PCMM's
    /// inputs, `THIN_SPLIT_PCMM`); None = every call takes `THIN_SPLIT`.
    pub own_split: Option<[f64; 2]>,
    /// The largest member CF of a refresh pair (config `bts.pair_cf_max`; None = cf_ref - 1, the pair's last stage at
    /// cf_ref). A pair with a member at cf_ref or above runs its last stage at its larger CF + 1 (the entry's x + conj x
    /// doubles the payload), each member pre-scaled by 2^(stage CF - 1 - CF) as below the reference.
    pub pair_cf_max: Option<u32>,
}

impl StcFirstSetup {
    /// The shipped n32 StC-first configuration: mode 2, reference CF 20, route CF 13, 4 cache entries.
    pub fn n32_shipped() -> StcFirstSetup {
        StcFirstSetup { mode: StcFirstMode::Folded, cf_ref: 20, cf_default: Some(13), cache_slots: 4, own_cf: false, high: None, own_split: None, pair_cf_max: None }
    }
}

// ── re-levelled stage cache ──────────────────────────────────────────────────────────────────────────────────────

/// Words of a `SmallIntTab` (all 4-byte fields).
const TAB_WORDS: usize = std::mem::size_of::<SmallIntTab>() / 4;
const _: () = assert!(std::mem::size_of::<SmallIntTab>() % 4 == 0);

fn tab_words(t: &SmallIntTab) -> &[u32] {
    // SAFETY: SmallIntTab is repr(C) of i32/u32 fields and arrays only (size asserted a multiple of 4)
    unsafe { std::slice::from_raw_parts(t as *const SmallIntTab as *const u32, TAB_WORDS) }
}

/// A stage's diagonals on the host at 2^SRC_LOG2 (the re-levelling source).
#[derive(Clone, Debug)]
pub struct SrcHost {
    pub geom: LtGeom,
    pub coeffs: Vec<Vec<i128>>,
}

impl SrcHost {
    pub fn new(chain: &Chain, geom: LtGeom, values: &[Vec<C64>]) -> Result<SrcHost> {
        let (geom, coeffs) = fold_periodic_giants(chain.n, geom, diag_coeffs(chain, values, (SRC_LOG2 as f64).exp2())?);
        Ok(SrcHost { geom, coeffs })
    }
    pub fn bytes<W: DevWord>(&self, n: usize) -> usize {
        Arena::bytes_for::<W>(self.coeffs.len() * SRC_LIMBS * n)
    }
}

/// A re-levelling source on the device: `[diagonal][4 bottom limbs][N]`, coefficient form.
pub struct RelevelSrc<'a, W: DevWord> {
    pub geom: LtGeom,
    rows: ConstBuf<'a, W>,
}

impl<'a, W: DevWord> RelevelSrc<'a, W> {
    pub fn new<M: DevStrategy<W>>(arena: &'a Arena, s: &Stream<Compute>, ctx: &Context<'_, W, M>, h: &SrcHost) -> Result<Self> {
        let n = ctx.lay.n;
        let q: Vec<u64> = (0..SRC_LIMBS).map(|i| ctx.prime(i)).collect();
        let mut w = Vec::with_capacity(h.coeffs.len() * SRC_LIMBS * n);
        for c in &h.coeffs {
            for &p in &q {
                w.extend(c.iter().map(|&x| W::from_u64(x.rem_euclid(p as i128) as u64)));
            }
        }
        Ok(RelevelSrc { geom: h.geom, rows: ConstBuf::new(arena, "bts.stc_first", s, &w)? })
    }
}

/// One re-levelled stage of a cache shape: its source, its input top, how it ends, whether it carries the factor, and
/// whether it drops the single prime q[top] (`thin`: its plaintexts at q[top] times the factor, `run_lt_thin`) instead
/// of a level (at sf(top)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageShape {
    pub src: usize,
    pub top: usize,
    pub end: LtEnd,
    pub scaled: bool,
    pub thin: bool,
}

/// What a cache entry was built for (opaque to the cache: the caller's rounding of its continuous parameters).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CacheKey(pub [i64; 3]);

/// The input-scale part of a mode-2 last-stage key: log2(nf) in units of 1e-6, so inputs whose scales differ by less
/// than ~7e-7 (relative) share an entry and the factor of the input that filled it.
pub fn nf_key(nf: f64) -> i64 {
    (nf.log2() * 1e6).round() as i64
}

/// In a run that compares the devices word for word (PC_REPLICA_CHECK = `1` / `self` / `steps` / `units` / `graph`, the
/// values pc-program's replay checks on), the cached last stage's key holds the exact input scale, so its plaintexts do
/// not depend on which refresh of a key (`nf_key`) came first on a device.
fn cache_nf(nf: f64) -> i64 {
    static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *EXACT.get_or_init(|| std::env::var("PC_REPLICA_CHECK").is_ok_and(|v| matches!(v.as_str(), "1" | "self" | "steps" | "units" | "graph"))) {
        nf.to_bits() as i64
    } else {
        nf_key(nf)
    }
}

struct Slot<'a, W: DevWord> {
    key: Option<CacheKey>,
    used: u64,
    stages: Vec<LtStage<'a, W>>,
    tabs: Vec<DBuf<'a, Compute, u32>>,
    pinned: Vec<PinnedBuf<u32>>,
    ntt: Vec<RowList<'a>>,
    /// recorded after the last fill's table copies (the pinned buffers' reuse waits on it)
    ev: Event,
}

/// Cache counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Distinct keys asked for so far (the entries a cache needs to never evict).
    pub keys: u64,
}

struct CacheState<'a, W: DevWord> {
    slots: Vec<Slot<'a, W>>,
    clock: u64,
    locked: bool,
    /// Every access refused (a capture must not bake an LRU entry that later calls evict: `ForbidLock`).
    forbid: bool,
    stats: CacheStats,
    seen: std::collections::HashSet<CacheKey>,
}

/// A bounded LRU cache of re-levelled LT stage sequences of one shape (every entry: the shape's stages at their
/// tops, plaintexts rebuilt in place on a miss). No growth: `slots` entries carved at setup.
pub struct StageCache<'a, W: DevWord> {
    pub what: &'static str,
    pub shape: Vec<StageShape>,
    /// per stage: the prime constants by row position (Q 0..=top, then P), for `small_int`'s output rows
    prs: Vec<ConstBuf<'a, DevPrimeConst>>,
    state: RefCell<CacheState<'a, W>>,
}

fn row_ids(lay: &Layout, top: usize) -> Vec<usize> {
    (0..=top).chain(lay.nq..lay.rows()).collect()
}

/// A cache stage's plaintext scale before its factor: sf(top), or the prime a thin stage drops.
fn stage_scale<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, sh: &StageShape) -> Result<f64> {
    if sh.thin {
        Ok(ctx.chain.q[sh.top] as f64)
    } else {
        Ok(ctx.scale.sf(sh.top as i32)?)
    }
}

impl<'a, W: DevWord> StageCache<'a, W> {
    /// Device bytes of a cache of `slots` entries of `shape` over the sources `srcs`.
    pub fn bytes(lay: &Layout, primes: &[u64], shape: &[StageShape], srcs: &[LtGeom], slots: usize, k_max: usize) -> Result<usize> {
        Self::bytes_kp(lay, primes, shape, srcs, slots, k_max, lay.kp)
    }
    /// `bytes` of stages switching over `kp` special primes (`new_kp`).
    pub fn bytes_kp(lay: &Layout, primes: &[u64], shape: &[StageShape], srcs: &[LtGeom], slots: usize, k_max: usize, kp: usize) -> Result<usize> {
        let mut per = 0;
        let mut fixed = 0;
        for sh in shape {
            let g = srcs.get(sh.src).ok_or_else(|| shape_err(sh.src))?;
            let nrows = sh.top + 1 + lay.kp;
            per += LtPts::<W>::bytes(g.npts, nrows, lay.n) + LtStage::<W>::plan_bytes_with(lay, primes, g, sh.top, sh.end, k_max, kp, false)?;
            per += Arena::bytes_for::<u32>(TAB_WORDS);
            per += Arena::bytes_for::<u32>(g.npts * nrows) + Arena::bytes_for::<i32>(g.npts * nrows);
            fixed += Arena::bytes_for::<DevPrimeConst>(nrows);
        }
        Ok(fixed + slots * per)
    }

    /// Carve `slots` entries (zero plaintexts; key tables and plans built once per entry).
    #[allow(clippy::too_many_arguments)]
    pub fn new<M: DevStrategy<W>>(
        what: &'static str,
        arena: &'a Arena,
        dev: &Device,
        s: &Stream<Compute>,
        ctx: &Context<'_, W, M>,
        shape: Vec<StageShape>,
        srcs: &[LtGeom],
        slots: usize,
        keys: &dyn BtsKeyRing,
        stage_ptrs: Option<(*const std::ffi::c_void, *const std::ffi::c_void)>,
        k_max: usize,
        lt_group: i32,
    ) -> Result<Self> {
        Self::new_kp(what, arena, dev, s, ctx, shape, srcs, slots, keys, stage_ptrs, k_max, lt_group, ctx.lay.kp)
    }

    /// `new` with stages switching over `kp` special primes (P': `keys.rot` gives `KskShape::stc_ps` keys; run them
    /// with `KsPlans::new_ps`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_kp<M: DevStrategy<W>>(
        what: &'static str,
        arena: &'a Arena,
        dev: &Device,
        s: &Stream<Compute>,
        ctx: &Context<'_, W, M>,
        shape: Vec<StageShape>,
        srcs: &[LtGeom],
        slots: usize,
        keys: &dyn BtsKeyRing,
        stage_ptrs: Option<(*const std::ffi::c_void, *const std::ffi::c_void)>,
        k_max: usize,
        lt_group: i32,
        kp: usize,
    ) -> Result<Self> {
        let lay = ctx.lay;
        let n = lay.n;
        if slots == 0 {
            return Err(Error::Mem { knob: "StcFirstSetup::cache_slots", value: 0, msg: format!("{what}: a re-levelled stage cache needs at least one entry") });
        }
        let mut prs = Vec::new();
        for sh in &shape {
            let pc: Vec<DevPrimeConst> = row_ids(&lay, sh.top).iter().map(|&i| DevPrimeConst::new(ctx.prime(i), W::BITS)).collect();
            prs.push(ConstBuf::new(arena, "bts.stc_first", s, &pc)?);
        }
        let mut sl = Vec::with_capacity(slots);
        for _ in 0..slots {
            let mut stages = Vec::new();
            let mut tabs = Vec::new();
            let mut pinned = Vec::new();
            let mut nttl = Vec::new();
            for sh in &shape {
                let g = srcs.get(sh.src).ok_or_else(|| shape_err(sh.src))?;
                let ids = row_ids(&lay, sh.top);
                let nrows = ids.len();
                let rows = vec![vec![0u32; nrows * n]; g.npts];
                let pts = LtPts::new(arena, s, ctx, sh.top, PtSource::Rows { rows, ptw: n, enc: 0xFFFF_FFFF })?;
                let pt_nf = stage_scale(ctx, sh)?;
                let mut st = LtStage::new_with(arena, s, ctx, *g, sh.top, sh.end, pt_nf, pts, keys, stage_ptrs, k_max, kp, None)?;
                st.group = lt_group;
                stages.push(st);
                tabs.push(arena.alloc::<Compute, u32>("bts.stc_first", TAB_WORDS)?);
                pinned.push(PinnedBuf::new(dev, TAB_WORDS)?);
                let list: Vec<(u32, i32)> = (0..g.npts).flat_map(|j| ids.iter().enumerate().map(move |(r, &id)| ((j * nrows + r) as u32, id as i32))).collect();
                nttl.push(RowList::new(arena, s, &list)?);
            }
            sl.push(Slot { key: None, used: 0, stages, tabs, pinned, ntt: nttl, ev: Event::new(dev)? });
        }
        Ok(StageCache { what, shape, prs, state: RefCell::new(CacheState { slots: sl, clock: 0, locked: false, forbid: false, stats: CacheStats::default(), seen: Default::default() }) })
    }

    /// Refuse misses (e.g. while a CUDA graph is captured: a fill inside a capture would replay a later table).
    pub fn set_locked(&self, on: bool) {
        self.state.borrow_mut().locked = on;
    }

    /// Refuse every access (`ForbidLock`, while a capture runs).
    pub fn set_forbidden(&self, on: bool) {
        self.state.borrow_mut().forbid = on;
    }

    pub fn stats(&self) -> CacheStats {
        self.state.borrow().stats
    }

    /// Entries the cache holds.
    pub fn slots(&self) -> usize {
        self.state.borrow().slots.len()
    }

    /// Keys held, most recently used first.
    pub fn keys(&self) -> Vec<CacheKey> {
        let st = self.state.borrow();
        let mut v: Vec<(u64, CacheKey)> = st.slots.iter().filter_map(|s| s.key.map(|k| (s.used, k))).collect();
        v.sort_by(|a, b| b.0.cmp(&a.0));
        v.into_iter().map(|x| x.1).collect()
    }

    /// The entry for `key`, built with `factor` on the scaled stages when missing (LRU eviction). Returns its index.
    pub fn get<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, srcs: &[Option<RelevelSrc<'a, W>>], key: CacheKey, factor: f64) -> Result<usize> {
        let mut st = self.state.borrow_mut();
        if st.forbid {
            return Err(shape(self.what, format!("access to {key:?} while locked: a captured graph would bake an LRU entry (run the caller eager)")));
        }
        st.clock += 1;
        let clock = st.clock;
        if st.seen.insert(key) {
            st.stats.keys += 1;
        }
        if let Some(i) = st.slots.iter().position(|sl| sl.key == Some(key)) {
            st.slots[i].used = clock;
            st.stats.hits += 1;
            return Ok(i);
        }
        if st.locked {
            return Err(shape(self.what, format!("cache miss for {key:?} while locked (warm the key before capturing)")));
        }
        let i = st.slots.iter().enumerate().min_by_key(|(_, sl)| sl.used).map(|(i, _)| i).ok_or_else(|| shape(self.what, "no cache entries"))?;
        if st.slots[i].key.is_some() {
            st.stats.evictions += 1;
        }
        st.stats.misses += 1;
        let slot = &mut st.slots[i];
        slot.key = None;
        self.fill(ctx, s, srcs, slot, factor)?;
        slot.key = Some(key);
        slot.used = clock;
        Ok(i)
    }

    /// Run `f` on entry `i`'s stages.
    pub fn with<R>(&self, i: usize, f: impl FnOnce(&[LtStage<'a, W>]) -> Result<R>) -> Result<R> {
        let st = self.state.borrow();
        let slot = st.slots.get(i).ok_or_else(|| shape(self.what, format!("no entry {i}")))?;
        f(&slot.stages)
    }

    fn fill<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, srcs: &[Option<RelevelSrc<'a, W>>], slot: &mut Slot<'a, W>, factor: f64) -> Result<()> {
        let lay = ctx.lay;
        let n = lay.n;
        let q4: Vec<u64> = (0..SRC_LIMBS).map(|i| ctx.prime(i)).collect();
        // the previous fill's table copies left the pinned buffers
        slot.ev.sync()?;
        for (e, sh) in self.shape.iter().enumerate() {
            let src = srcs.get(sh.src).and_then(|o| o.as_ref()).ok_or_else(|| shape_err(sh.src))?;
            let ids = row_ids(&lay, sh.top);
            let nrows = ids.len();
            let primes: Vec<u64> = ids.iter().map(|&i| ctx.prime(i)).collect();
            let pos: Vec<usize> = (0..nrows).collect();
            let f = if sh.scaled { factor } else { 1.0 };
            // integers x 2^SRC -> x f sf(top) (a thin stage: f q[top]): scale by c = f sf(top) / 2^SRC
            let c = f * stage_scale(ctx, sh)? * (-(SRC_LOG2 as f64)).exp2();
            let tab = small_int_tab(&q4, &pos, &primes, Some(c))?;
            slot.pinned[e].as_mut_slice().copy_from_slice(tab_words(&tab));
            // SAFETY: the pinned buffer is not written again before `ev` (recorded below) completes
            unsafe { slot.tabs[e].upload_pinned_async(s, 0, &slot.pinned[e])? };
            let npts = src.geom.npts;
            let out = slot.stages[e].pts.rows_mut();
            if out.len() < npts * nrows * n {
                return Err(shape(self.what, format!("entry plaintexts hold {} words, the stage needs {}", out.len(), npts * nrows * n)));
            }
            let a = SmallIntArgs {
                src: src.rows.dptr() as *const std::ffi::c_void,
                out: out.vptr_mut(),
                tab: slot.tabs[e].dptr() as *const SmallIntTab,
                pr: self.prs[e].dptr() as *const pc_kernels::PrimeConst,
                src_ct_stride: (SRC_LIMBS * n) as u64,
                src_part_stride: 0,
                ct_stride: (nrows * n) as u64,
                part_stride: 0,
                k: npts as i32,
                nparts: 1,
            };
            // SAFETY: npts sources of 4 rows and npts outputs of nrows rows inside their buffers; the table (uploaded
            // above on the same lane) maps output row r to the r-th prime of `prs[e]`; sources and outputs are distinct
            launch_result("small_int", unsafe { (ctx.table.small_int)(&a, s.raw()) })?;
            ntt::transform_rows(ctx, s, Dir::Forward, out, &slot.ntt[e])?;
        }
        slot.ev.record(s)?;
        Ok(())
    }
}

fn shape_err(i: usize) -> Error {
    shape("stage cache", format!("no re-levelling source {i}"))
}

/// `PC_STC_BATCH=<n>` (2..=4; default off): single ciphertexts that enter an StC-first stage together (a matrix product's
/// inputs) and lie back to back run it as batches of up to n: one launch per kernel, a key read or regenerated once for
/// `CtsArgs::kmax` of them. The same words.
fn stc_batch() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_STC_BATCH").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| (2..=4).contains(n)).unwrap_or(1))
}

static STC_BATCHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Single ciphertexts that went through a stage in a batch since the process started (`PC_STC_BATCH`; eager issues and captures).
pub fn stc_batched() -> u64 {
    STC_BATCHED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Ciphertexts of `x[0..]` one launch of a stage takes: 1, or up to `most` singles of one metadata back to back.
fn stage_run<W: DevWord>(lay: crate::Layout, x: &[Ct<'_, W>], most: usize) -> usize {
    let same = |a: &CtMeta, b: &CtMeta| a.level == b.level && a.deg == b.deg;
    let mut n = 1;
    while n < most.min(x.len()) && x[0].k() == 1 && same(&x[0].meta, &x[n].meta) {
        let m: Vec<&Ct<'_, W>> = x[..=n].iter().collect();
        // SAFETY: only whether the members are adjacent; the view is dropped here
        if unsafe { crate::ct::run_view(lay, &m) }.is_none() {
            break;
        }
        n += 1;
    }
    n
}

/// `stage` on every ciphertext of `cts` (the metadata untouched), in the batches `PC_STC_BATCH` allows.
fn run_stage<'a, W: DevWord, M: DevStrategy<W>>(cx: &mut BtsCx<'_, 'a, W, M>, stage: &LtStage<'a, W>, cts: &mut [Ct<'a, W>], source: KskSource) -> Result<()> {
    let (lay, most) = (cx.ctx.lay, stc_batch().min(stage.k_max()));
    let mut i = 0;
    while i < cts.len() {
        let n = stage_run(lay, &cts[i..], most);
        let m: Vec<&Ct<'_, W>> = cts[i..i + n].iter().collect();
        // SAFETY: the members are borrowed mutably by this call and used only through the view until it is dropped
        match if n > 1 { unsafe { crate::ct::run_view(lay, &m) } } else { None } {
            Some(mut v) => {
                stage.run(cx, &mut v.buf, n, source)?;
                STC_BATCHED.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
            }
            None => {
                for x in &mut cts[i..i + n] {
                    let k = x.k();
                    stage.run(cx, &mut x.buf, k, source)?;
                }
            }
        }
        i += n;
    }
    Ok(())
}

/// One LT stage on every batch: pay a pending rescale, check the top, run, metadata through the Shadow.
pub fn run_lt<'a, W: DevWord, M: DevStrategy<W>>(cx: &mut BtsCx<'_, 'a, W, M>, stage: &LtStage<'a, W>, cts: &mut [Ct<'a, W>], source: KskSource) -> Result<()> {
    let ctx = cx.ctx;
    for x in cts.iter_mut() {
        if x.meta.deg == 2 {
            cx.ops.rescale(ctx, cx.ex, cx.sh, std::slice::from_mut(x))?;
        }
        let top = x.top(ctx.shape)?;
        if top != stage.top {
            return Err(shape("LT stage", format!("input top {top}, stage plaintexts at {}", stage.top)));
        }
    }
    run_stage(cx, stage, cts, source)?;
    for x in cts.iter_mut() {
        let pt = PtMeta { level: pc_shadow::meta::level_from_top_limb(ctx.shape, stage.top as u32)?, deg: 1, nf: stage.pt_nf, tag: Default::default() };
        let m = cx.sh.mult_pt(&x.meta, &pt)?.out;
        let (_, od) = stage.out_top_deg(ctx.chain.level_unit);
        x.meta = if od == 1 { cx.sh.rescale(&m)?.out } else { m };
    }
    Ok(())
}

/// One single-prime LT stage of a lean chain's StC-first input on every batch: the plaintexts' scale `pt_nf` is the
/// prime the stage drops times its factor, so the product keeps the input's scale but for that factor. `rescale`: drop
/// the stage's prime now (the last stage leaves it pending at the split, as the composite path leaves its pair).
pub(crate) fn run_lt_thin<'a, W: DevWord, M: DevStrategy<W>>(cx: &mut BtsCx<'_, 'a, W, M>, stage: &LtStage<'a, W>, pt_nf: f64, cts: &mut [Ct<'a, W>], source: KskSource, rescale: bool) -> Result<()> {
    let ctx = cx.ctx;
    for x in cts.iter_mut() {
        let top = x.top(ctx.shape)?;
        if x.meta.deg != 1 || top != stage.top {
            return Err(shape("thin LT stage", format!("input top {top} degree {}, stage plaintexts at {}", x.meta.deg, stage.top)));
        }
    }
    run_stage(cx, stage, cts, source)?;
    for x in cts.iter_mut() {
        let top = stage.top;
        let nf = x.meta.nf * pt_nf;
        x.meta = if rescale {
            cx.ops.rescaler.rescale_one(ctx, &cx.ex.compute, &mut x.buf, top)?;
            CtMeta { level: pc_shadow::meta::level_from_top_limb(ctx.shape, (top - 1) as u32)?, deg: 1, nf: nf / ctx.chain.q[top] as f64, ..x.meta.clone() }
        } else {
            CtMeta { deg: 2, nf, ..x.meta.clone() }
        };
    }
    Ok(())
}

// ── host plan ────────────────────────────────────────────────────────────────────────────────────────────────────

/// The StC-first route's host plan: the dense variants (CtS, EvalMod, raise; the shipped StC for deep inputs and
/// stc_high), the fixed input-side stages, and the re-levelling sources.
pub struct StcFirstPlan {
    pub dense: DensePlan,
    pub sf: StcFirstSetup,
    /// Input limb the StC-first input is dropped to (FIDESlib `stc_first_entry`; n32 mode 2: 7 = level 46).
    pub entry_top: usize,
    /// Primes per StC stage: the level unit, or 1 on a lean chain.
    pub step: usize,
    /// Fixed input-side stages in execution order (mode 2: StC stages 0..n-2; mode 1: all, the last x 2^-deg).
    pub input: Vec<LtHost>,
    /// A lean chain's fixed stages at `StcFirstSetup::own_split` (calls at their own CF); empty otherwise.
    pub input_own: Vec<LtHost>,
    /// Re-levelling sources by StC stage (Some for the mode-2 last stage and every stage stc_high keeps).
    pub sources: Vec<Option<SrcHost>>,
}

impl StcFirstPlan {
    pub fn new(chain: &Chain, setup: &BtsSetup, sf: &StcFirstSetup) -> Result<StcFirstPlan> {
        let dense = DensePlan::new(chain, setup)?;
        let st = ScaleTables::precompute(chain)?;
        let d = chain.level_unit;
        let n = chain.n;
        let f = cts_stc_factors(n, (n / 2) as u32, setup.level_budget, setup.dim1, 1.0, super::stc::scale_dec(&st))?;
        let lay = f.fides_layout();
        let ns = lay.stc.len();
        if ns == 0 {
            return Err(shape("stc_first plan", "no StC stage"));
        }
        let nfixed = match sf.mode {
            StcFirstMode::Folded => ns - 1,
            StcFirstMode::Plain => ns,
        };
        // FIDESlib loader: entry = (2d - 1) + (mode 2 ? n - 1 : n) d; a lean chain: one prime per stage above q0
        let thin = chain.lone_top().is_some();
        if thin && (sf.mode != StcFirstMode::Folded || THIN_SPLIT.len() < nfixed) {
            return Err(shape("stc_first plan", format!("a lean chain runs mode 2 with at most {} fixed stages", THIN_SPLIT.len())));
        }
        let step = if thin { 1 } else { d };
        let entry_top = if thin { (d - 1) + ns } else { (2 * d - 1) + nfixed * d };
        if entry_top >= chain.q.len() {
            return Err(shape("stc_first plan", format!("entry limb {entry_top} above the chain top")));
        }
        let mut sf = sf.clone();
        if thin {
            sf.cf_ref = sf.cf_ref.min(THIN_CF_REF);
        }
        let stages = |split: &[f64]| -> Result<Vec<LtHost>> {
            let mut input = Vec::new();
            for (si, fs) in lay.stc.iter().enumerate().take(nfixed) {
                let top = entry_top - si * step;
                let fac = if si + 1 == ns { (-(dense.deg as f64)).exp2() } else { 1.0 };
                let vals: Vec<Vec<C64>> = fs.pts.iter().map(|v| v.iter().map(|z| z.scale(fac)).collect()).collect();
                // a single-prime stage's plaintexts: the prime it drops times the stage's factor (the scale it keeps)
                let scale = if thin { chain.q[top] as f64 * split[si].exp2() } else { st.sf(top as i32)? };
                let coeffs = diag_coeffs(chain, &vals, scale)?;
                input.push(LtHost { geom: LtGeom::from_fides(fs), top, end: LtEnd::ModDown, nf: scale, width: stage_width(n, &coeffs), coeffs });
            }
            Ok(input)
        };
        let input = stages(&THIN_SPLIT)?;
        let input_own = match sf.own_split {
            Some(split) if thin => stages(&split)?,
            _ => Vec::new(),
        };
        let mut need = vec![false; ns];
        if sf.mode == StcFirstMode::Folded {
            need[ns - 1] = true;
        }
        if let Some(h) = &sf.high {
            for shp in &h.shapes {
                for (s, nd) in need.iter_mut().enumerate() {
                    if shp.skip_mask >> s & 1 == 0 {
                        *nd = true;
                    }
                }
            }
        }
        let sources = lay.stc.iter().zip(&need).map(|(fs, &nd)| if nd { SrcHost::new(chain, LtGeom::from_fides(fs), &fs.pts).map(Some) } else { Ok(None) }).collect::<Result<_>>()?;
        Ok(StcFirstPlan { dense, sf, entry_top, step, input, input_own, sources })
    }

    fn src_geoms(&self) -> Vec<LtGeom> {
        // every StC stage's geometry, by index (absent sources keep their geometry for shape checks)
        let mut v = Vec::new();
        for (i, s) in self.sources.iter().enumerate() {
            v.push(match s {
                Some(h) => h.geom,
                None => self.dense.variants[0].stc.get(i).map(|h| h.geom).unwrap_or(LtGeom { b: 1, g: 1, stride: 0, npts: 0, offset: 0 }),
            });
        }
        v
    }

    /// The mode-2 last-stage cache shape.
    fn last_shape(&self) -> Option<Vec<StageShape>> {
        match self.sf.mode {
            StcFirstMode::Folded => Some(vec![StageShape { src: self.sources.len() - 1, top: self.split_top(), end: LtEnd::ModDown, scaled: true, thin: false }]),
            StcFirstMode::Plain => None,
        }
    }

    /// The input top of the last StC stage, where the split leaves the ciphertexts at degree 2 (2d - 1; the single
    /// prime above q0 on a lean chain).
    pub fn split_top(&self) -> usize {
        self.entry_top - self.input.len() * self.step
    }

    /// Special primes of the input stages' key switches: `BtsSetup::stc_ps`'s prefix of P on a lean chain (1 = P'),
    /// else P.
    pub fn input_kp(&self) -> usize {
        let c = &self.dense.chain;
        match self.dense.setup.stc_ps {
            0 => c.p.len(),
            _ if c.lone_top().is_none() => c.p.len(),
            1 => c.p_sparse,
            k => k.min(c.p_sparse),
        }
    }

    /// The rotation steps of the input stages (fixed and the cached last one: babies, giants, offsets): the P' keys
    /// `stc_ps` needs, at top `entry_top`.
    pub fn input_steps(&self) -> Vec<i64> {
        let nh = (self.dense.chain.n / 2) as i64;
        let mut geoms: Vec<LtGeom> = self.input.iter().chain(&self.input_own).map(|h| h.geom).collect();
        if let Some(shp) = self.last_shape() {
            let g = self.src_geoms();
            geoms.extend(shp.iter().filter_map(|s| g.get(s.src).copied()));
        }
        let mut v = Vec::new();
        for g in geoms {
            v.extend((1..g.b).map(|i| ((i * g.stride) as i64) % nh));
            if g.g > 1 {
                v.push(((g.b * g.stride) as i64) % nh);
            }
            v.push(g.offset.rem_euclid(nh));
        }
        v.retain(|&r| r != 0);
        v.sort();
        v.dedup();
        v
    }

    /// Device bytes (MemPlan sections "bts.dense" and "bts.stc_first") and the work shape.
    pub fn mem<W: DevWord>(&self) -> Result<(MemReq, BtsWorkShape)> {
        let (mut r, ws) = self.dense.mem::<W>()?;
        let lay = Layout::from_chain(&self.dense.chain);
        let primes = self.dense.chain.primes();
        let k_max = self.dense.setup.k_max;
        let kp = self.input_kp();
        let mut b = 0;
        for h in self.input.iter().chain(&self.input_own) {
            b += LtPts::<W>::coeffs_bytes(h.coeffs.len(), h.top + 1 + lay.kp, h.width, lay.n) + LtStage::<W>::plan_bytes_with(&lay, &primes, &h.geom, h.top, h.end, k_max, kp, false)?;
        }
        if kp < lay.kp {
            b += KsPlans::bytes_ps::<W>(&self.dense.chain, k_max, self.entry_top, kp)?;
        }
        for s in self.sources.iter().flatten() {
            b += s.bytes::<W>(lay.n);
        }
        let geoms = self.src_geoms();
        if let Some(shp) = self.last_shape() {
            b += StageCache::<W>::bytes_kp(&lay, &primes, &shp, &geoms, self.sf.cache_slots, k_max, kp)?;
        }
        if let Some(h) = &self.sf.high {
            b += StcHighPlan::<W>::bytes(&lay, &primes, h, &geoms, self.dense.setup.level_budget[1] as usize, self.dense.chain.level_unit, self.dense.chain.lone_top(), k_max)?;
        }
        r.add("bts.stc_first", b);
        // the StC stages' giants (the dense plan counts them on its StC-last stages, which a functional bootstrap
        // does not lay out)
        let g = Layout::from_chain(&self.dense.chain);
        let f = cts_stc_factors(g.n, (g.n / 2) as u32, self.dense.setup.level_budget, self.dense.setup.dim1, 1.0, super::stc::scale_dec(&ScaleTables::precompute(&self.dense.chain)?))?;
        let g_stc = f.fides_layout().stc.iter().map(|fs| LtGeom::from_fides(fs).g).max().unwrap_or(1);
        Ok((r, BtsWorkShape { g_max: ws.g_max.max(g_stc), ..ws }))
    }

    /// Device tables (after `MemPlan::allocate`, before `Arena::freeze`). `keys` must hold every CtS and StC
    /// rotation, conjugation, relinearization and both encapsulation keys.
    pub fn build<'a, W: DevWord, M: DevStrategy<W>>(
        &self,
        arena: &'a Arena,
        dev: &Device,
        s: &Stream<Compute>,
        ctx: &Context<'_, W, M>,
        keys: &dyn BtsKeyRing,
        stage_ptrs: Option<(*const std::ffi::c_void, *const std::ffi::c_void)>,
    ) -> Result<StcFirstRoute<'a, W, M>> {
        let setup = &self.dense.setup;
        let n = ctx.lay.n;
        let k_max = setup.k_max;
        // resident `a` tails of the CtS baby keys (sized in `DensePlan::mem`)
        let tails = KeyTails::new(arena, s, ctx, keys, &self.dense.tail_steps(), setup.lt_regen_digits)?;
        let ring = tails.ring(keys, n)?;
        let lt = |h: &LtHost| -> Result<LtStage<'a, W>> {
            let pts = LtPts::new(arena, s, ctx, h.top, PtSource::Coeffs(&h.coeffs))?;
            let mut st = LtStage::new(arena, s, ctx, h.geom, h.top, h.end, h.nf, pts, &ring, stage_ptrs, k_max)?;
            st.group = setup.lt_group;
            Ok(st)
        };
        // merge_s2d: CtS stage 0 on the raised ciphertext under the sparse secret, its babies `SparseRot` keys with
        // their own tails, its identity the sparse -> dense key
        let sparse = SparseRotRing(keys);
        let tails_s0 = KeyTails::new(arena, s, ctx, &sparse, &self.dense.tail_steps_s0(), setup.lt_regen_digits)?;
        let ring_s0 = tails_s0.ring(&sparse, n)?;
        let lt_s0 = |h: &LtHost| -> Result<LtStage<'a, W>> {
            let pts = LtPts::new(arena, s, ctx, h.top, PtSource::Coeffs(&h.coeffs))?;
            let mut st = LtStage::new_with(arena, s, ctx, h.geom, h.top, h.end, h.nf, pts, &ring_s0, stage_ptrs, k_max, ctx.lay.kp, Some(keys.sparse_to_dense()?))?;
            st.group = setup.lt_group;
            Ok(st)
        };
        let cts_of = |v: &super::dense::VariantHost| -> Result<Vec<LtStage<'a, W>>> {
            v.cts.iter().enumerate().map(|(i, h)| if setup.merge_s2d && i == 0 { lt_s0(h) } else { lt(h) }).collect()
        };
        // stc_ps: the input stages (and the cached last one) over P', their own key-switch plans
        let kp_in = self.input_kp();
        let ps = PsRing(keys);
        let ks_ps = if kp_in < ctx.lay.kp { Some(KsPlans::new_ps(arena, s, ctx, k_max, self.entry_top, kp_in)?) } else { None };
        let lt_in = |h: &LtHost| -> Result<LtStage<'a, W>> {
            if kp_in == ctx.lay.kp {
                return lt(h);
            }
            let pts = LtPts::new(arena, s, ctx, h.top, PtSource::Coeffs(&h.coeffs))?;
            let mut st = LtStage::new_with(arena, s, ctx, h.geom, h.top, h.end, h.nf, pts, &ps, stage_ptrs, k_max, kp_in, None)?;
            st.group = setup.lt_group;
            Ok(st)
        };
        let mut variants = Vec::new();
        for v in &self.dense.variants {
            let em_k = |mode| {
                let mut em = EvalModPlan::new(arena, s, ctx, mode, v.em_in, self.dense.em_of(v).0, self.dense.em_of(v).1, keys.conj()?, keys.relin()?, stage_ptrs, k_max, setup.em_relin)?;
                em.fuse_rescale = setup.em_fuse_rescale;
                // level relinearization keys: only when the key ring carries them
                em.attach_level_keys(arena, s, ctx, keys, stage_ptrs)?;
                Ok::<_, crate::error::Error>(em)
            };
            variants.push(BtsPrecomp {
                slots: (n / 2) as u32,
                raise_drop: v.drop,
                raise: RaisePlan::new(arena, s, ctx, v.raise_top, v.exact, setup.cts0_t)?,
                cts: cts_of(v)?,
                stc: v.stc.iter().map(lt).collect::<Result<_>>()?,
                stc_real0: v.stc_real0.as_ref().map(lt).transpose()?,
                em: em_k(EmMode::Complex)?,
                em_real: if setup.real { Some(em_k(EmMode::Real)?) } else { None },
                cts0_const: v.exact,
                cts0_t: setup.cts0_t,
                boot_k: setup.boot_k,
            });
        }
        let input = self.input.iter().map(lt_in).collect::<Result<Vec<_>>>()?;
        let input_own = self.input_own.iter().map(lt_in).collect::<Result<Vec<_>>>()?;
        let srcs: Vec<Option<RelevelSrc<'a, W>>> = self.sources.iter().map(|o| o.as_ref().map(|h| RelevelSrc::new(arena, s, ctx, h)).transpose()).collect::<Result<_>>()?;
        let geoms = self.src_geoms();
        let last = match self.last_shape() {
            Some(shp) if kp_in < ctx.lay.kp => Some(StageCache::new_kp("stc_first last stage", arena, dev, s, ctx, shp, &geoms, self.sf.cache_slots, &ps, stage_ptrs, k_max, setup.lt_group, kp_in)?),
            Some(shp) => Some(StageCache::new("stc_first last stage", arena, dev, s, ctx, shp, &geoms, self.sf.cache_slots, keys, stage_ptrs, k_max, setup.lt_group)?),
            None => None,
        };
        let high = match &self.sf.high {
            Some(h) => Some(StcHighPlan::new(arena, dev, s, ctx, h, &geoms, setup.level_budget[1] as usize, keys, stage_ptrs, k_max, setup.lt_group)?),
            None => None,
        };
        let (mem, work_shape) = self.mem::<W>()?;
        let mut route = StcFirstRoute::from_parts(
            setup.clone(),
            self.sf.clone(),
            variants,
            self.dense.variants.iter().map(|v| v.out).collect(),
            Some(EncapsKeys::new(arena, s, n, keys.dense_to_sparse()?, keys.sparse_to_dense()?, stage_ptrs)?),
            Some(KeyGroup::new(arena, s, n, &[keys.conj()?], stage_ptrs)?),
            Pow2::new(arena, s, ctx)?,
            self.dense.deg,
            self.entry_top,
            input,
            srcs,
            last,
            (mem, work_shape),
        );
        route.high = high;
        route.input_own = input_own;
        route.step = self.step;
        route.thin = self.dense.chain.lone_top().is_some();
        route.ks_ps = ks_ps;
        Ok(route)
    }
}

// ── the route ────────────────────────────────────────────────────────────────────────────────────────────────────

/// The StC-first dense route's device side.
pub struct StcFirstRoute<'a, W: DevWord, M: DevStrategy<W>> {
    pub setup: BtsSetup,
    pub sf: StcFirstSetup,
    /// Per raise drop: CtS, EvalMod, raise tables; the shipped StC stages (deep inputs, stc_high) when built.
    pub variants: Vec<BtsPrecomp<'a, W>>,
    /// Shipped-order output metadata per variant (deep inputs).
    outs_shipped: Vec<FMeta>,
    encaps: Option<EncapsKeys<'a>>,
    conj: Option<KeyGroup<'a>>,
    pow2: Pow2<'a, W>,
    /// log2(q0 / 2^scale_bits)
    pub deg: u32,
    pub entry_top: usize,
    /// Primes per StC stage (`StcFirstPlan::step`).
    pub step: usize,
    /// The input stages run on a lean chain's single primes (`run_lt_thin`).
    pub thin: bool,
    /// Fixed input-side stages.
    pub input: Vec<LtStage<'a, W>>,
    /// A lean chain's fixed stages for calls at their own CF (`StcFirstSetup::own_split`); empty: `input`.
    pub input_own: Vec<LtStage<'a, W>>,
    /// Re-levelling sources by StC stage.
    pub srcs: Vec<Option<RelevelSrc<'a, W>>>,
    /// Mode-2 last stage cache.
    pub last: Option<StageCache<'a, W>>,
    /// StC outside a bootstrap.
    pub high: Option<StcHighPlan<'a, W>>,
    /// `BtsSetup::stc_ps`: the key-switch plans (P' at every level up to the entry) the input stages run with.
    pub ks_ps: Option<KsPlans<'a>>,
    mem: (MemReq, BtsWorkShape),
    _m: PhantomData<M>,
}

/// What `stc_first_input` did (the PCMM / CCMM read the split's scale and the cache key).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplitInfo {
    /// The input's scale at the entry (after its pending rescale and the drop).
    pub nf_in: f64,
    /// CF the last stage was built at, and the integer put on the input first (2^(cf_stage - cf)).
    pub cf_stage: u32,
    pub pre_factor_log2: u32,
    /// The mode-2 last stage's factor and cache key.
    pub factor: f64,
    pub key: Option<CacheKey>,
}

impl<'a, W: DevWord, M: DevStrategy<W>> StcFirstRoute<'a, W, M> {
    /// Assemble a route from built parts (checks with dumped plaintexts replace `variants[v].cts`; a route without
    /// encapsulation keys can run every stage after the raise).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        setup: BtsSetup,
        sf: StcFirstSetup,
        variants: Vec<BtsPrecomp<'a, W>>,
        outs_shipped: Vec<FMeta>,
        encaps: Option<EncapsKeys<'a>>,
        conj: Option<KeyGroup<'a>>,
        pow2: Pow2<'a, W>,
        deg: u32,
        entry_top: usize,
        input: Vec<LtStage<'a, W>>,
        srcs: Vec<Option<RelevelSrc<'a, W>>>,
        last: Option<StageCache<'a, W>>,
        mem: (MemReq, BtsWorkShape),
    ) -> Self {
        // the stage step of the input stages' tops (entry, entry - step, ...); a single stage leaves it unknown
        let step = match input.as_slice() {
            [a, b, ..] => a.top - b.top,
            _ => entry_top.saturating_sub(input.first().map_or(entry_top, |s| s.top)).max(1),
        };
        StcFirstRoute { setup, sf, variants, outs_shipped, encaps, conj, pow2, deg, entry_top, step, thin: false, input, input_own: Vec::new(), srcs, last, high: None, ks_ps: None, mem, _m: PhantomData }
    }

    /// Entry level (primes dropped): the deepest EFFECTIVE input level that runs StC-first (pc-shadow
    /// `BtsConfig::stc_first_entry`, FAKECAP_STC_ENTRY).
    pub fn entry_level(&self, shape: pc_shadow::ChainShape) -> Result<u32> {
        Ok(pc_shadow::meta::level_from_top_limb(shape, self.entry_top as u32)?)
    }

    /// The split's top limb (degree 2 there): the last StC stage's input top.
    pub fn split_top(&self) -> usize {
        self.entry_top - self.input.len() * self.step
    }

    /// The input stages run on single primes (a lean chain).
    pub fn thin(&self) -> bool {
        self.thin
    }

    /// The deepest level a degree-2 input may sit at and still reach the entry after its pending rescale: the PCMM's
    /// `level_hint` cap (perseus `Pcmm._measure_cap`: total - entry - unit).
    pub fn input_cap(&self, shape: pc_shadow::ChainShape) -> Result<u32> {
        Ok(self.entry_level(shape)? - shape.unit)
    }

    pub fn variant(&self, drop: u32) -> Result<usize> {
        self.variants.iter().position(|v| v.raise_drop == drop).ok_or_else(|| Error::Mem {
            knob: "BtsSetup::raise_drops",
            value: drop as usize,
            msg: format!("no StC-first variant for raise drop {drop} (built: {:?})", self.variants.iter().map(|v| v.raise_drop).collect::<Vec<_>>()),
        })
    }

    /// The call's CF: the route's, else the StC-first default, else the setup's.
    pub fn call_cf(&self, route: &Route) -> u32 {
        route.cf.or(self.sf.cf_default).unwrap_or(self.setup.cf_default)
    }

    /// Whether an input with metadata `m` runs StC-first (effective limb at or above the entry; FIDESlib `btsBegin`).
    pub fn runs_stc_first(&self, shape: pc_shadow::ChainShape, m: &CtMeta) -> bool {
        pc_shadow::meta::top_limb(shape, pc_shadow::meta::effective_level(m.level, m.deg, shape.unit)).is_ok_and(|eff| eff as usize >= self.entry_top)
    }

    /// `btsBegin` on metadata (the PCMM takes its finish state from the INPUT's metadata, under the finish's raise
    /// variant: `Route::raise_drop`).
    pub fn begin_meta(&self, ctx: &Context<'_, W, M>, in_meta: &CtMeta, k: usize, route: &Route, prescaled: bool) -> Result<BtsState> {
        let n = ctx.lay.n;
        match RouteKind::of(route, n) {
            RouteKind::StcFirst | RouteKind::Dense => {}
            o => return Err(shape("stc_first route", format!("route {route:?} is {o:?}, not the dense route"))),
        }
        if k > self.setup.k_max {
            return Err(shape("stc_first route", format!("batch of {k} cts above BtsSetup::k_max {}", self.setup.k_max)));
        }
        let variant = self.variant(route.raise_drop)?;
        let cf = self.call_cf(route);
        if cf < self.setup.cf_window.0 || cf > self.setup.cf_window.1 || cf < self.deg {
            return Err(shape("bootstrap cf", format!("correction factor {cf} outside [{}, {}] (deg {})", self.setup.cf_window.0, self.setup.cf_window.1, self.deg)));
        }
        let shp = ctx.shape;
        let stc_first = route.stc_first && self.runs_stc_first(shp, in_meta);
        let pre = &self.variants[variant];
        let mut correction = cf - self.deg;
        let cor_factor = 1u64 << correction;
        let real = route.real && pre.em_real.is_some() && (stc_first || pre.stc_real0.is_some());
        if route.real && !real {
            return Err(shape("bootstrap real", "real-payload variant not built (BtsSetup::real)"));
        }
        // shipped order: the real payload enters as x + conj x (one more raise correction bit); StC-first: the input
        // StC already put (Re x ; Im x) in the coefficients, EvalMod's real chain alone returns Re x
        if real && !stc_first {
            correction += 1;
        }
        Ok(BtsState {
            route: *route,
            slots: (n / 2) as u32,
            old_slots: in_meta.slots,
            prescaled,
            cf,
            correction,
            cor_factor,
            scalar: 1,
            const_eval_mult: pre.cts0_const,
            baked: pre.cts0_const,
            exact_const: true,
            shifted_flow: false,
            sparse_encaps: true,
            sparse_b: false,
            stc_first,
            stc_folded: self.sf.mode == StcFirstMode::Folded,
            real,
            n_cts: pre.cts.len(),
            n_stc: pre.stc.len(),
            variant,
            raise_drop: route.raise_drop,
            in_meta: in_meta.clone(),
        })
    }

    fn set_meta(cx: &BtsCx<'_, 'a, W, M>, x: &mut Ct<'a, W>, f: FMeta) -> Result<()> {
        let shp = cx.ctx.shape;
        x.meta = CtMeta { level: pc_shadow::meta::level_from_top_limb(shp, f.top as u32)?, deg: f.nl as u8, nf: f.nf, ..x.meta.clone() };
        Ok(())
    }

    /// x := x + conj(x) on every batch (shipped order, real payload).
    fn add_conj(&self, cx: &mut BtsCx<'_, 'a, W, M>, cts: &mut [Ct<'a, W>]) -> Result<()> {
        let conj = self.conj.as_ref().ok_or_else(|| shape("stc_first route", "built without the conjugation key"))?;
        let ctx = cx.ctx;
        let lay = ctx.lay;
        for x in cts.iter_mut() {
            let (k, top) = (x.k(), x.top(ctx.shape)?);
            let ex = &mut *cx.ex;
            ks::modup(ctx, &ex.compute, cx.ks, &mut ex.ks, &mut ex.bconv_work, &x.buf, 0, k, 1, top)?;
            let v = View::of(&x.buf, 0);
            let io = DotIo {
                c1: v.part::<W>(1).base,
                c0: v.base,
                ct_stride: v.ct_stride,
                out: ex.ks.ext.buf.vptr_mut(),
                part_stride: lay.poly_words() as u64,
                out_ct_stride: lay.ct_words() as u64,
                out_rot_stride: 0,
                c0_mode: 1,
            };
            let staged = conj.needs_stage() || !conj.has_a();
            if staged {
                let ndig = cx.ks.ndig(top)?;
                ks::stage_key(ctx, &ex.compute, cx.ks, &mut ex.ks, conj, 0, ndig, true)?;
            }
            let join = ks::dot_for_moddown(ctx, ex, cx.ks, conj, 1, k, top, io, staged)?;
            ks::moddown_to_j(ctx, &ex.compute, cx.ks, &mut ex.ks.ext, &mut ex.ks.conv, v, ks::MdOut::Add, k, top, join)?;
        }
        Ok(())
    }

    /// `btsStcFirstInput`: drop to the entry, the input-side StC stages; the ciphertexts end at the split (mode 2:
    /// limb 2d-1, degree 2; mode 1: limb 3d-1, degree 2). `own_cf`: build the last stage at the call's CF (the PCMM's
    /// refresh) instead of the reference CF.
    pub fn stc_first_input_cf(&self, cx: &mut BtsCx<'_, 'a, W, M>, st: &BtsState, cts: &mut [Ct<'a, W>], own_cf: bool) -> Result<Option<SplitInfo>> {
        if !st.stc_first {
            return Ok(None);
        }
        let ctx = cx.ctx;
        let shp = ctx.shape;
        let entry_level = pc_shadow::meta::level_from_top_limb(shp, self.entry_top as u32)?;
        for x in cts.iter_mut() {
            if x.meta.deg == 2 {
                cx.ops.rescale(ctx, cx.ex, cx.sh, std::slice::from_mut(x))?;
            }
            if x.meta.level > entry_level {
                return Err(shape("stc_first", format!("bootstrap input at level {} is below the StC-first entry level {entry_level}", x.meta.level)));
            }
            x.meta.level = entry_level;
            x.meta.slots = st.slots;
        }
        let nf_in = common_meta(cts)?.nf;
        let mut info = SplitInfo { nf_in, cf_stage: st.cf, pre_factor_log2: 0, factor: 1.0, key: None };
        let src = self.setup.ks_source;
        if st.stc_folded {
            let last = self.last.as_ref().ok_or_else(|| no_stage("stc_first", "stc_first_input (mode-2 last-stage cache not built)"))?;
            let cf_stage = if own_cf { st.cf } else { st.cf.max(self.sf.cf_ref) };
            if cf_stage > st.cf {
                let e = cf_stage - st.cf;
                for x in cts.iter_mut() {
                    self.pow2.mult(ctx, &cx.ex.compute, View::of(&x.buf, 0), x.k(), self.entry_top, e)?;
                }
                info.pre_factor_log2 = e;
            }
            let factor = self.mode2_factor(ctx, st, cf_stage, nf_in, own_cf)?;
            let key = self.cache_key(st, cf_stage, nf_in, own_cf);
            self.with_ps(cx, |cx| {
                if self.thin() {
                    for s in self.fixed_stages(own_cf).0 {
                        run_lt_thin(cx, s, s.pt_nf, cts, src, true)?;
                    }
                } else {
                    for s in &self.input {
                        run_lt(cx, s, cts, src)?;
                    }
                }
                Ok(())
            })?;
            let i = last.get(ctx, &cx.ex.compute, &self.srcs, key, factor)?;
            self.with_ps(cx, |cx| {
                last.with(i, |stages| {
                    for s in stages {
                        if self.thin() {
                            // the cache builds the plaintexts at factor x sf(top): the stage's scale; the prime stays
                            // pending
                            run_lt_thin(cx, s, factor * ctx.scale.sf(s.top as i32)?, cts, src, false)?;
                        } else {
                            run_lt(cx, s, cts, src)?;
                        }
                    }
                    Ok(())
                })
            })?;
            info.cf_stage = cf_stage;
            info.factor = factor;
            info.key = Some(key);
            let want = (pc_shadow::meta::level_from_top_limb(shp, self.split_top() as u32)?, 2u8);
            if let Some(x) = cts.iter().find(|x| (x.meta.level, x.meta.deg) != want) {
                return Err(shape("stc_first", format!("folded last stage left the ciphertext at level {} deg {}", x.meta.level, x.meta.deg)));
            }
        } else {
            self.with_ps(cx, |cx| {
                for s in &self.input {
                    run_lt(cx, s, cts, src)?;
                }
                Ok(())
            })?;
        }
        Ok(Some(info))
    }

    /// Run `f` with the input stages' key-switch plans (`ks_ps` when built, else the caller's).
    fn with_ps<R>(&self, cx: &mut BtsCx<'_, 'a, W, M>, f: impl FnOnce(&mut BtsCx<'_, 'a, W, M>) -> Result<R>) -> Result<R> {
        match &self.ks_ps {
            Some(p) => {
                let mut c2 = BtsCx { ctx: cx.ctx, ex: &mut *cx.ex, sh: cx.sh, ks: p, ops: &mut *cx.ops, work: &mut *cx.work };
                f(&mut c2)
            }
            None => f(cx),
        }
    }

    /// Warm the mode-2 last stage for a call (before a CUDA graph capture, or a PCMM's first use): the entry for the
    /// state and an input scale `nf_in` at the entry.
    pub fn warm(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, st: &BtsState, nf_in: f64, own_cf: bool) -> Result<CacheKey> {
        let last = self.last.as_ref().ok_or_else(|| no_stage("stc_first", "warm (mode-2 cache not built)"))?;
        let cf_stage = if own_cf { st.cf } else { st.cf.max(self.sf.cf_ref) };
        let factor = self.mode2_factor(ctx, st, cf_stage, nf_in, own_cf)?;
        let key = self.cache_key(st, cf_stage, nf_in, own_cf);
        last.get(ctx, s, &self.srcs, key, factor)?;
        Ok(key)
    }

    /// The mode-2 last stage's factor for a call: the raise adjust to the variant's top times its `fdrop` =
    /// sf(chain top) / sf(raise top) (the StC plaintexts' decoding constant is q0 / sf(chain top), as the shipped order's
    /// last StC stage compensates in `DensePlan`): 1 at drops 0 and 1, a 4-8 % output gain error at drops 2-5 without
    /// it. The product no longer depends on the variant, so a PCMM split serves a finish under any drop.
    fn mode2_factor(&self, ctx: &Context<'_, W, M>, st: &BtsState, cf_stage: u32, nf_in: f64, own_cf: bool) -> Result<f64> {
        let d = ctx.chain.level_unit;
        let target_sf = ctx.scale.sf(self.variants[st.variant].raise.top as i32)?;
        let fdrop = ctx.scale.sf((ctx.lay.nq - 1) as i32)? / target_sf;
        if self.thin() {
            // single-prime stages keep the scale but for their factors: the last stage's plaintexts (scale q_top x F,
            // its prime dropped by the raise's rescale) end the input at 2^-cf_stage target fdrop; the cache scales
            // by factor x sf(top)
            let top = self.split_top();
            let fixed = self.fixed_stages(own_cf).1;
            let f = (-(cf_stage as f64)).exp2() * target_sf * fdrop / (nf_in * fixed);
            return Ok(f * ctx.chain.q[top] as f64 / ctx.scale.sf(top as i32)?);
        }
        Ok(stc_first_mode2_factor(cf_stage as i32, target_sf, ctx.scale.sf((d - 1) as i32)?, ctx.scale.sf(self.entry_top as i32)?, nf_in) * fdrop)
    }

    /// The fixed stages a call runs and the product of their factors: a lean chain's calls at their own CF take
    /// `input_own` when it is built, every other call `input`.
    fn fixed_stages(&self, own_cf: bool) -> (&[LtStage<'a, W>], f64) {
        let (stages, split) = match self.sf.own_split {
            Some(split) if own_cf && self.thin() && !self.input_own.is_empty() => (&self.input_own, split),
            _ => (&self.input, THIN_SPLIT),
        };
        (stages, split[..stages.len()].iter().sum::<f64>().exp2())
    }

    /// The last-stage cache key of a call: the variant (marked when the call ran `input_own`, whose factor differs),
    /// the CF the stage is built at and the input scale.
    fn cache_key(&self, st: &BtsState, cf_stage: u32, nf_in: f64, own_cf: bool) -> CacheKey {
        let own = own_cf && self.thin() && !self.input_own.is_empty();
        CacheKey([st.variant as i64 + if own { 1 << 32 } else { 0 }, cf_stage as i64, cache_nf(nf_in)])
    }

    /// A state for the same input under another raise variant (the PCMM finish: input state at the route's drop, the
    /// finish under the site's).
    pub fn state_for_drop(&self, st: &BtsState, raise_drop: u32) -> Result<BtsState> {
        let v = self.variant(raise_drop)?;
        let pre = &self.variants[v];
        let mut o = st.clone();
        o.variant = v;
        o.raise_drop = raise_drop;
        o.route.raise_drop = raise_drop;
        o.const_eval_mult = pre.cts0_const;
        o.baked = pre.cts0_const;
        o.n_cts = pre.cts.len();
        o.n_stc = pre.stc.len();
        Ok(o)
    }

    /// The landing of a refresh (raw output metadata).
    fn landing_meta(&self, chain: pc_shadow::ChainShape, meta: &CtMeta, route: &Route) -> Result<CtMeta> {
        let v = self.variant(route.raise_drop)?;
        let pre = &self.variants[v];
        let f = if route.stc_first && self.runs_stc_first(chain, meta) {
            if route.real {
                pre.em_real.as_ref().ok_or_else(|| shape("bootstrap real", "real-payload variant not built"))?.out_meta
            } else {
                pre.em.out_meta
            }
        } else {
            *self.outs_shipped.get(v).ok_or_else(|| no_stage("stc_first", "shipped-order landing"))?
        };
        Ok(CtMeta { level: pc_shadow::meta::level_from_top_limb(chain, f.top as u32)?, deg: f.nl as u8, nf: f.nf, ..meta.clone() })
    }

    fn once(&self, cx: &mut BtsCx<'_, 'a, W, M>, cts: &mut [Ct<'a, W>], route: &Route) -> Result<()> {
        super::run_staged(self, cx, cts, route, false).map(|_| ())
    }

    /// Whether refreshes of `mx` on `rx` and of `my` on `ry` can run as one pair (`run_pair`): both real dense
    /// StC-first refreshes of one raise variant, no iterations, mode 2, one level and degree and scales of one cache
    /// key (`nf_key`: the cached last stage carries the factor of whichever refresh of that key filled it, and each
    /// member's coefficients pass through it as in the member's own single, so the pair adds no scale error over the
    /// singles at a given cache state),
    /// inputs at or above the entry (deeper ones take the shipped order), CFs in the window and below cf_ref (each
    /// member is pre-scaled by 2^(cf_ref - 1 - cf); above cf_ref up to `pair_cf_max`, the last stage at the larger CF
    /// + 1, `pair_stage_cf`). Err names the first condition that fails.
    pub fn pair_check(&self, chain: pc_shadow::ChainShape, mx: &CtMeta, my: &CtMeta, rx: &Route, ry: &Route) -> Result<()> {
        let n = 2 * self.variants.first().map_or(0, |v| v.slots as usize);
        let bad = |what: String| Err(shape("bts pair", what));
        for r in [rx, ry] {
            if RouteKind::of(r, n) != RouteKind::StcFirst || !r.real || r.iterations > 1 {
                return bad(format!("route {r:?}: a pair takes real dense StC-first refreshes without iterations"));
            }
            let cf = self.call_cf(r);
            if cf < self.setup.cf_window.0 || cf < self.deg || cf > self.pair_cf_max() {
                return bad(format!("CF {cf} outside [{}, {}] (deg {})", self.setup.cf_window.0.max(self.deg), self.pair_cf_max(), self.deg));
            }
        }
        if rx.raise_drop != ry.raise_drop {
            return bad(format!("raise drops {} and {}", rx.raise_drop, ry.raise_drop));
        }
        self.variant(rx.raise_drop)?;
        if self.sf.mode != StcFirstMode::Folded || self.last.is_none() {
            return bad("the pair runs the mode-2 last stage (FIDESLIB_BTS_STC_FIRST 2)".into());
        }
        if self.sf.own_cf {
            return bad("the pair's last stage is cached at cf_ref, not at each call's CF (StcFirstSetup::own_cf)".into());
        }
        if mx.level != my.level || mx.deg != my.deg || nf_key(mx.nf) != nf_key(my.nf) {
            return bad(format!("inputs at level {} deg {} nf 2^{:.6} and level {} deg {} nf 2^{:.6}", mx.level, mx.deg, mx.nf.log2(), my.level, my.deg, my.nf.log2()));
        }
        if !self.runs_stc_first(chain, mx) {
            return bad(format!("input at level {} deg {} is past the StC-first entry level {}", mx.level, mx.deg, self.entry_level(chain)?));
        }
        Ok(())
    }

    /// `pair_check` across input levels and raise drops (config `bts.pair_loose`): the routes and the stage as there;
    /// after their pending rescales (`sh`) the inputs sit at one level and scale key, or a whole number of levels
    /// apart (`align` brings the shallower to the deeper's level and scale); the pair runs the smaller raise drop and
    /// a member of a larger one lands where its single does (`land`: a rescale, a drop and one scalar product).
    pub fn pair_check_loose(&self, sh: &Shadow, mx: &CtMeta, my: &CtMeta, rx: &Route, ry: &Route) -> Result<()> {
        let (chain, unit) = (sh.cfg.chain, sh.cfg.chain.unit);
        let bad = |what: String| Err(shape("bts pair", what));
        // the strict check at one drop and the first input for both: the routes, the stage, the entry
        self.pair_check(chain, mx, mx, rx, &Route { raise_drop: rx.raise_drop, ..*ry })?;
        self.variant(ry.raise_drop)?;
        for m in [mx, my] {
            if !self.runs_stc_first(chain, m) {
                return bad(format!("input at level {} deg {} is past the StC-first entry level {}", m.level, m.deg, self.entry_level(chain)?));
            }
        }
        let flat = |m: &CtMeta| if m.deg == 2 { sh.rescale(m).map(|r| r.out) } else { Ok(*m) };
        let (a, b) = (flat(mx)?, flat(my)?);
        if a.level == b.level {
            if nf_key(a.nf) != nf_key(b.nf) {
                return bad(format!("inputs at level {} of scales 2^{:.6} and 2^{:.6}", a.level, a.nf.log2(), b.nf.log2()));
            }
        } else if (a.level.max(b.level) - a.level.min(b.level)) % unit != 0 {
            return bad(format!("inputs at levels {} and {} (unit {unit})", a.level, b.level));
        }
        if rx.raise_drop != ry.raise_drop {
            let (m, r) = if rx.raise_drop > ry.raise_drop { (mx, rx) } else { (my, ry) };
            let lp = self.landing_meta(chain, m, &Route { raise_drop: rx.raise_drop.min(ry.raise_drop), ..*r })?;
            let l = self.landing_meta(chain, m, r)?;
            if lp.deg != 2 || l.deg != 2 || l.level < lp.level + unit {
                return bad(format!("landing level {} deg {} from the pair's level {} deg {}", l.level, l.deg, lp.level, lp.deg));
            }
        }
        Ok(())
    }

    /// A loose pair's entry: of two degree-1 inputs a whole number of levels apart, the shallower dropped to one level
    /// above the deeper, then one scalar product and rescale land it at the deeper's level and scale (the raise's
    /// adjust: the scalar carries the scale ratio).
    fn align(&self, cx: &mut BtsCx<'_, 'a, W, M>, x: &mut Ct<'a, W>, y: &mut Ct<'a, W>) -> Result<()> {
        let ctx = cx.ctx;
        let unit = ctx.shape.unit;
        let (deep, low) = if x.meta.level > y.meta.level { (x, y) } else { (y, x) };
        let target = deep.meta;
        if low.meta.deg != 1 || deep.meta.deg != 1 || low.meta.level + unit > target.level {
            return Err(shape("bts pair", format!("align level {} deg {} to level {} deg {}", low.meta.level, low.meta.deg, target.level, target.deg)));
        }
        low.meta.level = target.level - unit;
        let top_in = low.top(ctx.shape)?;
        let a = raise::adjust_factor(ctx, target.nf, low.meta.nf, top_in, 0)?;
        cx.ops.mult_scalar_inplace(ctx, cx.ex, cx.sh, std::slice::from_mut(low), &[Complex::new(a, 0.0)])?;
        cx.ops.rescale(ctx, cx.ex, cx.sh, std::slice::from_mut(low))?;
        if low.meta.level != target.level || low.meta.deg != 1 {
            return Err(shape("bts pair", format!("aligned to level {} deg {}, not {}", low.meta.level, low.meta.deg, target.level)));
        }
        low.meta.nf = target.nf;
        Ok(())
    }

    /// A loose pair's member of the larger raise drop: from the pair's landing (degree 2) to its own `l` (a whole
    /// number of levels deeper, degree 2): the pending rescale, the drop, one scalar product whose constant carries
    /// the scale ratio.
    fn land(&self, cx: &mut BtsCx<'_, 'a, W, M>, c: &mut Ct<'a, W>, l: &CtMeta) -> Result<()> {
        let ctx = cx.ctx;
        cx.ops.rescale(ctx, cx.ex, cx.sh, std::slice::from_mut(c))?;
        if c.meta.level > l.level || c.meta.deg != 1 || l.deg != 2 {
            return Err(shape("bts pair", format!("land level {} deg {} at level {} deg {}", c.meta.level, c.meta.deg, l.level, l.deg)));
        }
        c.meta.level = l.level;
        let one = cx.sh.mult_scalar(&c.meta, 1.0)?.out;
        cx.ops.mult_scalar_inplace(ctx, cx.ex, cx.sh, std::slice::from_mut(c), &[Complex::new(l.nf / one.nf, 0.0)])?;
        if c.meta.level != l.level || c.meta.deg != l.deg {
            return Err(shape("bts pair", format!("landed at level {} deg {}, not {} deg {}", c.meta.level, c.meta.deg, l.level, l.deg)));
        }
        c.meta = *l;
        Ok(())
    }

    /// The largest member CF a pair takes (`StcFirstSetup::pair_cf_max`, at most one below the CF window's top).
    pub fn pair_cf_max(&self) -> u32 {
        self.sf.pair_cf_max.unwrap_or(self.sf.cf_ref - 1).min(self.setup.cf_window.1 - 1)
    }

    /// The CF of a pair's last stage: cf_ref, or above it the larger member's CF + 1.
    pub fn pair_stage_cf(&self, rx: &Route, ry: &Route) -> u32 {
        self.sf.cf_ref.max(self.call_cf(rx).max(self.call_cf(ry)) + 1)
    }

    /// Two real refreshes as one complex refresh (`BtsRoute::run_pair`). Each member goes to the entry as alone
    /// (pending rescale, drop), is multiplied by 2^(c - 1 - cf) (exact; c = `pair_stage_cf`, cf_ref unless a member's
    /// CF reaches it) and becomes x + conj x = 2 Re x (what a
    /// single's real EvalMod chain reads, whatever the imaginary lane holds); z = x + i y runs the input stages and the
    /// last stage cached at cf_ref (the entry a single of that input asks for), the raise, the CtS and the complex
    /// EvalMod, whose Re chain is x's output and Im chain y's (no recombination); each is multiplied by its 2^cf. Per
    /// member: the single's arithmetic, plus the entry conjugation's key-switch noise.
    fn pair(&self, cx: &mut BtsCx<'_, 'a, W, M>, x: &mut Ct<'a, W>, y: &mut Ct<'a, W>, rx: &Route, ry: &Route) -> Result<()> {
        let ctx = cx.ctx;
        let shp = ctx.shape;
        let k = x.k();
        if y.k() != k {
            return Err(shape("bts pair", format!("members of {k} and {} ciphertexts", y.k())));
        }
        // loose (bts.pair_loose): inputs at two levels or refreshes of two raise drops
        let loose = self.pair_check(shp, &x.meta, &y.meta, rx, ry).is_err();
        if loose {
            self.pair_check_loose(cx.sh, &x.meta, &y.meta, rx, ry)?;
        }
        let (lx, ly) = (self.landing_meta(shp, &x.meta, rx)?, self.landing_meta(shp, &y.meta, ry)?);
        let drop = rx.raise_drop.min(ry.raise_drop);
        let cf_stage = self.pair_stage_cf(rx, ry);
        let mut st = self.begin_meta(ctx, &x.meta, k, &Route { cf: Some(cf_stage), real: false, raise_drop: drop, ..*rx }, false)?;
        let entry_level = self.entry_level(shp)?;
        if loose {
            for c in [&mut *x, &mut *y] {
                if c.meta.deg == 2 {
                    cx.ops.rescale(ctx, cx.ex, cx.sh, std::slice::from_mut(c))?;
                }
            }
            if x.meta.level != y.meta.level {
                self.align(cx, x, y)?;
            }
        }
        for (c, r) in [(&mut *x, rx), (&mut *y, ry)] {
            if c.meta.deg == 2 {
                cx.ops.rescale(ctx, cx.ex, cx.sh, std::slice::from_mut(c))?;
            }
            if c.meta.level > entry_level {
                return Err(shape("bts pair", format!("input at level {} is below the StC-first entry level {entry_level}", c.meta.level)));
            }
            c.meta.level = entry_level;
            self.pow2.mult(ctx, &cx.ex.compute, View::of(&c.buf, 0), k, self.entry_top, cf_stage - 1 - self.call_cf(r))?;
            self.add_conj(cx, std::slice::from_mut(c))?;
        }
        cx.ops.mult_i_inplace(ctx, cx.ex, cx.sh, std::slice::from_mut(y))?;
        // z = x + i y at x's scale (no scale adjust: the scales share one cache key)
        ks::ew(ctx, &cx.ex.compute, ks::Ew::Add, View::of(&x.buf, 0), View::of(&x.buf, 0), Some(View::of(&y.buf, 0)), ctx.lay.rs_q(self.entry_top), k, 2)?;
        let xs = std::slice::from_mut(x);
        let info = self.stc_first_input_cf(cx, &st, xs, false)?;
        if info.is_none_or(|i| i.pre_factor_log2 != 0) {
            return Err(shape("bts pair", format!("the pair's input stage ran {info:?}, not the last stage at CF {cf_stage}")));
        }
        self.mod_raise(cx, &mut st, xs)?;
        for i in 0..st.n_cts {
            self.cts_stage(cx, &st, xs, i)?;
        }
        let em = &self.variants[st.variant].em;
        let f = FMeta { top: pc_shadow::meta::top_limb(shp, x.meta.level)? as i32, nl: x.meta.deg as i32, nf: x.meta.nf };
        if f.top != em.in_meta.top || f.nl != em.in_meta.nl || f.nf.to_bits() != em.in_meta.nf.to_bits() {
            return Err(shape("eval_mod", format!("input {f:?}, the program was built for {:?}", em.in_meta)));
        }
        em.run_split(cx, &mut x.buf, &mut y.buf, k)?;
        let out = em.out_meta;
        for (c, r, l) in [(&mut *x, rx, lx), (&mut *y, ry, ly)] {
            self.pow2.mult(ctx, &cx.ex.compute, View::of(&c.buf, 0), k, out.top as usize, self.call_cf(r))?;
            if loose && r.raise_drop > drop {
                c.meta = CtMeta { level: pc_shadow::meta::level_from_top_limb(shp, out.top as u32)?, deg: out.nl as u8, nf: out.nf, ..c.meta };
                self.land(cx, c, &l)?;
                continue;
            }
            if l.level != pc_shadow::meta::level_from_top_limb(shp, out.top as u32)? || l.deg as i32 != out.nl || l.nf.to_bits() != out.nf.to_bits() {
                return Err(shape("bts pair", format!("EvalMod left {out:?}, the member's landing is level {} deg {} nf 2^{:.6}", l.level, l.deg, l.nf.log2())));
            }
            c.meta = l;
        }
        Ok(())
    }
}

impl<'a, W: DevWord, M: DevStrategy<W>> Staged<'a, W, M> for StcFirstRoute<'a, W, M> {
    fn begin(&self, cx: &BtsCx<'_, 'a, W, M>, cts: &[Ct<'a, W>], route: &Route, prescaled: bool) -> Result<BtsState> {
        let m = common_meta(cts)?;
        let k = cts.iter().map(|x| x.k()).max().unwrap_or(0);
        self.begin_meta(cx.ctx, &m, k, route, prescaled)
    }
    fn stc_first_input(&self, cx: &mut BtsCx<'_, 'a, W, M>, st: &BtsState, cts: &mut [Ct<'a, W>]) -> Result<()> {
        self.stc_first_input_cf(cx, st, cts, self.sf.own_cf).map(|_| ())
    }
    fn mod_raise(&self, cx: &mut BtsCx<'_, 'a, W, M>, st: &mut BtsState, cts: &mut [Ct<'a, W>]) -> Result<()> {
        if st.real && !st.stc_first {
            self.add_conj(cx, cts)?;
        }
        let pre = &self.variants[st.variant];
        let prescaled = st.prescaled || (st.stc_first && st.stc_folded);
        let encaps = self.encaps.as_ref().ok_or_else(|| no_stage("stc_first", "mod_raise (built without encapsulation keys)"))?;
        // merge_s2d: CtS stage 0 switches the raised ciphertexts out of the sparse secret
        let stop = if self.setup.merge_s2d { raise::RaiseStop::Scaled } else { raise::RaiseStop::Done };
        raise::raise_to(cx, &pre.raise, Some(encaps), self.setup.ks_source, cts, if prescaled { None } else { Some(st.correction) }, stop)?;
        st.shifted_flow = true;
        Ok(())
    }
    fn fold(&self, _cx: &mut BtsCx<'_, 'a, W, M>, _st: &BtsState, _cts: &mut [Ct<'a, W>]) -> Result<()> {
        Ok(())
    }
    fn cts_stage(&self, cx: &mut BtsCx<'_, 'a, W, M>, st: &BtsState, cts: &mut [Ct<'a, W>], k: usize) -> Result<()> {
        let stage = self.variants[st.variant].cts.get(k).ok_or_else(|| no_stage("stc_first", &format!("cts_stage({k})")))?;
        run_lt(cx, stage, cts, self.setup.ks_source)
    }
    fn eval_mod(&self, cx: &mut BtsCx<'_, 'a, W, M>, st: &BtsState, cts: &mut [Ct<'a, W>]) -> Result<()> {
        let pre = &self.variants[st.variant];
        let em = if st.real { pre.em_real.as_ref().ok_or_else(|| no_stage("stc_first", "eval_mod (real)"))? } else { &pre.em };
        let ctx = cx.ctx;
        for x in cts.iter_mut() {
            let f = FMeta { top: pc_shadow::meta::top_limb(ctx.shape, x.meta.level)? as i32, nl: x.meta.deg as i32, nf: x.meta.nf };
            if f.top != em.in_meta.top || f.nl != em.in_meta.nl || f.nf.to_bits() != em.in_meta.nf.to_bits() {
                return Err(shape("eval_mod", format!("input {f:?}, the program was built for {:?}", em.in_meta)));
            }
            let k = x.k();
            em.run(cx, &mut x.buf, k)?;
            Self::set_meta(cx, x, em.out_meta)?;
            if x.meta.deg == 2 && !st.stc_first {
                cx.ops.rescale(ctx, cx.ex, cx.sh, std::slice::from_mut(x))?;
            }
        }
        Ok(())
    }
    fn stc_first_output(&self, cx: &mut BtsCx<'_, 'a, W, M>, st: &BtsState, cts: &mut [Ct<'a, W>]) -> Result<()> {
        if !st.stc_first {
            return Err(no_stage("stc_first", "stc_first_output (the call runs the shipped order)"));
        }
        let ctx = cx.ctx;
        let e = pow2_exp(st.cor_factor << self.deg)?;
        for x in cts.iter_mut() {
            let (k, top) = (x.k(), x.top(ctx.shape)?);
            self.pow2.mult(ctx, &cx.ex.compute, View::of(&x.buf, 0), k, top, e)?;
            x.meta.slots = st.old_slots;
        }
        Ok(())
    }
    fn stc_enter(&self, cx: &mut BtsCx<'_, 'a, W, M>, st: &BtsState, cts: &mut [Ct<'a, W>]) -> Result<()> {
        let pre = &self.variants[st.variant];
        let stc_top = pre.stc.first().map(|s| s.top).ok_or_else(|| no_stage("stc_first", "stc_enter (shipped StC not built)"))?;
        let ctx = cx.ctx;
        for x in cts.iter_mut() {
            if x.top(ctx.shape)? > stc_top {
                if x.meta.deg == 2 {
                    cx.ops.rescale(ctx, cx.ex, cx.sh, std::slice::from_mut(x))?;
                }
                if x.top(ctx.shape)? > stc_top {
                    x.meta.level = pc_shadow::meta::level_from_top_limb(ctx.shape, stc_top as u32)?;
                }
            }
        }
        Ok(())
    }
    fn stc_stage(&self, cx: &mut BtsCx<'_, 'a, W, M>, st: &BtsState, cts: &mut [Ct<'a, W>], k: usize) -> Result<()> {
        let pre = &self.variants[st.variant];
        let stage = if k == 0 && st.real { pre.stc_real0.as_ref() } else { pre.stc.get(k) };
        let stage = stage.ok_or_else(|| no_stage("stc_first", &format!("stc_stage({k})")))?;
        run_lt(cx, stage, cts, self.setup.ks_source)
    }
    fn finish(&self, cx: &mut BtsCx<'_, 'a, W, M>, st: &BtsState, cts: &mut [Ct<'a, W>]) -> Result<()> {
        if st.real {
            self.add_conj(cx, cts)?;
        }
        let ctx = cx.ctx;
        let e = pow2_exp(st.cor_factor)?;
        for x in cts.iter_mut() {
            let (k, top) = (x.k(), x.top(ctx.shape)?);
            self.pow2.mult(ctx, &cx.ex.compute, View::of(&x.buf, 0), k, top, e)?;
            x.meta.slots = st.old_slots;
        }
        Ok(())
    }
    fn stc_high(&self, cx: &mut BtsCx<'_, 'a, W, M>, cts: &mut [Ct<'a, W>], spec: &StcHigh) -> Result<()> {
        let high = self.high.as_ref().ok_or_else(|| no_stage("stc_first", "stc_high (StcFirstSetup::high not configured)"))?;
        high.run(cx, &self.srcs, cts, spec, self.setup.ks_source)
    }
}

impl<'a, W: DevWord, M: DevStrategy<W>> BtsRoute<'a, W, M> for StcFirstRoute<'a, W, M> {
    fn kind(&self) -> RouteKind {
        RouteKind::StcFirst
    }
    fn landing(&self, sh: &Shadow, meta: &CtMeta, route: &Route) -> Result<CtMeta> {
        self.landing_meta(sh.cfg.chain, meta, route)
    }
    fn run_pair(&self, cx: &mut BtsCx<'_, 'a, W, M>, x: &mut Ct<'a, W>, y: &mut Ct<'a, W>, rx: &Route, ry: &Route) -> Result<()> {
        self.pair(cx, x, y, rx, ry)
    }
    fn pair_ok(&self, sh: &Shadow, mx: &CtMeta, my: &CtMeta, rx: &Route, ry: &Route) -> bool {
        self.pair_check(sh.cfg.chain, mx, my, rx, ry).is_ok() || self.pair_check_loose(sh, mx, my, rx, ry).is_ok()
    }
    fn run(&self, cx: &mut BtsCx<'_, 'a, W, M>, cts: &mut [Ct<'a, W>], route: &Route) -> Result<()> {
        if route.iterations <= 1 {
            return self.once(cx, cts, route);
        }
        // y = bts(x); repeat: y += bts((x - y) 2^p) 2^-p   (perseus eval_bootstrap_iter, BTS_PRECISION p)
        let p = super::dense::ITER_PRECISION as f64;
        let ctx = cx.ctx;
        for x in cts.iter_mut() {
            let k = x.k();
            if cx.work.spare.len() < 2 {
                return Err(shape("bootstrap iterations", "bts.work needs 2 spare buffers (BtsWorkShape::spare)"));
            }
            let mut sa = cx.work.spare.pop().ok_or_else(|| shape("bts", "spare"))?;
            let mut sb = cx.work.spare.pop().ok_or_else(|| shape("bts", "spare"))?;
            let (ka, kb) = (sa.k, sb.k);
            sa.k = k;
            sb.k = k;
            let top_in = x.top(ctx.shape)?;
            let orig = Ct::new(x.meta.clone(), sa);
            ks::ew(ctx, &cx.ex.compute, ks::Ew::Copy, View::of(&orig.buf, 0), View::of(&x.buf, 0), None, ctx.lay.rs_q(top_in), k, 2)?;
            let mut e = Ct::new(x.meta.clone(), sb);
            let r = (|| -> Result<()> {
                self.once(cx, std::slice::from_mut(x), route)?;
                for _ in 1..route.iterations {
                    cx.ops.sub(ctx, cx.ex, cx.sh, std::slice::from_mut(&mut e), &[&orig], &[&*x])?;
                    cx.ops.mult_scalar_inplace(ctx, cx.ex, cx.sh, std::slice::from_mut(&mut e), &[Complex::new(p.exp2(), 0.0)])?;
                    self.once(cx, std::slice::from_mut(&mut e), route)?;
                    cx.ops.mult_scalar_inplace(ctx, cx.ex, cx.sh, std::slice::from_mut(&mut e), &[Complex::new((-p).exp2(), 0.0)])?;
                    cx.ops.add_inplace(ctx, cx.ex, cx.sh, std::slice::from_mut(x), &[&e])?;
                }
                Ok(())
            })();
            let (mut sa, mut sb): (CtBuf<'a, Compute, W>, CtBuf<'a, Compute, W>) = (orig.buf, e.buf);
            sa.k = ka;
            sb.k = kb;
            cx.work.spare.push(sb);
            cx.work.spare.push(sa);
            r?;
        }
        Ok(())
    }
    fn staged(&self) -> Option<&dyn Staged<'a, W, M>> {
        Some(self)
    }
    fn mem(&self) -> (MemReq, BtsWorkShape) {
        self.mem.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pc_core::params::ChainSpec;

    /// The n32 host plan: FIDESlib's loader entry (2d-1) + (n-1) d = 7 in mode 2 (9 in mode 1), the fixed stages at
    /// 7, 5 (mode 1: 9, 7, 5, the last x 2^-deg), the mode-2 last stage re-levelled to limb 3 from its source only.
    #[test]
    fn n32_plan_levels() {
        let chain = Chain::generate(&ChainSpec::n32()).unwrap();
        let mut setup = BtsSetup::n32_shipped();
        setup.real = false;
        let p = StcFirstPlan::new(&chain, &setup, &StcFirstSetup::n32_shipped()).unwrap();
        assert_eq!(p.entry_top, 7);
        assert_eq!(p.input.iter().map(|h| h.top).collect::<Vec<_>>(), vec![7, 5]);
        assert!(p.input.iter().all(|h| h.end == LtEnd::ModDown));
        assert_eq!(p.sources.iter().map(|s| s.is_some()).collect::<Vec<_>>(), vec![false, false, true]);
        assert_eq!(p.last_shape().unwrap(), vec![StageShape { src: 2, top: 3, end: LtEnd::ModDown, scaled: true, thin: false }]);
        let st = ScaleTables::precompute(&chain).unwrap();
        for h in &p.input {
            assert_eq!(h.nf.to_bits(), st.sf(h.top as i32).unwrap().to_bits());
        }
        let mut sf = StcFirstSetup::n32_shipped();
        sf.mode = StcFirstMode::Plain;
        let p1 = StcFirstPlan::new(&chain, &setup, &sf).unwrap();
        assert_eq!(p1.entry_top, 9);
        assert_eq!(p1.input.iter().map(|h| h.top).collect::<Vec<_>>(), vec![9, 7, 5]);
        assert!(p1.last_shape().is_none() && p1.sources.iter().all(|s| s.is_none()));
        // the entry level is pc-shadow's (FAKECAP_STC_ENTRY)
        assert_eq!(Some(53 - p.entry_top as u32), pc_shadow::BtsConfig::n32_shipped().stc_first_entry);
    }

    /// A lean chain's PCMM inputs get their own fixed stages (`own_split`, THIN_SPLIT_PCMM): the same single-prime
    /// stage tops as every other call's, each stage's plaintexts at its prime times 2^own_split (THIN_SPLIT's
    /// elsewhere); a composite chain builds none.
    #[test]
    fn own_split_stages() {
        let chain = Chain::generate(&ChainSpec::n32a4()).unwrap();
        let mut setup = BtsSetup::n32_shipped();
        setup.real = false;
        let mut sf = StcFirstSetup::n32_shipped();
        sf.own_split = Some(THIN_SPLIT_PCMM);
        let p = StcFirstPlan::new(&chain, &setup, &sf).unwrap();
        assert_eq!(p.step, 1);
        assert_eq!(p.input.len(), THIN_SPLIT.len());
        assert_eq!(p.input.iter().map(|h| h.top).collect::<Vec<_>>(), p.input_own.iter().map(|h| h.top).collect::<Vec<_>>());
        for (si, (a, b)) in p.input.iter().zip(&p.input_own).enumerate() {
            assert_eq!(a.nf.to_bits(), (chain.q[a.top] as f64 * THIN_SPLIT[si].exp2()).to_bits());
            assert_eq!(b.nf.to_bits(), (chain.q[b.top] as f64 * THIN_SPLIT_PCMM[si].exp2()).to_bits());
        }
        assert!(StcFirstPlan::new(&chain, &setup, &StcFirstSetup::n32_shipped()).unwrap().input_own.is_empty());
        let n32 = Chain::generate(&ChainSpec::n32()).unwrap();
        assert!(StcFirstPlan::new(&n32, &setup, &sf).unwrap().input_own.is_empty());
    }
}

// ── functional bootstrapping on the route ───────────────────────────────────────────────────────────────────────

/// The chains a functional bootstrap is validated on: composite degree 2, 32-bit words and no reduced special-prime
/// tiers (`ChainSpec::low_p`): n32, n32a4 and the alternating single / pair user region of n32sp / n32sph
/// (`ChainSpec::sp`: the EvalMod builder steps the region's levels by their own primes, `Fx::up` / `down`, the
/// executor's rescales drop them, `em_drop`, and a sine-form series there takes the paired builder).
pub fn fbs_chain_check(chain: &Chain) -> Result<()> {
    let s = &chain.spec;
    let why = if s.composite_degree != 2 || s.word != pc_core::word::WordId::U32 {
        Some("not a composite-degree-2 32-bit chain")
    } else if s.low_p.is_some() {
        Some("reduced special-prime tiers (low_p)")
    } else {
        None
    };
    match why {
        Some(w) => Err(shape("fbs", format!("functional bootstrapping is validated on n32 / n32a4 / n32sph only; this chain has {w}"))),
        None => Ok(()),
    }
}

/// A functional bootstrap (FBS) of the StC-first route: the variant's StC-first input and CtS stages, then ModRaise at
/// the FBS table's K and an EvalMod whose sine (amplitude `amp`) feeds the Chebyshev series `post` on [-1, 1]
/// (Alexandru-Kim-Polyakov, ePrint 2024/1623; `pc_shadow::evalmod::PsPlan::fbs`). The output lands as the variant's
/// EvalMod output, deeper by the series (`FbsHost::out`).
#[derive(Clone, Debug)]
pub struct FbsSpec {
    /// EvalMod table (evaluator convention), its K and double angles (`pc_core::bts_setup::EVALMOD_K32_CHEB`, 32, 6).
    pub table: Vec<f64>,
    pub k: f64,
    pub da_its: u32,
    pub amp: f64,
    pub post: Vec<f64>,
    /// Trigonometric FBS (`pc_shadow::evalmod::PsPlan::fbs_trig`; `table_s` empty: the sine form): `table` is then
    /// the cosine of the base angle, `table_s` its sine (`pc_shadow::evalmod::trig_base`), and the output
    /// P(t) + s Q(t), P = `post`, Q = `post_s`, t = A cos(2 pi u) + `off`, s = A sin(2 pi u).
    pub table_s: Vec<f64>,
    pub off: f64,
    pub post_s: Vec<f64>,
    /// The sine form on the paired Paterson-Stockmeyer builder (`pc_shadow::evalmod::build_sine_paired`).
    pub paired: bool,
    /// Raise variant the FBS runs on.
    pub drop: u32,
    /// Build the complex (two-chain) / real-payload EvalMod.
    pub complex: bool,
    pub real: bool,
}

impl FbsSpec {
    /// The EvalMod plan of this spec: the sine form, or the trigonometric one when `table_s` is set.
    pub fn ps_plan(&self) -> Result<pc_shadow::evalmod::PsPlan> {
        Ok(if self.table_s.is_empty() {
            let mut p = pc_shadow::evalmod::PsPlan::fbs(&self.table, self.da_its, self.amp, &self.post)?;
            p.paired = self.paired;
            p
        } else {
            pc_shadow::evalmod::PsPlan::fbs_trig(&self.table, &self.table_s, self.da_its, self.amp, self.off, &self.post, &self.post_s)?
        })
    }
}

/// An FBS's host side (no device memory).
#[derive(Clone, Debug)]
pub struct FbsHost {
    pub spec: FbsSpec,
    pub variant: usize,
    pub raise_top: usize,
    pub exact: f64,
    pub em_in: FMeta,
    pub out: FMeta,
    pub ps: pc_shadow::evalmod::PsPlan,
    pub em_slots: usize,
}

/// An FBS's device tables.
pub struct FbsPrecomp<'a, W: DevWord> {
    pub host: FbsHost,
    pub raise: RaisePlan<'a, W>,
    pub em: Option<EvalModPlan<'a, W>>,
    pub em_real: Option<EvalModPlan<'a, W>>,
}

impl StcFirstPlan {
    /// The host side of an FBS on this plan's variant `spec.drop`.
    pub fn fbs_host(&self, spec: &FbsSpec) -> Result<FbsHost> {
        fbs_chain_check(&self.dense.chain)?;
        let variant = self.dense.variants.iter().position(|v| v.drop == spec.drop).ok_or_else(|| shape("fbs", format!("raise drop {} has no variant", spec.drop)))?;
        let v = &self.dense.variants[variant];
        if v.low {
            return Err(shape("fbs", format!("raise drop {} runs the second EvalMod series (BtsSetup::em_low), raised higher than an FBS of that drop", spec.drop)));
        }
        let ps = spec.ps_plan()?;
        let st = ScaleTables::precompute(&self.dense.chain)?;
        let (_, out, em_slots) = EvalModPlan::<u32>::program(&st, v.em_in, &ps, spec.da_its)?;
        // the post-raise constant scales by 1 / K: the shipped table's K folded out, the FBS table's in
        let exact = v.exact * self.dense.setup.boot_k / spec.k;
        Ok(FbsHost { spec: spec.clone(), variant, raise_top: v.raise_top, exact, em_in: v.em_in, out, ps, em_slots })
    }

    /// Device bytes of an FBS's tables and the EvalMod work it needs (`BtsWorkShape`, merged with the route's).
    pub fn fbs_mem<W: DevWord>(&self, h: &FbsHost) -> Result<(usize, BtsWorkShape)> {
        let lay = Layout::from_chain(&self.dense.chain);
        let st = ScaleTables::precompute(&self.dense.chain)?;
        let k_max = self.dense.setup.k_max;
        let em = EvalModPlan::<W>::table_bytes(&st, &lay, h.em_in, &h.ps, h.spec.da_its, k_max)? + EvalModPlan::<W>::md_exact_bytes(&self.dense.chain, &st, &lay, h.em_in, &h.ps, h.spec.da_its, k_max)?;
        let b = RaisePlan::<W>::table_bytes() + em * (h.spec.complex as usize + h.spec.real as usize);
        let mode = if h.spec.complex { EmMode::Complex } else { EmMode::Real };
        let (n, kk) = super::evalmod::em_work(h.em_slots, k_max, mode);
        Ok((b, BtsWorkShape { k_max, g_max: 2, em_slots: n, em_kk: kk, spare: 0 }))
    }
}

impl<'a, W: DevWord, M: DevStrategy<W>> StcFirstRoute<'a, W, M> {
    /// The device tables of an FBS (after `MemPlan::allocate`, before `Arena::freeze`; `fbs_mem` reserved them).
    pub fn build_fbs(&self, arena: &'a Arena, s: &Stream<Compute>, ctx: &Context<'_, W, M>, keys: &dyn BtsKeyRing, stage_ptrs: Option<(*const std::ffi::c_void, *const std::ffi::c_void)>, h: &FbsHost) -> Result<FbsPrecomp<'a, W>> {
        let setup = &self.setup;
        let em_k = |mode| {
            let mut em = EvalModPlan::new(arena, s, ctx, mode, h.em_in, &h.ps, h.spec.da_its, keys.conj()?, keys.relin()?, stage_ptrs, setup.k_max, setup.em_relin)?;
            em.fuse_rescale = setup.em_fuse_rescale;
            em.attach_level_keys(arena, s, ctx, keys, stage_ptrs)?;
            Ok::<_, Error>(em)
        };
        Ok(FbsPrecomp {
            host: h.clone(),
            raise: RaisePlan::new(arena, s, ctx, h.raise_top, h.exact, setup.cts0_t)?,
            em: if h.spec.complex { Some(em_k(EmMode::Complex)?) } else { None },
            em_real: if h.spec.real { Some(em_k(EmMode::Real)?) } else { None },
        })
    }

    /// An FBS from the split (`BtsCall::stc_first_input` done on `st`, the call's route at the FBS's raise drop):
    /// ModRaise at the FBS's K, the variant's CtS stages, the FBS EvalMod (`st.real`: the real chain), the StC-first
    /// output (x 2^CF). The ciphertexts land at `fbs.host.out`.
    pub fn run_fbs(&self, cx: &mut BtsCx<'_, 'a, W, M>, st: &BtsState, cts: &mut [Ct<'a, W>], fbs: &FbsPrecomp<'a, W>) -> Result<()> {
        if !st.stc_first || st.variant != fbs.host.variant {
            return Err(shape("fbs", format!("call on variant {} (StC-first {}), the FBS was built for variant {}", st.variant, st.stc_first, fbs.host.variant)));
        }
        let prescaled = st.prescaled || st.stc_folded;
        let encaps = self.encaps.as_ref().ok_or_else(|| no_stage("stc_first", "fbs mod_raise (built without encapsulation keys)"))?;
        let stop = if self.setup.merge_s2d { raise::RaiseStop::Scaled } else { raise::RaiseStop::Done };
        raise::raise_to(cx, &fbs.raise, Some(encaps), self.setup.ks_source, cts, if prescaled { None } else { Some(st.correction) }, stop)?;
        for stage in &self.variants[st.variant].cts {
            run_lt(cx, stage, cts, self.setup.ks_source)?;
        }
        let em = if st.real { fbs.em_real.as_ref() } else { fbs.em.as_ref() }.ok_or_else(|| shape("fbs", format!("EvalMod (real {}) not built", st.real)))?;
        let ctx = cx.ctx;
        for x in cts.iter_mut() {
            let f = FMeta { top: pc_shadow::meta::top_limb(ctx.shape, x.meta.level)? as i32, nl: x.meta.deg as i32, nf: x.meta.nf };
            if f.top != em.in_meta.top || f.nl != em.in_meta.nl || f.nf.to_bits() != em.in_meta.nf.to_bits() {
                return Err(shape("fbs eval_mod", format!("input {f:?}, the program was built for {:?}", em.in_meta)));
            }
            let k = x.k();
            em.run(cx, &mut x.buf, k)?;
            Self::set_meta(cx, x, em.out_meta)?;
        }
        Staged::stc_first_output(self, cx, st, cts)
    }
}
