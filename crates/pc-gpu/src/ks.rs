//! Key switching: seams `KeySwitch` (how a polynomial is decomposed and switched) and `KskSource` (where the key's
//! uniform half `a` comes from).
//!
//! `KeySwitch::Hybrid { dnum }` is OpenFHE/FIDESlib's hybrid key switching, bit-exact with FIDESlib's single-GPU path
//! (`modupMGPU` -> `dotKSKfusedMGPU` / `hoistedRotateDotKSK` -> `moddownMGPU`): ModUp (one INTT, one conversion
//! launch over every live digit, one NTT), the key inner product (`ks_dot` / `ks_dot_regen`), ModDown P -> Q.
//! Plans are built per level at setup for `k_max` ciphertexts (a K < k_max launch runs a prefix); the workspaces
//! (`KsWork`) belong to the `Executor`. Keys are seen through `KsKeyRef` (dense `b` rows `[digit][prime id][N]`,
//! optional expanded `a`, optional 256-bit KSKA seed); `DevKey` serves the oracle import and the benches.
//! Step details: docs/ARCHITECTURE.md "pc-gpu key switching".
use crate::bconv::{pre_factors, BconvPlan, JobSpec};
use crate::context::{Context, DevStrategy, DevWord};
use crate::error::{shape, Error, Result};
use crate::ntt::{self, Dir, Parts, RowList, Span};
use crate::poly::{CtBuf, Layout};
use pc_core::modmul::{invmod, mulmod};
use pc_core::params::Chain;
use pc_cuda::{launch_result, Arena, Compute, ConstBuf, DBuf, Event, Lane, Stream};
use pc_kernels::{ks_step, EpiArgs, EwArgs, KsArgs, KsKeyArgs, KsRegenArgs, KsStepsArgs, KskExpandArgs, MdEpiArgs, PolyRef, RowSet};
use std::collections::BTreeMap;
use std::ffi::c_void;

mod pack;
pub use pack::{pack_switch, PackKey, PackPlan};

/// Ciphertexts per `ks_dot` launch (kernel bound).
pub const DOT_KMAX: usize = 8;
/// Ciphertexts per `ks_dot_regen` launch (kernel bound).
pub const REGEN_KMAX: usize = 4;
/// Ciphertexts per `ks_dot_key` launch (kernel bound).
pub const KEY_KMAX: usize = 4;
/// `PC_KS_SPLIT=<n>` (default off): at most `n` ciphertexts per launch of the dots that regenerate a key's `a`
/// (`dot_key`, `dot_regen`), the transforms around them still in one batch. 1: every ciphertext by the K = 1 kernels.
/// The same words.
pub(crate) fn split_kmax(kmax: usize) -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    kmax.min(*V.get_or_init(|| std::env::var("PC_KS_SPLIT").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&k| k > 0).unwrap_or(usize::MAX)))
}
/// Extended rotations of one ciphertext batch `KsWork::ext` holds at once, for batches of up to `KEY_KMAX`: a radix-3
/// rotate-and-sum group (7 keys) dotted in one go and summed inside the ModDown (`rotate::SumForm::InModDown`).
pub const SUM_KEYS: usize = 7;
/// Strides (in ciphertext layouts) of the k > 1 sources `modup_from` reads in place: 1, or 2 (the linear-transform
/// results' stride, `bts::cts::LT_GMAX_LAUNCH`).
pub const SRC_STRIDES: usize = 2;

/// Seam `KeySwitch`: the decomposition / switching method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeySwitch {
    /// Hybrid key switching with `dnum` digits (OpenFHE numLargeDigits), special primes P.
    Hybrid { dnum: usize },
}

impl KeySwitch {
    pub fn of(chain: &Chain) -> Self {
        KeySwitch::Hybrid { dnum: chain.dnum() }
    }
}

/// Seam `KskSource`: where the inner product reads the key's `a` from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KskSource {
    /// `a` regenerated from the key's 256-bit seed (KSKA ChaCha12 expander) inside the dot kernel: relinearization
    /// through `ks_dot_regen`, every other key switch through `ks_dot_key` (which also reads packed / banded `b` in
    /// place). `KsWork::regen_a` staging remains only for unseeded keys.
    Regen,
    /// `a` expanded once and resident (hot keys; `cfg.mem.expanded_key_cache_mb`).
    Cached,
}

/// PC_KEYS_CACHED: which bootstrap key switches read a resident `a` in place of regenerating it (dense keys only): a list
/// of `ks` (raise, giant / offset rotations, conjugations), `relin` (EvalMod), `lt` (transform baby steps), `spru`; unset
/// = none. Regeneration trades integer arithmetic for memory traffic: a gain on a GDDR card, a loss on an HBM one.
pub fn key_source(part: &str) -> KskSource {
    match std::env::var("PC_KEYS_CACHED") {
        Ok(v) if v.split(',').any(|x| x.trim() == part) => KskSource::Cached,
        _ => KskSource::Regen,
    }
}

/// What a key switch needs from one device key (`KeySet` entries provide it).
pub trait KsKeyRef {
    /// `b` rows, `[digit][prime id][N]` words.
    fn b_ptr(&self) -> *const c_void;
    /// Expanded `a` rows (same layout), when resident.
    fn a_ptr(&self) -> Option<*const c_void>;
    /// Device copy of the 8-word KSKA seed of `a`, when the key has one.
    fn seed_ptr(&self) -> Option<*const u32>;
    /// OpenFHE automorphism index g of the key (1 = relinearization, 2N - 1 = conjugation, 5^r = rotation by r).
    fn galois(&self) -> u64;
    /// Words between digits of `b` / `a`.
    fn digit_stride(&self) -> usize;
    fn dnum(&self) -> usize;
    /// Highest Q limb id the key holds rows for (band-limited rotation keys sit below the full chain).
    fn q_band(&self) -> usize;
    /// `b` is not dense rows indexed by prime id (28-bit packed rows, or a banded key's slots): the dot reads it after
    /// `stage_key` unpacks it into `KsWork::stage_b`.
    fn staging(&self) -> Option<Staging> {
        None
    }
    /// Resident `a` of the digits from `first` on only (`bts::cts::KeyTails`), as (rows of digit `first`, `first`):
    /// `[digit - first][prime id][N]`, every prime id; the regen kernels read those digits instead of regenerating them.
    fn a_tail(&self) -> Option<(*const c_void, usize)> {
        None
    }
    /// Dense `b` and `a` as stored, for a key of any shape (`a_ptr` gives full-layout keys only): None = packed.
    fn dense_slots(&self) -> Option<DenseSlots> {
        None
    }
}

/// A dense key's stored rows, `[digit][slot][N]` words: Q ids `0..=q_top` sit at slot = id, the special ids after them.
#[derive(Clone, Copy, Debug)]
pub struct DenseSlots {
    pub b: *const c_void,
    pub a: *const c_void,
    pub q_top: usize,
    pub srows: usize,
}

/// PC_EM_FUSE_CACHED=1 (default off): EvalMod's fused relinearization-rescale (`BtsSetup::em_fuse_rescale`), level
/// relinearization keys included, also with `KskSource::Cached`; off, a stored key relinearizes and rescales apart.
pub fn em_fuse_cached() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_EM_FUSE_CACHED").is_ok_and(|v| v.trim() == "1"))
}

/// PC_KEYS_STORED_BANDS=1 (default off): the `KskSource::Cached` key switches over banded dense keys (rotation keys cut
/// at a limb, the StC input stages' keys over P') read their stored `a` in slot order (`KEY_STORED`); off, those keys
/// go through the regenerating kernels whatever the source. Packed keys: no effect.
pub fn stored_bands() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_KEYS_STORED_BANDS").is_ok_and(|v| v.trim() == "1"))
}

/// The stored `a` of every key when each is dense and some key's rows are not the full layout's (`stored_bands` reads
/// them in slot order); None otherwise.
pub(crate) fn stored_band_a(keys: &[&dyn KsKeyRef]) -> Option<Vec<u64>> {
    if keys.iter().all(|k| k.staging().is_none()) {
        return None;
    }
    keys.iter().map(|k| k.dense_slots().map(|d| d.a as u64)).collect()
}

/// A key whose `b` must be staged before a dot: storage base and slot geometry (`KskShape` / `KskStore`).
#[derive(Clone, Copy, Debug)]
pub struct Staging {
    pub b: *const c_void,
    /// Packed rows: (bits, u32 words per row); None = dense W rows of N.
    pub packed: Option<(u32, usize)>,
    /// Q slots 0..=q_top, then the kp special slots.
    pub q_top: usize,
    pub ndig: usize,
    /// Slots per digit (q_top + 1 + kp).
    pub srows: usize,
}

impl<W: DevWord> KsKeyRef for crate::keys::DevKsk<'_, W> {
    fn b_ptr(&self) -> *const c_void {
        self.b_ptr()
    }
    fn a_ptr(&self) -> Option<*const c_void> {
        if self.shape.is_full() {
            self.a_ptr()
        } else {
            None
        }
    }
    fn seed_ptr(&self) -> Option<*const u32> {
        Some(self.seed_dev.dptr())
    }
    fn galois(&self) -> u64 {
        self.role.galois(pc_kernels::N).unwrap_or(1)
    }
    fn digit_stride(&self) -> usize {
        // the dot reads dense full-layout rows: the key's own stride when it is that, else the staging buffer's
        (self.shape.nq + self.shape.kp) * pc_kernels::N
    }
    fn dnum(&self) -> usize {
        self.shape.ndig
    }
    fn q_band(&self) -> usize {
        self.shape.q_top
    }
    fn dense_slots(&self) -> Option<DenseSlots> {
        match &self.store {
            crate::keys::KskStore::Dense { b, a } => Some(DenseSlots { b: b.vptr(), a: a.vptr(), q_top: self.shape.q_top, srows: self.shape.rows() }),
            _ => None,
        }
    }
    fn staging(&self) -> Option<Staging> {
        let packed = match &self.store {
            crate::keys::KskStore::PackedSeeded { bits, row_words, .. } => Some((*bits, *row_words)),
            crate::keys::KskStore::Dense { .. } => None,
        };
        if packed.is_none() && self.shape.is_full() {
            return None;
        }
        Some(Staging { b: self.b_ptr(), packed, q_top: self.shape.q_top, ndig: self.shape.ndig, srows: self.shape.rows() })
    }
}

/// How a key's `b` is stored, as the in-place kernels read it (`KeyTab`): packed width (0 = dense W rows), words per
/// row, highest Q prime id held (None = full layout, slot = prime id) and slots per digit (`KskShape`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyForm {
    pub bits: u32,
    pub row_words: usize,
    pub q_top: Option<usize>,
    pub srows: usize,
}

impl KeyForm {
    /// The stored form of `k` (unstaged keys: dense prime-id rows of N words).
    pub fn of(k: &dyn KsKeyRef, n: usize) -> KeyForm {
        match k.staging() {
            None => KeyForm { bits: 0, row_words: n, q_top: None, srows: k.digit_stride() / n },
            Some(st) => {
                let (bits, row_words) = st.packed.unwrap_or((0, n));
                KeyForm { bits, row_words, q_top: Some(st.q_top), srows: st.srows }
            }
        }
    }
}

/// Device tables of an ordered key set read in place by `ks_dot_key` / `cts_fused_regen` (`a` from the seed, `b` from
/// its storage): one `KeyTab` per run of keys sharing a form.
pub struct KeyTabs<'a> {
    kb: ConstBuf<'a, u64>,
    seed: ConstBuf<'a, u64>,
    forms: Vec<KeyForm>,
}

impl<'a> KeyTabs<'a> {
    /// None when some key has no seed.
    pub fn new<S: Lane>(arena: &'a Arena, s: &Stream<S>, n: usize, keys: &[&dyn KsKeyRef]) -> Result<Option<Self>> {
        let Some(seeds) = keys.iter().map(|k| k.seed_ptr().map(|p| p as u64)).collect::<Option<Vec<u64>>>() else { return Ok(None) };
        if keys.is_empty() {
            return Err(shape("KeyTabs", "no keys"));
        }
        let kb: Vec<u64> = keys.iter().map(|k| k.staging().map(|st| st.b).unwrap_or(k.b_ptr()) as u64).collect();
        Ok(Some(KeyTabs {
            kb: ConstBuf::new(arena, "ks.keygroup", s, &kb)?,
            seed: ConstBuf::new(arena, "ks.keygroup", s, &seeds)?,
            forms: keys.iter().map(|k| KeyForm::of(*k, n)).collect(),
        }))
    }
    /// Arena bytes of the tables of `r` keys.
    pub fn bytes(r: usize) -> usize {
        2 * Arena::bytes_for::<u64>(r)
    }
    pub fn form(&self, r: usize) -> Option<KeyForm> {
        self.forms.get(r).copied()
    }
    /// Keys `[r0, ..)` sharing key r0's form, at most `r` of them.
    pub fn run_len(&self, r0: usize, r: usize) -> usize {
        let f = self.forms[r0];
        self.forms[r0..(r0 + r).min(self.forms.len())].iter().take_while(|&&x| x == f).count()
    }
    /// The kernel table of keys from `r0` on (they must share key r0's form; `run_len`).
    pub fn tab(&self, r0: usize) -> Result<pc_kernels::KeyTab> {
        let f = self.form(r0).ok_or_else(|| shape("KeyTabs", format!("key {r0} of {}", self.forms.len())))?;
        Ok(pc_kernels::KeyTab {
            kb: self.kb.dptr_at(r0)? as *const *const c_void,
            seed: self.seed.dptr_at(r0)? as *const *const u32,
            row_words: f.row_words as u64,
            bits: f.bits as i32,
            q_top: f.q_top.map(|q| q as i32).unwrap_or(-1),
            srows: f.srows as i32,
            nregen: i32::MAX,
        })
    }
    /// The smallest Q band of the set (usize::MAX: every key full).
    pub fn q_top(&self) -> usize {
        self.forms.iter().map(|f| f.q_top.unwrap_or(usize::MAX)).min().unwrap_or(0)
    }
}

/// Where a key's `a` comes from at import.
pub enum KeyA<'d, W> {
    /// No dense `a`: Regen only (needs a seed).
    None,
    /// Dense `a` rows from the caller (`[digit][prime id][N]`).
    Dense(&'d [W]),
    /// Expand the seed on the device now (`ksk_expand`) and keep it resident (KskSource::Cached).
    Expand,
}

/// A device key-switching key in the kernels' layout (oracle-imported keys).
pub struct DevKey<'a, W: DevWord> {
    pub b: ConstBuf<'a, W>,
    pub a: Option<DBuf<'a, Compute, W>>,
    pub seed: Option<ConstBuf<'a, u32>>,
    pub galois: u64,
    pub dnum: usize,
    pub rows: usize,
    pub n: usize,
}

impl<'a, W: DevWord> DevKey<'a, W> {
    /// Arena bytes of one key (MemPlan sections).
    pub fn bytes(lay: &Layout, dnum: usize, with_a: bool, with_seed: bool) -> usize {
        let w = dnum * lay.poly_words();
        Arena::bytes_for::<W>(w) * (1 + with_a as usize) + if with_seed { Arena::bytes_for::<u32>(8) } else { 0 }
    }

    /// Upload `b` (`dnum * rows * N` words, prime-id rows) and the seed; `a` per `KeyA`.
    #[allow(clippy::too_many_arguments)]
    pub fn new<M: DevStrategy<W>>(
        arena: &'a Arena,
        s: &Stream<Compute>,
        ctx: &Context<'_, W, M>,
        plans: &KsPlans<'_>,
        galois: u64,
        dnum: usize,
        b: &[W],
        seed: Option<[u32; 8]>,
        a: KeyA<'_, W>,
    ) -> Result<Self> {
        let lay = ctx.lay;
        let words = dnum * lay.poly_words();
        if b.len() != words {
            return Err(shape("DevKey b", format!("{} words, want dnum {dnum} x {} rows x N", b.len(), lay.rows())));
        }
        let bb = ConstBuf::new(arena, "keys.b", s, b)?;
        let seedb = match seed {
            Some(sd) => Some(ConstBuf::new(arena, "keys.seed", s, &sd)?),
            None => None,
        };
        let a = match a {
            KeyA::None => None,
            KeyA::Dense(v) => {
                if v.len() != words {
                    return Err(shape("DevKey a", format!("{} words, want {words}", v.len())));
                }
                let mut d = arena.alloc::<Compute, W>("keys.a", words)?;
                d.upload(s, v)?;
                Some(d)
            }
            KeyA::Expand => {
                let sd = seedb.as_ref().ok_or_else(|| shape("DevKey a", "KeyA::Expand needs a seed"))?;
                let mut d = arena.alloc::<Compute, W>("keys.a", words)?;
                expand_a(ctx, s, plans, sd.dptr(), dnum, &mut d)?;
                Some(d)
            }
        };
        Ok(DevKey { b: bb, a, seed: seedb, galois, dnum, rows: lay.rows(), n: lay.n })
    }
}

impl<W: DevWord> KsKeyRef for DevKey<'_, W> {
    fn b_ptr(&self) -> *const c_void {
        self.b.vptr()
    }
    fn a_ptr(&self) -> Option<*const c_void> {
        self.a.as_ref().map(|a| a.vptr())
    }
    fn seed_ptr(&self) -> Option<*const u32> {
        self.seed.as_ref().map(|s| s.dptr())
    }
    fn galois(&self) -> u64 {
        self.galois
    }
    fn digit_stride(&self) -> usize {
        self.rows * self.n
    }
    fn dnum(&self) -> usize {
        self.dnum
    }
    fn q_band(&self) -> usize {
        usize::MAX
    }
}

/// `a` rows of digits `0..ndig` from a KSKA seed into `out` (`[digit][prime id][N]`, every prime id), on `s`.
pub fn expand_a<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    seed: *const u32,
    ndig: usize,
    out: &mut DBuf<'_, Compute, W>,
) -> Result<()> {
    let rows = ctx.lay.rows();
    if ndig * rows * ctx.lay.n > out.len() {
        return Err(shape("expand_a", format!("{ndig} digits do not fit {} words", out.len())));
    }
    let a = KskExpandArgs { out: out.vptr_mut(), seed, prime_ids: plans.ids.dptr(), pr: ctx.pr(), nmod: rows as i32, dnum: ndig as i32, d0: 0, pad: 0 };
    // SAFETY: table pointers are context constants; out range checked; seed is an 8-word device buffer
    launch_result("ksk_expand", unsafe { (ctx.table.ksk_expand)(&a, s.raw()) })?;
    Ok(())
}

/// Device pointer tables of an ordered set of keys (one hoisted group, a rotate-and-sum radix group, or one key),
/// built at setup: the kernels read key r's `b` / `a` / automorphism exponent through them.
pub struct KeyGroup<'a> {
    kb: ConstBuf<'a, u64>,
    ka: ConstBuf<'a, u64>,
    autok: ConstBuf<'a, u32>,
    /// `a` / `b` pointing at the executor's staging buffers (`KsWork::regen_a` / `stage_b`), one entry per key:
    /// KskSource::Regen rotations and keys whose `b` needs staging.
    ka_regen: Option<ConstBuf<'a, u64>>,
    kb_stage: Option<ConstBuf<'a, u64>>,
    staging: Vec<Option<Staging>>,
    /// The keys read in place (`ks_dot_key`: seeded `a` in-kernel, `b` dense / packed / banded) when all are seeded:
    /// KskSource::Regen and staged keys dot through it with no staging copy.
    tabs: Option<KeyTabs<'a>>,
    /// `ks_dot_key` on keys with a resident dense `a`: digits regenerated (the rest read; `set_regen_digits`).
    regen_digits: usize,
    /// Galois element of each key, in order.
    pub galois: Vec<u64>,
    seeds: Vec<Option<*const u32>>,
    has_a: bool,
    /// Banded dense keys whose stored `a` the Cached dots read in slot order (`stored_bands`).
    stored: bool,
    /// Special primes of the keys (None: every special prime of the layout, a full key).
    kp: Option<usize>,
    digit_stride: usize,
    dnum: usize,
    q_band: usize,
    /// Per key: (stored `b`, `a`) as the Cached dots read them, and `b` as `tabs` does (`pair`: by-value launch arguments).
    host: Vec<[*const c_void; 3]>,
    /// Level tables of these keys by limb top (`set_low`): over the special primes of `KsPlans::low` there.
    low: BTreeMap<usize, KeyGroup<'a>>,
}

impl<'a> KeyGroup<'a> {
    /// Tables for `keys` (in order). `stage`: the executor's `KsWork::stage_ptrs()` (needed for Regen rotations and
    /// keys whose `b` is packed or banded).
    pub fn new<S: Lane>(arena: &'a Arena, s: &Stream<S>, n: usize, keys: &[&dyn KsKeyRef], stage: Option<(*const c_void, *const c_void)>) -> Result<Self> {
        let first = keys.first().ok_or_else(|| shape("KeyGroup", "no keys"))?;
        let (ds, dnum) = (first.digit_stride(), first.dnum());
        if keys.iter().any(|k| k.digit_stride() != ds || k.dnum() != dnum) {
            return Err(shape("KeyGroup", "keys of one group must share the digit layout"));
        }
        let kb: Vec<u64> = keys.iter().map(|k| k.b_ptr() as u64).collect();
        let tabs = KeyTabs::new(arena, s, n, keys)?;
        let band_a = if stored_bands() && tabs.is_some() { stored_band_a(keys) } else { None };
        let stored = band_a.is_some();
        let has_a = stored || keys.iter().all(|k| k.a_ptr().is_some());
        let ka: Vec<u64> = band_a.unwrap_or_else(|| keys.iter().map(|k| k.a_ptr().map(|p| p as u64).unwrap_or(0)).collect());
        let galois: Vec<u64> = keys.iter().map(|k| k.galois()).collect();
        let autok = galois
            .iter()
            .map(|&g| if g == 1 { Ok(1u32) } else { Ok(pc_core::galois::galois_inverse(g, n)? as u32) })
            .collect::<Result<Vec<u32>>>()?;
        let staging: Vec<Option<Staging>> = keys.iter().map(|k| k.staging()).collect();
        if stage.is_none() && staging.iter().any(|x| x.is_some()) {
            return Err(shape("KeyGroup", "packed / banded keys need the executor's staging buffers (KsWork::carve_regen)"));
        }
        let (ka_regen, kb_stage) = match stage {
            Some((a, b)) => (
                Some(ConstBuf::new(arena, "ks.keygroup", s, &vec![a as u64; keys.len()])?),
                Some(ConstBuf::new(arena, "ks.keygroup", s, &vec![b as u64; keys.len()])?),
            ),
            None => (None, None),
        };
        let kp = staging.first().copied().flatten().map(|x| x.srows - x.q_top - 1);
        let host = keys.iter().zip(&kb).zip(&ka).map(|((k, &b), &a)| [b as *const c_void, a as *const c_void, k.staging().map_or(k.b_ptr(), |st| st.b)]).collect();
        Ok(KeyGroup {
            host,
            tabs,
            regen_digits: usize::MAX,
            kb: ConstBuf::new(arena, "ks.keygroup", s, &kb)?,
            ka: ConstBuf::new(arena, "ks.keygroup", s, &ka)?,
            autok: ConstBuf::new(arena, "ks.keygroup", s, &autok)?,
            ka_regen,
            kb_stage,
            staging,
            galois,
            seeds: keys.iter().map(|k| k.seed_ptr()).collect(),
            has_a,
            stored,
            kp,
            digit_stride: ds,
            dnum,
            q_band: keys.iter().map(|k| k.q_band()).min().unwrap_or(0),
            low: BTreeMap::new(),
        })
    }
    /// Arena bytes of a group of `r` keys (MemPlan).
    pub fn bytes(r: usize, regen: bool) -> usize {
        Arena::bytes_for::<u64>(r) * (2 + 2 * regen as usize) + Arena::bytes_for::<u32>(r) + KeyTabs::bytes(r)
    }
    /// Key `r` for a launch that takes keys by value (`ks_dot_pairs`): its pointers and stored form as a dot with `source`
    /// reads it (true: stored `a` and `b`, else `a` from the seed), for a ciphertext up to limb `top` over `kp` special
    /// primes; None when that dot goes through the staging buffers or the key lacks those rows.
    pub(crate) fn pair(&self, r: usize, source: KskSource, n: usize, top: usize, kp: usize) -> Option<(pc_kernels::KsPair, KeyForm, bool)> {
        let [b, a, tb] = *self.host.get(r)?;
        let autok = if self.galois[r] == 1 { 1 } else { pc_core::galois::galois_inverse(self.galois[r], n).ok()? as u32 };
        let mut x = pc_kernels::KsPair { autok, ..Default::default() };
        let stored = source == KskSource::Cached && !self.needs_stage() && self.has_a;
        let f = if stored && !self.stored { KeyForm { bits: 0, row_words: n, q_top: None, srows: self.digit_stride / n } } else { self.tabs.as_ref()?.form(r)? };
        if stored {
            (x.kb, x.ka) = (b, a);
        } else {
            (x.kb, x.seed) = (tb, self.seed(r)?);
        }
        x.q_top = f.q_top.map_or(-1, |q| q as i32);
        f.q_top.map_or(true, |q| top <= q && q + 1 + kp <= f.srows).then_some((x, f, stored))
    }
    /// Use `group` (level keys of some of these automorphisms, `KskShape::low`) for rotations at limb top `top` (setup).
    pub fn set_low(&mut self, top: usize, group: KeyGroup<'a>) {
        self.low.insert(top, group);
    }
    /// The level tables at `top` when they hold every automorphism of `gal` (1 = no switch).
    pub fn low(&self, top: usize, gal: &[u64]) -> Option<&KeyGroup<'a>> {
        self.low.get(&top).filter(|g| gal.iter().all(|x| *x == 1 || g.galois.contains(x)))
    }
    /// `ks_dot_key` with only the first `n` digits regenerated when every key has a resident dense `a` (setup).
    pub fn set_regen_digits(&mut self, n: usize) {
        self.regen_digits = n;
    }
    /// The keys can be read in place (`ks_dot_key`): every key seeded.
    pub fn in_place(&self) -> bool {
        self.tabs.is_some()
    }
    /// A dot with `source` reads these keys through `ks_dot_key` (`dot(.., staged = true)`, every key of a range in
    /// one launch): Regen, or keys the Cached kernel cannot read (packed / banded `b`, no resident `a`).
    pub fn reads_in_place(&self, source: KskSource) -> bool {
        self.in_place() && (source == KskSource::Regen || self.needs_stage() || !self.has_a())
    }
    /// A dot of `k` ciphertexts over a range of these keys read in place (`staged`) can sum its rotations into one
    /// output per ciphertext (`KS_SUM`: the u32 K = 1 segment kernel, `ks_dot_key_sum` at K > 1), so a hoisted
    /// rotation sum stores one extended ciphertext per member.
    pub fn dot_sums<W: DevWord>(&self, k: usize, staged: bool) -> bool {
        W::BITS == 32 && staged && self.in_place()
    }
    pub fn len(&self) -> usize {
        self.galois.len()
    }
    pub fn is_empty(&self) -> bool {
        self.galois.is_empty()
    }
    /// Every key carries a seed (Regen possible).
    pub fn seeded(&self) -> bool {
        self.seeds.iter().all(|s| s.is_some())
    }
    pub fn has_a(&self) -> bool {
        self.has_a
    }
    pub(crate) fn seed(&self, r: usize) -> Option<*const u32> {
        self.seeds.get(r).copied().flatten()
    }
    /// Some key's `b` must be staged before its dot (never when the group's stored keys are read in slot order).
    pub fn needs_stage(&self) -> bool {
        !self.stored && self.staging.iter().any(|x| x.is_some())
    }
    pub(crate) fn staged_b(&self, r: usize) -> bool {
        self.staging.get(r).copied().flatten().is_some()
    }
    /// The in-place table of key `r` when its `b` is not dense prime-id rows (packed / banded) and the group is read
    /// in place: `ks_dot_regen` reads it with no `stage_key` (ABI 7); None = dense rows (or not seeded).
    pub fn regen_tab(&self, r: usize) -> Result<Option<pc_kernels::KeyTab>> {
        match &self.tabs {
            Some(t) if self.staged_b(r) => Ok(Some(t.tab(r)?)),
            _ => Ok(None),
        }
    }
}

static RIDDEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Dots launched beside a ModDown's conversion since the process started (eager issues and captures).
pub fn ridden() -> u64 {
    RIDDEN.load(std::sync::atomic::Ordering::Relaxed)
}

/// A prepared inner-product launch: a Q-row dot that `Join` issues after the ModDown's conversion.
#[derive(Clone, Copy)]
pub(crate) enum DotLaunch {
    Stored(pc_kernels::Launch<KsArgs>, KsArgs),
    Key(pc_kernels::Launch<KsKeyArgs>, KsKeyArgs),
}

thread_local! {
    static FORCE_CROSS: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}
/// `PC_PDL_CROSS` for this thread's next forked dots (tests; None: the environment).
pub fn force_pdl_cross(on: Option<bool>) {
    FORCE_CROSS.with(|f| f.set(on));
}

impl DotLaunch {
    fn mode(&mut self) -> &mut i32 {
        match self {
            DotLaunch::Stored(_, a) => &mut a.c0_mode,
            DotLaunch::Key(_, a) => &mut a.ks.c0_mode,
        }
    }
    /// Issue it on `s`; `ride`: beside the launch before it on `s` (`KS_RIDE`; a dot that adds onto an earlier one's
    /// words waits for it as usual, unless those are `settled`: final before the fenced dot in front of it).
    pub(crate) fn launch(mut self, s: &Stream<Compute>, ride: bool, settled: bool) -> Result<()> {
        if ride && (settled || *self.mode() & pc_kernels::KS_ACC == 0) {
            *self.mode() |= pc_kernels::KS_RIDE;
            RIDDEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // SAFETY: `dot_from` / `dot_key` built the arguments from live buffers (their notes); a deferred launch is
        // issued before anything overwrites them, where a forked one is joined (`Executor::join_aux`, `Join`)
        match self {
            DotLaunch::Stored(f, a) => launch_result("ks_dot", unsafe { f(&a, s.raw()) })?,
            DotLaunch::Key(f, a) => launch_result("ks_dot_key", unsafe { f(&a, s.raw()) })?,
        }
        Ok(())
    }
}

/// What a ModDown must see done before its last transform's epilogue reads the Q rows: a dot forked onto `aux`
/// (`event`), or dots not launched yet (`late`), which it issues right after its conversion, beside it.
#[derive(Default)]
pub struct Join<'e> {
    pub(crate) event: Option<&'e Event>,
    pub(crate) late: Vec<DotLaunch>,
    /// The words the late dots add onto (KS_ACC) were final before the fenced dot that precedes them.
    pub(crate) settled: bool,
}

impl Join<'_> {
    pub const NONE: Join<'static> = Join { event: None, late: Vec::new(), settled: false };
    /// The Q rows are in place for every later launch on `s`. `ride`: the launch before this one on `s` is the
    /// conversion (it touches none of the late dots' words).
    pub(crate) fn wait(&self, s: &Stream<Compute>, ride: bool) -> Result<()> {
        for d in &self.late {
            d.launch(s, ride, self.settled)?;
        }
        if let Some(e) = self.event {
            s.wait(e)?;
        }
        Ok(())
    }
}

/// Per-executor key-switching workspace (`MemPlan::ks_work`).
pub struct KsWork<'a, W: DevWord> {
    /// ModUp output: `[c < k_max][digit < dnum][row][N]`.
    pub digits: DBuf<'a, Compute, W>,
    /// Extended-basis inner-product outputs (`ext_cts(k_max)` ciphertexts).
    pub ext: CtBuf<'a, Compute, W>,
    /// ModDown conversions / extended accumulators (k_max ciphertexts).
    pub conv: CtBuf<'a, Compute, W>,
    /// One expanded key (`dnum` digits) for KskSource::Regen rotations; carved by the owner of that choice
    /// (`KsWork::regen_bytes`, MemPlan section "ks.regen_a") before `freeze`.
    pub regen_a: Option<DBuf<'a, Compute, W>>,
    /// One key's `b` unpacked / re-slotted to dense prime-id rows (packed or banded keys); carved with `regen_a`.
    pub stage_b: Option<DBuf<'a, Compute, W>>,
    pub k_max: usize,
    pub dnum: usize,
    /// Some: the dots collect here instead of being launched (`deferred`).
    sink: std::cell::RefCell<Option<Vec<DotLaunch>>>,
}

impl<'a, W: DevWord> KsWork<'a, W> {
    /// The launches `f`'s dots would have issued.
    pub(crate) fn deferred(&self, f: impl FnOnce() -> Result<()>) -> Result<Vec<DotLaunch>> {
        *self.sink.borrow_mut() = Some(Vec::new());
        let r = f();
        let v = self.sink.borrow_mut().take().unwrap_or_default();
        r.map(|()| v)
    }
    /// `f`'s dots on `s`, each after everything before it on `s` is done (`KS_FENCE`): the inputs of the dots kept for a
    /// `Join`, which ride without waiting, are then final.
    pub(crate) fn fenced(&self, s: &Stream<Compute>, f: impl FnOnce() -> Result<()>) -> Result<()> {
        for mut d in self.deferred(f)? {
            *d.mode() |= pc_kernels::KS_FENCE;
            d.launch(s, false, false)?;
        }
        Ok(())
    }
    /// `f`'s dots on a stream that has just been made to wait for another one's event and that the other one joins by an
    /// event (`Executor::fork_aux`, `end_aux`): in full stream order (`KS_FENCE`) and without letting a follower start early
    /// (`KS_QUIET`). A dependent launch waits by itself (`griddepcontrol.wait`) for the grid before it in its own stream only;
    /// CUDA documents no order across an event. Measured (RTX PRO 6000, job 6896): dots that let their follower start early
    /// gave wrong rotations in 13 of 216 runs, the others in 0 of 252. `PC_PDL_CROSS` (tests): 1 = neither, 2 = `KS_FENCE` only.
    pub(crate) fn forked(&self, s: &Stream<Compute>, f: impl FnOnce(&Stream<Compute>) -> Result<()>) -> Result<()> {
        static CROSS: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
        let cross = match FORCE_CROSS.with(|f| f.get()) {
            Some(on) => i32::from(on),
            None => *CROSS.get_or_init(|| std::env::var("PC_PDL_CROSS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)),
        };
        if cross == 1 {
            return f(s);
        }
        for mut d in self.deferred(|| f(s))? {
            *d.mode() |= pc_kernels::KS_FENCE | if cross == 2 { 0 } else { pc_kernels::KS_QUIET };
            d.launch(s, false, false)?;
        }
        Ok(())
    }
    /// Launch `d` on `s`, or keep it for later (`deferred`).
    pub(crate) fn emit(&self, s: &Stream<Compute>, d: DotLaunch) -> Result<()> {
        if let Some(v) = self.sink.borrow_mut().as_mut() {
            v.push(d);
            return Ok(());
        }
        d.launch(s, false, false)
    }
    /// Ciphertexts of `ext`: k_max, or `SUM_KEYS` extended rotations of a batch of up to `KEY_KMAX` when more.
    pub fn ext_cts(k_max: usize) -> usize {
        k_max.max(SUM_KEYS * k_max.min(KEY_KMAX))
    }
    /// Element counts (digits, ext, conv).
    pub fn words(lay: &Layout, k_max: usize, dnum: usize) -> [usize; 3] {
        [k_max * dnum * lay.poly_words(), CtBuf::<Compute, W>::words(lay, Self::ext_cts(k_max)), CtBuf::<Compute, W>::words(lay, k_max)]
    }
    /// Arena bytes (MemPlan::ks_work).
    pub fn bytes(lay: &Layout, k_max: usize, dnum: usize) -> usize {
        Self::words(lay, k_max, dnum).iter().map(|&w| Arena::bytes_for::<W>(w)).sum()
    }
    /// Bytes of the staging buffers (`regen_a` + `stage_b`; MemPlan section "ks.regen_a").
    pub fn regen_bytes(lay: &Layout, dnum: usize) -> usize {
        2 * Arena::bytes_for::<W>(dnum * lay.poly_words())
    }
    pub fn new(arena: &'a Arena, lay: Layout, k_max: usize, dnum: usize) -> Result<Self> {
        let [d, _, _] = Self::words(&lay, k_max, dnum);
        Ok(KsWork {
            digits: arena.alloc("ks_work.digits", d)?,
            ext: CtBuf::new(arena, "ks_work.ext", lay, Self::ext_cts(k_max))?,
            conv: CtBuf::new(arena, "ks_work.conv", lay, k_max)?,
            regen_a: None,
            stage_b: None,
            k_max,
            dnum,
            sink: Default::default(),
        })
    }
    /// Carve the key staging buffers (setup; section "ks.regen_a").
    pub fn carve_regen(&mut self, arena: &'a Arena, lay: &Layout) -> Result<()> {
        self.regen_a = Some(arena.alloc("ks.regen_a", self.dnum * lay.poly_words())?);
        self.stage_b = Some(arena.alloc("ks.regen_a", self.dnum * lay.poly_words())?);
        Ok(())
    }
    /// (a, b) staging pointers for `KeyGroup::new`.
    pub fn stage_ptrs(&self) -> Option<(*const c_void, *const c_void)> {
        Some((self.regen_a.as_ref()?.vptr(), self.stage_b.as_ref()?.vptr()))
    }
}

pub struct LevelPlan<'a> {
    ndig: usize,
    /// Special rows of the level's keys: P, or P' at the bottom of a lean chain (the bottom-shape keys').
    kp: usize,
    /// INTT rows of the coefficient workspace: `(c * rows + t, t)`, t <= top, by ciphertext.
    intt: RowList<'a>,
    /// The same rows in a ciphertext buffer, from one part of its first ciphertext, the ciphertexts m ciphertext
    /// layouts apart (m = 1..=SRC_STRIDES, one table each): `c * m * 2 rows + t` (the ModUp's INTT reads the input
    /// there, out of place).
    intt_src: ConstBuf<'a, u32>,
    /// The INTT's last-pass scale of every `intt` row, `N^-1 pre_t mod q_t` (pre_t: the ModUp conversion's factor of
    /// limb t in its digit), then the Shoup companions: W words each. The conversion reads `x_t pre_t` as written.
    intt_scale: ConstBuf<'a, u8>,
    /// ModUp conversions of every live digit, jobs `[c < k_max][digit]` (digit limbs -> the other live Q limbs and
    /// P): one launch for all digits of the first k ciphertexts (a job prefix).
    modup: BconvPlan<'a>,
    /// NTT rows of the ModUp targets, `[c][digit][target]` (prefix by ciphertext).
    modup_ntt: RowList<'a>,
    /// ModUp NTT rows per ciphertext (prefix unit).
    mu_rows: usize,
    /// Q rows 0..=top then the special rows (dot row table; P-only = suffix, Q-only = prefix).
    ks_rows: ConstBuf<'a, u32>,
    /// ModDown conversion, jobs `[c < k_max][part]`: special rows -> Q rows 0..=top, ciphertext layout.
    moddown: BconvPlan<'a>,
    /// `P mod q`, `P^-1 mod q` (value, Shoup each) of a `low` level's special set (its `KsPlans::scalars`).
    scal: Option<[*const c_void; 4]>,
    /// The ModUp's jobs have the same (sources, targets) and `intt`, `modup_ntt` list them job by job: it may run in one
    /// launch (`ntt::conv_ntt`).
    up_one: Option<(usize, usize, bool)>,
    /// A special set shorter than the context's: its rows `[c < k_max][part][j < kp]` and their last-pass scales (the ModDown's
    /// INTT over the rows its conversion reads only).
    md_live: Option<(RowList<'a>, ConstBuf<'a, u8>)>,
}

impl LevelPlan<'_> {
    /// `intt_scale`'s values and Shoup companions.
    fn scale_ptrs<W: DevWord>(&self) -> (*const c_void, *const c_void) {
        let v = self.intt_scale.vptr();
        (v, (v as *const W).wrapping_add(self.intt.len()) as *const c_void)
    }
}

/// The ModDown's INTT skips the special rows past the level's own (PC_MD_LIVE=1, or PC_TUNE_KS_STEPS or PC_TUNE_KS_MID on; default: every special row of the context,
/// the extra ones read by nothing).
fn md_live_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_MD_LIVE").is_ok_and(|v| v.trim() == "1") || steps_rows() > 0 || mid_rows() > 0)
}

/// `LevelPlan::md_live`'s rows and pre factors; None when the level's special primes are all of the context's or not its first.
#[allow(clippy::type_complexity)]
fn md_live_specs(primes: &[u64], lay: &Layout, sp: &LevelSpecs) -> Option<(Vec<(u32, i32)>, Vec<u64>)> {
    let j0 = sp.moddown.first()?;
    if sp.kp >= lay.kp || j0.src.iter().enumerate().any(|(i, r)| r.0 as usize != lay.nq + i || r.1 as usize != lay.nq + i) {
        return None;
    }
    let pre = pre_factors(&primes[lay.nq..lay.nq + sp.kp]);
    Some(sp.moddown.iter().flat_map(|j| j.src.iter().zip(&pre).map(|(r, &p)| ((j.src_off + r.0, r.1 as i32), p))).unzip())
}

/// The largest (sources, targets) of the jobs and whether all agree, when `src` / `dst` list the jobs' rows in order
/// (`ntt::conv_ntt`).
fn job_shape(jobs: &[JobSpec], src: &[(u32, i32)], dst: &[(u32, i32)]) -> Option<(usize, usize, bool)> {
    let f = jobs.first()?;
    let (ns, nt) = jobs.iter().fold((0, 0), |m, j| (m.0.max(j.src.len()), m.1.max(j.tgt.len())));
    let row = |o: u32, r: &(u32, u32)| (o + r.0, r.1 as i32);
    let ok = jobs.iter().all(|j| j.prescaled && !j.src.is_empty() && !j.tgt.is_empty())
        && jobs.iter().flat_map(|j| j.src.iter().map(move |r| row(j.src_off, r))).eq(src.iter().copied())
        && jobs.iter().flat_map(|j| j.tgt.iter().map(move |r| row(j.dst_off, r))).eq(dst.iter().copied());
    let even = jobs.iter().all(|j| (j.src.len(), j.tgt.len()) == (f.src.len(), f.tgt.len()));
    ok.then_some((ns, nt, even))
}

/// Host specs of one level (shared by sizing and building).
struct LevelSpecs {
    kp: usize,
    intt: Vec<(u32, i32)>,
    intt_src: Vec<u32>,
    /// pre_t of every `intt` entry's row t (its digit's `pre_factors`).
    intt_pre: Vec<u64>,
    ndig: usize,
    modup: Vec<JobSpec>,
    modup_ntt: Vec<(u32, i32)>,
    mu_rows: usize,
    ks_rows: Vec<u32>,
    moddown: Vec<JobSpec>,
}

fn level_specs(chain: &Chain, lay: &Layout, top: usize, k_max: usize, ps: Option<usize>) -> LevelSpecs {
    // the bottom level switches with the bottom-shape keys only (KskShape::bottom): over P'; `ps` = Some(k): every
    // other level over the first k special primes (`KsPlans::new_ps`, the StC-first input stages' keys
    // `KskShape::stc_ps_kp`)
    let mut specials: Vec<usize> = chain.special_ids();
    // (and the `LowP` tops: `Chain::specials_at`)
    if top + 1 == chain.level_unit || ps.is_none() {
        specials.truncate(chain.specials_at(top));
    } else if let Some(k) = ps {
        specials.truncate(k);
    }
    // live digits: digit d keeps its limbs <= top (FIDESlib DECOMPmeta sizes cut at the level's limb count)
    let digs: Vec<Vec<usize>> =
        chain.digits.iter().map(|d| d.iter().copied().filter(|&t| t <= top).collect::<Vec<_>>()).filter(|d| !d.is_empty()).collect();
    level_specs_with(chain, lay, top, k_max, digs, specials)
}

/// The top limb of an alternating user region's top level (the level above its top single-prime level); None without
/// one.
fn sp_user_top(chain: &Chain) -> Option<usize> {
    chain.spec.sp?;
    let mut top = chain.q.len();
    for &g in chain.groups.iter().rev() {
        if g == 1 {
            return Some(top - 1 + chain.level_unit);
        }
        top -= g;
    }
    None
}

/// `level_specs` over a given digit partition of rows 0..=top and special set (prime ids; may include Q ids above top).
fn level_specs_with(chain: &Chain, lay: &Layout, top: usize, k_max: usize, digs: Vec<Vec<usize>>, specials: Vec<usize>) -> LevelSpecs {
    let rows = lay.rows();
    let dnum = chain.dnum();
    // a `LowP` tier's P' is about its digit, so the fast conversions' overflow multiples are no longer small against
    // the switch's own noise (ModUp: up to digit-limbs x digit x e / P'; ModDown: up to |P'| x (1 + s), one-sided):
    // its conversions are exact and centred (HPS). Every other level keeps FIDESlib's.
    let low_exact = chain.band_specials(top).is_some();
    let (mut intt, mut intt_src) = (Vec::new(), Vec::new());
    let primes = chain.primes();
    let mut pre_of = vec![0u64; top + 1];
    for dl in &digs {
        for (&t, v) in dl.iter().zip(pre_factors(&dl.iter().map(|&t| primes[t]).collect::<Vec<_>>())) {
            pre_of[t] = v;
        }
    }
    let mut intt_pre = Vec::new();
    for c in 0..k_max {
        for t in 0..=top {
            intt.push(((c * rows + t) as u32, t as i32));
            intt_pre.push(pre_of[t]);
        }
    }
    for m in 1..=SRC_STRIDES {
        for c in 0..k_max {
            for t in 0..=top {
                intt_src.push((c * m * 2 * rows + t) as u32);
            }
        }
    }
    // [c][digit] order: the first k ciphertexts' jobs (and NTT rows) are a prefix, so one launch serves any k
    let (mut modup, mut modup_ntt) = (Vec::new(), Vec::new());
    let mut mu_rows = 0;
    for c in 0..k_max {
        for (d, dl) in digs.iter().enumerate() {
            let tg: Vec<usize> = (0..=top).filter(|t| !dl.contains(t)).chain(specials.iter().copied()).collect();
            let dst_off = ((c * dnum + d) * rows) as u32;
            for &t in &tg {
                modup_ntt.push((dst_off + t as u32, t as i32));
            }
            if c == 0 {
                mu_rows += tg.len();
            }
            modup.push(JobSpec {
                src_off: (c * rows) as u32,
                dst_off,
                src: dl.iter().map(|&t| (t as u32, t as u32)).collect(),
                tgt: tg.iter().map(|&t| (t as u32, t as u32)).collect(),
                exact: low_exact,
                prescaled: true,
                centre: false,
            });
        }
    }
    let ks_rows: Vec<u32> = (0..=top).chain(specials.iter().copied()).map(|t| t as u32).collect();
    // the ModDown's fast conversion from P leaves a multiple of P (up to |P| of them) behind, ~2^24 per slot after the
    // division, against an alternating user region's scales of 2^36 / 2^44: there (from the pair level above its top
    // single-prime level down) the HPS-exact conversion
    let exact = low_exact || sp_user_top(chain).is_some_and(|u| top <= u);
    let mut moddown = Vec::new();
    for c in 0..k_max {
        for part in 0..2 {
            let base = ((2 * c + part) * rows) as u32;
            moddown.push(JobSpec {
                src_off: base,
                dst_off: base,
                src: specials.iter().map(|&t| (t as u32, t as u32)).collect(),
                tgt: (0..=top).map(|t| (t as u32, t as u32)).collect(),
                exact,
                prescaled: true,
                centre: false,
            });
        }
    }
    LevelSpecs { kp: specials.len(), intt, intt_src, intt_pre, ndig: digs.len(), modup, modup_ntt, mu_rows, ks_rows, moddown }
}

/// `LevelPlan::intt_scale` of `sp`: `N^-1 pre_t mod q_t` per entry, then the Shoup companions (W words, as bytes).
fn intt_scale_bytes<W: DevWord>(primes: &[u64], n: usize, sp: &LevelSpecs) -> Vec<u8> {
    scale_bytes::<W>(primes, n, &sp.intt, &sp.intt_pre)
}

/// `N^-1 pre mod p` of every row `(_, prime id)` with its `pre`, then the Shoup companions (W words, as bytes).
pub(crate) fn scale_bytes<W: DevWord>(primes: &[u64], n: usize, rows: &[(u32, i32)], pre: &[u64]) -> Vec<u8> {
    let (v, s): (Vec<W>, Vec<W>) = rows
        .iter()
        .zip(pre)
        .map(|(&(_, t), &pre)| {
            let p = primes[t as usize];
            let c = pc_core::modmul::shoup(W::from_u64(mulmod(invmod(n as u64 % p, p), pre, p)), W::from_u64(p));
            (c.w, c.w_prime)
        })
        .unzip();
    v.iter().chain(&s).flat_map(|w| w.to_u64().to_le_bytes()[..std::mem::size_of::<W>()].to_vec()).collect()
}

fn rowlist_bytes(n: usize) -> usize {
    Arena::bytes_for::<u32>(n) + Arena::bytes_for::<i32>(n)
}

/// Arena bytes of the `LevelPlan` of `sp`.
fn level_plan_bytes<W: DevWord>(primes: &[u64], lay: &Layout, sp: &LevelSpecs) -> Result<usize> {
    let live = if md_live_on() { md_live_specs(primes, lay, sp).map_or(0, |v| v.0.len()) } else { 0 };
    let live = if live > 0 { rowlist_bytes(live) + Arena::bytes_for::<u8>(2 * live * std::mem::size_of::<W>()) } else { 0 };
    Ok(live
        + rowlist_bytes(sp.intt.len())
        + Arena::bytes_for::<u32>(sp.intt_src.len())
        + Arena::bytes_for::<u32>(sp.ks_rows.len())
        + Arena::bytes_for::<u8>(2 * sp.intt.len() * std::mem::size_of::<W>())
        + BconvPlan::bytes::<W>(primes, &sp.modup)?
        + rowlist_bytes(sp.modup_ntt.len())
        + BconvPlan::bytes::<W>(primes, &sp.moddown)?)
}

/// Arena bytes of `custom_level`.
pub fn custom_level_bytes<W: DevWord>(chain: &Chain, lay: &Layout, top: usize, k_max: usize, digs: Vec<Vec<usize>>, specials: Vec<usize>) -> Result<usize> {
    level_plan_bytes::<W>(&chain.primes(), lay, &level_specs_with(chain, lay, top, k_max, digs, specials))
}

/// Key-switching plans of every level for `k_max` ciphertexts (setup; MemPlan section "ks.plans").
pub struct KsPlans<'a> {
    /// By limb top, from `first` on.
    levels: Vec<LevelPlan<'a>>,
    first: usize,
    /// prime id -> digit (Q ids), -1 for special ids.
    digit_of: ConstBuf<'a, i32>,
    /// 0..rows (key expansion row list).
    ids: ConstBuf<'a, i32>,
    /// The ModDown INTT's last-pass scales over the special rows, `N^-1 pre_j mod p_j` (pre_j over P, then over P'):
    /// one entry per row of the context's span-P tables (period kp), then the Shoup companions, W words each.
    /// (the set's size, its table): P, the plans' shorter set, then each `LowP` tier's
    md_scale: Vec<(usize, ConstBuf<'a, u8>)>,
    pub k_max: usize,
    pub dnum: usize,
    pub lay: Layout,
    pub method: KeySwitch,
    /// Rotations at some limb tops over fewer special primes, by top (`add_low`).
    low: BTreeMap<usize, LowPlans<'a>>,
    /// ModUps of several ciphertexts in one launch per stage at the one-digit tops (`add_groups`).
    groups: BTreeMap<usize, GroupPlan<'a>>,
}

/// The ModUp of up to `g` one-digit polynomials held in separate buffers (`modup_group`), packed: polynomial c's
/// coefficient rows at `c (top + 1)` of the coefficient workspace, its special rows at `c kp` of the digit workspace (its
/// own limbs are read from the input), so a workspace of one ciphertext holds a whole group.
struct GroupPlan<'a> {
    g: usize,
    kp: usize,
    intt: RowList<'a>,
    intt_scale: ConstBuf<'a, u8>,
    modup: BconvPlan<'a>,
    ntt: RowList<'a>,
    /// Products a 64-bit sum takes between reductions (`KsPairsArgs::every`).
    every: usize,
}

/// `GroupPlan`'s host tables from a level's: (INTT rows, their pre factors, conversions, NTT rows); None when the level
/// has more than one digit or its special primes are not the first ids past Q.
#[allow(clippy::type_complexity)]
fn group_specs(lay: &Layout, sp: &LevelSpecs, g: usize) -> Option<(Vec<(u32, i32)>, Vec<u64>, Vec<JobSpec>, Vec<(u32, i32)>)> {
    let rows = sp.modup.first()?.src.len();
    let ids = &sp.ks_rows[rows.min(sp.ks_rows.len())..];
    if sp.ndig != 1 || ids.len() != sp.kp || ids.iter().enumerate().any(|(i, &t)| t as usize != lay.nq + i) {
        return None;
    }
    let (mut intt, mut pre, mut jobs, mut ntt) = (vec![], vec![], vec![], vec![]);
    for c in 0..g {
        for t in 0..rows {
            intt.push(((c * rows + t) as u32, t as i32));
            pre.push(sp.intt_pre[t]);
        }
        let dst = (c * sp.kp) as u32;
        jobs.push(JobSpec { src_off: (c * rows) as u32, dst_off: dst, tgt: ids.iter().enumerate().map(|(i, &t)| (i as u32, t)).collect(), ..sp.modup[0].clone() });
        ntt.extend(ids.iter().enumerate().map(|(i, &t)| (dst + i as u32, t as i32)));
    }
    Some((intt, pre, jobs, ntt))
}

/// One limb top's plans over the special primes of its level keys (`KskShape::low`), the scalars they point at.
struct LowPlans<'a> {
    plans: Box<KsPlans<'a>>,
    _scalars: [ConstBuf<'a, u8>; 2],
}

/// `level_specs` of `top` over the first `kp` special primes, for a P' close to the digit: exact conversions (the fast
/// ones' overflow multiples of the digit would be multiplied by the key's noise over a small P').
fn low_specs(chain: &Chain, lay: &Layout, top: usize, k_max: usize, kp: usize) -> LevelSpecs {
    let mut sp = level_specs(chain, lay, top, k_max, Some(kp));
    sp.modup.iter_mut().chain(&mut sp.moddown).for_each(|j| j.exact = true);
    sp
}

impl<'a> KsPlans<'a> {
    /// Arena bytes of the plans of `chain` at words `W` for `k_max` ciphertexts.
    pub fn bytes<W: DevWord>(chain: &Chain, k_max: usize) -> Result<usize> {
        Self::bytes_with::<W>(chain, k_max, Layout::from_chain(chain).nq, None)
    }
    /// Arena bytes of `new_ps`'s plans.
    pub fn bytes_ps<W: DevWord>(chain: &Chain, k_max: usize, ps_top: usize, kp: usize) -> Result<usize> {
        Self::bytes_with::<W>(chain, k_max, ps_top + 1, Some(kp))
    }
    fn bytes_with<W: DevWord>(chain: &Chain, k_max: usize, ntops: usize, ps: Option<usize>) -> Result<usize> {
        let lay = Layout::from_chain(chain);
        let primes = chain.primes();
        let mut b = 2 * Arena::bytes_for::<i32>(lay.rows());
        for top in 0..ntops {
            b += level_plan_bytes::<W>(&primes, &lay, &level_specs(chain, &lay, top, k_max, ps))?;
        }
        b += (2 + chain.low.len()) * Arena::bytes_for::<u8>(2 * 2 * k_max * lay.kp * std::mem::size_of::<W>());
        Ok(b)
    }

    pub fn new<W: DevWord, M: DevStrategy<W>, S: Lane>(arena: &'a Arena, s: &Stream<S>, ctx: &Context<'_, W, M>, k_max: usize) -> Result<Self> {
        Self::new_with(arena, s, ctx, k_max, ctx.lay.nq, None)
    }
    /// Plans of the levels `0..=ps_top` with every key switch over P' (the first `Chain::p_sparse` special primes; keys
    /// of `KskShape::stc_ps`): a lean chain's StC-first input stages, whose single-prime levels P' covers by > 100 bits.
    pub fn new_ps<W: DevWord, M: DevStrategy<W>, S: Lane>(arena: &'a Arena, s: &Stream<S>, ctx: &Context<'_, W, M>, k_max: usize, ps_top: usize, kp: usize) -> Result<Self> {
        if ps_top >= ctx.lay.nq || kp == 0 || kp > ctx.chain.p_sparse {
            return Err(shape("KsPlans::new_ps", format!("top {ps_top} over {kp} special primes")));
        }
        Self::new_with(arena, s, ctx, k_max, ps_top + 1, Some(kp))
    }
    fn new_with<W: DevWord, M: DevStrategy<W>, S: Lane>(arena: &'a Arena, s: &Stream<S>, ctx: &Context<'_, W, M>, k_max: usize, ntops: usize, ps: Option<usize>) -> Result<Self> {
        let chain = &ctx.chain;
        let lay = ctx.lay;
        if k_max == 0 || k_max > ctx.k_max {
            return Err(Error::Mem { knob: "MemCfg::k_max", value: k_max, msg: format!("ks plans for {k_max} cts, context row tables cover {}", ctx.k_max) });
        }
        let specs: Vec<(usize, LevelSpecs)> = (0..ntops).map(|top| (top, level_specs(chain, &lay, top, k_max, ps))).collect();
        // [P, the plans' shorter set: P' (the bottom), or new_ps's prefix (its levels above the bottom)]
        let mut sets = vec![lay.kp, ps.unwrap_or(chain.p_sparse).min(lay.kp)];
        sets.extend(chain.low.iter().map(|l| l.1));
        Self::build(arena, s, ctx, k_max, &specs, &sets)
    }
    /// The plans of consecutive levels from their specs; `sets`: the special-set sizes they switch over.
    fn build<W: DevWord, M: DevStrategy<W>, S: Lane>(arena: &'a Arena, s: &Stream<S>, ctx: &Context<'_, W, M>, k_max: usize, specs: &[(usize, LevelSpecs)], sets: &[usize]) -> Result<Self> {
        let chain = &ctx.chain;
        let lay = ctx.lay;
        let primes = chain.primes();
        let mut levels = Vec::with_capacity(specs.len());
        for (_, sp) in specs {
            levels.push(LevelPlan {
                up_one: job_shape(&sp.modup, &sp.intt, &sp.modup_ntt),
                md_live: match md_live_specs(&primes, &lay, sp).filter(|_| md_live_on()) {
                    Some((rows, pre)) => Some((RowList::new(arena, s, &rows)?, ConstBuf::new(arena, "ks.plans", s, &scale_bytes::<W>(&primes, lay.n, &rows, &pre))?)),
                    None => None,
                },
                ndig: sp.ndig,
                kp: sp.kp,
                intt: RowList::new(arena, s, &sp.intt)?,
                intt_src: ConstBuf::new(arena, "ks.plans", s, &sp.intt_src)?,
                intt_scale: ConstBuf::new(arena, "ks.plans", s, &intt_scale_bytes::<W>(&primes, lay.n, &sp))?,
                modup: BconvPlan::new::<S, W>(arena, s, &primes, &sp.modup)?,
                modup_ntt: RowList::new(arena, s, &sp.modup_ntt)?,
                mu_rows: sp.mu_rows,
                ks_rows: ConstBuf::new(arena, "ks.plans", s, &sp.ks_rows)?,
                moddown: BconvPlan::new::<S, W>(arena, s, &primes, &sp.moddown)?,
                scal: None,
            });
        }
        let digit_of: Vec<i32> = (0..lay.rows()).map(|t| chain.digit_of(t).map(|d| d as i32).unwrap_or(-1)).collect();
        let ids: Vec<i32> = (0..lay.rows() as i32).collect();
        let md = |np: usize| -> Vec<u8> {
            // specials 0..np (P' = the first p_sparse); rows past np keep N^-1 (their conversion does not read them)
            let sp: Vec<u64> = (0..lay.kp).map(|j| primes[lay.nq + j]).collect();
            let pre = pre_factors(&sp[..np]);
            let (v, w): (Vec<W>, Vec<W>) = (0..2 * k_max * lay.kp)
                .map(|e| {
                    let j = e % lay.kp;
                    let p = sp[j];
                    let c = pc_core::modmul::shoup(W::from_u64(mulmod(invmod(lay.n as u64 % p, p), if j < np { pre[j] } else { 1 }, p)), W::from_u64(p));
                    (c.w, c.w_prime)
                })
                .unzip();
            v.iter().chain(&w).flat_map(|x| x.to_u64().to_le_bytes()[..std::mem::size_of::<W>()].to_vec()).collect()
        };
        let md_scale = sets.iter().map(|&k| Ok((k, ConstBuf::new(arena, "ks.plans", s, &md(k))?))).collect::<Result<Vec<_>>>()?;
        Ok(KsPlans {
            levels,
            first: 0,
            digit_of: ConstBuf::new(arena, "ks.plans", s, &digit_of)?,
            ids: ConstBuf::new(arena, "ks.plans", s, &ids)?,
            md_scale,
            k_max,
            dnum: chain.dnum(),
            lay,
            method: KeySwitch::of(chain),
            low: BTreeMap::new(),
            groups: BTreeMap::new(),
        })
    }

    /// The specs of every top `add_groups` covers: the shared levels', then the level keys' at `low` tops.
    fn group_levels(chain: &Chain, lay: &Layout, low: &[usize]) -> Result<Vec<(usize, bool, LevelSpecs)>> {
        let one = |t: usize| (0..=t).all(|x| chain.digit_of(x) == chain.digit_of(0));
        let mut v: Vec<(usize, bool, LevelSpecs)> = (0..lay.nq).filter(|&t| one(t)).map(|t| (t, false, level_specs(chain, lay, t, 1, None))).collect();
        for &t in low.iter().filter(|&&t| one(t)) {
            let kp = crate::keys::KskShape::low(chain, t).ok_or_else(|| shape("KsPlans::add_groups", format!("no level key shape at top {t}")))?.kp;
            v.push((t, true, low_specs(chain, lay, t, 1, kp)));
        }
        Ok(v)
    }
    /// Arena bytes of `add_groups`.
    pub fn group_bytes<W: DevWord>(chain: &Chain, g: usize, low: &[usize]) -> Result<usize> {
        let lay = Layout::from_chain(chain);
        let primes = chain.primes();
        let mut b = 0;
        for (_, _, sp) in Self::group_levels(chain, &lay, low)? {
            let Some((intt, _, jobs, ntt)) = group_specs(&lay, &sp, g) else { continue };
            b += rowlist_bytes(intt.len()) + rowlist_bytes(ntt.len()) + Arena::bytes_for::<u8>(2 * intt.len() * std::mem::size_of::<W>()) + BconvPlan::bytes::<W>(&primes, &jobs)?;
        }
        Ok(b)
    }
    /// Plans of `modup_group` for up to `g` polynomials at every one-digit top, over the shared and (tops `low`, after
    /// `add_low`) the level keys' special primes. Setup only.
    pub fn add_groups<W: DevWord, M: DevStrategy<W>, S: Lane>(&mut self, arena: &'a Arena, s: &Stream<S>, ctx: &Context<'_, W, M>, g: usize, low: &[usize]) -> Result<()> {
        let primes = ctx.chain.primes();
        let m = primes.iter().max().copied().unwrap_or(2) as u128;
        let every = (((1u128 << 64) - m) / ((m - 1) * (m - 1))).clamp(1, pc_kernels::PAIRS_MAX as u128) as usize;
        for (top, lowp, sp) in Self::group_levels(&ctx.chain, &ctx.lay, low)? {
            let Some((intt, pre, jobs, ntt)) = group_specs(&ctx.lay, &sp, g) else { continue };
            let plan = GroupPlan {
                g,
                kp: sp.kp,
                intt: RowList::new(arena, s, &intt)?,
                intt_scale: ConstBuf::new(arena, "ks.plans", s, &scale_bytes::<W>(&primes, ctx.lay.n, &intt, &pre))?,
                modup: BconvPlan::new::<S, W>(arena, s, &primes, &jobs)?,
                ntt: RowList::new(arena, s, &ntt)?,
                every,
            };
            if !lowp {
                self.groups.insert(top, plan);
            } else if let Some(l) = self.low.get_mut(&top) {
                l.plans.groups.insert(top, plan);
            }
        }
        Ok(())
    }
    /// Special primes of the group plan at `top`.
    pub(crate) fn group_kp(&self, top: usize) -> usize {
        self.groups.get(&top).map_or(0, |p| p.kp)
    }
    /// The polynomials one `modup_group` takes at `top` with these workspaces (0: no group plan there).
    pub(crate) fn group_max<W: DevWord>(&self, top: usize, coef: &DBuf<'_, Compute, W>, digits: &DBuf<'_, Compute, W>) -> usize {
        let n = self.lay.n;
        self.groups.get(&top).map_or(0, |p| p.g.min(coef.len() / ((top + 1) * n)).min(digits.len() / (p.kp * n)))
    }

    /// Arena bytes of `add_low`.
    pub fn low_bytes<W: DevWord>(chain: &Chain, k_max: usize, tops: &[usize]) -> Result<usize> {
        let lay = Layout::from_chain(chain);
        let primes = chain.primes();
        let w = std::mem::size_of::<W>();
        let mut b = 0;
        for &top in tops {
            let sh = crate::keys::KskShape::low(chain, top).ok_or_else(|| shape("KsPlans::add_low", format!("no level key shape at top {top}")))?;
            b += level_plan_bytes::<W>(&primes, &lay, &low_specs(chain, &lay, top, k_max, sh.kp))?;
            b += 2 * Arena::bytes_for::<i32>(lay.rows()) + Arena::bytes_for::<u8>(4 * k_max * lay.kp * w) + 2 * Arena::bytes_for::<u8>(2 * lay.rows() * w);
        }
        Ok(b)
    }
    /// Plans for rotations at each limb top of `tops` over the special primes of its level keys (`KskShape::low`): the
    /// ModUp, inner product and ModDown lose the rows of the other special primes. Setup only.
    pub fn add_low<W: DevWord, M: DevStrategy<W>, S: Lane>(&mut self, arena: &'a Arena, s: &Stream<S>, ctx: &Context<'_, W, M>, tops: &[usize]) -> Result<()> {
        let chain = &ctx.chain;
        let primes = chain.primes();
        for &top in tops {
            let kp = crate::keys::KskShape::low(chain, top).ok_or_else(|| shape("KsPlans::add_low", format!("no level key shape at top {top}")))?.kp;
            let table = |inv: bool| -> Result<ConstBuf<'a, u8>> {
                let v: Vec<u64> = (0..primes.len())
                    .map(|t| {
                        let q = primes[t];
                        let p = if t < chain.q.len() { chain.p[..kp].iter().fold(1 % q, |a, &x| mulmod(a, x % q, q)) } else { 0 };
                        if inv && p != 0 { invmod(p, q) } else { p }
                    })
                    .collect();
                let (a, b): (Vec<W>, Vec<W>) = v.iter().zip(&primes).map(|(&x, &q)| { let c = pc_core::modmul::shoup(W::from_u64(x), W::from_u64(q)); (c.w, c.w_prime) }).unzip();
                let bytes: Vec<u8> = a.iter().chain(&b).flat_map(|w| w.to_u64().to_le_bytes()[..std::mem::size_of::<W>()].to_vec()).collect();
                Ok(ConstBuf::new(arena, "ks.plans", s, &bytes)?)
            };
            let (pm, pi) = (table(false)?, table(true)?);
            let at = |b: &ConstBuf<'a, u8>| [b.vptr(), (b.vptr() as *const W).wrapping_add(primes.len()) as *const c_void];
            let ([a, b], [c, d]) = (at(&pm), at(&pi));
            let mut plans = Self::build(arena, s, ctx, self.k_max, &[(top, low_specs(chain, &ctx.lay, top, self.k_max, kp))], &[kp])?;
            plans.levels[0].scal = Some([a, b, c, d]);
            plans.first = top;
            self.low.insert(top, LowPlans { plans: Box::new(plans), _scalars: [pm, pi] });
        }
        Ok(())
    }
    /// The plans of `add_low` at `top`.
    pub fn low(&self, top: usize) -> Option<&KsPlans<'a>> {
        self.low.get(&top).map(|l| &*l.plans)
    }

    /// `md_scale` of a level's special set (P, P', a `LowP` tier's): values and Shoup companions.
    fn md_scale_ptrs<W: DevWord>(&self, lv: &LevelPlan<'_>) -> (*const c_void, *const c_void) {
        let t = self.md_scale.iter().find(|(k, _)| *k == lv.kp).map_or(&self.md_scale[self.md_scale.len().min(2) - 1].1, |(_, t)| t);
        let v = t.vptr();
        (v, (v as *const W).wrapping_add(2 * self.k_max * self.lay.kp) as *const c_void)
    }

    pub(crate) fn level(&self, top: usize) -> Result<&LevelPlan<'a>> {
        top.checked_sub(self.first).and_then(|i| self.levels.get(i)).ok_or_else(|| shape("ks level", format!("top {top} outside the plans' {} + {}", self.first, self.levels.len())))
    }
    /// Live digits at `top`.
    pub fn ndig(&self, top: usize) -> Result<usize> {
        Ok(self.level(top)?.ndig)
    }
    /// `P^-1 mod q` (value, Shoup) of the special set these plans switch over at `top`.
    pub(crate) fn p_inv<W: DevWord, M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, top: usize) -> Result<[*const c_void; 2]> {
        let [_, _, v, sv] = level_scalars(ctx, self.level(top)?);
        Ok([v, sv])
    }
    pub(crate) fn check_k(&self, k: usize) -> Result<()> {
        if k == 0 || k > self.k_max {
            return Err(Error::Mem { knob: "MemCfg::k_max", value: k, msg: format!("key switch of {k} cts, plans cover 1..={}", self.k_max) });
        }
        Ok(())
    }
}

// ── element-wise helpers over ciphertext views ───────────────────────────────────────────────────────────────────

/// A view of ciphertexts (or one polynomial of each) inside some buffer: base pointer + strides (words).
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub base: *mut c_void,
    pub ct_stride: u64,
    pub part_stride: u64,
}

impl View {
    /// Ciphertexts from `first` on of `b` (callers check the range with `check_cts`).
    pub fn of<W: DevWord>(b: &CtBuf<'_, Compute, W>, first: usize) -> View {
        let lay = b.lay;
        View {
            base: (b.buf.dptr() as *mut W).wrapping_add(first * lay.ct_words()) as *mut c_void,
            ct_stride: lay.ct_words() as u64,
            part_stride: lay.poly_words() as u64,
        }
    }
    /// Polynomial `part` of each ciphertext of the view.
    pub fn part<W>(self, part: usize) -> View {
        View { base: (self.base as *mut W).wrapping_add(part * self.part_stride as usize) as *mut c_void, ..self }
    }
    pub fn r(self) -> PolyRef {
        PolyRef { base: self.base, ct_stride: self.ct_stride, part_stride: self.part_stride }
    }
}

pub(crate) fn check_cts<W: DevWord>(b: &CtBuf<'_, Compute, W>, first: usize, k: usize, what: &'static str) -> Result<()> {
    if first + k > b.k {
        return Err(shape(what, format!("cts [{first}, {}) of a {}-ct buffer", first + k, b.k)));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ew {
    Add,
    Copy,
    /// out = (a - b) c (c by prime id with its Shoup companions: a ModDown epilogue's P^-1, `KsPlans::p_inv`)
    SubMul([*const c_void; 2]),
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn ew<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    kind: Ew,
    out: View,
    a: View,
    b: Option<View>,
    rs: RowSet,
    k: usize,
    nparts: usize,
) -> Result<()> {
    let (f, name, sc, scs) = match kind {
        Ew::Add => (ctx.table.ew_add, "ew_add", std::ptr::null(), std::ptr::null()),
        Ew::Copy => (ctx.table.ew_copy, "ew_copy", std::ptr::null(), std::ptr::null()),
        Ew::SubMul([v, sv]) => (ctx.table.ew_sub_mul, "ew_sub_mul", v, sv),
    };
    let args = EwArgs { out: out.r(), a: a.r(), b: b.unwrap_or(a).r(), rs, sc, scs, pr: ctx.pr(), k: k as i32, nparts: nparts as i32, sub: 0, zero_p: 0 };
    // SAFETY: views are inside live compute-lane buffers of the context's layout (callers check the ciphertext
    // ranges); out aliasing a or b is element-wise safe
    launch_result(name, unsafe { f(&args, s.raw()) })?;
    Ok(())
}

/// `out[i] = a[i] (+ b[i]) (+ c[i])` over Q rows `0..nrows` of polynomials given by pointer (`ew_many`; a null b / c
/// is skipped, out may alias its own sources): one launch per `EWM_MAX` polynomials.
pub(crate) fn ew_many<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, polys: &[[*const c_void; 4]], nrows: usize) -> Result<()> {
    for ch in polys.chunks(pc_kernels::EWM_MAX) {
        let nul = [std::ptr::null::<c_void>(); pc_kernels::EWM_MAX];
        let mut a = pc_kernels::EwManyArgs { out: [std::ptr::null_mut(); pc_kernels::EWM_MAX], a: nul, b: nul, c: nul, pr: ctx.pr(), n: ch.len() as i32, nrows: nrows as i32 };
        for (i, p) in ch.iter().enumerate() {
            (a.out[i], a.a[i], a.b[i], a.c[i]) = (p[0] as *mut c_void, p[1], p[2], p[3]);
        }
        // SAFETY: rows 0..nrows of polynomials inside live compute-lane buffers (the callers' views)
        launch_result("ew_many", unsafe { (ctx.table.ew_many)(&a, s.raw()) })?;
    }
    Ok(())
}

/// `out[i] = (a[i] - b[i]) * t` over Q rows `0..nrows` of polynomials `[out, a, b]` given by pointer (`submul_many`;
/// `t` = one table of `nrows` rows, out may alias a or b): one launch per `EWM_MAX` polynomials.
pub(crate) fn submul_many<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, polys: &[[*const c_void; 3]], t: *const c_void, nrows: usize) -> Result<()> {
    for ch in polys.chunks(pc_kernels::EWM_MAX) {
        let nul = [std::ptr::null::<c_void>(); pc_kernels::EWM_MAX];
        let mut a = pc_kernels::SubMulManyArgs { out: [std::ptr::null_mut(); pc_kernels::EWM_MAX], a: nul, b: nul, t, pr: ctx.pr(), n: ch.len() as i32, nrows: nrows as i32 };
        for (i, p) in ch.iter().enumerate() {
            (a.out[i], a.a[i], a.b[i]) = (p[0] as *mut c_void, p[1], p[2]);
        }
        // SAFETY: rows 0..nrows of polynomials inside live compute-lane buffers (the callers' views) and of the table
        launch_result("submul_many", unsafe { (ctx.table.submul_many)(&a, s.raw()) })?;
    }
    Ok(())
}

// ── the three steps ──────────────────────────────────────────────────────────────────────────────────────────────

/// ModUp of polynomial `part` of ciphertexts `[first, first + k)` of `x` (live rows 0..=top) into `ks.digits`.
#[allow(clippy::too_many_arguments)]
pub fn modup<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &mut KsWork<'_, W>,
    coef: &mut DBuf<'_, Compute, W>,
    x: &CtBuf<'_, Compute, W>,
    first: usize,
    k: usize,
    part: usize,
    top: usize,
) -> Result<()> {
    check_cts(x, first, k, "ks modup")?;
    modup_from(ctx, s, plans, ks, coef, View::of(x, first).part::<W>(part), k, top)
}

/// ModUp of the k polynomials of `src` (one part of k ciphertexts of the ciphertext layout, or of one ciphertext:
/// rows 0..=top, evaluation form): the INTT reads them in place of a copy into `coef` (out-of-place first pass).
#[allow(clippy::too_many_arguments)]
pub fn modup_from<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &mut KsWork<'_, W>,
    coef: &mut DBuf<'_, Compute, W>,
    src: View,
    k: usize,
    top: usize,
) -> Result<()> {
    plans.check_k(k)?;
    let lay = ctx.lay;
    if coef.len() < k * lay.poly_words() {
        return Err(shape("ks modup", format!("coefficient workspace holds {} words, {k} polys needed (MemPlan::bconv_work)", coef.len())));
    }
    let cw = lay.ct_words() as u64;
    let m = if k > 1 { (src.ct_stride / cw) as usize } else { 1 };
    if k > 1 && (src.ct_stride % cw != 0 || m == 0 || m > SRC_STRIDES) {
        return Err(shape("ks modup", format!("k > 1 sources must be 1..={SRC_STRIDES} ciphertext layouts apart")));
    }
    let lv = plans.level(top)?;
    let soff = lv.intt_src.dptr().wrapping_add((m - 1) * plans.k_max * (top + 1));
    let src = ntt::Src { base: src.base, soff, n: 1, stride: 0 };
    if modup_one(ctx, s, lv, ks, coef, Some(src), k, top)? {
        return Ok(());
    }
    ntt::inverse_rows_prefix_scaled(ctx, s, coef, &lv.intt, k * (top + 1), Some(src), lv.scale_ptrs::<W>())?;
    modup_tail(ctx, s, lv, ks, coef, k)
}

/// ModUp when rows 0..=top of the k polynomials already sit in `coef` (`[c][row][N]`, evaluation form).
pub fn modup_coef_ready<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &mut KsWork<'_, W>,
    coef: &mut DBuf<'_, Compute, W>,
    k: usize,
    top: usize,
) -> Result<()> {
    plans.check_k(k)?;
    let lv = plans.level(top)?;
    if modup_one(ctx, s, lv, ks, coef, None, k, top)? {
        return Ok(());
    }
    ntt::inverse_rows_prefix_scaled(ctx, s, coef, &lv.intt, k * (top + 1), None, lv.scale_ptrs::<W>())?;
    modup_tail(ctx, s, lv, ks, coef, k)
}

/// A key-switching level plan over a custom digit partition of rows 0..=top and special set (the level keys,
/// whose special modulus takes the Q primes idle above the level), for `k_max` ciphertexts.
pub fn custom_level<'a, W: DevWord, M: DevStrategy<W>, S: Lane>(arena: &'a Arena, s: &Stream<S>, ctx: &Context<'_, W, M>, top: usize, k_max: usize, digs: Vec<Vec<usize>>, specials: Vec<usize>) -> Result<LevelPlan<'a>> {
    let chain = &ctx.chain;
    let lay = ctx.lay;
    let primes = chain.primes();
    let sp = level_specs_with(chain, &lay, top, k_max, digs, specials);
    Ok(LevelPlan {
        up_one: job_shape(&sp.modup, &sp.intt, &sp.modup_ntt),
        md_live: match md_live_specs(&primes, &lay, &sp).filter(|_| md_live_on()) {
            Some((rows, pre)) => Some((RowList::new(arena, s, &rows)?, ConstBuf::new(arena, "ks.plans", s, &scale_bytes::<W>(&primes, lay.n, &rows, &pre))?)),
            None => None,
        },
        ndig: sp.ndig,
        kp: sp.kp,
        intt: RowList::new(arena, s, &sp.intt)?,
        intt_src: ConstBuf::new(arena, "ks.plans", s, &sp.intt_src)?,
        intt_scale: ConstBuf::new(arena, "ks.plans", s, &intt_scale_bytes::<W>(&primes, lay.n, &sp))?,
        modup: BconvPlan::new::<S, W>(arena, s, &primes, &sp.modup)?,
        modup_ntt: RowList::new(arena, s, &sp.modup_ntt)?,
        mu_rows: sp.mu_rows,
        ks_rows: ConstBuf::new(arena, "ks.plans", s, &sp.ks_rows)?,
        moddown: BconvPlan::new::<S, W>(arena, s, &primes, &sp.moddown)?,
        scal: None,
    })
}

/// `modup_from` with a given level plan (`custom_level`, built for `k_max` = `plans.k_max`).
#[allow(clippy::too_many_arguments)]
pub fn modup_from_level<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, plans: &KsPlans<'_>, lv: &LevelPlan<'_>, ks: &mut KsWork<'_, W>, coef: &mut DBuf<'_, Compute, W>, src: View, k: usize, top: usize) -> Result<()> {
    plans.check_k(k)?;
    let cw = ctx.lay.ct_words() as u64;
    let m = if k > 1 { (src.ct_stride / cw) as usize } else { 1 };
    let soff = lv.intt_src.dptr().wrapping_add((m - 1) * plans.k_max * (top + 1));
    let src = ntt::Src { base: src.base, soff, n: 1, stride: 0 };
    if modup_one(ctx, s, lv, ks, coef, Some(src), k, top)? {
        return Ok(());
    }
    ntt::inverse_rows_prefix_scaled(ctx, s, coef, &lv.intt, k * (top + 1), Some(src), lv.scale_ptrs::<W>())?;
    modup_tail(ctx, s, lv, ks, coef, k)
}

impl LevelPlan<'_> {
    pub fn ndig(&self) -> usize {
        self.ndig
    }
}

/// The whole ModUp in one launch (`ntt::conv_ntt`) when its shape allows and PC_TUNE_CNTT or PC_TUNE_SLAB asks for it; false: not launched.
#[allow(clippy::too_many_arguments)]
fn modup_one<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, lv: &LevelPlan<'_>, ks: &mut KsWork<'_, W>, coef: &mut DBuf<'_, Compute, W>, src: Option<ntt::Src>, k: usize, top: usize) -> Result<bool> {
    let jobs = k * lv.ndig;
    let (ni, nf, n) = (k * (top + 1), k * lv.mu_rows, ctx.lay.n);
    let Some((ns, nt, even)) = lv.up_one.filter(|&(ns, nt, even)| if even { ntt::one_launch(ctx, false, jobs, ns, nt) } else { ntt::one_launch_uneven(ctx, ns, nf) }) else { return Ok(false) };
    if (even && (ni != jobs * ns || nf != jobs * nt)) || nf > lv.modup_ntt.len() || lv.intt.span_limbs * n > coef.len() || lv.modup_ntt.span_limbs * n > ks.digits.len() {
        return Ok(false); // the separate launches name the fault
    }
    let inv = (coef.vptr_mut(), lv.intt.first(ni));
    let fwd = (ks.digits.vptr_mut(), lv.modup_ntt.first(nf));
    let mid = if even { ntt::Mid::Conv(&lv.modup) } else { ntt::Mid::Uneven(&lv.modup, ns, nt) };
    ntt::conv_ntt(ctx, s, inv, src, Some(lv.scale_ptrs::<W>()), mid, fwd, None, jobs)
}

/// The ModUp after its INTT: conversion of every live digit, NTT of the targets.
fn modup_tail<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, lv: &LevelPlan<'_>, ks: &mut KsWork<'_, W>, coef: &DBuf<'_, Compute, W>, k: usize) -> Result<()> {
    lv.modup.run_prefix(ctx, s, coef, 0, &mut ks.digits, 0, k * lv.ndig)?;
    ntt::transform_rows_prefix(ctx, s, Dir::Forward, &mut ks.digits, &lv.modup_ntt, k * lv.mu_rows)
}

/// The ModUps of `k` one-digit polynomials, polynomial c's rows 0..=top at `base + soff[c (top + 1) + t] N` (evaluation
/// form, separate buffers), in one launch per stage: the special rows, packed (`GroupPlan`), in `ks.digits`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn modup_group<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &mut KsWork<'_, W>,
    coef: &mut DBuf<'_, Compute, W>,
    base: *const c_void,
    soff: *const u32,
    k: usize,
    top: usize,
) -> Result<()> {
    let p = plans.groups.get(&top).filter(|p| k <= p.g).ok_or_else(|| shape("ks modup_group", format!("no plan for {k} polynomials at top {top}")))?;
    let v = p.intt_scale.vptr();
    let scale = (v, (v as *const W).wrapping_add(p.intt.len()) as *const c_void);
    let n = ctx.lay.n;
    if ntt::one_launch(ctx, false, k, top + 1, p.kp) && p.intt.span_limbs * n <= coef.len() && p.ntt.span_limbs * n <= ks.digits.len() {
        let inv = (coef.vptr_mut(), p.intt.first(k * (top + 1)));
        let fwd = (ks.digits.vptr_mut(), p.ntt.first(k * p.kp));
        if ntt::conv_ntt(ctx, s, inv, Some(ntt::Src { base, soff, n: 1, stride: 0 }), Some(scale), ntt::Mid::Conv(&p.modup), fwd, None, k)? {
            return Ok(());
        }
    }
    ntt::inverse_rows_prefix_scaled(ctx, s, coef, &p.intt, k * (top + 1), Some(ntt::Src { base, soff, n: 1, stride: 0 }), scale)?;
    p.modup.run_prefix(ctx, s, coef, 0, &mut ks.digits, 0, k)?;
    ntt::transform_rows_prefix(ctx, s, Dir::Forward, &mut ks.digits, &p.ntt, k * p.kp)
}

/// The inner products of a `modup_group` (its first `pairs.len()` polynomials, in order), pair j under its own key, summed
/// into the extended ciphertext at `out` (`acc`: onto it). `key`: the keys' common form (its rows are per pair), `stored`: their `a` is read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dot_pairs<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &KsWork<'_, W>,
    pairs: &[pc_kernels::KsPair],
    key: KeyForm,
    stored: bool,
    top: usize,
    rows: DotRows,
    out: *mut c_void,
    acc: bool,
) -> Result<()> {
    let p = plans.groups.get(&top).filter(|p| !pairs.is_empty() && pairs.len() <= p.g.min(pc_kernels::PAIRS_MAX)).ok_or_else(|| shape("ks dot_pairs", format!("no plan for {} pairs at top {top}", pairs.len())))?;
    let lv = plans.level(top)?;
    let lay = ctx.lay;
    let (rows, nrows) = dot_rows(lv, top, rows)?;
    let [pm, pms, _, _] = level_scalars(ctx, lv);
    let mut a = pc_kernels::KsPairsArgs {
        // special row t of polynomial 0 sits at limb t - nq
        modup: (ks.digits.vptr() as *const W).wrapping_sub(lay.nq * lay.n) as *const c_void,
        out0: out,
        out1: (out as *mut W).wrapping_add(lay.poly_words()) as *mut c_void,
        rows,
        pmod: pm,
        pmods: pms,
        pr: ctx.pr(),
        mu_stride: (p.kp * lay.n) as u64,
        key: pc_kernels::KeyTab {
            row_words: key.row_words as u64,
            bits: key.bits as i32,
            q_top: -1,
            nregen: if stored { pc_kernels::KEY_STORED } else { 1 },
            ..Default::default()
        },
        n: pairs.len() as i32,
        nq: lay.nq as i32,
        nrows: nrows as i32,
        acc: acc as i32,
        every: p.every as i32,
        ..Default::default()
    };
    a.pair[..pairs.len()].copy_from_slice(pairs);
    // SAFETY: the pairs' inputs are live ciphertexts of the context layout and their keys live key storage of the form
    // given; the output is the executor's extended workspace
    launch_result("ks_dot_pairs", unsafe { (ctx.table.ks_dot_pairs)(&a, s.raw()) })?;
    Ok(())
}

/// One key switch of `switch_steps`: its key and what its inner product reads and writes (`DotIo::out`: the extended
/// ciphertext, the same for every item; one ciphertext).
pub(crate) struct StepItem<'k, 'a> {
    pub group: &'k KeyGroup<'a>,
    pub key: usize,
    pub io: DotIo,
}

/// `PC_TUNE_KS_STEPS=<rows>` (default 0 = off): key switches of single ciphertexts of at most that many Q rows run in five
/// launches (pc-kernels ks_mid.cuh), each but the first starting on the blocks the one before has finished with. Same words.
pub(crate) fn steps_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_TUNE_KS_STEPS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `PC_TUNE_KS_MID=<rows>` (default 0 = off): key switches of single ciphertexts of at most that many Q rows run the last pass
/// of the digits' transforms, the inner product and the first pass of the ModDown's inverse transforms in one launch
/// (pc-kernels ks_mid.cuh), everything around it in the usual ones: nine launches for eleven to thirteen. Same words.
pub(crate) fn mid_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_TUNE_KS_MID").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// `PC_TUNE_KS_COL=<n>` (default 0 = off), with `PC_TUNE_KS_MID`: the inverse column pass, conversion and forward column pass
/// on either side of the middle in one launch too (pc-kernels ks_cols.cuh), where it takes both: five launches for nine. 1: rows
/// between the launches in plain order; 2: four by four, whole sectors for the column launch. The step flags. Same words.
fn col_flags() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("PC_TUNE_KS_COL").ok().and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(0) {
        n if n >= 2 => ks_step::COL | ks_step::TILE,
        1 => ks_step::COL,
        _ => 0,
    })
}

/// `PC_KS_EPI=1` (default 0): a product's last weighted sum (`md_epilogue`, the ModDown's with its rescale) runs in the last
/// pass of the ModDown's transform (`ntt::Epi::Lin`), with stored keys. Same words.
pub(crate) fn epi_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_KS_EPI").is_ok_and(|v| v.trim() == "1"))
}

/// Whether `switch_steps` / `modup_dot_steps` may take a key switch at `top` over these keys (they still decide).
fn steps_on<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, source: KskSource, items: &[StepItem<'_, '_>], top: usize) -> bool {
    top < steps_rows().max(mid_rows()) && ntt::lazy_u32(ctx) && source == KskSource::Cached && !items.is_empty() && items.iter().all(|i| !i.group.needs_stage() && i.group.has_a())
}

/// The ModUp of one polynomial (`c1` of the item) and its inner product over `rows` as `ks_steps` arguments; None: a shape
/// it does not take.
#[allow(clippy::too_many_arguments)]
fn step_args<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, plans: &KsPlans<'_>, ks: &mut KsWork<'_, W>, coef: &mut DBuf<'_, Compute, W>, it: &StepItem<'_, '_>, top: usize, rows: DotRows, md: pc_kernels::NttArgs) -> Result<Option<KsStepsArgs>> {
    let lv = plans.level(top)?;
    let n = ctx.lay.n;
    let Some((ns, nt, even)) = lv.up_one else { return Ok(None) };
    if lv.intt.span_limbs * n > coef.len() || lv.modup_ntt.span_limbs * n > ks.digits.len() {
        return Ok(None);
    }
    let mid = if even { ntt::Mid::Conv(&lv.modup) } else { ntt::Mid::Uneven(&lv.modup, ns, nt) };
    let src = ntt::Src { base: it.io.c1, soff: lv.intt_src.dptr(), n: 1, stride: 0 };
    let inv = (coef.vptr_mut(), lv.intt.first(top + 1));
    let fwd = (ks.digits.vptr_mut(), lv.modup_ntt.first(lv.mu_rows));
    let c = ntt::conv_args(ctx, inv, Some(src), Some(lv.scale_ptrs::<W>()), mid, fwd, None, lv.ndig);
    let mut a = dot_args(ctx, plans, ks, it.group, it.key, 1, 1, top, rows, it.io, false, 0)?;
    // dense rows by prime id, or the key's own slot order
    let mut key = pc_kernels::KeyTab { q_top: -1, nregen: pc_kernels::KEY_STORED, ..Default::default() };
    if it.group.stored {
        let tabs = it.group.tabs.as_ref().ok_or_else(|| shape("ks steps", "stored banded keys without their tables"))?;
        key = pc_kernels::KeyTab { nregen: pc_kernels::KEY_STORED, ..tabs.tab(it.key)? };
        a.key_digit_stride = key.srows as u64 * n as u64;
    }
    Ok(Some(KsStepsArgs { c, ks: KsKeyArgs { ks: a, key }, md, steps: 0, tops: 0 }))
}

/// The steps `steps` of `a`; false (only ever for `ASK`): not taken.
fn run_steps<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, a: &KsStepsArgs, steps: i32) -> Result<bool> {
    // SAFETY: `a` is built from live plan tables, workspaces and ciphertext views, each checked against its buffer by the
    // callers as for the separate launches
    match unsafe { (ctx.table.ks_steps)(&KsStepsArgs { steps, ..*a }, s.raw()) } {
        -2 if steps & ks_step::ASK != 0 => Ok(false),
        rc => launch_result("ks_steps", rc).map(|_| true).map_err(Into::into),
    }
}

/// Whether ks_cols.cuh takes the ModUps `ups` and the ModDown `down` (its FIRST step done by a MIDDLE | MD): the flags, or 0.
fn col_takes<'a, W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, ups: impl IntoIterator<Item = &'a KsStepsArgs>, down: Option<&KsStepsArgs>) -> Result<i32> {
    let f = col_flags();
    if f == 0 {
        return Ok(0);
    }
    for a in ups {
        if !run_steps(ctx, s, a, ks_step::FIRST | ks_step::SLAB | f | ks_step::ASK)? {
            return Ok(0);
        }
    }
    Ok(match down {
        Some(d) if !run_steps(ctx, s, d, ks_step::SLAB | ks_step::LAST | f | ks_step::ASK)? => 0,
        _ => f,
    })
}

/// The ModUp of `a` (`step_args`) up to its last pass, for a MIDDLE (PC_TUNE_KS_MID): inverse transform, conversion, columns;
/// `col`: `col_takes`.
fn mid_up<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, ex: &mut crate::executor::Executor<'_, W>, plans: &KsPlans<'_>, a: &KsStepsArgs, top: usize, col: i32) -> Result<()> {
    if col != 0 {
        return run_steps(ctx, &ex.compute, a, ks_step::FIRST | ks_step::SLAB | col).map(|_| ());
    }
    let lv = plans.level(top)?;
    // SAFETY: `modup_from`'s inverse transform (`step_args` checked its rows against both buffers)
    launch_result("ntt_inv", unsafe { (ctx.table.ntt_inv)(&a.c.inv, ex.compute.raw()) })?;
    lv.modup.run_prefix(ctx, &ex.compute, &ex.bconv_work, 0, &mut ex.ks.digits, 0, lv.ndig)?;
    run_steps(ctx, &ex.compute, a, ks_step::COLS).map(|_| ())
}

/// Conversion and transforms of the ModDown `down` after its MIDDLE | MD, by ks_cols.cuh (`col`: `col_takes`).
pub(crate) fn col_down<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, down: &KsStepsArgs, col: i32) -> Result<()> {
    run_steps(ctx, s, down, ks_step::SLAB | col)?;
    run_steps(ctx, s, down, ks_step::LAST | col).map(|_| ())
}

/// The last pass of `a.c.inv`, whose first one a MIDDLE | MD did.
pub(crate) fn inverse_cols<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, a: &KsStepsArgs) -> Result<()> {
    run_steps(ctx, s, a, ks_step::ICOLS).map(|_| ())
}

/// `modup_dot_steps` for the ModDown `down`, whose `inv` is (the inverse transform of its special rows and of the Q rows from `lo` on, both
/// parts of `ks.ext`), to which the Q rows from `lo` on add P `c` (one ciphertext of the layout) and, on part 0, `k` (one word
/// a row): one launch from the digits' last pass to `inv`'s first. The arguments for `inverse_cols` and 0, or for `col_down` and
/// its flags; None: nothing launched.
#[allow(clippy::too_many_arguments)]
pub(crate) fn modup_dot_tops<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, ex: &mut crate::executor::Executor<'_, W>, plans: &KsPlans<'_>, source: KskSource, it: &StepItem<'_, '_>, top: usize, lo: usize, c: View, k: *const c_void, down: &pc_kernels::ConvNttArgs) -> Result<Option<(KsStepsArgs, i32)>> {
    if top >= mid_rows() || !steps_on(ctx, source, std::slice::from_ref(it), top) || plans.level(top)?.kp != ctx.lay.kp || it.io.c0_mode != 0 || c.part_stride != it.io.part_stride {
        return Ok(None);
    }
    let md = pc_kernels::NttArgs { ex: k, ..down.inv };
    let Some(mut a) = step_args(ctx, plans, &mut ex.ks, &mut ex.bconv_work, it, top, DotRows::All, md)? else { return Ok(None) };
    (a.tops, a.ks.ks.c0) = (lo as i32 + 1, c.base);
    let mid = ks_step::MIDDLE | ks_step::MD;
    if !run_steps(ctx, &ex.compute, &a, mid | ks_step::ASK)? {
        return Ok(None);
    }
    let d = KsStepsArgs { c: *down, tops: 0, ..a };
    let col = col_takes(ctx, &ex.compute, [&a], Some(&d))?;
    ex.join_aux()?;
    mid_up(ctx, ex, plans, &a, top, col)?;
    run_steps(ctx, &ex.compute, &a, mid | (col & ks_step::TILE))?;
    Ok(Some((d, col)))
}

/// `modup_from` and `dot` over every row for one key switch, in three launches; false: nothing launched.
pub(crate) fn modup_dot_steps<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, ex: &mut crate::executor::Executor<'_, W>, plans: &KsPlans<'_>, source: KskSource, it: &StepItem<'_, '_>, top: usize) -> Result<bool> {
    if !steps_on(ctx, source, std::slice::from_ref(it), top) {
        return Ok(false);
    }
    // the digits' own transform tables stand for the unused `md`
    let none = ntt::no_rows(ctx);
    let Some(a) = step_args(ctx, plans, &mut ex.ks, &mut ex.bconv_work, it, top, DotRows::All, none)? else { return Ok(false) };
    let up = ks_step::FIRST | ks_step::SLAB;
    if top < mid_rows() {
        if !run_steps(ctx, &ex.compute, &a, ks_step::MIDDLE | ks_step::ASK)? {
            return Ok(false);
        }
        let col = col_takes(ctx, &ex.compute, [&a], None)?;
        ex.join_aux()?;
        mid_up(ctx, ex, plans, &a, top, col)?;
        return run_steps(ctx, &ex.compute, &a, ks_step::MIDDLE | (col & ks_step::TILE));
    }
    if !run_steps(ctx, &ex.compute, &a, up | ks_step::ASK)? || !run_steps(ctx, &ex.compute, &a, ks_step::MIDDLE | ks_step::ASK)? {
        return Ok(false);
    }
    ex.join_aux()?;
    run_steps(ctx, &ex.compute, &a, up)?;
    run_steps(ctx, &ex.compute, &a, ks_step::MIDDLE)
}

/// `out` (`mode`) the ModDown of the sum of the items' key switches at `top`: per item inverse rows, slab and middle, then
/// slab and forward rows of the one ModDown. The items after the first carry `KS_ACC`. `split`: the Q rows' inner products
/// of a one-digit level on aux from the start (they read no ModUp digit); needs outputs apart from every input. False:
/// nothing launched. No dot of its own is ever kept for a `Join`; those of an earlier key switch are launched first
/// (`join_aux`). Same words as `modup`, `dot` and `moddown_to` one by one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn switch_steps<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    ex: &mut crate::executor::Executor<'_, W>,
    plans: &KsPlans<'_>,
    source: KskSource,
    items: &[StepItem<'_, '_>],
    out: View,
    mode: MdOut,
    top: usize,
    split: bool,
) -> Result<bool> {
    switch_steps_epi(ctx, ex, plans, source, items, out, mode, None, top, split)
}

/// `switch_steps` with the ModDown's epilogue `epi` (onto `out`) instead of `mode`'s; PC_TUNE_KS_MID only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn switch_steps_epi<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    ex: &mut crate::executor::Executor<'_, W>,
    plans: &KsPlans<'_>,
    source: KskSource,
    items: &[StepItem<'_, '_>],
    out: View,
    mode: MdOut,
    epi: Option<ntt::Epi>,
    top: usize,
    split: bool,
) -> Result<bool> {
    let (lay, lv) = (ctx.lay, plans.level(top)?);
    let mid = top < mid_rows();
    if !steps_on(ctx, source, items, top) || !(lv.md_live.is_some() || lv.kp == lay.kp) {
        return Ok(false);
    }
    check_md_out(ctx, out, mode, "ks steps")?;
    let x = items[0].io.out;
    if items.iter().any(|i| i.io.out != x || i.io.part_stride != lay.poly_words() as u64) {
        return Err(shape("ks steps", "every item adds onto one ciphertext of the layout"));
    }
    // the ModDown's conversion and transforms, as `md_one`
    let (from, scale) = match &lv.md_live {
        Some((rows, scale)) => {
            let (rows, scale) = md_live_rows::<W>(rows, scale);
            (rows.first(2 * lv.kp), scale)
        }
        None => {
            let (e, n) = ctx.rows.by_ct(Span::P, 1)?;
            (ctx.rows.rows_at(e, n)?, plans.md_scale_ptrs::<W>(lv))
        }
    };
    let (e, n) = ctx.rows.by_ct(Span::Q { top }, 1)?;
    let to = ctx.rows.rows_at(e, n)?;
    let [_, _, sc, scs] = level_scalars(ctx, lv);
    if (epi.is_some() && !mid) || (mid && x != out.base && x as *const c_void != ex.ks.ext.buf.vptr()) {
        return Ok(false);
    }
    let epi = epi.unwrap_or(match mode.onto() {
        Some(d) => ntt::Epi::SubMulAcc { out: out.base, x, s: sc, ss: scs, d },
        None => ntt::Epi::SubMul { out: out.base, x, s: sc, ss: scs },
    });
    check_cts(&ex.ks.conv, 0, 1, "ks steps")?;
    let down = ntt::conv_args(ctx, (x, from), None, Some(scale), ntt::Mid::Conv(&lv.moddown), (ex.ks.conv.buf.vptr_mut(), to), Some(epi), 2);
    // PC_OVL_ROT=2 keeps the Q rows off aux; here they belong to the middle launch then, and nothing is left to settle
    let split = split && !mid && lv.ndig == 1 && !crate::executor::ride_rotations();
    let rows = if split { DotRows::P } else { DotRows::All };
    let mut ups = Vec::with_capacity(items.len());
    for it in items {
        match step_args(ctx, plans, &mut ex.ks, &mut ex.bconv_work, it, top, rows, down.inv)? {
            Some(a) => ups.push(a),
            None => return Ok(false),
        }
    }
    let down = KsStepsArgs { c: down, ..ups[0] };
    if mid {
        for a in &ups {
            if !run_steps(ctx, &ex.compute, a, ks_step::MIDDLE | ks_step::ASK)? {
                return Ok(false);
            }
        }
        let col = col_takes(ctx, &ex.compute, &ups, Some(&down))?;
        ex.join_aux()?;
        for (j, a) in ups.iter().enumerate() {
            mid_up(ctx, ex, plans, a, top, col)?;
            run_steps(ctx, &ex.compute, a, if j + 1 == ups.len() { ks_step::MIDDLE | ks_step::MD } else { ks_step::MIDDLE } | (col & ks_step::TILE))?;
        }
        if col != 0 {
            col_down(ctx, &ex.compute, &down, col)?;
            return Ok(true);
        }
        inverse_cols(ctx, &ex.compute, &down)?;
        // (`x` is one ciphertext of the layout: ks.ext or `out` itself)
        lv.moddown.run_from(ctx, &ex.compute, x, &mut ex.ks.conv.buf, 2)?;
        // SAFETY: `moddown_to`'s last transform: the rows of ks.conv it checks, the epilogue's buffers by `check_md_out`
        launch_result("ntt_fwd", unsafe { (ctx.table.ntt_fwd)(&down.c.fwd, ex.compute.raw()) })?;
        return Ok(true);
    }
    let up = ks_step::FIRST | ks_step::SLAB;
    if !run_steps(ctx, &ex.compute, &down, ks_step::SLAB | ks_step::LAST | ks_step::ASK)? {
        return Ok(false);
    }
    for a in &ups {
        if !run_steps(ctx, &ex.compute, a, up | ks_step::ASK)? || !run_steps(ctx, &ex.compute, a, ks_step::MIDDLE | ks_step::ASK)? {
            return Ok(false);
        }
    }
    ex.join_aux()?;
    if split {
        ex.fork_aux()?;
        for it in items {
            ex.ks.forked(&ex.aux, |s| dot(ctx, s, plans, &ex.ks, it.group, it.key, 1, 1, top, DotRows::Q, it.io, false))?;
        }
        ex.end_aux()?;
    }
    for (j, a) in ups.iter().enumerate() {
        run_steps(ctx, &ex.compute, a, up)?;
        run_steps(ctx, &ex.compute, a, if j + 1 == ups.len() { ks_step::MIDDLE | ks_step::MD } else { ks_step::MIDDLE })?;
    }
    run_steps(ctx, &ex.compute, &down, ks_step::SLAB)?;
    ex.join_aux()?; // the epilogue reads the Q rows
    run_steps(ctx, &ex.compute, &down, ks_step::LAST)
}

/// Which rows a dot computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DotRows {
    /// Q rows 0..=top and P.
    All,
    /// P rows only (relin first half).
    P,
    /// Q rows 0..=top only.
    Q,
    /// The first so many prime ids of a device row table.
    Table(*const u32, usize),
}

/// Inputs and outputs of one inner-product launch (raw views; the public ops build them from `Ct`s).
#[derive(Clone, Copy, Debug)]
pub struct DotIo {
    /// The switched polynomial's own evaluation rows (digit d's own limbs are read from here).
    pub c1: *const c_void,
    /// c0 of the input (c0 modes 1/2).
    pub c0: *const c_void,
    /// Words between the input ciphertexts (c1 and c0).
    pub ct_stride: u64,
    /// Output (r, c) part 0 at out + c * out_ct_stride + r * out_rot_stride; part 1 at + part_stride.
    pub out: *mut c_void,
    pub part_stride: u64,
    pub out_ct_stride: u64,
    pub out_rot_stride: u64,
    /// 0 none, 1 P*c0 on Q rows, 2 c0 as stored (extended); `| KS_ACC`: added onto out's words.
    pub c0_mode: i32,
}

/// The dot of keys `[first, first + r)` over every row, for the `moddown_*_j` that follows (`executor::ride_refresh`): the
/// special rows now, the Q rows in the returned `Join`; without the switch all of them now, and nothing to join.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dot_for_moddown<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, ex: &crate::Executor<'_, W>, plans: &KsPlans<'_>, group: &KeyGroup<'_>, r: usize, k: usize, top: usize, io: DotIo, staged: bool) -> Result<Join<'static>> {
    let run = |rows| dot(ctx, &ex.compute, plans, &ex.ks, group, 0, r, k, top, rows, io, staged);
    if !crate::executor::ride_refresh() {
        run(DotRows::All)?;
        return Ok(Join::NONE);
    }
    ex.ks.fenced(&ex.compute, || run(DotRows::P))?;
    Ok(Join { late: ex.ks.deferred(|| run(DotRows::Q))?, ..Join::NONE })
}

fn dot_rows(lv: &LevelPlan<'_>, top: usize, rows: DotRows) -> Result<(*const u32, usize)> {
    Ok(match rows {
        DotRows::All => (lv.ks_rows.dptr(), top + 1 + lv.kp),
        DotRows::Q => (lv.ks_rows.dptr(), top + 1),
        DotRows::P => (lv.ks_rows.dptr_at(top + 1)?, lv.kp),
        DotRows::Table(p, n) => (p, n),
    })
}

/// `P mod q` and `P^-1 mod q` (value, Shoup) of a level's special set: P, P' at the bottom of a lean chain, or a
/// `LowP` tier's. (A `new_ps` level over a shorter prefix gets null pointers: its key switches take the extended c0 as stored and leave
/// the ModDown to their caller's plans, `bts::cts::LtStage`.)
fn level_scalars<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, lv: &LevelPlan<'_>) -> [*const c_void; 4] {
    if let Some(p) = lv.scal {
        return p;
    }
    let k = &ctx.ks;
    if lv.kp < ctx.lay.kp && lv.kp != ctx.chain.p_sparse && !ctx.chain.low.iter().any(|l| l.1 == lv.kp) {
        return [std::ptr::null(); 4];
    }
    let (m, mi) = k.set(&ctx.chain, lv.kp);
    [m.v.vptr(), m.s.vptr(), mi.v.vptr(), mi.s.vptr()]
}

/// `P^-1 mod q` (value, Shoup) of the special set a key switch at `top` runs over (`Chain::specials_at`).
pub(crate) fn p_inv_at<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, top: usize) -> [*const c_void; 2] {
    let (_, mi) = ctx.ks.set(&ctx.chain, ctx.chain.specials_at(top));
    [mi.v.vptr(), mi.s.vptr()]
}

/// A key group read at `top` must be over the special primes the level switches over (a `LowP` chain: the keys
/// banded at its tops are over P', every other key over P).
fn check_key_kp<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, group: &KeyGroup<'_>, lv: &LevelPlan<'_>, what: &'static str) -> Result<()> {
    if !ctx.chain.low.is_empty() && group.kp.unwrap_or(ctx.lay.kp) != lv.kp {
        return Err(shape(what, format!("key over {} special primes, the level switches over {}", group.kp.unwrap_or(ctx.lay.kp), lv.kp)));
    }
    Ok(())
}

/// `ks_dot` against keys `[r0, r0 + r)` of `group`, K = k ciphertexts of the ModUp in `ks.digits`. `staged`: read
/// key r0 through the staging buffers (`stage_key` ran for it; r must be 1).
#[allow(clippy::too_many_arguments)]
pub fn dot<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &KsWork<'_, W>,
    group: &KeyGroup<'_>,
    r0: usize,
    r: usize,
    k: usize,
    top: usize,
    rows: DotRows,
    io: DotIo,
    staged: bool,
) -> Result<()> {
    plans.check_k(k)?;
    if staged {
        if let Some(t) = &group.tabs {
            return dot_key(ctx, s, plans, ks, group, t, r0, r, k, top, rows, io, 0);
        }
    }
    if k > DOT_KMAX {
        // launches of DOT_KMAX ciphertexts (a k_max above the kernel's K)
        let lay = ctx.lay;
        let mu = plans.dnum * lay.poly_words();
        let mut c = 0;
        while c < k {
            let kk = (k - c).min(DOT_KMAX);
            let at = |p: *const c_void, stride: u64| (p as *const W).wrapping_add(c * stride as usize) as *const c_void;
            let sub = DotIo { c1: at(io.c1, io.ct_stride), c0: if io.c0.is_null() { io.c0 } else { at(io.c0, io.ct_stride) }, out: at(io.out, io.out_ct_stride) as *mut c_void, ..io };
            dot_from(ctx, s, plans, ks, group, r0, r, kk, top, rows, sub, staged, c * mu)?;
            c += kk;
        }
        return Ok(());
    }
    dot_from(ctx, s, plans, ks, group, r0, r, k, top, rows, io, staged, 0)
}

/// The arguments of `dot_from`'s launch.
#[allow(clippy::too_many_arguments)]
fn dot_args<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    plans: &KsPlans<'_>,
    ks: &KsWork<'_, W>,
    group: &KeyGroup<'_>,
    r0: usize,
    r: usize,
    k: usize,
    top: usize,
    rows: DotRows,
    io: DotIo,
    staged: bool,
    mu_off: usize,
) -> Result<KsArgs> {
    if k > DOT_KMAX || r == 0 || r0 + r > group.len() || (staged && r != 1) || (!staged && !group.stored && (r0..r0 + r).any(|j| group.staged_b(j))) {
        return Err(shape("ks dot", format!("k {k} (<= {DOT_KMAX}), keys [{r0}, {}) of {} (regen: one key per dot)", r0 + r, group.len())));
    }
    if top > group.q_band {
        return Err(shape("ks dot", format!("key band ends at limb {}, ciphertext top {top}", group.q_band)));
    }
    let lv = plans.level(top)?;
    if group.dnum < lv.ndig {
        return Err(shape("ks dot", format!("key has {} digits, level needs {}", group.dnum, lv.ndig)));
    }
    check_key_kp(ctx, group, lv, "ks dot")?;
    let ka = if staged {
        group.ka_regen.as_ref().ok_or_else(|| shape("ks dot", "staged key: group built without KsWork::stage_ptrs"))?.dptr_at(r0)?
    } else {
        if !group.has_a {
            return Err(shape("ks dot", "keys without resident `a` (KskSource::Cached needs KeyA::Expand / Dense)"));
        }
        group.ka.dptr_at(r0)?
    };
    let lay = ctx.lay;
    let (rows_ptr, nrows) = dot_rows(lv, top, rows)?;
    let [pm, pms, _, _] = level_scalars(ctx, lv);
    Ok(KsArgs {
        c1: io.c1,
        modup: (ks.digits.vptr() as *const W).wrapping_add(mu_off) as *const c_void,
        c0: io.c0,
        out0: io.out,
        out1: (io.out as *mut W).wrapping_add(io.part_stride as usize) as *mut c_void,
        kb: if staged && group.staged_b(r0) {
            group.kb_stage.as_ref().ok_or_else(|| shape("ks dot", "staged key without stage tables"))?.dptr_at(r0)?
        } else {
            group.kb.dptr_at(r0)?
        } as *const *const c_void,
        ka: ka as *const *const c_void,
        autok: group.autok.dptr_at(r0)?,
        rows: rows_ptr,
        digit_of: plans.digit_of.dptr(),
        pmod: pm,
        pmods: pms,
        pr: ctx.pr(),
        ct_stride: io.ct_stride,
        mu_ct_stride: (plans.dnum * lay.poly_words()) as u64,
        mu_digit_stride: lay.poly_words() as u64,
        out_ct_stride: io.out_ct_stride,
        out_rot_stride: io.out_rot_stride,
        key_digit_stride: group.digit_stride as u64,
        k: k as i32,
        r: r as i32,
        ndig: lv.ndig as i32,
        c0_mode: io.c0_mode,
        nq: lay.nq as i32,
        nrows: nrows as i32,
    })
}

/// `dot`'s single launch (k <= DOT_KMAX), the ModUp digits read from word `mu_off` of `ks.digits` on.
#[allow(clippy::too_many_arguments)]
fn dot_from<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &KsWork<'_, W>,
    group: &KeyGroup<'_>,
    r0: usize,
    r: usize,
    k: usize,
    top: usize,
    rows: DotRows,
    io: DotIo,
    staged: bool,
    mu_off: usize,
) -> Result<()> {
    let lay = ctx.lay;
    let a = dot_args(ctx, plans, ks, group, r0, r, k, top, rows, io, staged, mu_off)?;
    if !staged && group.stored {
        // slot-order keys: one launch per run of keys sharing a stored form
        let tabs = group.tabs.as_ref().ok_or_else(|| shape("ks dot", "stored banded keys without their tables"))?;
        let mut j = r0;
        while j < r0 + r {
            let len = tabs.run_len(j, r0 + r - j);
            let key = pc_kernels::KeyTab { nregen: pc_kernels::KEY_STORED, ..tabs.tab(j)? };
            let out = (io.out as *mut W).wrapping_add((j - r0) * io.out_rot_stride as usize) as *mut c_void;
            let run = KsArgs {
                out0: out,
                out1: (out as *mut W).wrapping_add(io.part_stride as usize) as *mut c_void,
                kb: group.kb.dptr_at(j)? as *const *const c_void,
                ka: group.ka.dptr_at(j)? as *const *const c_void,
                autok: group.autok.dptr_at(j)?,
                key_digit_stride: key.srows as u64 * lay.n as u64,
                r: len as i32,
                ..a
            };
            // as below; every key's `b` and `a` hold `srows` rows per digit (`KskShape::rows`)
            ks.emit(s, DotLaunch::Key(ctx.table.ks_dot_key, KsKeyArgs { ks: run, key }))?;
            j += len;
        }
        return Ok(());
    }
    // every pointer is a live arena buffer of the context layout (views checked by the callers, key tables
    // built at setup from live keys); outputs never alias the ModUp digits or the keys
    ks.emit(s, DotLaunch::Stored(ctx.table.ks_dot, a))
}

/// Keys `[r0, r0 + r)` of `group` read in place (`ks_dot_key`: `a` regenerated from the seed, `b` dense / packed /
/// banded as stored): launches of at most `KEY_KMAX` ciphertexts over runs of keys sharing a stored form. The ModUp
/// digits are read from ciphertext `c_first` of `ks.digits` on.
#[allow(clippy::too_many_arguments)]
fn dot_key<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &KsWork<'_, W>,
    group: &KeyGroup<'_>,
    tabs: &KeyTabs<'_>,
    r0: usize,
    r: usize,
    k: usize,
    top: usize,
    rows: DotRows,
    io: DotIo,
    c_first: usize,
) -> Result<()> {
    if r == 0 || r0 + r > group.len() {
        return Err(shape("ks dot_key", format!("keys [{r0}, {}) of {}", r0 + r, group.len())));
    }
    if top > tabs.q_top() {
        return Err(shape("ks dot_key", format!("key band ends at limb {}, ciphertext top {top}", tabs.q_top())));
    }
    let lv = plans.level(top)?;
    if group.dnum < lv.ndig {
        return Err(shape("ks dot_key", format!("key has {} digits, level needs {}", group.dnum, lv.ndig)));
    }
    check_key_kp(ctx, group, lv, "ks dot_key")?;
    let lay = ctx.lay;
    let (rows_ptr, nrows) = dot_rows(lv, top, rows)?;
    let [pm, pms, _, _] = level_scalars(ctx, lv);
    let mu_ct = (plans.dnum * lay.poly_words()) as u64;
    let mut j = r0;
    while j < r0 + r {
        let len = tabs.run_len(j, r0 + r - j);
        let mut key = tabs.tab(j)?;
        let hybrid = group.has_a && !group.stored && !group.needs_stage() && group.regen_digits < lv.ndig;
        if hybrid {
            key.nregen = group.regen_digits as i32;
        }
        let mut c = 0;
        while c < k {
            let kk = (k - c).min(split_kmax(KEY_KMAX));
            let at = |p: *const c_void, stride: u64| (p as *const W).wrapping_add(c * stride as usize) as *const c_void;
            // KS_SUM: every run of keys sums into rotation 0's output, the runs after the first onto it
            let sum = io.c0_mode & pc_kernels::KS_SUM != 0;
            let rot = if sum { 0 } else { j - r0 };
            let c0_mode = if sum && j > r0 { io.c0_mode | pc_kernels::KS_ACC } else { io.c0_mode };
            let out = (at(io.out, io.out_ct_stride) as *const W).wrapping_add(rot * io.out_rot_stride as usize) as *mut c_void;
            let a = KsArgs {
                c1: at(io.c1, io.ct_stride),
                modup: (at(ks.digits.vptr(), mu_ct) as *const W).wrapping_add(c_first * mu_ct as usize) as *const c_void,
                c0: if io.c0.is_null() { io.c0 } else { at(io.c0, io.ct_stride) },
                out0: out,
                out1: (out as *mut W).wrapping_add(io.part_stride as usize) as *mut c_void,
                kb: std::ptr::null(),
                ka: if hybrid { group.ka.dptr_at(j)? as *const *const c_void } else { std::ptr::null() },
                autok: group.autok.dptr_at(j)?,
                rows: rows_ptr,
                digit_of: plans.digit_of.dptr(),
                pmod: pm,
                pmods: pms,
                pr: ctx.pr(),
                ct_stride: io.ct_stride,
                mu_ct_stride: mu_ct,
                mu_digit_stride: lay.poly_words() as u64,
                out_ct_stride: io.out_ct_stride,
                out_rot_stride: io.out_rot_stride,
                key_digit_stride: if hybrid { group.digit_stride as u64 } else { 0 },
                k: kk as i32,
                r: len as i32,
                ndig: lv.ndig as i32,
                c0_mode,
                nq: lay.nq as i32,
                nrows: nrows as i32,
            };
            let ka = KsKeyArgs { ks: a, key };
            // as `dot`; the key tables (seed pointers, stored `b`) were built at setup from live keys
            ks.emit(s, DotLaunch::Key(ctx.table.ks_dot_key, ka))?;
            c += kk;
        }
        j += len;
    }
    Ok(())
}

/// Relinearization inner product with the key's `a` regenerated in-kernel (`ks_dot_regen`): key 0 of `group`, no
/// automorphism, no c0 term, K <= 4 per launch (larger K is split). `epi = Some((dst, conv))`: the rows are written
/// through the fused ModDown epilogue `dst = dst + (dot - conv) P^-1` (dst / conv: ciphertext-layout views of the k
/// ciphertexts); None: rows into `io.out`.
#[allow(clippy::too_many_arguments)]
pub fn dot_regen<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &KsWork<'_, W>,
    group: &KeyGroup<'_>,
    k: usize,
    top: usize,
    rows: DotRows,
    io: DotIo,
    epi: Option<(View, View)>,
) -> Result<()> {
    let lv = plans.level(top)?;
    let r = dot_rows(lv, top, rows)?;
    let e = epi.map(|(dst, conv)| EpiArgs {
        dst: dst.base,
        conv: conv.base,
        binv: p_inv_at(ctx, top)[0],
        binvs: p_inv_at(ctx, top)[1],
        k: std::ptr::null(),
        part_stride: dst.part_stride,
        dbl: 0,
        pad: 0,
        alpha: std::ptr::null(),
        alphas: std::ptr::null(),
    });
    dot_regen_ex(ctx, s, plans, ks, group, k, top, r, io, e.map(|e| (e, epi.map_or(0, |x| x.0.ct_stride), epi.map_or(0, |x| x.1.ct_stride))))
}

/// `dot_regen` over an explicit row list (`rows`: device row ids, count) with the caller's epilogue (`epi`: its
/// arguments for ciphertext 0, and the dst / conv ciphertext strides).
#[allow(clippy::too_many_arguments)]
pub fn dot_regen_ex<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &KsWork<'_, W>,
    group: &KeyGroup<'_>,
    k: usize,
    top: usize,
    rows: (*const u32, usize),
    io: DotIo,
    epi: Option<(EpiArgs, u64, u64)>,
) -> Result<()> {
    plans.check_k(k)?;
    let seed = group.seed(0).ok_or_else(|| shape("ks dot_regen", "key without a seed (KskSource::Regen)"))?;
    if group.galois[0] != 1 {
        return Err(shape("ks dot_regen", "in-kernel regeneration is relinearization-only (no automorphism)"));
    }
    let lv = plans.level(top)?;
    check_key_kp(ctx, group, lv, "ks dot_regen")?;
    let lay = ctx.lay;
    let (rows_ptr, nrows) = rows;
    let [pm, pms, _, _] = level_scalars(ctx, lv);
    // a packed / banded relin key: read in place through its KeyTab (ABI 7), else the `b` that `stage_key` left in
    // KsWork::stage_b (unseeded tables)
    let tab = group.regen_tab(0)?;
    let kb0 = if group.staged_b(0) && tab.is_none() {
        group.kb_stage.as_ref().ok_or_else(|| shape("ks dot_regen", "staged key without stage tables"))?.dptr()
    } else {
        group.kb.dptr()
    };
    if let Some(t) = &tab {
        if top > t.q_top as usize && t.q_top >= 0 {
            return Err(shape("ks dot_regen", format!("key band ends at limb {}, ciphertext top {top}", t.q_top)));
        }
    }
    let mut c = 0;
    while c < k {
        let kk = (k - c).min(split_kmax(REGEN_KMAX));
        let at = |p: *const c_void, stride: u64| (p as *const W).wrapping_add(c * stride as usize) as *const c_void;
        let out = at(io.out, io.out_ct_stride);
        let ks_args = KsArgs {
            c1: at(io.c1, io.ct_stride),
            modup: at(ks.digits.vptr(), (plans.dnum * lay.poly_words()) as u64),
            c0: std::ptr::null(),
            out0: out as *mut c_void,
            out1: (out as *const W).wrapping_add(io.part_stride as usize) as *mut c_void,
            kb: kb0 as *const *const c_void,
            ka: group.ka.dptr() as *const *const c_void,
            autok: group.autok.dptr(),
            rows: rows_ptr,
            digit_of: plans.digit_of.dptr(),
            pmod: pm,
            pmods: pms,
            pr: ctx.pr(),
            ct_stride: io.ct_stride,
            mu_ct_stride: (plans.dnum * lay.poly_words()) as u64,
            mu_digit_stride: lay.poly_words() as u64,
            out_ct_stride: io.out_ct_stride,
            out_rot_stride: 0,
            key_digit_stride: group.digit_stride as u64,
            k: kk as i32,
            r: 1,
            ndig: lv.ndig as i32,
            c0_mode: 0,
            nq: lay.nq as i32,
            nrows: nrows as i32,
        };
        let (use_epi, e) = match epi {
            Some((e, ds, cs)) => (1, EpiArgs { dst: at(e.dst, ds) as *mut c_void, conv: at(e.conv, cs), ..e }),
            None => (0, EpiArgs::default()),
        };
        let a = KsRegenArgs { ks: ks_args, seed, epi: e, use_epi, pad: 0, key: tab.unwrap_or_default(), add: std::ptr::null() };
        // SAFETY: as `dot`; the epilogue's dst / conv are ciphertext-layout views of the k ciphertexts
        launch_result("ks_dot_regen", unsafe { (ctx.table.ks_dot_regen)(&a, s.raw()) })?;
        c += kk;
    }
    Ok(())
}

/// The ModDown's INTT of x's special rows (both parts, k ciphertexts; `src`: a summing first pass), its last pass
/// scaled by the conversion's pre factors (the conversion reads `x_j pre_j` as written).
fn md_intt<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    lv: &LevelPlan<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    k: usize,
    src: Option<ntt::Src>,
) -> Result<()> {
    if let Some((rows, scale)) = &lv.md_live {
        let (rows, scale) = md_live_rows::<W>(rows, scale);
        let src = src.map(|v| ntt::Src { soff: rows.roff.dptr(), ..v });
        return ntt::inverse_rows_within_scaled(ctx, s, &mut x.buf, rows, 2 * k * lv.kp, 2 * k * ctx.lay.rows(), src, scale);
    }
    ntt::inverse_k_scaled(ctx, s, x, Span::P, Parts::Both, k, src, plans.md_scale_ptrs::<W>(lv))
}

/// `LevelPlan::md_live`'s rows with its scale pointers.
#[allow(clippy::type_complexity)]
fn md_live_rows<'b, 'a, W: DevWord>(rows: &'b RowList<'a>, scale: &ConstBuf<'_, u8>) -> (&'b RowList<'a>, (*const c_void, *const c_void)) {
    let v = scale.vptr();
    (rows, (v, (v as *const W).wrapping_add(rows.len()) as *const c_void))
}

/// Whether the ModDown of `k` ciphertexts at `top` may run in one launch (`md_one`).
pub(crate) fn md_one_on<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, lv: &LevelPlan<'_>, k: usize, top: usize) -> bool {
    (lv.md_live.is_some() || lv.kp == ctx.lay.kp) && ntt::one_launch(ctx, false, 2 * k, lv.kp, top + 1)
}

/// A whole ModDown, INTT of x's special rows to the NTT of the conversion's rows (`epi`: its last step), in one launch;
/// false: not launched. Its conversion is `plan` (jobs `[c][part]`, as the level's). x's special rows are left as they were.
#[allow(clippy::too_many_arguments)]
fn md_one<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    lv: &LevelPlan<'_>,
    plan: &BconvPlan<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    k: usize,
    top: usize,
    src: Option<ntt::Src>,
    epi: Option<ntt::Epi>,
) -> Result<bool> {
    if !md_one_on(ctx, lv, k, top) {
        return Ok(false);
    }
    let (from, scale) = match &lv.md_live {
        Some((rows, scale)) => {
            let (rows, scale) = md_live_rows::<W>(rows, scale);
            (rows.first(2 * k * lv.kp), scale)
        }
        None => {
            // any launch start serves the scale table: it is periodic in the special rows (`inverse_k_scaled`)
            let (e, n) = ctx.rows.by_ct(Span::P, k)?;
            (ctx.rows.rows_at(e, n)?, plans.md_scale_ptrs::<W>(lv))
        }
    };
    let (e, n) = ctx.rows.by_ct(Span::Q { top }, k)?;
    let to = ctx.rows.rows_at(e, n)?;
    let src = src.map(|v| ntt::Src { soff: from.0, ..v });
    ntt::conv_ntt(ctx, s, (x.buf.vptr_mut(), from), src, Some(scale), ntt::Mid::Conv(plan), (conv.buf.vptr_mut(), to), epi, 2 * k)
}

/// First half of ModDown on the first `k` ciphertexts of `x` (both parts): INTT of x's special rows (in place),
/// conversion P -> Q rows 0..=top into `conv`, NTT of conv's Q rows. Then `conv` holds the correction.
pub fn moddown_conv<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    k: usize,
    top: usize,
) -> Result<()> {
    plans.check_k(k)?;
    check_cts(x, 0, k, "ks moddown")?;
    check_cts(conv, 0, k, "ks moddown")?;
    let lv = plans.level(top)?;
    if md_one(ctx, s, plans, lv, &lv.moddown, x, conv, k, top, None, None)? {
        return Ok(());
    }
    md_intt(ctx, s, plans, lv, x, k, None)?;
    lv.moddown.run_prefix(ctx, s, &x.buf, 0, &mut conv.buf, 0, 2 * k)?;
    ntt::transform_k(ctx, s, Dir::Forward, conv, Span::Q { top }, Parts::Both, k)?;
    Ok(())
}

/// The ModDown conversion of level `top` (jobs `[c < k_max][part]`, as the level plan's) over the exact conversion:
/// its [x]_P lift centred. The fast conversion leaves u P, u in [0, |P|), behind: after the division a bias of every
/// coefficient, which the canonical embedding gathers on the slots nearest the root 1 (slot 0 and its conjugate).
/// `centre`: the mean-centred fast conversion instead (`JobSpec::centre`: no bias, the fast job's cost).
pub(crate) fn moddown_exact_specs(chain: &Chain, lay: &Layout, top: usize, k_max: usize, centre: bool) -> Vec<JobSpec> {
    let mut v = level_specs(chain, lay, top, k_max, None).moddown;
    for j in &mut v {
        j.exact = true;
        j.centre = centre;
    }
    v
}

/// `moddown_conv` with `plan` (`moddown_exact_specs` of the same level and k_max) for the level's own conversion.
#[allow(clippy::too_many_arguments)]
pub fn moddown_conv_with<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    plan: &BconvPlan<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    k: usize,
    top: usize,
) -> Result<()> {
    plans.check_k(k)?;
    check_cts(x, 0, k, "ks moddown")?;
    check_cts(conv, 0, k, "ks moddown")?;
    let lv = plans.level(top)?;
    if lv.kp != ctx.lay.kp {
        return Err(shape("ks moddown", format!("an exact conversion over all {} special primes at a level over {}", ctx.lay.kp, lv.kp)));
    }
    if md_one(ctx, s, plans, lv, plan, x, conv, k, top, None, None)? {
        return Ok(());
    }
    md_intt(ctx, s, plans, lv, x, k, None)?;
    plan.run_prefix(ctx, s, &x.buf, 0, &mut conv.buf, 0, 2 * k)?;
    ntt::transform_k(ctx, s, Dir::Forward, conv, Span::Q { top }, Parts::Both, k)?;
    Ok(())
}

/// `moddown_conv`, then `s` waits for `join` (a forked Q-row dot the caller's epilogue reads).
#[allow(clippy::too_many_arguments)]
pub fn moddown_conv_j<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    k: usize,
    top: usize,
    join: Join<'_>,
) -> Result<()> {
    if join.late.is_empty() || md_one_on(ctx, plans.level(top)?, k, top) {
        moddown_conv(ctx, s, plans, x, conv, k, top)?;
        return join.wait(s, false);
    }
    moddown_conv_coef(ctx, s, plans, x, conv, k, top)?;
    join.wait(s, true)?;
    ntt::transform_k(ctx, s, Dir::Forward, conv, Span::Q { top }, Parts::Both, k)?;
    Ok(())
}

/// `moddown_conv` up to its NTT: x's special rows INTT'd (in place) and converted into conv's Q rows (coefficient
/// form), the first `k` ciphertexts; `moddown_conv_out` finishes a range of them.
#[allow(clippy::too_many_arguments)]
pub fn moddown_conv_coef<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    k: usize,
    top: usize,
) -> Result<()> {
    moddown_conv_coef_with(ctx, s, plans, x, conv, k, top, None)
}

/// `moddown_conv_coef` over the conversion `plan` (None: the level's own).
#[allow(clippy::too_many_arguments)]
pub fn moddown_conv_coef_with<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    k: usize,
    top: usize,
    plan: Option<&BconvPlan<'_>>,
) -> Result<()> {
    plans.check_k(k)?;
    check_cts(x, 0, k, "ks moddown")?;
    check_cts(conv, 0, k, "ks moddown")?;
    let lv = plans.level(top)?;
    if plan.is_some() && lv.kp != ctx.lay.kp {
        return Err(shape("ks moddown", format!("a conversion over all {} special primes at a level over {}", ctx.lay.kp, lv.kp)));
    }
    md_intt(ctx, s, plans, lv, x, k, None)?;
    plan.unwrap_or(&lv.moddown).run_prefix(ctx, s, &x.buf, 0, &mut conv.buf, 0, 2 * k)
}

/// The rest of `moddown_conv_coef`'s ModDown for ciphertexts `[c0, c0 + k)`: `out` (Some: k consecutive ciphertexts
/// of the layout) = (x - NTT(conv)) P^-1 over Q rows 0..=top in the conversion NTT's epilogue (`moddown_to`'s Set);
/// None: conv's NTT only (conv then holds the correction, as after `moddown_conv`).
#[allow(clippy::too_many_arguments)]
pub fn moddown_conv_out<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    c0: usize,
    k: usize,
    out: Option<View>,
    top: usize,
) -> Result<()> {
    check_cts(x, c0, k, "ks moddown_conv_out")?;
    let lv = plans.level(top)?;
    let epi = match out {
        Some(o) => {
            check_md_out(ctx, o, MdOut::Set, "ks moddown_conv_out")?;
            let [_, _, sc, scs] = level_scalars(ctx, lv);
            Some(ntt::Epi::SubMul { out: o.base, x: View::of(x, c0).base, s: sc, ss: scs })
        }
        None => None,
    };
    ntt::forward_k_at(ctx, s, conv, c0, Span::Q { top }, Parts::Both, k, epi)
}

/// `moddown_conv_out` for ciphertexts `[c0, c0 + outs.len())` with one output view each, anywhere, in one NTT launch per
/// pass. The same words.
#[allow(clippy::too_many_arguments)]
pub fn moddown_conv_each<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    c0: usize,
    outs: &[View],
    top: usize,
) -> Result<()> {
    check_cts(x, c0, outs.len(), "ks moddown_conv_each")?;
    let lv = plans.level(top)?;
    for o in outs {
        check_md_out(ctx, *o, MdOut::Set, "ks moddown_conv_each")?;
    }
    let [_, _, sc, scs] = level_scalars(ctx, lv);
    let to: Vec<*mut c_void> = outs.iter().map(|o| o.base).collect();
    ntt::forward_each(ctx, s, conv, c0, top, &to, View::of(x, c0).base, (sc, scs))
}

/// What a fused ModDown stores in its output view, md = (x - conv) P^-1 over Q rows 0..=top: `Set` out = md, `Add`
/// out += md, `Onto(y)` out = y + md (y: k ciphertexts of the ciphertext layout, read at out's row offsets).
#[derive(Clone, Copy, Debug)]
pub enum MdOut {
    Set,
    Add,
    Onto(View),
}

impl MdOut {
    /// The accumulate source of `ntt::Epi::SubMulAcc*` (null: the output itself); None for `Set`.
    fn onto(self) -> Option<*const c_void> {
        match self {
            MdOut::Set => None,
            MdOut::Add => Some(std::ptr::null()),
            MdOut::Onto(y) => Some(y.base as *const c_void),
        }
    }
}

/// Full ModDown in place on the first `k` ciphertexts of `x`: Q rows 0..=top = (x - conv) P^-1.
pub fn moddown_inplace<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    k: usize,
    top: usize,
) -> Result<()> {
    let v = View::of(x, 0);
    moddown_to(ctx, s, plans, x, conv, v, MdOut::Set, k, top)
}

/// ModDown of the first `k` ciphertexts of `x` into `out` (k-ct view of the ciphertext layout; may be x itself), stored
/// as `mode` says. The last step rides the NTT of the conversion (its epilogue), so `conv` holds scratch afterwards;
/// x's special rows are left in coefficient form.
#[allow(clippy::too_many_arguments)]
pub fn moddown_to<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    out: View,
    mode: MdOut,
    k: usize,
    top: usize,
) -> Result<()> {
    moddown_to_j(ctx, s, plans, x, conv, out, mode, k, top, Join::NONE)
}

/// `moddown_to`, `s` waiting for `join` (a forked Q-row dot whose rows the epilogue reads) before the NTT.
#[allow(clippy::too_many_arguments)]
pub fn moddown_to_j<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    conv: &mut CtBuf<'_, Compute, W>,
    out: View,
    mode: MdOut,
    k: usize,
    top: usize,
    join: Join<'_>,
) -> Result<()> {
    plans.check_k(k)?;
    check_cts(x, 0, k, "ks moddown")?;
    check_cts(conv, 0, k, "ks moddown")?;
    check_md_out(ctx, out, mode, "ks moddown_to")?;
    let lv = plans.level(top)?;
    let [_, _, sc, scs] = level_scalars(ctx, lv);
    let (o, xv) = (out.base, x.buf.vptr());
    let epi = match mode.onto() {
        Some(d) => ntt::Epi::SubMulAcc { out: o, x: xv, s: sc, ss: scs, d },
        None => ntt::Epi::SubMul { out: o, x: xv, s: sc, ss: scs },
    };
    moddown_epi(ctx, s, plans, x, conv, epi, k, top, join)
}

/// `moddown_to_j` with any epilogue `epi` (its buffers the caller's to check): the ModDown's conversion transformed through it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn moddown_epi<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, s: &Stream<Compute>, plans: &KsPlans<'_>, x: &mut CtBuf<'_, Compute, W>, conv: &mut CtBuf<'_, Compute, W>, epi: ntt::Epi, k: usize, top: usize, mut join: Join<'_>) -> Result<()> {
    plans.check_k(k)?;
    check_cts(x, 0, k, "ks moddown")?;
    check_cts(conv, 0, k, "ks moddown")?;
    let lv = plans.level(top)?;
    if md_one_on(ctx, lv, k, top) {
        // the one launch reads the joined rows from its start
        join.wait(s, false)?;
        if md_one(ctx, s, plans, lv, &lv.moddown, x, conv, k, top, None, Some(epi))? {
            return Ok(());
        }
        join.late.clear();
        join.event = None;
    }
    md_intt(ctx, s, plans, lv, x, k, None)?;
    lv.moddown.run_prefix(ctx, s, &x.buf, 0, &mut conv.buf, 0, 2 * k)?;
    join.wait(s, true)?;
    ntt::forward_k_epi(ctx, s, conv, Span::Q { top }, Parts::Both, k, epi)
}

/// `out += x_0 + .. + x_(n-1)` ModDowned (the extended ciphertexts x_j of `x`, `stride` ciphertexts apart, k each;
/// `mode` Add or Onto; Set: `out =`):
/// the special rows' sum rides the INTT's first pass, the Q rows' sum the conversion NTT's epilogue, so the extended
/// rotations of a hoisted sum are never added row by row. `x`'s special rows of its first k cts are left holding the
/// sum (coefficient form), `conv` scratch.
#[allow(clippy::too_many_arguments)]
pub fn moddown_sum_to<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    n: usize,
    stride: usize,
    conv: &mut CtBuf<'_, Compute, W>,
    out: View,
    mode: MdOut,
    k: usize,
    top: usize,
) -> Result<()> {
    moddown_sum_to_j(ctx, s, plans, x, n, stride, conv, out, mode, k, top, Join::NONE)
}

/// `moddown_sum_to`, `s` waiting for `join` before the NTT (see `moddown_to_j`).
#[allow(clippy::too_many_arguments)]
pub fn moddown_sum_to_j<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    x: &mut CtBuf<'_, Compute, W>,
    n: usize,
    stride: usize,
    conv: &mut CtBuf<'_, Compute, W>,
    out: View,
    mode: MdOut,
    k: usize,
    top: usize,
    mut join: Join<'_>,
) -> Result<()> {
    plans.check_k(k)?;
    check_cts(x, 0, (n - 1) * stride + k, "ks moddown_sum")?;
    check_cts(conv, 0, k, "ks moddown_sum")?;
    check_md_out(ctx, out, mode, "ks moddown_sum_to")?;
    let d = mode.onto();
    let lay = ctx.lay;
    let lv = plans.level(top)?;
    let words = stride * lay.ct_words();
    let xb = x.buf.vptr();
    let src = ntt::Src { base: xb, soff: std::ptr::null(), n, stride: words };
    let [_, _, sc, scs] = level_scalars(ctx, lv);
    let epi = match d {
        Some(d) => ntt::Epi::SubMulAccSum { out: out.base, x: xb, n, stride: words, s: sc, ss: scs, d },
        None => ntt::Epi::SubMulSum { out: out.base, x: xb, n, stride: words, s: sc, ss: scs },
    };
    if md_one_on(ctx, lv, k, top) {
        join.wait(s, false)?;
        if md_one(ctx, s, plans, lv, &lv.moddown, x, conv, k, top, Some(src), Some(epi))? {
            return Ok(());
        }
        join.late.clear();
        join.event = None;
    }
    md_intt(ctx, s, plans, lv, x, k, Some(src))?;
    lv.moddown.run_prefix(ctx, s, &x.buf, 0, &mut conv.buf, 0, 2 * k)?;
    join.wait(s, true)?;
    ntt::forward_k_epi(ctx, s, conv, Span::Q { top }, Parts::Both, k, epi)
}

/// The output view (and an `Onto` source) of a fused ModDown must have the ciphertext layout.
fn check_md_out<W: DevWord, M: DevStrategy<W>>(ctx: &Context<'_, W, M>, out: View, mode: MdOut, what: &'static str) -> Result<()> {
    let lay = ctx.lay;
    let ok = |v: View| v.ct_stride == lay.ct_words() as u64 && v.part_stride == lay.poly_words() as u64;
    if !ok(out) || matches!(mode, MdOut::Onto(y) if !ok(y)) {
        return Err(shape(what, "the output view (and the Onto source) must have the ciphertext layout"));
    }
    Ok(())
}

/// `dst += (x - t) P^-1` over Q rows 0..=top, both parts, k ciphertexts (`md_epilogue`).
pub(crate) fn md_epilogue<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    dst: View,
    x: View,
    t: View,
    k: usize,
    top: usize,
) -> Result<()> {
    let a = MdEpiArgs {
        dst: dst.r(),
        x: x.r(),
        t: t.r(),
        binv: p_inv_at(ctx, top)[0],
        binvs: p_inv_at(ctx, top)[1],
        k: std::ptr::null(),
        pr: ctx.pr(),
        dbl: 0,
        n: (top + 1) as i32,
        kk: k as i32,
        pad: 0,
    };
    // SAFETY: k-ct views of the context layout; element-wise (dst may alias neither x nor t, callers)
    launch_result("md_epilogue", unsafe { (ctx.table.md_epilogue)(&a, s.raw()) })?;
    Ok(())
}

/// Stage key `r` of `group` for a dot: `a` of digits `0..ndig` expanded from the seed into `ks.regen_a` (when
/// `with_a`), and a packed / banded `b` unpacked / re-slotted into `ks.stage_b` as dense prime-id rows.
#[allow(clippy::too_many_arguments)]
pub fn stage_key<W: DevWord, M: DevStrategy<W>>(
    ctx: &Context<'_, W, M>,
    s: &Stream<Compute>,
    plans: &KsPlans<'_>,
    ks: &mut KsWork<'_, W>,
    group: &KeyGroup<'_>,
    r: usize,
    ndig: usize,
    with_a: bool,
) -> Result<()> {
    if with_a && group.tabs.is_some() {
        // the dot reads this key in place (`ks_dot_key`): nothing to stage
        return Ok(());
    }
    if !with_a && group.regen_tab(r)?.is_some() {
        // the relin dot reads the packed / banded `b` in place (`ks_dot_regen` through KeyTab): nothing to stage
        return Ok(());
    }
    if with_a {
        let seed = group.seed(r).ok_or_else(|| shape("stage_key", "key without a seed"))?;
        let buf = ks.regen_a.as_mut().ok_or_else(|| shape("stage_key", "KsWork::carve_regen (section ks.regen_a) missing"))?;
        expand_a(ctx, s, plans, seed, ndig, buf)?;
    }
    let Some(st) = group.staging.get(r).copied().flatten() else { return Ok(()) };
    if ndig > st.ndig {
        return Err(shape("stage_key", format!("key stores {} digits, the level needs {ndig}", st.ndig)));
    }
    let lay = ctx.lay;
    let (n, nq, srows) = (lay.n, lay.nq, st.srows);
    let kp = srows - st.q_top - 1;
    let out = ks.stage_b.as_mut().ok_or_else(|| shape("stage_key", "KsWork::carve_regen (section ks.regen_a) missing"))?;
    let ob = out.vptr_mut() as *mut W;
    for d in 0..ndig {
        // Q slots 0..=q_top -> rows 0..=q_top; special slot q_top+1+j -> row nq+j
        for (slot0, row0, nrows) in [(0, 0, st.q_top + 1), (st.q_top + 1, nq, kp)] {
            let dst = ob.wrapping_add((d * lay.rows() + row0) * n) as *mut c_void;
            match st.packed {
                Some((bits, row_words)) => {
                    let a = pc_kernels::KskUnpackArgs {
                        out: dst,
                        inp: (st.b as *const u32).wrapping_add((d * srows + slot0) * row_words),
                        row_words: row_words as u64,
                        nrows: nrows as i32,
                        bits: bits as i32,
                    };
                    // SAFETY: rows inside the key's packed storage and the staging buffer (dnum full-layout polys)
                    launch_result("ksk_unpack", unsafe { (ctx.table.ksk_unpack)(&a, s.raw()) })?;
                }
                None => {
                    let src = (st.b as *const W).wrapping_add((d * srows + slot0) * n) as *mut c_void;
                    let one = |b| View { base: b, ct_stride: 0, part_stride: 0 };
                    let rs = RowSet { nq: nrows as i32, np: 0, qmax: nq as i32, pad: 0 };
                    ew(ctx, s, Ew::Copy, one(dst), one(src), None, rs, 1, 1)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod stored_band_tests {
    use crate::keys::KskShape;
    use pc_core::params::{Chain, ChainSpec};

    /// The stored-key kernels' row rule (ks.cuh `key_row`, kskey::slot_of: Q ids at slot = id, special ids moved down by
    /// nq - 1 - q_top) is `KskShape::slot_of` for every banded key and every StC input key over P'.
    #[test]
    fn stored_band_rows() {
        let mut ps = 0;
        for preset in ["n32", "n32a4", "n32sph"] {
            let chain = Chain::generate(&ChainSpec::preset(preset).expect(preset)).expect(preset);
            let nq = chain.q.len();
            let mut shapes: Vec<KskShape> = (0..nq).map(|t| KskShape::banded(&chain, t).expect("band")).collect();
            for t in 0..nq {
                for kp in 1..=chain.p_sparse {
                    if let Ok(s) = KskShape::stc_ps_kp(&chain, t, kp) {
                        ps += 1;
                        shapes.push(s);
                    }
                }
            }
            for sh in shapes {
                let shift = nq - 1 - sh.q_top;
                let mut slots: Vec<usize> = (0..=sh.q_top).collect();
                slots.extend((nq..nq + sh.kp).map(|t| t - shift));
                let want: Vec<usize> = (0..=sh.q_top).chain(nq..nq + sh.kp).map(|t| sh.slot_of(t).expect("held row")).collect();
                assert_eq!(slots, want, "{preset} {sh:?}");
                // the rows fill the digit: srows * N words apart
                assert_eq!(slots, (0..sh.rows()).collect::<Vec<_>>(), "{preset} {sh:?}");
            }
        }
        assert!(ps > 0);
    }
}
