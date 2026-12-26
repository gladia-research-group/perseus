//! `Session`: the device runtime behind the eager `Fhe`. One `Session` owns, in one object and with no
//! process-global state: the `Device` guard, the ONE arena, the `Executor`, the `Context`, the eager `CtPool`, the
//! key set, key groups, the op layer (`Ops`), the plaintext store and the encryptor / decryptors.
//! `complete_setup()` freezes the arena; `Session.fhe` is the op surface after that.
//!
//! Lifetimes: the arena is boxed and owned by the same `Dev` as its borrowers (borrows extended to `'static` once,
//! here); `Dev`'s field order is the drop order. Threads: `Session`, `Fhe` and `Ct` are `unsendable`; blocking
//! device calls release the GIL (`nogil`). Details: docs/ARCHITECTURE.md "pc-py Session".
use crate::config::PyConfig;
use crate::shadow::shadow_config;
use crate::LevelError;
use pc_core::keys::{Prng, SecretKey};
use pc_core::modmul::Barrett64;
use pc_core::params::Chain;
use pc_cuda::{Arena, Compute, DBuf, Device, Event, EventPool};
use pc_gpu::decrypt::Decryptor;
use pc_gpu::encrypt::Encryptor;
use pc_gpu::keygen::KeyGen;
use pc_gpu::keys::{DevSecret, KeyRole, KeySet, KeySetSpec, KskLayout, RotSpec};
use pc_gpu::ks::{KeyGroup, KsKeyRef, KsPlans, KsWork, KskSource};
use pc_gpu::ops::{Ops, OpsCfg};
use pc_gpu::pt_store::{PtStore, PtStoreCfg, PtStorePolicy};
use pc_gpu::rotate::RotKeys;
use pc_gpu::bts::sparse::{chain_deg, SparseBRoute, SpruRoute};
use pc_gpu::bts::sparse_b::SparseBCfg;
use pc_gpu::bts::spru::{Spru, SpruCfg, SpruKey};
use pc_gpu::bts::stc_first::{StcFirstPlan, StcFirstRoute, StcFirstSetup};
use pc_gpu::bts::{BtsSetup, BtsWork, BtsWorkShape, RouteKind};
use pc_gpu::keys::KskShape;
use pc_gpu::{Context, Ct, CtPool, Executor, MemCfg, MemPlan, PoolClass};
use pc_program::bind::{Bound as PBound, Slab};
use pc_program::replay::{CaptureLock, ReplayCfg, Replayer, Routes, SideLane};
use pc_program::{Kind, Program};
use pc_shadow::route::Landing;
use pc_shadow::{PtMeta, Shadow};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::Arc;

pub(crate) type W = u32;
pub(crate) type M = Barrett64;

/// A pc-gpu error as a Python exception: Shadow refusals are `LevelError`, the rest `RuntimeError`.
pub(crate) fn gerr(e: pc_gpu::Error) -> PyErr {
    match e {
        pc_gpu::Error::Shadow(s) => LevelError::new_err(s.to_string()),
        e => PyRuntimeError::new_err(e.to_string()),
    }
}

/// Run `f` with the GIL released (see the module doc for why this is sound with unsendable state).
pub(crate) fn nogil<T, F: FnOnce() -> T>(py: Python<'_>, f: F) -> T {
    struct Unsafe<X>(X);
    // SAFETY: Python::detach runs the closure on this thread; only the GIL is released meanwhile
    unsafe impl<X> Send for Unsafe<X> {}
    impl<X> Unsafe<X> {
        fn into_inner(self) -> X {
            self.0
        }
    }
    let w = Unsafe(f);
    // a method call on `w` captures the whole wrapper (a field access would capture the non-Send field)
    let r = py.detach(move || Unsafe(w.into_inner()()));
    r.into_inner()
}

/// Where the session's keys come from. `generate`: a fresh secret (OS entropy, or `seed` for reproducible tests)
/// and every key generated on the device.
#[pyclass(name = "KeySource", module = "perseus._pc", frozen)]
#[derive(Clone, Debug)]
pub struct PyKeySource {
    pub rot_steps: Vec<i64>,
    pub groups: Vec<Vec<i64>>,
    pub conj: bool,
    pub layout: String,
    pub band: Option<usize>,
    /// rotation steps whose keys are banded to `low_band` instead of `band` (their own session-wide table)
    pub low_steps: Vec<i64>,
    pub low_band: Option<usize>,
    pub seed: Option<u64>,
    /// a client's secret (`ClientSecret.to_bytes()`): the device generates its keys from it (tests)
    pub secret: Option<Vec<u8>>,
    /// the encapsulation keys without a bootstrap route: `export_ct(..., sparse=True)` switches to the sparse secret
    pub sparse_out: bool,
    /// an eager set for ciphertexts at or below `band` (`KeySetSpec::lean`): relin / conj banded too, no
    /// sparse -> dense key, no public key in the bundle (the session cannot encrypt)
    pub lean: bool,
}

impl PyKeySource {
    /// `low_steps` normalized mod N/2.
    pub(crate) fn low_set(&self, half: i64) -> BTreeSet<i64> {
        self.low_steps.iter().map(|s| s.rem_euclid(half)).filter(|&s| s != 0).collect()
    }
}

#[pymethods]
impl PyKeySource {
    /// `rot_steps`: rotation steps (any sign; normalized mod N/2). `groups`: step lists of hoisted / rotate-sum
    /// groups to build exact key tables for (any other list runs on the session-wide table). `layout`: "dense"
    /// (b and a resident: KskSource::Cached) or "packed" (28-bit b + seed, staged per key: KskSource::Regen).
    /// `band`: highest ciphertext top limb the rotation keys serve (None = full rows). `seed`: reproducible
    /// secret and keys (tests); None = OS entropy. `secret`: a client's secret (`ClientSecret.to_bytes()`) to
    /// generate from instead of a fresh one (tests comparing device keys with a client's).
    #[staticmethod]
    /// `sparse_out`: the dense -> sparse encapsulation keys even without a bootstrap route (`export_ct(..., sparse=True)`).
    /// `lean`: every key banded to `band` (relin and conj too), only the dense -> sparse encapsulation key, no public
    /// key: an eager session over ciphertexts at or below `band` that never bootstraps nor encrypts.
    /// `low_steps`, `low_band`: the steps of `rot_steps` rotated only at or below the lower top limb `low_band`,
    /// their keys banded there (a `LowP` chain: over that tier's special primes).
    #[pyo3(signature = (rot_steps, groups=Vec::new(), conj=true, layout="dense", band=None, seed=None, secret=None, sparse_out=false, lean=false, low_steps=Vec::new(), low_band=None))]
    #[allow(clippy::too_many_arguments)]
    fn generate(rot_steps: Vec<i64>, groups: Vec<Vec<i64>>, conj: bool, layout: &str, band: Option<usize>, seed: Option<u64>, secret: Option<Vec<u8>>, sparse_out: bool, lean: bool, low_steps: Vec<i64>, low_band: Option<usize>) -> PyResult<Self> {
        if layout != "dense" && layout != "packed" {
            return Err(PyValueError::new_err(format!("KeySource.layout = {layout:?}: dense | packed")));
        }
        if lean && band.is_none() {
            return Err(PyValueError::new_err("KeySource(lean=True) needs a band"));
        }
        if low_steps.is_empty() != low_band.is_none() || low_band.zip(band).is_some_and(|(l, b)| l >= b) {
            return Err(PyValueError::new_err("KeySource: low_steps come with a low_band below band"));
        }
        Ok(PyKeySource { rot_steps, groups, conj, layout: layout.to_string(), band, low_steps, low_band, seed, secret, sparse_out, lean })
    }
    #[getter]
    fn rot_steps(&self) -> Vec<i64> {
        self.rot_steps.clone()
    }
    fn __repr__(&self) -> String {
        format!(
            "KeySource.generate({} rotation steps, {} groups, conj={}, layout={:?}, band={:?})",
            self.rot_steps.len(),
            self.groups.len(),
            self.conj,
            self.layout,
            self.band
        )
    }
}

/// Session sizes (constructor keywords of `Session`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sizes {
    pub pool: usize,
    pub pt_slots: usize,
    pub encode_threads: usize,
    /// Low slots (`size={"lowPool": count, "lowRows": rows}`): ciphertexts of top limb < rows imported with
    /// `import_ct(..., low=True)`, each slot only `rows` Q rows long.
    pub low_pool: usize,
    pub low_rows: usize,
    /// A second class of low slots (`size={"lowPool2": count, "lowRows2": rows}`), e.g. taller than the first
    /// class for `Fhe.mod_raise(..., low=True)`; a low ciphertext takes the smallest free class that holds its rows.
    pub low_pool2: usize,
    pub low_rows2: usize,
    /// Seeded low slots (`size={"lowSeeded": count}`, of `lowRows` rows): c0 and its rows' c1 seeds, half a low slot;
    /// `import_ct(..., low=True, regen=True)` fills them and `mult_sum_many` draws c1 from the seeds.
    pub low_seeded: usize,
    /// Seeded low slots with c0 packed at `pc_kernels::PACK_BITS` bits per coefficient (`size={"lowPacked": 1}`): 7/8
    /// of c0's words; every prime of their rows must be below 2^PACK_BITS.
    pub low_packed: bool,
    /// Per-user result keys (`size={"userKeys": count}`): bottom-level master -> user switching keys, filled at run
    /// time (`Session.add_user`) and used by `export_ct_many(..., user=)`.
    pub user_keys: usize,
    /// Pack keys (`size={"packKeys": count, "packSub": stride}`): bottom-level keys to a client's pack secret with c1
    /// in the subring Z[X^stride], filled at run time (`Session.add_pack_key`) and used by `export_ct_many(...,
    /// pack=)`. Without `packSub` the stride is the chain's largest safe one (`pc_client::client::pack_max_stride`);
    /// a stride `pc_client::client::check_pack_stride` refuses fails before setup.
    pub pack_keys: usize,
    pub pack_sub: usize,
    /// Ciphertexts per key-switching launch (`size={"kMax": k}`, default 8): the K-batching bound sizing the
    /// key-switching workspace, the plans and the row tables (`MemCfg::k_max`).
    pub k_max: usize,
}

/// The model geometry the impl layer reads as `inf.size` (`Dims.from_inf`).
#[derive(Clone, Debug)]
pub(crate) struct Geometry {
    pub hid: usize,
    pub dim: usize,
    pub heads: usize,
    pub heads_real: usize,
    pub exp: usize,
    pub exp_real: usize,
    pub seq_len: usize,
}

/// What a planned session is sized for (`Session(programs=...)`): the compiled block programs (their slots, key
/// groups, refresh routes and rotation steps), the replay rules (the plans' runtime Shadow), the registers that
/// carry ciphertexts across blocks and tokens (block exits, KV states), the plaintext store's size, and the steps
/// a dynamic rotation may take.
#[derive(Clone)]
pub(crate) struct PlanSpec {
    pub programs: Vec<Program>,
    pub shadows: Vec<pc_shadow::ShadowConfig>,
    pub regs: usize,
    /// per register, the richest level it carries (its rows `0..=top`); empty = every register full-layout
    pub reg_levels: Vec<u32>,
    pub pt_rows: usize,
    /// the levels of the plaintexts the setup stages (one per distinct key): the store's slot classes
    pub pt_levels: Vec<u32>,
    pub dyn_rot: Vec<i64>,
    pub stc_cache: usize,
    pub use_graphs: bool,
    /// compare every eager step's output metadata with the compiled one (debug)
    pub check_meta: bool,
    /// streamed linears: name -> rows (`Kind::CoeffSum` weight rows the host streams per block)
    pub streams: BTreeMap<String, usize>,
    /// device weight frames (>= 1)
    pub stream_frames: usize,
    /// pinned KV units: (units, live rows per unit, device pages); None = KV through the registers
    pub kv: Option<(Vec<usize>, Vec<usize>)>,
    /// PC_KV_HOMES: per KV unit, (the helper that keeps it, 0 = this device; its live rows): a unit a helper keeps has a
    /// one-row page here (both, under PC_REPLICA_CHECK) and its page in that helper's replica lane. Empty: none.
    pub kv_home: Vec<(u8, usize)>,
    /// exec.coeff_ntt_gb: device GB of stored NTT rows of the streamed weights (0 = none)
    pub coeff_ntt_gb: f64,
}

/// The streamed linears: row counts (bind's frame layout) and, once `Session.stream_weights` uploaded them, their
/// pinned host rows (the ring's upload source).
pub(crate) struct StreamReg {
    pub rows: BTreeMap<String, usize>,
    pub pinned: HashMap<String, pc_cuda::PinnedBuf<f32>>,
}

impl pc_program::bind::StreamSource for StreamReg {
    fn rows(&self, linear: &str) -> Option<usize> {
        self.rows.get(linear).copied()
    }
}

impl pc_program::residency::StreamHost for StreamReg {
    fn pinned(&self, linear: &str) -> Option<&pc_cuda::PinnedBuf<f32>> {
        self.pinned.get(linear)
    }
}

/// The planned runtime: the refresh routes the programs use, their work buffers, the shared ciphertext slab, the
/// registers, the bound blocks (`Program.bind`) and the replayer. Field order = drop order (graphs before the
/// routes whose tables they read).
pub(crate) struct Planned {
    pub bounds: Vec<PBound<'static, W>>,
    /// the PCMM service behind the programs' `Finish` ops; before the routes it runs on
    pub pcmm: Option<crate::pcmm::PcmmRt>,
    /// the CCMM service, likewise
    pub ccmm: Option<crate::matmul::CcmmRt>,
    /// the TFHE service, likewise
    pub tfhe: Option<crate::tfhe::TfheRt>,
    /// the functional-bootstrap service, likewise
    pub fbs: Option<crate::fbs::FbsRt>,
    /// per bound block: its runtime Shadow (the plan's landings)
    pub shadows: Vec<Shadow>,
    pub replayer: Replayer,
    pub slab: Slab<'static, W>,
    pub regs: Vec<Ct<'static, W>>,
    pub work: BtsWork<'static, W>,
    pub dense: Option<StcFirstRoute<'static, W, M>>,
    /// the dense route in the shipped order (sites without StC-first)
    pub plain: Option<pc_gpu::bts::dense::DenseRoute<'static, W, M>>,
    pub sparse: Vec<SparseBRoute<'static, W>>,
    /// the classic multi-stage sparse routes (slot counts past FIDESLIB_BTS_SPARSE_B_MAX)
    pub classic: Vec<pc_gpu::bts::sparse_classic::SparseClassicRoute<'static, W, M>>,
    pub spru: Option<SpruRoute<'static, W>>,
    #[allow(dead_code)]
    pub spru_secret: Option<DevSecret<'static, W>>,
    pub spec: PlanSpec,
    /// arena bytes reserved for the programs' key groups (bind carves them)
    pub group_bytes: usize,
    pub stats: PlannedStats,
    /// the side lane the replay schedules a block's off-critical-path steps on
    pub side: Option<SideLane<'static, W>>,
    /// the remote refresh device (`PC_REMOTE_DEVICE`): the second half of every refresh batch runs there
    pub remote: Option<crate::remote::RemoteDev>,
    /// the helper devices after the first (`fleet::Fleet`)
    pub helpers: Vec<crate::remote::RemoteDev>,
    /// streamed weights: the device expander, the weight frames, the pinned rows, the blocks' run order
    pub coeff: Option<pc_gpu::encode_dev::CoeffRowsDevice<'static, W>>,
    pub ring: Option<pc_program::residency::StreamRing<'static, 'static>>,
    pub streams: StreamReg,
    /// per bound block: the id of its weight frame content (equal linears = equal id, whatever the program class)
    pub stream_tag: Vec<Option<usize>>,
    /// frame layouts by id; the ids in run order (`Session.stream_order`)
    pub tag_layouts: Vec<pc_program::bind::StreamLayout>,
    pub stream_order: Vec<usize>,
    /// per (frame id, device): the frame rows that device's sums have read so far (`Replayer::stream_rows`)
    pub stream_need: std::collections::HashMap<(usize, usize), pc_program::residency::Rows>,
    /// pinned KV units
    pub kv: Option<pc_program::kv::PinnedKv<'static, 'static, W>>,
    /// events of the ring / KV uploads: after them (they borrow it)
    #[allow(dead_code)]
    pub stream_events: Box<EventPool>,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct PlannedStats {
    pub runs: u64,
    pub host_us: f64,
    pub launch_us: f64,
    pub cache_evictions_seen: u64,
}

impl Planned {
    pub fn routes(&self) -> Routes<'_, 'static, W, M> {
        let mut r = Routes::new();
        if let Some(d) = &self.dense {
            r.add(d);
        }
        if let Some(d) = &self.plain {
            r.add(d);
        }
        for x in &self.sparse {
            r.add(x);
        }
        for x in &self.classic {
            r.add(x);
        }
        if let Some(x) = &self.spru {
            r.add(x);
        }
        r
    }
    pub fn locks(&self) -> Vec<&dyn CaptureLock> {
        self.dense.iter().flat_map(|d| d.last.iter().map(|l| l as &dyn CaptureLock)).collect()
    }
}

/// Mutable device state (borrowed `&mut` per op).
pub(crate) struct State {
    /// the planned runtime (a `Session(programs=...)`); first: dropped before everything it borrows
    pub planned: Option<Planned>,
    pub ops: Ops<'static, W>,
    pub pts: PtStore<'static, 'static, W>,
    pub ex: Executor<'static, W>,
    pub keys: KeySet<'static, W>,
    pub plans: KsPlans<'static>,
    pub groups: Groups,
    /// secret-key encryption with a secret, public-key encryption (the bundle's key) without
    pub enc: Encryptor<'static, W>,
    /// the device secret and the decryptors; None on a session built from a client's key bundle
    pub secret: Option<SecretSide>,
    /// the host secret, kept until the keys made from it on the host (PCMM / CCMM) exist: `Session.drop_secret()`
    pub sk: Option<SecretKey>,
    pub prng: Prng,
    /// the `PtStore`'s staging events: declared after `pts`, which borrows them (owned here, never read)
    #[allow(dead_code)]
    pub pt_events: Box<EventPool>,
    /// host values of the named slot plaintexts (`set_slot_pt`), encoded per level on use
    pub named: HashMap<String, Named>,
    /// cached plaintexts (`mult_cached` / `stage_pts`): tag -> host values and the levels encoded
    pub cached: HashMap<String, Named>,
    pub enc_hits: u64,
    pub enc_misses: u64,
    /// the plaintext position cache (`PtStore.cache` / `restore`): encodings and their metas, in its own arena
    /// `PtStore.stage_pinned`: the slot values of each plaintext name, kept in pinned host memory for the session
    pub pt_pins: std::collections::HashMap<String, pc_cuda::PinnedBuf<f64>>,
    pub pt_cache: Vec<(DBuf<'static, Compute, W>, PtMeta)>,
    /// declared after `pt_cache`, which borrows it
    #[allow(dead_code)]
    pub pt_cache_arena: Option<Box<Arena>>,
    /// per-user result keys (`size={"userKeys"}`)
    pub users: Option<Users>,
    /// pack keys (`size={"packKeys"}`)
    pub packs: Option<Packs>,
}

/// The pack key slots and their switch's tables.
pub(crate) struct Packs {
    pub plan: pc_gpu::ks::PackPlan<'static>,
    pub slots: Vec<pc_gpu::ks::PackKey<'static, W>>,
    pub names: HashMap<String, usize>,
    pub free: Vec<usize>,
}

/// Per-user master -> user switching keys: carved slots, their key groups, the names holding them.
pub(crate) struct Users {
    pub slots: Vec<pc_gpu::keys::DevKsk<'static, W>>,
    pub groups: Vec<KeyGroup<'static>>,
    pub names: HashMap<String, usize>,
    pub free: Vec<usize>,
}

/// What only a session holding the secret has.
pub(crate) struct SecretSide {
    pub secret: DevSecret<'static, W>,
    /// bottom-pair and 4-row decryptors (a value above q0 q1 / 2 at its scale decodes from 4 rows), and a 3-row one
    /// for a lean chain's level 48 (q0 q1 q2: the deepest a value sits once realized, below its 4 rows)
    pub dec2: Decryptor<'static, W>,
    pub dec3: Decryptor<'static, W>,
    pub dec4: Decryptor<'static, W>,
}

#[derive(Clone, Debug)]
pub(crate) struct Named {
    pub values: Vec<pc_core::encode::Complex>,
    /// levels with a device encoding (the store may have dropped one under LRU since; `PtStore::has` decides)
    pub levels: BTreeSet<u32>,
}

/// Setup-built key-switching tables: one session-wide group of every rotation key (+ conj), the exact groups of
/// `KeySource.groups`, and the relinearization key.
pub(crate) struct Groups {
    pub all: Option<KeyGroup<'static>>,
    pub steps: BTreeSet<i64>,
    /// `KeySource.low_steps` and their keys' table (banded lower than the others: a table of their own).
    pub low: Option<KeyGroup<'static>>,
    pub low_steps: BTreeSet<i64>,
    pub exact: BTreeMap<Vec<i64>, KeyGroup<'static>>,
    pub relin: KeyGroup<'static>,
    pub conj: Option<KeyGroup<'static>>,
    /// The dense -> sparse encapsulation key (`KeySource(sparse_out=True)`).
    pub d2s: Option<KeyGroup<'static>>,
    pub half: i64,
}

impl Groups {
    pub fn has_step(&self, s: i64) -> bool {
        let k = s.rem_euclid(self.half);
        k == 0 || self.steps.contains(&k)
    }
}

impl RotKeys for Groups {
    fn group(&self, steps: &[i64]) -> Option<&KeyGroup<'_>> {
        if let Some(g) = self.exact.get(steps) {
            return Some(g);
        }
        // the low-banded steps have their own table (step 0 goes with either)
        let low = |s: &&i64| self.low_steps.contains(&s.rem_euclid(self.half));
        match steps.iter().filter(low).count() {
            0 if steps.iter().all(|&s| self.has_step(s)) => self.all.as_ref(),
            k if k > 0 && k == steps.iter().filter(|s| s.rem_euclid(self.half) != 0).count() => self.low.as_ref(),
            _ => None,
        }
    }
}

/// Everything a session owns. Field order = drop order (see the module doc).
pub(crate) struct Dev {
    pub st: RefCell<State>,
    pub pool: CtPool<'static, W>,
    pub ctx: Context<'static, W, M>,
    pub sh: Shadow,
    pub source: KskSource,
    pub radix_bits: u32,
    pub complex: bool,
    pub geometry: Geometry,
    pub debug_refresh: bool,
    pub frozen: std::cell::Cell<bool>,
    pub mem_report: String,
    pub keygen_s: f64,
    pub setup_s: f64,
    arena: Box<Arena>,
    pub device: Device,
}

impl Drop for Dev {
    fn drop(&mut self) {
        // nothing in flight may still read or write the arena when it is freed
        let ex = &self.st.get_mut().ex;
        let _ = (ex.compute.sync(), ex.aux.sync(), ex.side.sync(), ex.copy.sync());
        if std::env::var("PC_BTS_COUNT").is_ok_and(|v| v.trim() == "1") {
            use pc_program::replay::{BTS_BATCHES, BTS_BATCH_CTS, BTS_PAIRS, BTS_SINGLE};
            use std::sync::atomic::Ordering::Relaxed;
            eprintln!(
                "[bts-count] eager refreshes: {} single bootstrap steps, {} complex pairs, {} batches of {} ciphertexts",
                BTS_SINGLE.load(Relaxed),
                BTS_PAIRS.load(Relaxed),
                BTS_BATCHES.load(Relaxed),
                BTS_BATCH_CTS.load(Relaxed)
            );
        }
    }
}

impl Dev {
    pub fn arena(&self) -> &Arena {
        &self.arena
    }
    /// The arena with the session's lifetime (setup-time carving by `Program.bind`; see `pool`).
    pub fn arena_static(&self) -> &'static Arena {
        // SAFETY: the arena is boxed inside this `Dev`, owned by an `Rc` that every carved object's holder keeps
        // alive (a bound block lives in `State::planned`, dropped before the arena by field order)
        unsafe { &*(self.arena.as_ref() as *const Arena) }
    }
    /// The pool with the session's lifetime (the `Ct` handles carry an `Rc<Dev>` that keeps it alive).
    pub fn pool(&self) -> &'static CtPool<'static, W> {
        // SAFETY: `pool` lives inside an `Rc<Dev>` (stable address); every handle acquired from it is held by a `Ct`
        // that also holds an `Rc<Dev>` declared after the handle, so the pool outlives every reference
        unsafe { &*(&self.pool as *const CtPool<'static, W>) }
    }
    pub fn n(&self) -> usize {
        self.ctx.lay.n
    }
    pub fn slots(&self) -> usize {
        self.ctx.lay.n / 2
    }
    pub fn level_limit(&self) -> u32 {
        self.sh.cfg.bts.level_limit
    }
    /// The dense shipped-order landing (the encode level of fresh token inputs, the C++ `bootstrap_output_level`).
    pub fn bts_out(&self) -> u32 {
        self.landing_dense().level
    }
    pub fn landing_dense(&self) -> Landing {
        let b = &self.sh.cfg.bts;
        b.dense_shipped.or_else(|| b.landings.get(&0).copied()).unwrap_or(Landing { level: b.bootstrap_level, deg: 1 })
    }
    pub fn payload(&self) -> pc_core::encode::Payload {
        if self.complex {
            pc_core::encode::Payload::Complex
        } else {
            pc_core::encode::Payload::Real
        }
    }
    pub fn check_frozen(&self) -> PyResult<()> {
        if !self.frozen.get() {
            return Err(PyRuntimeError::new_err("Session: call complete_setup() before running ops"));
        }
        Ok(())
    }
}

fn knob(cfg: Option<i64>, default: i64, name: &str) -> PyResult<i64> {
    let v = cfg.unwrap_or(default);
    if v < 0 {
        return Err(crate::ConfigError::new_err(format!("{name} = {v} must be >= 0")));
    }
    Ok(v)
}

/// bts.em_table "deg:da[:K]" (runtime switch PC_BTS_EM_TABLE; unset: the frozen table): the dense routes' EvalMod series
/// at K (default 16; the dense CtS scales by 1 / K) as the Chebyshev interpolant of degree `deg` followed by `da` double
/// angles (`pc_shadow::evalmod::sine_base`);
/// fewer double angles on a longer series land shallower (47:2 two composite levels, 23:4 one): the compile's dense
/// landings follow (`pc_program::compile::dense_em_shift`), the plan's must be made for the same table.
fn dense_em_table(cfg: &pc_config::Config, setup: &mut BtsSetup) -> PyResult<()> {
    let Some(v) = cfg.bts.em_table.as_deref().map(str::trim).filter(|v| !v.is_empty()) else { return Ok(()) };
    let (d, r, k) = pc_shadow::evalmod::parse_em_table_k(v).ok_or_else(|| crate::ConfigError::new_err(format!("bts.em_table = {v:?}: deg:da[:K] (e.g. 47:2, 47:3:24)")))?;
    setup.boot_k = k;
    setup.evalmod_coeffs = pc_shadow::evalmod::sine_base(k, r, d);
    setup.evalmod_da_its = r;
    Ok(())
}

/// bts.em_low: the second EvalMod series of the StC-first route's cut raise variants (pc-gpu `BtsSetup::em_low`).
fn em_low(cfg: &pc_config::Config) -> PyResult<Option<pc_gpu::bts::EmLow>> {
    let Some(v) = cfg.bts.em_low.as_deref().map(str::trim).filter(|v| !v.is_empty()) else { return Ok(None) };
    pc_gpu::bts::EmLow::parse(v).map(Some).ok_or_else(|| crate::ConfigError::new_err(format!("bts.em_low = {v:?}: <w14|frozen|deg:da>[@drop,...]")))
}

/// bts.sb_em_table: SparseB's K = 16 EvalMod series ("w14": pc-core `SPARSE_B_K16_W14`, the frozen table's degree and
/// products); unset or empty = the frozen table (an empty `SparseBCfg::em_coeffs`).
/// "deg:da": `pc_shadow::evalmod::sine_base` at K = 16 with `da` double angles (fewer land shallower: the compile's
/// SparseB landings follow, `pc_program::compile::sb_em_shift`).
fn sb_em_table(v: &Option<String>, k: f64) -> PyResult<(Vec<f64>, u32)> {
    let da = pc_core::bts_setup::SPARSE_B_DA_ITS;
    let bad = |s: &str| crate::ConfigError::new_err(format!("bts.sb_em_table = {s:?}: 'w14' or deg:da, with bts.sparse_b_k = 16 (here {k})"));
    match v.as_deref().map(str::trim) {
        None | Some("") => Ok((Vec::new(), da)),
        Some("w14") if k == pc_core::bts_setup::EVALMOD_K => Ok((pc_core::bts_setup::SPARSE_B_K16_W14.to_vec(), da)),
        Some(s) if k == pc_core::bts_setup::EVALMOD_K && s.contains(':') => {
            let (d, r) = pc_shadow::evalmod::parse_em_table(s).ok_or_else(|| bad(s))?;
            Ok((pc_shadow::evalmod::sine_base(k, r, d), r))
        }
        Some(s) => Err(bad(s)),
    }
}

/// The rotation steps of LT stages (BSGS babies, the giant stride, the offset).
fn lt_steps(geoms: &[pc_gpu::bts::cts::LtGeom], n: usize) -> BTreeSet<i64> {
    let mut steps = BTreeSet::new();
    for g in geoms {
        for i in 1..g.b {
            steps.insert(((i * g.stride) % (n / 2)) as i64);
        }
        if g.g > 1 {
            steps.insert(((g.b * g.stride) % (n / 2)) as i64);
        }
        steps.insert(g.offset.rem_euclid((n / 2) as i64));
    }
    steps.remove(&0);
    steps
}

/// Constant-ring size of a planned session, in pushes of the largest kind (`ConstRing::slot_words`): 8192, or with
/// CUDA graphs room for every constant the captured programs push at once (a scalar op or a scalar prelude one row
/// table, a refresh or an external finish a few), each counted constant as a two-table push (a quarter of the
/// largest), counted twice over.
fn const_slots(ps: &PlanSpec) -> usize {
    if !ps.use_graphs {
        return 8192;
    }
    let mut n = 0;
    for p in &ps.programs {
        for m in p.ops.iter().flat_map(|o| o.members()) {
            n += match &m.kind {
                Kind::AddConst(_) | Kind::MultConst(_) => 2,
                Kind::Bootstrap(_) => 16,
                Kind::Finish { .. } => 16 * m.outs.len(),
                _ => 0,
            };
            n += m.pre.iter().filter(|x| matches!(x, pc_shadow::Prelude::ScalarAdjust(..))).count();
        }
    }
    // twice over, 4 units each (a two-table push), in units of the largest push
    (2 * n * 4).div_ceil(2 * pc_gpu::ops::WSUM_MAX).max(8192)
}

/// The mode-2 last-stage keys (`stc_first` `CacheKey`: raise variant, the stage's CF, the input scale) the programs'
/// StC-first refreshes can ask for, counted by what sets the input scale: a planned refresh's by its input level and
/// degree (at the reference CF), a PCMM finish's also by the linear's output shift (at its own CF). Inputs past the
/// entry level run the shipped order. A count, not the keys: equal scales reached two ways count twice.
fn stc_first_keys(progs: &[Program], n: usize, entry_level: u32, cf_default: u32, cf_ref: u32) -> usize {
    let mut keys: BTreeSet<(u32, u32, u32, u8, u32)> = BTreeSet::new();
    for p in progs {
        // a refresh pair's last stage: cf_ref, or the larger member's CF + 1 at or above it (bts.pair_cf_max)
        for o in &p.ops {
            let m = o.members();
            if m.len() == 2 && m.iter().all(|x| matches!(x.kind, Kind::Bootstrap(s) if RouteKind::of(&p.bts_sites[s as usize].route, n) == RouteKind::StcFirst && p.bts_sites[s as usize].route.real)) {
                let rs: Vec<&pc_shadow::Route> = m.iter().filter_map(|x| if let Kind::Bootstrap(s) = x.kind { Some(&p.bts_sites[s as usize].route) } else { None }).collect();
                let x = p.vars[m[0].ins[0] as usize].meta;
                let cf = rs.iter().map(|r| r.cf.unwrap_or(cf_default)).max().unwrap_or(cf_default);
                if x.level <= entry_level && cf >= cf_ref {
                    keys.insert((rs.iter().map(|r| r.raise_drop).min().unwrap_or(0), cf + 1, x.level, x.deg, 0));
                }
            }
        }
        for m in p.ops.iter().flat_map(|o| o.members()) {
            match &m.kind {
                Kind::Bootstrap(s) => {
                    let r = &p.bts_sites[*s as usize].route;
                    let x = p.vars[m.ins[0] as usize].meta;
                    if RouteKind::of(r, n) == RouteKind::StcFirst && x.level <= entry_level {
                        keys.insert((r.raise_drop, r.cf.unwrap_or(cf_default).max(cf_ref), x.level, x.deg, 0));
                    }
                }
                Kind::Finish { desc: Some(d), .. } => {
                    // a PCMM finish refreshes every output under its own drop, from its inputs' scale
                    if let Some(d) = crate::pcmm::Desc::parse(d) {
                        for drop in d.drops() {
                            for &v in &m.ins {
                                let x = p.vars[v as usize].meta;
                                keys.insert((drop, 0, x.level, x.deg, d.shift + 1));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }
    keys.len()
}

/// Words of the held rotation chains' ModUp workspace (`ks::KsWork` digits at the session's `k_max`) when some
/// program has a held chain, else 0 (`Slab::new`).
fn held_words(ps: &PlanSpec, lay: &pc_gpu::Layout, dnum: usize, k_max: usize) -> usize {
    if ps.programs.iter().any(|p| p.rotation_chains().iter().any(|c| c.held)) {
        KsWork::<W>::words(lay, k_max, dnum)[0]
    } else {
        0
    }
}

/// The refresh routes a set of programs uses (`replay_g0::run`'s recipe, over every block).
struct RouteNeeds {
    dense_drops: BTreeSet<u32>,
    real: bool,
    n_dense: usize,
    /// dense sites on the shipped order (no StC-first): `DenseRoute`
    plain_drops: BTreeSet<u32>,
    plain_real: bool,
    /// the largest refresh batch the programs run on `DenseRoute` (at most `GRID_INPUTS`, the most a launch takes;
    /// 1 = none)
    plain_k: usize,
    sparse: BTreeMap<u32, BTreeSet<u32>>,
    /// classic sparse routes (`Route::sparse_b` off): slots -> raise drops
    classic: BTreeMap<u32, BTreeSet<u32>>,
    spru_h: Option<u32>,
    /// raise drops of the SPRU sites (`SpruCfg::drops` bit set)
    spru_drops: u32,
    /// (level, deg, raise drop) of the left operands of the programs' CCMM finishes (SinCBoot's stc_high shapes)
    ccmm_levels: BTreeSet<(u32, u8, u32)>,
}

/// `PC_DENSE_BATCH`: `DenseRoute` takes the programs' refresh batches (see `RouteNeeds::plain_k`). Default: only with
/// a remote refresh device (`PC_REMOTE_DEVICE`), which splits them; on one device a batch costs more per ciphertext
/// than one refresh at a time (Llama-8B prefill +0.7 % in fours). `2`..`4`: at most that many a launch
/// (`pc_program::program::dense_batch`).
fn dense_batch() -> bool {
    match pc_program::program::dense_batch() {
        Some(k) => k > 1,
        None => crate::remote::requested().ok().flatten().is_some(),
    }
}

fn route_needs(progs: &[Program], n: usize) -> RouteNeeds {
    let mut r = RouteNeeds { dense_drops: BTreeSet::new(), real: false, n_dense: 0, plain_drops: BTreeSet::new(), plain_real: false, plain_k: 1, sparse: BTreeMap::new(), classic: BTreeMap::new(), spru_h: None, spru_drops: 0, ccmm_levels: BTreeSet::new() };
    for p in progs {
        // a PCMM finish refreshes its outputs on the StC-first dense route (its raise drop's variant)
        for op in &p.ops {
            for m in op.members() {
                if let Kind::Finish { desc: Some(d), .. } = &m.kind {
                    if let Some(d) = crate::pcmm::Desc::parse(d) {
                        r.dense_drops.insert(d.raise_drop);
                        r.dense_drops.extend(d.raise_drops.iter().flatten().copied());
                        r.n_dense += 1;
                    } else if let Some(fd) = crate::fbs::Desc::parse(d) {
                        // a functional bootstrap: the StC-first route's drop-0 variant, its real chain when real
                        r.dense_drops.insert(0);
                        r.real |= fd.real;
                        r.n_dense += 1;
                    } else if crate::tfhe::Desc::parse(d).is_some() {
                        // a TFHE LUT: the switch between the StC-first route's halves, no raise drop
                        r.dense_drops.insert(0);
                        r.n_dense += 1;
                    } else if let Some(cd) = crate::matmul::CcmmDesc::parse(d) {
                        // a CCMM's SinCBoot: the StC-first route under its raise drop (PF_CCMM_RAISE)
                        r.dense_drops.insert(cd.raise_drop);
                        r.n_dense += 1;
                        // every left operand: each carries its own SinCBoot state (they may sit at different levels)
                        for &a in m.ins.iter().take(pc_core::ccmm_keys::NBIG) {
                            let am = p.vars[a as usize].meta;
                            r.ccmm_levels.insert((am.level, am.deg, cd.raise_drop));
                        }
                    }
                }
            }
        }
        for op in &p.ops {
            let m = op.members();
            if let (true, Kind::Bootstrap(s)) = (m.len() > 1, &m[0].kind) {
                if p.bts_sites.get(*s as usize).is_some_and(|x| RouteKind::of(&x.route, n) == RouteKind::Dense) {
                    r.plain_k = r.plain_k.max(m.len().min(pc_program::program::dense_cap()));
                }
            }
        }
        for s in &p.bts_sites {
            match RouteKind::of(&s.route, n) {
                RouteKind::Spru { h, .. } => {
                    r.spru_h = Some(h);
                    r.spru_drops |= 1 << s.route.raise_drop.min(31);
                }
                RouteKind::Sparse(sl) if !s.route.sparse_b => {
                    r.classic.entry(sl).or_default().insert(s.route.raise_drop);
                }
                RouteKind::Sparse(sl) => {
                    r.sparse.entry(sl).or_default().insert(s.route.raise_drop);
                }
                RouteKind::Dense => {
                    r.plain_drops.insert(s.route.raise_drop);
                    r.plain_real |= s.route.real;
                }
                _ => {
                    r.dense_drops.insert(s.route.raise_drop);
                    r.real |= s.route.real;
                    r.n_dense += 1;
                }
            }
        }
    }
    r
}

fn prog_steps(p: &Program, half: i64) -> BTreeSet<i64> {
    let mut s = BTreeSet::new();
    for op in &p.ops {
        for m in op.members() {
            match &m.kind {
                Kind::Rotate(k) => {
                    s.insert(k.rem_euclid(half));
                }
                Kind::RotateSum(v) => s.extend(v.iter().map(|k| k.rem_euclid(half))),
                _ => {}
            }
        }
    }
    s
}

/// `PC_LOW_KEYS=1` (default off): the programs' rotations at the lowest limb tops take level keys over the fewest
/// special primes that cover the digit there (`KskShape::low`), carved beside the shared rotation keys.
fn low_keys_on() -> bool {
    std::env::var("PC_LOW_KEYS").is_ok_and(|v| v.trim() == "1")
}

/// (limb top, step) of every rotation of the programs at a top with a level key shape.
fn low_rots(programs: &[Program], chain: &Chain) -> BTreeSet<(usize, i64)> {
    let half = (chain.n / 2) as i64;
    let mut s = BTreeSet::new();
    for m in programs.iter().flat_map(|p| p.ops.iter().flat_map(move |op| op.members().iter().map(move |m| (p, m)))) {
        let (p, m) = m;
        let steps: &[i64] = match &m.kind {
            Kind::Rotate(k) => std::slice::from_ref(k),
            Kind::RotateSum(v) => v,
            _ => continue,
        };
        let Some(top) = m.ins.first().and_then(|&v| chain.top_at(p.vars[v as usize].meta.level)) else { continue };
        if KskShape::low(chain, top).is_some() {
            s.extend(steps.iter().map(|k| (top, k.rem_euclid(half))).filter(|x| x.1 != 0));
        }
    }
    s
}

/// (expander scratch rows, weight frame rows) the programs' streamed-weight sums need (0, 0 = none).
fn stream_needs(ps: &PlanSpec) -> PyResult<(usize, usize)> {
    let shape = ps.shadows.first().map(|c| c.chain).ok_or_else(|| PyValueError::new_err("Session(programs=[]): no program"))?;
    let reg = StreamReg { rows: ps.streams.clone(), pinned: HashMap::new() };
    let mut rows = 0;
    let mut frame = 0;
    let mut streaming = 0;
    for p in &ps.programs {
        let r = pc_program::bind::coeff_rows_needed(p, shape);
        streaming += (r > 0) as usize;
        rows = rows.max(r);
        let l = pc_program::bind::stream_layout(p, &reg).map_err(|m| PyValueError::new_err(format!("{}: streamed linears not declared in Session(streams=...): {}", p.block, m.join(", "))))?;
        frame = frame.max(l.total as usize);
    }
    if rows > 0 && ps.stream_frames < 1 {
        return Err(crate::ConfigError::new_err(format!("Session(stream_frames={}): >= 1 weight frame", ps.stream_frames)));
    }
    // stored NTT rows are keyed by their weight frame address: one streaming program, its frame staged once
    if ps.coeff_ntt_gb > 0.0 && streaming != 1 {
        return Err(crate::ConfigError::new_err(format!("exec.coeff_ntt_gb={} (PC_COEFF_NTT_GB): stored NTT rows serve one streaming program; the session has {streaming}", ps.coeff_ntt_gb)));
    }
    Ok((rows, frame))
}

/// PC_STREAM_HELD: the streamed weight rows this device and each helper have room to keep (None: weight frames).
fn held_rows(ps: &PlanSpec) -> PyResult<Option<(usize, usize)>> {
    let devs = crate::remote::devices();
    if pc_program::replica::held_share(devs).is_none() {
        return Ok(None);
    }
    let reg = StreamReg { rows: ps.streams.clone(), pinned: HashMap::new() };
    let mut seen: Vec<pc_program::bind::StreamLayout> = vec![];
    let (mut here, mut there) = (0usize, 0usize);
    for p in &ps.programs {
        let l = pc_program::bind::stream_layout(p, &reg).map_err(PyValueError::new_err)?;
        if l.total > 0 && !seen.contains(&l) {
            let room = pc_program::replica::held_room(l.total, devs);
            here += room[0] as usize;
            there += room[1] as usize;
            seen.push(l);
        }
    }
    Ok(Some((here, if devs > 1 { there } else { 0 })))
}

#[allow(clippy::too_many_lines)]
#[allow(clippy::too_many_arguments)]
/// The keys and refresh routes a session needs (no device): the key set, every key shape, the route plans.
pub(crate) struct Needs {
    layout: KskLayout,
    steps: BTreeSet<i64>,
    spec: KeySetSpec,
    shapes: Vec<KskShape>,
    needs: Option<RouteNeeds>,
    splan: Option<StcFirstPlan>,
    dplan: Option<pc_gpu::bts::dense::DensePlan>,
    sb_cfgs: Vec<SparseBCfg>,
    spru_cfg: Option<SpruCfg>,
    cplans: Vec<pc_gpu::bts::sparse_classic::ClassicPlan>,
    /// PC_EM_LEVEL_KEYS: the level relinearization keys (EvalMod relinearization tops 16..=46)
    levels: Vec<pc_gpu::keys::LevelRelinSpec>,
    /// Keys outside `spec`: sparse -> dense rotation keys (`bts.merge_s2d`) and P' rotation keys (`bts.stc_ps`).
    extra: pc_gpu::keys::ExtraKeySpec,
}

fn key_needs(cfg: &pc_config::Config, ks: &PyKeySource, chain: &Chain, plan: &Option<PlanSpec>, pcmm: &Option<crate::pcmm::PcmmPlan>, ccmm: &Option<crate::matmul::CcmmPlan>) -> PyResult<Needs> {
    let e = gerr;
    let n = chain.n;
    let layout = match ks.layout.as_str() {
        "packed" => KskLayout::packed_for::<W>(chain).map_err(e)?,
        _ => KskLayout::Dense,
    };
    let half = (n / 2) as i64;
    let mut steps: BTreeSet<i64> = ks.rot_steps.iter().map(|s| s.rem_euclid(half)).collect();
    for g in &ks.groups {
        steps.extend(g.iter().map(|s| s.rem_euclid(half)));
    }
    // planned: the programs' rotations, every route's LT steps, the dynamic rotations (full rows: the routes'
    // LTs read every limb)
    let mut full: BTreeSet<i64> = BTreeSet::new();
    let mut needs: Option<RouteNeeds> = None;
    let mut splan: Option<StcFirstPlan> = None;
    let mut dplan: Option<pc_gpu::bts::dense::DensePlan> = None;
    let mut sb_cfgs: Vec<SparseBCfg> = vec![];
    let mut spru_cfg: Option<SpruCfg> = None;
    let mut cplans: Vec<pc_gpu::bts::sparse_classic::ClassicPlan> = vec![];
    let mut extra = pc_gpu::keys::ExtraKeySpec::default();
    if let Some(ps) = &plan {
        let rn = route_needs(&ps.programs, n);
        // FIDESLIB_CTS_ALT_BUDGET: the dense routes' raise variants of drop >= 1 on a CtS one stage longer
        let cts_alt = knob(cfg.bts.cts_alt_budget, 0, "bts.cts_alt_budget")? as u32;
        // PC_LT_TAILS (default on) / PC_EM_FUSE_RESCALE (default off): pc-gpu BtsSetup::lt_tails / em_fuse_rescale
        let (lt_tails, em_fuse) = (cfg.bts.lt_tails.unwrap_or(true), cfg.bts.em_fuse_rescale.unwrap_or(false));
        // PC_BTS_MERGE_S2D / PC_BTS_STC_PS (default off): key-set switches (pc-gpu BtsSetup::merge_s2d / stc_ps)
        let (merge_s2d, stc_ps) = (cfg.bts.merge_s2d.unwrap_or(false), knob(cfg.bts.stc_ps, 0, "bts.stc_ps")? as usize);
        for p in &ps.programs {
            steps.extend(prog_steps(p, half));
        }
        steps.extend(ps.dyn_rot.iter().map(|k| k.rem_euclid(half)));
        if low_keys_on() {
            extra.rots_low = low_rots(&ps.programs, chain).into_iter().collect();
        }
        if rn.n_dense > 0 {
            let mut setup = BtsSetup::n32_shipped();
            setup.raise_drops = rn.dense_drops.iter().copied().collect();
            setup.real = rn.real;
            // batched PCMM finishes run K-member refreshes on this route (its work buffers)
            setup.k_max = pcmm.as_ref().map_or(1, |p| p.batch.max(1));
            setup.cts_alt_budget = cts_alt;
            (setup.lt_tails, setup.em_fuse_rescale) = (lt_tails, em_fuse);
            (setup.merge_s2d, setup.stc_ps) = (merge_s2d, stc_ps);
            dense_em_table(cfg, &mut setup)?;
            setup.em_low = em_low(cfg)?;
            let mut sfs = StcFirstSetup::n32_shipped();
            // FIDESLIB_BTS_STC_FIRST_CF: the route's default CF (a site's own Route::cf wins); 13 shipped
            if let Some(cf) = cfg.bts.stc_first_cf {
                sfs.cf_default = Some(cf as u32);
            }
            sfs.cache_slots = ps.stc_cache.max(1);
            if pcmm.is_some() {
                // a lean chain's PCMM inputs take their own fixed StC stages (no-op on a composite chain)
                sfs.own_split = Some(pc_gpu::bts::stc_first::THIN_SPLIT_PCMM);
            }
            if ccmm.is_some() {
                // the CCMM operands' stc_high (50, skip 1) and SinCBoot's stage 0 for every left-operand state, plus
                // the calibration probes' (fresh tokens at the bootstrap output level)
                let shc = ps.shadows.first().ok_or_else(|| PyValueError::new_err("Session(ccmm=True): no program"))?;
                let mut levels = rn.ccmm_levels.clone();
                let land = shc.bts.dense_shipped.or_else(|| shc.bts.landings.get(&0).copied()).map(|l| l.level).unwrap_or(shc.bts.bootstrap_level);
                levels.insert((land, 1, 0));
                let shapes = crate::matmul::high_shapes(shc.chain, sfs.cf_default.unwrap_or(13), &levels)?;
                // PC_STC_HIGH_SLOTS: the entries of every stc_high shape's cache (default: the session's stc_cache, >= 4)
                let hs = std::env::var("PC_STC_HIGH_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(ps.stc_cache.max(4));
                eprintln!("[session] stc_high: {} shape(s) x {hs} entries", shapes.len());
                sfs.high = Some(pc_gpu::bts::stc_high::StcHighSetup { shapes, slots: hs });
            }
            // bts.pair_cf_max: pairs with members at or above the reference CF (their last stage at the larger CF + 1)
            sfs.pair_cf_max = cfg.bts.pair_cf_max.map(|v| v as u32);
            let mut sp = StcFirstPlan::new(chain, &setup, &sfs).map_err(e)?;
            if setup.em_low.is_some() {
                let low: Vec<u32> = sp.dense.variants.iter().filter(|v| v.low).map(|v| v.drop).collect();
                let on = ps.programs.iter().flat_map(|p| &p.bts_sites).filter(|s| s.route.stc_first && low.contains(&s.route.raise_drop) && RouteKind::of(&s.route, n) == RouteKind::StcFirst).count();
                eprintln!("[session] em_low: raise drops {low:?} run the second EvalMod series, {on} refreshes of {} programs", ps.programs.len());
            }
            // refresh pairs (bts.pair): the compile pairs CFs up to PAIR_CF_MAX (a lean chain's: PAIR_CF_MAX_LEAN),
            // run_pair takes CFs below cf_ref
            let pair_max = if chain.lone_top().is_some() { pc_program::program::PAIR_CF_MAX_LEAN } else { pc_program::program::PAIR_CF_MAX };
            if ps.programs.iter().any(|p| p.batch_report.pairs > 0) && pair_max + 1 != sp.sf.cf_ref {
                return Err(PyValueError::new_err(format!("refresh pairs up to CF {pair_max} on an StC-first route of reference CF {}", sp.sf.cf_ref)));
            }
            // a captured graph reads the entries its refreshes used: the cache holds every key the programs ask for.
            // PC_STC_CACHE_PER_PROGRAM=1 (eager only): the most keys one program asks for, the LRU refilling the
            // entries a program's successor needs (a fill is a small_int + NTT on the compute lane): programs whose
            // keys differ (the text and the image stages of a pipeline) no longer hold each other's entries
            let entry = pc_shadow::ChainShape::of(&chain).level_at(sp.entry_top as u32).ok_or_else(|| PyValueError::new_err("StC-first's entry is off the level grid"))?;
            let (cf0, cf_ref) = (sp.sf.cf_default.unwrap_or(13), sp.sf.cf_ref);
            let per_program = std::env::var("PC_STC_CACHE_PER_PROGRAM").map(|v| !v.is_empty() && v != "0").unwrap_or(false);
            if per_program && ps.use_graphs {
                return Err(PyValueError::new_err("PC_STC_CACHE_PER_PROGRAM=1 with CUDA graphs: a captured graph needs every key resident (exec.use_graphs=0)"));
            }
            let all = stc_first_keys(&ps.programs, n, entry, cf0, cf_ref);
            let keys = if per_program {
                ps.programs.iter().map(|p| stc_first_keys(std::slice::from_ref(p), n, entry, cf0, cf_ref)).max().unwrap_or(0)
            } else {
                all
            };
            sp.sf.cache_slots = sp.sf.cache_slots.max(keys);
            if per_program {
                eprintln!("[session] stc_first cache: {} entries (the most one program asks for; all programs: {all})", sp.sf.cache_slots);
            }
            // merge_s2d: CtS stage 0 rotates with SparseRot keys only (its plain rotation keys only if another user asks)
            let skip0 = merge_s2d as usize;
            let mut geoms: Vec<_> = sp.dense.variants.iter().flat_map(|v| v.cts.iter().skip(skip0).chain(&v.stc)).chain(&sp.input).map(|h| h.geom).collect();
            geoms.extend(sp.sources.iter().flatten().map(|s| s.geom));
            full.extend(lt_steps(&geoms, n));
            if merge_s2d {
                extra.sparse_rots.extend(sp.dense.s0_steps().into_iter().map(|st| (st, KskShape::full(chain))));
            }
            if sp.input_kp() < chain.p.len() {
                extra.ps_kp = sp.input_kp();
                extra.rots_ps.extend(sp.input_steps().into_iter().map(|st| (st, sp.entry_top)));
            }
            splan = Some(sp);
        }
        if !rn.plain_drops.is_empty() {
            let mut setup = BtsSetup::n32_shipped();
            setup.raise_drops = rn.plain_drops.iter().copied().collect();
            setup.real = rn.plain_real;
            setup.cts_alt_budget = cts_alt;
            (setup.lt_tails, setup.em_fuse_rescale) = (lt_tails, em_fuse);
            // the programs' refresh batches on this route launch as K-batches with a remote device (`dense_batch`)
            setup.k_max = if dense_batch() { rn.plain_k } else { 1 };
            if let Some(k) = pc_program::program::dense_batch().filter(|&k| k > 1) {
                let mut h = [0usize; pc_program::program::GRID_INPUTS + 1];
                for (p, m) in ps.programs.iter().flat_map(|p| p.ops.iter().map(move |o| (p, o.members()))) {
                    if matches!(m[0].kind, Kind::Bootstrap(s) if pc_program::program::plain_dense(&p.bts_sites[s as usize].route)) {
                        pc_program::program::batch_chunks_of(m.len(), true, k).iter().for_each(|(a, b)| h[b - a] += b - a);
                    }
                }
                eprintln!("[session] dense refreshes by launch size 1..: {:?} (PC_DENSE_BATCH {k}, own CFs {})", &h[1..], pc_program::program::dense_cf());
            }
            dense_em_table(cfg, &mut setup)?;
            let dp = pc_gpu::bts::dense::DensePlan::new(chain, &setup).map_err(e)?;
            let geoms: Vec<_> = dp.variants.iter().flat_map(|v| v.cts.iter().chain(&v.stc).chain(v.stc_real0.iter())).map(|h| h.geom).collect();
            full.extend(lt_steps(&geoms, n));
            dplan = Some(dp);
        }
        for (&sl, drops) in &rn.sparse {
            for &d in drops {
                let mut c = SparseBCfg::n32(sl, d);
                c.k_max = 1;
                (c.lt_tails, c.em_fuse_rescale) = (lt_tails, em_fuse);
                c.merge_s2d = merge_s2d;
                c.evalmod_k = knob(cfg.bts.sparse_b_k, pc_core::bts_setup::SPARSE_B_K as i64, "bts.sparse_b_k")? as f64;
                (c.em_coeffs, c.em_da) = sb_em_table(&cfg.bts.sb_em_table, c.evalmod_k)?;
                extra.sparse_rots.extend(pc_gpu::bts::sparse_b::sparse_rot_steps(n, &c).map_err(e)?.into_iter().map(|st| (st, KskShape::full(chain))));
                full.extend(pc_gpu::bts::sparse_b::rot_steps(n, &c).map_err(e)?.into_iter().map(|k| k.rem_euclid(half)));
                sb_cfgs.push(c);
            }
        }
        if !rn.classic.is_empty() {
            let budget = pc_program::compile::sparse_level_budget(cfg).map_err(|x| crate::ConfigError::new_err(x.to_string()))?;
            for (&sl, drops) in &rn.classic {
                let mut c = pc_gpu::bts::sparse_classic::ClassicCfg::n32(sl, &drops.iter().copied().collect::<Vec<_>>());
                c.level_budget = budget;
                let cp = pc_gpu::bts::sparse_classic::ClassicPlan::new(chain, &c).map_err(e)?;
                full.extend(cp.rot_steps());
                cplans.push(cp);
            }
        }
        if let Some(h) = rn.spru_h {
            let c = SpruCfg { drops: rn.spru_drops, ..SpruCfg::new(h as usize) };
            full.extend(c.rot_steps(n).into_iter().map(|k| k.rem_euclid(half)));
            spru_cfg = Some(c);
        }
        full.remove(&0);
        needs = Some(rn);
    }
    steps.remove(&0);
    let low = ks.low_set(half);
    let band = |step: &i64| if low.contains(step) { ks.low_band } else { ks.band };
    let rots: Vec<RotSpec> = steps.union(&full).map(|&step| RotSpec { step, q_top: if full.contains(&step) { None } else { band(&step) } }).collect();
    let steps: BTreeSet<i64> = steps.union(&full).copied().collect();
    if ks.lean && (plan.is_some() || pcmm.is_some() || ccmm.is_some()) {
        return Err(PyValueError::new_err("KeySource(lean=True): an eager session (no programs, PCMM or CCMM)"));
    }
    let lean = if ks.lean { ks.band } else { None };
    // the StC-first route's raise needs the encapsulation keys too (a dense-only plan has no other route that does)
    let spec = KeySetSpec { relin: true, conj: ks.conj || plan.is_some(), rots, encaps: ks.sparse_out || !sb_cfgs.is_empty() || dplan.is_some() || !cplans.is_empty() || splan.is_some(), lean };
    let mut shapes: Vec<_> = spec.keys(chain).map_err(e)?.into_iter().map(|(_, s)| s).collect();
    shapes.extend(extra.keys(chain).map_err(e)?.into_iter().map(|(_, s)| s));
    if spru_cfg.is_some() {
        shapes.push(KskShape::bottom(chain).map_err(e)?);
        shapes.push(KskShape::full(chain));
    }
    let levels: Vec<pc_gpu::keys::LevelRelinSpec> = if cfg.bts.em_level_keys.unwrap_or(false) && (dplan.is_some() || splan.is_some() || !sb_cfgs.is_empty()) {
        (16..=46).step_by(2).filter_map(|t| pc_gpu::keys::level_relin_spec(chain, t, pc_client::spec::LEVEL_RELIN_CAP)).collect()
    } else {
        Vec::new()
    };
    shapes.extend(levels.iter().map(|l| l.shape));
    Ok(Needs { layout, steps, spec, shapes, needs, splan, dplan, sb_cfgs, spru_cfg, cplans, levels, extra })
}

/// Where a session's keys come from.
pub(crate) enum Origin {
    /// A secret (fresh, or `KeySource.generate(secret=)`) and every key generated on the device.
    Generate,
    /// A client's key bundle: no secret on this side (no decryptor, encryptions with the bundle's public key).
    Bundle(std::path::PathBuf),
    /// A client's key bundle and that client's secret (checks of client keys: decrypt available).
    DebugBundle(std::path::PathBuf, Vec<u8>),
}

/// The key bundle request of a session: every switching key of `Needs` (+ the SPRU route's material), the PCMM
/// shapes, the CCMM keys, a public key; chain identity and the plan contract (hash of the load-bearing Config).
fn manifest(cfg: &pc_config::Config, chain: &Chain, nd: &Needs, pcmm: &Option<crate::pcmm::PcmmPlan>, ccmm: bool) -> PyResult<pc_client::KeySpec> {
    let e = gerr;
    let mut keys: Vec<pc_client::KeyReq> = nd.spec.keys(chain).map_err(e)?.iter().map(|(r, s)| key_req(r, s)).collect();
    keys.extend(nd.levels.iter().map(|l| pc_client::KeyReq { role: pc_client::Role::RelinLevel { top: l.top }, shape: shape_req(&l.shape) }));
    keys.extend(nd.extra.keys(chain).map_err(e)?.iter().map(|(r, s)| key_req(r, s)));
    let spru = match &nd.spru_cfg {
        Some(c) => {
            keys.push(pc_client::KeyReq { role: pc_client::Role::SpruAtob, shape: shape_req(&KskShape::bottom(chain).map_err(e)?) });
            keys.push(pc_client::KeyReq { role: pc_client::Role::Auto { galois: 2 * chain.n as u64 - 5 }, shape: shape_req(&KskShape::full(chain)) });
            let st = pc_core::scale::ScaleTables::precompute(chain).map_err(|x| e(x.into()))?;
            let nf = st.sf((chain.q.len() - 1) as i32).map_err(|x| e(x.into()))?;
            Some(pc_client::SpruReq { h: c.h, n: c.n, cs_level: 0, cs_nf: nf })
        }
        None => None,
    };
    Ok(pc_client::KeySpec {
        chain: cfg.chain.preset.clone().unwrap_or_else(|| "n32".into()),
        params_hash: pc_client::spec::params_hash(chain),
        contract: contract_hash(cfg)?,
        keys,
        spru,
        pcmm_t: pcmm.as_ref().map(|p| p.ts()).unwrap_or_default(),
        ccmm,
        public_key: nd.spec.lean.is_none(),
    })
}

/// A client error as a Python ValueError (wire format, spec, chain mismatch).
pub(crate) fn cerr(e: pc_client::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

/// What a bundle carries besides the key set's keys, kept until the routes and services that take it are built.
pub(crate) struct BundleParts {
    /// SPRU: (atob seed, packed b), (conj o rot(1) seed, packed b), (key ciphertexts: rows, nf, words)
    spru_atob: Option<(pc_core::keys::KskSeed, Vec<u32>)>,
    spru_auto: Option<(pc_core::keys::KskSeed, Vec<u32>)>,
    spru_cs: Option<(usize, usize, f64, Vec<u32>)>,
    pcmm: Vec<pc_core::pcmm_keys::PcmmKeys>,
    ccmm: Option<pc_core::ccmm_keys::CcmmKeys>,
    pk: Option<Vec<u32>>,
    bits: u32,
    row_words: usize,
}

impl BundleParts {
    /// The SPRU route on the bundle's material.
    fn spru(&mut self, a: &'static Arena, ctx: &Context<'static, W, M>, s: &pc_cuda::Stream<pc_cuda::Compute>, c: &SpruCfg) -> PyResult<Spru<'static, W>> {
        let e = gerr;
        let missing = || PyValueError::new_err("key bundle: the plan's SPRU route needs the SPRU material (spru_cs, spru_atob, auto 2N-5)");
        let (atob_seed, atob_b) = self.spru_atob.take().ok_or_else(missing)?;
        let (auto_seed, auto_b) = self.spru_auto.take().ok_or_else(missing)?;
        let (k, rows, nf, cs_words) = self.spru_cs.take().ok_or_else(missing)?;
        let (mut atob, mut cs, mut conjrot) = Spru::<W>::carve_material(a, ctx, c).map_err(e)?;
        pc_gpu::keys::import_packed(&mut atob, s, &ctx.chain, atob_seed, self.bits, self.row_words, &atob_b).map_err(e)?;
        pc_gpu::keys::import_packed(&mut conjrot, s, &ctx.chain, auto_seed, self.bits, self.row_words, &auto_b).map_err(e)?;
        let n = ctx.lay.n;
        if k != cs.k() || rows != ctx.lay.nq || (nf / cs.meta.nf - 1.0).abs() > 1e-12 {
            return Err(PyValueError::new_err(format!("key bundle: SPRU key ciphertexts {k} x {rows} rows at scale {nf:e}; the route takes {} x {} at {:e}", cs.k(), ctx.lay.nq, cs.meta.nf)));
        }
        if cs_words.len() != k * 2 * rows * n {
            return Err(PyValueError::new_err(format!("key bundle: SPRU key ciphertexts of {} words", cs_words.len())));
        }
        let ids: Vec<usize> = (0..rows).collect();
        for c in 0..k {
            for part in 0..2 {
                let o = (c * 2 + part) * rows * n;
                cs.buf.upload_rows(s, c, part, &ids, &cs_words[o..o + rows * n]).map_err(e)?;
            }
        }
        Spru::<W>::from_material(a, ctx, s, *c, atob, cs, conjrot).map_err(e)
    }
}

/// A bundle's header against a session's key request: chain, params, plan contract, exactly the requested keys.
fn check_bundle(h: &pc_client::wire::BundleHeader, req: &pc_client::KeySpec, chain: &Chain) -> PyResult<()> {
    use pc_client::Entry;
    if h.chain != req.chain || h.params_hash != req.params_hash || h.n != chain.n {
        return Err(PyValueError::new_err(format!("key bundle for chain {} ({}, n {}); this session runs {} ({})", h.chain, h.params_hash, h.n, req.chain, req.params_hash)));
    }
    if h.contract != req.contract {
        return Err(PyValueError::new_err(format!("key bundle made for plan contract {}; this session's Config is {} (both sides must run the same load-bearing Config)", h.contract, req.contract)));
    }
    let have: Vec<pc_client::KeyReq> = h.entries.iter().filter_map(|x| if let Entry::Ksk { key, .. } = x { Some(*key) } else { None }).collect();
    if have != req.keys {
        let miss: Vec<_> = req.keys.iter().filter(|k| !have.contains(k)).take(4).collect();
        let extra: Vec<_> = have.iter().filter(|k| !req.keys.contains(k)).take(4).collect();
        return Err(PyValueError::new_err(format!("key bundle keys differ from the session's request ({} vs {}): missing {miss:?}, unexpected {extra:?}", have.len(), req.keys.len())));
    }
    Ok(())
}

/// The carved slot of key-set key `key` (a bundle entry), its shape checked.
fn ksk_slot<'k>(keys: &'k mut KeySet<'static, W>, key: &pc_client::KeyReq, half: i64) -> PyResult<&'k mut pc_gpu::keys::DevKsk<'static, W>> {
    use pc_client::Role as R;
    let slot = match key.role {
        R::Relin => keys.relin.as_mut(),
        R::Conj => keys.conj.as_mut(),
        // a rotation of the StC-first input stages' shape (`rots_ps`) when carved so, else the rotation set's (a `LowP`
        // banded rotation is over a shorter special set too)
        R::Rot { step, .. } if keys.rots_ps.get(&step.rem_euclid(half)).is_some_and(|k| shape_req(&k.shape) == key.shape) => keys.rots_ps.get_mut(&step.rem_euclid(half)),
        R::Rot { step, .. } if keys.rots_low.get(&(key.shape.q_top, step.rem_euclid(half))).is_some_and(|k| shape_req(&k.shape) == key.shape) => {
            keys.rots_low.get_mut(&(key.shape.q_top, step.rem_euclid(half)))
        }
        R::Rot { step, .. } => keys.rots.get_mut(&step.rem_euclid(half)),
        R::SparseRot { step, .. } => keys.sparse_rots.get_mut(&step.rem_euclid(half)),
        R::RelinLevel { top } => keys.relin_levels.get_mut(&top).map(|x| &mut x.1),
        R::EncDenseToSparse => match keys.bts.as_mut() {
            Some(b) => Some(&mut b.enc_dense_to_sparse),
            None => keys.export.as_mut(),
        },
        R::EncSparseToDense => keys.bts.as_mut().map(|b| &mut b.enc_sparse_to_dense),
        R::SpruAtob | R::Auto { .. } => None,
    };
    let k = slot.ok_or_else(|| PyValueError::new_err(format!("key bundle: no carved key for {:?}", key.role)))?;
    if shape_req(&k.shape) != key.shape {
        return Err(PyValueError::new_err(format!("key bundle: {:?} of shape {:?}, the session carved {:?}", key.role, key.shape, k.shape)));
    }
    Ok(k)
}

/// Import a client's key bundle: header against the request (chain, params, contract, exactly the requested keys),
/// every key-set key into its carved slot (`import_packed`), the rest kept for the routes and services.
fn import_bundle(path: &std::path::Path, req: &pc_client::KeySpec, chain: &Chain, s: &pc_cuda::Stream<pc_cuda::Compute>, keys: &mut KeySet<'static, W>) -> PyResult<BundleParts> {
    use pc_client::{Entry, Role as R};
    let e = gerr;
    let mut rd = pc_client::BundleReader::open(path).map_err(cerr)?;
    let h = rd.header.clone();
    check_bundle(&h, req, chain)?;
    let mut parts = BundleParts { spru_atob: None, spru_auto: None, spru_cs: None, pcmm: vec![], ccmm: None, pk: None, bits: h.bits, row_words: h.row_words };
    let half = (chain.n / 2) as i64;
    for (i, ent) in h.entries.iter().enumerate() {
        let words = rd.read(i).map_err(cerr)?;
        match ent {
            Entry::Ksk { key, seed, .. } => {
                let seed = pc_core::keys::KskSeed(*seed);
                match key.role {
                    R::SpruAtob => {
                        parts.spru_atob = Some((seed, words));
                        continue;
                    }
                    R::Auto { .. } => {
                        parts.spru_auto = Some((seed, words));
                        continue;
                    }
                    _ => {}
                }
                let k = ksk_slot(keys, key, half)?;
                pc_gpu::keys::import_packed(k, s, chain, seed, h.bits, h.row_words, &words).map_err(e)?;
            }
            Entry::SpruCs { k, rows, nf, .. } => parts.spru_cs = Some((*k, *rows, *nf, words)),
            Entry::Pcmm { t, primes, split, fwd, back, pack, .. } => {
                let sizes = || PyValueError::new_err(format!("key bundle: pcmm t = {t} sizes"));
                let (f, rest) = words.split_at_checked(*fwd).ok_or_else(sizes)?;
                let (b, p) = rest.split_at_checked(*back).ok_or_else(sizes)?;
                if p.len() != *pack {
                    return Err(sizes());
                }
                let shape = pc_core::pcmm_keys::Shape::new(*t).map_err(|x| e(x.into()))?;
                parts.pcmm.push(pc_core::pcmm_keys::PcmmKeys { shape, primes: *primes, split: *split, fwd: f.to_vec(), back: b.to_vec(), pack: p.to_vec() });
            }
            Entry::Ccmm { primes, fwd, back, autos, rlk, .. } => {
                let sizes = || PyValueError::new_err("key bundle: ccmm sizes");
                let (f, r1) = words.split_at_checked(*fwd).ok_or_else(sizes)?;
                let (b, r2) = r1.split_at_checked(*back).ok_or_else(sizes)?;
                let (au, rl) = r2.split_at_checked(*autos).ok_or_else(sizes)?;
                if rl.len() != *rlk {
                    return Err(sizes());
                }
                parts.ccmm = Some(pc_core::ccmm_keys::CcmmKeys::from_arrays(primes, f.to_vec(), b.to_vec(), au.to_vec(), rl.to_vec()).map_err(|x| e(x.into()))?);
            }
            Entry::PublicKey { rows, .. } => {
                if *rows != chain.q.len() {
                    return Err(PyValueError::new_err(format!("key bundle: public key of {rows} rows, the chain has {}", chain.q.len())));
                }
                parts.pk = Some(words);
            }
            Entry::PackKsk { .. } => {
                return Err(PyValueError::new_err("key bundle: a pack key is not session material (Session.add_pack_key)"));
            }
        }
    }
    let ts: Vec<usize> = parts.pcmm.iter().map(|k| k.shape.t).collect();
    if ts != req.pcmm_t || parts.ccmm.is_some() != req.ccmm {
        return Err(PyValueError::new_err(format!("key bundle: PCMM keys for t = {ts:?} / CCMM {}; the session needs {:?} / {}", parts.ccmm.is_some(), req.pcmm_t, req.ccmm)));
    }
    s.sync().map_err(|x| e(x.into()))?;
    Ok(parts)
}

/// The plan contract both sides check: FNV-1a 64 of the load-bearing Config's JSON.
pub(crate) fn contract_hash(cfg: &pc_config::Config) -> PyResult<String> {
    let j = cfg.load_bearing().to_json().map_err(crate::config_err)?;
    Ok(format!("{:016x}", pc_client::spec::fnv1a64(j.as_bytes())))
}

fn shape_req(s: &KskShape) -> pc_client::KeyShape {
    pc_client::KeyShape { q_top: s.q_top, ndig: s.ndig, nq: s.nq, kp: s.kp }
}

fn key_req(r: &KeyRole, s: &KskShape) -> pc_client::KeyReq {
    use pc_client::Role as R;
    let role = match *r {
        KeyRole::Relin => R::Relin,
        KeyRole::Rot { step, galois } if step == 0 => R::Auto { galois },
        KeyRole::Rot { step, galois } => R::Rot { step, galois },
        KeyRole::Conj => R::Conj,
        KeyRole::EncDenseToSparse => R::EncDenseToSparse,
        KeyRole::EncSparseToDense => R::EncSparseToDense,
        KeyRole::SparseRot { step, galois } => R::SparseRot { step, galois },
    };
    pc_client::KeyReq { role, shape: shape_req(s) }
}

/// The Q rows `0..=top` a ciphertext / plaintext at `level` holds (`Chain::top_at`: the primes dropped, or the level
/// grid of an alternating user region).
fn level_rows(chain: &Chain, level: u32, knob: &str) -> PyResult<usize> {
    chain.top_at(level).map(|t| t + 1).ok_or_else(|| PyValueError::new_err(format!("Session({knob}=...): level {level} is not a level of the {}-prime chain", chain.q.len())))
}

/// `(rows, count)` classes of the Q rows `0..=top` that ciphertexts / plaintexts at `levels` need.
fn level_classes(chain: &Chain, levels: &[u32], knob: &str) -> PyResult<Vec<(usize, usize)>> {
    let mut h: BTreeMap<usize, usize> = BTreeMap::new();
    for &l in levels {
        *h.entry(level_rows(chain, l, knob)?).or_default() += 1;
    }
    Ok(h.into_iter().collect())
}

/// Each register's layout: Q rows `0..=top` of the richest level it carries and no special rows (registers are
/// only copied into and out of the slab), else the full layout.
fn reg_layouts(chain: &Chain, lay: pc_gpu::Layout, ps: &PlanSpec) -> PyResult<Vec<pc_gpu::Layout>> {
    if ps.reg_levels.is_empty() {
        return Ok(vec![lay; ps.regs]);
    }
    if ps.reg_levels.len() != ps.regs {
        return Err(PyValueError::new_err(format!("Session(reg_levels=...): {} levels for {} registers", ps.reg_levels.len(), ps.regs)));
    }
    ps.reg_levels.iter().map(|&l| Ok(pc_gpu::Layout { n: lay.n, nq: level_rows(chain, l, "reg_levels")?, kp: 0 })).collect()
}

/// PC_LOW_KEYS: the level tables of every rotation group (`KeyGroup::set_low`): at each top of `low` the group's steps
/// with a level key there.
fn set_low_groups(a: &'static Arena, s: &pc_cuda::Stream<pc_cuda::Compute>, chain: &Chain, keys: &KeySet<'static, W>, low: &BTreeMap<usize, BTreeSet<i64>>, stage: Option<(*const std::ffi::c_void, *const std::ffi::c_void)>, groups: &mut Groups) -> PyResult<()> {
    let e = gerr;
    let n = chain.n;
    let all = groups.all.iter_mut().chain(groups.low.iter_mut()).chain(groups.exact.values_mut());
    for g in all {
        for (&top, steps) in low {
            let mut refs: Vec<&dyn KsKeyRef> = Vec::new();
            for &st in steps {
                if g.galois.contains(&pc_core::galois::rotation_galois(st, n).map_err(|x| e(x.into()))?) {
                    refs.push(keys.rot_low(chain, top, st).ok_or_else(|| PyRuntimeError::new_err(format!("no level rotation key for step {st} at top {top}")))?);
                }
            }
            if !refs.is_empty() {
                g.set_low(top, KeyGroup::new(a, s, n, &refs, stage).map_err(e)?);
            }
        }
    }
    Ok(())
}

/// The key-switching tables of key set `keys` (`Groups`): the shared rotation group, `KeySource.groups`' exact ones,
/// relinearization, conjugation, the dense -> sparse export key. Pointers only: valid before the keys are filled.
fn build_groups(a: &'static Arena, s: &pc_cuda::Stream<pc_cuda::Compute>, n: usize, ks: &PyKeySource, keys: &KeySet<'static, W>, steps: &BTreeSet<i64>, stage: Option<(*const std::ffi::c_void, *const std::ffi::c_void)>) -> PyResult<Groups> {
    let e = gerr;
    let half = (n / 2) as i64;
    let low_steps = ks.low_set(half);
    let mut rot_refs: Vec<&dyn KsKeyRef> = keys.rots.iter().filter(|(s, _)| !low_steps.contains(s)).map(|(_, k)| k as &dyn KsKeyRef).collect();
    let low_refs: Vec<&dyn KsKeyRef> = keys.rots.iter().filter(|(s, _)| low_steps.contains(s)).map(|(_, k)| k as &dyn KsKeyRef).collect();
    let low = if low_refs.is_empty() { None } else { Some(KeyGroup::new(a, s, n, &low_refs, stage).map_err(e)?) };
    // conj joins the shared group when it shares the rotations' digit layout (banded rotations do not); `conjugate`
    // reads its own group either way
    if let Some(c) = keys.conj.as_ref() {
        if rot_refs.first().is_none_or(|r| r.digit_stride() == KsKeyRef::digit_stride(c) && r.dnum() == KsKeyRef::dnum(c)) {
            rot_refs.push(c);
        }
    }
    let all = if rot_refs.is_empty() { None } else { Some(KeyGroup::new(a, s, n, &rot_refs, stage).map_err(e)?) };
    let mut exact = BTreeMap::new();
    for g in &ks.groups {
        let refs = g
            .iter()
            .filter(|s| s.rem_euclid(half) != 0)
            .map(|&s| keys.rot(s).map(|k| k as &dyn KsKeyRef))
            .collect::<pc_gpu::Result<Vec<_>>>()
            .map_err(e)?;
        if !refs.is_empty() {
            exact.insert(g.clone(), KeyGroup::new(a, s, n, &refs, stage).map_err(e)?);
        }
    }
    let relin = KeyGroup::new(a, s, n, &[keys.relin().map_err(e)? as &dyn KsKeyRef], stage).map_err(e)?;
    let conj = match keys.conj.as_ref() {
        Some(c) => Some(KeyGroup::new(a, s, n, &[c as &dyn KsKeyRef], stage).map_err(e)?),
        None => None,
    };
    let d2s = match (ks.sparse_out, keys.bts.as_ref().map(|b| &b.enc_dense_to_sparse).or(keys.export.as_ref())) {
        (true, Some(k)) => Some(KeyGroup::new(a, s, n, &[k as &dyn KsKeyRef], stage).map_err(e)?),
        _ => None,
    };
    Ok(Groups { all, steps: steps.clone(), low, low_steps, exact, relin, conj, d2s, half })
}

#[allow(clippy::too_many_arguments)]
fn setup(cfg: &pc_config::Config, ks: &PyKeySource, origin: &Origin, sizes: Sizes, geometry: Geometry, debug_refresh: bool, plan: Option<PlanSpec>, pcmm: Option<crate::pcmm::PcmmPlan>, ccmm: Option<crate::matmul::CcmmPlan>, tfhe: Option<crate::tfhe::TfhePlan>) -> PyResult<Dev> {
    let t0 = std::time::Instant::now();
    let e = gerr;
    let sc = shadow_config(cfg, None, "runtime", false)?;
    let complex = cfg.chain.ckks_complex.unwrap_or(false);
    let radix_bits = knob(cfg.model.ladder_radix_bits, 3, "model.ladder_radix_bits")? as u32;
    let device = Device::open().map_err(|x| e(x.into()))?;
    let chain = crate::shadow::chain_of(cfg)?;
    let n = chain.n;
    let k_max = sizes.k_max.max(1);
    let mcfg = MemCfg { k_max, pool: vec![PoolClass { k: 1, count: sizes.pool }], events: 64, scratch_cts: 2 };
    let mut mplan = MemPlan::build::<W, M>(&chain, mcfg).map_err(e)?;
    let lay = mplan.lay;
    if sizes.low_pool > 0 {
        mplan.reserve("ct_low", CtPool::<W>::low_bytes(&lay, sizes.low_pool, sizes.low_rows, false, false));
    }
    if sizes.low_pool2 > 0 {
        mplan.reserve("ct_low2", CtPool::<W>::low_bytes(&lay, sizes.low_pool2, sizes.low_rows2, false, false));
    }
    if sizes.low_packed && chain.q.iter().take(sizes.low_rows).any(|&p| p >> pc_kernels::PACK_BITS != 0) {
        return Err(PyValueError::new_err(format!("size lowPacked: the primes of rows 0..{} need more than {} bits", sizes.low_rows, pc_kernels::PACK_BITS)));
    }
    if sizes.low_seeded > 0 {
        mplan.reserve("ct_low_seeded", CtPool::<W>::low_bytes(&lay, sizes.low_seeded, sizes.low_rows, true, sizes.low_packed));
        mplan.reserve("seeded_d2", Executor::<W>::seeded_d2_bytes(&lay, sizes.low_rows));
    }
    let nd = key_needs(cfg, ks, &chain, &plan, &pcmm, &ccmm)?;
    let spec_req = match origin {
        Origin::Generate => None,
        _ => Some(manifest(cfg, &chain, &nd, &pcmm, ccmm.is_some())?),
    };
    let Needs { layout, steps, spec, shapes, needs, splan, dplan, sb_cfgs, spru_cfg, cplans, levels, extra } = nd;
    let mp = &mut mplan;
    // PC_LOW_KEYS: the level keys' limb tops and steps
    let mut low_steps: BTreeMap<usize, BTreeSet<i64>> = BTreeMap::new();
    for &(t, s) in &extra.rots_low {
        low_steps.entry(t).or_default().insert(s);
    }
    let low_tops: Vec<usize> = low_steps.keys().copied().collect();
    if !low_tops.is_empty() {
        let lk = extra.low_keys(&chain).map_err(e)?;
        let gb = lk.iter().map(|(_, _, sh)| sh.bytes::<W>(n, layout)).sum::<usize>() as f64 / (1u64 << 30) as f64;
        let by: Vec<String> = low_steps.iter().map(|(t, s)| format!("top {t}: {} steps over {} special primes", s.len(), KskShape::low(&chain, *t).map_or(0, |x| x.kp))).collect();
        eprintln!("[session] level rotation keys (PC_LOW_KEYS): {} keys, {gb:.2} GiB ({})", lk.len(), by.join(", "));
    }
    mp.reserve("ks.plans", KsPlans::bytes::<W>(&chain, k_max).map_err(e)? + KsPlans::low_bytes::<W>(&chain, k_max, &low_tops).map_err(e)?);
    // PC_ROTACC_K: the grouped key switches' plans
    let acc_k = pc_gpu::rotate::rotacc_k();
    if acc_k > 0 {
        mp.reserve("ks.plans", KsPlans::group_bytes::<W>(&chain, acc_k, &low_tops).map_err(e)?);
    }
    mp.reserve("keys", spec.bytes::<W>(&chain, layout).map_err(e)? + extra.bytes::<W>(&chain, layout).map_err(e)?);
    if matches!(origin, Origin::Generate) {
        mp.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    }
    if !levels.is_empty() {
        // the level relinearization keys, their keygen tables and the EvalMod level plans (a fixed
        // allowance per EvalMod plan for the latter)
        mp.reserve("keys.level", KeySet::<W>::relin_levels_bytes(&levels, layout, n));
        if matches!(origin, Origin::Generate) {
            mp.reserve("keygen.level", KeyGen::<W>::levels_bytes(&lay, levels.len()));
        }
        mp.reserve("bts.levelks", 512 << 20);
    }
    let nrot = steps.len() + ks.conj as usize;
    let gb: usize = ks.groups.iter().map(|g| KeyGroup::bytes(g.len().max(1), true)).sum::<usize>() + KeyGroup::bytes(nrot.max(1), true) + KeyGroup::bytes(ks.low_steps.len().max(1), true) + (2 + ks.sparse_out as usize) * KeyGroup::bytes(1, true);
    let gb = gb + low_steps.values().map(|s| (2 + ks.groups.len()) * KeyGroup::bytes(s.len(), true)).sum::<usize>();
    mp.reserve("ks.groups", gb);
    if sizes.user_keys > 0 {
        let sh = pc_gpu::keys::KskShape::bottom(&chain).map_err(e)?;
        mp.reserve("user_keys", sizes.user_keys * (sh.bytes::<W>(chain.n, layout) + KeyGroup::bytes(1, true)));
    }
    if sizes.pack_keys > 0 {
        use pc_gpu::ks::{PackKey, PackPlan};
        mp.reserve("pack_keys", PackPlan::bytes::<W>(&chain, &lay, k_max, sizes.pack_sub).map_err(e)? + sizes.pack_keys * PackKey::<W>::bytes(chain.n, sizes.pack_sub, PackPlan::ids(&chain).len()));
    }
    mp.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    // planned blocks push every per-call constant through the ring (scalar rows, raise adjusts) and a captured
    // graph keeps the slots it leased: room for every block's
    let ocfg = match &plan {
        Some(ps) => OpsCfg { const_slots: const_slots(ps), ..OpsCfg::default() },
        None => OpsCfg::default(),
    };
    Ops::<W>::reserve(mp, &ocfg);
    // the fused relinearization-rescales' tables (compute's op layer)
    mp.reserve("relin.rr", pc_gpu::relin::RelinRescaler::<W>::bytes(&chain, &lay, k_max).map_err(e)?);
    let pcfg = PtStoreCfg {
        slots: sizes.pt_slots,
        ring: 4,
        encode_threads: sizes.encode_threads,
        policy: if plan.is_some() { PtStorePolicy::ResidentAll } else { PtStorePolicy::StageAhead },
        eager: pc_gpu::encode_dev::EncoderKind::DeviceFft,
        rows: plan.as_ref().map(|p| p.pt_rows).unwrap_or(0),
        classes: match &plan {
            Some(p) => level_classes(&chain, &p.pt_levels, "pt_levels")?,
            None => Vec::new(),
        },
    };
    PtStore::<W>::reserve(mp, &pcfg);
    let with_secret = !matches!(origin, Origin::Bundle(_));
    mp.reserve("encrypt", Encryptor::<W>::bytes(&lay, !with_secret));
    if with_secret {
        mp.reserve("decrypt", Decryptor::<W>::bytes(&lay, 2, 1) + Decryptor::<W>::bytes(&lay, 3, 1) + Decryptor::<W>::bytes(&lay, 4, 1));
        mp.reserve("keys.secret", DevSecret::<W>::bytes(&lay));
    }
    // planned: route tables + work, the shared slab, the registers, the programs' key groups
    let mut wshape: Option<BtsWorkShape> = None;
    let mut fbs_hosts: BTreeMap<String, pc_gpu::bts::stc_first::FbsHost> = BTreeMap::new();
    let mut group_bytes = 0;
    let mut store = 0;
    if let Some(ps) = &plan {
        let rplans = crate::routes::RoutePlans { splan: &splan, dplan: &dplan, sb_cfgs: &sb_cfgs, cplans: &cplans };
        wshape = crate::routes::reserve(mp, &chain, &lay, &rplans)?;
        // the programs' functional bootstraps: a raise table and EvalMod program(s) each, their EvalMod work (this device
        // only: a remote device never runs them)
        if let Some(sp) = &splan {
            let fns = crate::fbs::functions(&ps.programs).map_err(PyValueError::new_err)?;
            let hs = crate::fbs::hosts(sp, &fns).map_err(e)?;
            for h in hs.values() {
                let (b, fw) = sp.fbs_mem::<W>(h).map_err(e)?;
                mp.reserve("bts.fbs", b);
                wshape = Some(wshape.map_or(fw, |x| x.max(fw)));
            }
            if !hs.is_empty() {
                eprintln!("[session] fbs: {} function(s): {}", hs.len(), hs.iter().map(|(n, h)| format!("{n} (deg {}, lands top {} nl {})", h.spec.post.len() - 1, h.out.top, h.out.nl)).collect::<Vec<_>>().join(", "));
            }
            fbs_hosts = hs;
        }
        if let Some(c) = &spru_cfg {
            mp.reserve("bts.spru", Spru::<W>::bytes(&lay, c, &chain).map_err(e)? + Spru::<W>::bind_bytes(c, n));
            if matches!(origin, Origin::Generate) {
                mp.reserve("keys.secret", DevSecret::<W>::bytes(&lay));
            }
            let w = BtsWorkShape { k_max: 1, g_max: 1, em_slots: 0, em_kk: 1, spare: 0 };
            wshape = Some(wshape.map_or(w, |x| x.max(w)));
        }
        let w = wshape.unwrap_or(BtsWorkShape { k_max: 1, g_max: 1, em_slots: 0, em_kk: 1, spare: 0 });
        wshape = Some(w);
        mp.reserve("bts.work", BtsWork::<W>::bytes(&lay, w));
        let n_slab = ps.programs.iter().map(|p| p.mem.slot_bytes.len()).max().unwrap_or(0);
        mp.reserve("replay.slab", Slab::<W>::bytes(&lay, n_slab, held_words(ps, &lay, chain.dnum(), k_max)));
        let reg_bytes: usize = reg_layouts(&chain, lay, ps)?.iter().map(|l| Arena::bytes_for::<W>(pc_gpu::CtBuf::<pc_cuda::Compute, W>::words(l, 1))).sum();
        mp.reserve("replay.regs", reg_bytes);
        group_bytes = ps.programs.iter().map(|p| PBound::<W>::group_bytes(p, ps.dyn_rot.len())).sum();
        mp.reserve("replay.groups", group_bytes);
        if let Some(pp) = &pcmm {
            pp.reserve(mp, lay.rows())?;
        }
        if let Some(tp) = &tfhe {
            tp.reserve(mp, n)?;
        }
        // streamed weights: the expander's scratch at the deepest sum's limbs, the weight frames
        let (coeff_rows, frame_rows) = stream_needs(ps)?;
        if coeff_rows > 0 {
            mp.reserve("encode.coeff", pc_gpu::encode_dev::CoeffRowsDevice::<W>::bytes(&lay, coeff_rows));
            let nb = pc_gpu::encode_dev::CoeffRowsDevice::<W>::ntt_bytes(&lay, coeff_rows, ps.coeff_ntt_gb);
            if nb > 0 {
                mp.reserve("encode.coeff_ntt", nb);
            }
        }
        if let Some((rows, pages)) = &ps.kv {
            mp.reserve("kv", pc_program::kv::PinnedKv::<W>::bytes(&lay, rows, pages));
        }
        // the side lane: a second executor's workspaces and op layer
        let side_bytes = mp.ks_work + mp.bconv_work + mp.scratch + KsWork::<W>::regen_bytes(&lay, chain.dnum());
        mp.reserve("replay.side", side_bytes);
        Ops::<W>::reserve(mp, &ocfg);
        if pc_program::schedule::side_products() {
            mp.reserve("side.rr", pc_gpu::relin::RelinRescaler::<W>::bytes(&chain, &lay, k_max).map_err(e)?);
        }
        if pc_program::compile::lanes::on() {
            mp.reserve("side.gather", pc_program::bind::Gather::<W>::bytes(&lay));
        }
        if let Some(cp) = &ccmm {
            cp.reserve(mp, chain.q.len(), n)?;
        }
        mp.reserve("slack", 256 << 20);
        // the weights last: kept (PC_STREAM_HELD), they can take what the rest leaves
        if coeff_rows > 0 {
            if pc_program::replica::held_auto() {
                pc_program::replica::set_auto_share(1.0);
                // 1 GB stays for what the driver takes beside the arena (graphs, events)
                let free = device.mem_info().map_err(|x| e(x.into()))?.0.saturating_sub(mp.total() + (1 << 30));
                if let Some((rows, _)) = held_rows(ps)? {
                    // the share is of every block's rows, each block's rounded up to 32
                    let even = 1.0 / crate::remote::devices() as f64;
                    let all = pc_gpu::encode_dev::HeldRows::bytes(n, rows) as f64 / even;
                    let round = pc_gpu::encode_dev::HeldRows::bytes(n, 32 * ps.programs.len());
                    pc_program::replica::set_auto_share((free.saturating_sub(round) as f64 / all).min(even));
                }
            }
            mp.reserve("stream", match held_rows(ps)? {
                Some((rows, _)) => pc_gpu::encode_dev::HeldRows::bytes(n, rows),
                None => pc_program::residency::StreamRing::bytes(n, &pc_program::residency::StreamRingCfg { frames: ps.stream_frames, frame_rows }),
            });
            // PC_COEFF_MANY_STORE: expanded rows in what is still free, one GPU that keeps every row
            if crate::remote::devices() == 1 && held_rows(ps)?.is_some() {
                let free = device.mem_info().map_err(|x| e(x.into()))?.0.saturating_sub(mp.total());
                store = pc_gpu::encode_dev::store_bytes(free);
                if store > 0 {
                    mp.reserve("coeff.store", store);
                }
            }
        }
    }
    let mem_report = mplan.report();
    let arena = Box::new(mplan.allocate(&device).map_err(e)?);
    // SAFETY: the box is owned by the `Dev` built below together with every borrower, and dropped after them
    let a: &'static Arena = unsafe { &*(arena.as_ref() as *const Arena) };
    let mut ex = Executor::<W>::new(&device, a, &mplan).map_err(e)?;
    ex.ks.carve_regen(a, &lay).map_err(e)?;
    if sizes.low_seeded > 0 {
        ex.carve_seeded_d2(a, &lay, sizes.low_rows).map_err(e)?;
    }
    let ctx = Context::<W, M>::new(a, &ex.copy, chain.clone(), &mplan).map_err(e)?;
    let mut pool = CtPool::<W>::new(a, &mplan).map_err(e)?;
    if sizes.low_pool > 0 {
        pool.add_low(a, &lay, sizes.low_pool, sizes.low_rows, false, false).map_err(e)?;
    }
    if sizes.low_pool2 > 0 {
        pool.add_low(a, &lay, sizes.low_pool2, sizes.low_rows2, false, false).map_err(e)?;
    }
    if sizes.low_seeded > 0 {
        pool.add_low(a, &lay, sizes.low_seeded, sizes.low_rows, true, sizes.low_packed).map_err(e)?;
    }
    // the other devices keep the shared rotation keys only
    let remote_extra = pc_gpu::keys::ExtraKeySpec { rots_low: Vec::new(), ..extra.clone() };
    let mut plans = KsPlans::new(a, &ex.compute, &ctx, k_max).map_err(e)?;
    plans.add_low(a, &ex.compute, &ctx, &low_tops).map_err(e)?;
    if acc_k > 0 {
        plans.add_groups(a, &ex.compute, &ctx, acc_k, &low_tops).map_err(e)?;
    }
    let mut keys = KeySet::carve(a, &chain, &spec, layout).map_err(e)?;
    keys.carve_relin_levels(a, &levels).map_err(e)?;
    keys.carve_extra(a, &chain, &extra).map_err(e)?;
    let mut prng = match ks.seed {
        Some(s) => Prng::from_seed([0x5e55_1013, s as u32, (s >> 32) as u32, 4, 5, 6, 7, 8], 0),
        None => Prng::from_os().map_err(|x| e(x.into()))?,
    };
    let host_secret = |b: &[u8]| -> PyResult<SecretKey> { Ok(pc_client::ClientSecret::from_bytes(b).map_err(cerr)?.sk) };
    // the host secret: sampled or given (Generate), the client's (DebugBundle), none (Bundle)
    let sk: Option<SecretKey> = match origin {
        Origin::Generate => Some(match &ks.secret {
            Some(b) => host_secret(b)?,
            None => SecretKey::sample(&mut prng, n).map_err(|x| e(x.into()))?,
        }),
        Origin::DebugBundle(_, b) => Some(host_secret(b)?),
        Origin::Bundle(_) => None,
    };
    let mut secret = match &sk {
        Some(sk) => {
            let mut d = DevSecret::carve(a, lay).map_err(e)?;
            d.load(&ctx, &ex.compute, sk).map_err(e)?;
            Some(d)
        }
        None => None,
    };
    let tk = std::time::Instant::now();
    let (mut kg, mut bundle) = match (origin, &spec_req) {
        (Origin::Generate, _) => {
            let mut kg = KeyGen::new(a, &ex.compute, &chain, &shapes).map_err(e)?;
            let sec = secret.as_ref().ok_or_else(|| PyRuntimeError::new_err("device keygen without a secret"))?;
            kg.generate_set(&ctx, &mut ex, sec, &mut keys, &mut prng).map_err(e)?;
            if !levels.is_empty() {
                kg.add_levels(a, &ex.compute, &chain, &levels).map_err(e)?;
                for l in &levels {
                    let k = &mut keys.relin_levels.get_mut(&l.top).ok_or_else(|| PyRuntimeError::new_err("level key not carved"))?.1;
                    kg.generate_level(&ctx, &mut ex, sec, k, l.top, &mut prng).map_err(e)?;
                }
                ex.sync_compute().map_err(e)?;
            }
            (Some(kg), None)
        }
        (Origin::Bundle(path) | Origin::DebugBundle(path, _), Some(req)) => (None, Some(import_bundle(path, req, &chain, &ex.compute, &mut keys)?)),
        _ => return Err(PyRuntimeError::new_err("bundle session without its key request")),
    };
    let keygen_s = tk.elapsed().as_secs_f64();
    let stage = ex.ks.stage_ptrs();
    let mut groups = build_groups(a, &ex.compute, n, ks, &keys, &steps, stage)?;
    set_low_groups(a, &ex.compute, &chain, &keys, &low_steps, stage, &mut groups)?;
    let users = if sizes.user_keys > 0 {
        let sh = pc_gpu::keys::KskShape::bottom(&chain).map_err(e)?;
        let slots = (0..sizes.user_keys)
            .map(|_| pc_gpu::keys::DevKsk::carve(a, pc_gpu::keys::KeyRole::EncDenseToSparse, sh, layout, n))
            .collect::<pc_gpu::Result<Vec<_>>>()
            .map_err(e)?;
        let groups = slots.iter().map(|k| KeyGroup::new(a, &ex.compute, n, &[k as &dyn KsKeyRef], stage)).collect::<pc_gpu::Result<Vec<_>>>().map_err(e)?;
        Some(Users { slots, groups, names: HashMap::new(), free: (0..sizes.user_keys).rev().collect() })
    } else {
        None
    };
    let packs = if sizes.pack_keys > 0 {
        let plan = pc_gpu::ks::PackPlan::new(a, &ex.compute, &ctx, &plans, sizes.pack_sub).map_err(e)?;
        let slots = (0..sizes.pack_keys).map(|_| pc_gpu::ks::PackKey::carve(a, n, sizes.pack_sub, plan.ids.len())).collect::<pc_gpu::Result<Vec<_>>>().map_err(e)?;
        Some(Packs { plan, slots, names: HashMap::new(), free: (0..sizes.pack_keys).rev().collect() })
    } else {
        None
    };
    let mut ops = Ops::new(a, &device, &ex.compute, &ctx, ocfg).map_err(e)?;
    ops.rr = Some(pc_gpu::relin::RelinRescaler::new(a, &ex.compute, &ctx, k_max).map_err(e)?);
    let pt_events = Box::new(EventPool::new(&device, 64).map_err(|x| e(x.into()))?);
    // SAFETY: `pt_events` is boxed and declared after `pts` in State, so it outlives the store's borrow
    let ev: &'static EventPool = unsafe { &*(pt_events.as_ref() as *const EventPool) };
    let pts = PtStore::new(a, &device, &ex.compute, &ctx, ev, pcfg).map_err(e)?;
    let mut enc = Encryptor::new(a, &ex.compute, lay, secret.is_none(), &mut prng).map_err(e)?;
    if ks.lean {
        // a lean bundle carries no public key: the session never encrypts (encrypt_pk refuses)
        enc.pk = None;
    }
    if let (Some(pk), Some(b)) = (enc.pk.as_mut(), bundle.as_mut()) {
        let words = b.pk.take().ok_or_else(|| PyValueError::new_err("key bundle: no public key (the server encrypts public values with it)"))?;
        let nq = chain.q.len();
        if words.len() != 2 * nq * n {
            return Err(PyValueError::new_err(format!("key bundle: public key of {} words", words.len())));
        }
        let rows: Vec<usize> = (0..nq).collect();
        for part in 0..2 {
            pk.buf.upload_rows(&ex.compute, 0, part, &rows, &words[part * nq * n..(part + 1) * nq * n]).map_err(e)?;
        }
    }
    let secret_side = match secret.take() {
        Some(sec) => {
            let mut dec2 = Decryptor::new(a, &ex.compute, lay, 2, 1).map_err(e)?;
            let mut dec3 = Decryptor::new(a, &ex.compute, lay, 3, 1).map_err(e)?;
            let mut dec4 = Decryptor::new(a, &ex.compute, lay, 4, 1).map_err(e)?;
            dec2.load_secret(&ex.compute, &sec).map_err(e)?;
            dec3.load_secret(&ex.compute, &sec).map_err(e)?;
            dec4.load_secret(&ex.compute, &sec).map_err(e)?;
            Some(SecretSide { secret: sec, dec2, dec3, dec4 })
        }
        None => None,
    };
    let tables = Arc::new(ctx.scale.clone());
    // planned: the routes on the generated keys, the slab, the registers (zeroed: a KV input before its first
    // write reads an encryption of 0 at any level)
    let planned = match plan {
        None => None,
        Some(ps) => {
            let shadows: Vec<Shadow> = ps.shadows.iter().map(|c| Shadow::new(c.clone(), Some(tables.clone()))).collect();
            let sh0 = shadows.first().cloned().ok_or_else(|| PyValueError::new_err("Session(programs=[]): no program"))?;
            let rplans = crate::routes::RoutePlans { splan: &splan, dplan: &dplan, sb_cfgs: &sb_cfgs, cplans: &cplans };
            let crate::routes::RouteSet { dense, plain, sparse, classic, .. } = crate::routes::build(a, &device, &ex.compute, &ctx, &keys, stage, &rplans)?;
            let mut spru_secret = None;
            let spru = match &spru_cfg {
                Some(c) => {
                    let mut sp = match (&mut kg, bundle.as_mut()) {
                        (Some(kg), _) => {
                            let (sec, sk) = secret_side.as_ref().zip(sk.as_ref()).ok_or_else(|| PyRuntimeError::new_err("SPRU keygen without a secret"))?;
                            let mut ssec = DevSecret::<W>::carve(a, lay).map_err(e)?;
                            let skey = SpruKey::sample(&mut prng, n, c).map_err(e)?;
                            let sp = Spru::<W>::new(a, &ctx, &mut ex, kg, &mut enc, &sec.secret, &mut ssec, sk, &skey, c.clone(), &sh0, &mut prng).map_err(e)?;
                            spru_secret = Some(ssec);
                            sp
                        }
                        (None, Some(b)) => b.spru(a, &ctx, &ex.compute, c)?,
                        (None, None) => return Err(PyRuntimeError::new_err("SPRU route without key material")),
                    };
                    sp.bind(a, &ex.compute, &keys, stage).map_err(e)?;
                    Some(SpruRoute { spru: RefCell::new(sp), ring_n: n, cf_default: 6, deg: chain_deg(&ctx).map_err(e)?, carved: 0 })
                }
                None => None,
            };
            let work = BtsWork::<W>::new(a, lay, wshape.unwrap_or(BtsWorkShape { k_max: 1, g_max: 1, em_slots: 0, em_kk: 1, spare: 0 })).map_err(e)?;
            let n_slab = ps.programs.iter().map(|p| p.mem.slot_bytes.len()).max().unwrap_or(0);
            let slab = Slab::<W>::new(a, lay, n_slab, held_words(&ps, &lay, chain.dnum(), k_max)).map_err(|x| PyRuntimeError::new_err(x.to_string()))?;
            let mut regs = vec![];
            for rl in reg_layouts(&chain, lay, &ps)? {
                let mut c = Ct::new(pc_shadow::CtMeta::new(0, 1), pc_gpu::CtBuf::new(a, "replay.regs", rl, 1).map_err(e)?);
                c.buf.buf.zero(&ex.compute).map_err(|x| e(x.into()))?;
                regs.push(c);
            }
            let _ = &needs;
            // the PCMM keys are made here, from the host secret (the driver drops it after setup)
            let mut remote_pcmm: Vec<Option<crate::pcmm::RemotePcmmSpec>> = vec![];
            let pc = match pcmm {
                Some(pp) => {
                    if dense.is_none() {
                        return Err(PyValueError::new_err("Session(pcmm=...): no program has a PCMM finish (no StC-first route)"));
                    }
                    let tp = std::time::Instant::now();
                    let pk = match bundle.as_mut() {
                        Some(b) => std::mem::take(&mut b.pcmm),
                        None => {
                            let sk = sk.as_ref().ok_or_else(|| PyRuntimeError::new_err("PCMM keygen without a secret"))?;
                            pp.ts().iter().map(|&t| pc_core::pcmm_keys::PcmmKeys::generate(&sk.s, &chain.q[..4], t, &mut prng)).collect::<Result<Vec<_>, _>>().map_err(|x| e(x.into()))?
                        }
                    };
                    // PC_JOINT_LINEAR: the remote device's share (its engine is built with the remote device below)
                    remote_pcmm = (0..crate::remote::helpers()?.len()).map(|h| pp.remote_spec(&pk, h)).collect();
                    Some(crate::pcmm::PcmmRt::build(pp, a, &device, &ex.compute, &ctx, pk, tp.elapsed().as_secs_f64())?)
                }
                None => None,
            };
            // the CCMM keys too (PC_CCMM_SPLIT: a copy for the remote device's engine)
            let mut remote_ccmm: Option<crate::remote::RemoteCcmmSpec> = None;
            let cc = match ccmm {
                Some(cp) => {
                    let d = dense.as_ref().ok_or_else(|| PyValueError::new_err("Session(ccmm=True): no program has a CCMM finish (no StC-first route)"))?;
                    let cf = d.sf.cf_default.unwrap_or(13);
                    let tc = std::time::Instant::now();
                    let ck = match bundle.as_mut() {
                        Some(b) => b.ccmm.take().ok_or_else(|| PyValueError::new_err("key bundle: no CCMM keys"))?,
                        None => {
                            let sk = sk.as_ref().ok_or_else(|| PyRuntimeError::new_err("CCMM keygen without a secret"))?;
                            pc_core::ccmm_keys::CcmmKeys::generate(&sk.s, &chain.q[..4], &mut prng).map_err(|x| e(x.into()))?.0
                        }
                    };
                    if pc_program::replay::ccmm_split() && crate::remote::requested()?.is_some() {
                        remote_ccmm = Some(crate::remote::RemoteCcmmSpec { keys: ck.clone(), cfg: cp.cfg.clone() });
                    }
                    Some(crate::matmul::CcmmRt::build(cp, a, &device, &ex.compute, &ctx, ck, tc.elapsed().as_secs_f64(), cf)?)
                }
                None => None,
            };
            let fb = match (&dense, fbs_hosts.is_empty()) {
                (_, true) => None,
                (Some(route), false) => {
                    let mut pre = BTreeMap::new();
                    for (nm, h) in &fbs_hosts {
                        pre.insert(nm.clone(), route.build_fbs(a, &ex.compute, &ctx, &keys, stage, h).map_err(e)?);
                    }
                    Some(crate::fbs::FbsRt { pre, calls: 0 })
                }
                (None, false) => return Err(PyValueError::new_err("fbs finishes without an StC-first route")),
            };
            // the TFHE switch keys, from the host secret (no client bundle carries them yet)
            let tf = match tfhe {
                Some(tp) => {
                    if dense.is_none() {
                        return Err(PyValueError::new_err("Session(tfhe=...): no program has a TFHE finish (no StC-first route)"));
                    }
                    let sk = sk.as_ref().ok_or_else(|| PyRuntimeError::new_err("Session(tfhe=...): TFHE keygen needs the host secret (no key bundle carries TFHE keys)"))?;
                    Some(crate::tfhe::TfheRt::build(tp, a, &device, &ex.compute, &ctx, &sk.s, chain.q[0], chain.q[1], &mut prng)?)
                }
                None => None,
            };
            let replayer = Replayer::new(ReplayCfg { use_graphs: ps.use_graphs, check_meta: ps.check_meta, graphs_per_block: 2 });
            let (coeff_rows, frame_rows) = stream_needs(&ps)?;
            let held = held_rows(&ps)?;
            let stream_events = Box::new(EventPool::new(&device, ps.stream_frames + ps.kv.as_ref().map_or(0, |k| k.1.iter().max().map_or(0, |m| m + 1)) + 16).map_err(|x| e(x.into()))?);
            // SAFETY: boxed and declared after `ring` / `kv` in Planned, so it outlives their borrows
            let sev: &'static EventPool = unsafe { &*(stream_events.as_ref() as *const EventPool) };
            let (coeff, ring) = if coeff_rows > 0 {
                let mut c = pc_gpu::encode_dev::CoeffRowsDevice::new(a, &ex.compute, lay, coeff_rows).map_err(e)?;
                if held.is_some() && ps.coeff_ntt_gb > 0.0 {
                    return Err(PyValueError::new_err("exec.coeff_ntt_gb (PC_COEFF_NTT_GB): not with weight rows held across GPUs"));
                }
                if let Some((rows, _)) = held {
                    c.held = Some(pc_gpu::encode_dev::HeldRows::new(a, n, rows).map_err(e)?);
                    if store > 0 {
                        c.store = Some(pc_gpu::encode_dev::RowStore::new(a, store).map_err(e)?);
                    }
                    (Some(c), None)
                } else {
                let nb = pc_gpu::encode_dev::CoeffRowsDevice::<W>::ntt_bytes(&lay, coeff_rows, ps.coeff_ntt_gb);
                if nb > 0 {
                    c.attach_ntt(a, &lay, nb, &chain.primes()).map_err(e)?;
                    // keep 5 GB of the device free beside the stored rows (graph captures, lazily loaded kernels)
                    let free = device.mem_info().map_err(|x| e(x.into()))?.0;
                    if free < 5_000_000_000 {
                        return Err(PyRuntimeError::new_err(format!("exec.coeff_ntt_gb={} (PC_COEFF_NTT_GB): {:.2} GB of stored NTT rows leave {:.2} GB of the device free, under 5 GB: lower it by {:.2} GB", ps.coeff_ntt_gb, nb as f64 / 1e9, free as f64 / 1e9, (5e9 - free as f64) / 1e9)));
                    }
                    eprintln!("[session] stored NTT rows: {:.2} GB (exec.coeff_ntt_gb), {}, device free {:.2} GB", nb as f64 / 1e9, if c.ntt_packed() == Some(true) { "packed 28 bits a word" } else { "plain words" }, free as f64 / 1e9);
                }
                let r = pc_program::residency::StreamRing::new(a, &device, n, pc_program::residency::StreamRingCfg { frames: ps.stream_frames, frame_rows }, sev).map_err(|x| PyRuntimeError::new_err(x.to_string()))?;
                (Some(c), Some(r))
                }
            } else {
                (None, None)
            };
            let kv = match ps.kv.clone() {
                Some((rows, pages)) => Some(pc_program::kv::PinnedKv::new(a, &device, lay, rows, pages, sev).map_err(|x| PyRuntimeError::new_err(x.to_string()))?),
                None => None,
            };
            let streams = StreamReg { rows: ps.streams.clone(), pinned: HashMap::new() };
            let side = {
                let mut sx = Executor::<W>::new_side(&device, a, &mplan).map_err(e)?;
                sx.ks.carve_regen(a, &lay).map_err(e)?;
                let mut sops = Ops::new(a, &device, &sx.compute, &ctx, ocfg).map_err(e)?;
                if pc_program::schedule::side_products() {
                    sops.rr = Some(pc_gpu::relin::RelinRescaler::new(a, &sx.compute, &ctx, k_max).map_err(e)?);
                }
                let n_ev = ps.programs.iter().map(|p| p.ops.iter().map(|o| o.members().len()).sum::<usize>()).max().unwrap_or(0) + 16;
                let ev = (0..n_ev).map(|_| Event::new(&device)).collect::<Result<Vec<_>, _>>().map_err(|x| e(x.into()))?;
                let fork = Event::new(&device).map_err(|x| e(x.into()))?;
                let join = Event::new(&device).map_err(|x| e(x.into()))?;
                sx.compute.sync().map_err(|x| e(x.into()))?;
                // PC_LANE_ORDER: rotation and product units run on the side lane too, on gather buffers of its own
                let gather = if pc_program::compile::lanes::on() { Some(pc_program::bind::Gather::new(a, lay).map_err(|x| PyRuntimeError::new_err(x.to_string()))?) } else { None };
                Some(SideLane { ex: sx, ops: sops, ev, fork, join, gather })
            };
            // PC_REMOTE_DEVICE: a second device for the refresh batches (its own copy of the keys and the routes)
            let mut remote_pcmm = remote_pcmm.into_iter();
            // device d (1: the remote, 2..: the helpers in order) keeps the KV units homed there (PC_KV_HOMES)
            let rspec = |d: u8| (pc_program::switch::mode() > 0).then(|| crate::remote::ReplicaSpec { n_slab: slab.slots.len(), held_words: held_words(&ps, &lay, chain.dnum(), k_max), group_bytes, pt_span: pc_program::replica::pt_mirror().then(|| pts.span()), stream: (coeff_rows > 0).then_some((coeff_rows, frame_rows, ps.stream_frames, held.map_or(0, |h| h.1))), kv: ps.kv_home.iter().enumerate().filter(|(_, h)| h.0 == d).map(|(u, h)| (u, h.1)).collect() });
            let remote = match crate::remote::requested()? {
                Some(ord) => {
                    let rplans = crate::routes::RoutePlans { splan: &splan, dplan: &dplan, sb_cfgs: &sb_cfgs, cplans: &cplans };
                    Some(crate::remote::RemoteDev::build(ord, &device, &keys, &ex.compute, &chain, k_max, layout, &spec, &remote_extra, &levels, ocfg, &rplans, side.as_ref().map_or(0, |sl| sl.ev.len()), remote_pcmm.next().flatten(), rspec(1), remote_ccmm.take())?)
                }
                None => None,
            };
            // further helpers (PC_REMOTE_DEVICE=1,2,3): keys, routes, their share of the joint linears, a replica lane
            let mut helpers: Vec<crate::remote::RemoteDev> = vec![];
            for (hi, &ord) in crate::remote::helpers()?.iter().enumerate().skip(1) {
                let rplans = crate::routes::RoutePlans { splan: &splan, dplan: &dplan, sb_cfgs: &sb_cfgs, cplans: &cplans };
                helpers.push(crate::remote::RemoteDev::build(ord, &device, &keys, &ex.compute, &chain, k_max, layout, &spec, &remote_extra, &levels, ocfg, &rplans, side.as_ref().map_or(0, |sl| sl.ev.len()), remote_pcmm.next().flatten(), rspec(hi as u8 + 1), None)?);
            }
            // the replicas copy between helpers too
            let all: Vec<&crate::remote::RemoteDev> = remote.iter().chain(&helpers).collect();
            for (i, x) in all.iter().enumerate() {
                for y in all.iter().skip(i + 1) {
                    if x.device.ordinal() != y.device.ordinal() {
                        let p = (x.device.enable_peer(&y.device).map_err(|z| e(z.into()))?, y.device.enable_peer(&x.device).map_err(|z| e(z.into()))?);
                        eprintln!("[remote] devices {} and {}: peer access {}/{}", x.device.ordinal(), y.device.ordinal(), p.0, p.1);
                    }
                }
            }
            device.make_current().map_err(|x| e(x.into()))?;
            Some(Planned { bounds: vec![], pcmm: pc, ccmm: cc, tfhe: tf, fbs: fb, shadows: vec![], replayer, slab, regs, work, dense, plain, sparse, classic, spru, spru_secret, spec: ps, group_bytes, stats: PlannedStats::default(), side, remote, helpers, coeff, ring, streams, stream_tag: vec![], tag_layouts: vec![], stream_order: vec![], stream_need: Default::default(), kv, stream_events })
        }
    };
    ex.compute.sync().map_err(|x| e(x.into()))?;
    let sh = Shadow::new(sc, Some(tables));
    let source = if layout == KskLayout::Dense { KskSource::Cached } else { KskSource::Regen };
    let state = State {
        planned,
        ops,
        pts,
        ex,
        keys,
        plans,
        groups,
        enc,
        secret: secret_side,
        sk,
        prng,
        pt_events,
        named: HashMap::new(),
        cached: HashMap::new(),
        enc_hits: 0,
        enc_misses: 0,
        pt_pins: std::collections::HashMap::new(),
        pt_cache: Vec::new(),
        pt_cache_arena: None,
        users,
        packs,
    };
    Ok(Dev {
        st: RefCell::new(state),
        pool,
        ctx,
        sh,
        source,
        radix_bits,
        complex,
        geometry,
        debug_refresh,
        frozen: std::cell::Cell::new(false),
        mem_report,
        keygen_s,
        setup_s: t0.elapsed().as_secs_f64(),
        arena,
        device,
    })
}

/// The constructor arguments of a session (`Session(...)`, `Session.from_bundle`, `Session.key_manifest`).
pub(crate) struct Args {
    cfg: pc_config::Config,
    ks: PyKeySource,
    sizes: Sizes,
    geometry: Geometry,
    plan: Option<PlanSpec>,
    pp: Option<crate::pcmm::PcmmPlan>,
    cp: Option<crate::matmul::CcmmPlan>,
    tp: Option<crate::tfhe::TfhePlan>,
}

#[allow(clippy::too_many_arguments)]
fn args(config: &PyConfig, keys: &PyKeySource, size: Option<HashMap<String, usize>>, pool: usize, pt_slots: usize, encode_threads: usize, programs: Option<Vec<PyRef<'_, crate::program::PyProgram>>>, regs: usize, pt_rows: usize, dyn_rot: Vec<i64>, stc_cache: usize, pcmm: Option<Vec<crate::pcmm::LinSpec>>, pcmm_cf: u32, check_meta: bool, ccmm: bool, streams: Option<BTreeMap<String, usize>>, stream_frames: usize, kv: Option<(Vec<usize>, Vec<usize>)>, reg_levels: Vec<u32>, pt_levels: Vec<u32>, tfhe: Option<usize>, kv_home: Vec<u8>) -> PyResult<Args> {
    let s = size.unwrap_or_default();
    let g = |k: &str, d: usize| s.get(k).copied().unwrap_or(d);
    let geometry = Geometry {
        hid: g("hidDim", 1024),
        dim: g("dim", 768),
        heads: g("numHeads", 16),
        heads_real: g("numHeadsReal", 12),
        exp: g("expDim", 4096),
        exp_real: g("expanded", 3072),
        seq_len: g("seqLen", 1024),
    };
    let mut sizes = Sizes { pool, pt_slots, encode_threads, low_pool: g("lowPool", 0), low_rows: g("lowRows", 0), low_pool2: g("lowPool2", 0), low_rows2: g("lowRows2", 0), low_seeded: g("lowSeeded", 0), low_packed: g("lowPacked", 0) != 0, user_keys: g("userKeys", 0), pack_keys: g("packKeys", 0), pack_sub: g("packSub", 0), k_max: g("kMax", 8) };
    if sizes.pack_keys > 0 {
        let chain = crate::shadow::chain_of(&config.0)?;
        sizes.pack_sub = s.get("packSub").copied().unwrap_or_else(|| pc_client::client::pack_max_stride(&chain));
        pc_client::client::check_pack_stride(&chain, sizes.pack_sub).map_err(cerr)?;
    }
    let cfg = config.0.clone();
    let ks = keys.clone();
    let plan = match programs {
        None => None,
        Some(ps) => {
            let mut shadows = vec![];
            for p in &ps {
                shadows.push(p.sh_cfg.clone().ok_or_else(|| PyValueError::new_err(format!("{}: no runtime Shadow (compile it with Program.compile)", p.prog.block)))?);
            }
            Some(PlanSpec {
                programs: ps.iter().map(|p| p.prog.clone()).collect(),
                shadows,
                regs,
                reg_levels,
                pt_rows,
                pt_levels,
                dyn_rot,
                stc_cache,
                use_graphs: cfg.exec.use_graphs.unwrap_or(true),
                check_meta,
                streams: streams.unwrap_or_default(),
                stream_frames,
                kv_home: match &kv {
                    Some((rows, _)) if kv_home.iter().any(|&h| h > 0) => {
                        if kv_home.len() != rows.len() {
                            return Err(PyValueError::new_err(format!("Session(kv_home=...): {} homes for {} KV units", kv_home.len(), rows.len())));
                        }
                        kv_home.iter().zip(rows).map(|(&h, &r)| (h, r)).collect()
                    }
                    _ => vec![],
                },
                // a unit a helper keeps: one row here (the check reruns the helpers' steps here: the whole state)
                kv: kv.map(|(rows, pages)| {
                    let mirror = pc_program::replay::replica_check();
                    (rows.iter().enumerate().map(|(u, &r)| if !mirror && kv_home.get(u).is_some_and(|&h| h > 0) { 1 } else { r }).collect(), pages)
                }),
                coeff_ntt_gb: cfg.exec.coeff_ntt_gb.unwrap_or(0.0),
            })
        }
    };
    let pp = match pcmm {
        Some(specs) if !specs.is_empty() => {
            if plan.is_none() {
                return Err(PyValueError::new_err("Session(pcmm=...) serves planned programs: pass programs=[...]"));
            }
            // PF_PCMM_BATCH / _DROPS (the tip's defaults 4 / on): finish groups, sized to the programs' finishes
            let batch = knob(cfg.model.prefill.pcmm_batch, 4, "model.prefill.pcmm_batch")? as usize;
            let mut pp = crate::pcmm::PcmmPlan::new(&specs, pcmm_cf, batch, cfg.model.prefill.pcmm_batch_drops.unwrap_or(true))?;
            if let Some(ps) = &plan {
                pp.fit(&ps.programs)?;
                if pp.pool.is_some() && ps.use_graphs {
                    return Err(PyValueError::new_err("PC_PCMM_WEIGHTS_PER_PROGRAM=1 with CUDA graphs: a captured finish bakes its weight buffer (exec.use_graphs=0)"));
                }
            }
            Some(pp)
        }
        _ => None,
    };
    if ccmm && plan.is_none() {
        return Err(PyValueError::new_err("Session(ccmm=True) serves planned programs: pass programs=[...]"));
    }
    let cp = ccmm.then(|| crate::matmul::CcmmPlan { cfg: pc_gpu::matmul::ccmm::CcmmCfg::default() });
    let tp = match tfhe {
        Some(max) if max > 0 => {
            if plan.is_none() {
                return Err(PyValueError::new_err("Session(tfhe=...) serves planned programs: pass programs=[...]"));
            }
            Some(crate::tfhe::TfhePlan { max })
        }
        _ => None,
    };
    Ok(Args { cfg, ks, sizes, geometry, plan, pp, cp, tp })
}

/// The device session. `Session(config, keys)` sizes and allocates the arena, generates the keys and carves every
/// table; `complete_setup()` freezes the arena (no device allocation after it); `fhe` is the eager op surface.
#[pyclass(name = "Session", module = "perseus._pc", unsendable)]
pub struct PySession {
    pub(crate) dev: Rc<Dev>,
    fhe: Option<Py<crate::fhe::PyFhe>>,
}

#[pymethods]
impl PySession {
    /// `size`: the model geometry `inf.size` reports (`hidDim`, `dim`, `numHeads`, `numHeadsReal`, `expDim`,
    /// `expanded`, `seqLen`; GPT-2 small by default). `pool`: eager ciphertext slots. `pt_slots`: device plaintext
    /// slots (least recently used reused beyond). `debug_refresh`: TEST ONLY — the bootstrap family refreshes by
    /// decrypting and re-encrypting at the route's landing (`Fhe.refresh_via_decrypt`) instead of raising.
    ///
    /// Planned sessions (`programs`: compiled `Program`s, bound later with `Program.bind` before `complete_setup`):
    /// the session also carves the refresh routes the programs' sites use (dense / StC-first with the sites' raise
    /// drops and real-payload chain, SparseB per slot count and drop, SPRU), their work buffers, one ciphertext slab
    /// of the largest program's slot count, `regs` carry registers (block exits, KV states: `run`'s inputs and
    /// outputs) and the programs' key groups; plaintexts stay resident (`pt_slots` slots of `pt_rows` rows, 0 =
    /// every prime). `dyn_rot`: the rotation steps dynamic rotate steps may take (`Program.set_rotation`).
    /// `stc_cache`: StC-first last-stage cache entries (every key a captured block uses must stay cached).
    #[new]
    ///
    /// Streamed weights: `streams` {linear: rows} declares the linears the programs' `CoeffSum`s read
    /// (float32 coefficient rows, uploaded with `stream_weights`); `stream_frames` device weight frames rotate over
    /// the blocks in `stream_order`. `kv` (rows per unit, device page per unit): the K/V states in pinned host pages
    /// (`Program.run(kv_in=, kv_out=)`), several sharing a device page.
    #[pyo3(signature = (config, keys, size=None, pool=256, pt_slots=256, encode_threads=4, debug_refresh=false, programs=None, regs=0, pt_rows=0, dyn_rot=Vec::new(), stc_cache=8, pcmm=None, pcmm_cf=6, check_meta=false, ccmm=false, streams=None, stream_frames=2, kv=None, reg_levels=Vec::new(), pt_levels=Vec::new(), tfhe=None, kv_home=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn new(py: Python<'_>, config: &PyConfig, keys: &PyKeySource, size: Option<HashMap<String, usize>>, pool: usize, pt_slots: usize, encode_threads: usize, debug_refresh: bool, programs: Option<Vec<PyRef<'_, crate::program::PyProgram>>>, regs: usize, pt_rows: usize, dyn_rot: Vec<i64>, stc_cache: usize, pcmm: Option<Vec<crate::pcmm::LinSpec>>, pcmm_cf: u32, check_meta: bool, ccmm: bool, streams: Option<BTreeMap<String, usize>>, stream_frames: usize, kv: Option<(Vec<usize>, Vec<usize>)>, reg_levels: Vec<u32>, pt_levels: Vec<u32>, tfhe: Option<usize>, kv_home: Vec<u8>) -> PyResult<Self> {
        let x = args(config, keys, size, pool, pt_slots, encode_threads, programs, regs, pt_rows, dyn_rot, stc_cache, pcmm, pcmm_cf, check_meta, ccmm, streams, stream_frames, kv, reg_levels, pt_levels, tfhe, kv_home)?;
        let dev = nogil(py, || setup(&x.cfg, &x.ks, &Origin::Generate, x.sizes, x.geometry, debug_refresh, x.plan, x.pp, x.cp, x.tp))?;
        Ok(PySession { dev: Rc::new(dev), fhe: None })
    }

    /// A session on a client's key bundle (`bundle`: the file the client wrote, docs/WIRE.md): the same arguments
    /// as `Session(...)` (`keys` only for its rotation steps, groups, layout and band; its seed / secret unused), the
    /// keys imported instead of generated. The session holds NO secret: encryptions use the bundle's public key,
    /// decryption raises. The bundle must answer this session's `key_manifest` (same keys, chain, plan contract).
    /// `debug_secret` (tests only): the client's secret, making a debug session that can also decrypt.
    #[staticmethod]
    #[pyo3(signature = (config, keys, bundle, size=None, pool=256, pt_slots=256, encode_threads=4, debug_refresh=false, programs=None, regs=0, pt_rows=0, dyn_rot=Vec::new(), stc_cache=8, pcmm=None, pcmm_cf=6, check_meta=false, ccmm=false, streams=None, stream_frames=2, kv=None, reg_levels=Vec::new(), pt_levels=Vec::new(), debug_secret=None, tfhe=None, kv_home=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn from_bundle(py: Python<'_>, config: &PyConfig, keys: &PyKeySource, bundle: std::path::PathBuf, size: Option<HashMap<String, usize>>, pool: usize, pt_slots: usize, encode_threads: usize, debug_refresh: bool, programs: Option<Vec<PyRef<'_, crate::program::PyProgram>>>, regs: usize, pt_rows: usize, dyn_rot: Vec<i64>, stc_cache: usize, pcmm: Option<Vec<crate::pcmm::LinSpec>>, pcmm_cf: u32, check_meta: bool, ccmm: bool, streams: Option<BTreeMap<String, usize>>, stream_frames: usize, kv: Option<(Vec<usize>, Vec<usize>)>, reg_levels: Vec<u32>, pt_levels: Vec<u32>, debug_secret: Option<Vec<u8>>, tfhe: Option<usize>, kv_home: Vec<u8>) -> PyResult<Self> {
        let x = args(config, keys, size, pool, pt_slots, encode_threads, programs, regs, pt_rows, dyn_rot, stc_cache, pcmm, pcmm_cf, check_meta, ccmm, streams, stream_frames, kv, reg_levels, pt_levels, tfhe, kv_home)?;
        let origin = match debug_secret {
            Some(sec) => Origin::DebugBundle(bundle, sec),
            None => Origin::Bundle(bundle),
        };
        let dev = nogil(py, || setup(&x.cfg, &x.ks, &origin, x.sizes, x.geometry, debug_refresh, x.plan, x.pp, x.cp, x.tp))?;
        if matches!(origin, Origin::Bundle(_)) {
            let st = dev.st.borrow();
            if st.secret.is_some() || st.sk.is_some() {
                return Err(PyRuntimeError::new_err("Session.from_bundle: the session ended up holding a secret"));
            }
        }
        Ok(PySession { dev: Rc::new(dev), fhe: None })
    }

    /// The key bundle a `Session.from_bundle` with these arguments needs (JSON, `pc_client::KeySpec`): every
    /// switching key (role + rows), the SPRU material, the PCMM shapes, CCMM, a public key; the chain's params hash
    /// and the plan contract. No device.
    #[staticmethod]
    #[pyo3(signature = (config, keys, size=None, pool=256, pt_slots=256, encode_threads=4, programs=None, regs=0, pt_rows=0, dyn_rot=Vec::new(), stc_cache=8, pcmm=None, pcmm_cf=6, check_meta=false, ccmm=false, streams=None, stream_frames=2, kv=None, reg_levels=Vec::new(), pt_levels=Vec::new(), tfhe=None, kv_home=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn key_manifest(config: &PyConfig, keys: &PyKeySource, size: Option<HashMap<String, usize>>, pool: usize, pt_slots: usize, encode_threads: usize, programs: Option<Vec<PyRef<'_, crate::program::PyProgram>>>, regs: usize, pt_rows: usize, dyn_rot: Vec<i64>, stc_cache: usize, pcmm: Option<Vec<crate::pcmm::LinSpec>>, pcmm_cf: u32, check_meta: bool, ccmm: bool, streams: Option<BTreeMap<String, usize>>, stream_frames: usize, kv: Option<(Vec<usize>, Vec<usize>)>, reg_levels: Vec<u32>, pt_levels: Vec<u32>, tfhe: Option<usize>, kv_home: Vec<u8>) -> PyResult<String> {
        let x = args(config, keys, size, pool, pt_slots, encode_threads, programs, regs, pt_rows, dyn_rot, stc_cache, pcmm, pcmm_cf, check_meta, ccmm, streams, stream_frames, kv, reg_levels, pt_levels, tfhe, kv_home)?;
        let chain = crate::shadow::chain_of(&x.cfg)?;
        let nd = key_needs(&x.cfg, &x.ks, &chain, &x.plan, &x.pp, &x.cp)?;
        manifest(&x.cfg, &chain, &nd, &x.pp, x.cp.is_some())?.to_json().map_err(cerr)
    }

    /// CCMM service: `nf_ref` / `nf_split` from `token` (a fresh encryption at the bootstrap output level:
    /// ccmm.py `prepare`). Returns (nf_ref, nf_split).
    fn ccmm_prepare(&self, py: Python<'_>, token: PyRef<'_, crate::fhe::PyCt>) -> PyResult<(f64, f64)> {
        token.check_full()?;
        let d = &*self.dev;
        let mut st = d.st.borrow_mut();
        let State { planned, ex, ops, plans, .. } = &mut *st;
        let pl = planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        let Planned { ccmm, dense, work, shadows, .. } = pl;
        let rt = ccmm.as_mut().ok_or_else(|| PyRuntimeError::new_err("Session has no CCMM service (ccmm=True)"))?;
        let route = dense.as_ref().ok_or_else(|| PyRuntimeError::new_err("no StC-first route"))?;
        let sh = shadows.first().unwrap_or(&d.sh);
        let src = token.ct_ref();
        nogil(py, || -> pc_gpu::Result<(f64, f64)> {
            let mut b = std::mem::take(&mut rt.b);
            let r = (|| {
                pc_program::replay::copy_ct(&d.ctx, &ex.compute, &mut b[0], src).map_err(|x| pc_gpu::Error::Shape { what: "ccmm_prepare", msg: x.to_string() })?;
                let mut cx = pc_gpu::bts::BtsCx { ctx: &d.ctx, ex: &mut *ex, sh, ks: &*plans, ops: &mut *ops, work: &mut *work };
                rt.prepare(&mut cx, route, &mut b[0])?;
                ex.compute.sync().map_err(pc_gpu::Error::from)?;
                Ok((rt.nf_ref, rt.nf_split))
            })();
            rt.b = b;
            r
        })
        .map_err(gerr)
    }

    /// CCMM service: one CCMM of fresh ciphertexts (16 + 16, any SinC slot values) with explicit operand factors
    /// (the calibration probe of ccmm.py `_calibrate`; the outputs are new session ciphertexts, 16 or 8 merged).
    #[pyo3(signature = (a, b, b_transposed, fa, fb, shift=0, merge=1, kappa=1.0))]
    #[allow(clippy::too_many_arguments)]
    fn ccmm_probe(&self, py: Python<'_>, a: Vec<PyRef<'_, crate::fhe::PyCt>>, b: Vec<PyRef<'_, crate::fhe::PyCt>>, b_transposed: bool, fa: f64, fb: f64, shift: u32, merge: u32, kappa: f64) -> PyResult<Vec<crate::fhe::PyCt>> {
        use pc_core::ccmm_keys::NBIG;
        if a.len() != NBIG || b.len() != NBIG {
            return Err(PyValueError::new_err(format!("ccmm_probe: {} / {} operands, a matrix is {NBIG}", a.len(), b.len())));
        }
        for x in a.iter().chain(b.iter()) {
            x.check_full()?;
        }
        let d = &self.dev;
        let n_out = {
            let mut st = d.st.borrow_mut();
            let State { planned, ex, ops, plans, .. } = &mut *st;
            let pl = planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
            let Planned { ccmm, dense, work, shadows, .. } = pl;
            let rt = ccmm.as_mut().ok_or_else(|| PyRuntimeError::new_err("Session has no CCMM service (ccmm=True)"))?;
            let route = dense.as_ref().ok_or_else(|| PyRuntimeError::new_err("no StC-first route"))?;
            let sh = shadows.first().unwrap_or(&d.sh);
            let srcs: Vec<&Ct<'static, W>> = a.iter().chain(b.iter()).map(|x| x.ct_ref()).collect();
            nogil(py, || -> pc_gpu::Result<usize> {
                let cp = |e: pc_program::Error| pc_gpu::Error::Shape { what: "ccmm_probe", msg: e.to_string() };
                for (i, c) in srcs.iter().enumerate() {
                    let dst = if i < NBIG { &mut rt.a[i] } else { &mut rt.b[i - NBIG] };
                    pc_program::replay::copy_ct(&d.ctx, &ex.compute, dst, c).map_err(cp)?;
                }
                let mut cx = pc_gpu::bts::BtsCx { ctx: &d.ctx, ex: &mut *ex, sh, ks: &*plans, ops: &mut *ops, work: &mut *work };
                rt.run(&mut cx, route, b_transposed, fa, fb, shift, merge, kappa, 0, None, None)
            })
            .map_err(gerr)?
        };
        let mut out = vec![];
        for m in 0..n_out {
            let meta = {
                let st = d.st.borrow();
                st.planned.as_ref().and_then(|p| p.ccmm.as_ref()).map(|c| c.a[m].meta).ok_or_else(|| PyRuntimeError::new_err("ccmm"))?
            };
            let mut o = crate::fhe::PyCt::acquire(d, meta)?;
            {
                let mut st = d.st.borrow_mut();
                let State { planned, ex, .. } = &mut *st;
                let c = planned.as_ref().and_then(|p| p.ccmm.as_ref()).ok_or_else(|| PyRuntimeError::new_err("ccmm"))?;
                pc_program::replay::copy_ct(&d.ctx, &ex.compute, o.ct_mut_ref()?, &c.a[m]).map_err(crate::program::perr)?;
            }
            out.push(o);
        }
        Ok(out)
    }

    /// CCMM service: the calibrated output value per unit operand-factor product (ccmm.py `c_unit`) and the
    /// operating-point factor `kappa` of the programs' finishes.
    #[pyo3(signature = (c_unit, kappa_qk=1.0, kappa_pv=1.0))]
    fn ccmm_set(&self, c_unit: f64, kappa_qk: f64, kappa_pv: f64) -> PyResult<()> {
        let kappa = (kappa_qk, kappa_pv);
        if !(c_unit.is_finite() && c_unit > 0.0 && [kappa_qk, kappa_pv].iter().all(|k| k.is_finite() && *k > 0.0)) {
            return Err(PyValueError::new_err(format!("ccmm_set: c_unit {c_unit}, kappa {kappa:?}")));
        }
        let mut st = self.dev.st.borrow_mut();
        let rt = st.planned.as_mut().and_then(|p| p.ccmm.as_mut()).ok_or_else(|| PyRuntimeError::new_err("Session has no CCMM service (ccmm=True)"))?;
        rt.c_unit = Some(c_unit);
        rt.kappa = kappa;
        Ok(())
    }

    /// CCMM service counters: {calls, keygen_s, c_unit, nf_ref, nf_split}.
    fn ccmm_stats(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        let st = self.dev.st.borrow();
        let rt = st.planned.as_ref().and_then(|p| p.ccmm.as_ref()).ok_or_else(|| PyRuntimeError::new_err("Session has no CCMM service (ccmm=True)"))?;
        let dd = pyo3::types::PyDict::new(py);
        dd.set_item("calls", rt.calls)?;
        dd.set_item("keygen_s", rt.keygen_s)?;
        dd.set_item("c_unit", rt.c_unit)?;
        dd.set_item("nf_ref", rt.nf_ref)?;
        dd.set_item("nf_split", rt.nf_split)?;
        dd.set_item("kappa", rt.kappa)?;
        Ok(dd.unbind())
    }

    /// The plaintext store (`PtStore`): stage / evict the programs' plaintexts.
    #[getter]
    fn pt_store(&self) -> crate::store::PyPtStore {
        crate::store::PyPtStore { dev: self.dev.clone() }
    }

    /// Carry registers of a planned session.
    #[getter]
    fn n_regs(&self) -> usize {
        self.dev.st.borrow().planned.as_ref().map(|p| p.regs.len()).unwrap_or(0)
    }



    /// Make the blocks' plaintexts resident before they run (the store is resident in a planned session: joins
    /// any staged upload into the compute lane). Returns the keys joined.
    fn prefetch(&self, programs: Vec<PyRef<'_, crate::program::PyProgram>>) -> PyResult<usize> {
        let mut st = self.dev.st.borrow_mut();
        let State { planned, pts, ex, .. } = &mut *st;
        let pl = planned.as_ref().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        let mut n = 0;
        for p in programs {
            let i = p.bound_index()?;
            let keys = pl.bounds[i].pt_keys();
            n += keys.len();
            pts.adopt(&self.dev.ctx, ex, &keys).map_err(gerr)?;
        }
        Ok(n)
    }

    /// Upload the int8 digit planes `[nw][rows_out][rows_in]` (bytes) of PCMM linear `name` declared at setup
    /// (`pcmm=`); resident from then on. Synchronous; `pinned=True`: the session keeps the planes in pinned host
    /// memory (copied on the linear's first upload; later uploads may pass b"") and the upload is asynchronous on the
    /// compute lane, in the same order.
    #[pyo3(signature = (name, planes, pinned=false))]
    fn pcmm_upload(&self, py: Python<'_>, name: &str, planes: &[u8], pinned: bool) -> PyResult<()> {
        let mut st = self.dev.st.borrow_mut();
        let State { planned, ex, .. } = &mut *st;
        let pl = planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("Session has no PCMM service (pcmm=)"))?;
        let pc = pl.pcmm.as_mut().ok_or_else(|| PyRuntimeError::new_err("Session has no PCMM service (pcmm=)"))?;
        let dev = if pinned { Some(&self.dev.device) } else { None };
        nogil(py, || pc.upload(&ex.compute, name, planes, dev))?;
        // PC_JOINT_LINEAR: the remote device's planes of a joint linear's far outputs
        for (h, rd) in pl.remote.iter_mut().chain(pl.helpers.iter_mut()).enumerate() {
            if let Some(fp) = pc.joint_far_planes(name, planes, h)? {
                rd.pcmm_upload(name, &fp)?;
            }
        }
        Ok(())
    }

    /// Pooled weights (PC_PCMM_WEIGHTS_PER_PROGRAM=1): free the buffers of PCMM linears `names` for the next
    /// program's uploads (after the finishes issued before, the compute lane's order). Returns how many were resident.
    fn pcmm_evict(&self, py: Python<'_>, names: Vec<String>) -> PyResult<usize> {
        let mut st = self.dev.st.borrow_mut();
        let pc = st.planned.as_mut().and_then(|p| p.pcmm.as_mut()).ok_or_else(|| PyRuntimeError::new_err("Session has no PCMM service (pcmm=)"))?;
        nogil(py, || pc.evict(&names))
    }

    /// Register TFHE LUT `name` (`Session(tfhe=...)`): `values` = f on the n_br-point grid of [-1, 1)
    /// (perseus impl/tfhe.py `grid`), |f| <= 1. Synchronous; re-registering a name replaces it.
    fn tfhe_lut(&self, py: Python<'_>, name: &str, values: Vec<f64>) -> PyResult<()> {
        let mut st = self.dev.st.borrow_mut();
        let State { planned, ex, .. } = &mut *st;
        let tf = planned.as_mut().and_then(|p| p.tfhe.as_mut()).ok_or_else(|| PyRuntimeError::new_err("Session has no TFHE service (tfhe=)"))?;
        nogil(py, || tf.lut(&ex.compute, name, &values))
    }
    /// Register k TFHE LUTs interleaved under `name` (many-LUT, pc-py tfhe.rs `lut_multi`): `values[j]` on the grid of
    /// n_br nu / k points. Finishes of part (0, k) run the switch, the next one reads output 1.
    fn tfhe_lut_multi(&self, py: Python<'_>, name: &str, values: Vec<Vec<f64>>) -> PyResult<()> {
        let mut st = self.dev.st.borrow_mut();
        let State { planned, ex, .. } = &mut *st;
        let tf = planned.as_mut().and_then(|p| p.tfhe.as_mut()).ok_or_else(|| PyRuntimeError::new_err("Session has no TFHE service (tfhe=)"))?;
        nogil(py, || tf.lut_multi(&ex.compute, name, &values))
    }
    /// Register TFHE native program `name` (JSON: pc-py tfhe.rs `TfheRt::prog`; needs PC_TFHE_NATIVE=bufs,rows).
    fn tfhe_prog(&self, py: Python<'_>, name: &str, json: &str) -> PyResult<()> {
        let mut st = self.dev.st.borrow_mut();
        let State { planned, ex, .. } = &mut *st;
        let tf = planned.as_mut().and_then(|p| p.tfhe.as_mut()).ok_or_else(|| PyRuntimeError::new_err("Session has no TFHE service (tfhe=)"))?;
        nogil(py, || tf.prog(&ex.compute, name, json))
    }
    /// Register TFHE sign LUT `name`: `lo` for m < 0, `hi` for m >= 0, inputs m in (-2, 2) (pc-py tfhe.rs `lut_sign`).
    fn tfhe_lut_sign(&self, py: Python<'_>, name: &str, lo: f64, hi: f64) -> PyResult<()> {
        let mut st = self.dev.st.borrow_mut();
        let State { planned, ex, .. } = &mut *st;
        let tf = planned.as_mut().and_then(|p| p.tfhe.as_mut()).ok_or_else(|| PyRuntimeError::new_err("Session has no TFHE service (tfhe=)"))?;
        nogil(py, || tf.lut_sign(&ex.compute, name, lo, hi))
    }
    /// Register TFHE slot set `name`: the slots (< N/2, a real payload) the LUTs run on and `copies`, slot offsets
    /// every output is also written at (one bootstrap per value). Synchronous.
    #[pyo3(signature = (name, slots, copies=Vec::new()))]
    fn tfhe_slots(&self, py: Python<'_>, name: &str, slots: Vec<usize>, copies: Vec<usize>) -> PyResult<()> {
        let mut st = self.dev.st.borrow_mut();
        let State { planned, ex, .. } = &mut *st;
        let tf = planned.as_mut().and_then(|p| p.tfhe.as_mut()).ok_or_else(|| PyRuntimeError::new_err("Session has no TFHE service (tfhe=)"))?;
        nogil(py, || tf.slots(&ex.compute, name, &slots, &copies))
    }
    fn tfhe_stats(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        let st = self.dev.st.borrow();
        let tf = st.planned.as_ref().and_then(|p| p.tfhe.as_ref()).ok_or_else(|| PyRuntimeError::new_err("Session has no TFHE service (tfhe=)"))?;
        let d = pyo3::types::PyDict::new(py);
        d.set_item("calls", tf.calls)?;
        d.set_item("values", tf.values)?;
        d.set_item("keygen_s", tf.keygen_s)?;
        let (luts, sets) = tf.names();
        d.set_item("luts", luts)?;
        d.set_item("slot_sets", sets)?;
        d.set_item("per_pass", tf.sw.max())?;
        d.set_item("out_cf", tf.params.out_cf)?;
        d.set_item("cf", crate::tfhe::CF)?;
        Ok(d.unbind())
    }
    /// PCMM service counters: {calls, batch (group size, per-drop batching), groups, outputs, keygen_s, linears,
    /// missing (declared, not uploaded), pooled (weight buffers per program)}.
    fn pcmm_stats(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        let st = self.dev.st.borrow();
        let pc = st.planned.as_ref().and_then(|p| p.pcmm.as_ref()).ok_or_else(|| PyRuntimeError::new_err("Session has no PCMM service (pcmm=)"))?;
        let d = pyo3::types::PyDict::new(py);
        d.set_item("calls", pc.calls)?;
        d.set_item("batch", (pc.batch, pc.batch_drops))?;
        d.set_item("groups", pc.groups)?;
        d.set_item("outputs", pc.outputs)?;
        d.set_item("keygen_s", pc.keygen_s)?;
        d.set_item("linears", pc.lins.len())?;
        d.set_item("missing", pc.missing())?;
        d.set_item("pooled", pc.pooled)?;
        Ok(d.unbind())
    }

    /// Upload streamed linear `name`'s float32 coefficient rows (`[rows][N]`, C-contiguous, the rows declared in
    /// `Session(streams=...)`) into pinned host memory: the weight frames are filled from there.
    fn stream_weights(&self, py: Python<'_>, name: &str, rows: Bound<'_, PyAny>) -> PyResult<()> {
        let buf = pyo3::buffer::PyBuffer::<f32>::get(&rows)?;
        let mut st = self.dev.st.borrow_mut();
        let pl = st.planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        let want = pl.streams.rows.get(name).copied().ok_or_else(|| PyValueError::new_err(format!("stream_weights: {name} not declared in Session(streams=...)")))?;
        if pl.streams.pinned.contains_key(name) {
            return Err(PyValueError::new_err(format!("stream_weights: {name} is already registered")));
        }
        let n = self.dev.n();
        if buf.item_count() != want * n || !buf.is_c_contiguous() {
            return Err(PyValueError::new_err(format!("stream_weights {name}: {} floats (C-contiguous {}), declared {want} rows of {n}", buf.item_count(), buf.is_c_contiguous())));
        }
        let mut pin = pc_cuda::PinnedBuf::<f32>::new(&self.dev.device, want * n).map_err(|x| gerr(x.into()))?;
        buf.copy_to_slice(py, pin.as_mut_slice())?;
        pl.streams.pinned.insert(name.to_string(), pin);
        Ok(())
    }

    /// The run order of the streaming blocks (bound programs; a block of any program class stands for every class's
    /// block with the same linears): block i's rows are staged while block i - 1 runs, cyclically; position i uses
    /// weight frame i % stream_frames.
    fn stream_order(&self, programs: Vec<PyRef<'_, crate::program::PyProgram>>) -> PyResult<()> {
        let idx = programs.iter().map(|p| p.bound_index()).collect::<PyResult<Vec<_>>>()?;
        let mut st = self.dev.st.borrow_mut();
        let pl = st.planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        let order = idx.iter().map(|&i| pl.stream_tag.get(i).copied().flatten().ok_or_else(|| PyValueError::new_err(format!("stream_order: bound block {i} streams no weights")))).collect::<PyResult<Vec<_>>>()?;
        let f = pl.spec.stream_frames;
        if order.len() > 1 && (order.len() - 1) % f == 0 {
            return Err(crate::ConfigError::new_err(format!("stream_order of {} blocks with {f} frames: the last and the first block share a frame (pick stream_frames dividing {})", order.len(), order.len())));
        }
        pl.stream_order = order;
        Ok(())
    }

    /// Streamed-weight counters: {stages, reuses, bytes (host -> device), cold, frames, frame_rows, pinned_bytes,
    /// overflows (clamped coefficients: nonzero = a wrong result)}.
    fn stream_stats(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        let st = self.dev.st.borrow();
        let pl = st.planned.as_ref().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        let d = pyo3::types::PyDict::new(py);
        if let Some(r) = pl.ring.as_ref() {
            d.set_item("stages", r.stats.stages)?;
            d.set_item("reuses", r.stats.reuses)?;
            d.set_item("bytes", r.stats.bytes)?;
            d.set_item("cold", r.stats.cold)?;
            d.set_item("frames", r.cfg.frames)?;
            d.set_item("frame_rows", r.cfg.frame_rows)?;
        } else if let Some(h) = pl.coeff.as_ref().and_then(|c| c.held.as_ref()) {
            // PC_STREAM_HELD: the rows uploaded (once each) to this device
            for k in ["stages", "reuses", "cold", "frames", "frame_rows"] {
                d.set_item(k, 0)?;
            }
            d.set_item("bytes", h.uploads() * self.dev.ctx.lay.n * 4)?;
            if let Some(st) = pl.coeff.as_ref().filter(|c| c.elastic()).and_then(|c| c.store.as_ref()) {
                // PC_COEFF_MANY_STORE_ELASTIC: rows whose floats are held, rows stored expanded, their bytes
                let (rows, bytes) = st.stats();
                d.set_item("held_rows", h.held())?;
                d.set_item("stored_rows", rows)?;
                d.set_item("stored_bytes", bytes)?;
            }
        }
        d.set_item("pinned_bytes", pl.streams.pinned.values().map(|b| b.len() * 4).sum::<usize>())?;
        if let Some(c) = pl.coeff.as_ref() {
            d.set_item("overflows", nogil(py, || c.overflows(&st.ex.compute)).map_err(gerr)?)?;
            if let Some((rows, reused, b, cap, hits, misses)) = c.ntt_stats() {
                d.set_item("ntt_rows", rows)?;
                d.set_item("ntt_reused_rows", reused)?;
                d.set_item("ntt_packed", c.ntt_packed().unwrap_or(false))?;
                d.set_item("ntt_bytes", b)?;
                d.set_item("ntt_capacity", cap)?;
                d.set_item("ntt_launches", hits)?;
                d.set_item("ntt_other_launches", misses)?;
            }
        }
        Ok(d.unbind())
    }

    /// Register `name`'s result key: the master -> user switching key (`Role::EncDenseToSparse` made with the user's
    /// secret in the sparse place) of the key bundle at `bundle`, into a free `userKeys` slot.
    fn add_user(&self, name: &str, bundle: std::path::PathBuf) -> PyResult<()> {
        use pc_client::{Entry, Role as R};
        let d = &*self.dev;
        let mut rd = pc_client::BundleReader::open(&bundle).map_err(cerr)?;
        let h = rd.header.clone();
        if h.params_hash != pc_client::spec::params_hash(&d.ctx.chain) {
            return Err(PyValueError::new_err(format!("user key bundle for params {}, this session runs {}", h.params_hash, pc_client::spec::params_hash(&d.ctx.chain))));
        }
        let (i, key, seed) = h
            .entries
            .iter()
            .enumerate()
            .find_map(|(i, x)| match x {
                Entry::Ksk { key, seed, .. } if key.role == R::EncDenseToSparse => Some((i, *key, *seed)),
                _ => None,
            })
            .ok_or_else(|| PyValueError::new_err("user key bundle without a master -> user (enc_dense_to_sparse) key"))?;
        let words = rd.read(i).map_err(cerr)?;
        let mut st = self.dev.st.borrow_mut();
        let State { users, ex, .. } = &mut *st;
        let u = users.as_mut().ok_or_else(|| PyValueError::new_err("Session without user key slots (size={\"userKeys\": n})"))?;
        if u.names.contains_key(name) {
            return Err(PyValueError::new_err(format!("user {name:?} is registered: remove_user first")));
        }
        let slot = *u.free.last().ok_or_else(|| PyValueError::new_err("every user key slot is taken"))?;
        let k = &mut u.slots[slot];
        if shape_req(&k.shape) != key.shape {
            return Err(PyValueError::new_err(format!("user key of shape {:?}, the slots hold {:?}", key.shape, k.shape)));
        }
        pc_gpu::keys::import_packed(k, &ex.compute, &d.ctx.chain, pc_core::keys::KskSeed(seed), h.bits, h.row_words, &words).map_err(gerr)?;
        u.free.pop();
        u.names.insert(name.to_string(), slot);
        Ok(())
    }

    /// Revoke `name`: its slot is freed (the next `add_user` overwrites the key).
    fn remove_user(&self, name: &str) -> PyResult<()> {
        let mut st = self.dev.st.borrow_mut();
        let u = st.users.as_mut().ok_or_else(|| PyValueError::new_err("Session without user key slots"))?;
        let slot = u.names.remove(name).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(format!("no user {name:?}")))?;
        u.free.push(slot);
        Ok(())
    }

    /// Register pack key `name` (`Client.pack_keygen`: this session's current secret -> that client's pack secret, c1
    /// in the subring) from the bundle at `bundle` into a free `packKeys` slot; `export_ct_many(..., pack=name)`
    /// exports through it. The key's uniform half is drawn from the bundle's seed here.
    fn add_pack_key(&self, py: Python<'_>, name: &str, bundle: std::path::PathBuf) -> PyResult<()> {
        use pc_client::Entry;
        let d = &*self.dev;
        let mut rd = pc_client::BundleReader::open(&bundle).map_err(cerr)?;
        let h = rd.header.clone();
        if h.params_hash != pc_client::spec::params_hash(&d.ctx.chain) {
            return Err(PyValueError::new_err(format!("pack key bundle for params {}, this session runs {}", h.params_hash, pc_client::spec::params_hash(&d.ctx.chain))));
        }
        let (i, sub, rows, seed) = h
            .entries
            .iter()
            .enumerate()
            .find_map(|(i, x)| match x {
                Entry::PackKsk { sub, rows, seed, .. } => Some((i, *sub, *rows, *seed)),
                _ => None,
            })
            .ok_or_else(|| PyValueError::new_err("bundle without a pack key"))?;
        let mut st = self.dev.st.borrow_mut();
        let State { packs, ex, .. } = &mut *st;
        let u = packs.as_mut().ok_or_else(|| PyValueError::new_err("Session without pack key slots (size={\"packKeys\": n})"))?;
        if u.names.contains_key(name) {
            return Err(PyValueError::new_err(format!("pack key {name:?} is registered: remove_pack_key first")));
        }
        let slot = *u.free.last().ok_or_else(|| PyValueError::new_err("every pack key slot is taken"))?;
        if sub != u.plan.sub || rows != u.plan.ids.len() || pc_client::client::pack_row_ids(&d.ctx.chain) != u.plan.ids {
            return Err(PyValueError::new_err(format!("pack key of stride {sub} over {rows} rows, the slots hold stride {} over {}", u.plan.sub, u.plan.ids.len())));
        }
        let (b, a) = nogil(py, || -> pc_client::Result<_> { Ok((rd.read(i)?, pc_client::client::pack_a_eval(&d.ctx.chain, sub, &seed)?)) }).map_err(cerr)?;
        u.slots[slot].load(&ex.compute, &b, &a).map_err(gerr)?;
        ex.compute.sync().map_err(|x| gerr(x.into()))?;
        u.free.pop();
        u.names.insert(name.to_string(), slot);
        Ok(())
    }

    /// Revoke pack key `name`: its slot is freed.
    fn remove_pack_key(&self, name: &str) -> PyResult<()> {
        let mut st = self.dev.st.borrow_mut();
        let u = st.packs.as_mut().ok_or_else(|| PyValueError::new_err("Session without pack key slots"))?;
        let slot = u.names.remove(name).ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(format!("no pack key {name:?}")))?;
        u.free.push(slot);
        Ok(())
    }

    /// Registered users.
    fn users(&self) -> Vec<String> {
        self.dev.st.borrow().users.as_ref().map(|u| u.names.keys().cloned().collect()).unwrap_or_default()
    }

    /// Write `ct` into pinned KV unit `u` (setup: a cache state the programs read, e.g. the BOS prefix): device page,
    /// then the copy-out (asynchronous on the lanes).
    fn kv_put(&self, u: usize, ct: PyRef<'_, crate::fhe::PyCt>) -> PyResult<()> {
        ct.check_full()?;
        use pc_program::kv::KvStore;
        let mut st = self.dev.st.borrow_mut();
        let State { planned, ex, .. } = &mut *st;
        let pl = planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        // PC_KV_HOMES: a unit a helper keeps goes into its page there (and here too under PC_REPLICA_CHECK)
        let home = pl.spec.kv_home.get(u).map_or(0, |h| h.0);
        if home > 0 {
            let d = home as usize;
            let r = crate::remote::helper(&mut pl.remote, &mut pl.helpers, d).ok_or_else(|| PyRuntimeError::new_err(format!("kv_put: unit {u} is kept on helper {d}, which the session does not have")))?;
            ex.compute.sync().map_err(|x| PyRuntimeError::new_err(x.to_string()))?;
            r.kv_put(u, ct.ct_ref(), &self.dev.device)?;
            if !pc_program::replay::replica_check() {
                return Ok(());
            }
        }
        let kv = pl.kv.as_mut().ok_or_else(|| PyRuntimeError::new_err("Session has no pinned KV (kv=)"))?;
        let r = (|| -> pc_program::Result<()> {
            kv.join(ex, u)?;
            let page = kv.page(u)?;
            pc_program::replay::copy_ct(&self.dev.ctx, &ex.compute, page, ct.ct_ref())?;
            kv.store(ex, u)?;
            kv.finalize(ex, u)
        })();
        r.map_err(crate::program::perr)
    }


    /// The host secret is dropped (after the keys made from it on the host, PCMM / CCMM, exist).
    fn drop_secret(&self) {
        self.dev.st.borrow_mut().sk = None;
    }

    /// Whether the session still holds the host secret.
    #[getter]
    fn has_secret(&self) -> bool {
        self.dev.st.borrow().sk.is_some()
    }

    /// Checks: (keys, max |e|) of the switch relation of every key of the set (or the first `limit`), each key
    /// downloaded and checked on the host against the host secret (`keys::hostref`). Needs the host secret.
    #[pyo3(signature = (limit=None))]
    fn debug_key_relation(&self, py: Python<'_>, limit: Option<usize>) -> PyResult<(usize, i64)> {
        use pc_gpu::keys::hostref::HostChain;
        let d = &*self.dev;
        let st = d.st.borrow();
        let sk = st.sk.as_ref().ok_or_else(|| PyRuntimeError::new_err("debug_key_relation: the session holds no host secret"))?;
        let chain = &d.ctx.chain;
        let n = chain.n;
        nogil(py, || -> pc_gpu::Result<(usize, i64)> {
            let hc = HostChain::new(chain);
            let ids: Vec<usize> = (0..chain.primes().len()).collect();
            let s = hc.eval_rows(&sk.s.iter().map(|&x| x as i64).collect::<Vec<_>>(), &ids);
            let sp = hc.eval_rows(&sk.s_sparse.iter().map(|&x| x as i64).collect::<Vec<_>>(), &ids);
            let (mut cnt, mut mx) = (0usize, 0i64);
            for k in st.keys.iter().take(limit.unwrap_or(usize::MAX)) {
                let (b, a) = k.download_dense(&st.ex.compute, chain)?;
                let (s_new, s_old, sq) = match k.role {
                    KeyRole::Relin => (s.clone(), &s, true),
                    KeyRole::Rot { .. } | KeyRole::Conj | KeyRole::SparseRot { .. } => {
                        let g = k.role.galois(n).ok_or_else(|| pc_gpu::Error::Shape { what: "debug_key_relation", msg: "no Galois element".into() })?;
                        let gi = pc_core::galois::galois_inverse(g, n)?;
                        let old = if matches!(k.role, KeyRole::SparseRot { .. }) { &sp } else { &s };
                        (s.iter().map(|r| pc_core::galois::apply_eval(r, gi)).collect::<std::result::Result<Vec<_>, _>>()?, old, false)
                    }
                    KeyRole::EncDenseToSparse => (sp.clone(), &s, false),
                    KeyRole::EncSparseToDense => (s.clone(), &sp, false),
                };
                let (e, _) = hc.relation_max_err_shift(&k.shape, &b, &a, &s_new, s_old, sq, pc_gpu::keygen::err_shift(chain, k.role, &k.shape));
                mx = mx.max(e);
                cnt += 1;
            }
            Ok((cnt, mx))
        })
        .map_err(gerr)
    }

    /// Planned runtime: replay the blocks from their CUDA graphs (`on`, the session's `exec.use_graphs`) or issue
    /// every block eager, the captured graphs kept for the next `set_graphs(True)` (graph-vs-eager checks on one
    /// set of ciphertexts). A session built without graphs cannot turn them on.
    fn set_graphs(&self, on: bool) -> PyResult<()> {
        let mut st = self.dev.st.borrow_mut();
        let pl = st.planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        if on && !pl.spec.use_graphs {
            return Err(PyValueError::new_err("set_graphs(True): the session was built without CUDA graphs (exec.use_graphs)"));
        }
        pl.replayer.cfg.use_graphs = on;
        Ok(())
    }

    /// Planned-runtime counters: runs, host us issuing them, cudaGraphLaunch us, replayer captures / replays /
    /// eager runs, capture ms, StC-first cache evictions.
    fn planned_stats(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        let st = self.dev.st.borrow();
        let pl = st.planned.as_ref().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        let d = pyo3::types::PyDict::new(py);
        d.set_item("runs", pl.stats.runs)?;
        d.set_item("host_us", pl.stats.host_us)?;
        d.set_item("launch_us", pl.stats.launch_us)?;
        d.set_item("captures", pl.replayer.stats.captures)?;
        d.set_item("replays", pl.replayer.stats.replays)?;
        d.set_item("eager", pl.replayer.stats.eager)?;
        d.set_item("capture_ms", pl.replayer.stats.capture_ms)?;
        d.set_item("invalidations", pl.replayer.stats.invalidations)?;
        d.set_item("pairs", (pl.replayer.stats.pairs, pl.replayer.stats.pairs_split))?;
        d.set_item("fused", pl.replayer.stats.fused)?;
        d.set_item("graph_oom", pl.replayer.stats.graph_oom)?;
        d.set_item("stc_evictions", pl.locks().iter().map(|l| l.evictions()).sum::<u64>())?;
        let stc = pl.dense.as_ref().and_then(|r| r.last.as_ref());
        d.set_item("stc_misses", stc.map_or(0, |c| c.stats().misses))?;
        d.set_item("stc_slots", stc.map_or(0, |c| c.slots()))?;
        d.set_item("stc_keys_seen", stc.map_or(0, |c| c.stats().keys))?;
        // per stc_high shape: (out level, skip mask, entries, hits, misses, evictions, distinct keys asked for)
        let high = pl.dense.as_ref().and_then(|r| r.high.as_ref());
        d.set_item("stc_high", high.map_or(vec![], |h| h.caches.iter().map(|(sh, c)| {
            let st = c.stats();
            (sh.out_level, sh.skip_mask, c.slots(), st.hits, st.misses, st.evictions, st.keys)
        }).collect::<Vec<_>>()))?;
        d.set_item("stc_keys", stc.map_or(vec![], |c| c.keys().into_iter().map(|k| k.0.to_vec()).collect::<Vec<_>>()))?;
        d.set_item("bound", pl.bounds.len())?;
        d.set_item("group_bytes", pl.group_bytes)?;
        d.set_item("rotacc_grouped", pc_gpu::rotate::acc_grouped())?;
        d.set_item("slab", pl.slab.slots.len().max(pl.bounds.iter().map(|b| b.n_slots).max().unwrap_or(0)))?;
        Ok(d.unbind())
    }

    /// Freeze the arena (a later device allocation panics) and enable the op surface. Returns the session.
    fn complete_setup(slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.dev.arena().freeze();
        if let Some(p) = slf.dev.st.borrow().planned.as_ref() {
            p.remote.iter().chain(&p.helpers).for_each(|r| r.freeze());
        }
        slf.dev.frozen.set(true);
        slf
    }

    /// The eager op surface (`_pc.Fhe`; also the `inf` the impl layer takes).
    #[getter]
    fn fhe(&mut self, py: Python<'_>) -> PyResult<Py<crate::fhe::PyFhe>> {
        self.dev.check_frozen()?;
        if let Some(f) = &self.fhe {
            return Ok(f.clone_ref(py));
        }
        let f = Py::new(py, crate::fhe::PyFhe::new(self.dev.clone()))?;
        self.fhe = Some(f.clone_ref(py));
        Ok(f)
    }

    /// `inf` (the impl layer's name for the session surface) = `fhe`.
    #[getter]
    fn inf(&mut self, py: Python<'_>) -> PyResult<Py<crate::fhe::PyFhe>> {
        self.fhe(py)
    }

    /// MemPlan parts (MB) as sized at setup.
    #[getter]
    fn mem_report(&self) -> String {
        self.dev.mem_report.clone()
    }
    /// (arena bytes used, capacity).
    fn arena_usage(&self) -> (usize, usize) {
        (self.dev.arena().used_bytes(), self.dev.arena().capacity())
    }
    /// Seconds: (whole setup, device keygen).
    fn setup_seconds(&self) -> (f64, f64) {
        (self.dev.setup_s, self.dev.keygen_s)
    }
    /// Number of device keys.
    fn n_keys(&self) -> usize {
        self.dev.st.borrow().keys.len()
    }
    /// Free ciphertext pool slots.
    fn pool_free(&self) -> usize {
        self.dev.pool.free(1).unwrap_or(0)
    }
    /// Wait for the device (the session stays usable).
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        let st = self.dev.st.borrow();
        nogil(py, || st.ex.compute.sync()).map_err(|x| gerr(x.into()))
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyKeySource>()?;
    m.add_class::<PySession>()?;
    Ok(())
}
