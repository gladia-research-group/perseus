//! `Program`: one block compiled against its plan. SSA over `VarId`s, every op carrying the operand preludes the
//! Shadow decided (so the executor does no level bookkeeping), every var its `CtMeta` and its arena slot.
//!
//! On-disk cache: `Program::save` writes JSON (`block_<b>[_<variant>].program.json` next to the plan); JSON because
//! the workspace has serde_json and no binary codec, and a block program is ~1-2 MB. `Program::load` reads it back
//! and `cfg_stamp` lets a caller refuse a cache compiled under another Config.
use crate::error::{json, Error, Result};
use pc_shadow::route::Landing;
use pc_shadow::{CtMeta, Prelude, Route};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

pub type VarId = u32;
pub type PtId = u32;
pub type SiteId = u32;

/// Where an op came from (op accounting and diagnostics).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Origin {
    /// Graph node (index in the planner's order, auto_bootstraps erased).
    Node(u32),
    /// Graph nodes merged into one op (an external finish with several outputs).
    Nodes(Vec<u32>),
    /// A placement (`bootstrap_after_node`) on this var.
    Placement(String),
    /// A plan `rescale_after` anchor on this var.
    Realize(String),
}

/// A scalar operand. v1 graphs print `const(c)` with 6 significant digits: `exact` is false there, and the replay
/// must bind the value from the driver (v2 `args.scalar` is exact).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Scalar {
    pub value: f64,
    pub exact: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Kind {
    Add,
    Sub,
    /// ct + pt (`pt_refs[id]`).
    AddPt(PtId),
    /// ct * pt.
    MultPt(PtId),
    /// ct + c (sub of a constant is `AddConst(-c)`).
    AddConst(Scalar),
    MultConst(Scalar),
    /// ct * ct, relinearized.
    Mult,
    Square,
    /// `rescale([2] a * b)` (`square`: a^2), the relinearization's ModDown fused with the rescale (`compile::rr`:
    /// a product, its doubling add, its rescale).
    /// `fused`: the product's, the doubling's and the pre-rescale constant's vars, never materialized (as CoeffSum's).
    MultRescale {
        square: bool,
        dbl: bool,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        fused: Vec<VarId>,
    },
    Negate,
    Rotate(i64),
    /// a + sum rot(a, k) over the steps (one hoisted radix group).
    RotateSum(Vec<i64>),
    Conjugate,
    MultI,
    /// Pay the pending rescale (plan anchor or landing realize).
    Rescale,
    /// Drop limbs to this level (`level_reduce`).
    DropTo(u32),
    /// The value at this level on the level's own scale (`Shadow::level_to`; `compile::sink`).
    LevelTo(u32),
    /// The first input at the level, degree and scale the second has after this many products by a scalar
    /// (`Shadow::level_like`; `compile::rsgroup`).
    LevelLike(u32),
    /// A refresh: `bts_sites[site]`.
    Bootstrap(SiteId),
    /// A refresh made outside the recorded ops (PCMM/CCMM finish): `ins` -> `outs`, each landing at `landing`.
    /// `desc` = the PCMM site (`b<block>.<site>`, from pcmm_calib.json / v2 `args.desc`); None = not known.
    /// `outs`: every output's own landing when they differ (empty = all at `landing`).
    Finish {
        landing: Landing,
        desc: Option<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        outs: Vec<Landing>,
    },
    /// K sibling ops with identical (kind, metas, route, const shape), mutually independent: one launch.
    Batched(Vec<Op>),
    /// `sum_i ins[i] * pt_refs[pts[i]]` over streamed weight rows (`PtForm::CoeffStream`): a streamed linear's
    /// baby-step inner sum, the loop of `MultPt` + `Add` the graph records fused into one op (perseus
    /// `mult_coeff_sum`). `fused`: the loop's intermediate vars (products, partial sums), never materialized; the
    /// check gives them their lowered metadata so the plan's pins on those names still bind.
    CoeffSum {
        pts: Vec<PtId>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        fused: Vec<VarId>,
    },
    /// `sum_j ins[2j] * ins[2j + 1]` relinearized once (`compile::msum`: a chain of single-use relinearized products
    /// added up, each with its own operand preludes; pc-gpu `Ops::mult_sum`). `fused`: the products' and partial sums'
    /// vars, never materialized (their lowered metadata stays for the check).
    MultSum {
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        fused: Vec<VarId>,
    },
}

impl Kind {
    pub fn name(&self) -> &'static str {
        match self {
            Kind::Add => "add",
            Kind::Sub => "sub",
            Kind::AddPt(_) => "add_pt",
            Kind::MultPt(_) => "mult_pt",
            Kind::AddConst(_) => "add_const",
            Kind::MultConst(_) => "mult_const",
            Kind::Mult => "mult",
            Kind::Square => "square",
            Kind::MultRescale { .. } => "mult_rescale",
            Kind::Negate => "negate",
            Kind::Rotate(_) => "rotate",
            Kind::RotateSum(_) => "rotate_sum",
            Kind::Conjugate => "conjugate",
            Kind::MultI => "mult_i",
            Kind::Rescale => "rescale",
            Kind::DropTo(_) => "drop_to",
            Kind::LevelTo(_) => "level_to",
            Kind::LevelLike(_) => "level_like",
            Kind::Bootstrap(_) => "bootstrap",
            Kind::Finish { .. } => "finish",
            Kind::Batched(_) => "batched",
            Kind::CoeffSum { .. } => "coeff_sum",
            Kind::MultSum { .. } => "mult_sum",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Op {
    pub kind: Kind,
    /// Cipher operands (empty for `Batched`: the members carry theirs).
    pub ins: Vec<VarId>,
    pub outs: Vec<VarId>,
    /// What to do to the operands first (the Shadow recipe: `Operand::A` in place on `ins[0]`, `Operand::B` on a
    /// copy of `ins[1]` / the plaintext).
    pub pre: Vec<Prelude>,
    pub origin: Origin,
    /// The output may take `ins[0]`'s slot (the input dies here; alloc decided).
    #[serde(default)]
    pub inplace: bool,
}

impl Op {
    /// The ops this launch runs (itself, or a batch's members).
    pub fn members(&self) -> &[Op] {
        match &self.kind {
            Kind::Batched(m) => m,
            _ => std::slice::from_ref(self),
        }
    }
    pub fn all_ins(&self) -> Vec<VarId> {
        self.members().iter().flat_map(|m| m.ins.iter().copied()).collect()
    }
    pub fn all_outs(&self) -> Vec<VarId> {
        self.members().iter().flat_map(|m| m.outs.iter().copied()).collect()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Var {
    /// The graph name (`v_N`, `anon_k`, `sc_...`), or `<name>~pre` / `~raw` for the states before a planned
    /// refresh / realize (the graph name always holds the var's final, plan-checked state).
    pub name: String,
    pub meta: CtMeta,
    /// Arena slot (alloc); None until assigned.
    pub slot: Option<u32>,
}

/// How a plaintext operand is produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PtForm {
    /// Encoded at its use, like the ciphertext it meets (the Python impl's `encode_like`: effective level, deg 1);
    /// the driver supplies the values by name.
    AtUse,
    /// A named slot plaintext encoded once at a fixed level (`impl.<key>@<lvl>d<deg>`, v2 `pt.kind = slot`).
    Slot,
    /// The runtime's encode cache (masks, v2 `pt.kind = cached`).
    Cached,
    /// A streamed weight row (v2 `pt.kind = stream`, name `<linear>#<row>`): float32 coefficient rows on the host,
    /// expanded on the device inside a `Kind::CoeffSum`, at the ciphertext's level (like `AtUse`).
    CoeffStream,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PtRef {
    pub name: String,
    /// Encoding level and degree (resolved by the check for `AtUse`).
    pub level: u32,
    pub deg: u8,
    pub form: PtForm,
    /// The level the capture encoded it at (v1 `input_levels`), for diagnostics.
    pub captured_level: Option<u32>,
}

/// Who decided a refresh.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SiteKind {
    /// `bootstrap_after_node` placement.
    Placement,
    /// A plan-bound (or threshold) hint that fires.
    Hint,
    /// A captured `deliberate_bootstrap` the code itself asked for (route inferred from its captured landing).
    Deliberate,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BtsSite {
    /// The var the plan keys the site by (placement target / hint output / deliberate output).
    pub var: String,
    pub kind: SiteKind,
    pub route: Route,
    /// Input state, raw landing (before any realize), and whether the plan realizes it.
    pub input: CtMeta,
    pub landing: Landing,
    pub realize: bool,
    pub prescale: Option<f64>,
    pub offset: Option<f64>,
}

/// Arena layout: slot sizes in bytes (slot i at `offsets[i]`), total = `bytes`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Mem {
    pub slot_bytes: Vec<u64>,
    pub offsets: Vec<u64>,
    /// Arena size (sum of the slots).
    pub bytes: u64,
    /// Largest simultaneously-live ciphertext bytes (the lower bound any assignment needs).
    pub live_peak: u64,
    pub bytes_per_limb: u64,
    /// Every slot at the largest var size (chosen when that arena is smaller than best fit's).
    #[serde(default)]
    pub uniform: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct KindCount {
    pub kind: String,
    pub ops: usize,
    pub launches: usize,
}

/// What K-batching achieved.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BatchReport {
    pub k_max: u32,
    pub ops: usize,
    pub launches: usize,
    pub bootstraps: usize,
    pub bootstrap_launches: usize,
    /// Batch size -> number of batches (bootstraps).
    pub bootstrap_hist: std::collections::BTreeMap<usize, usize>,
    pub per_kind: Vec<KindCount>,
    /// The refresh pairing the batching ran with (config `bts.pair`; bind forms pair units only when it is set), and
    /// the pairs formed (`Kind::Batched` of two refreshes `Pairing::takes`: one complex refresh at replay).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pair: Option<Pairing>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub pairs: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// Refresh pairing (config `bts.pair`): two sibling refreshes of real payloads, x and y, run as one complex refresh of
/// x + i y (pc-gpu `BtsRoute::run_pair`). `entry`: the deepest effective input level that runs StC-first (pc-shadow
/// `BtsConfig::stc_first_entry`; deeper inputs take the shipped order, which has no pair form); `unit`: the chain's
/// level unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Pairing {
    pub entry: u32,
    pub unit: u32,
    /// The largest member CF (`PAIR_CF_MAX`, or `PAIR_CF_MAX_LEAN` on a lean chain) and the CF of a route without one.
    pub cf_max: u32,
    pub cf_default: u32,
    /// Launches ahead a refresh's mate is looked for (config `bts.pair_window`; 0 = `compile::batch`'s default), the
    /// ops its chain may bring forward scaling with it.
    #[serde(default)]
    pub window: u32,
    /// Config `bts.pair_loose`: refreshes left unpaired pair across input levels and raise drops too (pc-gpu
    /// `StcFirstRoute::pair` aligns the shallower input's scale to the deeper's and lands the member of the deeper drop
    /// where its single would).
    #[serde(default)]
    pub loose: bool,
}

/// The largest correction factor of a pair member (the pair's 1/2 comes out of a member's pre-scale 2^(19 - CF)):
/// pc-gpu's StC-first reference CF less one (the planned session checks the two agree).
pub const PAIR_CF_MAX: u32 = 19;
/// The same on a lean chain, whose StC-first reference CF is pc-gpu's `stc_first::THIN_CF_REF` (13).
pub const PAIR_CF_MAX_LEAN: u32 = 12;

impl Pairing {
    /// Whether a refresh on `r` of an input at `m` takes part in pairs: real payload, dense, StC-first with an input
    /// that enters StC-first, one iteration, a CF of at most `cf_max` (None: the route's default, `cf_default`).
    pub fn takes(&self, r: &Route, m: &CtMeta) -> bool {
        r.real && r.slots == 0 && r.stc_first && r.spru_h == 0 && r.iterations <= 1 && r.cf.unwrap_or(self.cf_default) <= self.cf_max && m.effective_level(self.unit) <= self.entry
    }
}

/// Op accounting against the graph (the identity `tests/shipped_plans.rs` checks).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Accounting {
    pub graph_nodes: usize,
    pub erased_autos: usize,
    pub placements: usize,
    /// Nodes lowered to no op: unfired hints, level_hints, no-op level_reduces (their output aliases the input).
    pub elided: usize,
    /// Extra nodes folded into a multi-output finish.
    pub merged: usize,
    /// Ops folded into a `CoeffSum` (all but one per sum).
    #[serde(default)]
    pub fused: usize,
    /// Placements consumed by a fired hint on the same var (the C++ refreshes once).
    pub placements_on_hints: usize,
    pub rescales: usize,
    /// Ops before batching.
    pub ops: usize,
    pub bootstraps: usize,
    pub hint_bootstraps: usize,
    pub deliberate_bootstraps: usize,
    pub finishes: usize,
}

impl Accounting {
    /// graph - autos + placements == ops + elided + merged + fused + placements_on_hints - rescales.
    pub fn balanced(&self) -> bool {
        let lhs = self.graph_nodes as i64 - self.erased_autos as i64 + self.placements as i64;
        let rhs = (self.ops + self.elided + self.merged + self.fused + self.placements_on_hints) as i64 - self.rescales as i64;
        lhs == rhs
    }
}

/// Check outcome (all errors are also a compile error unless the caller asked to keep going).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CheckReport {
    pub pinned: usize,
    pub level_exact: usize,
    pub level_richer: usize,
    pub errors: Vec<String>,
    /// AtUse plaintexts whose resolved level differs from the captured one.
    pub pt_relevels: usize,
    pub inexact_scalars: usize,
    /// `rescale_after` anchors on deliberate outputs: inert in the C++ and in the planner's sim.
    #[serde(default)]
    pub ignored_anchors: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Program {
    pub block: String,
    pub ops: Vec<Op>,
    pub vars: Vec<Var>,
    /// Block inputs in the driver's order (`anon_*` by first use).
    pub inputs: Vec<VarId>,
    /// The plan's exit var first, then every other var nothing in the block consumes.
    pub outputs: Vec<VarId>,
    /// The final binding of every graph name (aliases included: an unfired hint's output is its input).
    pub names: BTreeMap<String, VarId>,
    /// The plan's `final_named_levels/degs` for the names of this block.
    pub pins: BTreeMap<String, (u32, u8)>,
    pub pt_refs: Vec<PtRef>,
    pub bts_sites: Vec<BtsSite>,
    pub mem: Mem,
    /// `Config::load_bearing()` + the PlanConfig, JSON.
    pub cfg_stamp: String,
    pub batch_report: BatchReport,
    pub accounting: Accounting,
    pub check: CheckReport,
    /// PC_SCHED2 (`compile::two`): per var, the device the two-device schedule put its op on (1 = the remote
    /// device's replica lane); empty without the pass.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub var_dev: Vec<u8>,
    /// PC_LANE_ORDER (`compile::lanes`): per var, the lane of its op (1 = side) and the atom it was scheduled in; empty
    /// without the pass.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub var_lane: Vec<u8>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub var_atom: Vec<u32>,
}

/// Ciphertexts a rotation grid reads (pc-gpu `ks::KEY_KMAX`: one inner-product launch serves them all).
pub const GRID_INPUTS: usize = 4;

/// `PC_MULT_CHUNK=1` (default off): a product batch above `GRID_INPUTS` launches in chunks (`batch_chunks`).
pub fn mult_chunk_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("PC_MULT_CHUNK").is_ok_and(|v| v.trim() == "1"))
}

/// `PC_DENSE_BATCH`: whether shipped-order dense refresh batches launch as batches, and the most members a launch
/// takes: `None` unset, `Some(0)` off, `1` (or any other value) up to `GRID_INPUTS`, `2`..`GRID_INPUTS` that many.
pub fn dense_batch() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| parse_dense_batch(std::env::var("PC_DENSE_BATCH").ok().as_deref()))
}

fn parse_dense_batch(v: Option<&str>) -> Option<usize> {
    match v.map(str::trim).filter(|v| !v.is_empty())? {
        "0" => Some(0),
        v => Some(v.parse::<usize>().ok().filter(|k| (2..=GRID_INPUTS).contains(k)).unwrap_or(GRID_INPUTS)),
    }
}

/// The most members of one dense refresh launch (`dense_batch`; `GRID_INPUTS` when unset or off).
pub fn dense_cap() -> usize {
    dense_batch().filter(|&k| k > 1).unwrap_or(GRID_INPUTS)
}

#[cfg(feature = "gpu")]
use crate::replica::batch_whole;
#[cfg(not(feature = "gpu"))]
fn batch_whole() -> bool {
    false
}

/// `PC_DENSE_CF=1` (default off; with `PC_DENSE_BATCH`; on several devices with PC_REPLICA_BATCH, batches placed whole): dense refreshes that differ in their correction
/// factor only batch together, each member keeping its own (`BtsRoute::run_members`). The same words.
pub fn dense_cf() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_DENSE_CF").is_ok_and(|v| v.trim() == "1") && dense_batch().is_some_and(|k| k > 1) && (batch_whole() || !std::env::var("PC_REMOTE_DEVICE").is_ok_and(|v| !v.trim().is_empty())))
}

/// A refresh on the shipped-order dense route (the one `PC_DENSE_BATCH` batches).
pub fn plain_dense(r: &pc_shadow::Route) -> bool {
    r.slots == 0 && !r.stc_first && !r.sparse_b && r.spru_h == 0 && r.iterations <= 1
}

/// The launches a batch of `n` independent products or refreshes binds to, as member ranges: whole up to
/// `GRID_INPUTS`, above it balanced chunks of at most `GRID_INPUTS` where the batch may be cut (`split`), else none
/// (its members issue one by one).
pub fn batch_chunks(n: usize, split: bool) -> Vec<(usize, usize)> {
    batch_chunks_of(n, split, GRID_INPUTS)
}

/// `batch_chunks` with at most `cap` members a launch.
pub fn batch_chunks_of(n: usize, split: bool, cap: usize) -> Vec<(usize, usize)> {
    let chunks = match n {
        0 => 0,
        _ if n <= cap => 1,
        _ if split => n.div_ceil(cap),
        _ => 0,
    };
    (0..chunks).map(|c| (c * n / chunks, (c + 1) * n / chunks)).collect()
}

/// A run of consecutive rotation ops the replay executes as one grid (pc-gpu `rotate::rotate_grid`): ops
/// `ops.0..ops.1`, the ciphertexts they rotate and their distinct steps (both in first-use order).
#[derive(Clone, Debug, PartialEq)]
pub struct GridSpec {
    pub ops: (usize, usize),
    pub ins: Vec<VarId>,
    pub steps: Vec<i64>,
}

/// Rotation ops of the same inputs that share one ModUp (`Program::rotation_chains`): their op indices, the inputs
/// and the distinct steps (first-use order); `held`: the ModUp lives in buffers of the chain's own.
#[derive(Clone, Debug, PartialEq)]
pub struct ChainSpec {
    pub ops: Vec<usize>,
    pub ins: Vec<VarId>,
    pub steps: Vec<i64>,
    pub held: bool,
}

impl Program {
    /// Whether ops `i` and `j` were scheduled apart (`compile::lanes`): no rotation unit spans them.
    fn apart(&self, i: usize, j: usize) -> bool {
        let atom = |k: usize| self.ops.get(k).and_then(|o| o.all_outs().first().copied()).and_then(|v| self.var_atom.get(v as usize));
        atom(i) != atom(j)
    }

    /// The rotation grids: maximal runs of consecutive rotation ops (single or K-batched) reading at most
    /// `GRID_INPUTS` ciphertexts of one level, none produced in the run, every output in a slot of its own that is no
    /// input's (alloc may hand a slot freed inside the run to a later output: the run stops there). A run is a grid
    /// when it rotates some input by two or more steps (a ModUp to share): the hoisted baby steps of a linear, or the
    /// compiler's K-batches of one step over the same few inputs, step after step.
    pub fn rotation_grids(&self) -> Vec<GridSpec> {
        let rot = |op: &Op| op.members().iter().all(|m| matches!(m.kind, Kind::Rotate(k) if k != 0) && m.pre.is_empty() && m.ins.len() == 1 && m.outs.len() == 1);
        let slot = |v: VarId| self.vars[v as usize].slot;
        let mut out = vec![];
        let mut i = 0;
        while i < self.ops.len() {
            if !rot(&self.ops[i]) {
                i += 1;
                continue;
            }
            let (mut ins, mut outs, mut made): (Vec<VarId>, Vec<Option<u32>>, Vec<VarId>) = (vec![], vec![], vec![]);
            let mut j = i;
            while j < self.ops.len() && rot(&self.ops[j]) && !self.apart(i, j) {
                let (mut ins2, mut outs2) = (ins.clone(), outs.clone());
                let mut ok = true;
                for m in self.ops[j].members() {
                    let x = m.ins[0];
                    ok &= !made.contains(&x) && ins2.first().is_none_or(|&f| self.vars[f as usize].meta.level == self.vars[x as usize].meta.level);
                    if !ins2.contains(&x) {
                        ins2.push(x);
                    }
                    outs2.push(slot(m.outs[0]));
                }
                let in_slots: Vec<Option<u32>> = ins2.iter().map(|&x| slot(x)).collect();
                let mut seen = std::collections::BTreeSet::new();
                ok &= ins2.len() <= GRID_INPUTS && outs2.iter().all(|s| s.is_some() && !in_slots.contains(s) && seen.insert(*s));
                if !ok {
                    break;
                }
                made.extend(self.ops[j].all_outs());
                (ins, outs) = (ins2, outs2);
                j += 1;
            }
            if j == i {
                i += 1;
                continue;
            }
            let mut pairs: Vec<(VarId, i64)> = vec![];
            let mut steps: Vec<i64> = vec![];
            for m in self.ops[i..j].iter().flat_map(|o| o.members()) {
                if let Kind::Rotate(k) = m.kind {
                    if !steps.contains(&k) {
                        steps.push(k);
                    }
                    if !pairs.contains(&(m.ins[0], k)) {
                        pairs.push((m.ins[0], k));
                    }
                }
            }
            if ins.iter().any(|&x| pairs.iter().filter(|q| q.0 == x).count() >= 2) {
                out.push(GridSpec { ops: (i, j), ins, steps });
            }
            i = j;
        }
        out
    }

    /// The rotation accumulations (`compile::rotacc`): runs of ops `[rot(t_1), add, rot(t_2), add, ...]` (a rotation
    /// or a conjugation, then the add of its output), each add reading the previous add's output (the first: `acc`)
    /// and the rotation before it, the rotation's output read nowhere else, every operand at one level, degree and
    /// scale. (op range, acc, the t_j, the steps: None = conjugation).
    pub fn rot_acc_chains(&self) -> Vec<((usize, usize), VarId, Vec<VarId>, Vec<Option<i64>>)> {
        let mut uses: BTreeMap<VarId, usize> = BTreeMap::new();
        for op in &self.ops {
            for v in op.all_ins() {
                *uses.entry(v).or_default() += 1;
            }
        }
        for &v in &self.outputs {
            *uses.entry(v).or_default() += 1;
        }
        let one = |v: VarId| uses.get(&v) == Some(&1);
        let same = |a: VarId, b: VarId| {
            let (x, y) = (&self.vars[a as usize].meta, &self.vars[b as usize].meta);
            x.level == y.level && x.deg == y.deg && x.nf.to_bits() == y.nf.to_bits()
        };
        // link at i: (step, t, acc, out)
        let link = |i: usize| -> Option<(Option<i64>, VarId, VarId, VarId)> {
            let (r, a) = (self.ops.get(i)?, self.ops.get(i + 1)?);
            let k = match r.kind {
                Kind::Rotate(k) if k != 0 => Some(k),
                Kind::Conjugate => None,
                _ => return None,
            };
            if !r.pre.is_empty() || r.ins.len() != 1 || r.outs.len() != 1 || !matches!(a.kind, Kind::Add) || !a.pre.is_empty() || a.ins.len() != 2 || a.outs.len() != 1 {
                return None;
            }
            let rv = r.outs[0];
            let acc = if a.ins[1] == rv { a.ins[0] } else if a.ins[0] == rv { a.ins[1] } else { return None };
            (acc != rv && one(rv) && same(r.ins[0], acc)).then_some((k, r.ins[0], acc, a.outs[0]))
        };
        let mut out = vec![];
        let mut i = 0;
        while i + 1 < self.ops.len() {
            let Some((k, t, acc, o)) = link(i) else {
                i += 1;
                continue;
            };
            let (mut ts, mut steps, mut cur, mut j) = (vec![t], vec![k], o, i + 2);
            while let Some((k2, t2, a2, o2)) = link(j) {
                if self.apart(i, j) || a2 != cur || !one(cur) || !same(t2, acc) {
                    break;
                }
                ts.push(t2);
                steps.push(k2);
                cur = o2;
                j += 2;
            }
            out.push(((i, j), acc, ts, steps));
            i = j;
        }
        out
    }

    /// The plaintext products consumed once, by the add or sub right after them (a BSGS baby sum's terms): op
    /// indices of the products. The pair can run as one pass (`Ops::mult_pt_add`), the product never written.
    pub fn mult_pt_adds(&self) -> Vec<usize> {
        let mut uses: BTreeMap<VarId, usize> = BTreeMap::new();
        for op in &self.ops {
            for v in op.all_ins() {
                *uses.entry(v).or_default() += 1;
            }
        }
        let mut out = vec![];
        for i in 0..self.ops.len().saturating_sub(1) {
            let (m, a) = (&self.ops[i], &self.ops[i + 1]);
            if !matches!(m.kind, Kind::MultPt(_)) || !matches!(a.kind, Kind::Add | Kind::Sub) || m.outs.len() != 1 || a.ins.len() != 2 {
                continue;
            }
            let v = m.outs[0];
            if uses.get(&v) == Some(&1) && a.ins.contains(&v) && !self.outputs.contains(&v) {
                out.push(i);
            }
        }
        out
    }

    /// The rotation chains: rotation ops outside the grids (single or K-batched, at most `GRID_INPUTS` ciphertexts of
    /// one level, outputs in slots of their own that are no input's) that rotate the same inputs. The first link
    /// gathers its inputs and runs their ModUp, the later links reuse both. A `held` chain keeps them in buffers of
    /// its own (one set: held chains do not overlap; the first ones in op order are taken), so anything may run
    /// between its links; any other chain keeps them in the key-switching workspaces and the gather buffer, so only
    /// element-wise ops and rescales (which leave both alone) separate its links. `ChainSpec::ops` lists the links
    /// (two or more); `ins` and `steps` are in first-use order, like a grid's.
    pub fn rotation_chains(&self) -> Vec<ChainSpec> {
        let grids = self.rotation_grids();
        let in_grid = |i: usize| grids.iter().any(|g| i >= g.ops.0 && i < g.ops.1);
        let slot = |v: VarId| self.vars[v as usize].slot;
        let quiet = |op: &Op| {
            op.members().iter().all(|m| {
                matches!(m.kind, Kind::Add | Kind::Sub | Kind::AddPt(_) | Kind::MultPt(_) | Kind::AddConst(_) | Kind::MultConst(_) | Kind::Negate | Kind::MultI | Kind::Rescale | Kind::DropTo(_) | Kind::LevelTo(_) | Kind::LevelLike(_))
            })
        };
        // a rotation op's inputs (first-use order), when it can be a chain link
        let link = |op: &Op| -> Option<Vec<VarId>> {
            let m = op.members();
            if !m.iter().all(|x| matches!(x.kind, Kind::Rotate(k) if k != 0) && x.pre.is_empty() && x.ins.len() == 1 && x.outs.len() == 1) {
                return None;
            }
            let mut ins: Vec<VarId> = vec![];
            for x in m {
                if !ins.contains(&x.ins[0]) {
                    ins.push(x.ins[0]);
                }
            }
            let level = self.vars[ins[0] as usize].meta.level;
            let in_slots: Vec<Option<u32>> = ins.iter().map(|&x| slot(x)).collect();
            let mut seen = std::collections::BTreeSet::new();
            let ok = ins.len() <= GRID_INPUTS
                && ins.iter().all(|&x| self.vars[x as usize].meta.level == level)
                && m.iter().all(|x| slot(x.outs[0]).is_some_and(|s| !in_slots.contains(&Some(s)) && seen.insert(s)));
            ok.then_some(ins)
        };
        let same = |a: &[VarId], b: &[VarId]| a.len() == b.len() && a.iter().all(|x| b.contains(x));
        let add = |c: &mut ChainSpec, i: usize| {
            c.ops.push(i);
            for m in self.ops[i].members() {
                if let Kind::Rotate(k) = m.kind {
                    if !c.steps.contains(&k) {
                        c.steps.push(k);
                    }
                }
            }
        };
        let links: Vec<Option<Vec<VarId>>> = self.ops.iter().enumerate().map(|(i, op)| if in_grid(i) { None } else { link(op) }).collect();
        // held chains: every link of one input set, spans [first, last] taken in order when they do not overlap
        let mut by_set: Vec<ChainSpec> = vec![];
        for (i, l) in links.iter().enumerate() {
            if let Some(ins) = l {
                match by_set.iter_mut().find(|c| same(&c.ins, ins)) {
                    Some(c) => add(c, i),
                    None => {
                        let mut c = ChainSpec { ops: vec![], ins: ins.clone(), steps: vec![], held: true };
                        add(&mut c, i);
                        by_set.push(c);
                    }
                }
            }
        }
        let mut out: Vec<ChainSpec> = vec![];
        let mut end = None;
        for c in by_set.into_iter().filter(|c| c.ops.len() >= 2) {
            if end.is_none_or(|e| c.ops[0] > e) {
                end = c.ops.last().copied();
                out.push(c);
            }
        }
        let taken: std::collections::BTreeSet<usize> = out.iter().flat_map(|c| c.ops.iter().copied()).collect();
        // the other links: chains of consecutive links of one input set, only quiet ops between them
        let mut cur: Option<ChainSpec> = None;
        let close = |cur: &mut Option<ChainSpec>, out: &mut Vec<ChainSpec>| {
            if let Some(c) = cur.take().filter(|c| c.ops.len() >= 2) {
                out.push(c);
            }
        };
        for (i, op) in self.ops.iter().enumerate() {
            match links[i].as_ref().filter(|_| !taken.contains(&i)) {
                Some(ins) => {
                    if !cur.as_ref().is_some_and(|c| same(&c.ins, ins)) {
                        close(&mut cur, &mut out);
                        cur = Some(ChainSpec { ops: vec![], ins: ins.clone(), steps: vec![], held: false });
                    }
                    add(cur.as_mut().expect("a chain is open"), i);
                }
                None if taken.contains(&i) || quiet(op) => {}
                None => close(&mut cur, &mut out),
            }
        }
        close(&mut cur, &mut out);
        out
    }

    /// The var a graph name is bound to at the end of the block.
    pub fn var(&self, name: &str) -> Option<VarId> {
        self.names.get(name).copied()
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let p = path.as_ref();
        let s = serde_json::to_vec(self).map_err(|err| Error::Json { path: p.display().to_string(), err })?;
        std::fs::write(p, s).map_err(|err| Error::Io { path: p.display().to_string(), err })
    }
    pub fn load(path: impl AsRef<Path>) -> Result<Program> {
        json(path.as_ref())
    }
    pub fn to_json(&self) -> Result<String> {
        serde_json::to_string(self).map_err(|err| Error::Json { path: self.block.clone(), err })
    }
    pub fn from_json(s: &str) -> Result<Program> {
        serde_json::from_str(s).map_err(|err| Error::Json { path: "<str>".into(), err })
    }
}

/// Experiment switches (bn-linear A/B; read once): `PC_LIN_OFF` = comma list of levers to turn off
/// (`inplace`, `rotacc`, `rotacc_unit`).
pub fn lever_on(name: &str) -> bool {
    static OFF: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    !OFF.get_or_init(|| std::env::var("PC_LIN_OFF").unwrap_or_default().split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()).iter().any(|s| s == name)
}
