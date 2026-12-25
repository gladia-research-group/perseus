//! `bind`: a compiled `Program` on a device runtime, once, at setup (before `Arena::freeze`).
//!
//! * every `VarId` -> its compiler-assigned slot, one full-layout ciphertext buffer each (`CtBuf::words(lay, 1)`),
//!   plus one scratch ciphertext for the in-place ops without an in-place kernel;
//! * every `PtRef` -> a `PtStore` key `(name, level, Eval)` (`resolve_pts` -> device row addresses); every rotation
//!   step list / conjugation / relinearization -> a setup-built `KeyGroup`;
//! * every refresh site -> its `Route`; every scalar -> an exact `f64`; every streamed weight row
//!   (`PtForm::CoeffStream`) -> its row in the block's weight frame (`StreamLayout`);
//! * the per-op argument table (`Step`): kind, slot indices, the compiled output metadata;
//! * the steps issued together (`Unit`): rotation grids and chains, K-batches, refresh pairs, plaintext products
//!   with their add, affine element-wise groups (one pass); others member by member (ARCHITECTURE.md, pc-program bind).
use crate::compile::batch::{paired, PAIR_K};
use crate::error::{Error, Result};
use crate::program::{batch_chunks_of, dense_cap, dense_cf, plain_dense, Kind, Op, Origin, Program, Scalar, GRID_INPUTS};
use crate::replay::Routes;
use pc_cuda::{Arena, Compute, Stream};
use pc_gpu::bts::{BtsKeyRing, RouteKind};
use pc_gpu::encode_dev::PtForm as DevForm;
use pc_gpu::ks::{KeyGroup, KsKeyRef};
use pc_gpu::ops::{AffOp, AffRef, AffStep};
use pc_gpu::pt_store::{PtKey, PtStore};
use pc_gpu::{Ct, CtBuf, DevStrategy, DevWord, Layout};
use pc_shadow::rules::{Operand, Prelude};
use pc_shadow::{CtMeta, PtMeta, Route};
use std::collections::BTreeMap;
use std::ffi::c_void;

/// No operand.
pub const NONE: u32 = u32::MAX;

/// What one step runs (indices into the `Bound` tables).
#[derive(Clone, Debug, PartialEq)]
pub enum StepOp {
    Add,
    Sub,
    AddPt(u32),
    MultPt(u32),
    AddConst(f64),
    MultConst(f64),
    Mult,
    Square,
    /// `Kind::MultRescale` (`Ops::mult_rescale`); `b` NONE when `square`.
    MultRescale { square: bool, dbl: bool },
    Negate,
    /// Rotation by `k` through key group `g`.
    Rotate { k: i64, g: u32 },
    /// `a + sum rot(a, s)` over step list `l` (`Bound::step_lists`) through key group `g`.
    RotateSum { l: u32, g: u32 },
    Conjugate { g: u32 },
    MultI,
    Rescale,
    DropTo(u32),
    LevelTo(u32),
    /// `a` at the level, degree and scale of `b` after so many scalar products (only `b`'s metadata is read).
    LevelLike(u32),
    /// Refresh site `site` of the program on `route` (family `kind`).
    Bootstrap { site: u32, route: Route, kind: RouteKind },
    /// External finish `f` (`Bound::finishes`): a PCMM / CCMM op with several inputs and outputs, run by the
    /// runtime's `replay::FinishExec`.
    Finish { f: u32 },
    /// Streamed-weight sum `c` (`Bound::coeff_sums`), run by the runtime's `CoeffRowsDevice` on the rows of the
    /// block's weight frame (`Bound::stream_base`).
    CoeffSum { c: u32 },
    /// Lazily relinearized product sum `s` (`Bound::mult_sums`: the pairs' slots), one relinearization (pc-gpu
    /// `Ops::mult_sum`).
    MultSum { s: u32 },
}

/// A `Kind::CoeffSum` as bound: the term ciphertexts' slots and their rows' offsets in the weight frame (rows of N
/// floats).
#[derive(Clone, Debug, PartialEq)]
pub struct CoeffSumStep {
    pub ins: Vec<u32>,
    pub rows: Vec<u32>,
}

/// PC_COEFF_ORDER (default on; 0 = the recorded order): a streamed-weight sum reads first the terms the previous sum
/// read last (`term_order`). The sum's words do not depend on the order (each product and partial sum is reduced
/// mod p exactly).
pub fn coeff_order() -> bool {
    !matches!(std::env::var("PC_COEFF_ORDER").as_deref().map(str::trim), Ok("0") | Ok("off"))
}

/// The order a streamed-weight sum over the term vars `terms` reads them in: the terms the previous sum (`prev`, in
/// its read order) also read, latest first (their ciphertexts the most likely still in L2: `CoeffRowsDevice::sum`
/// runs a sum's chunks in order, its remainder chunk first), then the others in their recorded order.
pub fn term_order(prev: &[u32], terms: &[u32]) -> Vec<usize> {
    let pos: std::collections::HashMap<u32, usize> = prev.iter().enumerate().map(|(i, &v)| (v, i)).collect();
    let mut o: Vec<usize> = (0..terms.len()).collect();
    o.sort_by_key(|&i| match pos.get(&terms[i]) {
        Some(&p) => (0, usize::MAX - p),
        None => (1, i),
    });
    o
}

/// The weight frame of a bound block: every linear it streams (first-use order) at a row offset, whole (`rows` =
/// the linear's row count, whether or not the block reads every row); `total` rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StreamLayout {
    pub linears: Vec<(String, u32, u32)>,
    pub total: u32,
}

/// Row counts of the streamed linears the runtime holds (`<linear>` of the `<linear>#<row>` plaintext names).
pub trait StreamSource {
    fn rows(&self, linear: &str) -> Option<usize>;
}

/// `<linear>#<row>` -> (linear, row).
pub fn split_stream(name: &str) -> Option<(&str, u32)> {
    name.rsplit_once('#').and_then(|(l, k)| k.parse::<u32>().ok().map(|k| (l, k)))
}

/// The weight frame of `p`: its streamed linears in first-use order, back to back, whole. Err = the linears `src`
/// does not hold.
pub fn stream_layout(p: &Program, src: &dyn StreamSource) -> std::result::Result<StreamLayout, Vec<String>> {
    let mut out = StreamLayout::default();
    let mut missing: Vec<String> = vec![];
    for op in &p.ops {
        for m in op.members() {
            let Kind::CoeffSum { pts, .. } = &m.kind else { continue };
            for &id in pts {
                let Some((lin, _)) = p.pt_refs.get(id as usize).and_then(|r| split_stream(&r.name)) else { continue };
                if out.linears.iter().any(|x| x.0 == lin) || missing.iter().any(|x| x == lin) {
                    continue;
                }
                match src.rows(lin) {
                    Some(n) => {
                        out.linears.push((lin.to_string(), out.total, n as u32));
                        out.total += n as u32;
                    }
                    None => missing.push(lin.to_string()),
                }
            }
        }
    }
    if missing.is_empty() {
        Ok(out)
    } else {
        Err(missing)
    }
}

/// Limbs (top + 1) of the deepest-reaching streamed-weight sum of `p` (the expander's scratch rows), 0 = none.
pub fn coeff_rows_needed(p: &Program, shape: pc_shadow::ChainShape) -> usize {
    let mut r = 0;
    for op in &p.ops {
        for m in op.members() {
            if let Kind::CoeffSum { .. } = m.kind {
                if let Some(&v) = m.ins.first() {
                    if let Ok(t) = pc_shadow::meta::top_limb(shape, p.vars[v as usize].meta.level) {
                        r = r.max(t as usize + 1);
                    }
                }
            }
        }
    }
    r
}

/// Limbs an `add_acc_srcs` table covers (the sources of one conversion).
const ACC_ROWS: usize = 16;

/// What a unit runs.
#[derive(Clone, Debug, PartialEq)]
pub enum UnitKind {
    /// A rotation grid (`rotate::rotate_grid`): its distinct steps and their key group `g`, per step of the unit its
    /// (input, step) indices into `Unit::ins` / `steps`. `fresh` false: a later link of a rotation chain, which reuses
    /// the gather and ModUp of the chain's first; `held`: a held chain's link (`Held` buffers).
    Grid { steps: Vec<i64>, g: u32, at: Vec<(u8, u16)>, fresh: bool, held: bool },
    /// A K-batch of rotate_sums of step list `l` through key group `g` (`rotate::rotate_sum_batch`): step `lo + c`
    /// reads `Unit::ins[c]`.
    RotateSum { l: u32, g: u32 },
    /// A K-batch of relinearized products (`Ops::mult`, `b` empty: `Ops::square`): step `lo + c` multiplies
    /// `Unit::ins[c]` by `b[c]`.
    Mult { b: Vec<u32>, rs: Option<bool> },
    /// A K-batch of refreshes on one route (`BtsRoute::run` of K ciphertexts): step `lo + c` refreshes `Unit::ins[c]`.
    /// `cfs`: the members' own correction factors when they differ (`PC_DENSE_CF`), else empty.
    Refresh { route: Route, kind: RouteKind, cfs: Vec<Option<u32>> },
    /// A refresh pair (`Pairing`): step `lo + c` refreshes `Unit::ins[c]` on `routes[c]`, both as one complex refresh
    /// (`BtsRoute::run_pair`).
    Pair { routes: [Route; 2], kind: RouteKind },
    /// A plaintext product and the add consuming it as one pass (`Ops::mult_pt_add`): step `lo` multiplies
    /// `Unit::ins[0]` by plaintext `pt`, step `lo + 1` adds (`sub`: subtracts) it and `Unit::ins[1]`, the product
    /// first when `product_first`.
    MultPtAdd { pt: u32, sub: bool, product_first: bool },
    /// A chain of plaintext products summed into one value as one pass (`Ops::mult_pt_add_chain`): with `head`
    /// (plaintext id) step `lo` multiplies `Unit::ins[0]` by it, else `Unit::ins[0]` is the sum the first pair adds onto;
    /// then fused pairs (`MultPtAdd` without subtraction), pair j multiplying `Unit::ins[1 + j]` by `pts[j]` and adding
    /// it (`pf[j]`: the product as the add's operand A) onto the previous sum, every intermediate used only by the next
    /// add (never written).
    MultPtAddChain { head: Option<u32>, pts: Vec<u32>, pf: Vec<bool> },
    /// A rotation accumulation (`Program::rot_acc_chains`, pc-gpu `rotate::rotate_acc`): steps `lo..hi` are
    /// `[rot(t_1), add, rot(t_2), add, ...]`, `Unit::ins` = `[acc_0, t_1, t_2, ...]`, `gs[j]` the key group of
    /// `steps[j]`; the rotations summed in the extended basis and ModDowned once onto `acc_0`.
    RotAcc { gs: Vec<u32>, gal: Vec<u64>, steps: Vec<Option<i64>> },
    /// An affine element-wise group (pc-gpu `Ops::affine`): steps `lo..hi` are constant products, negations, constant
    /// adds, adds and subs, every output but the last read once and only by a later step of the group, at most one
    /// source taken with a rescale in its preludes; `steps[j]` is step `lo + j` over the group's sources (`Unit::ins`)
    /// and earlier values; the last step's output is written in one pass, the other outputs never.
    Affine { steps: Vec<AffStep> },
    /// Streamed-weight sums over one term set (compile `batch::coeff_group`): step `lo + k` is sum `cs[k]`
    /// (`Bound::coeff_sums`), every one reading the terms `Unit::ins` in that order; run chunk by chunk across the
    /// members (pc-gpu `CoeffRowsDevice::sum_group`).
    CoeffGroup { cs: Vec<u32> },
    /// A product by i read once, by the add or sub after it (pc-gpu `Ops::mult_i_add`): step `lo` multiplies
    /// `Unit::ins[0]` by i, step `lo + 1` adds (`sub`: subtracts) it and `Unit::ins[1]`, the product first when
    /// `product_first`.
    MultIAdd { sub: bool, product_first: bool },
    /// PC_RS_GROUP: a batch of rescales (pc-gpu `Ops::rescale_group`), each into its own slot: `levels[c]` the target of a
    /// `LevelTo`, `like[c]` the slot of a `LevelLike`'s second input and its products (else NONE), neither = a `Rescale`.
    Rescales { levels: Vec<Option<u32>>, like: Vec<(u32, u32)> },
}

/// Steps `lo..hi` issued together (their outputs at once), reading the slots `ins`. `chain`: the rotation chain the
/// unit is a link of (NONE: none). `off`: a step of the unit (or of its chain) was made dynamic, so it issues step by
/// step.
#[derive(Clone, Debug, PartialEq)]
pub struct Unit {
    pub lo: u32,
    pub hi: u32,
    pub ins: Vec<u32>,
    pub kind: UnitKind,
    pub chain: u32,
    pub off: bool,
}

/// A `Kind::Finish` as bound: input and output slots (op order: output m = the descriptor's output m), the
/// compiled landing of every output, the descriptor (v2 `args.external` JSON, or a calibration site name).
#[derive(Clone, Debug, PartialEq)]
pub struct FinishStep {
    pub ins: Vec<u32>,
    pub outs: Vec<u32>,
    pub out_metas: Vec<CtMeta>,
    pub desc: String,
}

/// A dynamic step's slot metadata in its last eager issue: every slot it reads before it ran, every slot it writes
/// after (a finish reads and lands several). A graph launch does not move the host-side metadata of the slots it
/// wrote: the replay gives the step's operands these before issuing it, a capture its outputs.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DynMetas {
    pub ins: Vec<(u32, CtMeta)>,
    pub outs: Vec<(u32, CtMeta)>,
}

/// One launch member: op, slots, the compiled output metadata.
#[derive(Clone, Debug, PartialEq)]
pub struct Step {
    pub op: StepOp,
    pub out: u32,
    pub a: u32,
    pub b: u32,
    /// The output takes `a`'s slot.
    pub inplace: bool,
    /// Output var (diagnostics) and its compiled metadata.
    pub var: u32,
    pub meta: CtMeta,
    /// Compiled metadata of the operands in `a` / `b` (a dynamic step issued between two graph launches reads
    /// them: a launch does not move the host-side metadata of the slots it wrote).
    pub a_meta: Option<CtMeta>,
    pub b_meta: Option<CtMeta>,
}

/// Ciphertext slots shared by every bound block of a runtime (`Bound::new_shared`): blocks run one after the other
/// on one lane, so one slab of the largest block's slot count serves them all (`Bound::with_slab`); what crosses a
/// block boundary (the exit, KV states) is copied out by the driver.
pub struct Slab<'a, W: DevWord> {
    pub slots: Vec<Ct<'a, W>>,
    pub tmp: Option<Ct<'a, W>>,
    /// The units' gather buffers.
    pub gather: Option<Gather<'a, W>>,
    /// The held rotation chains' buffers (`Program::rotation_chains`), when some program has one.
    pub held: Option<Held<'a, W>>,
}

/// Where a unit's members meet (`GRID_INPUTS` ciphertexts each): their first operands, their second operands, their
/// outputs (a K-batched product's).
pub struct Gather<'a, W: DevWord> {
    pub a: Ct<'a, W>,
    pub b: Ct<'a, W>,
    pub out: Ct<'a, W>,
    /// PC_BTS_GRAPHS: the graphs of the program's single refreshes, over `a`.
    pub refresh: pc_gpu::graph::RefreshGraphs,
}

impl<'a, W: DevWord> Gather<'a, W> {
    pub fn new(arena: &'a Arena, lay: Layout) -> Result<Self> {
        let ct = || -> Result<Ct<'a, W>> { Ok(Ct::new(CtMeta::new(0, 1), CtBuf::new(arena, "replay.gather", lay, GRID_INPUTS)?)) };
        Ok(Gather { a: ct()?, b: ct()?, out: ct()?, refresh: pc_gpu::graph::RefreshGraphs::new(pc_gpu::graph::refresh_graphs()) })
    }
    pub fn bytes(lay: &Layout) -> usize {
        3 * Arena::bytes_for::<W>(CtBuf::<Compute, W>::words(lay, GRID_INPUTS))
    }
}

/// What a held rotation chain keeps between its links: its gathered inputs (`GRID_INPUTS` ciphertexts) and their
/// ModUp (a key-switching ModUp workspace, `ks::KsWork::digits`, swapped in for the chain's links).
pub struct Held<'a, W: DevWord> {
    pub x: Ct<'a, W>,
    pub digits: pc_cuda::DBuf<'a, Compute, W>,
}

impl<'a, W: DevWord> Slab<'a, W> {
    /// Bytes of a slab of `n` slots; `held_words`: the ModUp workspace's words (`ks::KsWork::words`) when a program
    /// has a held rotation chain, else 0.
    pub fn bytes(lay: &Layout, n: usize, held_words: usize) -> usize {
        let ct = Arena::bytes_for::<W>(CtBuf::<Compute, W>::words(lay, 1));
        let held = if held_words > 0 { Arena::bytes_for::<W>(CtBuf::<Compute, W>::words(lay, GRID_INPUTS)) + Arena::bytes_for::<W>(held_words) } else { 0 };
        (n + 1) * ct + Gather::<W>::bytes(lay) + held
    }
    pub fn new(arena: &'a Arena, lay: Layout, n: usize, held_words: usize) -> Result<Self> {
        let slots = (0..n).map(|_| Ok(Ct::new(CtMeta::new(0, 1), CtBuf::new(arena, "replay.slab", lay, 1)?))).collect::<Result<Vec<_>>>()?;
        let tmp = Some(Ct::new(CtMeta::new(0, 1), CtBuf::new(arena, "replay.slab", lay, 1)?));
        let gather = Some(Gather::new(arena, lay)?);
        let held = if held_words > 0 {
            Some(Held { x: Ct::new(CtMeta::new(0, 1), CtBuf::new(arena, "replay.slab", lay, GRID_INPUTS)?), digits: arena.alloc("replay.slab", held_words)? })
        } else {
            None
        };
        Ok(Slab { slots, tmp, gather, held })
    }
}

/// A bound plaintext operand: store key and, once resolved, its device rows.
#[derive(Clone, Debug)]
pub struct BoundPt {
    pub key: PtKey,
    pub meta: Option<PtMeta>,
    pub rows: *const c_void,
    /// A streamed weight row (read through the weight frame by a `CoeffSum`, never from the PtStore).
    pub stream: bool,
}

/// Exact scalars for the program's inexact (v1, 6-digit) literals, by graph node index (`Origin::Node`).
pub type ScalarTable = BTreeMap<u32, f64>;

/// What `bind` borrows from the runtime (setup phase: the arena is not frozen yet).
pub struct BindEnv<'e, 'a> {
    pub arena: &'a Arena,
    pub stream: &'e Stream<Compute>,
    pub lay: Layout,
    pub keys: &'e dyn BtsKeyRing,
    /// `Executor::ks.stage_ptrs()` (staging buffers for keys that need them).
    pub stage: Option<(*const c_void, *const c_void)>,
    pub scalars: &'e ScalarTable,
    /// The streamed linears' row counts (a program with a `CoeffSum` needs it).
    pub streams: Option<&'e dyn StreamSource>,
}

/// A program bound to one runtime: ciphertext slots, plaintext keys, key groups, routes, the step table, and its
/// captured graph (replay.rs). One `Bound` per (block, variant).
pub struct Bound<'a, W: DevWord> {
    pub label: String,
    /// PC_SCHED2: per step, the device the compiler's two-device schedule chose (1 = the replica lane); all 0 without.
    pub hint: Vec<u8>,
    /// PC_LANE_ORDER: per step, the lane the compiler ordered it for (1 = side); empty without.
    pub lane_hint: Vec<u8>,
    /// Own slots (`Bound::new`), or empty for a block bound on a shared `Slab` (swapped in by `with_slab`).
    pub slots: Vec<Ct<'a, W>>,
    /// Scratch for in-place ops without an in-place kernel (copy, then out of place); the slab's while swapped in.
    pub tmp: Option<Ct<'a, W>>,
    /// The units' gather buffers; the slab's while swapped in.
    pub gather: Option<Gather<'a, W>>,
    /// The held rotation chains' buffers; the slab's while swapped in (None: those chains issue step by step).
    pub held: Option<Held<'a, W>>,
    /// Slots the program needs (`Program.mem`).
    pub n_slots: usize,
    /// Steps whose arguments the driver changes between runs (`set_scalar` / `set_rotation`): issued eagerly, the
    /// static segments between them replayed as graphs.
    pub dynamic: std::collections::BTreeSet<u32>,
    /// The block always runs eager: nothing is cut at its dynamic steps, which are placed and issued as any other
    /// (the replicas' bindings take the arguments before the run, `take_args`).
    pub free_args: bool,
    /// Key group of the rotations a dynamic rotate step may take (`Bound::new_shared(.., dyn_rot)`), and its steps.
    pub dyn_group: u32,
    pub dyn_steps: Vec<i64>,
    /// Per dynamic step: the operand and output metadata of its last eager issue (the compile leaves scales
    /// unknown; a capture and the replays between graph launches take these).
    pub dyn_metas: BTreeMap<u32, DynMetas>,
    pub steps: Vec<Step>,
    pub groups: Vec<KeyGroup<'a>>,
    /// Rotation accumulations by their unit's first step: where their inputs lie (`add_acc_srcs`, PC_ROTACC_K).
    pub acc_srcs: BTreeMap<u32, pc_gpu::rotate::AccSrc<'a>>,
    /// Index of the relinearization group in `groups` (NONE when the block has no ct x ct product).
    pub relin: u32,
    pub step_lists: Vec<Vec<i64>>,
    /// Steps issued together, and per step the unit it belongs to (NONE: none).
    pub units: Vec<Unit>,
    pub unit_of: Vec<u32>,
    pub pts: Vec<BoundPt>,
    /// External finishes (`StepOp::Finish`).
    pub finishes: Vec<FinishStep>,
    /// Streamed-weight sums (`StepOp::CoeffSum`) and the weight frame they read.
    pub coeff_sums: Vec<CoeffSumStep>,
    /// Lazily relinearized product sums (`StepOp::MultSum`): the operand slots, pair after pair.
    pub mult_sums: Vec<Vec<u32>>,
    pub streams: StreamLayout,
    /// Device address of the frame holding this block's rows (`residency::StreamRing::adopt`), null until staged.
    pub stream_base: *const f32,
    /// Where this block's streamed rows are on the host, for the devices that keep theirs (`encode_dev::HeldRows`).
    pub stream_src: pc_gpu::encode_dev::HostRows,
    /// (graph name, slot, metadata) of the block inputs, in `Program.inputs` order (the driver writes them).
    pub inputs: Vec<(String, u32, CtMeta)>,
    /// (graph name, slot, metadata) of `Program.outputs` (exit var first).
    pub outputs: Vec<(String, u32, CtMeta)>,
    /// Var names by id (diagnostics).
    pub names: Vec<String>,
    /// Ring dimension N (route families).
    pub ring_n: usize,
    /// Captured graphs of this block, one per plaintext-row layout it ran with (most recent last; a weight ring
    /// may place a block's rows in a few different slot sets over a token cycle).
    pub(crate) graphs: Vec<crate::replay::Captured>,
    /// Per slot: the richest level written into it when only element-wise steps touch it (no unit but a plaintext
    /// product-add, no key switch or refresh writing it, no prelude on it), else None: a compact buffer of those
    /// rows can stand in for such a slot during a run (`plain_slots`).
    pub plain: Vec<Option<u32>>,
    /// PC_KV_HOMES: (slot, helper) of the block inputs a helper keeps between the runs (a K/V state in its page there,
    /// swapped into the replica's slot for the run): the placement starts them there (`replica::plan`). Set by the
    /// driver before the first run; empty: every input on this device.
    pub slot_home: Vec<(u32, u8)>,
}

fn berr(block: &str, msg: impl Into<String>) -> Error {
    Error::Bind { block: block.to_string(), msg: msg.into() }
}

fn list<T: std::fmt::Display>(v: &[T]) -> String {
    let head: Vec<String> = v.iter().take(12).map(|x| x.to_string()).collect();
    if v.len() > 12 {
        format!("{} (+{} more)", head.join(", "), v.len() - 12)
    } else {
        head.join(", ")
    }
}

/// What a program's key groups are: relinearization, conjugation, rotation step lists (dedup, first use order).
fn key_needs(p: &Program) -> (bool, bool, Vec<Vec<i64>>) {
    let (mut relin, mut conj) = (false, false);
    let mut lists: Vec<Vec<i64>> = vec![];
    for op in &p.ops {
        for m in op.members() {
            match &m.kind {
                Kind::Mult | Kind::Square | Kind::MultRescale { .. } | Kind::MultSum { .. } => relin = true,
                Kind::Conjugate => conj = true,
                Kind::Rotate(k) => {
                    if !lists.contains(&vec![*k]) {
                        lists.push(vec![*k]);
                    }
                }
                Kind::RotateSum(s) => {
                    if !lists.contains(s) {
                        lists.push(s.clone());
                    }
                }
                _ => {}
            }
        }
    }
    (relin, conj, lists)
}

impl<'a, W: DevWord> Bound<'a, W> {
    /// Arena bytes `bind` carves for `p` (MemPlan section "replay"): its slots + scratch, its key groups.
    pub fn bytes(p: &Program, lay: &Layout) -> usize {
        let ct = Arena::bytes_for::<W>(CtBuf::<Compute, W>::words(lay, 1));
        (p.mem.slot_bytes.len() + 1) * ct + Gather::<W>::bytes(lay) + Self::group_bytes(p, 0)
    }

    /// Arena bytes of `p`'s key groups (+ a dynamic-rotation group of `dyn_rot` steps): what `new_shared` carves.
    pub fn group_bytes(p: &Program, dyn_rot: usize) -> usize {
        let (relin, conj, lists) = key_needs(p);
        let grids: usize = p.rotation_grids().iter().map(|g| KeyGroup::bytes(g.steps.len(), true)).sum::<usize>() + p.rotation_chains().iter().map(|c| KeyGroup::bytes(c.steps.len(), true)).sum::<usize>();
        lists.iter().map(|l| KeyGroup::bytes(l.len().max(1), true)).sum::<usize>() + (relin as usize + conj as usize) * KeyGroup::bytes(1, true) + if dyn_rot > 0 { KeyGroup::bytes(dyn_rot, true) } else { 0 } + grids + Self::acc_src_bytes(p)
    }

    /// Arena bytes of `add_acc_srcs` (a one-digit level has at most `ACC_ROWS` limbs).
    fn acc_src_bytes(p: &Program) -> usize {
        if pc_gpu::rotate::rotacc_k() == 0 {
            return 0;
        }
        p.rot_acc_chains().iter().map(|c| pc_gpu::rotate::AccSrc::bytes(c.2.len(), ACC_ROWS)).sum()
    }

    /// PC_ROTACC_K: tables of where the inputs of each rotation accumulation lie in the slots, for grouped key switches
    /// (setup, before the arena freezes). The slots of a slab are equally spaced; a unit whose slots are elsewhere at run
    /// time switches its inputs one by one.
    pub fn add_acc_srcs(&mut self, arena: &'a Arena, s: &Stream<Compute>, lay: &Layout, shape: pc_shadow::ChainShape) -> Result<()> {
        let stride = Arena::bytes_for::<W>(CtBuf::<Compute, W>::words(lay, 1)) / std::mem::size_of::<W>();
        if pc_gpu::rotate::rotacc_k() == 0 || stride % lay.n != 0 {
            return Ok(());
        }
        for u in &self.units {
            let UnitKind::RotAcc { gs, .. } = &u.kind else { continue };
            let Some(m) = self.steps[u.lo as usize].a_meta.filter(|_| gs.len() > 1) else { continue };
            let top = pc_shadow::meta::top_limb(shape, m.level).map_err(|e| berr(&self.label, e.to_string()))? as usize;
            if top < ACC_ROWS {
                let at: Vec<usize> = u.ins[1..].iter().map(|&x| x as usize * (stride / lay.n)).collect();
                self.acc_srcs.insert(u.lo, pc_gpu::rotate::AccSrc::new(arena, s, lay, top, &at)?);
            }
        }
        Ok(())
    }

    /// `new` without slots: the block runs on a shared `Slab` (`with_slab`). `dyn_rot`: rotation steps a dynamic
    /// rotate step may be set to (`set_rotation`; one extra key group).
    pub fn new_shared<M: DevStrategy<W>>(p: &Program, env: &BindEnv<'_, 'a>, routes: &Routes<'_, 'a, W, M>, dyn_rot: &[i64]) -> Result<Self> {
        let mut b = Self::build(p, env, routes, false)?;
        let half = (env.lay.n / 2) as i64;
        let steps: Vec<i64> = dyn_rot.iter().copied().filter(|s| s.rem_euclid(half) != 0).collect();
        if !steps.is_empty() {
            let mut refs: Vec<&dyn KsKeyRef> = vec![];
            let mut missing = vec![];
            for &s in &steps {
                match env.keys.rot(s) {
                    Ok(k) => refs.push(k),
                    Err(_) => missing.push(s),
                }
            }
            if !missing.is_empty() {
                return Err(berr(&b.label, format!("dynamic rotation key(s) missing from the key ring: {}", list(&missing))));
            }
            b.dyn_group = b.groups.len() as u32;
            b.groups.push(KeyGroup::new(env.arena, env.stream, env.lay.n, &refs, env.stage)?);
            b.dyn_steps = steps;
        }
        Ok(b)
    }

    /// Bind `p` (see the module doc). `routes` must hold every route family the program's refresh sites use;
    /// plaintexts are resolved later (`resolve_pts`), so a weight ring can stage them after setup.
    pub fn new<M: DevStrategy<W>>(p: &Program, env: &BindEnv<'_, 'a>, routes: &Routes<'_, 'a, W, M>) -> Result<Self> {
        Self::build(p, env, routes, true)
    }

    fn build<M: DevStrategy<W>>(p: &Program, env: &BindEnv<'_, 'a>, routes: &Routes<'_, 'a, W, M>, carve: bool) -> Result<Self> {
        let block = p.block.as_str();
        let lay = env.lay;
        let n_slots = p.mem.slot_bytes.len();
        let slot_of = |v: u32| -> Result<u32> {
            let s = p.vars.get(v as usize).and_then(|x| x.slot).ok_or_else(|| berr(block, format!("var {v} has no slot (alloc not run?)")))?;
            if s as usize >= n_slots {
                return Err(berr(block, format!("var {v} in slot {s} of {n_slots}")));
            }
            Ok(s)
        };
        // key groups
        let (need_relin, need_conj, lists) = key_needs(p);
        let mut groups: Vec<KeyGroup<'a>> = vec![];
        let mut missing: Vec<String> = vec![];
        let mut relin = NONE;
        if need_relin {
            match env.keys.relin() {
                Ok(k) => {
                    groups.push(KeyGroup::new(env.arena, env.stream, lay.n, &[k], env.stage)?);
                    relin = 0;
                }
                Err(_) => missing.push("relin".into()),
            }
        }
        let mut conj = NONE;
        if need_conj {
            match env.keys.conj() {
                Ok(k) => {
                    conj = groups.len() as u32;
                    groups.push(KeyGroup::new(env.arena, env.stream, lay.n, &[k], env.stage)?);
                }
                Err(_) => missing.push("conj".into()),
            }
        }
        let half = (lay.n / 2) as i64;
        let mut list_group: Vec<u32> = vec![];
        for l in &lists {
            let mut refs: Vec<&dyn KsKeyRef> = vec![];
            for &s in l.iter().filter(|s| s.rem_euclid(half) != 0) {
                match env.keys.rot(s) {
                    Ok(k) => refs.push(k),
                    Err(_) => missing.push(format!("rot {s}")),
                }
            }
            if refs.is_empty() {
                // every step is 0 mod N/2: the identity (rotate copies, rotate_sum refuses at run time)
                list_group.push(NONE);
            } else {
                list_group.push(groups.len() as u32);
                groups.push(KeyGroup::new(env.arena, env.stream, lay.n, &refs, env.stage)?);
            }
        }
        missing.dedup();
        if !missing.is_empty() {
            return Err(berr(block, format!("{} key(s) missing from the key ring: {}", missing.len(), list(&missing))));
        }
        let list_idx = |l: &Vec<i64>| -> u32 { lists.iter().position(|x| x == l).unwrap_or(0) as u32 };
        // plaintext keys (resolved later)
        // a block's own plaintexts (`pt_N`, encoded at use) are per-block names: namespaced, so a weight ring can hold
        // several blocks; masks and named slot plaintexts keep their shared names
        let pts: Vec<BoundPt> = p
            .pt_refs
            .iter()
            .map(|r| {
                // a graph's `pt_N` is numbered per block whatever its form (v2 names cached masks `pt_N` too)
                let stream = r.form == crate::program::PtForm::CoeffStream;
                let name = if !stream && (r.form == crate::program::PtForm::AtUse || r.name.starts_with("pt_")) { format!("{block}/{}", r.name) } else { r.name.clone() };
                BoundPt { key: PtKey::new(name, r.level, DevForm::Eval), meta: None, rows: std::ptr::null(), stream }
            })
            .collect();
        // steps
        let mut steps = vec![];
        let mut no_scalar: Vec<String> = vec![];
        let mut no_route: Vec<String> = vec![];
        let mut alias: Vec<String> = vec![];
        let mut finishes: Vec<FinishStep> = vec![];
        let mut coeff_sums: Vec<CoeffSumStep> = vec![];
        // the term vars of the last streamed-weight sum, in the order it reads them (coeff_order)
        let mut prev_terms: Vec<u32> = vec![];
        let order_terms = coeff_order();
        let mut mult_sums: Vec<Vec<u32>> = vec![];
        let streams = match env.streams {
            Some(src) => stream_layout(p, src).map_err(|missing| berr(block, format!("{} streamed linear(s) the runtime does not hold (StreamSource): {}", missing.len(), list(&missing))))?,
            None if p.ops.iter().any(|o| o.members().iter().any(|m| matches!(m.kind, Kind::CoeffSum { .. }))) => {
                return Err(berr(block, "the program streams weights (coeff_sum) and the runtime has no StreamSource"));
            }
            None => StreamLayout::default(),
        };
        let scalar = |m: &Op, c: &Scalar, no_scalar: &mut Vec<String>| -> f64 {
            if c.exact {
                return c.value;
            }
            if let Origin::Node(i) = m.origin {
                if let Some(&v) = env.scalars.get(&i) {
                    // the table holds the graph's scalar; a `sub` of a constant is lowered to add(-c)
                    return if (v - c.value).abs() <= (v + c.value).abs() { v } else { -v };
                }
            }
            no_scalar.push(format!("{:?}: {}", m.origin, c.value));
            c.value
        };
        let mut first_step: Vec<usize> = Vec::with_capacity(p.ops.len() + 1);
        // per step: the compiled op's preludes on operands A and B
        let mut pre: Vec<[bool; 2]> = vec![];
        // per step: the compiled op's preludes are limb drops only; a rescale among operand A's / B's preludes
        let mut pre_drop: Vec<bool> = vec![];
        let mut pre_resc: Vec<[bool; 2]> = vec![];
        for op in &p.ops {
            first_step.push(steps.len());
            // a batch of streamed-weight sums: every member reads its terms in the first member's order (as vars)
            let mut group_terms: Option<Vec<u32>> = None;
            for m in op.members() {
                let on = |o: Operand| m.pre.iter().any(|x| matches!(x, Prelude::Rescale(w) | Prelude::DropTo(w, _) | Prelude::ScalarAdjust(w, _) if *w == o));
                pre.push([on(Operand::A), on(Operand::B)]);
                pre_drop.push(m.pre.iter().all(|x| matches!(x, Prelude::DropTo(..))));
                let resc = |o: Operand| m.pre.iter().any(|x| matches!(x, Prelude::Rescale(w) if *w == o));
                pre_resc.push([resc(Operand::A), resc(Operand::B)]);
                let a = m.ins.first().map(|&v| slot_of(v)).transpose()?.unwrap_or(NONE);
                let b = m.ins.get(1).map(|&v| slot_of(v)).transpose()?.unwrap_or(NONE);
                if let Kind::Finish { desc, .. } = &m.kind {
                    let desc = desc.clone().ok_or_else(|| berr(block, format!("finish {:?} has no descriptor (v2 args.external)", m.origin)))?;
                    let ins = m.ins.iter().map(|&v| slot_of(v)).collect::<Result<Vec<_>>>()?;
                    let outs = m.outs.iter().map(|&v| slot_of(v)).collect::<Result<Vec<_>>>()?;
                    if outs.is_empty() {
                        return Err(berr(block, format!("finish {:?} without outputs", m.origin)));
                    }
                    let out_metas = m.outs.iter().map(|&v| p.vars[v as usize].meta).collect();
                    let var = m.outs[0];
                    finishes.push(FinishStep { ins: ins.clone(), outs: outs.clone(), out_metas, desc });
                    let vm = |k: usize| m.ins.get(k).map(|&v| p.vars[v as usize].meta);
                    // outputs may take dying inputs' slots: the service reads every input before writing an output
                    steps.push(Step { op: StepOp::Finish { f: finishes.len() as u32 - 1 }, out: outs[0], a: ins.first().copied().unwrap_or(NONE), b: NONE, inplace: false, var, meta: p.vars[var as usize].meta, a_meta: vm(0), b_meta: None });
                    continue;
                }
                if let Kind::CoeffSum { pts: ids, .. } = &m.kind {
                    let ins = m.ins.iter().map(|&v| slot_of(v)).collect::<Result<Vec<_>>>()?;
                    let var = *m.outs.first().ok_or_else(|| berr(block, format!("coeff_sum {:?} without an output", m.origin)))?;
                    let out = slot_of(var)?;
                    if ins.contains(&out) {
                        alias.push(format!("{:?}: coeff_sum output slot {out} is one of its terms", m.origin));
                    }
                    let mut rows = Vec::with_capacity(ids.len());
                    for &id in ids {
                        let r = p.pt_refs.get(id as usize).ok_or_else(|| berr(block, format!("plaintext {id} out of range")))?;
                        let (lin, row) = split_stream(&r.name).ok_or_else(|| berr(block, format!("stream plaintext {:?} is not <linear>#<row>", r.name)))?;
                        let (_, off, n) = streams.linears.iter().find(|x| x.0 == lin).ok_or_else(|| berr(block, format!("{lin} missing from the weight frame")))?;
                        if row >= *n {
                            return Err(berr(block, format!("{}: row {row} of a {n}-row streamed linear", r.name)));
                        }
                        rows.push(off + row);
                    }
                    let (mut ins, mut rows) = (ins, rows);
                    let o: Option<Vec<usize>> = match &group_terms {
                        Some(vs) => {
                            let mut used = vec![false; m.ins.len()];
                            let mut o = Vec::with_capacity(vs.len());
                            for v in vs {
                                let i = (0..m.ins.len()).find(|&i| !used[i] && m.ins[i] == *v).ok_or_else(|| berr(block, format!("coeff_sum batch {:?}: the members read different terms", m.origin)))?;
                                used[i] = true;
                                o.push(i);
                            }
                            Some(o)
                        }
                        None => order_terms.then(|| term_order(&prev_terms, &m.ins)),
                    };
                    if let Some(o) = &o {
                        ins = o.iter().map(|&i| ins[i]).collect();
                        rows = o.iter().map(|&i| rows[i]).collect();
                    }
                    prev_terms = o.map_or_else(|| m.ins.clone(), |o| o.iter().map(|&i| m.ins[i]).collect());
                    if group_terms.is_none() && matches!(op.kind, Kind::Batched(_)) {
                        group_terms = Some(prev_terms.clone());
                    }
                    coeff_sums.push(CoeffSumStep { ins: ins.clone(), rows });
                    let vm = |k: usize| m.ins.get(k).map(|&v| p.vars[v as usize].meta);
                    steps.push(Step { op: StepOp::CoeffSum { c: coeff_sums.len() as u32 - 1 }, out, a: ins[0], b: NONE, inplace: false, var, meta: p.vars[var as usize].meta, a_meta: vm(0), b_meta: None });
                    continue;
                }
                if let Kind::MultSum { .. } = &m.kind {
                    let ins = m.ins.iter().map(|&v| slot_of(v)).collect::<Result<Vec<_>>>()?;
                    let var = *m.outs.first().ok_or_else(|| berr(block, format!("mult_sum {:?} without an output", m.origin)))?;
                    let out = slot_of(var)?;
                    if ins.contains(&out) {
                        alias.push(format!("{:?}: mult_sum output slot {out} is one of its operands", m.origin));
                    }
                    if relin == NONE {
                        return Err(berr(block, "mult_sum without a relinearization key group"));
                    }
                    mult_sums.push(ins.clone());
                    let vm = |k: usize| m.ins.get(k).map(|&v| p.vars[v as usize].meta);
                    steps.push(Step { op: StepOp::MultSum { s: mult_sums.len() as u32 - 1 }, out, a: ins[0], b: ins[1], inplace: false, var, meta: p.vars[var as usize].meta, a_meta: vm(0), b_meta: vm(1) });
                    continue;
                }
                if m.outs.len() != 1 {
                    return Err(berr(block, format!("{} op with {} outputs ({:?}): PCMM/CCMM finishes replay through the matmul services only", m.kind.name(), m.outs.len(), m.origin)));
                }
                let var = m.outs[0];
                let out = slot_of(var)?;
                let sop = match &m.kind {
                    Kind::Add => StepOp::Add,
                    Kind::Sub => StepOp::Sub,
                    Kind::AddPt(i) => StepOp::AddPt(*i),
                    Kind::MultPt(i) => StepOp::MultPt(*i),
                    Kind::AddConst(c) => StepOp::AddConst(scalar(m, c, &mut no_scalar)),
                    Kind::MultConst(c) => StepOp::MultConst(scalar(m, c, &mut no_scalar)),
                    Kind::Mult => StepOp::Mult,
                    Kind::Square => StepOp::Square,
                    Kind::MultRescale { square, dbl, .. } => StepOp::MultRescale { square: *square, dbl: *dbl },
                    Kind::Negate => StepOp::Negate,
                    Kind::Rotate(k) => StepOp::Rotate { k: *k, g: list_group[list_idx(&vec![*k]) as usize] },
                    Kind::RotateSum(s) => StepOp::RotateSum { l: list_idx(s), g: list_group[list_idx(s) as usize] },
                    Kind::Conjugate => StepOp::Conjugate { g: conj },
                    Kind::MultI => StepOp::MultI,
                    Kind::Rescale => StepOp::Rescale,
                    Kind::DropTo(l) => StepOp::DropTo(*l),
                    Kind::LevelTo(l) => StepOp::LevelTo(*l),
                    Kind::LevelLike(n) => StepOp::LevelLike(*n),
                    Kind::Bootstrap(site) => {
                        let s = p.bts_sites.get(*site as usize).ok_or_else(|| berr(block, format!("bootstrap site {site} out of range")))?;
                        let kind = RouteKind::of(&s.route, lay.n);
                        if routes.get(kind).is_none() {
                            no_route.push(format!("{kind:?} (site {} on {})", site, s.var));
                        }
                        StepOp::Bootstrap { site: *site, route: s.route, kind }
                    }
                    Kind::Finish { .. } => return Err(berr(block, "finish reached the single-output lowering")),
                    Kind::CoeffSum { .. } => return Err(berr(block, "coeff_sum reached the single-output lowering")),
                    Kind::MultSum { .. } => return Err(berr(block, "mult_sum reached the single-output lowering")),
                    Kind::Batched(_) => return Err(berr(block, "nested batch")),
                };
                let inplace = m.inplace;
                if inplace && out != a {
                    alias.push(format!("{:?}: in place but out slot {out} != a slot {a}", m.origin));
                }
                if !inplace && a != NONE && out == a {
                    alias.push(format!("{:?}: out of place but out slot {out} == a slot", m.origin));
                }
                if b != NONE && out == b && !(inplace && a == b) {
                    alias.push(format!("{:?}: out slot {out} == b slot", m.origin));
                }
                let vm = |k: usize| m.ins.get(k).map(|&v| p.vars[v as usize].meta);
                steps.push(Step { op: sop, out, a, b, inplace, var, meta: p.vars[var as usize].meta, a_meta: vm(0), b_meta: vm(1) });
            }
        }
        first_step.push(steps.len());
        // rotation grids: their steps, input slots, a key group of their steps (a grid with a step that is the
        // identity mod N/2 issues step by step)
        let mut units: Vec<Unit> = vec![];
        let mut unit_of = vec![NONE; steps.len()];
        for gs in p.rotation_grids() {
            if gs.steps.iter().any(|s| s.rem_euclid(half) == 0) {
                continue;
            }
            let mut refs: Vec<&dyn KsKeyRef> = vec![];
            for &s in &gs.steps {
                match env.keys.rot(s) {
                    Ok(k) => refs.push(k),
                    Err(_) => missing.push(format!("rot {s}")),
                }
            }
            if refs.len() != gs.steps.len() {
                continue;
            }
            let (lo, hi) = (first_step[gs.ops.0], first_step[gs.ops.1]);
            let mut at = Vec::with_capacity(hi - lo);
            for m in p.ops[gs.ops.0..gs.ops.1].iter().flat_map(|o| o.members()) {
                let Kind::Rotate(k) = m.kind else { return Err(berr(block, "rotation grid over a non-rotation op")) };
                let c = gs.ins.iter().position(|&x| x == m.ins[0]).ok_or_else(|| berr(block, "rotation grid input missing"))?;
                let s = gs.steps.iter().position(|&x| x == k).ok_or_else(|| berr(block, "rotation grid step missing"))?;
                at.push((c as u8, s as u16));
            }
            unit_of[lo..hi].iter_mut().for_each(|x| *x = units.len() as u32);
            let ins = gs.ins.iter().map(|&x| slot_of(x)).collect::<Result<Vec<_>>>()?;
            units.push(Unit { lo: lo as u32, hi: hi as u32, ins, kind: UnitKind::Grid { steps: gs.steps.clone(), g: groups.len() as u32, at, fresh: true, held: false }, chain: NONE, off: false });
            groups.push(KeyGroup::new(env.arena, env.stream, lay.n, &refs, env.stage)?);
        }
        // rotation chains: one key group of the chain's steps, one unit per link, the first one fresh
        for (ci, cs) in p.rotation_chains().iter().enumerate() {
            if cs.steps.iter().any(|s| s.rem_euclid(half) == 0) {
                continue;
            }
            let refs: Vec<&dyn KsKeyRef> = cs.steps.iter().filter_map(|&s| env.keys.rot(s).ok().map(|k| k as &dyn KsKeyRef)).collect();
            if refs.len() != cs.steps.len() {
                continue;
            }
            let ins = cs.ins.iter().map(|&x| slot_of(x)).collect::<Result<Vec<_>>>()?;
            let g = groups.len() as u32;
            for (j, &oi) in cs.ops.iter().enumerate() {
                let (lo, hi) = (first_step[oi], first_step[oi + 1]);
                let mut at = Vec::with_capacity(hi - lo);
                for m in p.ops[oi].members() {
                    let Kind::Rotate(k) = m.kind else { return Err(berr(block, "rotation chain over a non-rotation op")) };
                    let c = cs.ins.iter().position(|&x| x == m.ins[0]).ok_or_else(|| berr(block, "rotation chain input missing"))?;
                    let s = cs.steps.iter().position(|&x| x == k).ok_or_else(|| berr(block, "rotation chain step missing"))?;
                    at.push((c as u8, s as u16));
                }
                unit_of[lo..hi].iter_mut().for_each(|x| *x = units.len() as u32);
                units.push(Unit { lo: lo as u32, hi: hi as u32, ins: ins.clone(), kind: UnitKind::Grid { steps: cs.steps.clone(), g, at, fresh: j == 0, held: cs.held }, chain: ci as u32, off: false });
            }
            groups.push(KeyGroup::new(env.arena, env.stream, lay.n, &refs, env.stage)?);
        }
        // K-batches of rotate_sums of one step list (inputs of one level, outputs in slots of their own)
        for (oi, op) in p.ops.iter().enumerate() {
            let m = op.members();
            let Kind::RotateSum(list) = &m[0].kind else { continue };
            let (lo, hi) = (first_step[oi], first_step[oi + 1]);
            let level = |v: u32| p.vars[v as usize].meta.level;
            if m.len() < 2 || m.len() > GRID_INPUTS || !m.iter().all(|x| matches!(&x.kind, Kind::RotateSum(l) if l == list) && x.pre.is_empty() && level(x.ins[0]) == level(m[0].ins[0])) {
                continue;
            }
            let StepOp::RotateSum { l, g } = steps[lo].op else { continue };
            let ins: Vec<u32> = steps[lo..hi].iter().map(|st| st.a).collect();
            let outs: Vec<u32> = steps[lo..hi].iter().map(|st| st.out).collect();
            if g == NONE || outs.iter().enumerate().any(|(c, o)| ins.contains(o) || outs[..c].contains(o)) {
                continue;
            }
            unit_of[lo..hi].iter_mut().for_each(|x| *x = units.len() as u32);
            units.push(Unit { lo: lo as u32, hi: hi as u32, ins, kind: UnitKind::RotateSum { l, g }, chain: NONE, off: false });
        }
        // PC_PULL_KS: batches of conjugations as grids of one key over their inputs (inputs of one level, outputs in slots of
        // their own)
        for (oi, op) in p.ops.iter().enumerate().filter(|_| crate::compile::batch::pull_ks_on() && conj != NONE) {
            let m = op.members();
            let (lo, hi) = (first_step[oi], first_step[oi + 1]);
            let level = |v: u32| p.vars[v as usize].meta.level;
            if m.len() < 2 || m.len() > GRID_INPUTS || !m.iter().all(|x| matches!(x.kind, Kind::Conjugate) && x.pre.is_empty() && level(x.ins[0]) == level(m[0].ins[0])) {
                continue;
            }
            let ins: Vec<u32> = steps[lo..hi].iter().map(|st| st.a).collect();
            let outs: Vec<u32> = steps[lo..hi].iter().map(|st| st.out).collect();
            if hi - lo != m.len() || outs.iter().enumerate().any(|(c, o)| ins.contains(o) || outs[..c].contains(o)) {
                continue;
            }
            unit_of[lo..hi].iter_mut().for_each(|x| *x = units.len() as u32);
            let at = (0..m.len()).map(|c| (c as u8, 0)).collect();
            units.push(Unit { lo: lo as u32, hi: hi as u32, ins, kind: UnitKind::Grid { steps: vec![pc_gpu::rotate::CONJ], g: conj, at, fresh: true, held: false }, chain: NONE, off: false });
        }
        // rotation accumulations (`Program::rot_acc_chains`): each rotation's ModDown adds its output onto the
        // accumulator (no add, the same residues), or with `rotacc_lazy` a chain's rotations summed in the extended
        // basis with one ModDown
        let lazy = crate::program::lever_on("rotacc_lazy");
        for ((o0, o1), acc, ts, rsteps) in if crate::program::lever_on("rotacc_unit") { p.rot_acc_chains() } else { vec![] } {
            let (lo, hi) = (first_step[o0], first_step[o1]);
            if hi - lo != 2 * ts.len() || unit_of[lo..hi].iter().any(|&u| u != NONE) {
                continue;
            }
            let mut gs = vec![];
            let mut gal = vec![];
            for (j, k) in rsteps.iter().enumerate() {
                match (&steps[lo + 2 * j].op, k) {
                    (StepOp::Rotate { g, .. }, Some(k)) if *g != NONE => {
                        gs.push(*g);
                        gal.push(pc_core::galois::rotation_galois(*k, lay.n).map_err(|e| berr(block, e.to_string()))?);
                    }
                    (StepOp::Conjugate { g }, None) if *g != NONE => {
                        gs.push(*g);
                        gal.push(pc_core::galois::conj_galois(lay.n).map_err(|e| berr(block, e.to_string()))?);
                    }
                    _ => break,
                }
            }
            if gs.len() != ts.len() {
                continue;
            }
            // links: one unit per chain (lazy), else one per link; link j reads the previous add's output slot
            let groups_of: Vec<(usize, usize)> = if lazy { vec![(0, ts.len())] } else { (0..ts.len()).map(|j| (j, j + 1)).collect() };
            for (a, b) in groups_of {
                let acc_slot = if a == 0 { slot_of(acc)? } else { steps[lo + 2 * a - 1].out };
                let mut ins = vec![acc_slot];
                for &t in &ts[a..b] {
                    ins.push(slot_of(t)?);
                }
                let (ulo, uhi) = (lo + 2 * a, lo + 2 * b);
                unit_of[ulo..uhi].iter_mut().for_each(|x| *x = units.len() as u32);
                units.push(Unit { lo: ulo as u32, hi: uhi as u32, ins, kind: UnitKind::RotAcc { gs: gs[a..b].to_vec(), gal: gal[a..b].to_vec(), steps: rsteps[a..b].to_vec() }, chain: NONE, off: false });
            }
        }
        // plaintext products consumed by the next add (the product's input and the add's other operand stay live)
        for oi in p.mult_pt_adds() {
            let lo = first_step[oi];
            let (StepOp::MultPt(pt), add) = (&steps[lo].op, &steps[lo + 1]) else { continue };
            if !matches!(add.op, StepOp::Add | StepOp::Sub) || unit_of[lo] != NONE || unit_of[lo + 1] != NONE {
                continue;
            }
            let sub = add.op == StepOp::Sub;
            let product_first = p.ops[oi + 1].ins[0] == p.ops[oi].outs[0];
            let y = if product_first { add.b } else { add.a };
            if y == NONE {
                continue;
            }
            unit_of[lo..lo + 2].iter_mut().for_each(|x| *x = units.len() as u32);
            units.push(Unit { lo: lo as u32, hi: lo as u32 + 2, ins: vec![steps[lo].a, y], kind: UnitKind::MultPtAdd { pt: *pt, sub, product_first }, chain: NONE, off: false });
        }
        // chains of those pairs (adds only), each adding onto the previous pair's sum used only there, headed by the
        // plaintext product the first one adds onto when that is a lone product step used only there: one pass each
        // (`UnitKind::MultPtAddChain`; the pairs' units are replaced)
        {
            let mut uses: BTreeMap<u32, usize> = BTreeMap::new();
            for op in &p.ops {
                for v in op.all_ins() {
                    *uses.entry(v).or_default() += 1;
                }
            }
            let once = |st: &Step| uses.get(&st.var) == Some(&1) && !p.outputs.contains(&st.var);
            let pair = |u: &Unit| matches!(u.kind, UnitKind::MultPtAdd { sub: false, .. });
            let first = units.iter().position(|u| matches!(u.kind, UnitKind::MultPtAdd { .. })).unwrap_or(units.len());
            let pairs: Vec<Unit> = units.drain(first..).collect();
            let mut i = 0;
            while i < pairs.len() {
                let mut j = i + 1;
                if pair(&pairs[i]) {
                    while j < pairs.len() && pair(&pairs[j]) && pairs[j].lo == pairs[j - 1].hi && pairs[j].ins[1] == steps[pairs[j - 1].hi as usize - 1].out && once(&steps[pairs[j - 1].hi as usize - 1]) {
                        j += 1;
                    }
                }
                let lo0 = pairs[i].lo as usize;
                let hs = lo0.checked_sub(1).filter(|&h| {
                    let st = &steps[h];
                    matches!(st.op, StepOp::MultPt(_)) && unit_of[h] == NONE && st.out == pairs[i].ins[1] && once(st)
                });
                let out = steps[pairs[j - 1].hi as usize - 1].out;
                let terms: Vec<u32> = pairs[i..j].iter().map(|u| u.ins[0]).collect();
                // the sum may land on the first sum (y), never on a term's or the head's operand
                let hs = hs.filter(|&h| steps[h].a != out);
                let ok = pair(&pairs[i]) && !terms.contains(&out) && (j - i >= 2 || hs.is_some());
                if !ok {
                    unit_of[pairs[i].lo as usize..pairs[i].hi as usize].iter_mut().for_each(|x| *x = units.len() as u32);
                    units.push(pairs[i].clone());
                    i += 1;
                    continue;
                }
                let (lo, head, y) = match hs {
                    Some(h) => (h, match steps[h].op { StepOp::MultPt(pt) => Some(pt), _ => None }, steps[h].a),
                    None => (lo0, None, pairs[i].ins[1]),
                };
                let hi = pairs[j - 1].hi as usize;
                let (mut pts, mut pf) = (Vec::with_capacity(j - i), Vec::with_capacity(j - i));
                for u in &pairs[i..j] {
                    if let UnitKind::MultPtAdd { pt, product_first, .. } = u.kind {
                        pts.push(pt);
                        pf.push(product_first);
                    }
                }
                let mut ins = vec![y];
                ins.extend(terms);
                unit_of[lo..hi].iter_mut().for_each(|x| *x = units.len() as u32);
                units.push(Unit { lo: lo as u32, hi: hi as u32, ins, kind: UnitKind::MultPtAddChain { head, pts, pf }, chain: NONE, off: false });
                i = j;
            }
        }
        // K-batches of products and of refreshes (siblings of one recipe / route; outputs in slots of their own, the
        // refresh route built for K ciphertexts)
        for (oi, op) in p.ops.iter().enumerate() {
            let all = op.members();
            let (lo0, hi0) = (first_step[oi], first_step[oi + 1]);
            if all.len() < 2 || hi0 - lo0 != all.len() || steps[lo0..hi0].iter().any(|st| st.inplace) {
                continue;
            }
            // a dense shipped-order refresh batch above `GRID_INPUTS` (the compiler's `bts.k_max` may be larger)
            // launches as balanced chunks of at most `GRID_INPUTS` (its members are mutually independent), when the
            // route takes them (`DenseRoute` is built for one ciphertext unless a remote device splits its batches);
            // so does a batch of products under PC_MULT_CHUNK; any other batch whole or not at all
            let split = match &steps[lo0].op {
                StepOp::Bootstrap { kind, .. } => matches!(kind, RouteKind::Dense),
                StepOp::Mult | StepOp::Square | StepOp::MultRescale { .. } => crate::program::mult_chunk_on(),
                _ => false,
            };
            let most = if matches!(&steps[lo0].op, StepOp::Bootstrap { kind: RouteKind::Dense, .. }) { dense_cap() } else { GRID_INPUTS };
            for (ca, cb) in batch_chunks_of(all.len(), split, most) {
                let m = &all[ca..cb];
                let (lo, hi) = (lo0 + ca, lo0 + cb);
                if m.len() < 2 {
                    continue;
                }
                let ins: Vec<u32> = steps[lo..hi].iter().map(|st| st.a).collect();
                let bs: Vec<u32> = steps[lo..hi].iter().map(|st| st.b).collect();
                let outs: Vec<u32> = steps[lo..hi].iter().map(|st| st.out).collect();
                if outs.iter().enumerate().any(|(c, o)| ins.contains(o) || bs.contains(o) || outs[..c].contains(o)) {
                    continue;
                }
                let kind = match (&m[0].kind, &steps[lo].op) {
                    (Kind::Mult, StepOp::Mult) if steps[lo..hi].iter().all(|st| st.op == StepOp::Mult) && relin != NONE => UnitKind::Mult { b: bs, rs: None },
                    (Kind::Square, StepOp::Square) if steps[lo..hi].iter().all(|st| st.op == StepOp::Square) && relin != NONE => UnitKind::Mult { b: vec![], rs: None },
                    (Kind::MultRescale { square, dbl, .. }, StepOp::MultRescale { .. }) if steps[lo..hi].iter().all(|st| st.op == steps[lo].op) && relin != NONE => UnitKind::Mult { b: if *square { vec![] } else { bs }, rs: Some(*dbl) },
                    (Kind::Bootstrap(_), StepOp::Bootstrap { route, kind, .. }) if m.len() == PAIR_K && m.iter().all(|x| paired(p, x, p.batch_report.pair)) => {
                        let StepOp::Bootstrap { route: ry, .. } = steps[lo + 1].op else { continue };
                        if *kind != RouteKind::StcFirst || routes.get(*kind).is_none() {
                            continue;
                        }
                        UnitKind::Pair { routes: [*route, ry], kind: *kind }
                    }
                    (Kind::Bootstrap(_), StepOp::Bootstrap { route, kind, .. }) => {
                        let same = steps[lo..hi].iter().all(|st| matches!(&st.op, StepOp::Bootstrap { route: r, .. } if r == route));
                        // the members' own correction factors, where nothing else differs
                        let cfs: Vec<Option<u32>> = steps[lo..hi]
                            .iter()
                            .filter_map(|st| match &st.op {
                                StepOp::Bootstrap { route: r, .. } if !same && dense_cf() && plain_dense(r) && Route { cf: route.cf, ..*r } == *route => Some(r.cf),
                                _ => None,
                            })
                            .collect();
                        if (!same && cfs.len() != m.len()) || routes.get(*kind).is_none_or(|r| r.mem().1.k_max < m.len()) {
                            continue;
                        }
                        UnitKind::Refresh { route: *route, kind: *kind, cfs }
                    }
                    _ => continue,
                };
                unit_of[lo..hi].iter_mut().for_each(|x| *x = units.len() as u32);
                units.push(Unit { lo: lo as u32, hi: hi as u32, ins, kind, chain: NONE, off: false });
            }
        }
        // batches of streamed-weight sums over one term set (compile `batch::coeff_group`): one unit when every member
        // reads the same term slots in the same order and the outputs are distinct slots outside the terms
        for (oi, op) in p.ops.iter().enumerate() {
            let (lo, hi) = (first_step[oi], first_step[oi + 1]);
            if op.members().len() < 2 || hi - lo != op.members().len() || unit_of[lo..hi].iter().any(|&u| u != NONE) {
                continue;
            }
            let cs: Vec<u32> = steps[lo..hi].iter().filter_map(|st| if let StepOp::CoeffSum { c } = st.op { Some(c) } else { None }).collect();
            if cs.len() != hi - lo {
                continue;
            }
            let ins = coeff_sums[cs[0] as usize].ins.clone();
            let outs: Vec<u32> = steps[lo..hi].iter().map(|st| st.out).collect();
            if cs.iter().any(|&c| coeff_sums[c as usize].ins != ins) || outs.iter().enumerate().any(|(k, o)| ins.contains(o) || outs[..k].contains(o)) {
                continue;
            }
            unit_of[lo..hi].iter_mut().for_each(|x| *x = units.len() as u32);
            units.push(Unit { lo: lo as u32, hi: hi as u32, ins, kind: UnitKind::CoeffGroup { cs }, chain: NONE, off: false });
        }
        // PC_RS_GROUP: batches of rescales; an output on its own operand's slot or on none's
        for (oi, op) in p.ops.iter().enumerate().filter(|_| crate::compile::rsgroup::size() > 1) {
            let (lo, hi) = (first_step[oi], first_step[oi + 1]);
            let st = &steps[lo..hi];
            if op.members().len() < 2 || hi - lo != op.members().len() || unit_of[lo..hi].iter().any(|&u| u != NONE) || !st.iter().all(|x| matches!(x.op, StepOp::Rescale | StepOp::LevelTo(_) | StepOp::LevelLike(_))) {
                continue;
            }
            if st.iter().enumerate().any(|(c, x)| st.iter().enumerate().any(|(d, y)| c != d && (x.out == y.a || x.out == y.b || x.out == y.out))) {
                continue;
            }
            let ins: Vec<u32> = st.iter().map(|x| x.a).collect();
            let levels = st.iter().map(|x| if let StepOp::LevelTo(l) = x.op { Some(l) } else { None }).collect();
            let like = st.iter().map(|x| if let StepOp::LevelLike(n) = x.op { (x.b, n) } else { (NONE, 0) }).collect();
            unit_of[lo..hi].iter_mut().for_each(|x| *x = units.len() as u32);
            units.push(Unit { lo: lo as u32, hi: hi as u32, ins, kind: UnitKind::Rescales { levels, like }, chain: NONE, off: false });
        }
        // affine element-wise groups: runs of constant products, negations, constant adds, adds and subs outside the
        // units, cut at every output read outside the run, read twice, by the driver (a block output) or through a
        // rescale prelude: each group's last output in one pass over the group's sources (`UnitKind::Affine`), the
        // others never written
        if crate::program::lever_on("ew_affine") || crate::program::lever_on("ew_iadd") {
            let n = steps.len();
            let affine_on = crate::program::lever_on("ew_affine");
            let reads = |st: &Step| -> Vec<u32> {
                match &st.op {
                    StepOp::Finish { f } => finishes[*f as usize].ins.clone(),
                    StepOp::CoeffSum { c } => coeff_sums[*c as usize].ins.clone(),
                    StepOp::MultSum { s } => mult_sums[*s as usize].clone(),
                    _ => [st.a, st.b].into_iter().filter(|&s| s != NONE).collect(),
                }
            };
            let writes = |st: &Step| -> Vec<u32> {
                match &st.op {
                    StepOp::Finish { f } => finishes[*f as usize].outs.clone(),
                    _ => vec![st.out],
                }
            };
            // readers[i]: the steps reading step i's output before its slot is written again (a step reading it twice
            // counts twice)
            let mut readers: Vec<Vec<usize>> = vec![vec![]; n];
            let mut last: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
            for (i, st) in steps.iter().enumerate() {
                for s in reads(st) {
                    if let Some(&w) = last.get(&s) {
                        readers[w].push(i);
                    }
                }
                for s in writes(st) {
                    last.insert(s, i);
                }
            }
            let outs: std::collections::HashSet<u32> = p.outputs.iter().copied().collect();
            let aff = |i: usize, unit_of: &[u32]| affine_on && unit_of[i] == NONE && matches!(steps[i].op, StepOp::MultConst(_) | StepOp::Negate | StepOp::AddConst(_) | StepOp::Add | StepOp::Sub);
            // a group [g0, k] when every output but the last is read once, inside it, and is no block output
            let valid = |g0: usize, k: usize| k > g0 && (g0..k).all(|q| readers[q].len() == 1 && readers[q][0] <= k && !outs.contains(&steps[q].var));
            let mut i = 0;
            while i < n {
                if !aff(i, &unit_of) {
                    i += 1;
                    continue;
                }
                let mut j = i;
                while j + 1 < n && aff(j + 1, &unit_of) {
                    j += 1;
                }
                // groups inside the run [i, j]: an output read with a rescale in the reader's preludes closes its group
                // (the reader takes it as a source and runs that rescale first, one source per group); a step that would
                // rescale a second source starts a new group
                let rescaled_by = |q: usize, c: usize| (steps[c].a == steps[q].out && pre_resc[c][0]) || (steps[c].b == steps[q].out && pre_resc[c][1]);
                let mut groups: Vec<(usize, usize)> = vec![];
                let mut g0 = i;
                let mut wr: std::collections::HashSet<u32> = std::collections::HashSet::new();
                let mut mat = 0usize;
                for k in i..=j {
                    let st = &steps[k];
                    let opnds: Vec<(u32, bool)> = match st.op {
                        StepOp::Add | StepOp::Sub => vec![(st.a, pre_resc[k][0]), (st.b, pre_resc[k][1])],
                        _ => vec![(st.a, pre_resc[k][0])],
                    };
                    let inner_resc = opnds.iter().any(|&(s, r)| r && wr.contains(&s));
                    let mut src_resc = opnds.iter().filter(|&&(s, r)| r && !wr.contains(&s)).count();
                    if inner_resc || mat + src_resc > 1 {
                        if k > g0 && valid(g0, k - 1) {
                            groups.push((g0, k - 1));
                        }
                        g0 = k;
                        wr.clear();
                        mat = 0;
                        src_resc = opnds.iter().filter(|&&(_, r)| r).count();
                        if src_resc > 1 {
                            // both operands rescaled: the step runs alone
                            g0 = k + 1;
                            continue;
                        }
                    }
                    mat += src_resc;
                    wr.insert(st.out);
                    let inner = readers[k].len() == 1 && readers[k][0] > k && readers[k][0] <= j && !outs.contains(&st.var) && !rescaled_by(k, readers[k][0]);
                    if !inner {
                        if valid(g0, k) {
                            groups.push((g0, k));
                        }
                        g0 = k + 1;
                        wr.clear();
                        mat = 0;
                    }
                }
                for (g0, k) in groups {
                    let mut ins: Vec<u32> = vec![];
                    let mut wr: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
                    let mut asteps = Vec::with_capacity(k + 1 - g0);
                    for q in g0..=k {
                        let st = &steps[q];
                        let mut r = |s: u32| -> AffRef {
                            match wr.get(&s) {
                                Some(&w) => AffRef::Val((w - g0) as u16),
                                None => AffRef::Src(match ins.iter().position(|&x| x == s) {
                                    Some(x) => x as u16,
                                    None => {
                                        ins.push(s);
                                        ins.len() as u16 - 1
                                    }
                                }),
                            }
                        };
                        let (op, a, b) = match st.op {
                            StepOp::MultConst(c) => (AffOp::MultConst(c), r(st.a), None),
                            StepOp::Negate => (AffOp::Negate, r(st.a), None),
                            StepOp::AddConst(c) => (AffOp::AddConst(c), r(st.a), None),
                            StepOp::Add => (AffOp::Add, r(st.a), Some(r(st.b))),
                            _ => (AffOp::Sub, r(st.a), Some(r(st.b))),
                        };
                        asteps.push(AffStep { op, a, b });
                        wr.insert(st.out, q);
                    }
                    unit_of[g0..=k].iter_mut().for_each(|x| *x = units.len() as u32);
                    units.push(Unit { lo: g0 as u32, hi: k as u32 + 1, ins, kind: UnitKind::Affine { steps: asteps }, chain: NONE, off: false });
                }
                i = j + 1;
            }
            // a product by i read once, by the next step (an add or sub outside the units): one pass
            // (`UnitKind::MultIAdd`)
            for i in 0..n.saturating_sub(1) {
                let (m, ad) = (&steps[i], &steps[i + 1]);
                if !matches!(m.op, StepOp::MultI) || !matches!(ad.op, StepOp::Add | StepOp::Sub) || unit_of[i] != NONE || unit_of[i + 1] != NONE {
                    continue;
                }
                if !pre_drop[i] || !pre_drop[i + 1] || readers[i] != [i + 1] || outs.contains(&m.var) || !crate::program::lever_on("ew_iadd") {
                    continue;
                }
                let product_first = ad.a == m.out;
                let y = if product_first { ad.b } else { ad.a };
                if y == NONE || y == m.out || !product_first && ad.b != m.out {
                    continue;
                }
                unit_of[i..i + 2].iter_mut().for_each(|x| *x = units.len() as u32);
                units.push(Unit { lo: i as u32, hi: i as u32 + 2, ins: vec![m.a, y], kind: UnitKind::MultIAdd { sub: ad.op == StepOp::Sub, product_first }, chain: NONE, off: false });
            }
        }
        if !missing.is_empty() {
            missing.dedup();
            return Err(berr(block, format!("{} key(s) missing from the key ring: {}", missing.len(), list(&missing))));
        }
        if !no_scalar.is_empty() {
            return Err(berr(block, format!("{} inexact v1 scalar(s) with no exact value in the driver's table: {}", no_scalar.len(), list(&no_scalar))));
        }
        if !no_route.is_empty() {
            return Err(berr(block, format!("route(s) not held by the runtime: {}", list(&no_route))));
        }
        if !alias.is_empty() {
            return Err(berr(block, format!("slot aliasing the replay cannot run: {}", list(&alias))));
        }
        let (slots, tmp, gather) = if carve {
            let slots = (0..n_slots).map(|_| Ok(Ct::new(CtMeta::new(0, 1), CtBuf::new(env.arena, "replay.slot", lay, 1)?))).collect::<Result<Vec<_>>>()?;
            let tmp = Some(Ct::new(CtMeta::new(0, 1), CtBuf::new(env.arena, "replay.slot", lay, 1)?));
            (slots, tmp, Some(Gather::new(env.arena, lay)?))
        } else {
            (vec![], None, None)
        };
        let plain = plain_slots(&steps, &units, &unit_of, &pre, &finishes, &coeff_sums, &mult_sums, n_slots);
        // a block on its own slots carves no held-chain buffers: those chains issue step by step
        let io = |vs: &[u32]| -> Result<Vec<(String, u32, CtMeta)>> { vs.iter().map(|&v| Ok((p.vars[v as usize].name.clone(), slot_of(v)?, p.vars[v as usize].meta))).collect() };
        let hint: Vec<u8> = steps.iter().map(|st| p.var_dev.get(st.var as usize).copied().unwrap_or(0)).collect();
        let lane_hint: Vec<u8> = if p.var_lane.is_empty() { vec![] } else { steps.iter().map(|st| p.var_lane.get(st.var as usize).copied().unwrap_or(0)).collect() };
        Ok(Bound {
            label: block.to_string(),
            hint,
            lane_hint,
            slots,
            tmp,
            gather,
            held: None,
            n_slots,
            dynamic: Default::default(),
            free_args: false,
            slot_home: vec![],
            dyn_group: NONE,
            dyn_steps: vec![],
            dyn_metas: BTreeMap::new(),
            steps,
            groups,
            acc_srcs: BTreeMap::new(),
            relin,
            step_lists: lists,
            units,
            unit_of,
            pts,
            finishes,
            coeff_sums,
            mult_sums,
            streams,
            stream_base: std::ptr::null(),
            stream_src: Default::default(),
            inputs: io(&p.inputs)?,
            outputs: io(&p.outputs)?,
            names: p.vars.iter().map(|v| v.name.clone()).collect(),
            ring_n: lay.n,
            graphs: vec![],
            plain,
        })
    }

    /// Resolve every plaintext key to its resident device rows (missing = one error listing them). Returns whether
    /// any address changed since the last call (a captured graph baked the old ones: replay re-captures).
    pub fn resolve_pts(&mut self, store: &PtStore<'_, '_, W>) -> Result<bool> {
        let mut missing: Vec<String> = vec![];
        let mut moved = false;
        for bp in self.pts.iter_mut().filter(|p| !p.stream) {
            match store.view(&bp.key) {
                Ok(pt) => {
                    moved |= pt.rows != bp.rows;
                    bp.rows = pt.rows;
                    bp.meta = Some(pt.meta);
                }
                Err(_) => missing.push(format!("{}@{}", bp.key.name, bp.key.level)),
            }
        }
        if !missing.is_empty() {
            missing.sort();
            missing.dedup();
            return Err(berr(&self.label, format!("{} plaintext(s) not resident in the PtStore: {}", missing.len(), list(&missing))));
        }
        Ok(moved)
    }

    /// The distinct plaintext keys of the block (staging list for the weight ring).
    pub fn pt_keys(&self) -> Vec<PtKey> {
        let mut v: Vec<PtKey> = vec![];
        for p in self.pts.iter().filter(|p| !p.stream) {
            if !v.contains(&p.key) {
                v.push(p.key.clone());
            }
        }
        v
    }

    /// The ciphertext a block input is written into (the driver encrypts / uploads here before `run`); its
    /// metadata is set to the compiled input metadata.
    pub fn input_mut(&mut self, i: usize) -> Result<&mut Ct<'a, W>> {
        let (_, s, m) = self.inputs.get(i).cloned().ok_or_else(|| berr(&self.label, format!("no input {i}")))?;
        let label = self.label.clone();
        let c = self.slots.get_mut(s as usize).ok_or_else(|| berr(&label, "slots not present (a shared block outside with_slab)"))?;
        c.meta = m;
        Ok(c)
    }
    /// Whether output `j` is block input `i` as it came in: the same slot, written by no step.
    pub fn kept(&self, i: usize, j: usize) -> bool {
        match (self.inputs.get(i), self.outputs.get(j)) {
            (Some(x), Some(y)) => x.1 == y.1 && !self.steps.iter().any(|st| crate::schedule::rw(self, st).1.contains(&y.1)),
            _ => false,
        }
    }

    /// Output `i` (0 = the exit var) after a run.
    pub fn output(&self, i: usize) -> Result<&Ct<'a, W>> {
        let (_, s, _) = self.outputs.get(i).ok_or_else(|| berr(&self.label, format!("no output {i}")))?;
        self.slots.get(*s as usize).ok_or_else(|| berr(&self.label, "slots not present (a shared block outside with_slab)"))
    }

    /// Re-route refresh site `site` (a driver decision the graph does not carry, e.g. a deliberate refresh of a
    /// real payload: perseus `bootstrap_real`). Same route family only: the runtime's route table was checked at
    /// bind. Drops nothing: call before the first run (a captured graph keeps the old route).
    pub fn set_site_route(&mut self, site: u32, route: Route) -> Result<usize> {
        let mut n = 0;
        for st in self.steps.iter_mut() {
            if let StepOp::Bootstrap { site: s, route: r, kind } = &mut st.op {
                if *s == site {
                    let k = RouteKind::of(&route, self.ring_n);
                    if k != *kind {
                        return Err(berr(&self.label, format!("site {site}: {route:?} is route family {k:?}, bound as {kind:?}")));
                    }
                    *r = route;
                    n += 1;
                }
            }
        }
        if !self.graphs.is_empty() {
            return Err(berr(&self.label, "set_site_route after a capture"));
        }
        Ok(n)
    }

    /// Captured graphs held.
    pub fn n_graphs(&self) -> usize {
        self.graphs.len()
    }

    /// Run `f` with `slab`'s slots as this block's slots (a block bound by `new_shared`); the slab gets them back
    /// whatever `f` returns.
    pub fn with_slab<T>(&mut self, slab: &mut Slab<'a, W>, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if !self.slots.is_empty() || self.tmp.is_some() || self.gather.is_some() {
            return Err(berr(&self.label, "with_slab on a block with its own slots"));
        }
        if slab.slots.len() < self.n_slots || slab.tmp.is_none() || slab.gather.is_none() {
            return Err(berr(&self.label, format!("slab of {} slots, the block needs {}", slab.slots.len(), self.n_slots)));
        }
        std::mem::swap(&mut self.slots, &mut slab.slots);
        std::mem::swap(&mut self.tmp, &mut slab.tmp);
        std::mem::swap(&mut self.gather, &mut slab.gather);
        std::mem::swap(&mut self.held, &mut slab.held);
        let r = f(self);
        std::mem::swap(&mut self.slots, &mut slab.slots);
        std::mem::swap(&mut self.tmp, &mut slab.tmp);
        std::mem::swap(&mut self.gather, &mut slab.gather);
        std::mem::swap(&mut self.held, &mut slab.held);
        r
    }

    /// Swap `slab`'s slots in (a block bound by `new_shared` holding none) or back out (`with_slab` without the
    /// closure: the caller swaps back, e.g. the replica lane's binding around a run).
    pub fn swap_slab(&mut self, slab: &mut Slab<'a, W>) -> Result<()> {
        if self.slots.is_empty() && (slab.slots.len() < self.n_slots || slab.tmp.is_none() || slab.gather.is_none()) {
            return Err(berr(&self.label, format!("slab of {} slots, the block needs {}", slab.slots.len(), self.n_slots)));
        }
        std::mem::swap(&mut self.slots, &mut slab.slots);
        std::mem::swap(&mut self.tmp, &mut slab.tmp);
        std::mem::swap(&mut self.gather, &mut slab.gather);
        std::mem::swap(&mut self.held, &mut slab.held);
        Ok(())
    }

    /// The steps producing graph name `name` (a var `name` or its `~pre` / `~raw` states).
    fn steps_of(&self, name: &str) -> Vec<usize> {
        (0..self.steps.len()).filter(|&i| self.names[self.steps[i].var as usize].split('~').next() == Some(name)).collect()
    }

    /// Whether step `i` cuts the block in two: a dynamic step of a block that runs as graphs (every lane joins there).
    pub fn cuts(&self, i: usize) -> bool {
        !self.free_args && self.dynamic.contains(&(i as u32))
    }

    /// The first cut at or after step `i`, at most `hi`.
    pub fn next_cut(&self, i: usize, hi: usize) -> usize {
        if self.free_args {
            return hi;
        }
        self.dynamic.range(i as u32..).next().map_or(hi, |&d| (d as usize).min(hi))
    }

    /// The per-run arguments of `from` (the same program bound on another device).
    pub fn take_args(&mut self, from: &Self) {
        for &i in &from.dynamic {
            self.steps[i as usize].op = from.steps[i as usize].op.clone();
        }
    }

    pub(crate) fn make_dynamic(&mut self, i: usize) -> Result<()> {
        if !self.dynamic.contains(&(i as u32)) {
            if !self.graphs.is_empty() {
                return Err(berr(&self.label, format!("step {i} made dynamic after a graph capture (declare dynamic steps before the first run)")));
            }
            self.dynamic.insert(i as u32);
            // a unit with a dynamic step issues step by step, and so does the rest of its rotation chain
            if let Some(&u) = self.unit_of.get(i).filter(|&&u| u != NONE) {
                let chain = self.units[u as usize].chain;
                for (j, x) in self.units.iter_mut().enumerate() {
                    if j == u as usize || chain != NONE && x.chain == chain {
                        x.off = true;
                    }
                }
            }
        }
        Ok(())
    }

    /// The unit step `i` heads (an enabled unit starting at step `i`; a held chain's link only with the held
    /// buffers present).
    pub fn unit_at(&self, i: usize) -> Option<&Unit> {
        let u = self.units.get(*self.unit_of.get(i)? as usize)?;
        let held = matches!(u.kind, UnitKind::Grid { held: true, .. });
        (u.lo as usize == i && !u.off && (!held || self.held.is_some())).then_some(u)
    }

    /// Set the scalar of the constant op producing `name` (a per-position constant); the step becomes dynamic.
    pub fn set_scalar(&mut self, name: &str, value: f64) -> Result<()> {
        let idx: Vec<usize> = self.steps_of(name).into_iter().filter(|&i| matches!(self.steps[i].op, StepOp::AddConst(_) | StepOp::MultConst(_))).collect();
        if idx.len() != 1 {
            return Err(berr(&self.label, format!("set_scalar {name}: {} constant steps produce it", idx.len())));
        }
        let i = idx[0];
        self.make_dynamic(i)?;
        match &mut self.steps[i].op {
            StepOp::AddConst(c) | StepOp::MultConst(c) => *c = value,
            _ => {}
        }
        Ok(())
    }

    /// Set the rotation of the rotate op producing `name` to `k` (0 mod N/2 = a copy; else one of the steps the
    /// block was bound with in `dyn_rot`); the step becomes dynamic.
    pub fn set_rotation(&mut self, name: &str, k: i64) -> Result<()> {
        let idx: Vec<usize> = self.steps_of(name).into_iter().filter(|&i| matches!(self.steps[i].op, StepOp::Rotate { .. })).collect();
        if idx.len() != 1 {
            return Err(berr(&self.label, format!("set_rotation {name}: {} rotate steps produce it", idx.len())));
        }
        let half = (self.ring_n / 2) as i64;
        let g = if k.rem_euclid(half) == 0 {
            NONE
        } else if self.dyn_steps.contains(&k) {
            self.dyn_group
        } else {
            return Err(berr(&self.label, format!("set_rotation {name}: step {k} is not among the dynamic rotation keys {:?}", self.dyn_steps)));
        };
        let i = idx[0];
        self.make_dynamic(i)?;
        self.steps[i].op = StepOp::Rotate { k, g };
        Ok(())
    }

    /// Declare the step producing `name` dynamic without changing it (its arguments will change later).
    pub fn mark_dynamic(&mut self, name: &str) -> Result<()> {
        let idx = self.steps_of(name);
        if idx.is_empty() {
            return Err(berr(&self.label, format!("mark_dynamic {name}: no step produces it")));
        }
        for i in idx {
            self.make_dynamic(i)?;
        }
        Ok(())
    }
}

/// `Bound::plain`: per slot, the richest (lowest) level its writes land at when every step touching it is an
/// element-wise op (add, sub, plaintext add / product, constants, negate, times i; a ct x ct product reading it),
/// outside units other than plaintext product-adds, and no compiled prelude runs on it; else None.
fn plain_slots(steps: &[Step], units: &[Unit], unit_of: &[u32], pre: &[[bool; 2]], finishes: &[FinishStep], coeff_sums: &[CoeffSumStep], mult_sums: &[Vec<u32>], n: usize) -> Vec<Option<u32>> {
    let mut lv: Vec<Option<u32>> = vec![Some(u32::MAX); n];
    let bad = |lv: &mut Vec<Option<u32>>, s: u32| {
        if let Some(x) = lv.get_mut(s as usize) {
            *x = None;
        }
    };
    for (i, st) in steps.iter().enumerate() {
        let u = unit_of[i];
        let unit_ok = u == NONE || matches!(units[u as usize].kind, UnitKind::MultPtAdd { .. } | UnitKind::MultPtAddChain { .. } | UnitKind::Affine { .. } | UnitKind::MultIAdd { .. });
        let ew = matches!(st.op, StepOp::Add | StepOp::Sub | StepOp::AddPt(_) | StepOp::MultPt(_) | StepOp::AddConst(_) | StepOp::MultConst(_) | StepOp::Negate | StepOp::MultI);
        let prod = matches!(st.op, StepOp::Mult | StepOp::Square);
        match &st.op {
            StepOp::Finish { f } => finishes[*f as usize].ins.iter().chain(&finishes[*f as usize].outs).for_each(|&s| bad(&mut lv, s)),
            StepOp::CoeffSum { c } => coeff_sums[*c as usize].ins.iter().for_each(|&s| bad(&mut lv, s)),
            StepOp::MultSum { s } => mult_sums[*s as usize].iter().for_each(|&x| bad(&mut lv, x)),
            _ => {}
        }
        if !unit_ok || !(ew || prod) {
            for s in [st.out, st.a, st.b] {
                bad(&mut lv, s);
            }
            continue;
        }
        if pre[i][0] {
            // an operand-A prelude runs in place on `a` or into the output
            bad(&mut lv, st.out);
            bad(&mut lv, st.a);
        }
        if pre[i][1] {
            // B's run on a scratch copy, read from `b` by layout-specific kernels
            bad(&mut lv, st.b);
        }
        if prod {
            // a product's output is relinearized (key switching): only its operands may be plain
            bad(&mut lv, st.out);
            if st.inplace {
                bad(&mut lv, st.a);
            }
            continue;
        }
        if let Some(Some(l)) = lv.get_mut(st.out as usize) {
            *l = (*l).min(st.meta.level);
        }
    }
    lv
}

impl Program {
    /// `Bound::new`.
    pub fn bind<'a, W: DevWord, M: DevStrategy<W>>(&self, env: &BindEnv<'_, 'a>, routes: &Routes<'_, 'a, W, M>, store: &PtStore<'_, '_, W>) -> Result<Bound<'a, W>> {
        let mut b = Bound::new(self, env, routes)?;
        b.resolve_pts(store)?;
        Ok(b)
    }
}
