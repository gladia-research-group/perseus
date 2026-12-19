//! `replica`: which steps of a bound block the remote device runs on its replica lane (a second binding of the block
//! over a mirrored slab, Sylph's activation ownership), and the copies and cross-device waits that keeps exact.
//!
//! Placement: whole components move, never single steps (a ciphertext copy costs ~1 ms, a product ~0.09 ms: a
//! step-by-step greedy pays back its moves in copies). The movable steps of a region form weakly connected
//! components through their read-after-write edges (a unit stays whole); the largest are tried on the replica one
//! by one, each kept when a program-order simulation of the block on two in-order devices (this device's compute
//! stream, the replica's stream; every copy occupying the receiving stream for its level's bytes) finishes at least
//! `MIN_GAIN_MS` earlier. Stay on this device: finishes (their services split them
//! themselves), streamed-weight sums, dynamic steps, steps reading plaintexts the replica holds no copy of
//! (`pt_ok`: the plaintext mirror, PC_REPLICA_PT), refresh batches the remote lane already splits, refreshes whose
//! route the remote device does not hold. A finish counts on
//! both devices for half its cost.
//!
//! Exactness: each device has its own slot memory (`Slab`), every slot's current version is valid on a set of
//! devices. A step reading a slot whose version is only on the other device copies it first, on its own stream,
//! after the producer's event (read after write). Overwriting a slot on one device waits for the other device's
//! copies that read that slot since its last write there (write after read): a copy runs on the reader's stream, so
//! its step's event (recorded after the step, which comes after its copies) covers it. Within a device, stream order
//! covers everything. A region (the steps between two dynamic steps) forks the replica from compute at its start and
//! joins it at its end, so a captured segment never waits on an event outside it; a slot's validity survives a region
//! boundary (only the waits restart). The block's outputs (read by the driver) are copied back at its end.
//!
//! Ownership (PC_OWN): the outputs a finish or a split refresh batch refreshes on the remote device stay there too
//! (its services copy them into the replica's slots), so their version is valid on both devices after the step; the
//! replica's readers wait for the step's event, and the step waits for the replica's last access to those slots.
//! PC_REPLICA_PLACE=split: a component left whole is split by owner-computes (each group where its inputs live, a
//! widely read value weighted down): a norm's blocks normalized on their devices, its statistic (summed in halves by
//! PC_SUM_TREE, compile::tree) crossing once each way, the 2-device all-reduce.
use crate::bind::{Bound, StepOp, Unit, UnitKind, NONE};
use crate::schedule::rw;
use pc_gpu::bts::RouteKind;
use pc_gpu::matmul::pcmm::even_parts;
use pc_gpu::DevWord;

/// A component moves only if the simulated block finishes at least this much earlier (ms).
pub const MIN_GAIN_MS: f64 = 0.5;
/// The most devices of a run (this one and its helpers).
pub const MAX_DEVS: usize = 8;
/// Components tried per block (the largest first), and the smallest worth a try (ms).
const MAX_TRIES: usize = 160;
const MIN_COMP_MS: f64 = 2.0;

/// The replica plan of one block.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReplicaSched {
    /// 0 = this device (compute), d >= 1 = helper d's replica; a unit's steps all carry its first step's.
    pub dev: Vec<u8>,
    /// Per step (a unit: its first step): slots copied onto the step's device just before it, from another device,
    /// with the step whose event the copy waits for (the version's producer there; NONE = ordered already) and that
    /// device.
    pub copies: Vec<Vec<(u32, u32, u8)>>,
    /// Per step (a unit: its first step): steps of the other device whose events it waits for before running (write
    /// after read: the other device's copies of a slot this step overwrites), on top of its copies' waits.
    pub wait: Vec<Vec<u32>>,
    /// Record an event after this step (some step or copy of the other device waits for it).
    pub signal: Vec<bool>,
    /// Per step (a unit: its first step): ownership (PC_OWN), the output slots a finish or a split refresh batch
    /// leaves in a replica's slots too (its remote part's outputs, copied there on the remote device) and that device,
    /// valid on both devices after the step.
    pub own: Vec<Vec<(u32, u8)>>,
    /// Per unit: its members placed on both devices (PC_REPLICA_SPLITK), so they issue one by one, each its own step
    /// for the copies, waits and events.
    pub split_unit: Vec<bool>,
    /// PC_REPLICA_PARTS: the split units' members that stay batches, each on its device (`Bound::regroup`).
    pub parts: Vec<Unit>,
    /// PC_REPLICA_DUP: per step, the helpers that run it too, each on its own copy of the inputs (a bit each): a batch of
    /// rotations several devices read, cheaper run twice than copied.
    pub dup: Vec<u8>,
    /// Per such step (a unit: its first step) and helper: what the helper waits for before it.
    pub dup_wait: std::collections::BTreeMap<(u32, u8), Vec<u32>>,
    /// The ids (`dup_id`) some copy or step waits for.
    pub dup_signal: std::collections::BTreeSet<u32>,
    /// PC_REPLICA_DMA: the copies between the devices as operations of their own (id = the block's steps + index),
    /// issued early on the receiver's copy stream (DMA over the bus while both devices compute); a step's `wait` names
    /// the copies it reads.
    pub xc: Vec<XCopy>,
    /// PC_REPLICA_DMA: per step, the copies (indices into `xc`) issued just before it.
    pub early: Vec<Vec<u32>>,
    /// Slots copied back onto this device at the block's end (outputs whose version is on a replica only), with
    /// their producers and that replica's device.
    pub out_copies: Vec<(u32, u32, u8)>,
    /// PC_ISSUE_ORDER=sim: the order the host issues the block in: its issue groups (first step, end) and early copies
    /// (the block's steps + index, 0), every device's groups in program order, the devices merged by the static model's
    /// start times (`issue_merge`); empty = program order.
    pub order: Vec<(u32, u32)>,
    /// With `order`, per entry: for a group of this device, how much of the time its link to the other devices is idle
    /// (of the run but its last twentieth) has passed when its next group starts; below 0 for the other entries.
    pub pace: Vec<f32>,
    pub moved: usize,
    pub n_copies: usize,
    /// Static-model ms: one device, the two-device estimate; the placement simulation with nothing moved and with the
    /// chosen components (`saving_ms` = their difference).
    pub one_ms: f64,
    pub two_ms: f64,
    pub base_ms: f64,
    pub saving_ms: f64,
    /// PC_REPLICA_LOG: one device, and this placement, simulated with the traced costs (PC_REPLICA_TRACED).
    pub traced_ms: [f64; 2],
    /// PC_REPLICA_PLACE: the owner-computes placement's simulated block (ms, 0 = not tried) and whether it was taken
    pub owner_ms: f64,
    pub owner: bool,
    /// PC_SCHED2: the hinted placement's simulated block (ms, 0 = no hints) and whether it was taken (else the
    /// components' placement on the same order simulated faster)
    pub hint_ms: f64,
    pub hint: bool,
}

/// The id of step `i` as helper `d` runs it beside its own device (`ReplicaSched::dup`).
pub fn dup_id(i: u32, d: u8) -> u32 {
    1 << 31 | u32::from(d) << 24 | i
}

/// `dup_id`'s (step, helper).
pub fn dup_of(q: u32) -> Option<(u32, u8)> {
    (q != NONE && q >> 31 == 1).then_some((q & 0xff_ffff, (q >> 24 & 0x7f) as u8))
}

impl ReplicaSched {
    pub fn on_replica(&self, i: usize) -> bool {
        self.dev.get(i).is_some_and(|&d| d >= 1)
    }
    /// The devices with steps among `lo..hi` (bit d: helper d's replica).
    pub fn used(&self, lo: usize, hi: usize) -> u32 {
        self.dev[lo..hi].iter().filter(|&&d| d > 0).fold(0, |m, &d| m | 1 << d) | self.dup[lo..hi].iter().fold(0, |m, &d| m | u32::from(d))
    }
    /// The devices whose copy streams the copies issued before steps `lo..hi` use (bit 0: this device's).
    pub fn copying(&self, lo: usize, hi: usize) -> bool {
        self.early.get(lo..hi).is_some_and(|v| v.iter().any(|c| !c.is_empty()))
    }
    /// Where id `q` (a step, or a copy: steps + index) is issued: a step at its index, a copy just before step `at`.
    pub fn pos(&self, q: u32) -> usize {
        let n = self.dev.len();
        if let Some((i, _)) = dup_of(q) {
            i as usize
        } else if (q as usize) < n {
            q as usize
        } else {
            self.xc.get(q as usize - n).map_or(usize::MAX, |c| c.at as usize)
        }
    }
}

/// A copy between the devices issued early (PC_REPLICA_DMA): slot `slot` of device `from` into the same slot of
/// device `to`, on `to`'s copy stream, after the ids `waits` (steps or copies: the version's producer, the receiver's
/// accesses of the slot's old content), just before step `at`; its event orders the steps that read it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XCopy {
    pub slot: u32,
    pub from: u8,
    pub to: u8,
    pub waits: Vec<u32>,
    pub at: u32,
    /// its time on the bus (ms, static model)
    pub ms: f64,
}

/// PC_OWN_LAZY (with ownership; on by default: faster on Llama and Gemma, even elsewhere; `0` / `off` off): an owned output (a finish's or a split refresh
/// batch's remote part) lives on the remote device only: the remote services skip copying it back here, the replica
/// plan copies it over (after the owning step's event) where this device reads it.
pub fn own_lazy() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| own() && crate::lanes::default_on("PC_OWN_LAZY"))
}

/// PC_REPLICA_LOCAL (with the replica lane; on by default: faster on Llama and Gemma, even elsewhere; `0` / `off` off):
/// the placement tries, among components of
/// equal cost, those whose inputs are already on the remote device (owned outputs) first.
pub fn local_first() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::lanes::default_on("PC_REPLICA_LOCAL"))
}

/// PC_REPLICA_UNIT_SPLIT=1 (with the replica lane; default off until an A/B wins): the placement simulation counts a
/// split refresh batch's members per device as the remote lane splits it (an odd batch: one more here), so a lone
/// refresh beside it can move there.
pub fn unit_split() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| matches!(std::env::var("PC_REPLICA_UNIT_SPLIT").as_deref().map(str::trim), Ok("1") | Ok("on")))
}

/// PC_REPLICA_DMA (with the replica lane, on by default; `0` / `off` off): copies between the devices on copy
/// streams, issued as soon as their version exists.
pub fn dma() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !matches!(std::env::var("PC_REPLICA_DMA").as_deref().map(str::trim), Ok("0") | Ok("off")))
}

/// With PC_REPLICA_DMA, the placement simulates the copy engines (copies off the compute streams); PC_DMA_PLACE=0 keeps
/// the copies occupying the receiver (the placement without DMA).
pub fn dma_place() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !matches!(std::env::var("PC_DMA_PLACE").as_deref().map(str::trim), Ok("0") | Ok("off")))
}

/// Device time of a step (ms, n32): the Llama prefill profile's averages per kind (a finish ~11.7 ms per output
/// refreshed; refreshes ~11.9 ms; products 0.09, key switches 0.06, rescales 0.03, element-wise ~0.01).
pub(crate) fn cost<W: DevWord>(b: &Bound<'_, W>, i: usize) -> f64 {
    cost_as(b, i, traced())
}

/// A sum of products relinearized once: 0.2 ms for two products, 0.84 for sixteen (medians of a traced Llama step).
fn mult_sum_ms<W: DevWord>(b: &Bound<'_, W>, s: u32) -> f64 {
    0.11 + 0.046 * b.mult_sums.get(s as usize).map_or(2, |x| x.len() / 2) as f64
}

fn cost_as<W: DevWord>(b: &Bound<'_, W>, i: usize, traced: bool) -> f64 {
    if crate::lanes::fine_cost() {
        if let Some(ms) = traced.then(|| traced_cost(b, i)).flatten().or_else(|| measured_cost(b, i)) {
            return ms;
        }
    }
    match &b.steps[i].op {
        StepOp::Finish { f } => 11.7 * b.finishes.get(*f as usize).map_or(1, |fs| fs.outs.len().max(1)) as f64,
        // a refresh: ~11.9 ms on the dense route (Llama's complex payloads), ~7.5 ms a single on the others, a complex
        // pair ~10 ms (5 per step)
        StepOp::Bootstrap { kind, .. } => match b.unit_of.get(i).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize].kind) {
            Some(UnitKind::Pair { .. }) => 5.0,
            _ if matches!(kind, RouteKind::Dense) => 11.9,
            _ => 7.5,
        },
        StepOp::CoeffSum { .. } => 0.5,
        StepOp::Rotate { g, .. } if *g == NONE => 0.005,
        StepOp::Rotate { .. } | StepOp::Conjugate { .. } => 0.058,
        StepOp::Mult | StepOp::Square | StepOp::MultRescale { .. } => 0.09,
        StepOp::MultSum { s } => mult_sum_ms(b, *s),
        StepOp::RotateSum { l, .. } => 0.06 * (b.step_lists.get(*l as usize).map_or(1, |v| v.len()) as f64 + 1.0),
        StepOp::Rescale => 0.029,
        StepOp::MultPt(_) | StepOp::AddPt(_) => 0.011,
        _ => 0.008,
    }
}

/// Device times (ms, n32, one GPU's compute stream, decode): a StC-first refresh of a real payload 10.75, 9.77 with one
/// raise prime dropped and 0.49 less per further one, of a complex payload 15.1 less 0.86 per dropped prime; the
/// shipped order 13.5; SPRU 5.43 less 0.27; SparseB 8.8 (256 slots) or 9.36 (512) less 0.47, 15.2 at 16384; a weight sum linear in the levels left (32 terms: 0.86 at level 24,
/// 0.18 at 48). A key switch by its level (0.13 at level 24, 0.055 at 48), half in a batch (a rotation grid, a pair);
/// a hoisted rotation sum 1 + 0.18 per term of one; a relinearized product about one and a half.
fn measured_cost<W: DevWord>(b: &Bound<'_, W>, i: usize) -> Option<f64> {
    let st = &b.steps[i];
    match &st.op {
        StepOp::Bootstrap { kind, route, .. } if b.unit_of.get(i).is_none_or(|&u| u == NONE) => Some(match kind {
            RouteKind::StcFirst if !route.real => 15.1 - 0.86 * f64::from(route.raise_drop),
            RouteKind::StcFirst if route.raise_drop == 0 => 10.75,
            RouteKind::StcFirst => 10.26 - 0.487 * f64::from(route.raise_drop),
            RouteKind::Spru { .. } => 5.43 - 0.27 * f64::from(route.raise_drop),
            RouteKind::Sparse(n) => (if *n <= 256 { 8.8 } else if *n <= 1024 { 9.36 } else { 15.2 }) - 0.467 * f64::from(route.raise_drop),
            RouteKind::Dense => 13.5,
        }),
        StepOp::CoeffSum { c } => {
            let n = b.coeff_sums.get(*c as usize).map_or(32, |c| c.ins.len()) as f64 / 32.0;
            Some(n * (0.03 + 0.0279 * (54.0 - f64::from(st.meta.level)).max(1.0)))
        }
        StepOp::Rotate { g, .. } if *g == NONE => None,
        StepOp::Rotate { .. } | StepOp::Conjugate { .. } => {
            let batch = b.unit_of.get(i).filter(|&&u| u != NONE).is_some_and(|&u| !b.units[u as usize].off && b.units[u as usize].hi - b.units[u as usize].lo > 1);
            Some(key_switch_ms(st.meta.level) * if batch { 0.5 } else { 1.0 })
        }
        StepOp::RotateSum { l, .. } => Some(key_switch_ms(st.meta.level) * (1.0 + 0.18 * b.step_lists.get(*l as usize).map_or(1, |v| v.len()) as f64)),
        StepOp::Mult | StepOp::Square | StepOp::MultRescale { .. } => Some(0.085 + 0.0035 * (42.0 - f64::from(st.meta.level)).max(0.0)),
        _ => None,
    }
}

/// PC_REPLICA_TRACED=1 (with the fine costs, PC_REPLICA_COST; default off until an A/B wins): the steps a traced decode token took longer over than `measured_cost` has
/// them (medians of the token's launches): products (a relinearized product with its rescale 0.19 up to level 30,
/// then 0.12 falling to 0.08; without it 0.094 at level 50 to 0.15 at 32), a sum of products as `mult_sum_ms`,
/// a grid's rotation 0.62 of a key switch, a lone rotation added onto a sum a whole one, a fused element-wise pass
/// 0.04 whatever it holds, an add 0.015; K-batches as `FOLLOW` has them.
fn traced_cost<W: DevWord>(b: &Bound<'_, W>, i: usize) -> Option<f64> {
    let st = &b.steps[i];
    let below = |l: f64| (l - f64::from(st.meta.level)).max(0.0);
    let unit = b.unit_of.get(i).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]).filter(|u| !u.off);
    let members = unit.map_or(1, |u| u.hi - u.lo) as f64;
    let batch = if unit.is_some_and(one_recipe) { (1.0 + FOLLOW * (members - 1.0)) / members } else { 1.0 };
    Some(match (&st.op, unit.map(|u| &u.kind)) {
        (_, Some(UnitKind::Affine { .. })) => 0.04 / members,
        (StepOp::MultRescale { .. }, _) => batch * if st.meta.level <= 30 { 0.19 } else { 0.08 + 0.004 * below(42.0) },
        (StepOp::Mult, _) => batch * (0.094 + 0.003 * below(50.0)),
        (StepOp::Square, _) => batch * (0.082 + 0.0066 * below(40.0)),
        (StepOp::MultSum { s }, _) => mult_sum_ms(b, *s),
        (StepOp::Rotate { g, .. }, _) if *g == NONE => return None,
        (StepOp::Rotate { .. } | StepOp::Conjugate { .. }, k) => {
            key_switch_ms(st.meta.level)
                * match k {
                    Some(UnitKind::Grid { .. }) if batch == 1.0 && members > 1.0 => 0.62,
                    Some(UnitKind::RotAcc { gal, .. }) if gal.len() > 1 => 0.5,
                    _ => batch,
                }
        }
        (StepOp::RotateSum { l, .. }, _) => batch * key_switch_ms(st.meta.level) * (1.0 + 0.18 * b.step_lists.get(*l as usize).map_or(1, |v| v.len()) as f64),
        (StepOp::Add | StepOp::Sub, None) => 0.015,
        _ => return None,
    })
}

/// What each further member of a K-batch takes, of one launched alone (traced: four rotation sums 2.95 of one).
const FOLLOW: f64 = 0.65;

/// A K-batch of one recipe, its members mutually independent: products, rotation sums, one-step rotation grids.
fn one_recipe(u: &Unit) -> bool {
    !u.off && u.chain == NONE && u.hi - u.lo >= 2 && match &u.kind {
        UnitKind::Mult { .. } | UnitKind::RotateSum { .. } => true,
        UnitKind::Grid { steps, fresh: true, held: false, .. } => steps.len() == 1,
        _ => false,
    }
}

/// PC_REPLICA_PARTS=1 (with the placement search; default off until an A/B wins): the members of any K-batch of one
/// recipe (`one_recipe`) are placed apart, and those that follow one another on one device still launch as one batch
/// (`ReplicaSched::parts`); off: a product batch placed on two devices launches one by one, any other stays whole.
pub fn parts_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| matches!(std::env::var("PC_REPLICA_PARTS").as_deref().map(str::trim), Ok("1") | Ok("on")))
}

/// The K-batch of one recipe step `i` is in.
fn recipe<'b, W: DevWord>(b: &'b Bound<'_, W>, i: usize) -> Option<&'b Unit> {
    b.unit_of.get(i).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]).filter(|u| one_recipe(u))
}

/// The same, when its members are placed apart (`parts_on`).
fn parted<'b, W: DevWord>(b: &'b Bound<'_, W>, i: usize) -> Option<&'b Unit> {
    recipe(b, i).filter(|_| parts_on())
}

/// Step `i`'s time launched alone, whatever batch of one recipe it is in.
fn cost_alone<W: DevWord>(b: &Bound<'_, W>, i: usize, traced: bool) -> f64 {
    let c = cost_as(b, i, traced);
    let Some(u) = recipe(b, i) else { return c };
    let k = f64::from(u.hi - u.lo);
    match &u.kind {
        _ if traced => c * k / (1.0 + FOLLOW * (k - 1.0)),
        // `measured_cost` halves a rotation in any batch, and no other
        UnitKind::Grid { .. } => 2.0 * c,
        _ => c,
    }
}

/// The members `lo..hi` of unit `u` as a batch of their own.
fn part(u: &Unit, lo: usize, hi: usize) -> Unit {
    let (a, z) = (lo - u.lo as usize, hi - u.lo as usize);
    let kind = match &u.kind {
        UnitKind::Mult { b, rs } => UnitKind::Mult { b: b.get(a..z).map_or(vec![], <[u32]>::to_vec), rs: *rs },
        UnitKind::Grid { steps, g, fresh, held, .. } => UnitKind::Grid { steps: steps.clone(), g: *g, at: (0..z - a).map(|c| (c as u8, 0)).collect(), fresh: *fresh, held: *held },
        k => k.clone(),
    };
    Unit { lo: lo as u32, hi: hi as u32, ins: u.ins[a..z].to_vec(), kind, chain: NONE, off: false }
}

fn traced() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_REPLICA_TRACED").is_ok_and(|v| v.trim() == "1"))
}

/// One key switch at a level (ms, n32).
fn key_switch_ms(level: u32) -> f64 {
    0.052 + 0.0029 * (48.0 - f64::from(level)).max(0.0)
}

/// The steps as issue groups: a unit's steps together, others alone ([lo, hi)).
fn groups<W: DevWord>(b: &Bound<'_, W>) -> Vec<(usize, usize)> {
    let n = b.steps.len();
    let mut g = vec![];
    let mut i = 0;
    while i < n {
        let hi = match b.unit_of.get(i).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]) {
            // PC_REPLICA_SPLITK: a batch of products is no group (its members, often of different heads, would glue
            // the heads' work into one component); members placed on both devices issue one by one
            Some(u) if splitk() && matches!(u.kind, UnitKind::Mult { .. }) || parted(b, i).is_some() => i + 1,
            Some(u) => u.hi as usize,
            None => i + 1,
        }
        .max(i + 1);
        g.push((i, hi));
        i = hi;
    }
    g
}

/// PC_REPLICA_SPLITK (on by default; `0` / `off` off): product batches may be split between the devices by the replica's
/// placement (a head's work on either device: Cerium's head ownership).
pub fn splitk() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !matches!(std::env::var("PC_REPLICA_SPLITK").as_deref().map(str::trim), Ok("0") | Ok("off")))
}

/// The slots a group reads from outside it and the slots it writes.
fn group_rw<W: DevWord>(b: &Bound<'_, W>, (lo, hi): (usize, usize), ns: usize) -> (Vec<u32>, Vec<u32>) {
    let (mut reads, mut writes): (Vec<u32>, Vec<u32>) = (vec![], vec![]);
    for j in lo..hi {
        let (r, w) = rw(b, &b.steps[j]);
        for s in r {
            if !writes.contains(&s) && !reads.contains(&s) && (s as usize) < ns {
                reads.push(s);
            }
        }
        for s in w {
            if !writes.contains(&s) && (s as usize) < ns {
                writes.push(s);
            }
        }
    }
    (reads, writes)
}

/// The level of slot `s` after the steps `lo..hi` (one of which writes it).
fn written_level<W: DevWord>(b: &Bound<'_, W>, (lo, hi): (usize, usize), s: u32) -> u32 {
    (lo..hi).rev().find(|&j| b.steps[j].out == s).map_or(b.steps[lo].meta.level, |j| b.steps[j].meta.level)
}

/// The groups of a block and what the placement simulations read of them.
#[derive(Clone, Copy)]
struct Groups<'g> {
    gs: &'g [(usize, usize)],
    grw: &'g [(Vec<u32>, Vec<u32>)],
    /// each group's device time (ms)
    gc: &'g [f64],
    /// the output slots a group leaves on a helper (ownership), and which
    gown: &'g [Vec<(u32, u8)>],
    /// a finish's or a split refresh batch's share per device (empty: the group runs on one device)
    share: &'g [Vec<f64>],
    /// a copy's time (ms) of the value a slot comes into the block with, and of each slot a group writes (`grw`'s
    /// order): by the level the value is at; and whether a group starts a region (a dynamic step)
    icp: &'g [f64],
    gwc: &'g [Vec<f64>],
    gdyn: &'g [bool],
    /// PC_REPLICA_DUP: the groups that may run on every device reading them, and each one's readers (groups)
    fan: &'g [bool],
    readers: &'g [Vec<u32>],
    /// PC_STREAM_HELD: the weight rows a group reads, the device that keeps them already (NO_HOME: none yet), and the
    /// rows of this block each device has room for
    srows: &'g [u32],
    home: &'g [u8],
    room: [u32; MAX_DEVS],
    /// PC_STREAM_HELD=block: the first of the devices a group's rows may be kept on (NO_HOME: any; empty: not so)
    base: &'g [u8],
    /// Per group, the block outputs it writes last (copied to this device as soon as they exist; empty: not modelled)
    outs: &'g [Vec<u32>],
    /// `parts_on`: the groups that join the launch of the one before them when both are on one device (empty: none)
    mate: &'g [bool],
    /// Per slot, the devices its value is on when the block starts (a bit each; empty: this device only): PC_KV_HOMES'
    /// K/V states kept on a helper (`Bound::slot_home`)
    v0: &'g [u8],
    ns: usize,
    devs: usize,
}

impl Groups<'_> {
    /// A digest of everything `search` reads.
    fn digest(&self, mv: &[bool], owner: &[u8], starts: &[Vec<u8>], lists: &[Vec<(f64, Vec<usize>)>]) -> u128 {
        use std::hash::{Hash, Hasher};
        let Groups { gs, grw, gc, gown, share, icp, gwc, gdyn, fan, readers, srows, home, room, base, outs, mate, v0, ns, devs } = *self;
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // the runtime's switches: the cost model reads some
        let skip = ["_DIR", "_LOG", "_DUMP", "_CHECK"];
        // these say when the host's copies go and what is traced
        let apart = ["PC_TL", "PC_KV_SPREAD", "PC_KV_WINDOW"];
        let mut switches: Vec<(String, String)> = std::env::vars().filter(|(k, _)| k.starts_with("PC_") && !skip.iter().any(|x| k.ends_with(x)) && !apart.iter().any(|x| k.starts_with(x))).collect();
        switches.sort();
        // SEARCH_VERSION: raised with any change to the search or its cost model
        const SEARCH_VERSION: u64 = 3;
        let half = |seed: u64| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (seed, SEARCH_VERSION, &switches).hash(&mut h);
            (gs, grw, bits(gc), gown, gdyn, fan, readers, srows, home, room).hash(&mut h);
            (bits(icp), outs, ns, devs, mv, owner, starts, share.len()).hash(&mut h);
            share.iter().chain(gwc).for_each(|v| bits(v).hash(&mut h));
            lists.iter().flatten().for_each(|(v, ks)| (v.to_bits(), ks).hash(&mut h));
            if !mate.is_empty() {
                mate.hash(&mut h);
            }
            if !base.is_empty() {
                base.hash(&mut h);
            }
            if !v0.is_empty() {
                v0.hash(&mut h);
            }
            u128::from(h.finish())
        };
        half(1) << 64 | half(2)
    }
}

const NO_HOME: u8 = u8::MAX;

/// PC_KV_HOMES: per slot, the devices its value is on when the block starts (`Groups::v0`): a K/V state a helper
/// keeps (`Bound::slot_home`) there only, or there and here under PC_REPLICA_CHECK (the check reruns the helpers' steps
/// here, on this device's copy); every other slot here. Empty without such states.
fn slot_valid0<W: DevWord>(b: &Bound<'_, W>, ns: usize, devs: usize) -> Vec<u8> {
    let homed: Vec<(usize, u8)> = b.slot_home.iter().filter(|&&(s, d)| (s as usize) < ns && (d as usize) < devs).map(|&(s, d)| (s as usize, d)).collect();
    if homed.is_empty() {
        return vec![];
    }
    let mut v = vec![1u8; ns];
    let here = if crate::replay::replica_check() { 1 } else { 0 };
    for (s, d) in homed {
        v[s] = here | 1 << d;
    }
    v
}

/// PC_KV_HOMES: the groups of a q.K^T step (a `_qkt~` name: the shape-named step) whose inputs derive from the K/V
/// states of one helper only (`Bound::slot_home`; with any number of values that derive from none, the query) run on that
/// helper: home there, not movable. Each helper's bucket products and its sum of their scores; the sums' sum (several
/// helpers' values) is placed as any other group.
/// PC_KV_VHOMES: output slot `s` stays on the helper that writes it (not copied back here; under PC_REPLICA_CHECK it is).
fn kept_there<W: DevWord>(b: &Bound<'_, W>, s: u32) -> bool {
    !crate::replay::replica_check() && b.slot_keep.iter().any(|h| h.0 == s)
}

fn kv_homes_pin<W: DevWord>(b: &Bound<'_, W>, gs: &[(usize, usize)], grw: &[(Vec<u32>, Vec<u32>)], home: &mut Vec<u8>, mv: &mut [bool], ns: usize, devs: usize) {
    if home.is_empty() {
        *home = vec![NO_HOME; gs.len()];
    }
    // per slot: the helpers whose states its current version derives from (a bit each)
    let mut tag = vec![0u8; ns];
    for &(s, d) in b.slot_home.iter().filter(|&&(s, d)| (s as usize) < ns && (d as usize) < devs) {
        tag[s as usize] = 1 << d;
    }
    // PC_KV_VHOMES: the outputs a helper writes and keeps (its V states), and the sums of its states in P.V's sub-step
    let keep: Vec<(u32, u8)> = b.slot_keep.iter().copied().filter(|&(s, d)| (s as usize) < ns && (d as usize) < devs && d > 0).collect();
    let vh = !keep.is_empty();
    let named = |j: usize, part: &str| b.names.get(b.steps[j].var as usize).is_some_and(|nm| nm.contains(part));
    let mut pinned = [0usize; MAX_DEVS];
    for (k, &(lo, hi)) in gs.iter().enumerate() {
        let t = grw[k].0.iter().fold(0u8, |a, &s| a | tag[s as usize]);
        // every input from a helper's states (before this group's writes retag an in-place output)
        let own = grw[k].0.iter().all(|&s| tag[s as usize] != 0);
        for &s in &grw[k].1 {
            tag[s as usize] = t;
        }
        if home[k] != NO_HOME {
            continue;
        }
        // a group that writes a state a helper keeps runs there; a q.K^T (P.V under PC_KV_VHOMES) group on the states
        // of one helper only runs there
        let kd = grw[k].1.iter().find_map(|&s| keep.iter().find(|x| x.0 == s).map(|x| x.1));
        // (P.V's: only a sum of the helper's own states, not the partial sums' additions here)
        let d = kd.or_else(|| (t.count_ones() == 1 && ((lo..hi).all(|j| named(j, "_qkt~")) || vh && own && (lo..hi).all(|j| named(j, "_softmaxv_gp~")))).then(|| t.trailing_zeros() as u8));
        if let Some(d) = d {
            home[k] = d;
            mv[k] = false;
            pinned[d as usize] += hi - lo;
        }
    }
    let mut pulled = 0usize;
    // PC_KV_PULL=0: no pull (the search places those groups)
    let pull = !matches!(std::env::var("PC_KV_PULL").as_deref().map(str::trim), Ok("0") | Ok("off"));
    if vh && pull {
        // PC_KV_VHOMES: a movable group (no refresh) whose readers are all pinned to one helper runs there too (the V
        // masks' products of its states, the scores' rotations for its classes): one copy of their input goes there
        let mut writer = vec![usize::MAX; ns];
        let mut rd: Vec<Vec<usize>> = vec![vec![]; gs.len()];
        for (k, (r, w)) in grw.iter().enumerate() {
            for &s in r {
                let p = writer[s as usize];
                if p != usize::MAX && p != k && !rd[p].contains(&k) {
                    rd[p].push(k);
                }
            }
            for &s in w {
                writer[s as usize] = k;
            }
        }
        for k in (0..gs.len()).rev() {
            let (lo, hi) = gs[k];
            if home[k] != NO_HOME || !mv[k] || rd[k].is_empty() || (lo..hi).any(|j| matches!(b.steps[j].op, StepOp::Bootstrap { .. })) {
                continue;
            }
            let d0 = home[rd[k][0]];
            if d0 != NO_HOME && d0 > 0 && rd[k].iter().all(|&x| home[x] == d0) {
                home[k] = d0;
                mv[k] = false;
                pinned[d0 as usize] += hi - lo;
                pulled += hi - lo;
            }
        }
    }
    if std::env::var_os("PC_REPLICA_LOG").is_some() {
        eprintln!("[replica] {}: K/V states kept on helpers {} (written and kept {}), steps pinned per device {:?} ({} pulled to their readers)", b.label, b.slot_home.len(), keep.len(), &pinned[..devs], pulled);
    }
}
/// PC_STREAM_HELD=block:w: the rows a block may take on a device beyond its even share.
pub const HELD_SPARE: u32 = 96;
/// What a weight row beyond a device's room costs a placement (ms): more than computing its term elsewhere saves.
const ROW_OVER_MS: f64 = 0.05;

/// PC_STREAM_HELD: each device keeps the streamed weight rows its own sums read after their first upload, every row on
/// one device: this device's share of them (`1` / `on` = the devices alike; `auto` = what its memory has room for beside
/// the rest of the session, the devices alike at most; `block` = block b's on device b mod devices, the other layers' on
/// every device: for a step whose tokens run one block apart), None = off (weight frames).
pub fn held_share(devs: usize) -> Option<f64> {
    let even = 1.0 / devs.max(1) as f64;
    match std::env::var("PC_STREAM_HELD").ok()?.trim() {
        "" | "0" | "off" => None,
        "1" | "on" => Some(even),
        _ if held_block() => Some(even),
        "auto" => (devs > 1).then(|| f64::from_bits(AUTO_SHARE.load(std::sync::atomic::Ordering::Relaxed)).min(even)),
        v => v.parse::<f64>().ok().map(|s| if devs < 2 { 1.0 } else { s.clamp(0.0, 1.0) }),
    }
}

/// PC_STREAM_HELD=block (`block:w`: w devices share a block's rows, the next block's on the next w): w.
fn block_width() -> Option<usize> {
    let v = std::env::var("PC_STREAM_HELD").ok()?;
    let w = v.trim().strip_prefix("block")?;
    if w.is_empty() { Some(1) } else { w.strip_prefix(':')?.parse().ok().filter(|&w| w > 0) }
}
pub fn held_block() -> bool {
    block_width().is_some()
}

/// PC_STREAM_HELD=block: the first device that keeps linear `name` (`b<block>.<part>`) and how many share it (None: every
/// device that reads it).
pub fn block_home(name: &str, devs: usize) -> Option<(u8, u8)> {
    let w = block_width()?.min(devs.max(1));
    name.strip_prefix('b')?.split_once('.')?.0.parse::<usize>().ok().map(|b| ((b % (devs / w).max(1) * w) as u8, w as u8))
}

static AUTO_SHARE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x3FF0_0000_0000_0000); // 1.0

/// PC_STREAM_HELD=auto: this device's share, found when the session's memory is laid out.
pub fn held_auto() -> bool {
    std::env::var("PC_STREAM_HELD").is_ok_and(|v| v.trim() == "auto")
}
pub fn set_auto_share(s: f64) {
    AUTO_SHARE.store(s.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// PC_HELD_POOL=1 (with PC_STREAM_HELD): the room is pooled over the blocks instead of one share of each: a block that is
/// mostly weight sums (a model's output layer) has its rows shared alike, the others a little less of this device.
pub fn held_pool() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_HELD_POOL").is_ok_and(|v| v.trim() == "1"))
}

/// This device's share of a block's rows, by their number, where it is not `held_share` (`pool_rooms`).
static SHARES: std::sync::Mutex<std::collections::BTreeMap<u32, f64>> = std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Whether a program is mostly streamed weight sums (a model's output layer): more time in them than in its refreshes
/// and key switches, by the averages of `cost`.
pub fn mostly_sums(p: &crate::program::Program) -> bool {
    use crate::program::Kind;
    let (mut sums, mut rest) = (0.0, 0.0);
    for m in p.ops.iter().flat_map(|o| o.members()) {
        match &m.kind {
            Kind::CoeffSum { .. } => sums += 0.3,
            Kind::Bootstrap(_) | Kind::Finish { .. } => rest += 9.0,
            Kind::Rotate(_) | Kind::Conjugate | Kind::Mult | Kind::Square | Kind::MultRescale { .. } => rest += 0.1,
            Kind::RotateSum(_) => rest += 0.25,
            _ => rest += 0.01,
        }
    }
    sums > rest
}

/// PC_HELD_POOL: `blocks` = the rows of each block and whether it is mostly weight sums, under the share as it is now.
pub fn pool_rooms(blocks: &[(u32, bool)], devs: usize) {
    let mut g = SHARES.lock().unwrap_or_else(|e| e.into_inner());
    g.clear();
    let Some(s) = held_share(devs).filter(|_| held_pool() && devs > 1) else { return };
    let even = 1.0 / devs as f64;
    let of = |w: bool| blocks.iter().filter(|b| b.1 == w).map(|b| f64::from(b.0)).sum::<f64>();
    let (heavy, light) = (of(true), of(false));
    let rest = (s * (heavy + light) - even * heavy) / light;
    if s < even && heavy > 0.0 && light > 0.0 && rest > 0.0 {
        g.extend(blocks.iter().map(|&(rows, w)| (rows, if w { even } else { rest })));
    }
}

/// The rows of a block of `rows` each device has room for.
pub fn held_room(rows: u32, devs: usize) -> [u32; MAX_DEVS] {
    let mut room = [u32::MAX; MAX_DEVS];
    if held_block() {
        return room;
    }
    let own = SHARES.lock().unwrap_or_else(|e| e.into_inner()).get(&rows).copied();
    if let Some(s) = held_share(devs).map(|s| own.unwrap_or(s)) {
        let part = |x: f64| ((f64::from(rows) * x / 32.0).ceil() * 32.0) as u32;
        room[0] = part(s);
        room[1..devs].iter_mut().for_each(|r| *r = part((1.0 - s) / (devs - 1) as f64));
    }
    room
}

impl Groups<'_> {
    /// The rows of the weight sums without a home on each device.
    fn rows(&self, on: &[u8]) -> [u32; MAX_DEVS] {
        let mut n = [0u32; MAX_DEVS];
        for (k, &r) in self.srows.iter().enumerate().filter(|(k, &r)| r > 0 && self.home[*k] == NO_HOME) {
            n[on[k] as usize] += r;
        }
        n
    }
    /// Placement `on`, the weight sums whose rows have a home there; the rows each device reads beyond its room, in ms.
    fn over(&self, on: &[u8]) -> f64 {
        self.rows(on).iter().zip(&self.room).map(|(&a, &b)| f64::from(a.saturating_sub(b))).sum::<f64>() * ROW_OVER_MS
    }
    fn at(&self, k: usize, on: &[u8]) -> usize {
        match self.home.get(k) {
            Some(&h) if h != NO_HOME => h as usize,
            _ => on[k] as usize,
        }
    }
}

/// PC_REPLICA_DUP (with the placement search; on by default, `0` / `off` off).
/// PC_REPLICA_FOLLOW: 0 off (default), 1 kept when no slower in the simulation, 2 always, 3 always where whole chains
/// moved.
fn follow_mode() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_REPLICA_FOLLOW").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

fn dup_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::lanes::default_on("PC_REPLICA_DUP"))
}

/// PC_REPLICA_COPYQ (with the placement search; on by default, `0` / `off` off): copies onto a device are issued in the
/// order their readers come, as the search counts them; off: each as soon as its version exists, so a run of block
/// inputs read much later can hold the link while a step waits for a copy behind them.
fn copies_in_order() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::lanes::default_on("PC_REPLICA_COPYQ"))
}

/// PC_REPLICA_OUTS (with the placement search; on by default, `0` / `off` off): a block output a helper computes is
/// copied back as soon as it exists, and the search counts that copy; off: all of them one after another at the block's end.
fn outs_early() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::lanes::default_on("PC_REPLICA_OUTS"))
}

/// The devices each group runs on (a bit each) under placement `on`: a group of `fan` where its readers run.
fn runs_on(g: &Groups<'_>, on: &[u8]) -> Vec<u8> {
    let mut m: Vec<u8> = (0..on.len()).map(|k| 1 << g.at(k, on)).collect();
    for k in (0..on.len()).rev() {
        if g.fan[k] {
            m[k] = g.readers[k].iter().fold(0, |a, &x| a | m[x as usize]);
        }
    }
    m
}

/// Each group's readers of what it writes, and the groups to run on every device that reads them: key switches of one
/// value with several outputs, and element-wise steps on those, whose outputs take twice the time to copy.
fn fans<W: DevWord>(b: &Bound<'_, W>, gs: &[(usize, usize)], grw: &[(Vec<u32>, Vec<u32>)], gc: &[f64], gwc: &[Vec<f64>], mv: &[bool], ns: usize) -> (Vec<bool>, Vec<Vec<u32>>) {
    let mut writer: Vec<usize> = vec![usize::MAX; ns];
    let mut readers: Vec<Vec<u32>> = vec![vec![]; gs.len()];
    let mut fan = vec![false; gs.len()];
    for (k, (r, w)) in grw.iter().enumerate() {
        for &s in r {
            let p = writer[s as usize];
            if p != usize::MAX && readers[p].last() != Some(&(k as u32)) {
                readers[p].push(k as u32);
            }
        }
        let (lo, hi) = gs[k];
        let of_fan = r.len() == 1 && writer.get(r[0] as usize).is_some_and(|&p| p != usize::MAX && fan[p]);
        let turns = (lo..hi).all(|j| matches!(b.steps[j].op, StepOp::Rotate { .. } | StepOp::Conjugate { .. }));
        let light = (lo..hi).all(|j| matches!(b.steps[j].op, StepOp::Rotate { .. } | StepOp::Conjugate { .. } | StepOp::Rescale | StepOp::DropTo(_) | StepOp::MultI | StepOp::Negate | StepOp::MultConst(_) | StepOp::AddConst(_)));
        fan[k] = mv[k] && r.len() == 1 && (turns && w.len() > 1 || light && of_fan) && gwc[k].iter().sum::<f64>() > 2.0 * gc[k];
        for &s in w {
            writer[s as usize] = k;
        }
    }
    // an output of the block is read on this device at its end: such a group keeps its place
    for (_, s, _) in &b.outputs {
        if let Some(&p) = writer.get(*s as usize).filter(|&&p| p != usize::MAX) {
            fan[p] = false;
        }
    }
    for (f, r) in fan.iter_mut().zip(&readers) {
        *f &= !r.is_empty();
    }
    (fan, readers)
}

/// The holder of a slot's current version (`valid`: a bit per device) other than `d` where it is ready first.
fn holder(valid: u8, ready: &[f64; MAX_DEVS], d: usize) -> usize {
    (0..MAX_DEVS).filter(|&e| e != d && valid & (1 << e) != 0).min_by(|&a, &b| ready[a].total_cmp(&ready[b])).unwrap_or(0)
}

/// The first time from `at` on that a link with these `busy` intervals (in order, apart) is free for `ms`; taken.
fn link(busy: &mut Vec<(f64, f64)>, at: f64, ms: f64) -> f64 {
    let mut i = busy.partition_point(|b| b.1 <= at);
    let mut s = at;
    while i < busy.len() && busy[i].0 < s + ms {
        s = s.max(busy[i].1);
        i += 1;
    }
    let e = s + ms;
    let (l, r) = (i > 0 && busy[i - 1].1 >= s, i < busy.len() && busy[i].0 <= e);
    match (l, r) {
        (true, true) => {
            busy[i - 1].1 = busy[i].1;
            busy.remove(i);
        }
        (true, false) => busy[i - 1].1 = e,
        (false, true) => busy[i].0 = s,
        (false, false) => busy.insert(i, (s, e)),
    }
    s
}

/// The block's time on in-order devices for group placement `on` (the device per group): finishes and split refresh
/// batches a share on each device after their inputs (here), every copy occupying the receiving stream (with
/// PC_REPLICA_DMA: a copy engine per receiver instead, each copy queued on it from its version's time; only the
/// readers wait).
fn simulate(g: &Groups<'_>, on: &[u8]) -> f64 {
    let Groups { gs, grw, gc, gown, share, icp, gwc, gdyn, ns, devs, .. } = *g;
    let runs = if g.fan.is_empty() { vec![] } else { runs_on(g, on) };
    let mut vcp = icp.to_vec();
    let mut valid: Vec<u8> = if g.v0.is_empty() { vec![1; ns] } else { g.v0.to_vec() };
    let mut ready: Vec<[f64; MAX_DEVS]> = vec![[0.0; MAX_DEVS]; ns];
    let mut t = [0.0f64; MAX_DEVS];
    let engines = dma() && dma_place();
    // each device's copies in run one after another, as its copy stream issues them; those out of it, to several devices,
    // share its link only while they overlap (with one receiver that is its queue)
    let mut ce = [0.0f64; MAX_DEVS];
    let mut busy: [Vec<(f64, f64)>; MAX_DEVS] = std::array::from_fn(|_| vec![]);
    let mut out = |h: usize, at: f64, ms: f64| if devs > 2 { link(&mut busy[h], at, ms) + ms } else { at + ms };
    let lazy = own_lazy();
    for k in 0..gs.len() {
        if gdyn[k] {
            let m = t.iter().fold(0.0f64, |a, &x| a.max(x));
            t = [m; MAX_DEVS];
        }
        let (reads, writes) = &grw[k];
        let both = !share[k].is_empty();
        if !runs.is_empty() && g.fan[k] {
            // on each device that reads it, its input copied there first
            let mut at = [0.0f64; MAX_DEVS];
            for d in (0..devs).filter(|&d| runs[k] & 1 << d != 0) {
                let mut x = t[d];
                for &s in reads {
                    let s = s as usize;
                    if valid[s] & (1 << d) == 0 {
                        let h = holder(valid[s], &ready[s], d);
                        ce[d] = out(h, ce[d].max(ready[s][h]), vcp[s]);
                        ready[s][d] = ce[d];
                        valid[s] |= 1 << d;
                    }
                    x = x.max(ready[s][d]);
                }
                t[d] = x + gc[k];
                at[d] = t[d];
            }
            for (&s, &c) in writes.iter().zip(&gwc[k]) {
                vcp[s as usize] = c;
                valid[s as usize] = runs[k];
                ready[s as usize] = at;
            }
            continue;
        }
        let d = if both { 0 } else { g.at(k, on) };
        let c = if g.mate.get(k) == Some(&true) && g.at(k - 1, on) == d { FOLLOW * gc[k] } else { gc[k] };
        let mut x = 0.0f64;
        let mut cps = 0.0f64;
        for &s in reads {
            let s = s as usize;
            if valid[s] & (1 << d) != 0 {
                x = x.max(ready[s][d]);
            } else {
                let h = holder(valid[s], &ready[s], d);
                let (from, cp) = (ready[s][h], vcp[s]);
                if engines {
                    ce[d] = out(h, ce[d].max(from), cp);
                    x = x.max(ce[d]);
                    ready[s][d] = ce[d];
                } else {
                    x = x.max(from + cp);
                    cps += cp;
                }
                valid[s] |= 1 << d;
            }
        }
        let start = t[d].max(x);
        // a copy on the receiver's stream ends with the reader it was issued for; an early copy (engines) leaves its
        // version's time alone: the next device copies it as soon as it exists, whoever read it here before
        if !engines || !search_on(devs) {
            for &s in reads {
                let s = s as usize;
                ready[s][d] = ready[s][d].max(start);
            }
        }
        let end = if both {
            let mut end = 0.0f64;
            for (e, &h) in share[k].iter().enumerate().take(devs) {
                if e == 0 {
                    t[0] = start + cps + c * h;
                } else if h > 0.0 {
                    t[e] = t[e].max(x) + c * h;
                } else {
                    continue;
                }
                end = end.max(t[e]);
            }
            end
        } else {
            t[d] = start + cps + c;
            t[d]
        };
        for (&s, &c) in writes.iter().zip(&gwc[k]) {
            let su = s as usize;
            vcp[su] = c;
            match gown[k].iter().find(|o| o.0 == s) {
                // PC_OWN_LAZY: the owned version lives on the remote device only
                Some(&(_, od)) if lazy => {
                    valid[su] = 1 << od;
                    ready[su][od as usize] = end;
                }
                Some(&(_, od)) => {
                    valid[su] = 1 | 1 << od;
                    ready[su][0] = end;
                    ready[su][od as usize] = end;
                }
                None => {
                    valid[su] = 1 << d;
                    ready[su][d] = end;
                }
            }
        }
        // the block's outputs among them: copied here at once
        for &s in g.outs.get(k).into_iter().flatten().filter(|_| d > 0) {
            let su = s as usize;
            ce[0] = out(d, ce[0].max(end), vcp[su]);
            valid[su] |= 1;
            ready[su][0] = ce[0];
        }
    }
    if !g.outs.is_empty() {
        t[0] = t[0].max(ce[0]);
    }
    (t.iter().fold(0.0f64, |a, &x| a.max(x))) + if g.srows.is_empty() { 0.0 } else { g.over(on) }
}

/// The weakly connected components of the movable groups (each with its cost, ms, at least `min_ms`), the order they
/// are tried in.
fn components<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool], min_ms: f64) -> Vec<(f64, Vec<usize>)> {
    let Groups { gs, grw, gc, gown, ns, .. } = *g;
    let mut par: Vec<usize> = (0..gs.len()).collect();
    fn fd(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    // a refresh (single or pair: PC_REPLICA_BTS) is a candidate of its own, never a link between components (the
    // element-wise work on both sides of it would glue into one)
    let boot: Vec<bool> = gs.iter().map(|&(lo, _)| matches!(b.steps[lo].op, StepOp::Bootstrap { .. })).collect();
    let mut writer: Vec<Option<usize>> = vec![None; ns];
    for (k, &(lo, _)) in gs.iter().enumerate() {
        if b.cuts(lo) {
            writer.iter_mut().for_each(|w| *w = None);
        }
        let (reads, writes) = &grw[k];
        if mv[k] && !boot[k] {
            for &s in reads {
                if let Some(p) = writer[s as usize].filter(|&p| mv[p] && !boot[p]) {
                    let (a, c) = (fd(&mut par, k), fd(&mut par, p));
                    par[a] = c;
                }
            }
        }
        for &s in writes {
            writer[s as usize] = Some(k);
        }
    }
    let mut comps: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    for k in 0..gs.len() {
        if mv[k] {
            let r = fd(&mut par, k);
            comps.entry(r).or_default().push(k);
        }
    }
    let mut cl: Vec<(f64, Vec<usize>)> = comps.into_values().map(|ks| (ks.iter().map(|&k| gc[k]).sum(), ks)).filter(|(c, _)| *c >= min_ms).collect();
    if local_first() {
        // PC_REPLICA_LOCAL=1: among components of the same cost (to 0.1 ms: the per-head / per-chain copies of one
        // computation), those whose inputs the replica already holds (owned outputs, or nothing read from outside)
        // first: the greedy then fills the remote device with work that needs no copy before work that does
        let mut writer: Vec<Option<usize>> = vec![None; ns];
        let mut ext_copy: Vec<u32> = vec![0; gs.len()];
        let mut comp_of: Vec<usize> = vec![usize::MAX; gs.len()];
        for (c, (_, ks)) in cl.iter().enumerate() {
            for &k in ks {
                comp_of[k] = c;
            }
        }
        for (k, &(lo, _)) in gs.iter().enumerate() {
            if b.cuts(lo) {
                writer.iter_mut().for_each(|w| *w = None);
            }
            for &s in &grw[k].0 {
                let w = writer[s as usize];
                let outside = w.is_none_or(|p| comp_of[p] != comp_of[k] || comp_of[k] == usize::MAX);
                let both = w.is_some_and(|p| gown[p].iter().any(|o| o.0 == s));
                if outside && !both {
                    ext_copy[k] += 1;
                }
            }
            for &s in &grw[k].1 {
                writer[s as usize] = Some(k);
            }
        }
        let key = |c: &(f64, Vec<usize>)| -> (i64, u32) { ((c.0 * 10.0).round() as i64, c.1.iter().map(|&k| ext_copy[k]).sum()) };
        cl.sort_by(|a, b| {
            let (ka, kb) = (key(a), key(b));
            kb.0.cmp(&ka.0).then(ka.1.cmp(&kb.1))
        });
    } else {
        cl.sort_by(|a, b| b.0.total_cmp(&a.0));
    }
    cl
}

/// A start for a block that holds several independent computations (two tokens' blocks in one program: no group of one
/// reads what a group of another writes): each on the least loaded device, the longest first. None for a block that is
/// one computation, small pieces aside.
fn chains(g: &Groups<'_>, mv: &[bool]) -> Option<Vec<u8>> {
    let n = g.gs.len();
    let mut par: Vec<usize> = (0..n).collect();
    fn fd(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut writer: Vec<Option<usize>> = vec![None; g.ns];
    // a short step on the block's inputs alone (a rescale both computations read) ties nothing: read by one computation
    // it goes there, by several it stays here with the inputs (from another device its copy back would queue behind that
    // device's outputs)
    let mut light: Vec<Option<Vec<usize>>> = vec![None; n];
    for (k, (reads, writes)) in g.grw.iter().enumerate() {
        if g.gc[k] < CHAIN_TIE_MS && reads.iter().all(|&s| writer[s as usize].is_none()) {
            light[k] = Some(vec![]);
        }
        for p in reads.iter().filter_map(|&s| writer[s as usize]) {
            if let Some(by) = &mut light[p] {
                by.push(k);
                continue;
            }
            let (a, c) = (fd(&mut par, k), fd(&mut par, p));
            par[a] = c;
        }
        writes.iter().for_each(|&s| writer[s as usize] = Some(k));
    }
    let mut cost: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
    for k in 0..n {
        *cost.entry(fd(&mut par, k)).or_default() += g.gc[k];
    }
    let total: f64 = cost.values().sum();
    let mut big: Vec<(usize, f64)> = cost.into_iter().filter(|c| c.1 >= CHAIN_SHARE * total).collect();
    if big.len() < 2 {
        return None;
    }
    big.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut load = vec![0.0f64; g.devs];
    let mut dev = std::collections::BTreeMap::new();
    // where a computation's weights are kept, when they all are in one place (PC_STREAM_HELD=block:w: its first device)
    let width = block_width().unwrap_or(1) as u8;
    let mut kept: std::collections::BTreeMap<usize, Option<u8>> = std::collections::BTreeMap::new();
    for k in (0..g.srows.len()).filter(|&k| g.srows[k] > 0) {
        let h = match (g.base.get(k), g.home[k]) {
            (Some(&b), _) if b != NO_HOME => b,
            (_, NO_HOME) => continue,
            (_, h) => h / width * width,
        };
        kept.entry(fd(&mut par, k)).and_modify(|e| *e = e.filter(|&x| x == h)).or_insert(Some(h));
    }
    big.sort_by_key(|c| !matches!(kept.get(&c.0), Some(Some(_))));
    for (root, c) in big {
        if let Some(Some(h)) = kept.get(&root) {
            load[*h as usize] += c;
            dev.insert(root, *h);
            continue;
        }
        let d = (0..g.devs).min_by(|&a, &b| load[a].total_cmp(&load[b])).unwrap_or(0);
        load[d] += c;
        dev.insert(root, d as u8);
    }
    let mut at = |k: usize| dev.get(&fd(&mut par, k)).copied().unwrap_or(0);
    let mut on = Vec::with_capacity(n);
    for k in 0..n {
        on.push(match &light[k] {
            _ if !mv[k] => 0,
            None => at(k),
            Some(by) => by.split_first().map_or(0, |(&f, rest)| if rest.iter().all(|&r| at(r) == at(f)) { at(f) } else { 0 }),
        });
    }
    Some(on)
}

/// The least share of a block's work an independent computation needs to count as one (`chains`).
const CHAIN_SHARE: f64 = 0.1;
/// A step on the block's inputs shorter than this does not join the computations that read it (ms).
const CHAIN_TIE_MS: f64 = 0.06;

/// The movable groups (PC_REPLICA_BTS_RANGE=lo:hi, diagnostic: only the block's movable refreshes of ordinal lo..hi).
fn movable_groups<W: DevWord>(b: &Bound<'_, W>, gs: &[(usize, usize)], holds: &dyn Fn(RouteKind) -> bool, pt_ok: &dyn Fn(u32) -> bool, sums: bool) -> Vec<bool> {
    let mut mv: Vec<bool> = gs.iter().map(|&(lo, _)| movable(b, lo, holds, pt_ok, sums)).collect();
    if let Some((rl, rh)) = std::env::var("PC_REPLICA_BTS_RANGE").ok().and_then(|v| v.split_once(':').and_then(|(a, b)| Some((a.trim().parse::<usize>().ok()?, b.trim().parse::<usize>().ok()?)))) {
        let mut ord = 0usize;
        for (k, &(lo, _)) in gs.iter().enumerate() {
            if mv[k] && matches!(b.steps[lo].op, StepOp::Bootstrap { .. }) {
                if ord < rl || ord >= rh {
                    mv[k] = false;
                }
                ord += 1;
            }
        }
    }
    mv
}

/// Group placement on two devices: whole components of movable groups, the largest first, each kept when the
/// simulated block finishes `MIN_GAIN_MS` earlier.
fn place<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool], owner: Option<&[u8]>) -> (Vec<u8>, f64, f64) {
    let mut cl = components(b, g, mv, MIN_COMP_MS);
    cl.truncate(MAX_TRIES);
    let mut on = vec![0u8; g.gs.len()];
    let base = simulate(g, &on);
    let mut best = base;
    let mut kept = vec![false; cl.len()];
    for (c, (_, ks)) in cl.iter().enumerate() {
        for &k in ks {
            on[k] = 1;
        }
        let v = simulate(g, &on);
        if v + MIN_GAIN_MS <= best {
            best = v;
            kept[c] = true;
        } else {
            for &k in ks {
                on[k] = 0;
            }
        }
    }
    // PC_REPLICA_PLACE=split: a component that stays whole here is split by the owner-computes placement (each part
    // where its inputs live: a norm's blocks on their devices, its statistic summed across), kept when faster
    if let Some(ow) = owner {
        for (c, (_, ks)) in cl.iter().enumerate() {
            if kept[c] || !ks.iter().any(|&k| ow[k] == 1) {
                continue;
            }
            for &k in ks {
                on[k] = ow[k];
            }
            let v = simulate(g, &on);
            if v + MIN_GAIN_MS <= best {
                best = v;
            } else {
                for &k in ks {
                    on[k] = 0;
                }
            }
        }
    }
    (on, base, best)
}

/// The share of group `lo` (a finish, a split refresh batch) each of `devs` devices runs; `own`: its owned outputs.
/// Two devices: half each (PC_REPLICA_UNIT_SPLIT=1: a batch's members as the remote lane splits them, an odd batch one
/// more here). More: a batch's members as they are dealt, a finish's outputs by their owners (none: evenly).
fn shares<W: DevWord>(b: &Bound<'_, W>, lo: usize, own: &[(u32, u8)], devs: usize) -> Vec<f64> {
    let k = match b.unit_of.get(lo).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]) {
        Some(u) if matches!(u.kind, UnitKind::Refresh { .. }) => (u.hi - u.lo) as usize,
        _ => 0,
    };
    if devs == 2 {
        let there = if unit_split() && k >= 2 { (k / 2) as f64 / k as f64 } else { 0.5 };
        return vec![1.0 - there, there];
    }
    let of = |v: Vec<usize>| -> Vec<f64> {
        let n = v.iter().sum::<usize>().max(1) as f64;
        v.into_iter().map(|x| x as f64 / n).collect()
    };
    if k > 0 {
        return of(even_parts(k, devs));
    }
    let outs = match &b.steps[lo].op {
        StepOp::Finish { f } => b.finishes.get(*f as usize).map_or(1, |fs| fs.outs.len().max(1)),
        _ => 1,
    };
    if own.is_empty() {
        return of(even_parts(outs, devs));
    }
    let mut v = vec![0usize; devs];
    own.iter().for_each(|o| v[(o.1 as usize).min(devs - 1)] += 1);
    v[0] = outs.saturating_sub(own.len());
    of(v)
}

/// Search rounds, candidates tried per round (components; strands; their halves), the smallest worth a try and the least gain kept
/// (ms) of `search`.
const SEARCH_ROUNDS: usize = 4;
const SEARCH_PASSES: usize = 3;
const SEARCH_TRIES: [usize; 3] = [400, 800, 2000];
const SEARCH_HALF_MS: f64 = 0.25;
const HALVES: usize = 6;
const SEARCH_COMP_MS: f64 = 0.05;
const SEARCH_GAIN_MS: f64 = 0.02;

/// The strands of the movable groups: connected groups with the same refreshes before them and the same after them (a
/// component reaches through every sum of a block; a strand is one chain of work between two refreshes), and each
/// movable refresh with the strands only it reads or only it feeds. Each with its cost (ms), the largest first.
fn strands<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool], min_ms: f64) -> Vec<(f64, Vec<usize>)> {
    use std::collections::{BTreeMap, HashMap};
    let Groups { gs, grw, gc, share, gdyn, ns, .. } = *g;
    let n = gs.len();
    let re: Vec<bool> = gs.iter().zip(share).map(|(&(lo, _), s)| !s.is_empty() || matches!(b.steps[lo].op, StepOp::Bootstrap { .. })).collect();
    let mut pred: Vec<Vec<usize>> = vec![vec![]; n];
    let mut succ: Vec<Vec<usize>> = vec![vec![]; n];
    let mut writer: Vec<usize> = vec![usize::MAX; ns];
    for (k, (reads, writes)) in grw.iter().enumerate() {
        for &s in reads {
            let p = writer[s as usize];
            if p != usize::MAX && !pred[k].contains(&p) {
                pred[k].push(p);
                succ[p].push(k);
            }
        }
        writes.iter().for_each(|&s| writer[s as usize] = k);
    }
    // the nearest refreshes before / after each group, as interned sorted lists
    fn near(order: &mut dyn Iterator<Item = usize>, from: &[Vec<usize>], re: &[bool]) -> (Vec<u32>, Vec<Vec<u32>>) {
        let mut id: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut sets: Vec<Vec<u32>> = vec![];
        let mut of: Vec<u32> = vec![0; from.len()];
        for k in order {
            let mut v: Vec<u32> = vec![];
            for &p in &from[k] {
                if re[p] {
                    v.push(p as u32);
                } else {
                    v.extend(&sets[of[p] as usize]);
                }
            }
            v.sort_unstable();
            v.dedup();
            of[k] = *id.entry(v).or_insert_with_key(|v| {
                sets.push(v.clone());
                sets.len() as u32 - 1
            });
        }
        (of, sets)
    }
    let (up, ups) = near(&mut (0..n), &pred, &re);
    let (dn, dns) = near(&mut (0..n).rev(), &succ, &re);
    let mut region = 0u32;
    let reg: Vec<u32> = gdyn
        .iter()
        .map(|&d| {
            region += d as u32;
            region
        })
        .collect();
    let mut par: Vec<usize> = (0..n).collect();
    fn fd(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for k in (0..n).filter(|&k| mv[k] && !re[k]) {
        for &p in &pred[k] {
            if mv[p] && !re[p] && (reg[p], up[p], dn[p]) == (reg[k], up[k], dn[k]) {
                let (a, c) = (fd(&mut par, k), fd(&mut par, p));
                par[a] = c;
            }
        }
    }
    let mut by: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for k in (0..n).filter(|&k| mv[k]) {
        by.entry(fd(&mut par, k)).or_default().push(k);
    }
    let mut with: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for ks in by.values().filter(|ks| !re[ks[0]]) {
        for v in [&dns[dn[ks[0]] as usize], &ups[up[ks[0]] as usize]] {
            if let [r] = v[..] {
                if mv[r as usize] {
                    with.entry(r as usize).or_insert_with(|| vec![r as usize]).extend(ks);
                }
            }
        }
    }
    let with = with.into_values().map(|mut ks| {
        ks.sort_unstable();
        ks.dedup();
        ks
    });
    let ms = |ks: &[usize]| ks.iter().map(|&k| gc[k]).sum::<f64>();
    let mut cl: Vec<(f64, Vec<usize>)> = by.into_values().chain(with).map(|ks| (ms(&ks), ks)).filter(|(c, _)| *c >= min_ms).collect();
    cl.sort_by(|a, b| b.0.total_cmp(&a.0));
    cl
}

/// The halves, quarters, .. (`HALVES` deep) of the candidates of at least 2 `SEARCH_HALF_MS`, in program order (a linear's output sums: some
/// of its giant steps here, some there), the largest first.
fn halves(cl: &[(f64, Vec<usize>)], gc: &[f64]) -> Vec<(f64, Vec<usize>)> {
    fn rec(ks: &[usize], gc: &[f64], depth: usize, out: &mut Vec<(f64, Vec<usize>)>) {
        if depth == 0 || ks.len() < 2 {
            return;
        }
        for p in [&ks[..ks.len() / 2], &ks[ks.len() / 2..]] {
            out.push((p.iter().map(|&k| gc[k]).sum(), p.to_vec()));
            rec(p, gc, depth - 1, out);
        }
    }
    let mut out = vec![];
    cl.iter().filter(|(c, _)| *c >= 2.0 * SEARCH_HALF_MS).for_each(|(_, ks)| rec(ks, gc, HALVES, &mut out));
    out.retain(|c| c.0 >= SEARCH_HALF_MS);
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out
}

/// PC_REPLICA_WALK=<moves per walker and round> (with the search; `0` / `off` off).
fn walk_moves() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("PC_REPLICA_WALK").as_deref().map(str::trim) {
        Ok("off") => 0,
        Ok(v) => v.parse().unwrap_or(WALK_MOVES),
        Err(_) => WALK_MOVES,
    })
}

const WALK_MOVES: usize = 2000;
const WALKERS: u64 = 16;
const WALK_ROUNDS: u64 = 8;

/// PC_REPLICA_ANNEAL=<moves per walker, round and helper>, `1` = ANNEAL_MOVES (with the search; default off until an A/B
/// wins): the walk takes longer placements too, less and less so (`HEAT`), and a move of weight sums (PC_STREAM_HELD)
/// that fills a device beyond its room sends others of its sums to one with room left: where the rows just fit, no sum
/// could move alone. It starts from the best of `search`'s starts as they are: refined first, it ended no lower.
fn anneal_moves(devs: usize) -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    (devs - 1) * *V.get_or_init(|| match std::env::var("PC_REPLICA_ANNEAL").as_deref().map(str::trim) {
        Ok("1") | Ok("on") => ANNEAL_MOVES,
        Ok(v) => v.parse().unwrap_or(0),
        Err(_) => 0,
    })
}

const ANNEAL_MOVES: usize = 30_000;
/// The annealed walk's rounds: how much longer (ms) a placement it takes may be on average, at a round's start and end.
const HEAT: [(f64, f64); 3] = [(1.5, 0.05), (0.5, 0.02), (0.1, 0.005)];

/// Local search from placement `on` (its simulated time `cur`): a costly group and up to forty groups around it in the
/// block's graph moved to one device, kept when the block gets no longer. Rounds of walkers from the best so far, the
/// seeds fixed: the same plan every run. `anneal` > 0: that many moves instead, as `anneal_moves` has them.
fn walk(g: &Groups<'_>, mv: &[bool], on: Vec<u8>, cur: f64, anneal: usize, heat: &[(f64, f64)]) -> (f64, Vec<u8>) {
    use rayon::prelude::*;
    let mut near: Vec<Vec<u32>> = vec![vec![]; on.len()];
    let mut writer = vec![usize::MAX; g.ns];
    for (k, (r, w)) in g.grw.iter().enumerate() {
        for p in r.iter().map(|&s| writer[s as usize]).filter(|&p| p != usize::MAX) {
            if !near[k].contains(&(p as u32)) {
                near[k].push(p as u32);
                near[p].push(k as u32);
            }
        }
        w.iter().for_each(|&s| writer[s as usize] = k);
    }
    let free = |k: usize| mv[k] && g.home.get(k).is_none_or(|&h| h == NO_HOME);
    let costly: Vec<usize> = (0..on.len()).filter(|&k| free(k) && g.gc[k] > 0.15).collect();
    let sums: Vec<usize> = (0..g.srows.len()).filter(|&k| free(k) && g.srows[k] > 0).collect();
    let mut best = (cur, on);
    if costly.is_empty() || anneal == 0 && walk_moves() == 0 {
        return best;
    }
    for round in 0..if anneal > 0 { heat.len() as u64 } else { WALK_ROUNDS } {
        let found = (0..WALKERS)
            .into_par_iter()
            .map(|seed| {
                let mut x = (round + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (seed + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
                let mut rnd = |n: usize| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x >> 11) as usize % n.max(1)
                };
                let (mut v, mut on) = best.clone();
                let mut top = best.clone();
                let (mut set, mut edge): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
                // `set` grown from its last group to `size` groups around it
                let grow = |set: &mut Vec<usize>, edge: &mut Vec<usize>, size: usize, rnd: &mut dyn FnMut(usize) -> usize, ok: &dyn Fn(usize) -> bool| {
                    edge.clear();
                    edge.extend(set.last());
                    while set.len() < size && !edge.is_empty() {
                        let e = edge.swap_remove(rnd(edge.len()));
                        for &q in &near[e] {
                            let q = q as usize;
                            if set.len() < size && free(q) && ok(q) && !set.contains(&q) {
                                set.push(q);
                                edge.push(q);
                            }
                        }
                    }
                };
                let moves = if anneal > 0 { anneal } else { walk_moves() };
                for m in 0..moves {
                    let d = rnd(g.devs) as u8;
                    let size = [1, 1, 2, 4, 8, 16, 40][rnd(7)];
                    set.clear();
                    set.push(costly[rnd(costly.len())]);
                    grow(&mut set, &mut edge, size, &mut rnd, &|_| true);
                    let mut old: Vec<u8> = set.iter().map(|&k| on[k]).collect();
                    if old.iter().all(|&o| o == d) {
                        continue;
                    }
                    set.iter().for_each(|&k| on[k] = d);
                    if anneal > 0 && !sums.is_empty() && set.iter().any(|&k| g.srows[k] > 0) {
                        let moved = set.len();
                        let mut rows = g.rows(&on);
                        for _ in 0..sums.len() {
                            let Some(e) = (0..g.devs).find(|&e| rows[e] > g.room[e]) else { break };
                            let Some(&k) = (0..8 * sums.len()).map(|_| &sums[rnd(sums.len())]).find(|&&k| on[k] as usize == e && !set[..moved].contains(&k)) else { break };
                            let Some(f) = (0..g.devs).max_by_key(|&f| g.room[f].saturating_sub(rows[f])).filter(|&f| f != e) else { break };
                            // the sum, half the time with the steps around it
                            let from = set.len();
                            set.push(k);
                            let more = [1, 1, 1, 2, 4, 8][rnd(6)];
                            grow(&mut set, &mut edge, from + more, &mut rnd, &|q| g.srows[q] == 0);
                            for &q in &set[from..] {
                                old.push(on[q]);
                                on[q] = f as u8;
                            }
                            rows[e] -= g.srows[k];
                            rows[f] += g.srows[k];
                        }
                    }
                    let w = simulate(g, &on);
                    let warm = heat.get(round as usize).filter(|_| anneal > 0).map_or(1e-9, |h| {
                        let u = (rnd(1 << 20) + 1) as f64 / (1u32 << 20) as f64;
                        -u.ln() * h.0 * (h.1 / h.0).powf(m as f64 / moves as f64)
                    });
                    if w <= v + warm {
                        v = w;
                        if anneal > 0 && v < top.0 {
                            top = (v, on.clone());
                        }
                    } else {
                        set.iter().zip(&old).rev().for_each(|(&k, &o)| on[k] = o);
                    }
                }
                if anneal > 0 { top } else { (v, on) }
            })
            .collect::<Vec<_>>();
        let Some(b) = found.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)) else { break };
        let gain = best.0 - b.0;
        best = b;
        if anneal == 0 && gain < SEARCH_GAIN_MS {
            break;
        }
    }
    best
}

/// Each of `cl`'s sets of groups moved as a whole between `devs` (or to its `owner` placement) while the simulated block
/// finishes earlier.
fn refine_on(g: &Groups<'_>, devs: &[u8], owner: Option<&[u8]>, on: &mut [u8], cur: &mut f64, cl: &[(f64, Vec<usize>)]) {
    for _ in 0..SEARCH_ROUNDS {
        let mut moved = false;
        for (_, ks) in cl {
            let old: Vec<u8> = ks.iter().map(|&k| on[k]).collect();
            let own = owner.filter(|_| ks.len() > 1).map(|w| ks.iter().map(|&k| w[k]).collect::<Vec<u8>>());
            let mut pick: Option<(f64, Vec<u8>)> = None;
            for o in devs.iter().map(|&d| vec![d; ks.len()]).chain(own) {
                if o == old {
                    continue;
                }
                ks.iter().zip(&o).for_each(|(&k, &d)| on[k] = d);
                let v = simulate(g, on);
                if v + SEARCH_GAIN_MS <= pick.as_ref().map_or(*cur, |p| p.0) {
                    pick = Some((v, o));
                }
            }
            let keep = pick.as_ref().map_or(&old, |p| &p.1);
            ks.iter().zip(keep).for_each(|(&k, &d)| on[k] = d);
            if let Some((v, _)) = pick {
                *cur = v;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
}

/// `start` (`chains`) with each computation spread over `width` devices from its own on: searched alone, the others' work
/// left out, since the whole block's time only shows the longest one's.
fn spread<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool], start: &[u8], width: u8, before: &[u8]) -> Vec<u8> {
    use rayon::prelude::*;
    let n = g.gs.len();
    let firsts: std::collections::BTreeSet<u8> = start.iter().map(|d| d / width * width).collect();
    let parts: Vec<(Vec<bool>, Vec<u8>)> = firsts
        .into_iter()
        .map(|first| {
            let mine: Vec<bool> = start.iter().map(|d| d / width * width == first).collect();
            let grw: Vec<(Vec<u32>, Vec<u32>)> = g.grw.iter().zip(&mine).map(|(rw, &m)| if m { rw.clone() } else { Default::default() }).collect();
            let gwc: Vec<Vec<f64>> = g.gwc.iter().zip(&mine).map(|(c, &m)| if m { c.clone() } else { vec![] }).collect();
            let gc: Vec<f64> = g.gc.iter().zip(&mine).map(|(&c, &m)| if m { c } else { 0.0 }).collect();
            let outs: Vec<Vec<u32>> = g.outs.iter().zip(&mine).map(|(o, &m)| if m { o.clone() } else { vec![] }).collect();
            let fan: Vec<bool> = g.fan.iter().zip(&mine).map(|(&f, &m)| f && m).collect();
            let own = Groups { grw: &grw, gwc: &gwc, gc: &gc, outs: &outs, fan: &fan, ..*g };
            let mv: Vec<bool> = mv.iter().zip(&mine).map(|(&a, &m)| a && m).collect();
            let devs: Vec<u8> = (first..first + width).filter(|&d| usize::from(d) < g.devs).collect();
            let st = strands(b, &own, &mv, SEARCH_COMP_MS);
            let hv = halves(&st, &gc);
            let mut lists = [components(b, &own, &mv, SEARCH_COMP_MS), st, hv];
            lists.iter_mut().zip(SEARCH_TRIES).for_each(|(l, n)| l.truncate(n));
            let full = |mut on: Vec<u8>| {
                let mut v = simulate(&own, &on);
                refine_on(&own, &devs, None, &mut on, &mut v, &lists[0]);
                for _ in 0..SEARCH_PASSES {
                    let before = v;
                    refine_on(&own, &devs, None, &mut on, &mut v, &lists[1]);
                    refine_on(&own, &devs, None, &mut on, &mut v, &lists[2]);
                    if v + SEARCH_GAIN_MS > before {
                        break;
                    }
                }
                (v, on)
            };
            let mut best = full(start.to_vec());
            // the steps an earlier block ran already (the token before, a stage ago) where they ran then, with the weights
            let same = |k: usize| mine[k] && mv[k] && devs.contains(&before[k]);
            let seen = (0..n).filter(|&k| same(k)).count();
            if 2 * seen > mv.iter().filter(|&&m| m).count() {
                let first = (0..n).map(|k| if same(k) { before[k] } else { start[k] }).collect::<Vec<u8>>();
                let at = simulate(&own, &first);
                let again = full(first);
                if std::env::var("PC_REPLICA_LOG").is_ok_and(|v| v.trim() == "2") {
                    eprintln!("[replica] {}: {seen} of {} steps on devices {devs:?} as before: {at:.1} -> {:.1} ms (from one device {:.1})", b.label, mv.iter().filter(|&&m| m).count(), again.0, best.0);
                }
                if again.0 < best.0 {
                    best = again;
                }
            }
            let all: Vec<&(f64, Vec<usize>)> = lists[1].iter().chain(&lists[2]).collect();
            for round in 0..if all.is_empty() { 0 } else { search_kicks() } {
                let k = (0..KICKS)
                    .into_par_iter()
                    .map(|seed| {
                        let mut x = (round as u64 + 1) * 0x9E37_79B9_7F4A_7C15 ^ (seed as u64 + 1) * 0xD1B5_4A32_D192_ED03;
                        let mut rnd = |n: usize| {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            (x >> 11) as usize % n.max(1)
                        };
                        let mut on = best.1.clone();
                        for _ in 0..2 + seed % 7 {
                            let d = devs[rnd(devs.len())];
                            all[rnd(all.len())].1.iter().for_each(|&k| on[k] = d);
                        }
                        full(on)
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0));
                match k {
                    Some(k) if k.0 + SEARCH_GAIN_MS <= best.0 => best = k,
                    _ => break,
                }
            }
            if std::env::var("PC_REPLICA_LOG").is_ok_and(|v| v.trim() == "2") {
                eprintln!("[replica] {}: computation on devices {devs:?}: {:.1} ms of work, {:.1} on one, {:.1} spread", b.label, gc.iter().sum::<f64>(), simulate(&own, start), best.0);
            }
            (mine, best.1)
        })
        .collect();
    (0..n).map(|k| parts.iter().find(|p| p.0[k]).map_or(start[k], |p| p.1[k])).collect()
}

/// Group placement on any number of devices: from each of `starts` (placements), the components and then the strands
/// in turn, each moved whole to the device, or split as `owner` has it, where the simulated block finishes first; the
/// best result of all starts. Returns the placement, the simulated block with nothing moved, and with the placement.
fn search<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool], owner: &[u8], starts: &[Vec<u8>]) -> (Vec<u8>, f64, f64) {
    use rayon::prelude::*;
    let st = if search_strands() { strands(b, g, mv, SEARCH_COMP_MS) } else { vec![] };
    let hv = halves(&st, g.gc);
    let mut lists = [components(b, g, mv, SEARCH_COMP_MS), st, hv];
    lists.iter_mut().zip(SEARCH_TRIES).for_each(|(l, n)| l.truncate(n));
    // seconds a block, and the same every time: what it found is kept on disk, under a digest of all it read
    let kept = kept_dir().map(|d| d.join(format!("{:032x}", g.digest(mv, owner, starts, &lists))));
    if let Some(x) = kept.as_ref().and_then(|f| std::fs::read_to_string(f).ok()).and_then(|t| read_kept(&t, g)) {
        return x;
    }
    let none = vec![0u8; g.gs.len()];
    let base = simulate(g, &none);
    // a layer's block, or the same block of another class, placed before: its placement where it does as well here
    let sig = if reuse() { signature(b, g) } else { vec![] };
    if let Some((on, v)) = placed_like(g, mv, &sig, base) {
        if std::env::var_os("PC_REPLICA_LOG").is_some() {
            eprintln!("[replica] {}: placed as an earlier block: {base:.1} -> {v:.1} ms", b.label);
        }
        return (on, base, v);
    }
    let every: Vec<u8> = (0..g.devs as u8).collect();
    let refine = |on: &mut Vec<u8>, cur: &mut f64, cl: &[(f64, Vec<usize>)], split: bool| refine_on(g, &every, split.then_some(owner), on, cur, cl);
    // each start with the components first, and with the strands alone (a component moved early may close better splits)
    let runs: Vec<(&Vec<u8>, bool)> = starts.iter().flat_map(|s| [(s, true), (s, false)]).filter(|r| r.1 || !lists[1].is_empty()).collect();
    let log = std::env::var("PC_REPLICA_LOG").is_ok_and(|v| v.trim() == "2");
    let t0 = std::time::Instant::now();
    let anneal = anneal_moves(g.devs);
    let mut found: Vec<(f64, Vec<u8>)> = runs
        .par_iter()
        .map(|&(start, comps)| {
            let mut on = start.clone();
            let mut cur = simulate(g, &on);
            if anneal > 0 {
                return (cur, on);
            }
            if comps {
                refine(&mut on, &mut cur, &lists[0], true);
            }
            for _ in 0..SEARCH_PASSES {
                let before = cur;
                refine(&mut on, &mut cur, &lists[1], false);
                refine(&mut on, &mut cur, &lists[2], false);
                if cur + SEARCH_GAIN_MS > before {
                    break;
                }
            }
            (cur, on)
        })
        .collect();
    // restarts: the best so far with a few candidates thrown onto other devices, refined again (fixed seeds: the same
    // plan every run), until a round finds nothing better
    let first = found.iter().map(|f| f.0).fold(f64::INFINITY, f64::min);
    let all: Vec<&(f64, Vec<usize>)> = lists[1].iter().chain(&lists[2]).collect();
    for round in 0..if all.is_empty() || anneal > 0 { 0 } else { search_kicks() } {
        let Some((cur, from)) = found.iter().min_by(|a, b| a.0.total_cmp(&b.0)).cloned() else { break };
        let kicked: Vec<(f64, Vec<u8>)> = (0..KICKS)
            .into_par_iter()
            .map(|seed| {
                let mut x = (round as u64 + 1) * 0x9E37_79B9_7F4A_7C15 ^ (seed as u64 + 1) * 0xD1B5_4A32_D192_ED03;
                let mut rnd = |n: usize| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    (x >> 11) as usize % n.max(1)
                };
                let mut on = from.clone();
                for _ in 0..2 + seed % 7 {
                    let d = rnd(g.devs) as u8;
                    all[rnd(all.len())].1.iter().for_each(|&k| on[k] = d);
                }
                let mut v = simulate(g, &on);
                refine(&mut on, &mut v, &lists[1], false);
                refine(&mut on, &mut v, &lists[2], false);
                (v, on)
            })
            .collect();
        let best = kicked.into_iter().min_by(|a, b| a.0.total_cmp(&b.0));
        let better = best.as_ref().is_some_and(|b| b.0 + SEARCH_GAIN_MS <= cur);
        found.extend(best.filter(|_| better));
        if !better {
            break;
        }
    }
    let walked = found.iter().map(|f| f.0).fold(f64::INFINITY, f64::min);
    if let Some((v, on)) = found.iter().min_by(|a, b| a.0.total_cmp(&b.0)).cloned() {
        found.push(walk(g, mv, on, v, anneal, &HEAT));
    }
    if log {
        eprintln!("[replica] {}: starts {:.1?}", b.label, starts.iter().map(|s| simulate(g, s)).collect::<Vec<_>>());
        eprintln!("[replica] {}: walk {walked:.1} -> {:.1} ms", b.label, found.last().map_or(0.0, |f| f.0));
        let (c, m): (Vec<usize>, Vec<f64>) = lists.iter().map(|l| (l.len(), l.first().map_or(0.0, |x| x.0))).unzip();
        let (nm, tot): (usize, f64) = mv.iter().zip(g.gc).filter(|(m, _)| **m).fold((0, 0.0), |a, (_, c)| (a.0 + 1, a.1 + c));
        eprintln!("[replica] {}: search over {nm} movable groups ({tot:.1} ms of {base:.1}), candidates {c:?} (largest {m:.1?} ms), best start {first:.1}, results {:.1?}, {:.2} s", b.label, found.iter().map(|f| f.0).collect::<Vec<_>>(), t0.elapsed().as_secs_f64());
    }
    let best = found.into_iter().fold((none, base, base), |(on, base, best), (v, o)| if v < best { (o, base, v) } else { (on, base, best) });
    if !sig.is_empty() {
        PLACED.lock().unwrap_or_else(|e| e.into_inner()).push((sig, best.0.clone(), best.2 / best.1.max(1e-9)));
    }
    if let Some(f) = kept {
        let on: String = best.0.iter().map(|&d| char::from(b'0' + d)).collect();
        let tmp = f.with_extension(std::process::id().to_string());
        // a cache: a run that cannot write it searches again next time
        let _ = f.parent().map(std::fs::create_dir_all);
        let _ = std::fs::write(&tmp, format!("{} {} {on}", best.1, best.2)).and_then(|_| std::fs::rename(&tmp, &f));
    }
    best
}

/// PC_REPLICA_REUSE=1 (with the search; default off until an A/B wins): a block much like one already placed takes that
/// placement when it is as good there (`REUSE_LOSS`), without a search: a model's layers, and the classes of a step.
fn reuse() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_REPLICA_REUSE").is_ok_and(|v| v.trim() == "1"))
}
/// How much longer than the block it was found for, relative to each one's work, a block may get with its placement.
const REUSE_LOSS: f64 = 1.02;
/// The placements found by this process: the groups' signatures, the devices, the block's length over its work.
#[allow(clippy::type_complexity)]
static PLACED: std::sync::Mutex<Vec<(Vec<u64>, Vec<u8>, f64)>> = std::sync::Mutex::new(vec![]);

/// Per group the name of what it makes, the layers (`blk<n>`) counted from the program's first, and its kind of step.
fn signature<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>) -> Vec<u64> {
    use std::hash::{Hash, Hasher};
    let name = |i: usize| b.names.get(b.steps[i].var as usize).map_or("", |s| s.as_str());
    let layer = |s: &str| {
        let (_, t) = s.split_once("blk")?;
        let t = &t[..t.find(|c: char| !c.is_ascii_digit()).unwrap_or(t.len())];
        Some((t.len(), t.parse::<u32>().ok()?))
    };
    let first = (0..b.steps.len()).filter_map(|i| layer(name(i))).map(|x| x.1).min().unwrap_or(0);
    g.gs.iter()
        .map(|&(lo, _)| {
            let s = name(lo);
            let mut h = std::collections::hash_map::DefaultHasher::new();
            std::mem::discriminant(&b.steps[lo].op).hash(&mut h);
            match (layer(s), s.split_once("blk")) {
                (Some((n, l)), Some((a, z))) => (a, l - first, &z[n..]).hash(&mut h),
                _ if s.starts_with("anon") => 0u8.hash(&mut h),
                _ => s.hash(&mut h),
            }
            h.finish()
        })
        .collect()
}

/// The earlier placement that does best here, if it does as well as where it was found. Groups are matched by what they
/// make; one without a counterpart goes where the one before it went.
fn placed_like(g: &Groups<'_>, mv: &[bool], sig: &[u64], base: f64) -> Option<(Vec<u8>, f64)> {
    if sig.is_empty() {
        return None;
    }
    let placed = PLACED.lock().unwrap_or_else(|e| e.into_inner());
    let mut best: Option<(Vec<u8>, f64)> = None;
    for (old, at, share) in placed.iter().rev().filter(|x| x.0.len().abs_diff(sig.len()) * 20 <= sig.len()) {
        let mut of: std::collections::HashMap<u64, std::collections::VecDeque<u8>> = Default::default();
        old.iter().zip(at).for_each(|(&x, &d)| of.entry(x).or_default().push_back(d));
        let mut last = 0u8;
        let on: Vec<u8> = sig
            .iter()
            .zip(mv)
            .map(|(x, &m)| {
                last = of.get_mut(x).and_then(|q| q.pop_front()).unwrap_or(last);
                if m { last } else { 0 }
            })
            .collect();
        let v = simulate(g, &on);
        if std::env::var("PC_REPLICA_LOG").is_ok_and(|v| v.trim() == "2") {
            eprintln!("[replica] an earlier placement: {v:.1} ms, {:.1} would do", base * share * REUSE_LOSS);
        }
        if v <= base * share * REUSE_LOSS && best.as_ref().is_none_or(|b| v < b.1) {
            best = Some((on, v));
        }
    }
    best
}

/// Where `search` keeps what it found: PC_PLACEMENT_DIR (`0` / `off`: nowhere), else `placements` under PERSEUS_DATA.
fn kept_dir() -> Option<std::path::PathBuf> {
    match std::env::var("PC_PLACEMENT_DIR").as_deref().map(str::trim) {
        Ok("0") | Ok("off") => None,
        Ok(d) if !d.is_empty() => Some(d.into()),
        _ => std::env::var_os("PERSEUS_DATA").filter(|d| !d.is_empty()).map(|d| std::path::Path::new(&d).join("placements")),
    }
}

/// `<before ms> <after ms> <device of each group>`, if it is one for this block.
fn read_kept(t: &str, g: &Groups<'_>) -> Option<(Vec<u8>, f64, f64)> {
    let mut w = t.split_whitespace();
    let (base, best) = (w.next()?.parse().ok()?, w.next()?.parse().ok()?);
    let on: Vec<u8> = w.next()?.bytes().map(|c| c.wrapping_sub(b'0')).collect();
    (on.len() == g.gs.len() && on.iter().all(|&d| (d as usize) < g.devs)).then_some((on, base, best))
}

/// Restarts per round, and PC_REPLICA_KICKS=<rounds> (with the search; default 12, 0 = none).
const KICKS: usize = 48;
fn search_kicks() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_REPLICA_KICKS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(12))
}

/// PC_REPLICA_STRANDS (with the search; on by default, `0` / `off` off): the search also tries strands.
fn search_strands() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::lanes::default_on("PC_REPLICA_STRANDS"))
}

/// PC_REPLICA_EVEN (with PC_STREAM_HELD; default off until an A/B wins): each linear's weight sums dealt to the
/// devices in equal shares, in their order (the first share on device 0). `1`: the linear's other steps but its
/// refreshes placed as usual, every other step on device 0 (one device runs the token, the others only their part of
/// each linear); `r`: the refreshes placed as usual too; `s`: every step but the sums placed as usual.
fn even_mode() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("PC_REPLICA_EVEN").unwrap_or_default().trim() {
        "1" => 1,
        "r" => 2,
        "s" => 3,
        _ => 0,
    })
}
fn even_on() -> bool {
    even_mode() > 0
}

/// A step's name without its counter (`sc_blk5_qkv_1198~raw` -> `sc_blk5_qkv`): the linear or the part it belongs to.
fn step_base(s: &str) -> &str {
    let s = s.split('~').next().unwrap_or(s);
    match s.rfind('_') {
        Some(i) if i + 1 < s.len() && s[i + 1..].bytes().all(|c| c.is_ascii_digit()) => &s[..i],
        _ => s,
    }
}

/// PC_REPLICA_EVEN: the weight sums without a home get their share's device (by their rows, in order: the sum whose
/// middle row falls in a device's share of the linear), a device's room for the block's rows kept (a sum that would
/// pass it goes to the device with the most room left); the groups that are neither a weight sum nor a step of a
/// linear (its refreshes excepted) stay on device 0.
#[allow(clippy::too_many_arguments)]
fn even_shares<W: DevWord>(b: &Bound<'_, W>, gs: &[(usize, usize)], srows: &[u32], home: &mut [u8], mv: &mut [bool], room: &[u32; MAX_DEVS], devs: usize) {
    let name = |k: usize| b.names.get(b.steps[gs[k].0].var as usize).map_or("", |s| step_base(s));
    let mut lin: Vec<(&str, Vec<usize>)> = vec![];
    for k in (0..gs.len()).filter(|&k| srows[k] > 0) {
        let n = name(k);
        match lin.iter_mut().find(|l| l.0 == n) {
            Some(l) => l.1.push(k),
            None => lin.push((n, vec![k])),
        }
    }
    let mut used = [0u64; MAX_DEVS];
    for (_, ks) in &lin {
        let free: Vec<usize> = ks.iter().copied().filter(|&k| home[k] == NO_HOME && mv[k]).collect();
        let total: u64 = free.iter().map(|&k| u64::from(srows[k])).sum();
        let mut before = 0u64;
        for &k in &free {
            let r = u64::from(srows[k]);
            let mut d = (((2 * before + r) * devs as u64) / (2 * total.max(1))).min(devs as u64 - 1) as usize;
            if used[d] + r > u64::from(room[d]) {
                d = (0..devs).max_by_key(|&x| u64::from(room[x]).saturating_sub(used[x])).unwrap_or(0);
            }
            used[d] += r;
            home[k] = d as u8;
            before += r;
        }
    }
    for k in (0..gs.len()).filter(|_| even_mode() < 3) {
        let refresh = matches!(b.steps[gs[k].0].op, StepOp::Bootstrap { .. } | StepOp::Finish { .. });
        let of_lin = lin.iter().any(|l| l.0 == name(k));
        let keep = if even_mode() == 2 { refresh || of_lin } else { !refresh && of_lin };
        if srows[k] == 0 && !keep {
            mv[k] = false;
        }
    }
    if std::env::var_os("PC_REPLICA_LOG").is_some() {
        let big = srows.iter().copied().max().unwrap_or(0);
        eprintln!("[replica] {}: even shares of {} linears, rows per device {:?} (room {:?}, largest sum {big} rows), {} movable groups left", b.label, lin.len(), &used[..devs], &room[..devs], mv.iter().filter(|&&m| m).count());
    }
}

/// PC_REPLICA_SEARCH: the placement search over every device (`search`) instead of the two-device greedy. Unset: on
/// with more than two devices; `1` / `on`: on two devices too (default off there until an A/B wins).
fn search_on(devs: usize) -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    devs > 2 || *V.get_or_init(|| matches!(std::env::var("PC_REPLICA_SEARCH").as_deref().map(str::trim), Ok("1") | Ok("on")))
}

/// Owner-computes placement: in program order, each movable group on the device where its inputs live (a slot's
/// home: where its version was written; an owned output's, the remote device), each input weighted by 1 / its
/// version's readers (a broadcast value counts little against a block's own); ties stay here. Lane-0 groups (finishes,
/// split refresh batches, unmovable steps) run here, their owned outputs homed there.
fn owner_place<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool]) -> Vec<u8> {
    let Groups { gs, grw, gc, gown, ns, devs, .. } = *g;
    // readers per slot version (a version = the group that wrote it, or the block's input: usize::MAX)
    let mut writer: Vec<usize> = vec![usize::MAX; ns];
    let mut readers: std::collections::HashMap<(u32, usize), u32> = std::collections::HashMap::new();
    let mut ver: Vec<Vec<usize>> = Vec::with_capacity(gs.len());
    for (k, (reads, writes)) in grw.iter().enumerate() {
        let v: Vec<usize> = reads.iter().map(|&s| writer[s as usize]).collect();
        for (&s, &w) in reads.iter().zip(&v) {
            *readers.entry((s, w)).or_insert(0) += 1;
        }
        ver.push(v);
        for &s in writes {
            writer[s as usize] = k;
        }
    }
    // ciphertext ownership (PC_REPLICA_CTOWN=1, default off): the two members of a refresh pair are two
    // ciphertexts of one activation (a CNN layer packed in two ciphertexts). The second member's output is homed on the
    // remote device (the plan copies it there, 14 MiB at the landing), so that ciphertext's activation follows it; a
    // group whose every input is broadcast (read by >= CTOWN_BCAST groups: a convolution's rotation grid) goes with the
    // pair member it feeds, when it feeds members of one device only (its chains of plaintext products and their
    // rotation accumulation). Same ops, same order: word-exact.
    let ctown = ctown();
    let member1: Vec<Vec<u32>> = gs
        .iter()
        .map(|&(lo, _)| match b.unit_of.get(lo).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]) {
            Some(u) if ctown && matches!(u.kind, UnitKind::Pair { .. }) && u.lo as usize == lo && u.hi - u.lo == 2 => rw(b, &b.steps[lo + 1]).1,
            _ => vec![],
        })
        .collect();
    // sink[k]: bit d set when group k feeds (before any refresh) a pair member that runs on device d (member c on c);
    // a single refresh, a finish or the block's end feed device 0
    let mut sink: Vec<u8> = vec![0; gs.len()];
    if ctown {
        let mut cons: Vec<Vec<(usize, u32)>> = vec![vec![]; gs.len()];
        let mut wr: Vec<usize> = vec![usize::MAX; ns];
        for (k, (reads, writes)) in grw.iter().enumerate() {
            for &s in reads {
                if let Some(p) = Some(wr[s as usize]).filter(|&p| p != usize::MAX) {
                    cons[p].push((k, s));
                }
            }
            for &s in writes {
                wr[s as usize] = k;
            }
        }
        for k in (0..gs.len()).rev() {
            let mut m = 0u8;
            for &(c, s) in &cons[k] {
                let lo = gs[c].0;
                m |= if !member1[c].is_empty() {
                    // which member of the pair reads slot s
                    if rw(b, &b.steps[lo + 1]).0.contains(&s) { 2 } else { 1 }
                } else if matches!(b.steps[lo].op, StepOp::Bootstrap { .. } | StepOp::Finish { .. }) {
                    1
                } else {
                    sink[c]
                };
            }
            sink[k] = if cons[k].is_empty() { 1 } else { m };
        }
    }
    let mut home: Vec<u8> = vec![0; ns];
    // PC_REPLICA_INPUT_SPLIT=1 (default off until an A/B wins): the block's inputs (slots read before any write, in
    // first-read order) homed half here, half there: a norm on the block's inputs is split like the one on the
    // residual adds (each device normalizes its half, the statistic summed across), the placement copying the second
    // half over where it pays
    if input_split() {
        let mut seen: Vec<bool> = vec![false; ns];
        let mut ins: Vec<u32> = vec![];
        for (reads, writes) in grw {
            for &s in reads {
                if !seen[s as usize] {
                    seen[s as usize] = true;
                    ins.push(s);
                }
            }
            for &s in writes {
                seen[s as usize] = true;
            }
        }
        let n = ins.len();
        for &s in &ins[n - n / 2..] {
            home[s as usize] = 1;
        }
    }
    let mut on = vec![0u8; gs.len()];
    // PC_REPLICA_TIE=load: the owner-computes work placed per device since the region's start (a tie goes to the
    // lighter device)
    let tie_load = tie_load();
    let tie_alt = tie_alt();
    let mut toggle = 0u8;
    // group k: one add of two product-sum chains' outputs (PF_SINC_BI_SPLIT's halves)
    let chain_of = |g: usize| gs.get(g).and_then(|&(lo, _)| b.unit_of.get(lo).filter(|&&u| u != NONE)).is_some_and(|&u| matches!(b.units[u as usize].kind, UnitKind::MultPtAddChain { .. }));
    let halves_sum = |k: usize| {
        let (lo, hi) = gs[k];
        hi - lo == 1 && matches!(b.steps[lo].op, StepOp::Add) && ver[k].len() == 2 && ver[k].iter().all(|&w| w != usize::MAX && chain_of(w))
    };
    let mut load = [0.0f64; MAX_DEVS];
    for (k, &(lo, _)) in gs.iter().enumerate() {
        let (reads, writes) = &grw[k];
        if b.cuts(lo) {
            load = [0.0; MAX_DEVS];
        }
        let d = if mv[k] && !b.cuts(lo) && gown[k].is_empty() {
            let mut score = [0.0f64; MAX_DEVS];
            let mut bcast = !reads.is_empty();
            for (&s, &w) in reads.iter().zip(&ver[k]) {
                let r = readers.get(&(s, w)).copied().unwrap_or(1).max(1);
                bcast &= r >= CTOWN_BCAST;
                score[home[s as usize] as usize] += 1.0 / r as f64;
            }
            if devs > 2 {
                // a tie (inputs in equal parts from several devices): the lightest of them so far
                let m = score.iter().fold(0.0f64, |a, &x| a.max(x));
                (0..devs).filter(|&d| score[d] + 1e-9 * m >= m && (m > 0.0 || d == 0)).min_by(|&a, &c| load[a].total_cmp(&load[c])).unwrap_or(0) as u8
            } else if score[1] > score[0] {
                1
            } else if tie_load && score[0] > 0.0 && score[1] > 0.0 && (score[1] - score[0]).abs() <= 1e-9 * score[0] {
                // inputs from both devices in equal parts: the lighter device so far
                (load[1] < load[0]) as u8
            } else if tie_alt && score[0] > 0.0 && score[1] > 0.0 && (score[1] - score[0]).abs() <= 1e-9 * score[0] && (tie_alt_all() || halves_sum(k)) {
                // the sum of two masked half sums, one from each device (a split stage's outputs): the devices in turn
                toggle ^= 1;
                1 - toggle
            } else {
                (ctown && bcast && sink[k] == 2 && !matches!(b.steps[lo].op, StepOp::Bootstrap { .. })) as u8
            }
        } else {
            0
        };
        if mv[k] {
            load[d as usize] += gc[k];
        }
        on[k] = d;
        for &s in writes {
            home[s as usize] = match gown[k].iter().find(|o| o.0 == s) {
                Some(&(_, od)) => od,
                None if member1[k].contains(&s) => 1,
                None => d,
            };
        }
    }
    on
}

/// PC_REPLICA_TIE: where owner-computes places a group that reads as much from each device. `altall` (the default;
/// 11-24 ABBA with PF_SINC_BI_SPLIT: Llama -0.07 s) = the two devices in turn (this device first); `alt` = in turn only
/// for a sum of two product-sum chains; `load` = the device with less owner-computes work so far in the region;
/// `here` = this device.
fn tie_mode() -> &'static str {
    static V: std::sync::OnceLock<&'static str> = std::sync::OnceLock::new();
    V.get_or_init(|| match std::env::var("PC_REPLICA_TIE").as_deref().map(str::trim) {
        Err(_) | Ok("") | Ok("altall") => "altall",
        Ok("alt") => "alt",
        Ok("load") => "load",
        Ok("here") | Ok("0") | Ok("off") => "here",
        Ok(v) => {
            eprintln!("[replica] PC_REPLICA_TIE={v}: not altall / alt / load / here; altall");
            "altall"
        }
    })
}

/// PC_REPLICA_TIE=load.
pub fn tie_load() -> bool {
    tie_mode() == "load"
}

/// PC_REPLICA_INPUT_SPLIT=1: owner-computes homes the second half of the block's inputs on the remote device.
pub fn input_split() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| matches!(std::env::var("PC_REPLICA_INPUT_SPLIT").as_deref().map(str::trim), Ok("1") | Ok("on")))
}

/// PC_REPLICA_TIE=altall: every such tie alternates (not only a sum of two product-sum chains).
fn tie_alt_all() -> bool {
    tie_mode() == "altall"
}

/// PC_REPLICA_TIE=alt or altall: such ties go to the two devices in turn (this device first).
pub fn tie_alt() -> bool {
    matches!(tie_mode(), "alt" | "altall")
}

/// PC_REPLICA_CTOWN's broadcast: an input read by at least this many groups counts as shared by both devices.
const CTOWN_BCAST: u32 = 4;

/// PC_REPLICA_CTOWN=1 (with the replica lane; default off until an A/B wins): ciphertext ownership in owner-computes
/// (`owner_place`): a refresh pair's second ciphertext and the work that feeds it or reads it on the remote device.
pub fn ctown() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| matches!(std::env::var("PC_REPLICA_CTOWN").as_deref().map(str::trim), Ok("1") | Ok("on")))
}

/// PC_REPLICA_PLACE: `comp` (the components), `owner` (owner-computes), `best` (owner-computes where it simulates
/// faster than the components), `split` (unset: the components, then each one left whole split by owner-computes where
/// that simulates faster: a norm's all-reduce), `hint` (PC_SCHED2's device hints).
pub fn place_mode() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("PC_REPLICA_PLACE").as_deref().map(str::trim) {
        Ok("comp") => 0,
        Ok("owner") => 1,
        Ok("best") => 2,
        Err(_) | Ok("") | Ok("split") => 3,
        Ok("hint") => 4,
        Ok(v) => {
            eprintln!("[replica] PC_REPLICA_PLACE={v}: not comp / owner / best / split / hint; split");
            3
        }
    })
}

/// Whether the block carries PC_SCHED2's device hints and the placement follows them (PC_REPLICA_PLACE unset or
/// `hint`).
pub fn hinted<W: DevWord>(b: &Bound<'_, W>) -> bool {
    let unset = std::env::var("PC_REPLICA_PLACE").map_or(true, |v| v.trim().is_empty());
    (place_mode() == 4 || unset) && b.hint.contains(&1)
}

/// Whether step / unit `i` may run on the replica.
fn movable<W: DevWord>(b: &Bound<'_, W>, i: usize, holds: &dyn Fn(RouteKind) -> bool, pt_ok: &dyn Fn(u32) -> bool, sums: bool) -> bool {
    if b.cuts(i) {
        return false;
    }
    let unit = b.unit_of.get(i).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]);
    if let Some(u) = unit {
        match &u.kind {
            UnitKind::Refresh { .. } => return false,
            // a refresh pair whole on the replica (PC_REPLICA_BTS: the remote device's compute stream runs it)
            UnitKind::Pair { kind, .. } => return bts_mode() & 2 != 0 && holds(*kind),
            UnitKind::MultPtAdd { pt, .. } if !pt_ok(*pt) => return false,
            UnitKind::MultPtAddChain { head, pts, .. } if !(head.is_none_or(|h| pt_ok(h)) && pts.iter().all(|&p| pt_ok(p))) => return false,
            _ => {}
        }
        return (u.lo as usize..u.hi as usize).all(|j| step_movable(b, j, holds, pt_ok, sums));
    }
    step_movable(b, i, holds, pt_ok, sums)
}

fn step_movable<W: DevWord>(b: &Bound<'_, W>, i: usize, holds: &dyn Fn(RouteKind) -> bool, pt_ok: &dyn Fn(u32) -> bool, sums: bool) -> bool {
    match &b.steps[i].op {
        StepOp::Finish { .. } => false,
        StepOp::CoeffSum { .. } => sums,
        StepOp::MultPt(p) | StepOp::AddPt(p) => pt_ok(*p),
        StepOp::Bootstrap { kind, .. } => bts_mode() & 1 != 0 && holds(*kind),
        _ => true,
    }
}

/// PC_REPLICA_SUMS (with the replica lane; on by default, `0` / `off` off): streamed-weight sums (a decoder's linears)
/// may run on a replica, from weight frames of its own.
pub fn sums() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::lanes::default_on("PC_REPLICA_SUMS"))
}

/// PC_REPLICA_BTS (with the replica lane, on by default; `0` / `off` off): single refreshes and refresh pairs may move
/// onto the remote device with the replica's components (run on its compute stream, handed over by events).
pub fn bts() -> bool {
    bts_mode() != 0
}

/// PC_REPLICA_BTS's refreshes: bit 0 single refreshes, bit 1 refresh pairs (`1` / `on` both, `single`, `pair`).
pub fn bts_mode() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("PC_REPLICA_BTS").as_deref().map(str::trim) {
        Ok("0") | Ok("off") => 0,
        Ok("single") => 1,
        Ok("pair") => 2,
        _ => 3,
    })
}

/// The replica plan of `b` on `devs` devices (this one and `devs - 1` replicas). `holds`: the route families the
/// replicas hold; `pt_ok`: the plaintexts they hold a copy of; `owned`: per step (a finish, a split refresh batch's
/// first step), the output slots its remote parts leave in a replica's slots too, and which (ownership, PC_OWN; empty =
/// none); `copy_ms`: one ciphertext copied across the devices at a level (ms); `force_all` (PC_REPLICA=all, a
/// correctness drill): every movable step on a replica.
#[allow(clippy::too_many_arguments)]
pub fn plan<W: DevWord>(b: &Bound<'_, W>, devs: usize, holds: &dyn Fn(RouteKind) -> bool, pt_ok: &dyn Fn(u32) -> bool, sums: bool, owned: &dyn Fn(usize) -> Vec<(u32, u8)>, copy_ms: &dyn Fn(u32) -> f64, home_of: &dyn Fn(usize) -> Option<u8>, before: &dyn Fn(usize) -> Option<u8>, force_all: bool) -> ReplicaSched {
    let devs = devs.clamp(2, MAX_DEVS);
    let n = b.steps.len();
    let ns = b.n_slots.max(1) + 1;
    let gs = groups(b);
    let grw: Vec<(Vec<u32>, Vec<u32>)> = gs.iter().map(|&g| group_rw(b, g, ns)).collect();
    let gc: Vec<f64> = gs.iter().map(|&(lo, hi)| (lo..hi).map(|j| if hi - lo == 1 && parted(b, j).is_some() { cost_alone(b, j, traced()) } else { cost(b, j) }).sum()).collect();
    let mate: Vec<bool> = if parts_on() { gs.iter().map(|&(lo, _)| parted(b, lo).is_some_and(|u| (u.lo as usize) < lo)).collect() } else { vec![] };
    let unit_at = |lo: usize| b.unit_of.get(lo).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]);
    let splits = |lo: usize| matches!(b.steps[lo].op, StepOp::Finish { .. }) || unit_at(lo).is_some_and(|u| matches!(u.kind, UnitKind::Refresh { .. }));
    // ownership: the slots a lane-0 group (a finish, a split refresh batch) leaves on a helper
    let gown: Vec<Vec<(u32, u8)>> = gs.iter().enumerate().map(|(k, &(lo, _))| if splits(lo) { owned(lo).into_iter().filter(|o| grw[k].1.contains(&o.0)).collect() } else { vec![] }).collect();
    let share: Vec<Vec<f64>> = gs.iter().zip(&gown).map(|(&(lo, _), o)| if splits(lo) { shares(b, lo, o, devs) } else { vec![] }).collect();
    let mut icp = vec![copy_ms(0); ns];
    for (_, s, m) in b.inputs.iter().filter(|i| (i.1 as usize) < ns) {
        icp[*s as usize] = copy_ms(m.level);
    }
    let gwc: Vec<Vec<f64>> = gs.iter().zip(&grw).map(|(&g, (_, w))| w.iter().map(|&s| copy_ms(written_level(b, g, s))).collect()).collect();
    let gdyn: Vec<bool> = gs.iter().map(|&(lo, _)| b.cuts(lo)).collect();
    let mut mv = movable_groups(b, &gs, holds, pt_ok, sums);
    // PC_STREAM_HELD: the weight sums' rows, and where they are kept
    let (mut srows, mut home, mut base, mut room) = (vec![], vec![], vec![], [u32::MAX; MAX_DEVS]);
    if held_share(devs).is_some() && sums && !b.coeff_sums.is_empty() {
        let sum_rows = |j: usize| if let StepOp::CoeffSum { c } = b.steps[j].op { b.coeff_sums[c as usize].rows.len() as u32 } else { 0 };
        srows = gs.iter().map(|&(lo, hi)| (lo..hi).map(sum_rows).sum()).collect::<Vec<u32>>();
        home = gs.iter().zip(&srows).map(|(&(lo, _), &r)| if r > 0 { home_of(lo).unwrap_or(NO_HOME) } else { NO_HOME }).collect::<Vec<u8>>();
        room = held_room(srows.iter().sum(), devs);
        // what an earlier class of the block keeps there already
        for (&r, &h) in srows.iter().zip(&home).filter(|(_, &h)| (h as usize) < devs) {
            room[h as usize] = if room[h as usize] == u32::MAX { u32::MAX } else { room[h as usize].saturating_sub(r) };
        }
        if held_block() {
            // the rows placed here for the first time: alike on the devices their block is kept on
            let at = |lo: usize| if let StepOp::CoeffSum { c } = b.steps[lo].op { b.coeff_sums[c as usize].rows.first().and_then(|&r| b.stream_src.home(r)) } else { None };
            base = gs.iter().zip(&srows).map(|(&(lo, _), &r)| if r > 0 { at(lo).map_or(NO_HOME, |h| h.0) } else { NO_HOME }).collect::<Vec<u8>>();
            room = [0; MAX_DEVS];
            for ((&(lo, _), &r), _) in gs.iter().zip(&srows).zip(&home).filter(|((_, &r), &h)| r > 0 && h == NO_HOME) {
                let (first, n) = at(lo).map_or((0, devs), |h| (h.0 as usize, h.1 as usize));
                room[first..first + n].iter_mut().for_each(|x| *x += if n == devs { r } else { r.div_ceil(n as u32) });
            }
            room.iter_mut().filter(|x| **x > 0).for_each(|x| *x += HELD_SPARE);
        }
    }
    if even_on() && !srows.is_empty() && !held_block() && !force_all {
        even_shares(b, &gs, &srows, &mut home, &mut mv, &room, devs);
    }
    // PC_KV_HOMES: the K/V states a helper keeps (`Bound::slot_home`) are there when the block starts, the q.K^T groups
    // that read them (and nothing another helper keeps) run there
    let v0 = slot_valid0(b, ns, devs);
    if !v0.is_empty() && !force_all {
        kv_homes_pin(b, &gs, &grw, &mut home, &mut mv, ns, devs);
    }
    // the block's outputs, by the group that writes each last (they end on this device)
    let mut last_outs: Vec<Vec<u32>> = vec![];
    if !force_all && search_on(devs) && dma() && outs_early() {
        last_outs = vec![vec![]; gs.len()];
        let mut seen = std::collections::BTreeSet::new();
        for s in b.outputs.iter().map(|o| o.1).filter(|&s| (s as usize) < ns && seen.insert(s) && !kept_there(b, s)) {
            if let Some(k) = grw.iter().rposition(|(_, w)| w.contains(&s)) {
                last_outs[k].push(s);
            }
        }
    }
    let (fan, readers) = if !force_all && search_on(devs) && dup_on() && dma() { fans(b, &gs, &grw, &gc, &gwc, &mv, ns) } else { (vec![], vec![]) };
    let g = Groups { gs: &gs, grw: &grw, gc: &gc, gown: &gown, share: &share, icp: &icp, gwc: &gwc, gdyn: &gdyn, fan: &fan, readers: &readers, srows: &srows, home: &home, room, base: &base, outs: &last_outs, mate: &mate, v0: &v0, ns, devs };
    let pm = place_mode();
    // PC_SCHED2's device hints (the compiler's two-device schedule): each movable group where its ops were scheduled
    let hinted = !force_all && hinted(b);
    let on_hint = || -> Vec<u8> { gs.iter().zip(&mv).map(|(&(lo, hi), &m)| (m && (lo..hi).any(|j| b.hint.get(j) == Some(&1))) as u8).collect() };
    let searching = !force_all && search_on(devs);
    let owner_on = (searching || pm > 0 && pm < 4 && !force_all && !hinted).then(|| owner_place(b, &g, &mv));
    let (mut hint_ms, mut hint) = (0.0, false);
    let (mut on, base, mut best) = if force_all {
        // the replicas in turn
        let mut k = 0usize;
        let on = mv
            .iter()
            .map(|&m| {
                k += m as usize;
                if m { 1 + (k % (devs - 1)) as u8 } else { 0 }
            })
            .collect();
        (on, 0.0, 0.0)
    } else if searching {
        let ow = owner_on.clone().unwrap_or_default();
        let mut starts = vec![vec![0u8; gs.len()], ow.clone()];
        if hinted {
            starts.push(on_hint());
        }
        if let Some(c) = chains(&g, &mv) {
            let width = block_width().unwrap_or(1) as u8;
            starts.extend((width > 1).then(|| spread(b, &g, &mv, &c, width, &gs.iter().map(|&(lo, _)| before(lo).unwrap_or(NO_HOME)).collect::<Vec<_>>())));
            starts.push(c);
        }
        search(b, &g, &mv, &ow, &starts)
    } else if hinted {
        let on = on_hint();
        let v = simulate(&g, &on);
        // per block: the components' placement on the same order instead when it simulates faster
        let (on_c, base, v_c) = place(b, &g, &mv, None);
        hint_ms = v;
        hint = v <= v_c + MIN_GAIN_MS;
        if hint {
            (on, base, v)
        } else {
            (on_c, base, v_c)
        }
    } else {
        place(b, &g, &mv, owner_on.as_deref().filter(|_| pm == 3))
    };
    // PC_REPLICA_PLACE=owner / best: owner-computes placement (each movable group where its inputs live, a widely
    // read value counting less: a norm's statistic is broadcast, each device normalizes its own blocks), alone or
    // when it simulates faster than the components
    let (mut owner_ms, mut owner) = (0.0, false);
    if let (Some(on2), true) = (owner_on, (pm == 1 || pm == 2) && !searching) {
        let v2 = simulate(&g, &on2);
        owner_ms = v2;
        if pm == 1 || v2 + MIN_GAIN_MS <= best {
            on = on2;
            best = v2;
            owner = true;
        }
    }
    let own_at: std::collections::HashMap<usize, Vec<(u32, u8)>> = gs.iter().zip(&gown).filter(|(_, o)| !o.is_empty()).map(|(&(lo, _), o)| (lo, o.clone())).collect();
    if !srows.is_empty() {
        // the sums where their rows are kept; a device over its room gives its last ones to one under
        let mut n = [0u32; MAX_DEVS];
        for k in (0..gs.len()).filter(|&k| srows[k] > 0) {
            let free = home[k] == NO_HOME;
            on[k] = g.at(k, &on) as u8;
            if free && n[on[k] as usize] + srows[k] > room[on[k] as usize] && mv[k] {
                on[k] = (0..devs).max_by_key(|&d| room[d].saturating_sub(n[d])).unwrap_or(0) as u8;
            }
            if free {
                n[on[k] as usize] += srows[k];
            }
        }
    }
    // PC_KV_HOMES: the q.K^T groups pinned to a helper (kv_homes_pin), whatever the search left them on
    for (k, &h) in home.iter().enumerate().filter(|&(k, &h)| h != NO_HOME && srows.get(k).is_none_or(|&r| r == 0)) {
        on[k] = h;
    }
    // PC_REPLICA_FOLLOW (default off until an A/B wins): in program order, a lone key switch (a Rotate / Conjugate
    // group of one step) runs where its one input was written, and an accumulation (an Affine unit, a lone Add) where
    // most of its inputs were (ties stay): each chain of rotated baby sums is summed on the device that computed the
    // sums, and one ciphertext crosses instead of one per term. The LM head: helper 1 rotated and summed every
    // device's baby sums (187 copies into it, busy 107 ms against ~55 on the others). `1`: kept when the block
    // simulates no slower; `2`: always; `3`: always where it moved at least 8 sums (whole chains: the LM head), else as
    // `1`.
    let fmode = follow_mode();
    if searching && fmode > 0 {
        let mut writer: Vec<usize> = vec![usize::MAX; ns];
        let mut on2 = on.clone();
        let (mut n_rot, mut n_acc) = (0usize, 0usize);
        let isfan = |k: usize| fan.get(k).copied().unwrap_or(false);
        for (k, (reads, writes)) in grw.iter().enumerate() {
            let free = mv[k] && home.get(k).is_none_or(|&h| h == NO_HOME) && srows.get(k).is_none_or(|&r| r == 0) && !isfan(k);
            if free {
                let (lo, hi) = gs[k];
                let unit = b.unit_of.get(lo).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize].kind);
                let lone_ks = hi - lo == 1 && unit.is_none() && matches!(b.steps[lo].op, StepOp::Rotate { .. } | StepOp::Conjugate { .. });
                let acc = match unit {
                    Some(UnitKind::Affine { .. }) => true,
                    None => hi - lo == 1 && matches!(b.steps[lo].op, StepOp::Add),
                    _ => false,
                };
                let at = |s: u32, on2: &[u8]| Some(writer[s as usize]).filter(|&p| p != usize::MAX && !isfan(p)).map(|p| g.at(p, on2));
                if lone_ks && reads.len() == 1 {
                    if let Some(d) = at(reads[0], &on2).filter(|&d| d != on2[k] as usize) {
                        on2[k] = d as u8;
                        n_rot += 1;
                    }
                } else if acc {
                    let mut cnt = [0u32; MAX_DEVS];
                    for &s in reads {
                        if let Some(d) = at(s, &on2) {
                            cnt[d] += 1;
                        }
                    }
                    let cur = on2[k] as usize;
                    if let Some(d) = (0..devs).filter(|&d| cnt[d] > cnt[cur]).max_by_key(|&d| cnt[d]) {
                        on2[k] = d as u8;
                        n_acc += 1;
                    }
                }
            }
            for &w in writes {
                writer[w as usize] = k;
            }
        }
        if n_rot + n_acc > 0 {
            let (v1, v2) = (simulate(&g, &on), simulate(&g, &on2));
            let keep = fmode == 2 || (fmode == 3 && n_acc >= 8) || v2 <= v1;
            if std::env::var_os("PC_REPLICA_LOG").is_some() {
                eprintln!("[replica] {}: PC_REPLICA_FOLLOW: {n_rot} key switches and {n_acc} sums moved to their inputs' device, simulated {v1:.1} -> {v2:.1} ms{}", b.label, if keep { "" } else { " (not kept)" });
            }
            if keep {
                on = on2;
                best = v2;
            }
        }
    }
    // a group several devices run: its place the first of them, the others beside it
    let mut beside = vec![0u8; n];
    if !fan.is_empty() {
        for (k, m) in runs_on(&g, &on).into_iter().enumerate().filter(|&(k, _)| fan[k]) {
            on[k] = m.trailing_zeros() as u8;
            beside[gs[k].0] = m & (m - 1);
        }
    }
    let mut place_of = vec![0u8; n];
    for (k, &(lo, hi)) in gs.iter().enumerate() {
        for j in lo..hi {
            place_of[j] = on[k];
        }
    }
    // a product batch whose members landed on both devices issues one by one; one on a single device stays a batch
    let split_unit: Vec<bool> = b.units.iter().map(|u| (matches!(u.kind, UnitKind::Mult { .. }) && splitk() || parts_on() && one_recipe(u)) && (u.lo as usize..u.hi as usize).any(|j| place_of[j] != place_of[u.lo as usize])).collect();
    // (PC_REPLICA_PARTS) but those of its members that follow one another on one device, a batch of their own
    let mut parts: Vec<Unit> = vec![];
    for u in b.units.iter().zip(&split_unit).filter(|(u, s)| **s && parts_on() && one_recipe(u)).map(|x| x.0) {
        let mut lo = u.lo as usize;
        while lo < u.hi as usize {
            let hi = (lo + 1..u.hi as usize).find(|&j| place_of[j] != place_of[lo]).unwrap_or(u.hi as usize);
            if hi - lo >= 2 {
                parts.push(part(u, lo, hi));
            }
            lo = hi;
        }
    }
    let part_hi: std::collections::HashMap<usize, usize> = parts.iter().map(|u| (u.lo as usize, u.hi as usize)).collect();
    // PC_REPLICA_LOG: this placement by the traced costs, whichever it was searched with
    let traced_ms = if std::env::var_os("PC_REPLICA_LOG").is_some() {
        let unit_split = |lo: usize| b.unit_of.get(lo).is_some_and(|&u| u != NONE && split_unit[u as usize]);
        let gc: Vec<f64> = gs.iter().map(|&(lo, hi)| (lo..hi).map(|j| if hi - lo == 1 { cost_alone(b, j, true) } else { cost_as(b, j, true) }).sum()).collect();
        let mate: Vec<bool> = gs.iter().map(|&(lo, hi)| hi - lo == 1 && recipe(b, lo).is_some_and(|u| (u.lo as usize) < lo) && (parts_on() || !unit_split(lo))).collect();
        let g = Groups { gc: &gc, mate: &mate, srows: &[], home: &[], ..g };
        [simulate(&g, &vec![0; gs.len()]), simulate(&g, &on)]
    } else {
        [0.0; 2]
    };
    let mut rs = ReplicaSched { traced_ms, dev: vec![0; n], copies: vec![vec![]; n], wait: vec![vec![]; n], signal: vec![false; n], own: vec![vec![]; n], dup: vec![0; n], dup_wait: Default::default(), dup_signal: Default::default(), split_unit: split_unit.clone(), parts, base_ms: base, saving_ms: base - best, owner_ms, owner, hint_ms, hint, ..Default::default() };
    // per slot: devices holding the current version (a bit each), the version's producer per device (the step that
    // wrote it there, or the step whose copy brought it), the time it is usable per device (static model)
    let mut valid: Vec<u8> = if v0.is_empty() { vec![1; ns] } else { v0.clone() };
    let mut prod: Vec<[u32; MAX_DEVS]> = vec![[NONE; MAX_DEVS]; ns];
    let mut ready: Vec<[f64; MAX_DEVS]> = vec![[0.0; MAX_DEVS]; ns];
    // per slot, device and receiver: the receiver's latest copy of this device's version of the slot (a write here
    // must wait for it), within the current region
    let mut copied_by: Vec<[[u32; MAX_DEVS]; MAX_DEVS]> = vec![[[NONE; MAX_DEVS]; MAX_DEVS]; ns];
    // per slot and device: the latest step of a replica that read or wrote its version (its copies included), within
    // the current region (an owned write there by the remote device's services waits for it)
    let mut acc1: Vec<[u32; MAX_DEVS]> = vec![[NONE; MAX_DEVS]; ns];
    // per slot and device: the latest owning step (this device's) whose remote services copied into a replica's buffer
    // of the slot, within the current region: whatever writes that buffer later (a replica step, a copy onto the
    // replica) waits for it, whichever device holds the slot's current version by then (this device may have rewritten
    // it since)
    let mut own_last: Vec<[u32; MAX_DEVS]> = vec![[NONE; MAX_DEVS]; ns];
    // PC_REPLICA_DMA: per slot and device, the latest step of that device that read or wrote its buffer of the slot
    // (within the current region): an early copy onto it waits for it (it no longer runs on that device's stream)
    let mut acc: Vec<[u32; MAX_DEVS]> = vec![[NONE; MAX_DEVS]; ns];
    let dma = dma();
    let n_id = n as u32;
    // where each early copy is issued (step index it precedes)
    let mut xat: Vec<usize> = vec![];
    // per group's first step: the group's end (its event is recorded once the whole group issued: a unit issued step by
    // step records it after its last step, so a copy waiting for it is issued after the group)
    let mut gend: Vec<usize> = (1..=n).collect();
    let pos = |q: u32, xat: &[usize]| -> usize {
        if q == NONE {
            usize::MAX
        } else if let Some((i, _)) = dup_of(q) {
            i as usize
        } else if q < n_id {
            q as usize
        } else {
            xat[(q - n_id) as usize]
        }
    };
    rs.early = vec![vec![]; n];
    let mut t = [0.0f64; MAX_DEVS];
    // an id (a step, a step beside its device, or a copy) gets its event recorded; is it another stream's than device `d`'s
    // steps; where it is issued by
    fn mark(rs: &mut ReplicaSched, q: u32, n_id: u32) {
        if dup_of(q).is_some() {
            rs.dup_signal.insert(q);
        } else if q < n_id {
            rs.signal[q as usize] = true;
        }
    }
    let foreign = |q: u32, d: usize, dev: &[u8]| match dup_of(q) {
        Some((_, e)) => e as usize != d,
        None => q >= n_id || dev[q as usize] as usize != d,
    };
    // per receiver, where its latest copy is issued: the next one not before it (`copies_in_order`)
    let in_order = !force_all && search_on(devs) && copies_in_order();
    let mut last_at = [0usize; MAX_DEVS];
    // the block's outputs and the last step that writes each (copied here at once, `outs_early`)
    let outs = !force_all && search_on(devs) && dma && outs_early();
    let last_w: std::collections::HashMap<u32, usize> = b.outputs.iter().map(|o| o.1).filter(|&s| outs && (s as usize) < ns).map(|s| (s, (0..n).rev().find(|&j| rw(b, &b.steps[j]).1.contains(&s)).unwrap_or(n))).collect();
    let latest = |t: &[f64; MAX_DEVS]| t.iter().fold(0.0f64, |a, &x| a.max(x));
    let mut region_lo = 0usize;
    // PC_ISSUE_ORDER=sim: the issue groups with their static start times and devices (a bit each)
    let mut gl: Vec<(usize, usize, f64, u32)> = vec![];
    let mut vcp = icp.clone();
    let mut i = 0usize;
    while i < n {
        if b.cuts(i) {
            // its copies back are issued in the region before it (a dynamic step runs alone between two graph
            // segments), after their producers' events there; then both devices join, the waits restart and the
            // versions stay where they are
            let (r, _) = rw(b, &b.steps[i]);
            let mut waits = vec![];
            for s in r.into_iter().filter(|&s| (s as usize) < ns) {
                let su = s as usize;
                if valid[su] & 1 == 0 && !rs.copies[i].iter().any(|c| c.0 == s) {
                    for q in copied_by[su][0] {
                        if q != NONE && pos(q, &xat) >= region_lo && !waits.contains(&q) {
                            waits.push(q);
                            mark(&mut rs, q, n_id);
                        }
                    }
                    let from = holder(valid[su], &ready[su], 0);
                    let p = prod[su][from];
                    let p = if p != NONE && pos(p, &xat) >= region_lo { p } else { NONE };
                    if p != NONE {
                        mark(&mut rs, p, n_id);
                    }
                    rs.copies[i].push((s, p, from as u8));
                    rs.n_copies += 1;
                    valid[su] |= 1;
                    prod[su][0] = i as u32;
                    ready[su][0] = ready[su][from] + vcp[su];
                    copied_by[su][from][0] = i as u32;
                }
            }
            rs.wait[i] = waits;
            t = [latest(&t); MAX_DEVS];
            copied_by.iter_mut().for_each(|x| *x = [[NONE; MAX_DEVS]; MAX_DEVS]);
            acc1.iter_mut().for_each(|x| *x = [NONE; MAX_DEVS]);
            own_last.iter_mut().for_each(|x| *x = [NONE; MAX_DEVS]);
            acc.iter_mut().for_each(|x| *x = [NONE; MAX_DEVS]);
            region_lo = i;
        }
        let unit = b.unit_of.get(i).filter(|&&u| u != NONE && !split_unit[u as usize]).map(|&u| &b.units[u as usize]);
        let hi = unit.map_or_else(|| part_hi.get(&i).copied().unwrap_or(i + 1), |u| u.hi as usize).max(i + 1);
        gend[i] = hi;
        let (mut reads, mut writes): (Vec<u32>, Vec<u32>) = (vec![], vec![]);
        let mut c = 0.0;
        for j in i..hi {
            let (r, w) = rw(b, &b.steps[j]);
            for s in r {
                // a read of a slot an earlier step of the unit wrote is internal to the unit
                if !writes.contains(&s) && !reads.contains(&s) {
                    reads.push(s);
                }
            }
            for s in w {
                if !writes.contains(&s) {
                    writes.push(s);
                }
            }
            c += if parted(b, j).is_some() { cost_alone(b, j, traced()) * if j > i { FOLLOW } else { 1.0 } } else { cost(b, j) };
        }
        let reads: Vec<u32> = reads.into_iter().filter(|&s| (s as usize) < ns).collect();
        let writes: Vec<u32> = writes.into_iter().filter(|&s| (s as usize) < ns).collect();
        let is_fin = matches!(b.steps[i].op, StepOp::Finish { .. });
        // data arrival on device d (static model)
        let arrive = |d: usize, valid: &[u8], ready: &[[f64; MAX_DEVS]]| -> f64 {
            let mut x = 0.0f64;
            for &s in &reads {
                let s = s as usize;
                if valid[s] & (1 << d) != 0 {
                    x = x.max(ready[s][d]);
                } else {
                    x = x.max(ready[s][holder(valid[s], &ready[s], d)] + vcp[s]);
                }
            }
            x
        };
        let d0 = if is_fin { 0 } else { place_of[i] as usize };
        let own = if d0 == 0 { own_at.get(&i).cloned().unwrap_or_default() } else { vec![] };
        let war = |q: u32, waits: &mut Vec<u32>, rs: &mut ReplicaSched, xat: &[usize]| {
            if q != NONE && pos(q, xat) >= region_lo && (q as usize) != i {
                if !waits.contains(&q) {
                    waits.push(q);
                }
                mark(rs, q, n_id);
            }
        };
        // its device, then the helpers that run it too
        let besides = beside[i];
        let runs: Vec<usize> = std::iter::once(d0).chain((1..devs).filter(|&e| besides & 1 << e != 0)).collect();
        let mut waits_of: Vec<Vec<u32>> = vec![];
        let mut f_of = [0.0f64; MAX_DEVS];
        let mut first = f64::INFINITY;
        for &d in &runs {
        // copies onto d of the slots it reads that are not valid there
        let start = t[d].max(arrive(d, &valid, &ready));
        first = first.min(start);
        let mut waits: Vec<u32> = vec![];
        for &s in &reads {
            let su = s as usize;
            if valid[su] & (1 << d) != 0 {
                // a version the other device's step left here (ownership), or an early copy brought: after its event
                let p = prod[su][d];
                if p != NONE && pos(p, &xat) >= region_lo && (p as usize) != i && foreign(p, d, &rs.dev) && !waits.contains(&p) {
                    waits.push(p);
                    mark(&mut rs, p, n_id);
                }
            }
            if valid[su] & (1 << d) == 0 && dma {
                // an early copy: after the version's producer there and every access of d's buffer of the slot since
                // its last write (d's steps, the other device's copies of it, an owned write), issued right after the
                // last of those; this step waits for it
                let mut cw: Vec<u32> = vec![];
                let from = holder(valid[su], &ready[su], d);
                let wp = prod[su][d];
                let wp = if wp != NONE && foreign(wp, d, &rs.dev) { wp } else { NONE };
                for q in [prod[su][from], acc[su][d]].into_iter().chain(copied_by[su][d]).chain([if d > 0 { own_last[su][d] } else { NONE }, wp]) {
                    if q != NONE && pos(q, &xat) >= region_lo && (q as usize) != i && !cw.contains(&q) {
                        cw.push(q);
                    }
                }
                let at_min = if region_lo > 0 { region_lo + 1 } else { 0 };
                let at = cw.iter().map(|&q| if let Some((j, _)) = dup_of(q) { gend[j as usize] } else if q < n_id { gend[q as usize] } else { xat[(q - n_id) as usize] }).max().unwrap_or(0).max(at_min).max(if in_order { last_at[d] } else { 0 }).min(i);
                last_at[d] = at;
                for &q in &cw {
                    mark(&mut rs, q, n_id);
                }
                let c = rs.xc.len() as u32;
                rs.xc.push(XCopy { slot: s, from: from as u8, to: d as u8, waits: cw, at: at as u32, ms: vcp[su] });
                xat.push(at);
                rs.early[at].push(c);
                waits.push(n_id + c);
                rs.n_copies += 1;
                copied_by[su][d] = [NONE; MAX_DEVS];
                valid[su] |= 1 << d;
                prod[su][d] = n_id + c;
                ready[su][d] = start;
                copied_by[su][from][d] = n_id + c;
            } else if valid[su] & (1 << d) == 0 {
                // the copy overwrites d's (stale) version: after the other device's copies of that version, and on the
                // replica after the last owned copy into that buffer
                for q in copied_by[su][d] {
                    war(q, &mut waits, &mut rs, &xat);
                }
                if d > 0 {
                    war(own_last[su][d], &mut waits, &mut rs, &xat);
                }
                copied_by[su][d] = [NONE; MAX_DEVS];
                let from = holder(valid[su], &ready[su], d);
                let p = prod[su][from];
                let p = if p != NONE && pos(p, &xat) >= region_lo { p } else { NONE };
                if p != NONE {
                    mark(&mut rs, p, n_id);
                }
                rs.copies[i].push((s, p, from as u8));
                rs.n_copies += 1;
                valid[su] |= 1 << d;
                prod[su][d] = i as u32;
                ready[su][d] = start;
                // the other device's version was read by this step's copy
                copied_by[su][from][d] = i as u32;
            }
        }
        waits_of.push(waits);
        f_of[d] = start + c;
        }
        // a finish reads its inputs on this device, and the remote device's part of it reads them there (its own
        // copies, inside the service): nothing more to model
        for (&d, waits) in runs.iter().zip(&mut waits_of) {
        for &s in &writes {
            // write after read: another device copied this device's version of s since its last write here
            for q in copied_by[s as usize][d] {
                war(q, waits, &mut rs, &xat);
            }
            // write after write: a version here written from the other device's step (an owned output, written by
            // the remote device's services on another stream) lands before this write
            let p = prod[s as usize][d];
            if p != NONE && foreign(p, d, &rs.dev) {
                war(p, waits, &mut rs, &xat);
            }
            if d > 0 {
                war(own_last[s as usize][d], waits, &mut rs, &xat);
            }
        }
        if d != d0 {
            continue;
        }
        for &(s, od) in &own {
            // the remote part writes the replica's s: after every step of that replica that read or wrote it (this
            // step's fork comes after its waits), and the other replicas' copies of its version (those back here were
            // read by this device's steps, before this one on its stream)
            war(acc1[s as usize][od as usize], waits, &mut rs, &xat);
            for &q in &copied_by[s as usize][od as usize][1..] {
                war(q, waits, &mut rs, &xat);
            }
        }
        }
        for (&e, waits) in runs.iter().zip(waits_of).rev() {
            if e == d0 {
                rs.wait[i].extend(waits);
            } else {
                rs.dup[i] |= 1 << e;
                rs.dup_wait.insert((i as u32, e as u8), waits);
            }
        }
        let d = d0;
        // (a finish launches on every device)
        gl.push((i, hi, first, if is_fin { (1 << devs) - 1 } else { runs.iter().fold(0, |m, &e| m | 1 << e) }));
        let f = if is_fin {
            // a share on each device after its inputs
            let at = arrive(0, &valid, &ready);
            let mut end = 0.0f64;
            for (e, h) in shares(b, i, &own, devs).into_iter().enumerate().filter(|&(e, h)| e == 0 || h > 0.0) {
                t[e] = t[e].max(at) + c * h;
                end = end.max(t[e]);
            }
            end
        } else {
            for &e in &runs {
                t[e] = f_of[e];
            }
            t[d]
        };
        for &e in &runs {
            let id = if e == d { i as u32 } else { dup_id(i as u32, e as u8) };
            for &s in reads.iter().chain(&writes) {
                acc[s as usize][e] = id;
                if e > 0 {
                    acc1[s as usize][e] = id;
                }
            }
        }
        for &s in &writes {
            let su = s as usize;
            vcp[su] = copy_ms(written_level(b, (i, hi), s));
            if let Some(&(_, od)) = own.iter().find(|o| o.0 == s) {
                // owned: valid on both devices, the replica's readers after this step's event (PC_OWN_LAZY: on the
                // remote device only, this device's readers copy it over after this step's event)
                let od = od as usize;
                own_last[su][od] = i as u32;
                prod[su] = [NONE; MAX_DEVS];
                prod[su][od] = i as u32;
                ready[su][od] = f;
                valid[su] = 1 << od;
                if !own_lazy() {
                    valid[su] |= 1;
                    prod[su][0] = i as u32;
                    ready[su][0] = f;
                }
                copied_by[su][0] = [NONE; MAX_DEVS];
                copied_by[su][od] = [NONE; MAX_DEVS];
                acc1[su][od] = NONE;
                continue;
            }
            valid[su] = 1 << d;
            prod[su] = [NONE; MAX_DEVS];
            prod[su][d] = i as u32;
            ready[su][d] = f;
            // the copies of d's old version are waited for; those of the other device's (stale) version stay pending
            // for the other device's next write of the slot
            copied_by[su][d] = [NONE; MAX_DEVS];
            for &e in &runs[1..] {
                valid[su] |= 1 << e;
                prod[su][e] = dup_id(i as u32, e as u8);
                ready[su][e] = f_of[e];
                copied_by[su][e] = [NONE; MAX_DEVS];
            }
        }
        if !own.is_empty() {
            rs.signal[i] = true;
            rs.own[i] = own;
        }
        // the block's outputs a helper wrote last: copied here right after it
        if d > 0 && outs && hi < n && !b.cuts(hi) {
            for &s in writes.iter().filter(|&&s| last_w.get(&s).is_some_and(|&l| l < hi)) {
                let su = s as usize;
                let mut cw: Vec<u32> = vec![i as u32];
                let wp = prod[su][0];
                for q in [acc[su][0], if wp != NONE && foreign(wp, 0, &rs.dev) { wp } else { NONE }].into_iter().chain(copied_by[su][0]) {
                    if q != NONE && pos(q, &xat) >= region_lo && !cw.contains(&q) {
                        cw.push(q);
                    }
                }
                for &q in &cw {
                    mark(&mut rs, q, n_id);
                }
                let c = rs.xc.len() as u32;
                rs.xc.push(XCopy { slot: s, from: d as u8, to: 0, waits: cw, at: hi as u32, ms: vcp[su] });
                xat.push(hi);
                last_at[0] = hi;
                rs.early[hi].push(c);
                rs.n_copies += 1;
                copied_by[su][0] = [NONE; MAX_DEVS];
                valid[su] |= 1;
                prod[su][0] = n_id + c;
                ready[su][0] = ready[su][d] + vcp[su];
                copied_by[su][d][0] = n_id + c;
            }
        }
        for j in i..hi {
            rs.dev[j] = d as u8;
        }
        if d > 0 {
            rs.moved += hi - i;
        }
        rs.one_ms += c;
        i = hi;
    }
    // the block's outputs back on this device; a K/V state a helper keeps and no step wrote stays there (PC_KV_HOMES)
    let mut outs: Vec<u32> = b.outputs.iter().map(|o| o.1).collect();
    outs.sort_unstable();
    outs.dedup();
    let wrote: std::collections::HashSet<u32> = grw.iter().flat_map(|(_, w)| w.iter().copied()).collect();
    outs.retain(|s| (wrote.contains(s) || !b.slot_home.iter().any(|h| h.0 == *s)) && !kept_there(b, *s));
    for s in outs {
        let su = s as usize;
        if su < ns && valid[su] & 1 == 0 {
            let from = holder(valid[su], &ready[su], 0);
            let p = prod[su][from];
            let p = if p != NONE && pos(p, &xat) >= region_lo { p } else { NONE };
            if p != NONE {
                mark(&mut rs, p, n_id);
            }
            rs.out_copies.push((s, p, from as u8));
            rs.n_copies += 1;
            t[0] = t[0].max(ready[su][from] + vcp[su]);
        }
    }
    rs.two_ms = latest(&t);
    if issue_order() && rs.moved > 0 {
        (rs.order, rs.pace) = issue_merge(b, &rs, &gl, devs);
    }
    rs
}

/// PC_ISSUE_ORDER: `sim` = the host issues a replica block's groups in the static model's start-time order (each
/// device's own in program order, a group only after everything whose event it waits for), so a full launch queue of one
/// device does not hold back the launches another is about to run out of; unset / `program` = program order.
pub fn issue_order() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_ISSUE_ORDER").is_ok_and(|v| v.trim() == "sim"))
}

/// The issue order of `rs` (`ReplicaSched::order`) from its groups `gl` (`[lo, hi)`, static start ms, devices; program
/// order). Per region (between cuts, which stay in place) the block's run is played through with the plan's costs: each
/// device its groups in their order, each receiver's copy stream the ready copy the most time hangs on (a stream runs
/// its copies one after the other, so one that is needed late must not go ahead). Issued in start order.
fn issue_merge<W: DevWord>(b: &Bound<'_, W>, rs: &ReplicaSched, gl: &[(usize, usize, f64, u32)], devs: usize) -> (Vec<(u32, u32)>, Vec<f32>) {
    let (n, g) = (b.steps.len(), gl.len());
    let nodes = g + rs.xc.len();
    let mut gof = vec![usize::MAX; n];
    for (k, x) in gl.iter().enumerate() {
        gof[x.0..x.1].fill(k);
    }
    // a node per group, then one per copy
    let node = |q: u32| match dup_of(q) {
        _ if q == NONE => None,
        Some((i, _)) => Some(gof[i as usize]),
        None if (q as usize) < n => Some(gof[q as usize]),
        None => Some(g + q as usize - n),
    };
    let mut left = vec![0u32; nodes];
    let mut then: Vec<Vec<u32>> = vec![vec![]; nodes];
    let mut need = |k: usize, qs: &mut dyn Iterator<Item = u32>| {
        for p in qs.filter_map(node).filter(|&p| p != k) {
            left[k] += 1;
            then[p].push(k as u32);
        }
    };
    for (k, x) in gl.iter().enumerate() {
        for i in x.0..x.1 {
            need(k, &mut rs.wait[i].iter().copied().chain(rs.copies[i].iter().map(|c| c.1)));
            for e in 1..devs {
                need(k, &mut rs.dup_wait.get(&(i as u32, e as u8)).into_iter().flatten().copied());
            }
        }
    }
    for (c, x) in rs.xc.iter().enumerate() {
        need(g + c, &mut x.waits.iter().copied());
    }
    let ms: Vec<f64> = gl.iter().map(|x| (x.0..x.1).map(|i| cost(b, i)).sum()).chain(rs.xc.iter().map(|x| x.ms)).collect();
    let kept = || {
        eprintln!("[replica] {}: issue order: no group ready, program order kept", b.label);
        (vec![], vec![])
    };
    let mut out: Vec<(u32, u32)> = Vec::with_capacity(nodes);
    // when this device's groups start (None: another entry), and when its link is busy
    let (mut own, mut link, mut clock): (Vec<Option<f64>>, Vec<(f64, f64)>, f64) = (Vec::with_capacity(nodes), vec![], 0.0);
    let mut k = 0usize;
    while k < g {
        let cut = b.cuts(gl[k].0);
        let e = if cut { k + 1 } else { (k..g).find(|&x| b.cuts(gl[x].0)).unwrap_or(g) };
        let end = if e < g { gl[e].0 } else { n + 1 };
        let copies: Vec<usize> = (0..rs.xc.len()).filter(|&c| (gl[k].0..end).contains(&(rs.xc[c].at as usize))).map(|c| g + c).collect();
        let mut lists: Vec<std::collections::VecDeque<usize>> = vec![Default::default(); devs];
        for x in k..e {
            for (d, l) in lists.iter_mut().enumerate() {
                if gl[x].3 >> d & 1 != 0 {
                    l.push_back(x);
                }
            }
        }
        // how much of the region hangs on each node: its own time and the longest way from it to the end, each device's
        // groups in their order
        let mut next: Vec<Vec<u32>> = vec![vec![]; devs];
        let mut after: std::collections::HashMap<usize, Vec<usize>> = std::collections::HashMap::new();
        for l in &lists {
            for (&p, &q) in l.iter().zip(l.iter().skip(1)) {
                after.entry(p).or_default().push(q);
            }
        }
        let inside = |v: usize| if v < g { (k..e).contains(&v) } else { (gl[k].0..end).contains(&(rs.xc[v - g].at as usize)) };
        let all: Vec<usize> = (k..e).chain(copies.iter().copied()).collect();
        let succ = |v: usize| then[v].iter().map(|&w| w as usize).filter(|&w| inside(w)).chain(after.get(&v).into_iter().flatten().copied());
        let mut deg = vec![0u32; nodes];
        for &v in &all {
            succ(v).for_each(|w| deg[w] += 1);
        }
        let mut topo: Vec<usize> = all.iter().copied().filter(|&v| deg[v] == 0).collect();
        let mut h = 0;
        while h < topo.len() {
            for w in succ(topo[h]) {
                deg[w] -= 1;
                if deg[w] == 0 {
                    topo.push(w);
                }
            }
            h += 1;
        }
        if topo.len() != all.len() {
            return kept();
        }
        let mut rank = vec![0.0f64; nodes];
        for &v in topo.iter().rev() {
            rank[v] = ms[v] + succ(v).map(|w| rank[w]).fold(0.0, f64::max);
        }
        // the region's run: each device its groups in order, each copy stream the ready copy most hangs on
        let mut t = vec![0.0f64; devs];
        let mut lane = vec![0.0f64; devs];
        let mut avail = vec![0.0f64; nodes];
        for &c in copies.iter().filter(|&&c| left[c] == 0) {
            next[rs.xc[c - g].to as usize].push(c as u32);
        }
        for _ in 0..all.len() {
            let mut best: Option<(f64, usize, Option<usize>)> = None;
            for d in 0..devs {
                if let Some(a) = next[d].iter().map(|&c| avail[c as usize]).min_by(f64::total_cmp) {
                    let s = a.max(lane[d]);
                    if best.is_none_or(|x| s < x.0) {
                        best = Some((s, d, None));
                    }
                }
            }
            for x in lists.iter().filter_map(|l| l.front().copied()) {
                let on = |d: usize| gl[x].3 >> d & 1 != 0;
                if left[x] == 0 && (0..devs).all(|d| !on(d) || lists[d].front() == Some(&x)) {
                    let s = (0..devs).filter(|&d| on(d)).map(|d| t[d]).fold(avail[x], f64::max);
                    if best.is_none_or(|y| s < y.0) {
                        best = Some((s, 0, Some(x)));
                    }
                }
            }
            let Some((s, d, x)) = best else { return kept() };
            let v = match x {
                Some(x) => {
                    for (d, l) in lists.iter_mut().enumerate() {
                        if l.front() == Some(&x) {
                            l.pop_front();
                            t[d] = s + ms[x];
                        }
                    }
                    out.push((gl[x].0 as u32, gl[x].1 as u32));
                    own.push((gl[x].3 & 1 != 0).then_some(clock + s));
                    x
                }
                None => {
                    let Some(at) = (0..next[d].len()).filter(|&j| avail[next[d][j] as usize] <= s).max_by(|&p, &q| rank[next[d][p] as usize].total_cmp(&rank[next[d][q] as usize]).then(next[d][q].cmp(&next[d][p]))) else { return kept() };
                    let c = next[d].remove(at) as usize;
                    lane[d] = s + ms[c];
                    out.push(((n + c - g) as u32, 0));
                    own.push(None);
                    if rs.xc[c - g].from == 0 || rs.xc[c - g].to == 0 {
                        link.push((clock + s, clock + lane[d]));
                    }
                    c
                }
            };
            for &w in &then[v] {
                let w = w as usize;
                left[w] -= 1;
                avail[w] = avail[w].max(s + ms[v]);
                if left[w] == 0 && w >= g && inside(w) {
                    next[rs.xc[w - g].to as usize].push(w as u32);
                }
            }
        }
        clock += t.iter().copied().fold(0.0, f64::max);
        k = e;
    }
    // the link's idle time up to each moment
    link.sort_by(|a, b| a.0.total_cmp(&b.0));
    let idle = |at: f64| {
        let (mut free, mut to) = (0.0, 0.0f64);
        for &(a, b) in link.iter().take_while(|x| x.0 < at) {
            free += (a - to).max(0.0);
            to = to.max(b);
        }
        free + (at - to).max(0.0)
    };
    let all = idle(0.95 * clock).max(1e-9);
    let mut pace = vec![-1.0f32; out.len()];
    let mut next = clock;
    for (p, s) in pace.iter_mut().zip(&own).rev() {
        if let Some(s) = s {
            *p = (idle(next) / all).min(1.0) as f32;
            next = *s;
        }
    }
    (out, pace)
}

/// PC_REPLICA_PT (with the replica lane): the plaintexts element-wise steps read mirrored on the remote device, so steps
/// reading them may move there. Unset / `1` / `on` = on (faster on Llama, Gemma, BERT; even elsewhere), `0` / `off` = off.
pub fn pt_mirror() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("PC_REPLICA_PT").as_deref().map(str::trim) {
        Ok("0") | Ok("off") => false,
        Err(_) | Ok("") | Ok("1") | Ok("on") => true,
        Ok(v) => {
            eprintln!("[replica] PC_REPLICA_PT={v}: not 1 / on or 0 / off; off");
            false
        }
    })
}

/// PC_OWN (with the replica lane): ownership, the outputs a finish or a split refresh batch refreshes on the remote
/// device also left in the replica's slots there. Unset / `1` / `on` = on (faster on Llama, Gemma, BERT; even elsewhere),
/// `0` / `off` = off.
pub fn own() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("PC_OWN").as_deref().map(str::trim) {
        Ok("0") | Ok("off") => false,
        Err(_) | Ok("") | Ok("1") | Ok("on") => true,
        Ok(v) => {
            eprintln!("[replica] PC_OWN={v}: not 1 / on or 0 / off; off");
            false
        }
    })
}
