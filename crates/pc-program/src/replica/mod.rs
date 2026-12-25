//! `replica`: which steps of a bound block the remote device runs on its replica lane (a second binding of the block
//! over a mirrored slab, Sylph's activation ownership), and the copies and cross-device waits that keeps exact.
//!
//! Placement: whole components move, never single steps (a ciphertext copy costs ~1 ms, a product ~0.09 ms: a
//! step-by-step greedy pays back its moves in copies). The movable steps of a region form weakly connected
//! components through their read-after-write edges (a unit stays whole); the largest are tried on the replica one
//! by one, each kept when a program-order simulation of the block on in-order devices (this device's compute stream,
//! each helper's replica stream; every copy occupying the receiving stream for its level's bytes) finishes at least
//! `MIN_GAIN_MS` earlier (PC_REPLICA_SEARCH: a search over every device instead, `search`). Stay on this device: finishes (their services split them
//! themselves), streamed-weight sums, dynamic steps, steps reading plaintexts the replica holds no copy of
//! (`pt_ok`: the plaintext mirror, PC_REPLICA_PT), refresh batches the remote lane already splits, refreshes whose
//! route the remote device does not hold. A finish counts on
//! both devices for half its cost.
//!
//! Exactness: each device has its own slot memory (`Slab`), every slot's current version is valid on a set of
//! devices. A step reading a slot whose version is only on another device copies it first, on its own stream,
//! after the producer's event (read after write). Overwriting a slot on one device waits for the other devices'
//! copies that read that slot since its last write there (write after read): a copy runs on the reader's stream, so
//! its step's event (recorded after the step, which comes after its copies) covers it. Within a device, stream order
//! covers everything. A region (the steps between two dynamic steps) forks the replicas from compute at its start and
//! joins them at its end, so a captured segment never waits on an event outside it; a slot's validity survives a region
//! boundary (only the waits restart). The block's outputs (read by the driver) are copied back at its end.
//!
//! Ownership (PC_OWN): the outputs a finish or a split refresh batch refreshes on the remote device stay there too
//! (its services copy them into the replica's slots), so their version is valid on both devices after the step; the
//! replica's readers wait for the step's event, and the step waits for the replica's last access to those slots.
//! PC_REPLICA_PLACE=split: a component left whole is split by owner-computes (each group where its inputs live, a
//! widely read value weighted down): a norm's blocks normalized on their devices, its statistic (summed in halves by
//! PC_SUM_TREE, compile::tree) crossing once each way, the 2-device all-reduce.
//!
//! Modules: `cost` (a step's device time), `sim` (the placement simulator), `search` (the placement policies), `cache`
//! (placements kept on disk), `held` (PC_STREAM_HELD: the weight rows each device keeps), `plan` (a block's plan: the
//! placement, then the copies and the waits).
use crate::bind::{Bound, NONE};
use pc_gpu::DevWord;

mod cache;
mod cost;
mod held;
mod plan;
mod search;
pub mod sim;

pub(crate) use cost::{cost, finish_ms, prefill_cost, refresh_ms};
pub use held::{held_auto, held_room, held_share, set_auto_share, WeightHomes};
pub use plan::{plan, PlanInputs};

/// A component moves only if the simulated block finishes at least this much earlier (ms).
pub const MIN_GAIN_MS: f64 = 0.5;
/// The most devices of a run (this one and its helpers).
pub const MAX_DEVS: usize = 8;

/// The replica plan of one block.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ReplicaSched {
    /// 0 = this device (compute), d >= 1 = helper d's replica; a unit's steps all carry its first step's.
    pub dev: Vec<u8>,
    /// Per step (a unit: its first step): slots copied onto the step's device just before it, from another device,
    /// with the step whose event the copy waits for (the version's producer there; NONE = ordered already) and that
    /// device.
    pub copies: Vec<Vec<(u32, u32, u8)>>,
    /// Per step (a unit: its first step): steps of other devices whose events it waits for before running (write after
    /// read: their copies of a slot this step overwrites), on top of its copies' waits.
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
    /// Per step, the helpers that run it too, each on its own copy of the inputs (a bit each): a batch of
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
    pub moved: usize,
    pub n_copies: usize,
    /// Static-model ms: one device, the two-device estimate; the placement simulation with nothing moved and with the
    /// chosen components (`saving_ms` = their difference).
    pub one_ms: f64,
    pub two_ms: f64,
    pub base_ms: f64,
    pub saving_ms: f64,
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
    *V.get_or_init(|| own() && crate::switch::default_on("PC_OWN_LAZY"))
}

/// PC_REPLICA_LOCAL (with the replica lane; on by default: faster on Llama and Gemma, even elsewhere; `0` / `off` off):
/// the placement tries, among components of
/// equal cost, those whose inputs are already on the remote device (owned outputs) first.
pub fn local_first() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::switch::default_on("PC_REPLICA_LOCAL"))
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

/// PC_REPLICA_SPLITK (on by default; `0` / `off` off): product batches may be split between the devices by the replica's
/// placement (a head's work on either device: Cerium's head ownership).
pub fn splitk() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !matches!(std::env::var("PC_REPLICA_SPLITK").as_deref().map(str::trim), Ok("0") | Ok("off")))
}

/// The placement search over every device (`search`) instead of the greedy (`place`): with more than two devices, and
/// on two with PC_REPLICA_SEARCH (`crate::switch::search`).
fn search_on(devs: usize) -> bool {
    devs > 2 || crate::switch::search()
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

/// PC_REPLICA_BATCH=1 (default off; with PC_REPLICA_BTS): a batch of dense refreshes stays whole and is placed like a
/// single refresh, on any device, instead of being split over all of them. Such batches may mix correction factors
/// (`dense_cf`).
pub fn batch_whole() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_REPLICA_BATCH").is_ok_and(|v| v.trim() == "1") && bts())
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
