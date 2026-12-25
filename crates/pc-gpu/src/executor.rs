//! The executor: the three lanes, the event pool and every workspace, owned in one object and borrowed `&mut` by
//! the ops that need them (no singletons, no per-poly streams; concurrency inside a block = K ciphertexts per launch).
use crate::context::DevWord;
use crate::error::Result;
use crate::mem::MemPlan;
use crate::poly::{CtBuf, Layout};
use pc_cuda::{lane, Arena, Compute, DBuf, Device, Event, EventPool, PoolEvent, Side, Stream};

pub struct Executor<'a, W: DevWord> {
    /// Every ciphertext kernel.
    pub compute: Stream<Compute>,
    /// H2D / D2H; results are handed to `compute` as `Ready` tokens.
    pub copy: Stream<lane::Copy>,
    /// Compiler-marked independent sub-programs only.
    pub side: Stream<Side>,
    /// Work forked off the compute lane inside one op (a key switch's Q-row inner products): `aux_fork` recorded on
    /// compute and waited by aux; `aux_join` recorded on aux and waited by compute before the first reader;
    /// `aux_pending`: aux holds work compute has not joined.
    pub aux: Stream<Compute>,
    pub aux_fork: Event,
    pub aux_join: Event,
    pub aux_pending: bool,
    /// Q-row dots not launched yet (`ride_rotations`): the ModDown issues them beside its conversion, `join_aux` at once.
    pub(crate) late: Vec<crate::ks::DotLaunch>,
    pub events: EventPool,
    /// Key-switching workspace (`MemPlan::ks_work`).
    pub ks: crate::ks::KsWork<'a, W>,
    /// Base-conversion input workspace (`MemPlan::bconv_work`).
    pub bconv_work: DBuf<'a, Compute, W>,
    /// `scratch_cts * k_max` ciphertexts of the context layout.
    pub scratch: CtBuf<'a, Compute, W>,
    /// The d2 rows of one wave of `mult_sum_many` outputs over seeded operands (`carve_seeded_d2`; MemPlan section
    /// "seeded_d2"): `TSEED_OUT` outputs of `rows` rows. None: scratch ciphertexts from the caller.
    pub seeded_d2: Option<(DBuf<'a, Compute, W>, usize)>,
}

/// Rotations split their inner products by rows: the special rows on compute (the ModDown converts them first), the
/// Q rows on `aux` (read only by the ModDown's last NTT / its consumer). Bit-identical (row-disjoint launches of one
/// kernel). PC_OVL_ROT=0 turns it off (read once).
pub fn split_rotations() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_OVL_ROT").map_or(true, |v| v != "0"))
}

/// PC_OVL_ROT=2 (read once; off by default): a split rotation's Q-row dot runs on the compute lane beside the ModDown's
/// conversion (`ks::Join`, KS_RIDE), not on `aux` from the start: there it fills the card right behind the P-row dot and
/// the ModDown's first transform waits for its blocks (token traces, old plan: 173 ms on a B200, 59 on an RTX PRO 6000).
/// No fork, no event; the same launches, so the same words.
/// Where the ModDown is one launch (PC_TUNE_SLAB) or the key switch runs in steps (PC_TUNE_KS_STEPS) there is no
/// conversion to ride beside: those win, the dot covers every row at once, nothing is fenced and nothing is left late.
pub fn ride_rotations() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_OVL_ROT").is_ok_and(|v| v.trim() == "2"))
}

/// PC_OVL_RELIN=1 (read once; off by default): a product on stored keys (K = 1) splits its dot likewise: the rows the
/// ModDown converts first, the others beside the conversion. Regenerated keys split theirs already.
pub fn ride_products() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_OVL_RELIN").is_ok_and(|v| v.trim() == "1"))
}

/// PC_OVL_BTS=1 (read once; off by default): the same inside a refresh: the stored-key dots of EvalMod's fused products,
/// of the conjugations, of the raise's key switches and of the CtS / StC giant rotations launch the rows the next ModDown
/// converts first, and the others beside its conversion.
pub fn ride_refresh() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_OVL_BTS").is_ok_and(|v| v.trim() == "1"))
}

/// PC_STREAM_PRIO (read when an executor is built; an order hint, no word depends on it): 0 (default) = every stream at the
/// default priority; 1 = the compute streams, the side lane's included, above their `aux` ones; 2 = also compute above the
/// side lane. A stored-key Q-row dot on `aux` is more than one load of blocks on a B200, and the ModDown behind the P-row
/// dot then seldom overlaps it: a token trace has compute waiting 173 of these dots' 210 ms (RTX PRO 6000, packed keys: 45
/// of 322 ms). Not timed yet.
fn stream_prio(side: bool, v: Option<&str>) -> i32 {
    match (v.map(str::trim), side) {
        (Some("1"), _) | (Some("2"), true) => 1,
        (Some("2"), false) => 2,
        _ => 0,
    }
}

/// PC_LANE_DOMAINS=1 (default off, untimed): the side lane's streams in a memory sync domain of their own, so that the flush
/// at a kernel's end in one lane does not wait for the other lane's writes in flight. The lanes meet at events only.
pub fn lane_domains() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_LANE_DOMAINS").is_ok_and(|v| v.trim() == "1"))
}

impl<'a, W: DevWord> Executor<'a, W> {
    pub fn new(dev: &Device, arena: &'a Arena, plan: &MemPlan) -> Result<Self> {
        Self::new_on(dev, arena, plan, false)
    }
    /// The side lane's executor.
    pub fn new_side(dev: &Device, arena: &'a Arena, plan: &MemPlan) -> Result<Self> {
        let ex = Self::new_on(dev, arena, plan, true)?;
        if lane_domains() {
            ex.sync_domain(dev, 1)?;
        }
        Ok(ex)
    }
    /// The memory sync domain of this lane's compute and aux streams.
    pub fn sync_domain(&self, dev: &Device, id: u32) -> Result<u32> {
        self.aux.sync_domain(dev, id)?;
        Ok(self.compute.sync_domain(dev, id)?)
    }
    fn new_on(dev: &Device, arena: &'a Arena, plan: &MemPlan, side: bool) -> Result<Self> {
        let prio = stream_prio(side, std::env::var("PC_STREAM_PRIO").ok().as_deref());
        let wb = std::mem::size_of::<W>();
        // PC_PDL_STRICT=1 (a diagnostic, off by default): a launch that follows an event wait, a copy or a fill in its stream is
        // plain; only a kernel right behind a kernel of the same stream starts early
        if !dev.is_host() && std::env::var("PC_PDL_STRICT").is_ok_and(|v| v.trim() == "1") {
            // SAFETY: the handle is only remembered
            pc_cuda::stream::ON_OTHER.get_or_init(|| |s| unsafe { pc_kernels::pc_launch_plain_next(s) });
        }
        Ok(Executor {
            compute: Stream::above_default(dev, prio)?,
            copy: Stream::new(dev)?,
            side: Stream::new(dev)?,
            aux: Stream::new(dev)?,
            aux_fork: Event::new(dev)?,
            aux_join: Event::new(dev)?,
            aux_pending: false,
            late: Vec::new(),
            events: EventPool::new(dev, plan.cfg.events)?,
            ks: crate::ks::KsWork::new(arena, plan.lay, plan.cfg.k_max, plan.ks_dnum)?,
            bconv_work: arena.alloc("bconv_work", plan.bconv_work / wb)?,
            scratch: CtBuf::new(arena, "scratch", plan.lay, plan.cfg.scratch_cts * plan.cfg.k_max)?,
            seeded_d2: None,
        })
    }

    /// Bytes of the `seeded_d2` workspace for seeded operands of up to `rows` rows.
    pub fn seeded_d2_bytes(lay: &Layout, rows: usize) -> usize {
        Arena::bytes_for::<W>(pc_kernels::TSEED_OUT * rows * lay.n)
    }
    /// Carve the `seeded_d2` workspace (setup only).
    pub fn carve_seeded_d2(&mut self, arena: &'a Arena, lay: &Layout, rows: usize) -> Result<()> {
        self.seeded_d2 = Some((arena.alloc("seeded_d2", pc_kernels::TSEED_OUT * rows * lay.n)?, rows));
        Ok(())
    }

    /// An event recorded at the current tail of the compute lane (hand it to another lane's `wait`, or `sync` it).
    pub fn fence(&self) -> Result<PoolEvent<'_>> {
        let e = self.events.get()?;
        e.record(&self.compute)?;
        Ok(e)
    }

    /// `PC_FORK_SOLID` (bits; 0): 1 = an empty plain launch on compute before the fork's event, 2 = on aux before the join's.
    /// The last grid before the event may have let its follower start early; behind the empty one it is complete.
    /// 4 = the host waits for aux before the join's event, 8 = for compute before the fork's. All are tests.
    fn solid(&self, bit: u32, s: &Stream<Compute>) -> Result<()> {
        static BITS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let bits = *BITS.get_or_init(|| std::env::var("PC_FORK_SOLID").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
        if bits & (if bit == 1 { 8 } else { 4 }) != 0 {
            s.sync()?;
        }
        if bits & bit == 0 || s.is_host() {
            return Ok(());
        }
        // SAFETY: a live stream; the kernel touches no memory
        Ok(pc_cuda::launch_result("pc_solid", unsafe { pc_kernels::pc_solid(s.raw() as *mut std::ffi::c_void) })?)
    }

    /// Fork aux from compute's current tail.
    pub fn fork_aux(&mut self) -> Result<()> {
        self.solid(1, &self.compute)?;
        self.aux_fork.record(&self.compute)?;
        self.aux.wait(&self.aux_fork)?;
        // PC_FORK_DELAY=<us> (a test): the forked work starts that much later; no word may change
        static DELAY: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        let us = *DELAY.get_or_init(|| std::env::var("PC_FORK_DELAY").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
        if us > 0 && !self.aux.is_host() {
            // SAFETY: a live stream; the kernel touches no memory
            pc_cuda::launch_result("pc_spin", unsafe { pc_kernels::pc_spin(us, self.aux.raw() as *mut std::ffi::c_void) })?;
        }
        Ok(())
    }
    /// Mark the end of aux's forked work (compute joins it: `join_aux`, or a consumer handed `aux_join`).
    pub fn end_aux(&mut self) -> Result<()> {
        self.solid(2, &self.aux)?;
        self.aux_join.record(&self.aux)?;
        self.aux_pending = true;
        Ok(())
    }
    /// Make compute wait for aux's forked work, if any; launch the dots kept for a ModDown's conversion.
    pub fn join_aux(&mut self) -> Result<()> {
        for d in std::mem::take(&mut self.late) {
            d.launch(&self.compute, false, false)?;
        }
        if self.aux_pending {
            self.compute.wait(&self.aux_join)?;
            self.aux_pending = false;
        }
        Ok(())
    }

    /// Host wait for everything issued on the compute lane (host reads of compute buffers).
    pub fn sync_compute(&self) -> Result<()> {
        Ok(self.compute.sync()?)
    }
}

#[cfg(test)]
mod tests {
    use super::stream_prio;
    #[test]
    fn stream_prio_values() {
        let of = |v| [stream_prio(false, v), stream_prio(true, v)];
        assert_eq!([of(None), of(Some("0")), of(Some("x")), of(Some("1")), of(Some(" 2 "))], [[0, 0], [0, 0], [0, 0], [1, 1], [2, 1]]);
    }
}
