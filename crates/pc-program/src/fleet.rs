//! Several helper devices behind one remote lane (`RemoteLane`), for runs on more than two GPUs: `first`, the helper
//! of a two-device run with everything it does there (the asynchronous lane, its half of split CCMM products, row splits), and
//! `more`, helpers that take a share of what splits into independent refreshes: refresh batches, PCMM finish groups,
//! joint linears (inputs' stage, far outputs' product and finishes), the CCMM's operand conversions and output refreshes. Every helper has a
//! replica lane (`replica`: device d = helper d - 1's). The far part a caller hands over is dealt to the helpers in order (`even_parts`; a PCMM finish: the
//! groups per helper of `finish_groups_parts`), each on its own stream, forked from this device's and joined back by
//! events. Same words as one helper: every ciphertext is refreshed by the same kernels wherever it runs.
use crate::error::Result;
use crate::replay::{Remote, RemoteLane, StcfFn};
use pc_cuda::{Compute, Event, Stream};
use pc_gpu::bts::staged::BtsCall;
use pc_gpu::bts::{RouteKind, StcHigh};
use pc_gpu::ks::KskSource;
use pc_gpu::matmul::ccmm::Ccmm;
use pc_gpu::matmul::pcmm::{even_parts, PcmmLinear, PcmmShape};
use pc_gpu::{Context, Ct, DevStrategy, DevWord};
use pc_shadow::{CtMeta, Shadow};

/// A helper's constant-ring pushes are tagged with its number from this bit (above the replica's own tag).
const HELPER_SHIFT: u32 = 50;

pub struct Fleet<'r, 'a, W: DevWord, M: DevStrategy<W>> {
    first: Remote<'r, 'a, W, M>,
    more: Vec<Remote<'r, 'a, W, M>>,
    /// helpers with work issued since the last join (first = 0): a join waits for these only
    busy: Vec<bool>,
    /// the current PCMM finish's far groups per helper, and how many `finish_group` issued
    groups: Vec<usize>,
    issued: usize,
    /// the current joint linear's inputs staged per helper, and the first one's index
    staged: (usize, Vec<usize>),
    /// the next call's owned output slots (`own_next`), dealt to the helpers with its ciphertexts
    own: Option<(Vec<u32>, u32)>,
}

fn short(what: &'static str, msg: String) -> pc_gpu::Error {
    pc_gpu::Error::Mem { knob: what, value: 0, msg }
}

impl<'r, 'a, W: DevWord, M: DevStrategy<W>> Fleet<'r, 'a, W, M> {
    pub fn new(first: Remote<'r, 'a, W, M>, more: Vec<Remote<'r, 'a, W, M>>) -> Self {
        let n = 1 + more.len();
        Fleet { first, more, busy: vec![false; n], groups: vec![], issued: 0, staged: (0, vec![0; n]), own: None }
    }

    fn helpers(&self) -> usize {
        1 + self.more.len()
    }

    fn at(&mut self, h: usize) -> &mut Remote<'r, 'a, W, M> {
        if h == 0 {
            &mut self.first
        } else {
            &mut self.more[h - 1]
        }
    }

    /// `n` far items dealt to the helpers: (helper, range) of the non-empty shares, marked busy.
    fn deal(&mut self, n: usize) -> Vec<(usize, std::ops::Range<usize>)> {
        let parts = even_parts(n, self.helpers());
        self.ranges(&parts)
    }

    fn ranges(&mut self, parts: &[usize]) -> Vec<(usize, std::ops::Range<usize>)> {
        let mut at = 0;
        let mut out = vec![];
        for (h, &p) in parts.iter().enumerate() {
            if p > 0 {
                self.busy[h] = true;
                out.push((h, at..at + p));
            }
            at += p;
        }
        out
    }

    /// Helper `h`'s outputs `r` of the call's `n` (`own`: the owned slots `own_next` named, taken by the caller).
    fn pass_own(&mut self, own: &Option<(Vec<u32>, u32)>, h: usize, r: std::ops::Range<usize>, n: usize) {
        if let Some((slots, shift)) = own.as_ref().filter(|(v, _)| v.len() == n) {
            self.at(h).own_next(slots[r].to_vec(), *shift);
        }
    }

    /// Device `d`'s helper (1 = the first).
    fn rep(&mut self, d: u8) -> Result<&mut Remote<'r, 'a, W, M>> {
        if d == 0 || d as usize > self.helpers() {
            return Err(crate::error::Error::Replay { block: String::new(), msg: format!("replica of device {d} of {}", 1 + self.helpers()) });
        }
        Ok(self.at(d as usize - 1))
    }
    fn rep_ref(&self, d: u8) -> Option<&Remote<'r, 'a, W, M>> {
        match d {
            0 => None,
            1 => Some(&self.first),
            _ => self.more.get(d as usize - 2),
        }
    }
}

impl<'r, 'a, W: DevWord, M: DevStrategy<W>> RemoteLane<'a, W, M> for Fleet<'r, 'a, W, M> {
    fn has(&self, kind: RouteKind) -> bool {
        self.first.has(kind) && self.more.iter().all(|m| m.has(kind))
    }
    fn devices(&self) -> usize {
        1 + self.helpers()
    }
    fn far_parts(&mut self, groups: &[usize]) {
        self.groups = groups.to_vec();
        self.issued = 0;
        self.staged = (0, vec![0; self.helpers()]);
    }

    fn issue(&mut self, here: &Stream<Compute>, sh: &Shadow, kind: RouteKind, route: &pc_shadow::Route, xs: &[&Ct<'a, W>], outs: &mut [&mut Ct<'a, W>]) -> pc_gpu::Result<()> {
        if xs.len() != outs.len() {
            return Err(short("remote refresh", format!("{} inputs, {} outputs", xs.len(), outs.len())));
        }
        let own = self.own.take();
        for (h, r) in self.deal(xs.len()) {
            self.pass_own(&own, h, r.clone(), xs.len());
            self.at(h).issue(here, sh, kind, route, &xs[r.clone()], &mut outs[r])?;
        }
        Ok(())
    }
    fn join(&mut self, here: &Stream<Compute>) -> pc_gpu::Result<()> {
        for h in 0..self.helpers() {
            if std::mem::take(&mut self.busy[h]) {
                self.at(h).join(here)?;
            }
        }
        Ok(())
    }

    fn has_finish(&self) -> bool {
        self.first.has_finish() && self.more.iter().all(|m| m.has_finish())
    }
    fn finish_group(&mut self, here: &Stream<Compute>, sh: &Shadow, call: &BtsCall<'_, 'a, W, M>, x: &mut Ct<'a, W>) -> pc_gpu::Result<()> {
        let i = self.issued;
        self.issued += 1;
        let mut end = 0;
        let h = self
            .groups
            .iter()
            .position(|&n| {
                end += n;
                i < end
            })
            .ok_or_else(|| short("remote finish", format!("far group {i} of {:?}", self.groups)))?;
        self.busy[h] = true;
        self.at(h).finish_group(here, sh, call, x)
    }
    fn stc_inputs(&mut self, here: &Stream<Compute>, sh: &Shadow, call: &BtsCall<'_, 'a, W, M>, xs: &mut [Ct<'a, W>]) -> pc_gpu::Result<()> {
        for (h, r) in self.deal(xs.len()) {
            self.at(h).stc_inputs(here, sh, call, &mut xs[r])?;
        }
        Ok(())
    }

    fn joint_holds(&self, lin: &str) -> bool {
        // the helpers with far groups hold their planes; the first has the most of them
        self.first.joint_holds(lin)
    }
    fn joint_stc(&mut self, here: &Stream<Compute>, sh: &Shadow, call: &BtsCall<'_, 'a, W, M>, first: usize, xs: &mut [Ct<'a, W>]) -> pc_gpu::Result<()> {
        let parts = even_parts(xs.len(), self.helpers());
        for (h, r) in self.ranges(&parts) {
            self.at(h).joint_stc(here, sh, call, first + r.start, &mut xs[r])?;
        }
        self.staged = (first, parts);
        Ok(())
    }
    fn joint_inputs(&mut self, here: &Stream<Compute>, xs: &[Ct<'a, W>]) -> pc_gpu::Result<()> {
        for h in 0..self.helpers() {
            if self.groups.get(h).is_some_and(|&n| n > 0) {
                self.at(h).joint_inputs(here, xs)?;
            }
        }
        Ok(())
    }
    fn joint_exchange(&mut self, here: &Stream<Compute>, xs: &[Ct<'a, W>]) -> pc_gpu::Result<()> {
        let (first, parts) = self.staged.clone();
        let mut ends = vec![first];
        for p in &parts {
            ends.push(ends[ends.len() - 1] + p);
        }
        for h in 0..self.helpers() {
            if self.groups.get(h).is_none_or(|&n| n == 0) {
                continue;
            }
            // the inputs staged by the helpers before and after this one
            let (lo, hi, end) = (ends[h], ends[h + 1], ends[parts.len()].min(xs.len()));
            let others: Vec<(usize, &[Ct<'a, W>])> = [(first, &xs[first..lo]), (hi, &xs[hi..end])].into_iter().filter(|(_, v)| !v.is_empty()).collect();
            if !others.is_empty() {
                self.at(h).joint_inputs_at(here, &others)?;
            }
        }
        Ok(())
    }
    fn joint_far(&mut self, here: &Stream<Compute>, sh: &Shadow, lin: &PcmmLinear, sub: &PcmmShape, call: &BtsCall<'_, 'a, W, M>, nf_out: f64, groups: &[Vec<usize>], drops: &[u32], outs: &mut [Ct<'a, W>]) -> pc_gpu::Result<()> {
        let parts = self.groups.clone();
        if parts.len() != self.helpers() || parts.iter().sum::<usize>() != groups.len() || drops.len() != groups.len() || outs.len() != groups.len() {
            return Err(short("remote pcmm", format!("{}: {} far groups for helpers {parts:?}", lin.name, groups.len())));
        }
        let own = self.own.take();
        let total: usize = groups.iter().map(Vec::len).sum();
        let mut o0 = 0;
        for (h, r) in self.ranges(&parts) {
            // the far outputs are numbered in group order: this helper's are the next ones
            let n: usize = groups[r.clone()].iter().map(Vec::len).sum();
            let mine: Vec<Vec<usize>> = groups[r.clone()].iter().map(|g| g.iter().map(|&k| k.wrapping_sub(o0)).collect()).collect();
            if mine.iter().flatten().any(|&k| k >= n) {
                return Err(short("remote pcmm", format!("{}: far outputs {groups:?} not in helper order", lin.name)));
            }
            self.pass_own(&own, h, o0..o0 + n, total);
            self.at(h).joint_far(here, sh, lin, &PcmmShape { n_out: n, ..*sub }, call, nf_out, &mine, &drops[r.clone()], &mut outs[r])?;
            o0 += n;
        }
        Ok(())
    }

    fn stcf_singles(&mut self, here: &Stream<Compute>, sh: &Shadow, xs: &mut [&mut Ct<'a, W>], f: &mut StcfFn<'_, 'a, W, M>) -> pc_gpu::Result<()> {
        let own = self.own.take();
        for (h, r) in self.deal(xs.len()) {
            self.pass_own(&own, h, r.clone(), xs.len());
            self.at(h).stcf_singles(here, sh, &mut xs[r], f)?;
        }
        Ok(())
    }
    fn stcf_singles_on(&mut self, h: usize, here: &Stream<Compute>, sh: &Shadow, xs: &mut [&mut Ct<'a, W>], f: &mut StcfFn<'_, 'a, W, M>) -> pc_gpu::Result<()> {
        let own = self.own.take();
        self.busy[h] = true;
        self.pass_own(&own, h, 0..xs.len(), xs.len());
        self.at(h).stcf_singles(here, sh, xs, f)
    }
    fn stc_high_far(&mut self, here: &Stream<Compute>, sh: &Shadow, xs: &mut [Ct<'a, W>], spec: &StcHigh) -> pc_gpu::Result<()> {
        for (h, r) in self.deal(xs.len()) {
            self.at(h).stc_high_far(here, sh, &mut xs[r], spec)?;
        }
        Ok(())
    }

    // ── the first helper's own ────────────────────────────────────────────────────────────────────────────────────

    fn own_begin(&mut self, slots: &[(u32, u8)]) {
        self.own = None;
        for h in 0..self.helpers() {
            self.at(h).own_expect(slots.iter().filter(|o| o.1 as usize == h + 1).map(|o| o.0).collect());
        }
    }
    fn own_wanted(&self) -> bool {
        self.first.own_wanted() || self.more.iter().any(|m| m.own_wanted())
    }
    fn own_next(&mut self, slots: Vec<u32>, shift: u32) {
        self.own = Some((slots, shift));
    }
    fn own_take(&mut self) -> Vec<u32> {
        self.own = None;
        (0..self.helpers()).flat_map(|h| self.at(h).own_take()).collect()
    }
    fn ccmm_far_singles(&mut self, here: &Stream<Compute>, sh: &Shadow, first: usize, xs: &mut [&mut Ct<'a, W>], f: &mut StcfFn<'_, 'a, W, M>) -> pc_gpu::Result<()> {
        self.busy[0] = true;
        let own = self.own.take();
        self.pass_own(&own, 0, 0..xs.len(), xs.len());
        self.first.ccmm_far_singles(here, sh, first, xs, f)
    }
    fn ccmm_operands_far(&mut self, here: &Stream<Compute>, sh: &Shadow, side: usize, xs: &mut [Ct<'a, W>], spec: &StcHigh, back: bool) -> pc_gpu::Result<()> {
        // (its join is waited for only when the conversions come back: PC_REMOTE_CHECK)
        self.busy[0] |= back;
        self.first.ccmm_operands_far(here, sh, side, xs, spec, back)
    }
    fn ccmm_operands_deal(&mut self, here: &Stream<Compute>, sh: &Shadow, xs: [&mut [Ct<'a, W>]; 2], spec: [&StcHigh; 2], back: bool) -> pc_gpu::Result<Option<usize>> {
        if self.more.is_empty() {
            return Ok(None);
        }
        let (n, rest) = operand_parts(1 + self.helpers());
        for (side, (xs, spec)) in xs.into_iter().zip(spec).enumerate() {
            let h = xs.len() / 2;
            self.busy[0] |= back;
            self.first.ccmm_operands_far(here, sh, side, &mut xs[h..h + n], spec, back)?;
            for (e, r) in &rest {
                self.busy[*e] = true;
                self.at(*e).stc_high_far(here, sh, &mut xs[r.clone()], spec)?;
            }
        }
        Ok(Some(n))
    }
    fn ccmm_operands_dealt(&mut self, here: &Stream<Compute>, n: usize, xs: [&[Ct<'a, W>]; 2]) -> pc_gpu::Result<()> {
        self.join(here)?;
        for (side, xs) in xs.into_iter().enumerate() {
            let h = xs.len() / 2;
            if n < h {
                self.first.ccmm_operands_take(here, side, n, &xs[h + n..])?;
            }
        }
        Ok(())
    }
    fn ccmm_split_on(&self) -> bool {
        self.first.ccmm_split_on()
    }
    fn ccmm_mul_split(&mut self, here: &Stream<Compute>, eng: &mut Ccmm<'a, 'static, W>, ctx: &Context<'a, W, M>, a: &mut [Ct<'a, W>], b: &[Ct<'a, W>], bt: bool) -> pc_gpu::Result<()> {
        self.first.ccmm_mul_split(here, eng, ctx, a, b, bt)
    }
    fn ccmm_far_merge(&mut self, g: usize) -> pc_gpu::Result<()> {
        self.first.ccmm_far_merge(g)
    }
    fn ccmm_far_back(&mut self, here: &Stream<Compute>, first: usize, xs: &mut [Ct<'a, W>]) -> pc_gpu::Result<()> {
        self.first.ccmm_far_back(here, first, xs)
    }
    fn ccmm_split_phases(&mut self) -> pc_gpu::Result<Option<[[f64; 6]; 2]>> {
        self.first.ccmm_split_phases()
    }
    fn lane_ok(&self) -> bool {
        self.first.lane_ok()
    }
    fn lane_fork(&mut self, here: &Stream<Compute>) -> pc_gpu::Result<()> {
        self.first.lane_fork(here)
    }
    fn lane_wait(&mut self, ev: &Event) -> pc_gpu::Result<()> {
        self.first.lane_wait(ev)
    }
    fn lane_out_wait(&mut self, ev: &Event) -> pc_gpu::Result<()> {
        self.first.lane_out_wait(ev)
    }
    fn lane_issue(&mut self, ids: &[usize], sh: &Shadow, kind: RouteKind, routes: &[pc_shadow::Route], srcs: &[&Ct<'a, W>]) -> pc_gpu::Result<()> {
        self.first.lane_issue(ids, sh, kind, routes, srcs)
    }
    fn lane_finish(&mut self, ids: &[usize], outs: &mut [&mut Ct<'a, W>]) -> pc_gpu::Result<()> {
        self.first.lane_finish(ids, outs)
    }
    fn lane_event(&self, i: usize) -> Option<&Event> {
        self.first.lane_event(i)
    }
    fn lane_event_in(&self, i: usize) -> Option<&Event> {
        self.first.lane_event_in(i)
    }
    fn lane_join(&mut self, here: &Stream<Compute>) -> pc_gpu::Result<()> {
        self.first.lane_join(here)
    }
    fn lane_sync(&mut self) -> pc_gpu::Result<()> {
        self.first.lane_sync()
    }

    // ── the replica lanes ─────────────────────────────────────────────────────────────────────────────────────────

    fn replica_on(&self) -> bool {
        self.first.replica_on() && self.more.iter().all(|m| m.replica_on())
    }
    fn replica_holds(&self, kind: RouteKind) -> bool {
        self.first.replica_holds(kind) && self.more.iter().all(|m| m.replica_holds(kind))
    }
    fn replica_sums(&self) -> bool {
        self.first.replica_sums() && self.more.iter().all(|m| m.replica_sums())
    }
    fn replica_pt(&self, p: u32) -> bool {
        self.first.replica_pt(p) && self.more.iter().all(|m| m.replica_pt(p))
    }
    fn replica_set_meta(&mut self, d: u8, s: u32, meta: CtMeta) -> Result<()> {
        self.rep(d)?.replica_set_meta(d, s, meta)
    }
    fn replica_fork(&mut self, d: u8, here: &Stream<Compute>) -> Result<()> {
        self.rep(d)?.replica_fork(d, here)
    }
    fn replica_join(&mut self, d: u8, here: &Stream<Compute>) -> Result<()> {
        self.rep(d)?.replica_join(d, here)
    }
    fn replica_wait(&mut self, d: u8, ev: &Event) -> Result<()> {
        self.rep(d)?.replica_wait(d, ev)
    }
    fn replica_stamp(&mut self, d: u8, buf: *mut u64, idx: i32) -> Result<()> {
        self.rep(d)?.replica_stamp(d, buf, idx)
    }
    fn dma_fork(&mut self, here: &Stream<Compute>) -> Result<()> {
        self.first.dma_fork(here)?;
        let fork = self.first.lane.as_ref().map(|l| l.fork).ok_or_else(|| crate::error::Error::Replay { block: String::new(), msg: "PC_REPLICA_DMA without the asynchronous lane".into() })?;
        self.more.iter_mut().try_for_each(|m| m.dma_after(fork))
    }
    fn dma_join(&mut self, here: &Stream<Compute>) -> Result<()> {
        self.first.dma_join(here)?;
        self.more.iter_mut().try_for_each(|m| m.dma_joined(here))
    }
    fn dma_wait(&mut self, to: u8, ev: &Event) -> Result<()> {
        match to {
            0 => self.first.dma_wait(0, ev),
            d => self.rep(d)?.dma_after(ev),
        }
    }
    fn dma_copy(&mut self, c: usize, from: u8, to: u8, s: u32, here_slot: &mut Ct<'a, W>) -> Result<()> {
        // the source: this device's slot, or a replica's with its device (both outlive the call)
        let src: Option<(*const Ct<'a, W>, &'r pc_cuda::Device)> = match from {
            0 => None,
            d => {
                let m = self.rep_ref(d).and_then(|m| m.replica_slot(d, s).map(|x| (x as *const Ct<'a, W>, m.there)));
                Some(m.ok_or_else(|| crate::error::Error::Replay { block: String::new(), msg: format!("slot {s} of device {d}") })?)
            }
        };
        // SAFETY: the slots belong to the bound blocks, which outlive the run; the copy's source device is not `to`
        match (src, to) {
            (Some((x, sd)), 0) => self.first.dma_back(c, here_slot, unsafe { &*x }, sd),
            (Some((x, sd)), d) => self.rep(d)?.dma_in(c, s, unsafe { &*x }, sd),
            (None, d) => {
                let m = self.rep(d)?;
                let here = m.here;
                m.dma_in(c, s, here_slot, here)
            }
        }
    }
    fn dma_event(&self, c: usize, to: u8) -> Option<&Event> {
        match to {
            0 => self.first.dma_event(c, 0),
            d => self.rep_ref(d).and_then(|m| m.dma_event(c, d)),
        }
    }
    fn replica_slot_ptr(&mut self, d: u8, s: u32) -> Option<*mut Ct<'a, W>> {
        self.rep(d).ok()?.replica_slot_ptr(d, s)
    }
    fn replica_copy_in(&mut self, d: u8, s: u32, src: &Ct<'a, W>) -> Result<()> {
        self.rep(d)?.replica_copy_in(d, s, src)
    }
    fn replica_slot(&self, d: u8, s: u32) -> Option<&Ct<'a, W>> {
        self.rep_ref(d)?.replica_slot(d, s)
    }
    fn replica_issue(&mut self, d: u8, sh: &Shadow, source: KskSource, i: usize, unit: Option<(u32, usize)>, signal: Option<usize>) -> Result<()> {
        self.rep(d)?.replica_issue(d, sh, source, i, unit, signal)
    }
    fn replica_event(&self, d: u8, i: usize) -> Option<&Event> {
        self.rep_ref(d)?.replica_event(d, i)
    }

    // ── every helper's constant ring ──────────────────────────────────────────────────────────────────────────────

    fn ring_lease_begin(&mut self) -> pc_gpu::Result<()> {
        (0..self.helpers()).try_for_each(|h| self.at(h).ring_lease_begin())
    }
    fn ring_lease_end(&mut self) -> pc_gpu::Result<Vec<usize>> {
        let mut v = vec![];
        for h in 0..self.helpers() {
            v.extend(self.at(h).ring_lease_end()?.into_iter().map(|x| x | h << HELPER_SHIFT));
        }
        Ok(v)
    }
    fn ring_release(&mut self, pushes: &[usize]) {
        for h in 0..self.helpers() {
            let mine: Vec<usize> = pushes.iter().filter(|&&x| x >> HELPER_SHIFT == h).map(|&x| x & ((1 << HELPER_SHIFT) - 1)).collect();
            self.at(h).ring_release(&mine);
        }
    }
}

/// A split product's 16 operands a side on `devs` > 2 devices: how many this device converts (0 ..) and the first helper
/// (8 ..), and the runs the other helpers do (helper index, operands).
fn operand_parts(devs: usize) -> (usize, Vec<(usize, std::ops::Range<usize>)>) {
    let half = pc_core::ccmm_keys::NBIG / 2;
    let n = (2 * half).div_ceil(devs).clamp(1, half);
    let rest: Vec<usize> = (n..half).chain(half + n..2 * half).collect();
    let mut at = 0;
    let mut runs = vec![];
    for (e, k) in even_parts(rest.len(), devs - 2).into_iter().enumerate() {
        for r in rest[at..at + k].chunk_by(|a, b| a + 1 == *b) {
            runs.push((e + 1, r[0]..r[0] + r.len()));
        }
        at += k;
    }
    (n, runs)
}

/// The device that refreshes each of a run's `n` CCMM outputs on `devs` devices (0 = the session's): as even a deal as
/// the device's batch limit allows. Two devices: the last half on the second. More: a split product (PC_CCMM_SPLIT)
/// leaves the last half of the outputs on the first helper, so this device and that one each keep the front of their
/// half and the others take what is left of both.
pub fn output_devices(n: usize, devs: usize) -> Vec<u8> {
    let mut of = vec![0u8; n];
    if devs < 2 || n < 2 {
        return of;
    }
    if devs == 2 {
        of[n - (n / 2).min(crate::program::GRID_INPUTS)..].fill(1);
        return of;
    }
    let quota: Vec<usize> = even_parts(n, devs);
    let h = n - n / 2;
    let q1 = quota[1].min(crate::program::GRID_INPUTS).min(n - h);
    of[h..h + q1].fill(1);
    // (what the others' batch limit leaves over stays here)
    let mut left = (quota[0]..h).chain(h + q1..n);
    for (d, &q) in quota.iter().enumerate().skip(2) {
        for i in left.by_ref().take(q.min(crate::program::GRID_INPUTS)) {
            of[i] = d as u8;
        }
    }
    // an output no helper took, behind this device's range: the front of the run is this device's, so swap it there
    while let Some(i) = (0..n).rev().find(|&i| of[i] == 0).filter(|&i| of[..i].iter().any(|&d| d != 0)) {
        let j = of.iter().position(|&d| d != 0).unwrap_or(0);
        of.swap(i, j);
    }
    of
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn operands_are_dealt_once() {
        for devs in 3..=8 {
            let (n, rest) = operand_parts(devs);
            let mut seen: Vec<usize> = (0..n).chain(8..8 + n).chain(rest.iter().flat_map(|(_, r)| r.clone())).collect();
            seen.sort_unstable();
            assert_eq!(seen, (0..16).collect::<Vec<_>>(), "{devs} devices");
            let most = (1..devs - 1).map(|e| rest.iter().filter(|x| x.0 == e).map(|x| x.1.len()).sum::<usize>()).max().unwrap_or(0);
            assert!(most <= n && rest.iter().all(|x| x.0 >= 1 && x.0 < devs - 1), "{devs} devices: {n}, {rest:?}");
        }
        assert_eq!(operand_parts(4), (4, vec![(1, 4..8), (2, 12..16)]));
    }
}
