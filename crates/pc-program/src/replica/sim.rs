//! The placement simulator: a block's time on in-order devices for a placement of its issue groups.
use super::held::{NO_HOME, ROW_OVER_MS};
use super::{dma, dma_place, own_lazy, search_on, MAX_DEVS};

/// The groups of a block and what the placement simulations read of them.
#[derive(Clone, Copy)]
pub struct Groups<'g> {
    pub gs: &'g [(usize, usize)],
    pub grw: &'g [(Vec<u32>, Vec<u32>)],
    /// each group's device time (ms)
    pub gc: &'g [f64],
    /// the output slots a group leaves on a helper (ownership), and which
    pub gown: &'g [Vec<(u32, u8)>],
    /// a finish's or a split refresh batch's share per device (empty: the group runs on one device)
    pub share: &'g [Vec<f64>],
    /// a copy's time (ms) of the value a slot comes into the block with, and of each slot a group writes (`grw`'s
    /// order): by the level the value is at; and whether a group starts a region (a dynamic step)
    pub icp: &'g [f64],
    pub gwc: &'g [Vec<f64>],
    pub gdyn: &'g [bool],
    /// the groups that may run on every device reading them (`ReplicaSched::dup`), and each one's readers (groups)
    pub fan: &'g [bool],
    pub readers: &'g [Vec<u32>],
    /// PC_STREAM_HELD: the weight rows a group reads, the device that keeps them already (NO_HOME: none yet), and the
    /// rows of this block each device has room for
    pub srows: &'g [u32],
    pub home: &'g [u8],
    pub room: [u32; MAX_DEVS],
    /// Per group, the block outputs it writes last (copied to this device as soon as they exist; empty: not modelled)
    pub outs: &'g [Vec<u32>],
    /// Per slot, the devices its value is on when the block starts (a bit each; empty: this device only): PC_KV_HOMES'
    /// K/V states kept on a helper (`Bound::slot_home`)
    pub v0: &'g [u8],
    pub ns: usize,
    pub devs: usize,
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
    pub(super) fn at(&self, k: usize, on: &[u8]) -> usize {
        match self.home.get(k) {
            Some(&h) if h != NO_HOME => h as usize,
            _ => on[k] as usize,
        }
    }
}

/// The devices each group runs on (a bit each) under placement `on`: a group of `fan` where its readers run.
pub(super) fn runs_on(g: &Groups<'_>, on: &[u8]) -> Vec<u8> {
    let mut m: Vec<u8> = (0..on.len()).map(|k| 1 << g.at(k, on)).collect();
    for k in (0..on.len()).rev() {
        if g.fan[k] {
            m[k] = g.readers[k].iter().fold(0, |a, &x| a | m[x as usize]);
        }
    }
    m
}

/// The holder of a slot's current version (`valid`: a bit per device) other than `d` where it is ready first.
pub(super) fn holder(valid: u8, ready: &[f64; MAX_DEVS], d: usize) -> usize {
    (0..MAX_DEVS).filter(|&e| e != d && valid & (1 << e) != 0).min_by(|&a, &b| ready[a].total_cmp(&ready[b])).unwrap_or(0)
}

/// The first time from `at` on that a link with these `busy` intervals (in order, apart) is free for `ms`; taken.
pub fn link(busy: &mut Vec<(f64, f64)>, at: f64, ms: f64) -> f64 {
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
pub fn simulate(g: &Groups<'_>, on: &[u8]) -> f64 {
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
    // as issued: a helper's share is forked from this device's stream, which joins it before it goes on
    let forked = super::prefill_cost();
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
        let c = gc[k];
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
                    t[e] = t[e].max(if forked { start } else { x }) + c * h;
                } else {
                    continue;
                }
                end = end.max(t[e]);
            }
            if forked {
                t[0] = end;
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
