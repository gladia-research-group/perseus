//! The plan of a block: its issue groups and what may move, the placement, then per step the copies between the devices
//! and the cross-device waits that keep it exact.
use super::cost::cost;
use super::held::{held_room, held_share, NO_HOME};
use super::search::{owner_place, place, search};
use super::sim::{holder, runs_on, simulate, Groups};
use super::{batch_whole, bts_mode, dma, dup_id, dup_of, hinted, own_lazy, place_mode, prefill_cost, search_on, splitk, unit_split, ReplicaSched, XCopy, MAX_DEVS, MIN_GAIN_MS};
use crate::bind::{Bound, StepOp, UnitKind, NONE};
use crate::schedule::rw;
use pc_gpu::bts::RouteKind;
use pc_gpu::matmul::pcmm::even_parts;
use pc_gpu::DevWord;

/// The steps as issue groups: a unit's steps together, others alone ([lo, hi)).
fn groups<W: DevWord>(b: &Bound<'_, W>) -> Vec<(usize, usize)> {
    let n = b.steps.len();
    let mut g = vec![];
    let mut i = 0;
    while i < n {
        let hi = match b.unit_of.get(i).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]) {
            // PC_REPLICA_SPLITK: a batch of products is no group (its members, often of different heads, would glue
            // the heads' work into one component); members placed on both devices issue one by one
            Some(u) if splitk() && matches!(u.kind, UnitKind::Mult { .. }) => i + 1,
            Some(u) => u.hi as usize,
            None => i + 1,
        }
        .max(i + 1);
        g.push((i, hi));
        i = hi;
    }
    g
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
fn kv_homes_pin<W: DevWord>(b: &Bound<'_, W>, gs: &[(usize, usize)], grw: &[(Vec<u32>, Vec<u32>)], home: &mut Vec<u8>, mv: &mut [bool], ns: usize, devs: usize) {
    if home.is_empty() {
        *home = vec![NO_HOME; gs.len()];
    }
    // per slot: the helpers whose states its current version derives from (a bit each)
    let mut tag = vec![0u8; ns];
    for &(s, d) in b.slot_home.iter().filter(|&&(s, d)| (s as usize) < ns && (d as usize) < devs) {
        tag[s as usize] = 1 << d;
    }
    let named = |j: usize, part: &str| b.names.get(b.steps[j].var as usize).is_some_and(|nm| nm.contains(part));
    let mut pinned = [0usize; MAX_DEVS];
    for (k, &(lo, hi)) in gs.iter().enumerate() {
        let t = grw[k].0.iter().fold(0u8, |a, &s| a | tag[s as usize]);
        for &s in &grw[k].1 {
            tag[s as usize] = t;
        }
        if home[k] != NO_HOME {
            continue;
        }
        // a q.K^T group on the states of one helper only runs there
        if t.count_ones() == 1 && (lo..hi).all(|j| named(j, "_qkt~")) {
            let d = t.trailing_zeros() as u8;
            home[k] = d;
            mv[k] = false;
            pinned[d as usize] += hi - lo;
        }
    }
    if std::env::var_os("PC_REPLICA_LOG").is_some() {
        eprintln!("[replica] {}: K/V states kept on helpers {}, steps pinned per device {:?}", b.label, b.slot_home.len(), &pinned[..devs]);
    }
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

/// The share of group `lo` (a finish, a split refresh batch) each of `devs` devices runs; `own`: its owned outputs.
/// Two devices: half each (PC_REPLICA_UNIT_SPLIT=1: a batch's members as the remote lane splits them, an odd batch one
/// more here). More: a batch's members as they are dealt, a finish's outputs by their owners (none: evenly).
fn shares<W: DevWord>(b: &Bound<'_, W>, lo: usize, own: &[(u32, u8)], devs: usize) -> Vec<f64> {
    let k = match b.unit_of.get(lo).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]) {
        Some(u) if matches!(u.kind, UnitKind::Refresh { .. }) => (u.hi - u.lo) as usize,
        _ => 0,
    };
    if devs == 2 {
        // PC_FINISH_ODD=far: a finish's shares as its outputs are dealt
        if let (true, false, StepOp::Finish { f }) = (pc_gpu::matmul::pcmm::finish_odd_far() || prefill_cost(), own.is_empty(), &b.steps[lo].op) {
            let n = b.finishes.get(*f as usize).map_or(1, |fs| fs.outs.len().max(1)) as f64;
            let there = (own.len() as f64 / n).min(1.0);
            return vec![1.0 - there, there];
        }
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

/// Whether step / unit `i` may run on the replica.
fn movable<W: DevWord>(b: &Bound<'_, W>, i: usize, holds: &dyn Fn(RouteKind) -> bool, pt_ok: &dyn Fn(u32) -> bool, sums: bool) -> bool {
    if b.cuts(i) {
        return false;
    }
    let unit = b.unit_of.get(i).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]);
    if let Some(u) = unit {
        match &u.kind {
            UnitKind::Refresh { kind, .. } => return batch_whole() && holds(*kind),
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

/// What `plan` places a block with.
pub struct PlanInputs<'p> {
    /// this device and the replicas (`devs - 1`)
    pub devs: usize,
    /// the route families the replicas hold
    pub holds: &'p dyn Fn(RouteKind) -> bool,
    /// the plaintexts they hold a copy of
    pub pt_ok: &'p dyn Fn(u32) -> bool,
    /// whether every replica runs streamed-weight sums
    pub sums: bool,
    /// per step (a finish, a split refresh batch's first step), the output slots its remote parts leave in a replica's
    /// slots too, and which (ownership, PC_OWN; empty = none)
    pub owned: &'p dyn Fn(usize) -> Vec<(u32, u8)>,
    /// one ciphertext copied across the devices at a level (ms)
    pub copy_ms: &'p dyn Fn(u32) -> f64,
    /// PC_STREAM_HELD: the device keeping the rows of the streamed sum at a step (`WeightHomes::of`)
    pub home_of: &'p dyn Fn(usize) -> Option<u8>,
    /// PC_REPLICA=all (a correctness drill): every movable step on a replica
    pub force_all: bool,
}

/// The replica plan of `b`.
pub fn plan<W: DevWord>(b: &Bound<'_, W>, x: &PlanInputs<'_>) -> ReplicaSched {
    let PlanInputs { devs, holds, pt_ok, sums, owned, copy_ms, home_of, force_all } = *x;
    let devs = devs.clamp(2, MAX_DEVS);
    let n = b.steps.len();
    let ns = b.n_slots.max(1) + 1;
    let gs = groups(b);
    let grw: Vec<(Vec<u32>, Vec<u32>)> = gs.iter().map(|&g| group_rw(b, g, ns)).collect();
    let gc: Vec<f64> = gs.iter().map(|&(lo, hi)| (lo..hi).map(|j| cost(b, j)).sum()).collect();
    let unit_at = |lo: usize| b.unit_of.get(lo).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]);
    let splits = |lo: usize| matches!(b.steps[lo].op, StepOp::Finish { .. }) || !batch_whole() && unit_at(lo).is_some_and(|u| matches!(u.kind, UnitKind::Refresh { .. }));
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
    let (mut srows, mut home, mut room) = (vec![], vec![], [u32::MAX; MAX_DEVS]);
    if held_share(devs).is_some() && sums && !b.coeff_sums.is_empty() {
        let sum_rows = |j: usize| if let StepOp::CoeffSum { c } = b.steps[j].op { b.coeff_sums[c as usize].rows.len() as u32 } else { 0 };
        srows = gs.iter().map(|&(lo, hi)| (lo..hi).map(sum_rows).sum()).collect::<Vec<u32>>();
        home = gs.iter().zip(&srows).map(|(&(lo, _), &r)| if r > 0 { home_of(lo).unwrap_or(NO_HOME) } else { NO_HOME }).collect::<Vec<u8>>();
        room = held_room(srows.iter().sum(), devs);
        // what an earlier class of the block keeps there already
        for (&r, &h) in srows.iter().zip(&home).filter(|(_, &h)| (h as usize) < devs) {
            room[h as usize] = if room[h as usize] == u32::MAX { u32::MAX } else { room[h as usize].saturating_sub(r) };
        }
    }
    // PC_KV_HOMES: the K/V states a helper keeps (`Bound::slot_home`) are there when the block starts, the q.K^T groups
    // that read them (and nothing another helper keeps) run there
    let v0 = slot_valid0(b, ns, devs);
    if !v0.is_empty() && !force_all {
        kv_homes_pin(b, &gs, &grw, &mut home, &mut mv, ns, devs);
    }
    // the block's outputs, by the group that writes each last (they end on this device)
    let mut last_outs: Vec<Vec<u32>> = vec![];
    if !force_all && search_on(devs) && dma() {
        last_outs = vec![vec![]; gs.len()];
        let mut seen = std::collections::BTreeSet::new();
        for s in b.outputs.iter().map(|o| o.1).filter(|&s| (s as usize) < ns && seen.insert(s)) {
            if let Some(k) = grw.iter().rposition(|(_, w)| w.contains(&s)) {
                last_outs[k].push(s);
            }
        }
    }
    let (fan, readers) = if !force_all && search_on(devs) && dma() { fans(b, &gs, &grw, &gc, &gwc, &mv, ns) } else { (vec![], vec![]) };
    let g = Groups { gs: &gs, grw: &grw, gc: &gc, gown: &gown, share: &share, icp: &icp, gwc: &gwc, gdyn: &gdyn, fan: &fan, readers: &readers, srows: &srows, home: &home, room, outs: &last_outs, v0: &v0, ns, devs };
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
    let split_unit: Vec<bool> = b.units.iter().map(|u| matches!(u.kind, UnitKind::Mult { .. }) && splitk() && (u.lo as usize..u.hi as usize).any(|j| place_of[j] != place_of[u.lo as usize])).collect();
    let mut rs = ReplicaSched { dev: vec![0; n], copies: vec![vec![]; n], wait: vec![vec![]; n], signal: vec![false; n], own: vec![vec![]; n], dup: vec![0; n], dup_wait: Default::default(), dup_signal: Default::default(), split_unit: split_unit.clone(), base_ms: base, saving_ms: base - best, owner_ms, owner, hint_ms, hint, ..Default::default() };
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
    // per receiver, where its latest copy is issued: the next one not before it (copies onto a device in the order their
    // readers come, as the search counts them)
    let in_order = !force_all && search_on(devs);
    let mut last_at = [0usize; MAX_DEVS];
    // the block's outputs and the last step that writes each (copied here as soon as they exist, as the search counts them)
    let outs = !force_all && search_on(devs) && dma;
    let last_w: std::collections::HashMap<u32, usize> = b.outputs.iter().map(|o| o.1).filter(|&s| outs && (s as usize) < ns).map(|s| (s, (0..n).rev().find(|&j| rw(b, &b.steps[j]).1.contains(&s)).unwrap_or(n))).collect();
    let latest = |t: &[f64; MAX_DEVS]| t.iter().fold(0.0f64, |a, &x| a.max(x));
    let mut region_lo = 0usize;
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
        let hi = unit.map_or(i + 1, |u| u.hi as usize).max(i + 1);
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
            c += cost(b, j);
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
        for &d in &runs {
            // copies onto d of the slots it reads that are not valid there
            let start = t[d].max(arrive(d, &valid, &ready));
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
        let f = if is_fin {
            // a share on each device after its inputs
            let (at, t0) = (arrive(0, &valid, &ready), t[0]);
            let mut end = 0.0f64;
            for (e, h) in shares(b, i, &own, devs).into_iter().enumerate().filter(|&(e, h)| e == 0 || h > 0.0) {
                t[e] = t[e].max(if e > 0 && prefill_cost() { t0.max(at) } else { at }) + c * h;
                end = end.max(t[e]);
            }
            if prefill_cost() {
                t[0] = end;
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
    outs.retain(|s| wrote.contains(s) || !b.slot_home.iter().any(|h| h.0 == *s));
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
    rs
}
