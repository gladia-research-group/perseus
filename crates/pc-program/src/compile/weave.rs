//! PC_INTERLEAVE=list:<n> (default off): a block's steps in the order an ideal schedule on n devices starts them (the
//! longest remaining path first, copies free). A device runs its steps in program order, so a step on the block's critical
//! path no longer stands behind work that could wait. What moves is two.rs's atom. A refresh batch and a finish (its share
//! per device) take as many devices as they have parts, each when it is free. Same steps, same values.
use super::two::{atoms, op_ms};
use crate::program::{Kind, Op, Program, VarId};
use std::collections::HashMap;

/// PC_INTERLEAVE=list:<n>: the devices of the ideal schedule (0 = off).
pub fn lanes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_INTERLEAVE").ok().and_then(|v| v.trim().strip_prefix("list:")?.trim().parse().ok()).unwrap_or(0))
}

fn env(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d)
}

/// Device ms of one step by its level and route (`replica::cost`'s measured times, on the program).
fn dev_ms(p: &Program, op: &Op) -> f64 {
    let level = op.all_outs().first().map_or(0.0, |&v| f64::from(p.vars[v as usize].meta.level));
    let ks = 0.052 + 0.0029 * (48.0 - level).max(0.0);
    match &op.kind {
        Kind::Batched(m) => m.iter().map(|x| dev_ms(p, x)).sum(),
        #[cfg(feature = "gpu")]
        Kind::Bootstrap(s) => crate::replica::refresh_ms(&p.bts_sites[*s as usize].route),
        #[cfg(feature = "gpu")]
        Kind::Finish { desc, .. } => crate::replica::finish_ms(desc.as_deref(), op.ins.len(), op.outs.len()),
        Kind::CoeffSum { pts, .. } => pts.len() as f64 / 32.0 * (0.03 + 0.0279 * (54.0 - level).max(1.0)),
        Kind::Rotate(k) if *k != 0 => ks,
        Kind::Conjugate => ks,
        Kind::RotateSum(v) => ks * (1.0 + 0.18 * v.len() as f64),
        Kind::Mult | Kind::Square | Kind::MultRescale { .. } => 0.085 + 0.0035 * (42.0 - level).max(0.0),
        _ => op_ms(p, op),
    }
}

/// The parts of a step that run on devices of their own: a refresh batch's members, a finish's share per device.
fn parts(op: &Op, d: usize) -> usize {
    match &op.kind {
        Kind::Batched(m) if m.iter().all(|x| matches!(x.kind, Kind::Bootstrap(_))) => m.len(),
        Kind::Finish { .. } => d.min(op.outs.len()).max(1),
        _ => 1,
    }
}

/// `p`'s steps in the order an ideal schedule on `d` devices starts them. PC_INTERLEAVE_CAP=<ms> (default 0.3): what a
/// group of light steps grows to. So that few values live at once, a group shorter than PC_INTERLEAVE_LIGHT (default 2 ms)
/// is issued at most PC_INTERLEAVE_SLACK (default 1 ms) before the ideal schedule needs it, and one that leaves fewer
/// values than it ends as soon as it can.
pub fn list(p: &mut Program, d: usize) {
    let at = atoms(p, env("PC_INTERLEAVE_CAP", 0.3));
    let n = at.len();
    let np: Vec<usize> = at.iter().map(|a| if a.hi - a.lo == 1 { parts(&p.ops[a.lo], d) } else { 1 }).collect();
    // a part's ms
    let ms: Vec<f64> = at.iter().zip(&np).map(|(a, &k)| p.ops[a.lo..a.hi].iter().map(|o| dev_ms(p, o)).sum::<f64>() / k as f64).collect();
    let mut prod: HashMap<VarId, usize> = HashMap::new();
    let (mut pred, mut succ) = (vec![vec![]; n], vec![vec![]; n]);
    let (mut rd, mut wr) = (vec![vec![]; n], vec![0usize; n]);
    let mut uses: HashMap<VarId, usize> = HashMap::new();
    let mut last_pin: Option<usize> = None;
    for (k, a) in at.iter().enumerate() {
        let ops = &p.ops[a.lo..a.hi];
        let made: Vec<VarId> = ops.iter().flat_map(|o| o.all_outs()).collect();
        let inner: Vec<VarId> = ops.iter().flat_map(|o| o.all_ins()).collect();
        rd[k] = inner.iter().copied().filter(|v| !made.contains(v)).collect::<Vec<VarId>>();
        rd[k].sort_unstable();
        rd[k].dedup();
        let mut from: Vec<usize> = rd[k].iter().filter_map(|v| prod.get(v).copied()).collect();
        // streamed-weight sums keep their order
        if ops.iter().any(|o| matches!(o.kind, Kind::CoeffSum { .. })) {
            from.extend(last_pin.replace(k));
        }
        from.sort_unstable();
        from.dedup();
        from.iter().for_each(|&q: &usize| succ[q].push(k));
        pred[k] = from;
        for &v in &rd[k] {
            *uses.entry(v).or_default() += 1;
        }
        for &v in &made {
            prod.insert(v, k);
        }
        wr[k] = made.len() - made.iter().filter(|v| inner.contains(v)).count();
    }
    for v in p.outputs.iter().copied() {
        *uses.entry(v).or_default() += 1;
    }
    // the way to the end: the atom's own time on the devices it can take, and what follows
    let mut rank = vec![0.0f64; n];
    for k in (0..n).rev() {
        rank[k] = ms[k] * np[k].div_ceil(d) as f64 + succ[k].iter().map(|&q| rank[q]).fold(0.0, f64::max);
    }
    // of two atoms about as far from the end, the first in program order (else sibling chains advance side by side, all their
    // values live): PC_INTERLEAVE_TIER=<ms>, default 15
    let width = env("PC_INTERLEAVE_TIER", 15.0).max(1e-3);
    let tier: Vec<u64> = rank.iter().map(|r| (r / width) as u64).collect();
    let mut left: Vec<usize> = pred.iter().map(Vec::len).collect();
    let mut ready: Vec<usize> = (0..n).filter(|&k| left[k] == 0).collect();
    // parts not started, and not ended; when each atom starts
    let (mut open, mut run) = (np.clone(), np.clone());
    let mut start = vec![f64::INFINITY; n];
    let mut busy: Vec<(f64, usize)> = vec![];
    let (mut now, mut done) = (0.0f64, 0usize);
    while !ready.is_empty() || !busy.is_empty() {
        while busy.len() < d && !ready.is_empty() {
            let Some((x, &k)) = ready.iter().enumerate().max_by(|a, b| tier[*a.1].cmp(&tier[*b.1]).then(b.1.cmp(a.1))) else { break };
            start[k] = start[k].min(now);
            open[k] -= 1;
            if open[k] == 0 {
                ready.swap_remove(x);
            }
            busy.push((now + ms[k], k));
        }
        let Some((x, _)) = busy.iter().enumerate().min_by(|a, b| a.1 .0.total_cmp(&b.1 .0)) else { break };
        let (t, k) = busy.swap_remove(x);
        now = t;
        run[k] -= 1;
        if run[k] == 0 {
            done += 1;
            for &q in &succ[k] {
                left[q] -= 1;
                if left[q] == 0 {
                    ready.push(q);
                }
            }
        }
    }
    if done != n {
        eprintln!("[interleave] {}: {done} of {n} step groups ordered, the program order kept", p.block);
        return;
    }
    if std::env::var_os("PC_REPLICA_LOG").is_some() {
        let (work, chain) = (ms.iter().zip(&np).map(|(m, &k)| m * k as f64).sum::<f64>(), rank.iter().copied().fold(0.0, f64::max));
        eprintln!("[interleave] {}: {} steps in {n} atoms: {work:.1} ms, longest chain {chain:.1}, ideal on {d} devices {now:.1}", p.block, p.ops.len());
    }
    // where each atom is issued: a value is made late and used up early
    let (light, slack) = (env("PC_INTERLEAVE_LIGHT", 2.0), env("PC_INTERLEAVE_SLACK", 1.0));
    let (mut late, mut key) = (start.clone(), start.clone());
    for k in (0..n).rev() {
        if ms[k] * (np[k] as f64) < light {
            late[k] = succ[k].iter().map(|&q| late[q]).fold(f64::INFINITY, f64::min) - ms[k];
            if !late[k].is_finite() {
                late[k] = start[k];
            }
            key[k] = start[k].max(late[k] - slack);
        }
    }
    for k in 0..n {
        let ends = rd[k].iter().filter(|v| uses.get(v) == Some(&1)).count();
        if ms[k] * (np[k] as f64) < light && wr[k] < ends {
            key[k] = key[k].min(pred[k].iter().map(|&q| key[q]).fold(0.0, f64::max));
        }
    }
    // by that time, never before what an atom reads. PC_INTERLEAVE_LIVE=<values> (default 120): with that many alive, first
    // an atom that ends more than it leaves, else the first left in program order (always possible, and that order holds few)
    let cap = env("PC_INTERLEAVE_LIVE", 120.0) as i64;
    let mut left: Vec<usize> = pred.iter().map(Vec::len).collect();
    let mut ready: Vec<usize> = (0..n).filter(|&k| left[k] == 0).collect();
    let mut live = p.inputs.len() as i64;
    let mut order = Vec::with_capacity(n);
    while !ready.is_empty() {
        let grows = |k: usize| wr[k] as i64 - rd[k].iter().filter(|v| uses.get(v) == Some(&1)).count() as i64;
        let by_key = |a: &usize, b: &usize| key[*a].total_cmp(&key[*b]).then(a.cmp(b));
        let next = if live < cap {
            ready.iter().copied().min_by(|a, b| by_key(a, b))
        } else {
            ready.iter().copied().filter(|&k| grows(k) < 0).min_by(|a, b| by_key(a, b)).or_else(|| ready.iter().copied().min())
        };
        let Some(k) = next else { break };
        ready.retain(|&q| q != k);
        live += grows(k);
        for v in &rd[k] {
            if let Some(u) = uses.get_mut(v) {
                *u -= 1;
            }
        }
        order.push(k);
        for &q in &succ[k] {
            left[q] -= 1;
            if left[q] == 0 {
                ready.push(q);
            }
        }
    }
    let mut ops: Vec<_> = std::mem::take(&mut p.ops).into_iter().map(Some).collect();
    p.ops = order.into_iter().flat_map(|k| at[k].lo..at[k].hi).filter_map(|i| ops[i].take()).collect();
}
