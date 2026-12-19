//! PC_INTERLEAVE=1: a block that holds several independent computations (two tokens' blocks in one program) issued side
//! by side instead of one after the other. On several devices each one's launches and copies then come in the order
//! they run: a computation's first copies do not queue behind another's last, and its device does not wait for the
//! host to issue the whole of the others. Each computation keeps its own order; the values stay the same.
//! PC_INTERLEAVE=list:<n> (default off until an A/B wins): then the steps in the order an ideal schedule on n devices
//! starts them (the longest remaining path first, copies free), in two.rs's atoms. A device runs its steps in program
//! order, so a step on a block's critical path no longer stands behind work that could wait.

use super::two::{atoms, op_ms};
use crate::program::{Kind, Op, Program, VarId};
use std::collections::HashMap;

pub fn on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| matches!(std::env::var("PC_INTERLEAVE").as_deref().map(str::trim), Ok("1") | Ok("on")) || lanes() > 0)
}

/// PC_INTERLEAVE=list:<n>: the devices of the ideal schedule (0 = not asked for).
pub(super) fn lanes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_INTERLEAVE").ok().and_then(|v| v.trim().strip_prefix("list:")?.trim().parse().ok()).unwrap_or(0))
}

/// PC_INTERLEAVE_CAP=<ms> (with `list`; default 0.3): what a group of light steps grows to.
fn cap() -> f64 {
    static V: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_INTERLEAVE_CAP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0.3))
}

/// Device ms of one op by its level and route (replica.rs's `measured_cost`, on the program).
fn dev_ms(p: &Program, op: &Op) -> f64 {
    let level = op.all_outs().first().map_or(0.0, |&v| f64::from(p.vars[v as usize].meta.level));
    let ks = 0.052 + 0.0029 * (48.0 - level).max(0.0);
    match &op.kind {
        Kind::Batched(m) => m.iter().map(|x| dev_ms(p, x)).sum(),
        Kind::Bootstrap(s) => {
            let r = &p.bts_sites[*s as usize].route;
            let d = f64::from(r.raise_drop);
            match r.slots {
                _ if r.spru_h > 0 => 5.43 - 0.27 * d,
                0 if !r.stc_first => 13.5,
                0 if !r.real => 15.1 - 0.86 * d,
                0 => 10.75 - 0.58 * d,
                _ => 9.0 - 0.467 * d,
            }
        }
        Kind::CoeffSum { pts, .. } => pts.len() as f64 / 32.0 * (0.03 + 0.0279 * (54.0 - level).max(1.0)),
        Kind::Rotate(k) if *k != 0 => ks,
        Kind::Conjugate => ks,
        Kind::RotateSum(v) => ks * (1.0 + 0.18 * v.len() as f64),
        Kind::Mult | Kind::Square | Kind::MultRescale { .. } => 0.085 + 0.0035 * (42.0 - level).max(0.0),
        _ => op_ms(p, op),
    }
}

/// The program's steps in the order an ideal schedule on `d` devices starts them, each stretch between two finishes
/// (matmuls: every device takes part) by itself.
fn list(p: &mut Program, d: usize) {
    let fin = |o: &Op| o.members().iter().any(|m| matches!(m.kind, Kind::Finish { .. }));
    let mut rest = std::mem::take(&mut p.ops);
    let mut done: Vec<Op> = Vec::with_capacity(rest.len());
    while !rest.is_empty() {
        let k = rest.iter().position(fin).unwrap_or(rest.len());
        let tail = rest.split_off(k.max(1));
        p.ops = std::mem::replace(&mut rest, tail);
        if k > 1 {
            stretch(p, d);
        }
        done.append(&mut p.ops);
    }
    p.ops = done;
}

fn stretch(p: &mut Program, d: usize) {
    let at = atoms(p, cap());
    let n = at.len();
    let ms: Vec<f64> = at.iter().map(|a| p.ops[a.lo..a.hi].iter().map(|o| dev_ms(p, o)).sum()).collect();
    let mut prod: HashMap<VarId, usize> = HashMap::new();
    let (mut left, mut succ) = (vec![0usize; n], vec![vec![]; n]);
    for (k, a) in at.iter().enumerate() {
        let mut from: Vec<usize> = p.ops[a.lo..a.hi].iter().flat_map(|o| o.all_ins()).filter_map(|v| prod.get(&v).copied()).filter(|&q| q != k).collect();
        from.sort_unstable();
        from.dedup();
        left[k] = from.len();
        from.into_iter().for_each(|q| succ[q].push(k));
        p.ops[a.lo..a.hi].iter().flat_map(|o| o.all_outs()).for_each(|v| {
            prod.insert(v, k);
        });
    }
    let mut rank = vec![0.0f64; n];
    for k in (0..n).rev() {
        rank[k] = ms[k] + succ[k].iter().map(|&q| rank[q]).fold(0.0, f64::max);
    }
    // time passes from one end to the next: the free devices take the ready atoms with the longest way to go
    let mut ready: Vec<usize> = (0..n).filter(|&k| left[k] == 0).collect();
    let mut busy: Vec<(f64, usize)> = vec![];
    let (mut now, mut order) = (0.0f64, Vec::with_capacity(n));
    while !ready.is_empty() || !busy.is_empty() {
        while busy.len() < d && !ready.is_empty() {
            let (x, _) = ready.iter().enumerate().max_by(|a, b| rank[*a.1].total_cmp(&rank[*b.1]).then(b.1.cmp(a.1))).expect("not empty");
            let k = ready.swap_remove(x);
            order.push(k);
            busy.push((now + ms[k], k));
        }
        let (x, _) = busy.iter().enumerate().min_by(|a, b| a.1 .0.total_cmp(&b.1 .0)).expect("a device works");
        let (t, k) = busy.swap_remove(x);
        now = t;
        for &q in &succ[k] {
            left[q] -= 1;
            if left[q] == 0 {
                ready.push(q);
            }
        }
    }
    if std::env::var_os("PC_REPLICA_LOG").is_some() {
        let (work, chain) = (ms.iter().sum::<f64>(), rank.iter().copied().fold(0.0, f64::max));
        eprintln!("[interleave] {} steps in {n} atoms: {work:.1} ms, longest chain {chain:.1}, ideal on {d} devices {now:.1}", p.ops.len());
    }
    let mut ops: Vec<_> = std::mem::take(&mut p.ops).into_iter().map(Some).collect();
    p.ops = order.into_iter().flat_map(|k| at[k].lo..at[k].hi).filter_map(|i| ops[i].take()).collect();
}

/// The share of the block's time a computation needs to count as one.
const SHARE: f64 = 0.1;
/// A step on the block's inputs shorter than this (ms) joins nothing: it is issued first.
const LIGHT_MS: f64 = 0.06;

/// The computations found (0 or 1: the program is as it was).
pub fn interleave(p: &mut Program) -> usize {
    let n = p.ops.len();
    if lanes() > 0 {
        list(p, lanes());
        return 0;
    }
    if p.ops.iter().flat_map(|o| o.members()).any(|o| matches!(o.kind, Kind::Finish { .. })) {
        return 0;
    }
    let ms: Vec<f64> = p.ops.iter().map(|o| op_ms(p, o)).collect();
    let mut par: Vec<usize> = (0..n).collect();
    fn fd(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    let mut prod: HashMap<VarId, usize> = HashMap::new();
    let mut light = vec![false; n];
    for (k, op) in p.ops.iter().enumerate() {
        let ins = op.all_ins();
        light[k] = ms[k] < LIGHT_MS && ins.iter().all(|v| !prod.contains_key(v));
        for q in ins.iter().filter_map(|v| prod.get(v)).copied().filter(|&q| !light[q]) {
            let (a, c) = (fd(&mut par, k), fd(&mut par, q));
            par[a] = c;
        }
        for v in op.all_outs() {
            prod.insert(v, k);
        }
    }
    // when each op starts if its computation runs alone
    let mut t: HashMap<usize, f64> = HashMap::new();
    let key: Vec<f64> = (0..n)
        .map(|k| {
            if light[k] {
                return -1.0;
            }
            let c = t.entry(fd(&mut par, k)).or_default();
            let at = *c;
            *c += ms[k];
            at
        })
        .collect();
    let total: f64 = ms.iter().sum();
    let found = t.values().filter(|&&v| v >= SHARE * total).count();
    if found < 2 {
        return found;
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| key[a].total_cmp(&key[b]));
    let mut ops: Vec<_> = std::mem::take(&mut p.ops).into_iter().map(Some).collect();
    p.ops = order.into_iter().filter_map(|k| ops[k].take()).collect();
    found
}
