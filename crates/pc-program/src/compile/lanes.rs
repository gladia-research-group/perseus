//! One card, two in-order lanes (PC_LANE_ORDER=1, default off): the block's ops reordered so that independent work of
//! the compute and the side lane overlaps, each op's lane chosen with it (`Program::var_lane`, taken by
//! `schedule::plan`), and the slots renamed for the new order. In program order the side lane has little to run: the
//! next independent step sits behind steps that wait for compute, and a slot written again too soon makes one lane
//! wait for the other's last read of its old value.
//!
//! What moves is an ATOM: a contiguous run of ops of the program order that bind issues as one unit (a rotation grid,
//! a rotation accumulation, a K-batch, a chain of rotations that keeps its ModUp in the workspaces) or a run of
//! linked element-wise ops. `Program::var_atom` keeps the atoms' borders, and no grid or accumulation forms across one:
//! an accumulation has one ModDown for all its terms, so a different grouping would give other words. Refreshes,
//! streamed-weight sums (in their order), lazy product sums and chained rotations stay on compute; nothing crosses a
//! finish. Same ops, same vars, same metadata: only the order, the lanes and the slots change.
//!
//! The slots: at most `extra_slots` more than the program order's allocation, a new value in the slot freed longest ago.
//! A schedule that needs more is made again under a lower limit; a block where none fits keeps its order.
use super::alloc;
use crate::program::{Kind, Op, Program, VarId, GRID_INPUTS};
use std::collections::{BTreeSet, HashMap, HashSet};

/// PC_LANE_ORDER: `1` / `on` = on; unset / `0` = off.
pub fn on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| matches!(std::env::var("PC_LANE_ORDER").as_deref().map(str::trim), Ok("1") | Ok("on")))
}

/// PC_LANE_SLOTS=<n> (default 8; in the model a Llama decode gains no more from 64): slots a block may take beyond the
/// program order's (a slot is one ciphertext at full size, whatever its level).
pub fn extra_slots() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_LANE_SLOTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(8))
}

/// PC_LANE_FREE=1 (default off; needs PC_LANE_ORDER): the lanes of a reordered block run past its dynamic steps (those with
/// arguments of the token's position, 0 to 15 a block) instead of joining before and forking after each.
pub fn free() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| matches!(std::env::var("PC_LANE_FREE").as_deref().map(str::trim), Ok("1") | Ok("on")))
}

/// Schedules tried under falling slot limits.
const TRIES: usize = 8;

/// Device ms of one op (averages per kind of a Llama decode's kernels, linear in the limbs left).
fn op_ms(p: &Program, op: &Op, n_q: u32) -> f64 {
    let v = op.all_outs().first().or(op.all_ins().first()).copied();
    let l = v.map_or(1.0, |v| n_q.saturating_sub(p.vars[v as usize].meta.level) as f64);
    match &op.kind {
        Kind::Batched(m) => m.iter().map(|x| op_ms(p, x, n_q)).sum(),
        Kind::Bootstrap(_) => 9.4,
        Kind::Finish { .. } => 11.7 * op.outs.len().max(1) as f64,
        Kind::CoeffSum { .. } => 0.114 + 0.0279 * l,
        Kind::RotateSum(_) => 0.098 + 0.0066 * l,
        Kind::Rotate(0) => 0.008,
        Kind::Rotate(_) => 0.011 + 0.0038 * l,
        Kind::Conjugate => 0.022 + 0.0033 * l,
        Kind::Mult | Kind::Square | Kind::MultRescale { .. } => 0.06 + 0.0032 * l,
        Kind::MultSum { .. } => 0.85,
        Kind::Rescale => 0.029,
        _ => 0.009,
    }
}

/// An op of element-wise passes only.
fn light(op: &Op) -> bool {
    matches!(
        op.kind,
        Kind::Add | Kind::Sub | Kind::AddPt(_) | Kind::MultPt(_) | Kind::AddConst(_) | Kind::MultConst(_) | Kind::Negate | Kind::MultI | Kind::Rescale | Kind::DropTo(_) | Kind::LevelTo(_)
    )
}

/// An op that stays on compute: its workspaces (refresh, finish, weight expander, the block's scratch slot) are
/// compute's, or it is a batch wider than a gather buffer.
fn compute_only(op: &Op) -> bool {
    op.members().iter().any(|m| matches!(m.kind, Kind::Bootstrap(_) | Kind::Finish { .. } | Kind::CoeffSum { .. } | Kind::MultSum { .. })) || op.members().len() > GRID_INPUTS
}

struct Atom {
    lo: usize,
    hi: usize,
    ms: f64,
    /// May run on the side lane.
    side: bool,
    /// Vars read from outside, vars something outside reads (or the block keeps).
    xin: Vec<VarId>,
    xout: Vec<VarId>,
    preds: Vec<usize>,
}

/// The atoms of `p` (its slots assigned: the units depend on them), with their dependencies.
fn atoms(p: &Program, n_q: u32) -> Vec<Atom> {
    let n = p.ops.len();
    // joined[i]: op i belongs to op i - 1's atom
    let mut joined = vec![false; n];
    let mut fixed = vec![false; n];
    let mut join = |lo: usize, hi: usize| joined[lo + 1..hi].iter_mut().for_each(|x| *x = true);
    for g in p.rotation_grids() {
        join(g.ops.0, g.ops.1);
    }
    for (r, ..) in p.rot_acc_chains() {
        join(r.0, r.1);
    }
    for i in p.mult_pt_adds() {
        join(i, i + 2);
    }
    let chains = p.rotation_chains();
    for c in &chains {
        c.ops.iter().for_each(|&i| fixed[i] = true);
        if !c.held {
            join(c.ops[0], c.ops[c.ops.len() - 1] + 1);
        }
    }
    let mut made: HashSet<VarId> = HashSet::new();
    for i in 0..n {
        let run = i > 0 && light(&p.ops[i - 1]);
        if !run {
            made.clear();
        }
        if light(&p.ops[i]) {
            let linked = |op: &Op| op.all_ins().iter().any(|v| made.contains(v));
            let next = || i + 1 < n && light(&p.ops[i + 1]) && linked(&p.ops[i + 1]) && p.ops[i + 1].all_ins().iter().any(|v| p.ops[i].outs.contains(v));
            if run && (linked(&p.ops[i]) || next()) {
                joined[i] = true;
            } else {
                made.clear();
            }
            made.extend(p.ops[i].all_outs());
        }
    }
    let keep: HashSet<VarId> = p.outputs.iter().copied().collect();
    let mut at: Vec<Atom> = vec![];
    let mut of: HashMap<VarId, usize> = HashMap::new();
    let (mut last_sum, mut lo): (Option<usize>, usize) = (None, 0);
    while lo < n {
        let mut hi = lo + 1;
        while hi < n && joined[hi] {
            hi += 1;
        }
        let k = at.len();
        let ops = &p.ops[lo..hi];
        let (mut xin, mut preds): (Vec<VarId>, BTreeSet<usize>) = (vec![], BTreeSet::new());
        for op in ops {
            for v in op.all_ins() {
                match of.get(&v) {
                    Some(&q) if q == k => continue,
                    Some(&q) => {
                        preds.insert(q);
                    }
                    None => {}
                }
                if !xin.contains(&v) {
                    xin.push(v);
                }
            }
            of.extend(op.all_outs().into_iter().map(|v| (v, k)));
        }
        if ops.iter().any(|o| matches!(o.kind, Kind::CoeffSum { .. })) {
            preds.extend(last_sum.replace(k));
        }
        let side = !(lo..hi).any(|i| fixed[i] || compute_only(&p.ops[i]));
        at.push(Atom { lo, hi, ms: ops.iter().map(|o| op_ms(p, o, n_q)).sum(), side, xin, xout: vec![], preds: preds.into_iter().collect() });
        lo = hi;
    }
    let atom_at = |i: usize| at.partition_point(|a| a.hi <= i);
    // held chains share one set of buffers: each whole before the next
    let held: Vec<(usize, usize)> = chains.iter().filter(|c| c.held).map(|c| (atom_at(c.ops[0]), atom_at(c.ops[c.ops.len() - 1]))).collect();
    let mut read: HashSet<VarId> = keep;
    at.iter().for_each(|a| read.extend(a.xin.iter().copied()));
    for a in at.iter_mut() {
        a.xout = p.ops[a.lo..a.hi].iter().flat_map(|o| o.all_outs()).filter(|v| read.contains(v)).collect();
    }
    for w in held.windows(2) {
        if w[1].0 > w[0].1 {
            at[w[1].0].preds.push(w[0].1);
        }
    }
    at
}

/// Two lanes from `lo` to `hi` (no finish inside), `live` slots held at most `cap` while anything fits: the ready atom of
/// the longest tail first, on compute any, on the side lane those that may run there. Appends (atom, lane) in start order.
#[allow(clippy::too_many_arguments)]
fn region(at: &[Atom], lo: usize, hi: usize, keep: &HashSet<VarId>, left: &mut [u32], live: &mut usize, cap: usize, out: &mut Vec<(usize, u8)>) {
    let n = hi - lo;
    let mut succ: Vec<Vec<usize>> = vec![vec![]; n];
    let mut need = vec![0usize; n];
    for k in lo..hi {
        for &q in at[k].preds.iter().filter(|&&q| q >= lo) {
            succ[q - lo].push(k);
            need[k - lo] += 1;
        }
    }
    let mut tail = vec![0.0f64; n];
    for k in (lo..hi).rev() {
        tail[k - lo] = at[k].ms + succ[k - lo].iter().map(|&s| tail[s - lo]).fold(0.0, f64::max);
    }
    let mut ready: Vec<usize> = (lo..hi).filter(|&k| need[k - lo] == 0).collect();
    let mut cur: [Option<(usize, f64)>; 2] = [None; 2];
    let frees = |k: usize, left: &[u32]| at[k].xin.iter().filter(|&&v| left[v as usize] == 1 && !keep.contains(&v)).count();
    loop {
        for lane in 0..2 {
            if cur[lane].is_some() {
                continue;
            }
            let best = |a: &usize, b: &usize| tail[*a - lo].total_cmp(&tail[*b - lo]).then(b.cmp(a));
            let mut pick = ready.iter().copied().filter(|&k| (lane == 0 || at[k].side) && *live + at[k].xout.len() <= cap).max_by(best);
            if pick.is_none() && lane == 0 && cur[1].is_none() {
                // over the limit whatever runs: the atom that leaves the fewest slots held
                pick = ready.iter().copied().min_by_key(|&k| (at[k].xout.len() as i64 - frees(k, left) as i64, k));
            }
            if let Some(k) = pick {
                ready.retain(|&x| x != k);
                *live += at[k].xout.len();
                cur[lane] = Some((k, at[k].ms));
                out.push((k, lane as u8));
            }
        }
        if cur.iter().flatten().count() == 0 {
            break;
        }
        // both lanes advance alike while they overlap, so the choices need no sharing rate
        let dt = cur.iter().flatten().map(|c| c.1).fold(f64::INFINITY, f64::min);
        for c in cur.iter_mut() {
            let Some((k, ms)) = *c else { continue };
            if ms - dt > 1e-9 {
                *c = Some((k, ms - dt));
                continue;
            }
            *c = None;
            for &v in &at[k].xin {
                left[v as usize] -= 1;
                if left[v as usize] == 0 && !keep.contains(&v) {
                    *live -= 1;
                }
            }
            for &s in &succ[k - lo] {
                need[s - lo] -= 1;
                if need[s - lo] == 0 {
                    ready.push(s);
                }
            }
        }
    }
}

/// What the pass did to a block.
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub ops: usize,
    pub atoms: usize,
    /// Ops on the side lane.
    pub side: usize,
    /// Slots of the program order, and of the order kept.
    pub slots0: usize,
    pub slots: usize,
    /// False: no schedule fitted, the block keeps its order (and the lanes `schedule::plan` gives it).
    pub kept: bool,
    pub units_same: bool,
    /// Why the schedules tried were dropped.
    pub why: Vec<String>,
}

/// The rotation units an order binds to: (first output, ops) of every grid, accumulation and chain.
fn units(p: &Program) -> Vec<(VarId, usize)> {
    let mut u: Vec<(VarId, usize)> = p.rotation_grids().iter().map(|g| (p.ops[g.ops.0].all_outs()[0], g.ops.1 - g.ops.0)).collect();
    u.extend(p.rot_acc_chains().iter().map(|c| (p.ops[c.0 .0].all_outs()[0], c.0 .1 - c.0 .0)));
    u.extend(p.rotation_chains().iter().map(|c| (p.ops[c.ops[0]].all_outs()[0], c.ops.len())));
    u.sort_unstable();
    u
}

/// Reorder `p.ops`, set `p.var_lane` / `p.var_atom` and assign the slots (at most `extra` more than the program order's).
/// Leaves `p` with its order and its slots assigned when no schedule fits.
pub fn schedule(p: &mut Program, n_q: u32, bytes_per_limb: u64, extra: usize) -> Report {
    let mut base = p.clone();
    alloc::alloc(&mut base, n_q, bytes_per_limb);
    let slots0 = base.mem.slot_bytes.len();
    let at = atoms(&base, n_q);
    let mut rep = Report { ops: p.ops.len(), atoms: at.len(), slots0, slots: slots0, ..Default::default() };
    let keep: HashSet<VarId> = p.outputs.iter().copied().collect();
    let mut reads = vec![0u32; p.vars.len()];
    at.iter().flat_map(|a| &a.xin).for_each(|&v| reads[v as usize] += 1);
    let live0 = p.inputs.len();
    let barrier = |a: &Atom| base.ops[a.lo].members().iter().any(|m| matches!(m.kind, Kind::Finish { .. }));
    let limit = slots0 + extra;
    let want = units(&base);
    let mut cap = limit;
    for _ in 0..TRIES {
        let (mut left, mut live, mut order) = (reads.clone(), live0, Vec::with_capacity(at.len()));
        let mut lo = 0;
        while lo < at.len() {
            let mut hi = lo;
            while hi < at.len() && !barrier(&at[hi]) {
                hi += 1;
            }
            region(&at, lo, hi, &keep, &mut left, &mut live, cap, &mut order);
            if hi < at.len() {
                region(&at, hi, hi + 1, &keep, &mut left, &mut live, usize::MAX, &mut order);
            }
            lo = hi + 1;
        }
        let mut q = p.clone();
        q.ops = order.iter().flat_map(|&(k, _)| p.ops[at[k].lo..at[k].hi].iter().cloned()).collect();
        q.var_lane = vec![0; p.vars.len()];
        q.var_atom = vec![u32::MAX; p.vars.len()];
        for &(k, l) in &order {
            for v in p.ops[at[k].lo..at[k].hi].iter().flat_map(|o| o.all_outs()) {
                q.var_lane[v as usize] = l;
                q.var_atom[v as usize] = k as u32;
            }
        }
        // single values take new slots up to `room`; a batch wants consecutive ones, new ones when no run is free: the
        // room is lowered by what the batches ran over, before another order is tried
        let (bare, mut room) = (q.clone(), limit);
        let mut bad = None;
        for _ in 0..TRIES {
            q = bare.clone();
            alloc::alloc_lanes(&mut q, n_q, bytes_per_limb, room);
            let got = q.mem.slot_bytes.len();
            bad = if got > limit { Some(format!("{got} slots (room {room}, held {cap})")) } else { verify(p, &q).err() };
            if got <= limit || room == 0 {
                break;
            }
            rep.why.extend(bad.clone());
            room = room.saturating_sub((got - limit).max(4));
        }
        let got = q.mem.slot_bytes.len();
        rep.why.extend(bad.clone());
        if bad.is_none() {
            rep.side = q.ops.iter().filter(|o| o.all_outs().first().is_some_and(|&v| q.var_lane[v as usize] == 1)).count();
            rep.slots = got;
            rep.kept = true;
            rep.units_same = units(&q) == want;
            *p = q;
            return rep;
        }
        cap = cap.saturating_sub((got.saturating_sub(limit)).max(4));
    }
    *p = base;
    rep
}

/// Whether `q` is `p` in another order that computes the same values: the same ops once each, and, issued in `q`'s order
/// on `q`'s slots, every op finds in its operands' slots the vars it reads, and the block's outputs are there at the end.
pub fn verify(p: &Program, q: &Program) -> Result<(), String> {
    let key = |o: &Op| (o.all_outs(), o.all_ins());
    let mut a: Vec<_> = p.ops.iter().map(key).collect();
    let mut b: Vec<_> = q.ops.iter().map(key).collect();
    a.sort();
    b.sort();
    if a != b || p.inputs != q.inputs || p.outputs != q.outputs {
        return Err("not the same ops".into());
    }
    let slot = |v: VarId| q.vars[v as usize].slot.ok_or_else(|| format!("var {v} has no slot"));
    let mut holds: HashMap<u32, VarId> = HashMap::new();
    for &v in &q.inputs {
        if holds.insert(slot(v)?, v).is_some() {
            return Err(format!("input {v} shares a slot"));
        }
    }
    for (i, op) in q.ops.iter().enumerate() {
        // a batch may issue member by member: no member's output on another's operand
        let outs: Vec<u32> = op.all_outs().into_iter().map(slot).collect::<Result<_, _>>()?;
        for v in op.all_ins() {
            if holds.get(&slot(v)?) != Some(&v) {
                return Err(format!("op {i} reads var {v} from slot {}, which holds {:?}", slot(v)?, holds.get(&slot(v)?)));
            }
            if outs.contains(&slot(v)?) && !op.inplace {
                return Err(format!("op {i} writes the slot of its operand {v}"));
            }
        }
        if outs.iter().collect::<HashSet<_>>().len() != outs.len() {
            return Err(format!("op {i}: two outputs in one slot"));
        }
        holds.extend(outs.into_iter().zip(op.all_outs()));
    }
    q.outputs.iter().try_for_each(|&v| if holds.get(&slot(v)?) == Some(&v) { Ok(()) } else { Err(format!("output {v} overwritten")) })
}

/// PC_LANE_DUMP=<dir>: `<dir>/<block>.json` for `tools/check_sched.py --order`: the program order and the new one as
/// (reads, writes, in place, members, kind, ms) of var ids, the inputs, the outputs, every var's slot (program order: `slot0`),
/// lane and atom.
pub fn dump(dir: &str, label: &str, p: &Program, q: &Program, n_q: u32) {
    let mut p = p.clone();
    alloc::alloc(&mut p, n_q, q.mem.bytes_per_limb);
    let ops = |p: &Program| p.ops.iter().map(|o| serde_json::json!([o.all_ins(), o.all_outs(), o.inplace, o.members().len(), o.members()[0].kind.name(), op_ms(p, o, n_q)])).collect::<Vec<_>>();
    let j = serde_json::json!({ "old": ops(&p), "new": ops(q), "inputs": q.inputs, "outputs": q.outputs, "slot0": p.vars.iter().map(|v| v.slot).collect::<Vec<_>>(), "slots0": p.mem.slot_bytes.len(), "slot": q.vars.iter().map(|v| v.slot).collect::<Vec<_>>(),
        "lane": q.var_lane, "atom": q.var_atom, "slots": q.mem.slot_bytes.len() });
    let _ = std::fs::create_dir_all(dir);
    let _ = std::fs::write(std::path::Path::new(dir).join(format!("{label}.json")), j.to_string());
}
