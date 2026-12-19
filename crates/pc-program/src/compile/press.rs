//! Launches saved before the batching, the same residues in other ops or another order:
//! `rot_sums` (PC_KBATCH_ROT=1): `x + rot(x, k)` as the one-step rotation sum it is (`Kind::RotateSum([k])`: the
//! ModDown adds onto x), so a decode's heads share its K-batches and the add is gone.
//! `sink` (PC_SINK_PT=1): a plaintext product, or a copy (`AddConst(0)`), read only by a later add or sub, moved next
//! to it: the pair runs in one pass (bind's `MultPtAdd`, `Affine`), the product is never written, and a run of products
//! made long before their sums (a K/V push) holds one input instead of every product.
use crate::program::{Kind, Op, Program, Scalar, VarId};
use std::collections::HashMap;

fn set(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v.trim() == "1")
}

/// PC_KBATCH_ROT=1: single rotations and conjugations of sibling chains launch in K-batches (`batch::pull` gathers
/// them, bind makes a one-step batch a rotation grid), and `rot_sums`.
pub fn kbatch_rot() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| set("PC_KBATCH_ROT"))
}

/// PC_SINK_PT=1 (`sink`).
pub fn sink_pt() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| set("PC_SINK_PT"))
}

/// How many times each var is read (the block's outputs count once more).
pub fn uses(p: &Program) -> HashMap<VarId, usize> {
    let mut u: HashMap<VarId, usize> = HashMap::new();
    p.ops.iter().flat_map(|o| o.all_ins()).chain(p.outputs.iter().copied()).for_each(|v| *u.entry(v).or_default() += 1);
    u
}

fn producers(p: &Program) -> HashMap<VarId, usize> {
    p.ops.iter().enumerate().flat_map(|(i, o)| o.all_outs().into_iter().map(move |v| (v, i))).collect()
}

/// The outputs of the rotations and adds of every accumulation of two rotations or more (`Program::rot_acc_chains`: one
/// ModDown for all of them, so other words than one by one): they stay as they are.
pub fn summed(p: &Program) -> std::collections::HashSet<VarId> {
    p.rot_acc_chains().iter().filter(|c| c.2.len() >= 2).flat_map(|c| p.ops[c.0 .0..c.0 .1].iter().flat_map(|o| o.outs.clone())).collect()
}

/// Every add of a value and its own rotation, read nowhere else, as a one-step rotation sum; returns how many.
pub fn rot_sums(p: &mut Program) -> usize {
    let (u, prod, kept) = (uses(p), producers(p), summed(p));
    let mut gone: Vec<usize> = vec![];
    let mut sums: Vec<(usize, VarId, i64)> = vec![];
    for (i, a) in p.ops.iter().enumerate() {
        if !matches!(a.kind, Kind::Add) || !a.pre.is_empty() || a.ins.len() != 2 {
            continue;
        }
        for (x, r) in [(a.ins[0], a.ins[1]), (a.ins[1], a.ins[0])] {
            let Some(&ri) = prod.get(&r) else { continue };
            let rot = &p.ops[ri];
            if let Kind::Rotate(k) = rot.kind {
                if k != 0 && rot.pre.is_empty() && rot.ins == [x] && u.get(&r) == Some(&1) && !kept.contains(&r) {
                    gone.push(ri);
                    sums.push((i, x, k));
                    break;
                }
            }
        }
    }
    let n = sums.len();
    for (i, x, k) in sums {
        (p.ops[i].kind, p.ops[i].ins) = (Kind::RotateSum(vec![k]), vec![x]);
    }
    // the rotated values are never made: no pin of theirs to check (a rotation keeps its input's level and degree)
    let made: std::collections::HashSet<VarId> = gone.iter().flat_map(|&i| p.ops[i].outs.clone()).collect();
    let names = &p.names;
    p.pins.retain(|x, _| names.get(x).is_none_or(|v| !made.contains(v)));
    let mut i = 0;
    p.ops.retain(|_| {
        i += 1;
        !gone.contains(&(i - 1))
    });
    n
}

/// The products and copies read once, by a later add or sub, moved right before it; returns how many moved. Products
/// that already stand right before another product's add chain stay (bind fuses those chains as they are).
pub fn sink(p: &mut Program) -> usize {
    let (u, prod) = (uses(p), producers(p));
    let mut before: HashMap<usize, usize> = HashMap::new();
    for (i, a) in p.ops.iter().enumerate() {
        if !matches!(a.kind, Kind::Add | Kind::Sub) || !a.pre.is_empty() || a.ins.len() != 2 || a.ins[0] == a.ins[1] {
            continue;
        }
        let light = |v: VarId| prod.get(&v).copied().filter(|&j| u.get(&v) == Some(&1) && p.ops[j].pre.is_empty() && matches!(p.ops[j].kind, Kind::MultPt(_) | Kind::AddConst(Scalar { value: 0.0, .. })));
        let (l, r) = (light(a.ins[0]), light(a.ins[1]));
        // of two, the later one (the other may head a chain it stands in)
        if let Some(j) = l.max(r).filter(|&j| j + 1 < i) {
            before.insert(i, j);
        }
    }
    let moved: std::collections::HashSet<usize> = before.values().copied().collect();
    let mut ops: Vec<Option<Op>> = std::mem::take(&mut p.ops).into_iter().map(Some).collect();
    for i in 0..ops.len() {
        if moved.contains(&i) {
            continue;
        }
        if let Some(&j) = before.get(&i) {
            p.ops.extend(ops[j].take());
        }
        p.ops.extend(ops[i].take());
    }
    before.len()
}
