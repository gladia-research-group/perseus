//! PC_MAC_SINK: a plaintext product read once, by an add or sub further down, moves right in front of that reader. The
//! program computes the same values in another order (a product reads only its operand, which nothing overwrites before
//! the slots are assigned). Side by side the two bind as one pass that never writes the product (`UnitKind::MultPtAdd`,
//! `MultPtAddChain`), and a fan of products of one value (a K/V push: 64 masked copies, then 64 adds) holds one product
//! at a time instead of all of them.
use crate::program::{Kind, Op, Program, VarId};
use std::collections::HashMap;

/// `PC_MAC_SINK=1` / `on` (default off).
pub fn on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::switch::on("PC_MAC_SINK", false))
}

/// Move the products in place; returns how many moved.
pub fn sink(p: &mut Program) -> usize {
    let mut uses: HashMap<VarId, usize> = HashMap::new();
    let mut prod: HashMap<VarId, usize> = HashMap::new();
    for (i, op) in p.ops.iter().enumerate() {
        for v in op.all_ins() {
            *uses.entry(v).or_default() += 1;
        }
        for v in op.all_outs() {
            prod.insert(v, i);
        }
    }
    for &v in &p.outputs {
        *uses.entry(v).or_default() += 1;
    }
    // per reader: the products to put in front of it (operand A's first), those already there left alone
    let mut before: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut moved = vec![false; p.ops.len()];
    let mut n = 0;
    for (i, op) in p.ops.iter().enumerate() {
        if !matches!(op.kind, Kind::Add | Kind::Sub) || !op.pre.is_empty() || op.ins.len() != 2 || op.ins[0] == op.ins[1] {
            continue;
        }
        // a rotation's add stays right behind it (`Program::rot_acc_chains`)
        if op.ins.iter().any(|v| prod.get(v).is_some_and(|&j| matches!(p.ops[j].kind, Kind::Rotate(_) | Kind::Conjugate))) {
            continue;
        }
        let ms: Vec<usize> = op
            .ins
            .iter()
            .filter(|v| uses.get(v) == Some(&1))
            .filter_map(|v| prod.get(v).copied())
            .filter(|&j| j < i && matches!(p.ops[j].kind, Kind::MultPt(_)) && p.ops[j].pre.is_empty() && p.ops[j].ins.len() == 1 && p.ops[j].outs.len() == 1)
            .collect();
        // in place already: the last product right in front of the reader, another one in front of it
        let mut have: Vec<usize> = ms.clone();
        have.sort_unstable();
        if ms.is_empty() || have.iter().rev().enumerate().all(|(d, &j)| j + d + 1 == i) {
            continue;
        }
        for &j in &ms {
            moved[j] = true;
        }
        n += ms.len();
        before.insert(i, ms);
    }
    if n == 0 {
        return 0;
    }
    let mut ops: Vec<Option<Op>> = std::mem::take(&mut p.ops).into_iter().map(Some).collect();
    for i in 0..ops.len() {
        if moved[i] {
            continue;
        }
        for &j in before.get(&i).map_or(&[][..], |v| v) {
            p.ops.extend(ops[j].take());
        }
        p.ops.extend(ops[i].take());
    }
    n
}
