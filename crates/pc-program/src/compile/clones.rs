//! PC_DROP_CLONES: the model code copies a ciphertext as `x + 0` (its in-place sums must not touch the original); in a
//! program every value is written once, so the copy is the original. Each `AddConst(0)` that changes neither level,
//! degree nor scale goes, and its readers read its operand. Same words: the kernel adds zero to every residue.
use crate::program::{Kind, Program, VarId};

/// `PC_DROP_CLONES=1` / `on` (default off).
pub fn on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::switch::on("PC_DROP_CLONES", false))
}

/// Drop the copies in place; returns how many went. One the block hands out stays (an output has its own register).
pub fn drop(p: &mut Program) -> usize {
    let mut to: Vec<VarId> = (0..p.vars.len() as VarId).collect();
    let mut gone = vec![false; p.ops.len()];
    for (i, op) in p.ops.iter_mut().enumerate() {
        if let Kind::Batched(ms) = &mut op.kind {
            for v in ms.iter_mut().flat_map(|m| m.ins.iter_mut()) {
                *v = to[*v as usize];
            }
        }
        for v in &mut op.ins {
            *v = to[*v as usize];
        }
        let Kind::AddConst(c) = op.kind else { continue };
        let (&[a], &[o]) = (&op.ins[..], &op.outs[..]) else { continue };
        let (ma, mo) = (&p.vars[a as usize].meta, &p.vars[o as usize].meta);
        if c.value == 0.0 && op.pre.is_empty() && !p.outputs.contains(&o) && ma.level == mo.level && ma.deg == mo.deg && ma.nf.to_bits() == mo.nf.to_bits() {
            to[o as usize] = a;
            gone[i] = true;
        }
    }
    let n = gone.iter().filter(|&&g| g).count();
    if n > 0 {
        let mut it = gone.iter();
        p.ops.retain(|_| !it.next().expect("one flag per op"));
        for v in p.names.values_mut() {
            *v = to[*v as usize];
        }
    }
    n
}
