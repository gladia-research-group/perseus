//! PC_DROP_CLONES (`compile::clones::drop`): a copy `x + 0` and a copy of that copy go, their readers and names (inside a
//! batch too) take the original; a sum with a constant, a copy at another level, one with a prelude and one the block
//! hands out stay, and a second run drops nothing.
use pc_program::compile::clones;
use pc_program::program::{Kind, Op, Origin, Program, Scalar, Var, VarId};
use pc_shadow::{CtMeta, Operand, Prelude};

fn op(kind: Kind, ins: &[VarId], out: VarId) -> Op {
    Op { kind, ins: ins.to_vec(), outs: vec![out], pre: vec![], origin: Origin::Node(out), inplace: false }
}
fn plus(c: f64) -> Kind {
    Kind::AddConst(Scalar { value: c, exact: true })
}

#[test]
fn copies_go() {
    let mut ops = vec![op(plus(0.0), &[0], 2), op(plus(0.0), &[2], 3), op(plus(1.0), &[3], 4), op(plus(0.0), &[1], 5), op(plus(0.0), &[1], 6), op(plus(0.0), &[1], 7)];
    ops[4].pre.push(Prelude::Rescale(Operand::A));
    ops.push(op(Kind::Add, &[3, 5], 8));
    ops.push(Op { ins: vec![], outs: vec![], ..op(Kind::Batched(vec![op(Kind::Square, &[2], 9), op(Kind::Square, &[6], 10)]), &[], 0) });
    let mut vars: Vec<Var> = (0..11).map(|v| Var { name: format!("v{v}"), meta: CtMeta::new(30, 1), slot: None }).collect();
    vars[5].meta.level += 2;
    let mut p = Program { ops, vars, outputs: vec![7, 8, 9, 10], names: (0..11).map(|v| (format!("v{v}"), v)).collect(), ..Default::default() };
    assert_eq!(clones::drop(&mut p), 2);
    let left: Vec<(Vec<VarId>, Vec<VarId>)> = p.ops.iter().map(|o| (o.all_ins(), o.all_outs())).collect();
    assert_eq!(left, vec![(vec![0], vec![4]), (vec![1], vec![5]), (vec![1], vec![6]), (vec![1], vec![7]), (vec![0, 5], vec![8]), (vec![0, 6], vec![9, 10])]);
    assert_eq!((p.names["v2"], p.names["v3"], p.names["v4"], p.names["v5"]), (0, 0, 4, 5));
    assert_eq!(clones::drop(&mut p), 0);
}
