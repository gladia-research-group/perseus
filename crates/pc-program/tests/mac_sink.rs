//! PC_MAC_SINK (`compile::macs::sink`): a K/V push (one value times 8 masks, each product added onto its own state, two of
//! them onto each other first) with a rotation accumulation beside it. Every op stays, no value is read before it is
//! made, the products sit right in front of their adds (`Program::mult_pt_adds` finds them all), a product read twice,
//! one that is a block output and one a rotation's add reads stay where they were, and a second run moves nothing.
use pc_program::compile::macs;
use pc_program::program::{Kind, Op, Origin, Program, VarId};

fn op(kind: Kind, ins: &[VarId], out: VarId) -> Op {
    Op { kind, ins: ins.to_vec(), outs: vec![out], pre: vec![], origin: Origin::Node(out), inplace: false }
}

fn ordered(p: &Program, given: VarId) {
    let mut made: Vec<VarId> = (0..given).collect();
    for o in &p.ops {
        assert!(o.ins.iter().all(|v| made.contains(v)), "{o:?} reads a value not made yet");
        made.extend(&o.outs);
    }
}

#[test]
fn products_sit_in_front_of_their_adds() {
    // 0: the value, 1..=8: the states, 9: another value
    let mut ops: Vec<Op> = (0..8).map(|j| op(Kind::MultPt(j), &[0], 10 + j)).collect();
    ops.push(op(Kind::MultPt(8), &[9], 18)); // read twice
    ops.push(op(Kind::MultPt(9), &[9], 19)); // a block output
    ops.push(op(Kind::MultPt(10), &[9], 20)); // read by a rotation's add
    ops.push(op(Kind::Add, &[10, 11], 21)); // two products, then the state
    ops.push(op(Kind::Add, &[1, 21], 22));
    ops.extend((2..8).map(|j| op(Kind::Add, &[j as VarId, 10 + j as VarId], 21 + j as VarId)));
    ops.push(op(Kind::Rotate(4), &[9], 30));
    ops.push(op(Kind::Add, &[20, 30], 31));
    ops.push(op(Kind::Add, &[18, 19], 32));
    ops.push(op(Kind::Add, &[18, 32], 33));
    let mut outputs: Vec<VarId> = vec![19, 22, 31, 33];
    outputs.extend(23..29);
    let mut p = Program { ops, outputs, ..Default::default() };
    ordered(&p, 10);
    let key = |p: &Program| {
        let mut v: Vec<String> = p.ops.iter().map(|o| format!("{o:?}")).collect();
        v.sort();
        v
    };
    let before = key(&p);
    assert_eq!(macs::sink(&mut p), 8);
    assert_eq!(key(&p), before, "an op was lost or changed");
    ordered(&p, 10);
    let at = |v: VarId| p.ops.iter().position(|o| o.outs[0] == v).unwrap();
    assert_eq!((at(10), at(11)), (at(21) - 2, at(21) - 1));
    for j in 2..8 {
        assert_eq!(at(10 + j) + 1, at(21 + j), "product {j}");
    }
    assert_eq!(at(30) + 1, at(31), "the rotation's add moved away");
    assert_eq!(p.mult_pt_adds().len(), 7);
    let ops = format!("{:?}", p.ops);
    assert_eq!(macs::sink(&mut p), 0);
    assert_eq!(format!("{:?}", p.ops), ops);
}
