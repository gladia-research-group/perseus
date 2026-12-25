//! PC_RS_GROUP (`compile::rsgroup::group`): the rescales three squares owe their adds run as one batch, the later squares
//! brought forward; the adds read the batch's outputs with no rescale left on them; a lone rescale stays its reader's prelude;
//! one behind a rotation is not brought forward; the order still computes every value before its use.
use pc_core::params::{Chain, ChainSpec};
use pc_shadow::group::GroupBy;
use pc_program::compile::{check::rule, rsgroup};
use pc_program::program::{Kind, Op, Origin, Program, Var, VarId};
use pc_shadow::{BtsConfig, ChainShape, CtMeta, Prelude, Quirks, Shadow, ShadowConfig};

fn shadow() -> Shadow {
    let real = Chain::generate(&ChainSpec::preset("n32").unwrap()).unwrap();
    Shadow::new(ShadowConfig { chain: ChainShape { unit: 2, ..ChainShape::of(&real) }, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, None)
}

struct B {
    p: Program,
    sh: Shadow,
}
impl B {
    fn var(&mut self, m: CtMeta) -> VarId {
        let v = self.p.vars.len() as VarId;
        self.p.vars.push(Var { name: format!("v{v}"), meta: m, slot: None });
        v
    }
    fn op(&mut self, kind: Kind, ins: &[VarId]) -> VarId {
        let ms: Vec<CtMeta> = ins.iter().map(|&v| self.p.vars[v as usize].meta).collect();
        let (pre, outs) = rule(&self.sh, &kind, &ms, &[], &[]).unwrap();
        let v = self.var(outs[0]);
        self.p.ops.push(Op { kind, ins: ins.to_vec(), outs: vec![v], pre, origin: Origin::Node(v), inplace: false });
        v
    }
}

fn resc(o: &Op) -> usize {
    o.pre.iter().filter(|x| matches!(x, Prelude::Rescale(_))).count()
}

#[test]
fn siblings_share_a_batch() {
    let mut b = B { p: Program::default(), sh: shadow() };
    let (x, y) = (b.var(CtMeta::new(20, 1)), b.var(CtMeta::new(22, 1)));
    let start = b.op(Kind::Rotate(3), &[x]);
    let mut outs = vec![];
    for _ in 0..3 {
        let s = b.op(Kind::Square, &[start]);
        outs.push(b.op(Kind::Add, &[s, y]));
    }
    // behind a rotation of its own: stays where it is, alone
    let r = b.op(Kind::Rotate(5), &[x]);
    let s = b.op(Kind::Square, &[r]);
    outs.push(b.op(Kind::Add, &[s, y]));
    b.p.outputs = outs.clone();
    let before = b.p.clone();
    assert_eq!(before.ops.iter().map(resc).sum::<usize>(), 4, "the adds owe a rescale each");
    assert_eq!(rsgroup::group(&mut b.p, &b.sh, b.sh.cfg.chain, GroupBy::count(4)), (3, 1));
    let batch: Vec<&Op> = b.p.ops.iter().filter(|o| matches!(o.kind, Kind::Batched(_))).collect();
    assert_eq!(batch.len(), 1);
    assert!(batch[0].members().iter().all(|m| m.kind == Kind::Rescale && m.outs.len() == 1));
    assert_eq!(b.p.ops.len(), before.ops.len() + 1);
    assert_eq!(b.p.ops.iter().filter(|o| !matches!(o.kind, Kind::Batched(_))).map(resc).sum::<usize>(), 1, "the lone one stays a prelude");
    // every value before its use, every op's recipe the rule's
    let mut made: std::collections::HashSet<VarId> = [x, y].into();
    for o in &b.p.ops {
        for m in o.members() {
            assert!(m.ins.iter().all(|v| made.contains(v)), "{m:?} before its operand");
            let ms: Vec<CtMeta> = m.ins.iter().map(|&v| b.p.vars[v as usize].meta).collect();
            let (pre, o2) = rule(&b.sh, &m.kind, &ms, &[], &[]).unwrap();
            assert_eq!(pre, m.pre);
            assert_eq!(o2[0].level, b.p.vars[m.outs[0] as usize].meta.level);
        }
        made.extend(o.all_outs());
    }
    assert!(outs.iter().all(|v| made.contains(v)));
}

/// Adds of two pending products a level apart: what each add does to its upper operand, scalar included, in one batch.
#[test]
fn adds_of_pending_products() {
    let mut b = B { p: Program::default(), sh: shadow() };
    let (x, y) = (b.var(CtMeta::new(22, 1)), b.var(CtMeta::new(20, 1)));
    let outs: Vec<VarId> = (0..3)
        .map(|_| {
            let t = b.op(Kind::Square, &[y]);
            // (in the add's fused run: the batch reads x, not it)
            let s = b.op(Kind::Negate, &[x]);
            b.op(Kind::Add, &[t, s])
        })
        .collect();
    b.p.outputs = outs.clone();
    assert_eq!(rsgroup::group(&mut b.p, &b.sh, b.sh.cfg.chain, GroupBy::count(4)), (3, 1));
    let batch = b.p.ops.iter().find(|o| matches!(o.kind, Kind::Batched(_))).unwrap();
    assert!(batch.members().iter().all(|m| matches!(m.kind, Kind::LevelLike(1)) && m.ins[1] == x));
    let mut made: std::collections::HashSet<VarId> = [x, y].into();
    for o in &b.p.ops {
        for m in o.members() {
            assert!(m.ins.iter().all(|v| made.contains(v)), "{m:?} before its operand");
            let ms: Vec<CtMeta> = m.ins.iter().map(|&v| b.p.vars[v as usize].meta).collect();
            assert_eq!(rule(&b.sh, &m.kind, &ms, &[], &[]).unwrap().0, m.pre);
            assert!(m.kind != Kind::Add || m.pre.is_empty());
        }
        made.extend(o.all_outs());
    }
    assert!(outs.iter().all(|v| made.contains(v)));
}

/// The rows of a launch bound the batch: three rescales where two fit make one of two, and none where two do not.
#[test]
fn rows_bound_a_batch() {
    let sh = shadow();
    let kept = 2 * (pc_shadow::meta::top_limb(sh.cfg.chain, 22).unwrap() as usize + 1);
    for (rows, want) in [(3 * kept, (3, 1)), (2 * kept, (2, 1)), (2 * kept - 1, (0, 0))] {
        let mut b = B { p: Program::default(), sh: shadow() };
        let (x, y) = (b.var(CtMeta::new(20, 1)), b.var(CtMeta::new(22, 1)));
        let start = b.op(Kind::Rotate(3), &[x]);
        for _ in 0..3 {
            let s = b.op(Kind::Square, &[start]);
            let o = b.op(Kind::Add, &[s, y]);
            b.p.outputs.push(o);
        }
        let n = b.p.ops.len();
        assert_eq!(rsgroup::group(&mut b.p, &b.sh, b.sh.cfg.chain, GroupBy { k: 4, rows }), want, "{rows} rows");
        assert_eq!(b.p.ops.len(), n + want.1);
    }
}

/// A chain with single-prime levels: the rows are its own, not those of the virtual grid the rules run on.
#[test]
fn rows_of_the_real_chain() {
    let real = ChainShape::of(&Chain::generate(&ChainSpec::preset("n32sph").unwrap()).unwrap());
    let sh = Shadow::new(ShadowConfig { chain: real, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, None);
    let kept = |c: ChainShape| 2 * (pc_shadow::meta::top_limb(c, 38).unwrap() as usize + 1);
    assert!(kept(real) == 28 && kept(sh.cfg.chain) > 28);
    for (rows, want) in [(4 * 28, (4, 1)), (4 * 28 - 1, (3, 1))] {
        let mut b = B { p: Program::default(), sh: sh.clone() };
        let (x, y) = (b.var(CtMeta::new(36, 1)), b.var(CtMeta::new(38, 1)));
        let start = b.op(Kind::Rotate(3), &[x]);
        for _ in 0..4 {
            let s = b.op(Kind::Square, &[start]);
            let o = b.op(Kind::Add, &[s, y]);
            b.p.outputs.push(o);
        }
        assert_eq!(rsgroup::group(&mut b.p, &b.sh, real, GroupBy { k: 4, rows }), want);
    }
}

#[test]
fn off_by_default() {
    if std::env::var_os("PC_RS_GROUP").is_none() {
        assert_eq!(rsgroup::size(), 0);
    }
}
