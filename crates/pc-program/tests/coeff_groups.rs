//! Streamed-weight sums over one set of terms batched together (`batch::coeff_groups`, PC_COEFF_MANY or PC_COEFF_GROUP), on the Llama decode
//! plan (CPU only; skipped unless its graphs are in graphs/ or under $PC_TEST_GRAPHS): the same member ops, every op after
//! its inputs' producers, groups of one term list only, every sum grouped. Prints the live peak with and without groups: a
//! second process runs each (the group size is read once).
use pc_program::compile::{compile_dir, CompileOpts};
use pc_program::program::{Kind, Program, VarId};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const PLAN: &str = "llama31_8b_decode_ctx512_w512";

fn members(p: &Program) -> BTreeMap<String, usize> {
    let mut m = BTreeMap::new();
    for x in p.ops.iter().flat_map(|o| o.members()) {
        *m.entry(format!("{:?}|{:?}|{:?}", x.kind, x.ins, x.outs)).or_default() += 1;
    }
    m
}

#[test]
fn sums_over_one_term_list_group() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let gd = std::env::var("PC_TEST_GRAPHS").map_or(root.join("graphs"), PathBuf::from).join(PLAN);
    if !gd.join("block_0/graph.json").is_file() {
        println!("SKIP: no {}", gd.display());
        return;
    }
    let dc = compile_dir(&root.join("bootstrap_placements").join(PLAN), &gd, &CompileOpts { keep_going: true, ..Default::default() }).expect("plan dir");
    let k = pc_shadow::coeff_group();
    let (mut sums, mut launches, mut live, mut slab, mut sizes) = (0, 0, 0u64, 0u64, BTreeMap::new());
    for (label, p) in dc.programs.iter().filter_map(|(l, r)| r.as_ref().ok().map(|p| (l, p))) {
        assert!(p.check.errors.is_empty(), "{label}: {:?}", p.check.errors.first());
        let mut made: BTreeSet<VarId> = p.inputs.iter().copied().collect();
        let slot = |v: VarId| p.vars[v as usize].slot;
        for op in &p.ops {
            for v in op.all_ins() {
                assert!(made.contains(&v), "{label}: var {v} read before it is produced");
            }
            made.extend(op.all_outs());
            let m = op.members();
            if !m.iter().any(|x| matches!(x.kind, Kind::CoeffSum { .. })) {
                continue;
            }
            assert!(m.len() <= k.max(1) && m.iter().all(|x| matches!(x.kind, Kind::CoeffSum { .. }) && x.ins == m[0].ins), "{label}: a group over two term lists");
            // what the replay's group unit needs: outputs in slots of their own, none a term's
            let outs: Vec<_> = op.all_outs().into_iter().map(slot).collect();
            let ins: BTreeSet<_> = m[0].ins.iter().map(|&v| slot(v)).collect();
            assert!(outs.iter().all(|s| s.is_some() && !ins.contains(s)) && outs.iter().collect::<BTreeSet<_>>().len() == outs.len(), "{label}: a group's output slots");
            sums += m.len();
            launches += 1;
            *sizes.entry(m.len()).or_insert(0) += 1;
        }
        live = live.max(p.mem.live_peak);
        slab = slab.max(p.mem.slot_bytes.iter().sum());
    }
    println!("[coeff_groups] up to {k} together: {} programs, {sums} sums in {launches} groups {sizes:?}; largest live peak {:.2} GB, slots {:.2} GB", dc.programs.len(), live as f64 / 1e9, slab as f64 / 1e9);
    if k <= 1 {
        // the same ops whatever the grouping, on the programs of this process
        for (label, p) in dc.programs.iter().filter_map(|(l, r)| r.as_ref().ok().map(|p| (l, p))) {
            let mut q = p.clone();
            pc_program::compile::batch::coeff_groups(&mut q, 8);
            assert_eq!(members(p), members(&q), "{label}: grouping changes the ops");
        }
    }
}
