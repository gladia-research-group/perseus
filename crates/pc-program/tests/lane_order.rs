//! `compile::lanes` (PC_LANE_ORDER) on compiled programs (CPU only): the new order holds the same ops, every op finds the
//! values it reads in their slots, the slots stay within the limit, the rotation units are the program order's. Programs:
//! the saved ones of LANE_PROGRAMS=<file>[,<file>] (`Program::save`), without it the shipped GPT-2 plan when on disk;
//! LANE_OUT=<dir> writes both orders for `tools/check_sched.py --order`.
use pc_program::compile::{compile_dir, lanes, CompileOpts};
use pc_program::program::Program;
use std::path::Path;

fn programs() -> Vec<Program> {
    let mut out: Vec<Program> = std::env::var("LANE_PROGRAMS").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(|f| Program::load(f).expect("a saved program")).collect();
    if !out.is_empty() {
        return out;
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (pd, gd) = (root.join("bootstrap_placements/gpt2_decode"), root.join("graphs/gpt2_decode"));
    if pd.join("block_0_placement.json").is_file() && gd.join("block_0/graph.json").is_file() {
        let dc = compile_dir(&pd, &gd, &CompileOpts { keep_going: true, ..Default::default() }).expect("plan dir");
        out.extend(dc.programs.into_iter().filter_map(|(_, r)| r.ok()));
    }
    out
}

/// `p` as it was before its slots were assigned.
fn bare(mut p: Program) -> Program {
    p.vars.iter_mut().for_each(|v| v.slot = None);
    p.ops.iter_mut().for_each(|o| o.inplace = false);
    p
}

#[test]
fn same_values_in_bounded_slots() {
    for p0 in programs() {
        let p0 = bare(p0);
        for extra in [0, 8, 16, 32, 64] {
            let mut p = p0.clone();
            let r = lanes::schedule(&mut p, 51, 4 * 65536, extra);
            println!("{} +{extra}: {r:?}", p.block);
            lanes::verify(&p0, &p).unwrap();
            assert!(p.mem.slot_bytes.len() <= r.slots0 + extra);
            assert!(!r.kept || r.units_same, "{}: other rotation units", p.block);
            if let (Ok(d), true) = (std::env::var("LANE_OUT"), r.kept) {
                lanes::dump(&format!("{d}/{extra}"), &p.block, &p0, &p, 51);
            }
        }
    }
}

#[test]
fn verify_catches_a_wrong_slot_and_a_wrong_order() {
    for p0 in programs().into_iter().take(1) {
        let p0 = bare(p0);
        let mut p = p0.clone();
        lanes::schedule(&mut p, 51, 4 * 65536, 16);
        let mut bad = p.clone();
        let i = (0..bad.ops.len() - 1).find(|&i| bad.ops[i + 1].all_ins().iter().any(|v| bad.ops[i].all_outs().contains(v))).unwrap();
        bad.ops.swap(i, i + 1);
        assert!(lanes::verify(&p0, &bad).is_err());
        let mut bad = p.clone();
        let (a, b) = (bad.outputs[0] as usize, *bad.ops.last().unwrap().all_outs().first().unwrap() as usize);
        if a != b {
            bad.vars[b].slot = bad.vars[a].slot;
            assert!(lanes::verify(&p0, &bad).is_err());
        }
        let mut bad = p;
        bad.ops.pop();
        assert!(lanes::verify(&p0, &bad).is_err());
    }
}
