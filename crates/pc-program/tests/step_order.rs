//! `compile::weave` (PC_INTERLEAVE=list:<n>) on compiled programs (CPU only): the order for n devices holds the same ops
//! and every op finds the values it reads in their slots. Programs: the saved ones of LANE_PROGRAMS=<file>[,<file>]
//! (`Program::save`), without it the shipped GPT-2 plan when on disk.
use pc_program::compile::{alloc, compile_dir, lanes, weave, CompileOpts};
use pc_program::program::Program;
use std::path::Path;

fn programs() -> Vec<Program> {
    let mut out: Vec<Program> = std::env::var("LANE_PROGRAMS").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(|f| Program::load(f).expect("a saved program")).collect();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (pd, gd) = (root.join("bootstrap_placements/gpt2_decode"), root.join("graphs/gpt2_decode"));
    if out.is_empty() && pd.join("block_0_placement.json").is_file() && gd.join("block_0/graph.json").is_file() {
        let dc = compile_dir(&pd, &gd, &CompileOpts { keep_going: true, ..Default::default() }).expect("plan dir");
        out.extend(dc.programs.into_iter().filter_map(|(_, r)| r.ok()));
    }
    // as they were before their slots were assigned
    for p in &mut out {
        p.vars.iter_mut().for_each(|v| v.slot = None);
        p.ops.iter_mut().for_each(|o| o.inplace = false);
    }
    out
}

#[test]
fn the_same_values_in_another_order() {
    for p0 in programs() {
        for d in [2, 4, 8] {
            let mut p = p0.clone();
            weave::list(&mut p, d);
            assert_eq!(p.ops.len(), p0.ops.len());
            alloc::alloc(&mut p, 51, 4 * 65536);
            lanes::verify(&p0, &p).unwrap();
            // PC_INTERLEAVE_LIVE (120) bounds what the other order keeps alive beyond the program order's values
            let mut own = p0.clone();
            alloc::alloc(&mut own, 51, 4 * 65536);
            let (a, b) = (p.mem.slot_bytes.len(), own.mem.slot_bytes.len());
            assert!(a <= b + 150, "{}: {a} slots for {d} devices, {b} in program order", p.block);
        }
    }
}
