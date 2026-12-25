//! `PC_MULT_CHUNK`: the chunks a product batch above `GRID_INPUTS` launches in.
use pc_program::compile::{batch::Schedule, compile_dir, CompileOpts};
use pc_program::program::{batch_chunks, Kind, GRID_INPUTS};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

/// Every member once, in order, at most `GRID_INPUTS` a launch; whole up to `GRID_INPUTS`, nothing above it unsplit.
#[test]
fn chunks_cover_the_batch() {
    for n in 1..=64 {
        let c = batch_chunks(n, true);
        assert_eq!(c.iter().flat_map(|&(a, b)| a..b).collect::<Vec<_>>(), (0..n).collect::<Vec<_>>());
        assert!(c.iter().all(|&(a, b)| b > a && b - a <= GRID_INPUTS), "{n}: {c:?}");
        assert_eq!(c.len(), n.div_ceil(GRID_INPUTS));
        assert_eq!(batch_chunks(n, false), if n <= GRID_INPUTS { vec![(0, n)] } else { vec![] });
    }
    assert!(batch_chunks(0, true).is_empty());
}

/// PC_TEST_GRAPHS (a dir of block_<b>/graph.json) + PC_TEST_PLAN: the product batches above `GRID_INPUTS` of a compiled
/// program (unset: skipped). Members share one kind and operand levels / degrees and none reads another's output nor
/// lands on an operand's or another output's slot, so chunks and single steps compute the same values.
#[test]
fn oversized_batches_are_independent() {
    let (Ok(g), Ok(plan)) = (std::env::var("PC_TEST_GRAPHS"), std::env::var("PC_TEST_PLAN")) else {
        eprintln!("PC_TEST_GRAPHS / PC_TEST_PLAN unset: skipped");
        return;
    };
    let opts = CompileOpts { keep_going: true, schedule: Schedule::Siblings, ..Default::default() };
    let d = compile_dir(Path::new(&plan), Path::new(&g), &opts).unwrap();
    let (mut sizes, mut ops, mut clash) = (BTreeMap::<(String, usize), usize>::new(), [0usize; 3], 0);
    for (label, p) in d.programs {
        let p = p.unwrap_or_else(|e| panic!("{label}: {e}"));
        for o in &p.ops {
            let m = o.members();
            if !matches!(m[0].kind, Kind::Mult | Kind::Square | Kind::MultRescale { .. }) {
                continue;
            }
            *sizes.entry((m[0].kind.name().to_string(), m.len())).or_default() += 1;
            ops[0] += m.len();
            ops[1] += if m.len() > GRID_INPUTS { m.len() } else { 1 };
            ops[2] += batch_chunks(m.len(), true).len();
            if m.len() <= GRID_INPUTS {
                continue;
            }
            let outs: HashSet<u32> = m.iter().flat_map(|x| x.outs.iter().copied()).collect();
            let meta = |x: &pc_program::program::Op| x.ins.iter().map(|&v| (p.vars[v as usize].meta.level, p.vars[v as usize].meta.deg)).collect::<Vec<_>>();
            for x in m {
                assert_eq!(x.kind.name(), m[0].kind.name());
                assert!(x.ins.iter().all(|v| !outs.contains(v)), "{label}: a member reads another's output");
                assert_eq!(meta(x), meta(&m[0]), "{label}: operand levels / degrees differ");
            }
            for (a, b) in batch_chunks(m.len(), true) {
                let slot = |v: &u32| p.vars[*v as usize].slot;
                let ins: HashSet<_> = m[a..b].iter().flat_map(|x| x.ins.iter().map(slot)).collect();
                let mut seen = HashSet::new();
                clash += m[a..b].iter().flat_map(|x| x.outs.iter().map(slot)).any(|s| ins.contains(&s) || !seen.insert(s)) as usize;
            }
        }
    }
    println!("batches by (kind, members): {sizes:?}");
    println!("products {}: launches {} now, {} chunked; chunks left as single steps by a slot clash: {clash}", ops[0], ops[1], ops[2]);
}
