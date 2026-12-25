//! `batch::pull_ks` (PC_PULL_KS) on compiled programs (CPU only): the same operations on the same values (every op finds what
//! it reads in its slot), the refreshes and the streamed-weight sums in their old order, the rotation units unchanged. Prints
//! what it joined and the slots' bytes before and after. Programs: the saved ones of LANE_PROGRAMS=<file>[,<file>], else the
//! shipped GPT-2 plan when it is on disk.
use pc_program::compile::{alloc, batch, compile_dir, CompileOpts};
use pc_program::program::{Kind, Program};
use std::collections::{HashMap, HashSet};
use std::path::Path;

fn programs() -> Vec<Program> {
    let mut out: Vec<Program> = std::env::var("LANE_PROGRAMS").unwrap_or_default().split(',').filter(|s| !s.is_empty()).map(|f| Program::load(f).expect("a saved program")).collect();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let (pd, gd) = (root.join("bootstrap_placements/gpt2_decode"), root.join("graphs/gpt2_decode"));
    if out.is_empty() && pd.join("block_0_placement.json").is_file() && gd.join("block_0/graph.json").is_file() {
        let dc = compile_dir(&pd, &gd, &CompileOpts { keep_going: true, ..Default::default() }).expect("plan dir");
        out.extend(dc.programs.into_iter().filter_map(|(_, r)| r.ok()));
    }
    out
}

fn bare(mut p: Program) -> Program {
    p.vars.iter_mut().for_each(|v| v.slot = None);
    p.ops.iter_mut().for_each(|o| o.inplace = false);
    p
}

/// Whether `q` computes `p`'s values: the same member operations on the same vars once each, and, issued in `q`'s order on
/// `q`'s slots, every op finds its operands in their slots, writes slots of its own, and leaves the block's outputs there.
fn same_values(p: &Program, q: &Program) -> Result<(), String> {
    let list = |p: &Program| {
        let mut v: Vec<String> = p.ops.iter().flat_map(|o| o.members()).map(|m| format!("{:?}|{:?}|{:?}|{:?}", m.kind, m.ins, m.outs, m.pre)).collect();
        v.sort();
        v
    };
    if list(p) != list(q) || p.inputs != q.inputs || p.outputs != q.outputs {
        return Err("not the same operations".into());
    }
    let slot = |v: u32| q.vars[v as usize].slot.ok_or(format!("var {v} has no slot"));
    let mut holds: HashMap<u32, u32> = q.inputs.iter().map(|&v| Ok((slot(v)?, v))).collect::<Result<_, String>>()?;
    for (i, op) in q.ops.iter().enumerate() {
        let outs = op.all_outs().into_iter().map(slot).collect::<Result<Vec<_>, _>>()?;
        for v in op.all_ins() {
            let s = slot(v)?;
            if holds.get(&s) != Some(&v) || (outs.contains(&s) && !op.inplace) {
                return Err(format!("{} op {i}: operand {v} in slot {s} (holds {:?}, written {})", q.block, holds.get(&s), outs.contains(&s)));
            }
        }
        if outs.iter().collect::<HashSet<_>>().len() != outs.len() {
            return Err(format!("{} op {i}: two outputs in one slot", q.block));
        }
        holds.extend(outs.into_iter().zip(op.all_outs()));
    }
    q.outputs.iter().try_for_each(|&v| if holds.get(&slot(v)?) == Some(&v) { Ok(()) } else { Err(format!("output {v} lost")) })
}

/// The outputs of the refreshes and of the streamed-weight sums, in program order.
fn fixed(p: &Program) -> [Vec<u32>; 2] {
    let f = |c: fn(&Kind) -> bool| p.ops.iter().flat_map(|o| o.members()).filter(|m| c(&m.kind)).flat_map(|m| m.outs.clone()).collect();
    [f(|k| matches!(k, Kind::Bootstrap(_) | Kind::Finish { .. })), f(|k| matches!(k, Kind::CoeffSum { .. }))]
}

#[test]
fn same_values_same_refresh_order() {
    let (mut n0, mut n1, mut peak) = (0usize, 0usize, [0u64; 2]);
    for p0 in programs() {
        let p0 = bare(p0);
        let (n_q, limb) = (51, 4 * 65536);
        let mut a = p0.clone();
        alloc::alloc(&mut a, n_q, limb);
        let mut p = p0.clone();
        let joined = batch::pull_ks(&mut p, 8);
        alloc::alloc(&mut p, n_q, limb);
        same_values(&p0, &p).unwrap();
        same_values(&p0, &a).unwrap();
        assert_eq!(fixed(&p0), fixed(&p), "{}: refreshes or sums moved", p.block);
        let acc = |p: &Program| {
            let mut v: Vec<_> = p.rot_acc_chains().into_iter().map(|c| (c.1, c.2)).collect();
            v.sort();
            v
        };
        assert_eq!(acc(&p), acc(&a), "{}: other accumulations", p.block);
        let grids = |p: &Program| p.rotation_grids().iter().map(|g| g.steps.len()).sum::<usize>();
        assert_eq!(grids(&p), grids(&a), "{}: other rotation grids", p.block);
        println!("{}: {joined} joined, {} -> {} launches, slots {:.3} -> {:.3} GB, live {:.3} -> {:.3} GB", p.block, p0.ops.len(), p.ops.len(), a.mem.bytes as f64 / 1e9, p.mem.bytes as f64 / 1e9, a.mem.live_peak as f64 / 1e9, p.mem.live_peak as f64 / 1e9);
        n0 += joined;
        n1 += p0.ops.len() - p.ops.len();
        peak = [peak[0].max(a.mem.bytes), peak[1].max(p.mem.bytes)];
    }
    println!("total: {n0} key switches joined, {n1} launches fewer, largest block {:.3} -> {:.3} GB", peak[0] as f64 / 1e9, peak[1] as f64 / 1e9);
}

#[test]
fn a_wrong_order_and_a_wrong_slot_are_caught() {
    for p0 in programs().into_iter().take(1) {
        let mut p = bare(p0.clone());
        batch::pull_ks(&mut p, 8);
        alloc::alloc(&mut p, 51, 4 * 65536);
        let mut bad = p.clone();
        let i = (0..bad.ops.len() - 1).find(|&i| bad.ops[i + 1].all_ins().iter().any(|v| bad.ops[i].all_outs().contains(v))).unwrap();
        bad.ops.swap(i, i + 1);
        assert!(same_values(&bare(p0.clone()), &bad).is_err());
        let i = p.ops.iter().position(|o| o.members().len() > 1).unwrap();
        let o = p.ops[i].all_outs();
        p.vars[o[1] as usize].slot = p.vars[o[0] as usize].slot;
        assert!(same_values(&bare(p0), &p).is_err());
    }
}
