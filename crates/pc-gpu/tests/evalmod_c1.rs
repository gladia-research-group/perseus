//! PC_EM_C1 (pc-shadow `evalmod::c1`) through the device's own EvalMod programs (`EvalModPlan::program`: fused, rewritten,
//! the tail merged, products grouped as the B200 decode runs them), host only: the w14 series on the SparseB inputs at every
//! raise drop and the decode's dense routes with `em_low` w14@3,4,5 on the 47:2 main series. Counts, landings, and the
//! scalar replay of the device program against the exact function.
//! `cargo test --release -p pc-gpu --test evalmod_c1 -- --nocapture`
use pc_core::bts_setup::{SPARSE_B_DA_ITS, SPARSE_B_K16_W14};
use pc_core::params::{Chain, ChainSpec};
use pc_core::scale::ScaleTables;
use pc_gpu::bts::dense::DensePlan;
use pc_gpu::bts::evalmod::{assign_buffers, EvalModPlan};
use pc_gpu::bts::sparse_b::{SparseBCfg, SparseBPrecomp};
use pc_gpu::bts::{BtsSetup, EmLow};
use pc_shadow::evalmod::{noise, op_cost, sim, EmOp, PsPlan};
use pc_shadow::fides::FMeta;

fn set(k: &str, v: &str) {
    // SAFETY: the only test of this binary, single-threaded where it sets the switches
    unsafe { std::env::set_var(k, v) }
}

fn chebval(x: f64, c: &[f64]) -> f64 {
    let (mut b1, mut b2) = (0.0, 0.0);
    for &ck in c.iter().skip(1).rev() {
        let b0 = 2.0 * x * b1 - b2 + ck;
        b2 = b1;
        b1 = b0;
    }
    x * b1 - b2 + c[0] / 2.0
}

fn exact_w14(x: f64) -> f64 {
    let da = SPARSE_B_DA_ITS as i32;
    let mut y = chebval(x, &SPARSE_B_K16_W14);
    for j in 1..=da {
        y = 2.0 * y * y - 1.0 / (2.0 * std::f64::consts::PI).powf(2f64.powf((j - da) as f64));
    }
    y
}

/// (relinearizations, most pairs in one, rescales, other ops).
fn counts(ops: &[EmOp]) -> (usize, usize, usize, usize) {
    let mut c = (0, 1, 0, 0);
    for op in ops {
        match op {
            EmOp::Mult { .. } => c.0 += 1,
            EmOp::MultAcc { pairs, .. } => {
                c.0 += 1;
                c.1 = c.1.max(pairs.len());
            }
            EmOp::Rescale { .. } => c.2 += 1,
            _ => c.3 += 1,
        }
    }
    c
}

fn check_short(ops: &[EmOp], nl: i32) {
    let (h, pairs, rs, _) = counts(ops);
    let ws = ops.iter().filter(|op| matches!(op, EmOp::WSum { .. })).count();
    // Five angle squares, each preceded by a rescale. The last rescale is pending.
    assert_eq!((h - 5, pairs, rs - 5, ws), (5, 2, 6 + nl as usize, 7));
}

/// Max |device program - exact| over inputs where the ModRaise integer lives.
fn replay_err(st: &ScaleTables, input: FMeta, ops: &[EmOp], consts: &[Vec<u64>], out: FMeta) -> f64 {
    let mut e: f64 = 0.0;
    for i in -8..=8 {
        for d in [-1.0 / 32.0, 0.0, 1.0 / 53.0, 1.0 / 32.0] {
            let u = (i as f64 + d) / 16.0;
            let mut bufs = vec![sim::encode(u * input.nf, &st.q)];
            sim::run(st, ops, consts, &mut bufs);
            // the device program's output buffer is buffer 0 (`assign_buffers` keeps the input's)
            let got = sim::decode(st, &bufs[0], out.top, out.nl, out.nf);
            e = e.max((got - exact_w14(u)).abs());
        }
    }
    e
}

#[test]
fn device_programs_and_landings() {
    // the B200 decode's EvalMod passes (defaults.py llama_decode + _KERNELS_STORED)
    set("PC_EM_MERGE_TAIL", "1");
    set("PC_EM_GROUP", "3");
    set("PC_EM_EVEN", "0");
    let chain = Chain::generate(&ChainSpec::preset("n32sph").unwrap()).unwrap();
    let st = ScaleTables::precompute(&chain).unwrap();
    let d = chain.level_unit as i32;
    let w14 = PsPlan::from_coeffs(&SPARSE_B_K16_W14).unwrap();
    // Same cap and candidate tops as the n32sph session (pc-client LEVEL_RELIN_CAP).
    let levels: Vec<_> = (16..=46).step_by(2).filter_map(|t| pc_gpu::keys::level_relin_spec(&chain, t, 14))
        .map(|s| (s.top, s.digits.len())).collect();
    assert_eq!(levels, [(26, 2), (40, 3)]);
    // SparseB: the w14 series is the route's own (SparseB::tops: degree 2, cts0_t = 12)
    for drop in 0..=9 {
        let top = chain.q.len() as i32 - 1 - d * drop;
        let Ok(sf) = st.sf(top) else { continue };
        let em_in = FMeta { top, nl: 2, nf: sf * sf };
        let mut rows = vec![];
        for on in ["0", "1"] {
            set("PC_EM_C1", on);
            let (prog, out, bufs) = EvalModPlan::<u32>::program(&st, em_in, &w14, SPARSE_B_DA_ITS).unwrap();
            let (h, pairs, rs, other) = counts(&prog.ops);
            let (assigned, n) = assign_buffers(prog.ops.clone());
            assert_eq!(n, bufs);
            let err = replay_err(&st, em_in, &assigned, &prog.consts, out);
            if on == "1" {
                check_short(&assigned, em_in.nl);
            }
            println!("[c1 dev] sparse drop {drop} C1={on}: relins {h} (at most {pairs} pairs), rescales {rs}, other {other}, buffers {bufs}, cost (series + double angles) {:.0}; out top {} nl {}; replay max err {err:.3e}", op_cost(&prog.ops), out.top, out.nl);
            // at drops 7-9 the shipped program reaches the chain's last primes (its own error grows to ~3e-11)
            assert!(err < 1e-10, "drop {drop} C1={on}: {err}");
            rows.push((h, out, bufs));
        }
        assert_eq!(rows[1].0 + 1, rows[0].0, "one relinearization less");
        if drop <= 8 {
            assert_eq!(rows[1].1.top, rows[0].1.top + d, "one level higher");
        } else {
            // drop 9: the shipped program runs into the chain's last prime (top 13), C1 lands one prime above it
            assert!(rows[1].1.top > rows[0].1.top, "higher");
        }
    }
    // SparseB as it builds (`SparseBPrecomp::tops`, the plan's w14 at K = 16): C1 raises one level lower, same landing
    for drop in 1u32..=8 {
        let mut cfg = SparseBCfg::n32(256, drop);
        cfg.evalmod_k = pc_core::bts_setup::EVALMOD_K;
        cfg.em_coeffs = SPARSE_B_K16_W14.to_vec();
        let mut got = vec![];
        for on in ["0", "1"] {
            set("PC_EM_C1", on);
            let (cts_top, em_in, stc_top) = SparseBPrecomp::<u32>::tops(&chain, &st, &cfg).unwrap();
            let (prog, out, _) = EvalModPlan::<u32>::program(&st, em_in, &cfg.em_series().unwrap(), cfg.em_da).unwrap();
            println!("[c1 dev] SparseB raise drop {drop} C1={on}: CtS top {cts_top}, EvalMod in top {}, relins {}, cost {:.0}, out top {} nl {}, StC top {stc_top}", em_in.top, counts(&prog.ops).0, op_cost(&prog.ops), out.top, out.nl);
            got.push((cts_top, out, stc_top));
        }
        assert_eq!(got[0].0 + 1, 51 - 2 * drop as usize);
        if drop == 8 {
            assert_eq!((got[1].1.top, got[1].2), (14, 13), "single-prime rescale");
        }
        assert_eq!(got[1].0 + d as usize, got[0].0, "raise drop {drop}: one level lower");
        assert_eq!((got[1].1.top, got[1].1.nl, got[1].2), (got[0].1.top, got[0].1.nl, got[0].2), "raise drop {drop}: the landing");
        assert!((got[1].1.nf / got[0].1.nf - 1.0).abs() < 1e-12, "raise drop {drop}: the scale");
    }
    for drop in [26, u32::MAX] {
        let cfg = SparseBCfg { evalmod_k: 16.0, em_coeffs: SPARSE_B_K16_W14.to_vec(), ..SparseBCfg::n32(256, drop) };
        assert!(SparseBPrecomp::<u32>::tops(&chain, &st, &cfg).is_err());
    }
    // dense: 47:2 main, w14 on drops 3, 4, 5 (PC_BTS_EM_LOW of the decode), raised by the levels it is deeper by
    let plan = |em_low| {
        let setup = BtsSetup { evalmod_coeffs: pc_shadow::evalmod::sine_base(16.0, 2, 47), evalmod_da_its: 2, cts_alt_budget: 5, raise_drops: (0..=5).collect(), em_low, ..BtsSetup::n32_shipped() };
        DensePlan::new(&chain, &setup).unwrap()
    };
    set("PC_EM_C1", "0");
    let base = plan(EmLow::parse("w14@3,4,5"));
    set("PC_EM_C1", "1");
    let c1 = plan(EmLow::parse("w14@3,4,5"));
    for (a, b) in base.variants.iter().zip(&c1.variants) {
        assert_eq!((a.drop, a.low), (b.drop, b.low));
        assert_eq!((a.em_out.top, a.em_out.nl), (b.em_out.top, b.em_out.nl));
        assert!((a.em_out.nf / b.em_out.nf - 1.0).abs() < 1e-12);
        assert_eq!((a.out.top, a.out.nl), (b.out.top, b.out.nl), "drop {}: the landing", a.drop);
        assert!((b.out.nf / a.out.nf - 1.0).abs() < 1e-12, "drop {}: the scale", a.drop);
        let rel = |p: &DensePlan, v: &pc_gpu::bts::dense::VariantHost| {
            let (ps, da) = p.em_of(v);
            let (prog, out, _) = EvalModPlan::<u32>::program(&st, v.em_in, ps, da).unwrap();
            let ops = assign_buffers(prog.ops).0;
            assert_eq!(out, v.em_out);
            if v.low {
                if pc_shadow::evalmod::c1_on() {
                    check_short(&ops, v.em_in.nl);
                }
                assert!(replay_err(&st, v.em_in, &ops, &prog.consts, out) < 1e-10);
            }
            (counts(&ops).0, op_cost(&ops))
        };
        set("PC_EM_C1", "0");
        let (ha, ca) = rel(&base, a);
        set("PC_EM_C1", "1");
        let (hb, cb) = rel(&c1, b);
        let rows = |v: &pc_gpu::bts::dense::VariantHost| v.cts.iter().map(|h| h.top + 1).collect::<Vec<_>>();
        println!(
            "[c1 dev] dense drop {} low {}: raise top {} -> {}, CtS rows {:?} -> {:?}, EvalMod in top {} -> {}, relins {ha} -> {hb}, EvalMod cost {ca:.0} -> {cb:.0}, landing top {} nl {}",
            a.drop, a.low, a.raise_top, b.raise_top, rows(a), rows(b), a.em_in.top, b.em_in.top, a.out.top, a.out.nl
        );
        assert_eq!(a.low, a.drop >= 3);
        if a.low {
            let first = 51 - 2 * (a.drop as usize - 3);
            assert_eq!(rows(a), (0..5).map(|i| first - 2 * i).collect::<Vec<_>>());
            assert_eq!(rows(b), (1..=5).map(|i| first - 2 * i).collect::<Vec<_>>());
            assert_eq!(b.em_in.top + d, a.em_in.top);
            assert_eq!(b.raise_top + d as usize, a.raise_top, "drop {}: one level less raised", a.drop);
            assert_eq!(hb + 1, ha);
            assert!(cb < 0.85 * ca);
        } else {
            assert_eq!(b.raise_top, a.raise_top);
            assert_eq!(rows(b), rows(a));
        }
    }
    // Only the exact w14 table may shorten. In particular leave the compiler's frozen anchor alone.
    let mut even = SPARSE_B_K16_W14;
    for c in even.iter_mut().skip(1).step_by(2) {
        *c = 0.0;
    }
    let input = base.variants[0].em_in;
    for coeffs in [pc_core::bts_setup::evalmod_coeffs(), &even, &pc_shadow::evalmod::sine_base(16.0, 5, 14)] {
        let ps = PsPlan::from_coeffs(coeffs).unwrap();
        set("PC_EM_C1", "0");
        let off = EvalModPlan::<u32>::program(&st, input, &ps, 5).unwrap();
        set("PC_EM_C1", "1");
        assert_eq!(pc_shadow::evalmod::c1_levels_saved(&ps), 0);
        let on = EvalModPlan::<u32>::program(&st, input, &ps, 5).unwrap();
        assert_eq!(on.0.ops, off.0.ops);
        assert_eq!(on.0.consts, off.0.consts);
        assert_eq!(on.1, off.1);
    }
    drop(c1);
    drop(base);
    let main = plan(None);
    set("PC_EM_EVEN", "30");
    let low = plan(EmLow::parse("w14@2,3,4,5"));
    check_even(&chain, &st, &main, &low);
    set("PC_EM_C1", "0");
}

/// Compare the three main table choices at identical landings after liveness assignment.
fn check_even(chain: &Chain, st: &ScaleTables, plan: &DensePlan, low: &DensePlan) {
    // Per real component, as in FbsNoiseModel.
    let n = chain.n as f64;
    let p: f64 = chain.p.iter().map(|&x| x as f64).product();
    let digit = chain.digits.iter().map(|d| d.iter().map(|&i| chain.q[i] as f64).product::<f64>()).fold(0f64, f64::max);
    let rescale = n * (1.0 + 2.0 * n / 3.0) / 24.0;
    let relin = rescale + chain.digits.len() as f64 * (n * digit / p * pc_core::keys::DiscreteGaussian::SIGMA).powi(2) / 24.0;
    let fr = noise::Fresh { rescale, relin };
    let fresh = |prog: &pc_shadow::evalmod::EmProgram, input: FMeta, out: FMeta| {
        let pre = noise::prepare(st, &prog.ops, &prog.consts);
        let (mut peak, mut sum) = (0f64, 0f64);
        for i in -8..=8 {
            for e in [-1.0 / 32.0, -1.0 / 97.0, 0.0, 1.0 / 211.0, 1.0 / 32.0] {
                let u = (i as f64 + e) / 16.0;
                let lin = noise::linearize(st, &prog.ops, &pre, u * input.nf, 0, fr);
                let var = noise::decode(st, lin, out.top, out.nl, out.nf, fr).2;
                peak = peak.max(var.sqrt());
                sum += var;
            }
        }
        let rms = (sum / 85.0).sqrt();
        (peak, rms)
    };
    for (v, other) in plan.variants.iter().zip(&low.variants) {
        assert_eq!((other.drop, other.low), (v.drop, v.drop >= 2));
        for (a, b) in [(v.em_out, other.em_out), (v.out, other.out)] {
            assert_eq!((a.top, a.nl), (b.top, b.nl));
            assert!((a.nf / b.nf - 1.0).abs() < 1e-12);
        }
        let rows = |v: &pc_gpu::bts::dense::VariantHost| v.cts.iter().map(|h| h.top + 1).collect::<Vec<_>>();
        let mut low_cost = None;
        if other.low {
            assert_eq!(other.em_in.top, v.em_in.top + 2);
            assert_eq!(other.cts.len(), 5);
            if v.drop == 2 {
                assert_eq!(rows(v), [49, 47, 45, 43, 41]);
                assert_eq!(rows(other), [51, 49, 47, 45, 43]);
                assert_eq!((other.raise_top, other.em_in.top, other.em_out.top), (50, 40, 24));
            }
            let (ps, da) = low.em_of(other);
            let (prog, out, _) = EvalModPlan::<u32>::program(st, other.em_in, ps, da).unwrap();
            let (peak, rms) = fresh(&prog, other.em_in, out);
            let cost = op_cost(&prog.ops);
            let ops = assign_buffers(prog.ops).0;
            check_short(&ops, other.em_in.nl);
            assert!(replay_err(st, other.em_in, &ops, &prog.consts, out) < 1e-10);
            println!("drop {} CtS {:?} -> {:?}, w14 cost {cost:.1}, fresh max {peak:e} rms {rms:e}", v.drop, rows(v), rows(other));
            low_cost = Some(cost);
        }
        let (ps, da) = plan.em_of(v);
        let input = v.em_in;
        let mut rows = vec![];
        for on in ["0", "30", "28"] {
            set("PC_EM_EVEN", on);
            let (prog, out, _) = EvalModPlan::<u32>::program(st, input, ps, da).unwrap();
            let (h, pairs, rs, _) = counts(&prog.ops);
            let ws = prog.ops.iter().filter(|op| matches!(op, EmOp::WSum { .. })).count();
            assert_eq!((input.top - out.top, out.nl), (7 * st.d as i32, 2)); // eighth rescale pending
            if on != "0" {
                assert_eq!((h, pairs, rs), if on == "30" { (11, 2, 14) } else { (10, 2, 13) });
            } else {
                assert_eq!((h, rs, ws), (13, 22, 8));
            }
            let (peak, rms) = fresh(&prog, input, out);
            let ops = assign_buffers(prog.ops).0;
            let mut err = 0f64;
            for i in -15..=15 {
                for e in [-1.0 / 32.0, 0.0, 1.0 / 32.0] {
                    let u = (i as f64 + e) / 16.0;
                    let exact = (std::f64::consts::TAU * e).sin() / std::f64::consts::TAU;
                    let mut bufs = vec![sim::encode(u * input.nf, &st.q)];
                    sim::run(st, &ops, &prog.consts, &mut bufs);
                    let got = sim::decode(st, &bufs[0], out.top, out.nl, out.nf);
                    let tol = match on { "30" => 4e-11, "28" => 1.1e-8, _ => 1e-9 };
                    assert!((got - exact).abs() < tol, "even={on} I={i} e={e} got={got} want={exact}");
                    err = err.max((got - exact).abs());
                }
            }
            let cost = op_cost(&ops);
            println!("even={on} top {}: cost {cost:.0}, ws {ws}, err {err:e}, fresh max {peak:e} rms {rms:e}", input.top);
            rows.push((out, cost, peak, rms));
        }
        if let Some(cost) = low_cost {
            assert!(cost < rows[1].1);
        }
        let (a, ca, ma, ra) = rows[0];
        for &(b, cb, mb, rb) in &rows[1..] {
            assert!((a.nf / b.nf - 1.0).abs() < 1e-12 && cb < 0.7 * ca);
            if v.drop <= 2 {
                assert!(mb < 1.13 * ma && rb < ra);
            }
            if input.top == 42 {
                assert!(mb < 1.15e-10);
            }
        }
    }
    let input = plan.variants[0].em_in;
    let coeffs = pc_shadow::evalmod::sine_base(16.0, 2, 47);
    let mut other = coeffs.clone();
    other[1] += 1e-12;
    for (c, da) in [(other, 2), (coeffs, 3)] {
        let ps = PsPlan::from_coeffs(&c).unwrap();
        set("PC_EM_EVEN", "0");
        let off = EvalModPlan::<u32>::program(st, input, &ps, da).unwrap();
        set("PC_EM_EVEN", "30");
        let on = EvalModPlan::<u32>::program(st, input, &ps, da).unwrap();
        assert_eq!(on.0.ops, off.0.ops);
        assert_eq!(on.0.consts, off.0.consts);
        assert_eq!(on.1, off.1);
    }
    set("PC_EM_EVEN", "0");
}
