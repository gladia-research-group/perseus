//! PC_EM_C1 on the actual n32sph sparse and dense low-table inputs. Compare equal landings.
use pc_core::bts_setup::{SPARSE_B_DA_ITS, SPARSE_B_K16_W14};
use pc_core::params::{Chain, ChainSpec};
use pc_core::scale::ScaleTables;
use pc_shadow::evalmod::{build_chebyshev, build_double_angle, c1, noise, op_cost, sim, Builder, EmOp, PsPlan};
use pc_shadow::fides::FMeta;

fn chain() -> (Chain, ScaleTables) {
    let chain = Chain::generate(&ChainSpec::preset("n32sph").unwrap()).unwrap();
    let st = ScaleTables::precompute(&chain).unwrap();
    (chain, st)
}

/// OpenFHE convention (c0 halved).
fn chebval(x: f64, c: &[f64]) -> f64 {
    let (mut b1, mut b2) = (0.0, 0.0);
    for &ck in c.iter().skip(1).rev() {
        let b0 = 2.0 * x * b1 - b2 + ck;
        b2 = b1;
        b1 = b0;
    }
    x * b1 - b2 + c[0] / 2.0
}

/// The exact value after `its` of the shipped double angles.
fn exact(x: f64, its: i32, da: i32) -> f64 {
    let mut y = chebval(x, &SPARSE_B_K16_W14);
    for j in 1..=its {
        y = 2.0 * y * y - 1.0 / (2.0 * std::f64::consts::PI).powf(2f64.powf((j - da) as f64));
    }
    y
}

/// (relinearizations, rescales, scalar products, weighted sums, element-wise ops) of the series part.
fn counts(ops: &[EmOp]) -> (usize, usize, usize, usize, usize) {
    let mut c = (0, 0, 0, 0, 0);
    for op in ops {
        match op {
            EmOp::Mult { .. } | EmOp::MultAcc { .. } => c.0 += 1,
            EmOp::Rescale { .. } => c.1 += 1,
            EmOp::MulConst { .. } => c.2 += 1,
            EmOp::WSum { .. } => c.3 += 1,
            _ => c.4 += 1,
        }
    }
    c
}

/// Levels from `a` down to `b` (limb tops) on the chain's level grid.
fn levels(st: &ScaleTables, a: i32, b: i32) -> i32 {
    let mut t = b;
    let mut k = 0;
    while t < a {
        t = if st.up[t as usize] > 0 { st.up[t as usize] as i32 } else { t + st.d as i32 };
        k += 1;
    }
    assert_eq!(t, a, "off grid");
    k
}

/// Inputs where the ModRaise integer lives: (I + e) / 16, |I| <= 8, |e| <= 1/32 (the w14 fit's domain), on the decode routes.
fn inputs() -> Vec<f64> {
    let mut v = vec![];
    for i in -8..=8 {
        for e in [-1.0 / 32.0, -1.0 / 97.0, 0.0, 1.0 / 211.0, 1.0 / 32.0] {
            v.push((i as f64 + e) / 16.0);
        }
    }
    v
}

/// The fresh noise of the n32 chain per real slot component (`pc-gpu` `FbsNoiseModel::new`): rescale and relinearization.
fn fresh(chain: &Chain) -> noise::Fresh {
    let n = chain.n as f64;
    let h = 2.0 * n / 3.0;
    let sigma = pc_core::keys::DiscreteGaussian::SIGMA;
    let p: f64 = chain.p.iter().map(|&x| x as f64).product();
    let digit = chain.digits.iter().map(|d| d.iter().map(|&i| chain.q[i] as f64).product::<f64>()).fold(0f64, f64::max);
    let beta = chain.digits.len() as f64;
    let r_coef = (1.0 + h) / 12.0;
    let ks_coef = beta * n * digit * digit * sigma * sigma / 12.0 / (p * p) + r_coef;
    noise::Fresh { rescale: n / 2.0 * r_coef, relin: n / 2.0 * ks_coef }
}

fn input(st: &ScaleTables, top: i32, nl: i32) -> FMeta {
    FMeta { top, nl, nf: st.sf(top).unwrap().powi(nl) }
}

#[test]
fn series_matches_w14() {
    // Before encoding the coefficients or introducing any scale-dependent rounding.
    use c1::{AB, H, M, Q, R, SHIFT, U};
    let mut worst = 0f64;
    for i in -2048..=2048 {
        let u = i as f64 / 2048.0;
        let y = u - SHIFT;
        let t = y * y;
        let v = t * t + U[0] * t + U[1] * y;
        let m = v * v + M[0] * v + M[1] * t + M[2] * y + M[3];
        let h = H[0] * t + H[1] * y + H[2];
        let q = v * h + Q[0] * t + Q[1] * y + Q[2];
        let value = m * q + (AB[0] * t + AB[1] * y) * (AB[0] * t - AB[1] * y) + R[0] * y + R[1];
        let err = (value - chebval(u, &SPARSE_B_K16_W14)).abs();
        assert!(err < 1e-14, "x={u}, error {err}");
        worst = worst.max(err);
    }
    println!("w14 series max error {worst:e}");
}

fn run(chain: &Chain, st: &ScaleTables, meta: FMeta, short: bool) -> (FMeta, f64, f64) {
    let mut b = Builder::new(st);
    b.lean = true;
    let x = b.input(meta);
    if short {
        c1::build(&mut b, x).unwrap();
    } else {
        build_chebyshev(&mut b, x, &PsPlan::from_coeffs(&SPARSE_B_K16_W14).unwrap()).unwrap();
    }
    let series = b.prog.fused();
    let (rel, rs, _, ws, _) = counts(&series);
    let first = if meta.nl == 2 { meta.top - st.d as i32 } else { meta.top };
    let last = b.metas[x];
    assert_eq!(last.nl, 2);
    let depth = levels(st, first, last.top - st.d as i32);
    if short {
        assert_eq!((rel, rs, ws, depth), (5, 6 + meta.nl as usize, 7, 4));
        assert!(series.iter().all(|op| !matches!(op, EmOp::MultAcc { pairs, .. } if pairs.len() > 2)));
    } else {
        assert_eq!((rel, depth), (6, 5));
    }
    let da = SPARSE_B_DA_ITS as i32;
    build_double_angle(&mut b, x, da).unwrap();
    let out = b.metas[x];
    let ops = b.prog.fused();
    let pre = noise::prepare(st, &ops, &b.prog.consts);
    let fr = fresh(chain);
    let samples = inputs();
    let (mut max, mut sum, mut err) = (0f64, 0f64, 0f64);
    for &u in &samples {
        let mut bufs = vec![sim::encode(u * meta.nf, &st.q)];
        sim::run(st, &ops, &b.prog.consts, &mut bufs);
        let got = sim::decode(st, &bufs[x], out.top, out.nl, out.nf);
        let e = (got - exact(u, da, da)).abs();
        assert!(e < 1e-10, "x={u}, replay error {e}");
        err = err.max(e);
        let l = noise::linearize(st, &ops, &pre, u * meta.nf, x, fr);
        let var = noise::decode(st, l, out.top, out.nl, out.nf, fr).2;
        max = max.max(var.sqrt());
        sum += var;
    }
    let rms = (sum / samples.len() as f64).sqrt();
    println!("C1={short} {meta:?} → {out:?}, fused cost {:.1}, error {err:.3e}, fresh max {max:.3e} rms {rms:.3e}", op_cost(&ops));
    (out, max, rms)
}

#[test]
fn replay_and_noise_at_equal_landings() {
    let (chain, st) = chain();
    // SparseB drops 2/3/5 with the CtS rescale pending, dense em_low drops 3/4/5 already realized.
    for (top, nl) in [(46, 2), (44, 2), (40, 2), (40, 1), (38, 1), (36, 1)] {
        let (old, max, rms) = run(&chain, &st, input(&st, top, nl), false);
        let (new, peak, mean) = run(&chain, &st, input(&st, top - st.d as i32, nl), true);
        assert_eq!((old.top, old.nl), (new.top, new.nl));
        assert!((old.nf / new.nf - 1.0).abs() < 1e-12);
        assert!(peak <= max && mean <= rms, "top {top}, degree {nl}: fresh noise increased");
    }
}

#[test]
fn even_series_accuracy() {
    use pc_shadow::evalmod::even3::{E28, E30};
    let tau = std::f64::consts::TAU;
    for (name, mut c, bits) in [("E30", E30, 34.8), ("E28", E28, 26.5)] {
        c[0] *= 2.0;
        let mut worst = 0f64;
        for i in -15..=15 {
            for j in -512..=512 {
                let e = j as f64 / 16384.0;
                let y = (i as f64 + e) / 16.0 - 1.0 / 64.0;
                let mut v = chebval(2.0 * y * y - 1.0, &c);
                for k in 1..=3 {
                    v = 2.0 * v * v - tau.powf(-2f64.powi(k - 3));
                }
                let err = (v - (tau * e).sin() / tau).abs();
                assert!(err < 2f64.powf(-bits), "{name} I={i} e={e} error {err:e}");
                worst = worst.max(err);
            }
        }
        println!("{name} worst error {worst:e} ({} bits)", -worst.log2());
    }
}
