//! Stored NTT rows in the streamed-weight sum (`coeff_sum`, ABI 32: CoeffArgs::pad COEFF_PAD_STORE / COEFF_PAD_NTT),
//! GPU (run through tools/gpu.sh, `--ignored --test-threads=1`): the rows an expanding launch stores (PC_COEFF_STORE),
//! read back in place of the expansion (PC_COEFF_NTT), must give the expanding launch's output word for word, on
//! n32sph at 1..12 limbs, 1..32 terms, with and without accumulation, every warp split, m = 1, 2, 4 sums a launch;
//! stored packed (COEFF_PAD_PACKED: 28 bits a word, n32sph's primes are below 2^28) as well, the packed rows being
//! `pack_row` of the plain ones. Prints the device time per term and sum at the ResNet-18 shape (6 limbs, 16 sums over
//! the same 16 term ciphertexts, every (sum, term) its own row, a launch per sum as `CoeffRowsDevice::sum_group`
//! issues them): the expansion against the stored rows, plain and packed.
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Compute, Device, Event};
use pc_gpu::{Context, Executor, MemCfg, MemPlan, PoolClass};
use pc_kernels::args::{pack_row, pack_row_words, CoeffArgs, COEFF_MAXM, COEFF_MAXT, COEFF_PAD_NTT, COEFF_PAD_PACKED, COEFF_PAD_STORE};
use std::ffi::c_void;

type W = u32;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// Distinct rows (float and stored) of the timing: 16 sums x 16 terms.
const ROWS: usize = 256;
const LMAX: usize = 12;

fn xorshift(mut s: u64) -> impl FnMut() -> u64 {
    move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    }
}

#[test]
#[ignore = "GPU: tools/gpu.sh <log> <coeffrows_ntt test binary> --ignored --test-threads=1"]
fn stored_ntt_rows_give_the_expanding_sums() -> Res<()> {
    let dev = Device::open()?;
    let chain = Chain::generate(&ChainSpec::preset("n32sph")?)?;
    let lay = pc_gpu::Layout::from_chain(&chain);
    let (n, pw) = (lay.n, lay.poly_words());
    let mut plan = MemPlan::build::<W, Barrett64>(&chain, MemCfg { k_max: 1, pool: vec![PoolClass { k: 1, count: 1 }], events: 4, scratch_cts: 1 })?;
    let scratch_words = COEFF_MAXT * LMAX * n + 2 * COEFF_MAXT * n;
    plan.reserve("t.rows", ROWS * n * 4);
    let prw = pack_row_words(n);
    // stored rows: the timing's plain and packed, the exactness cases' plain and packed
    let ntt_words = ROWS * 6 * n + ROWS * 6 * prw + COEFF_MAXT * LMAX * n + COEFF_MAXT * LMAX * prw;
    plan.reserve("t.ntt", ntt_words * 4);
    plan.reserve("t.cts", COEFF_MAXT * 2 * pw * 4);
    plan.reserve("t.out", 2 * COEFF_MAXM * 2 * pw * 4);
    plan.reserve("t.scratch", scratch_words * 4);
    plan.reserve("t.ovf", 64);
    let arena = plan.allocate(&dev)?;
    let ex = Executor::<W>::new(&dev, &arena, &plan)?;
    let ctx = Context::<W, Barrett64>::new(&arena, &ex.copy, chain.clone(), &plan)?;
    let s = &ex.compute;
    let mut rows = arena.alloc::<Compute, W>("t.rows", ROWS * n)?;
    let mut ntt = arena.alloc::<Compute, W>("t.ntt", ntt_words)?;
    let mut cts = arena.alloc::<Compute, W>("t.cts", COEFF_MAXT * 2 * pw)?;
    let mut out = arena.alloc::<Compute, W>("t.out", 2 * COEFF_MAXM * 2 * pw)?;
    let mut scratch = arena.alloc::<Compute, W>("t.scratch", scratch_words)?;
    let mut ovf = arena.alloc::<Compute, u64>("t.ovf", 1)?;
    let primes = chain.primes();
    let uniform = |seed: u64, len: usize| {
        let mut g = xorshift(seed);
        (0..len).map(|i| (g() % primes[(i % pw) / n]) as W).collect::<Vec<W>>()
    };
    for t in 0..COEFF_MAXT {
        cts.upload_at(s, t * 2 * pw, &uniform(0xC0EF + t as u64, 2 * pw))?;
    }
    // rows at scale 2^30: |f * scale| < 2^44, every 16th coefficient an exact tie of the rounding
    for t in 0..ROWS {
        let mut g = xorshift(0x5EED ^ (t as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let f: Vec<W> = (0..n)
            .map(|k| {
                let x = g();
                let v = if k % 16 == 0 { (2.0 * ((x >> 8) % (1 << 22)) as f64 + 1.0) * 2f64.powi(-31) } else { ((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * 2f64.powi(14) };
                ((if x & 1 == 1 { -v } else { v }) as f32).to_bits()
            })
            .collect();
        rows.upload_at(s, t * n, &f)?;
    }
    let (rb, cb, ob, nb) = (rows.vptr() as usize, cts.vptr() as usize, out.vptr_mut() as usize, ntt.vptr_mut() as usize);
    // the timing's packed rows after its plain ones, then the exactness cases' plain and packed rows
    let nb_p = nb + ROWS * 6 * n * 4;
    let nb_x = nb_p + ROWS * 6 * prw * 4;
    let nb_xp = nb_x + COEFF_MAXT * LMAX * n * 4;
    let (ovf_p, scr_p) = (ovf.dptr_mut(), scratch.vptr_mut());
    // m sums (m <= 1: one) of `terms` terms at `limbs`: term i = ct (i * 7 + 3) mod MAXT, sum k's row of term i = row
    // (k * terms + i) mod ROWS + row0, onto output slot `o0 + k`
    let args = |terms: usize, limbs: usize, m: usize, acc: bool, pad: i32, row0: usize, o0: usize| {
        let mut a = CoeffArgs {
            scratch: scr_p,
            out: (ob + o0 * 2 * pw * 4) as *mut c_void,
            fw: ctx.ntt.fw.vptr(),
            fws: ctx.ntt.fws.vptr(),
            pr: ctx.pr(),
            overflow: ovf_p,
            part_stride: pw as u64,
            scale: 2f64.powi(30),
            n: terms as i32,
            l: limbs as i32,
            accumulate: acc as i32,
            pad,
            rows: [std::ptr::null(); COEFF_MAXT],
            ct: [std::ptr::null(); COEFF_MAXT],
            outs: [std::ptr::null_mut(); COEFF_MAXM],
            m: if m > 1 { m as i32 } else { 0 },
            lazy: 0,
        };
        for k in 0..m.max(1) {
            if m > 1 {
                a.outs[k] = (ob + (o0 + k) * 2 * pw * 4) as *mut c_void;
            }
            for i in 0..terms {
                a.rows[k * terms + i] = (rb + ((row0 + k * terms + i) % ROWS) * n * 4) as *const f32;
            }
        }
        for i in 0..terms {
            a.ct[i] = (cb + ((i * 7 + 3) % COEFF_MAXT) * 2 * pw * 4) as *const c_void;
        }
        a
    };
    let launch = |a: &CoeffArgs| -> Res<()> {
        // SAFETY: rows, stored rows, term ciphertexts, outputs and scratch are the sizes the kernel reads / writes
        let rc = unsafe { (ctx.table.coeff_sum)(a, s.raw()) };
        if rc != 0 {
            return Err(format!("coeff_sum launch: {rc}").into());
        }
        Ok(())
    };
    // the expanding launch's rows stored at `base` (row q of the launch at base + q * limbs * N words; packed: limbs *
    // pack_row_words(N))
    let store = |a: &CoeffArgs, base: usize, packed: bool| -> Res<CoeffArgs> {
        let nr = a.n as usize * (a.m.max(1) as usize);
        let pk = if packed { COEFF_PAD_PACKED } else { 0 };
        let mut st = *a;
        st.pad = a.pad | COEFF_PAD_STORE | pk;
        for q in 0..nr {
            st.ct[q] = (base + q * a.l as usize * if packed { prw } else { n } * 4) as *const c_void;
        }
        launch(&st)?;
        let mut r = *a;
        r.pad = a.pad | COEFF_PAD_NTT | pk;
        r.scratch = std::ptr::null_mut();
        for q in 0..nr {
            r.rows[q] = st.ct[q] as *const f32;
        }
        Ok(r)
    };
    let start = uniform(0x57A7, 2 * pw);
    let mut bad_total = 0usize;
    let mut cases = 0usize;
    for limbs in [1, 2, 3, 6, LMAX] {
        for terms in [1, 5, 16, COEFF_MAXT] {
            for m in [1usize, 2, 4] {
                let terms = terms.min(COEFF_MAXT / m);
                for acc in [false, true] {
                    for pad in [0, 2, 4, 6] {
                        let a = args(terms, limbs, m, acc, pad, 11 * limbs + terms, 0);
                        let k = m.max(1);
                        for o in 0..k {
                            out.upload_at(s, o * 2 * pw, &start)?;
                        }
                        ovf.zero(s)?;
                        launch(&a)?;
                        let want = out.download_range(s, 0, k * 2 * pw)?;
                        for packed in [false, true] {
                            let r = store(&a, if packed { nb_xp } else { nb_x }, packed)?;
                            for o in 0..k {
                                out.upload_at(s, o * 2 * pw, &start)?;
                            }
                            launch(&r)?;
                            let got = out.download_range(s, 0, k * 2 * pw)?;
                            let bad = want.iter().zip(&got).filter(|(x, y)| x != y).count();
                            if bad > 0 {
                                println!("[coeffrows_ntt] limbs {limbs} terms {terms} m {m} acc {acc} pad {pad} packed {packed}: {bad} words differ");
                            }
                            bad_total += bad;
                            cases += 1;
                        }
                        // the packed rows: pack_row of the plain ones, limb by limb (the format of the seeded c0 rows)
                        if pad == 0 && !acc {
                            let nr = terms * m.max(1);
                            let plain = ntt.download_range(s, (nb_x - nb) / 4, nr * limbs * n)?;
                            let pk = ntt.download_range(s, (nb_xp - nb) / 4, nr * limbs * prw)?;
                            let mut row = vec![0u32; prw];
                            let mut bad = 0;
                            for q in 0..nr * limbs {
                                if !pack_row(&plain[q * n..(q + 1) * n], &mut row) {
                                    bad += 1;
                                    continue;
                                }
                                bad += row.iter().zip(&pk[q * prw..(q + 1) * prw]).filter(|(x, y)| x != y).count();
                            }
                            if bad > 0 {
                                println!("[coeffrows_ntt] limbs {limbs} terms {terms} m {m}: packed rows differ from pack_row of the plain rows in {bad} words");
                            }
                            bad_total += bad;
                        }
                    }
                }
            }
        }
    }
    println!("[coeffrows_ntt] {cases} launches, stored rows vs the expansion: {bad_total} words differ");
    // timing: 16 sums x 16 terms at 6 limbs, a launch per sum, the sums' rows distinct (256 float rows, 256 stored)
    let (g, t, l) = (16usize, 16usize, 6usize);
    let exp: Vec<CoeffArgs> = (0..g).map(|k| args(t, l, 1, true, 0, k * t, k % 2)).collect();
    let mut st: Vec<CoeffArgs> = Vec::with_capacity(g);
    let mut stp: Vec<CoeffArgs> = Vec::with_capacity(g);
    for (k, a) in exp.iter().enumerate() {
        st.push(store(a, nb + k * t * l * n * 4, false)?);
        stp.push(store(a, nb_p + k * t * l * prw * 4, true)?);
    }
    // 4 sums a launch: chunks of MAXT / 4 = 8 terms, two per sum, every (sum, chunk) on rows of its own
    let multi: Vec<CoeffArgs> = (0..g / 4 * 2).map(|j| args(t / 2, l, 4, true, 0, j * 2 * t, 0)).collect();
    let mut st4: Vec<CoeffArgs> = Vec::with_capacity(multi.len());
    let mut st4p: Vec<CoeffArgs> = Vec::with_capacity(multi.len());
    for (j, a) in multi.iter().enumerate() {
        st4.push(store(a, nb + j * 2 * t * l * n * 4, false)?);
        st4p.push(store(a, nb_p + j * 2 * t * l * prw * 4, true)?);
    }
    for (name, set) in [("expanded, a launch per sum", &exp), ("stored NTT rows, a launch per sum", &st), ("stored packed NTT rows, a launch per sum", &stp), ("expanded, 4 sums a launch (chunks of 8)", &multi), ("stored NTT rows, 4 sums a launch (chunks of 8)", &st4), ("stored packed NTT rows, 4 sums a launch (chunks of 8)", &st4p)] {
        let mut ts = Vec::new();
        for _ in 0..5 {
            let (e0, e1) = (Event::timing(&dev)?, Event::timing(&dev)?);
            e0.record(s)?;
            for _ in 0..20 {
                for a in set.iter() {
                    launch(a)?;
                }
            }
            e1.record(s)?;
            e1.sync()?;
            ts.push(e0.elapsed_ms(&e1)? as f64 * 1e3 / 20.0);
        }
        ts.sort_by(|a, b| a.total_cmp(b));
        println!("[coeffrows_ntt] time {g} sums x {t} terms x {l} limbs, {name}: {:.1} us ({:.2} us per term and sum)", ts[2], ts[2] / (g * t) as f64);
    }
    assert_eq!(bad_total, 0, "the stored NTT rows (plain or packed) give other words than the expansion");
    Ok(())
}
