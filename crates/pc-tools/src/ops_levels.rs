//! The user ops at every level of the user region, on one chain: device ms per op (median) and decrypted bits.
//!
//!   pc-bench ops [--reps 20] [--seeds 2] [--levels 28,36,44]          (chain: PC_BENCH_CHAIN, default n32a4)
//!
//! From the dense landing down to the StC-first entry and the level below it, on a fresh encryption at the level's
//! scale: a rotation (one key, K = 1), the relinearized product x * x and its rescale, a scalar product (element-wise),
//! an add. Bits: -log2 of the worst real-part error of x * x (after the rescale) and of rot(x), relative to 1, over
//! `seeds` inputs of |x| <= 1. `--stress R`: no times; every one of R outputs per level and op is compared on the device with the first
//! output (the first with the hash `--ref FILE` names: lines `ref ..` of a `--hashes` run with plain settings), half of them issued on
//! an idle card, half behind other work; exit 1 on any wrong output. Bits there: as above. `--queued M`: after each
//! line a second one, `queued | level | ..`, with the ms per op of M issued one behind the other while the stream is held, so that the
//! host's time to issue a launch (about 3 us; the small levels' ops are short enough to wait for it) does not count; the first line
//! times one op at a time on an idle card. What an alternating user region (n32sp) changes against n32a4 is the limbs live at a
//! level and its scale.
use pc_core::encode::{Complex, Encoder, Payload};
use pc_core::keys::SecretKey;
use pc_core::modmul::Barrett64;
use pc_core::params::{Chain, ChainSpec};
use pc_cuda::{Device, Event};
use pc_gpu::decrypt::{Decryptor, Which};
use pc_gpu::encrypt::Encryptor;
use pc_gpu::keygen::{test_prng, KeyGen};
use pc_gpu::keys::{DevSecret, KeySet, KeySetSpec, KskLayout, KskShape, RotSpec};
use pc_gpu::ks::{KeyGroup, KsPlans, KsWork, KskSource};
use pc_gpu::ops::{Ops, OpsCfg};
use pc_gpu::poly::CtBuf;
use pc_gpu::rotate::{rotate, KsCfg};
use pc_gpu::{Context, Ct, Executor, MemCfg, MemPlan, PoolClass};
use pc_shadow::{BtsConfig, CtMeta, Quirks, Shadow, ShadowConfig};
use std::process::ExitCode;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

type W = u32;
type M = Barrett64;
type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn vals(seed: u64, n: usize) -> Vec<Complex> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            Complex::new((x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0, 0.0)
        })
        .collect()
}

extern "C" {
    fn cudaLaunchHostFunc(s: pc_cuda::RawStream, f: extern "C" fn(*mut std::ffi::c_void), data: *mut std::ffi::c_void) -> i32;
}
/// 0: the stream waits here; 1: it goes on; 2: nobody let it go on for 50 ms
static GATE: AtomicU32 = AtomicU32::new(1);
extern "C" fn held(_: *mut std::ffi::c_void) {
    let t = std::time::Instant::now();
    while GATE.load(Ordering::Acquire) == 0 {
        if t.elapsed().as_millis() > 50 {
            GATE.store(2, Ordering::Release);
        }
        std::hint::spin_loop();
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

fn run(args: &[String]) -> Res<()> {
    let (mut reps, mut seeds, mut queued) = (20usize, 2usize, 0usize);
    let (mut stress, mut hashes, mut refs) = (0usize, false, None);
    let mut only: Vec<String> = vec![];
    let mut levels: Vec<u32> = vec![];
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).ok_or("missing value")?;
        match args[i].as_str() {
            "--reps" => reps = v.parse()?,
            "--queued" => queued = v.parse()?,
            "--seeds" => seeds = v.parse()?,
            "--stress" => stress = v.parse()?,
            "--ref" => refs = Some(crate::stress::read_ref(v)?),
            "--hashes" => hashes = v == "1",
            "--levels" => levels = v.split(',').map(str::parse).collect::<std::result::Result<_, _>>()?,
            "--only" => only = v.split(',').map(String::from).collect(),
            o => return Err(format!("unknown argument {o}").into()),
        }
        i += 2;
    }
    let name = std::env::var("PC_BENCH_CHAIN").unwrap_or_else(|_| "n32a4".into());
    let mut cspec = ChainSpec::preset(&name)?;
    // PC_BENCH_PMARGIN: P's margin over the widest digit (bits; a lean chain's `Lean::p_margin`), the HE-standard check
    // off: for the key-switch noise floor only
    if let (Some(m), Some(l)) = (std::env::var("PC_BENCH_PMARGIN").ok().and_then(|v| v.parse().ok()), cspec.lean.as_mut()) {
        l.p_margin = m;
        cspec.security = pc_core::params::Security::NotSet;
    }
    let chain = Chain::generate(&cspec)?;
    let n = chain.n;
    let spec = KeySetSpec { relin: true, conj: false, rots: vec![RotSpec { step: 1, q_top: None }], encaps: false, lean: None };
    let dev = Device::open()?;
    let mcfg = MemCfg { k_max: 1, pool: vec![PoolClass { k: 1, count: 1 }], events: 16, scratch_cts: 2 };
    let mut mp = MemPlan::build::<W, M>(&chain, mcfg)?;
    let lay = mp.lay;
    let mut shapes: Vec<KskShape> = spec.keys(&chain)?.into_iter().map(|(_, s)| s).collect();
    shapes.sort();
    shapes.dedup();
    let layout = if std::env::var("PC_BENCH_DENSE_KEYS").is_ok_and(|v| v == "1") { KskLayout::Dense } else { KskLayout::packed_for::<W>(&chain)? };
    mp.reserve("keys", spec.bytes::<W>(&chain, layout)?);
    mp.reserve("keygen", KeyGen::<W>::bytes(&lay, &shapes));
    mp.reserve("secret", DevSecret::<W>::bytes(&lay));
    mp.reserve("encrypt", Encryptor::<W>::bytes(&lay, false));
    mp.reserve("decrypt", Decryptor::<W>::bytes(&lay, chain.level_unit, 1));
    mp.reserve("ks.plans", KsPlans::bytes::<W>(&chain, mp.cfg.k_max)?);
    mp.reserve("ks.regen_a", KsWork::<W>::regen_bytes(&lay, chain.dnum()));
    mp.reserve("ks.groups", 2 * KeyGroup::bytes(1, true));
    let ocfg = OpsCfg::default();
    Ops::<W>::reserve(&mut mp, &ocfg);
    mp.reserve("relin.rr", pc_gpu::relin::RelinRescaler::<W>::bytes(&chain, &lay, 1)?);
    let ctb = pc_cuda::Arena::bytes_for::<W>(CtBuf::<pc_cuda::Compute, W>::words(&lay, 1));
    let stressing = stress > 0 || hashes;
    mp.reserve("bench.cts", if stressing { 5 } else { 3 } * ctb);
    if stressing {
        mp.reserve("diff.count", pc_gpu::ops::DiffCount::bytes(lay.rows(), 2 * crate::stress::SLOTS));
    }
    let arena = mp.allocate(&dev)?;
    let mut ex = Executor::<W>::new(&dev, &arena, &mp)?;
    ex.ks.carve_regen(&arena, &lay)?;
    let ctx = Context::<W, M>::new(&arena, &ex.copy, chain.clone(), &mp)?;
    let kplans = KsPlans::new(&arena, &ex.compute, &ctx, mp.cfg.k_max)?;
    let mut ops = Ops::new(&arena, &dev, &ex.compute, &ctx, ocfg)?;
    ops.rr = Some(pc_gpu::relin::RelinRescaler::new(&arena, &ex.compute, &ctx, 1)?);
    let mut keys = KeySet::<W>::carve(&arena, &chain, &spec, layout)?;
    let mut prng = test_prng(0x5b);
    let sk = SecretKey::sample(&mut prng, n)?;
    let mut sec = DevSecret::<W>::carve(&arena, lay)?;
    sec.load(&ctx, &ex.compute, &sk)?;
    let mut kg = KeyGen::<W>::new(&arena, &ex.compute, &chain, &shapes)?;
    kg.generate_set(&ctx, &mut ex, &sec, &mut keys, &mut prng)?;
    let stage = ex.ks.stage_ptrs();
    let relin = KeyGroup::new(&arena, &ex.compute, n, &[keys.relin()?], stage)?;
    let rot1 = KeyGroup::new(&arena, &ex.compute, n, &[keys.rot(1)?], stage)?;
    let mut encr = Encryptor::<W>::new(&arena, &ex.compute, lay, false, &mut prng)?;
    let mut dec = Decryptor::<W>::new(&arena, &ex.compute, lay, chain.level_unit, 1)?;
    dec.load_secret(&ex.compute, &sec)?;
    let sh = Shadow::new(ShadowConfig { chain: ctx.shape, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(Arc::new(ctx.scale.clone())));
    let mut x = Ct::new(CtMeta::new(0, 1), CtBuf::new(&arena, "bench.cts", lay, 1)?);
    let mut y = Ct::new(CtMeta::new(0, 1), CtBuf::new(&arena, "bench.cts", lay, 1)?);
    let mut z = Ct::new(CtMeta::new(0, 1), CtBuf::new(&arena, "bench.cts", lay, 1)?);
    let mut look = match stressing {
        true => Some((Ct::new(CtMeta::new(0, 1), CtBuf::new(&arena, "bench.cts", lay, 1)?), Ct::new(CtMeta::new(0, 1), CtBuf::new(&arena, "bench.cts", lay, 1)?), pc_gpu::ops::DiffCount::new(&arena, lay.rows(), 2 * crate::stress::SLOTS)?)),
        false => None,
    };
    arena.freeze();
    let enc = Encoder::new(&chain);
    let (ev0, ev1) = (Event::timing(&dev)?, Event::timing(&dev)?);
    // PC_BENCH_DENSE_KEYS=1: the resident dense keys read as the sessions read them (the FNV columns equal the packed run's)
    let kc = KsCfg { plans: &kplans, source: if layout == KskLayout::Dense { KskSource::Cached } else { KskSource::Regen } };
    let ctw = lay.ct_words();
    // the dense landing (28: CtS and EvalMod above it) down to the level below the StC-first entry
    let shape = ctx.shape;
    let entry = shape.level_at(chain.lone_top().map_or(7, |t| t + 2) as u32).ok_or("no entry level")?;
    println!("[ops] chain {name}: {} Q + {} P primes (log QP {}), entry level {entry};", chain.q.len(), chain.p.len(), chain.log_qp);
    println!("[ops] level, top, live limbs, log2 scale, ms (rotate, relin x*x, rescale, scalar x c, add, fused relin-rescale x*x), bits (x*x, rot, fused x*x), FNV of the outputs (rot, x*x relin, x*x rescaled, fused x*x)");
    println!("| level | top | live | log2 sf | rotate | x*x relin | rescale | x*c | add | x*x fused | bits x*x | bits rot | bits fused | fnv rot | fnv relin | fnv rescaled | fnv fused |");
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    // FNV-1a of a ciphertext's live rows (both parts, rows 0..=top)
    let rows = lay.rows();
    let fnv = |c: &Ct<'_, W>, ex: &Executor<'_, W>| -> Res<u64> {
        let t = ctx.top_of(c.meta.level)?;
        let h = c.buf.buf.download(&ex.compute)?;
        let mut f = 0xcbf29ce484222325u64;
        for part in 0..2 {
            for r in 0..=t {
                for &w in &h[(part * rows + r) * n..(part * rows + r + 1) * n] {
                    f = (f ^ w as u64).wrapping_mul(0x100000001b3);
                }
            }
        }
        Ok(f)
    };
    let mut wrong = 0usize;
    let mut lv = 28;
    while lv <= entry + shape.unit {
        if !(levels.is_empty() || levels.contains(&lv)) {
            lv += shape.unit;
            continue;
        }
        let top = ctx.top_of(lv)?;
        let sf = ctx.scale.sf(top as i32)?;
        let mut fresh = |x: &mut Ct<'_, W>, ex: &mut Executor<'_, W>, prng: &mut _, seed: u64| -> Res<Vec<Complex>> {
            let v = vals(seed, n / 2);
            let msg = enc.encode_slots(&v, n / 2, top, Payload::Complex, sf)?;
            encr.encrypt_sk(&ctx, &ex.compute, &sec, &[msg], CtMeta::new(lv, 1).with_nf(sf), x, prng)?;
            Ok(v)
        };
        let mut lined = Vec::new();
        let mut time = |ex: &mut Executor<'_, W>, f: &mut dyn FnMut(&mut Executor<'_, W>) -> Res<()>| -> Res<f64> {
            let (mut t, mut tq) = (Vec::new(), Vec::new());
            for r in 0..reps + 2 {
                ev0.record(&ex.compute)?;
                f(ex)?;
                ev1.record(&ex.compute)?;
                ev1.sync()?;
                if r >= 2 {
                    t.push(ev0.elapsed_ms(&ev1)? as f64);
                }
            }
            while queued > 1 && tq.len() < reps / 4 + 2 {
                GATE.store(0, Ordering::Release);
                // SAFETY: a live stream; `held` touches a static only
                if unsafe { cudaLaunchHostFunc(ex.compute.raw(), held, std::ptr::null_mut()) } != 0 {
                    return Err("cudaLaunchHostFunc".into());
                }
                ev0.record(&ex.compute)?;
                let issued = (0..queued).try_for_each(|_| f(ex));
                ev1.record(&ex.compute)?;
                let waited = GATE.swap(1, Ordering::AcqRel) == 0;
                issued?;
                ev1.sync()?;
                if waited {
                    tq.push(ev0.elapsed_ms(&ev1)? as f64 / queued as f64);
                } else {
                    // the host waited for the card in between (a pool ran out): fewer at a time
                    queued /= 2;
                    tq.clear();
                    println!("[ops] at most {queued} operations in a line");
                }
            }
            if queued > 1 {
                lined.push(median(tq));
            }
            Ok(median(t))
        };
        if let Some((want, other, diff)) = look.as_mut() {
            fresh(other, &mut ex, &mut prng, 7)?;
            fresh(&mut x, &mut ex, &mut prng, 101)?;
            let served = ops.rr.as_ref().is_some_and(|rr| rr.serves(top, 1));
            for op in ["rotate", "relin", "rescale", "fused"] {
                if (op == "fused" && !served) || !(only.is_empty() || only.iter().any(|o| o == op)) {
                    continue;
                }
                if op == "rescale" {
                    // its input, settled: the plain product (checked by its own hash below)
                    ops.mult(&ctx, &mut ex, kc, &sh, &relin, &mut y, &x, &x)?;
                }
                let in_meta = y.meta;
                // `mine` false: the same on another input. It goes before every run, so that no digit, conversion or output left in
                // the workspace is ever the right one: a launch that reads too early must read wrong words
                let mut go = |ex: &mut Executor<'_, W>, z: &mut Ct<'_, W>, mine: bool| -> Res<()> {
                    let (x, y) = if mine { (&x, &y) } else { (&*other, &*other) };
                    match op {
                        "rotate" => rotate(&ctx, ex, kc, &sh, &rot1, x, 1, z)?,
                        "relin" => ops.mult(&ctx, ex, kc, &sh, &relin, z, x, x)?,
                        "rescale" => {
                            z.buf.buf.copy_from(&ex.compute, &y.buf.buf, ctw)?;
                            z.meta = in_meta;
                            ops.rescale(&ctx, ex, &sh, std::slice::from_mut(z))?
                        }
                        _ => ops.mult_rescale(&ctx, ex, kc, &sh, &relin, z, Some(x), Some(x), false)?,
                    };
                    Ok(())
                };
                let key = format!("{name}.{lv}.{op}");
                let good = refs.as_ref().and_then(|r| r.get(&key)).copied();
                if refs.is_some() && good.is_none() {
                    return Err(format!("no reference hash for {key}").into());
                }
                // the reference: the first output with the plain run's hash
                let (mut tries, mut h) = (0, 0);
                loop {
                    go(&mut ex, &mut z, false)?;
                    go(&mut ex, &mut z, true)?;
                    h = if tries == 0 || good.is_some() { fnv(&z, &ex)? } else { h };
                    if good.is_none_or(|g| g == h) {
                        break;
                    }
                    tries += 1;
                    if tries == 20 {
                        break;
                    }
                }
                if hashes {
                    println!("ref {key} {h:016x}");
                }
                if tries == 20 {
                    println!("[stress] {key}: none of 20 outputs has the plain words");
                    wrong += 20;
                    continue;
                }
                wrong += tries;
                let ot = ctx.top_of(z.meta.level)?;
                want.buf.buf.copy_from(&ex.compute, &z.buf.buf, ctw)?;
                if stress > 0 {
                    // the comparison itself: the other input's output differs in every row, in all but a few words
                    diff.clear(&ex.compute)?;
                    go(&mut ex, &mut z, false)?;
                    diff.check(&ctx, &ex.compute, &z, want, ot, 0)?;
                    let d = &diff.read(&ex.compute, ot)?[0];
                    if d.len() != 2 * (ot + 1) || d.iter().any(|r| (r.2 as usize) < n - n / 1000) {
                        return Err(format!("{key}: the comparison misses differences").into());
                    }
                }
                let mut t = crate::stress::Tally::default();
                while t.runs < stress {
                    let k = (stress - t.runs).min(crate::stress::SLOTS);
                    diff.clear(&ex.compute)?;
                    for i in 0..k {
                        go(&mut ex, &mut z, false)?;
                        if (t.runs + i) % 2 == 0 {
                            ex.sync_compute()?;
                        }
                        go(&mut ex, &mut z, true)?;
                        diff.check(&ctx, &ex.compute, &z, want, ot, 2 * i)?;
                        diff.check(&ctx, &ex.compute, &z, want, ot, 2 * i + 1)?;
                    }
                    t.take(&key, diff, &ex.compute, ot, k)?;
                }
                wrong += t.wrong;
                if stress > 0 {
                    println!("[stress] {key}: {} of {} outputs wrong ({} on an idle card, {} changed after the first look){}", t.wrong, t.runs, t.idle, t.moved, if tries > 0 { format!("; {tries} before the reference") } else { String::new() });
                }
            }
            lv += shape.unit;
            continue;
        }
        fresh(&mut x, &mut ex, &mut prng, 7)?;
        let t_rot = time(&mut ex, &mut |ex| Ok(rotate(&ctx, ex, kc, &sh, &rot1, &x, 1, &mut y)?))?;
        let t_mul = time(&mut ex, &mut |ex| Ok(ops.mult(&ctx, ex, kc, &sh, &relin, &mut y, &x, &x)?))?;
        let t_res = time(&mut ex, &mut |ex| {
            z.buf.buf.copy_from(&ex.compute, &y.buf.buf, ctw)?;
            z.meta = y.meta;
            Ok(ops.rescale(&ctx, ex, &sh, std::slice::from_mut(&mut z))?)
        })?;
        let t_sc = time(&mut ex, &mut |ex| {
            z.buf.buf.copy_from(&ex.compute, &x.buf.buf, ctw)?;
            z.meta = x.meta;
            Ok(ops.mult_scalar_inplace(&ctx, ex, &sh, std::slice::from_mut(&mut z), &[Complex::new(0.75, 0.0)])?)
        })?;
        let t_add = time(&mut ex, &mut |ex| Ok(ops.add(&ctx, ex, &sh, std::slice::from_mut(&mut z), &[&x], &[&x])?))?;
        let served = ops.rr.as_ref().is_some_and(|rr| rr.serves(top, 1));
        let t_rr = if served { time(&mut ex, &mut |ex| Ok(ops.mult_rescale(&ctx, ex, kc, &sh, &relin, &mut y, Some(&x), Some(&x), false)?))? } else { f64::NAN };
        let (mut b_mul, mut b_rot, mut b_rr) = (f64::INFINITY, f64::INFINITY, f64::INFINITY);
        let mut fnvs = [0u64; 4];
        for s in 0..seeds {
            let v = fresh(&mut x, &mut ex, &mut prng, 101 + s as u64)?;
            ops.mult(&ctx, &mut ex, kc, &sh, &relin, &mut y, &x, &x)?;
            if s == 0 {
                fnvs[1] = fnv(&y, &ex)?;
            }
            ops.rescale(&ctx, &mut ex, &sh, std::slice::from_mut(&mut y))?;
            if s == 0 {
                fnvs[2] = fnv(&y, &ex)?;
            }
            let out = dec.decrypt_slots(&ctx, &ex.compute, &enc, &y, Payload::Complex, Which::Dense)?.remove(0);
            let e = out.iter().zip(&v).map(|(o, a)| (o.re - a.re * a.re).abs()).fold(0.0, f64::max);
            b_mul = b_mul.min(-e.log2());
            if served {
                ops.mult_rescale(&ctx, &mut ex, kc, &sh, &relin, &mut y, Some(&x), Some(&x), false)?;
                if s == 0 {
                    fnvs[3] = fnv(&y, &ex)?;
                }
                let out = dec.decrypt_slots(&ctx, &ex.compute, &enc, &y, Payload::Complex, Which::Dense)?.remove(0);
                let e = out.iter().zip(&v).map(|(o, a)| (o.re - a.re * a.re).abs()).fold(0.0, f64::max);
                b_rr = b_rr.min(-e.log2());
            }
            rotate(&ctx, &mut ex, kc, &sh, &rot1, &x, 1, &mut z)?;
            if s == 0 {
                fnvs[0] = fnv(&z, &ex)?;
            }
            let out = dec.decrypt_slots(&ctx, &ex.compute, &enc, &z, Payload::Complex, Which::Dense)?.remove(0);
            let e = (0..n / 2).map(|j| (out[j].re - v[(j + 1) % (n / 2)].re).abs()).fold(0.0, f64::max);
            b_rot = b_rot.min(-e.log2());
        }
        println!(
            "| {lv} | {top} | {} | {:.2} | {t_rot:.3} | {t_mul:.3} | {t_res:.3} | {t_sc:.3} | {t_add:.3} | {t_rr:.3} | {b_mul:.2} | {b_rot:.2} | {b_rr:.2} | {:016x} | {:016x} | {:016x} | {:016x} |",
            top + 1,
            sf.log2(),
            fnvs[0],
            fnvs[1],
            fnvs[2],
            fnvs[3]
        );
        if queued > 1 && lined.len() >= 5 {
            println!("queued | {lv} | {top} | {} |", lined.iter().map(|t| format!("{t:.4}")).collect::<Vec<_>>().join(" | "));
        }
        lv += shape.unit;
    }
    if stress > 0 {
        println!("[stress] {wrong} wrong outputs in all");
        if wrong > 0 {
            return Err("words differ".into());
        }
    }
    Ok(())
}

pub fn cmd(args: &[String]) -> ExitCode {
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("[ops] error: {e}");
            ExitCode::FAILURE
        }
    }
}
