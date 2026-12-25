//! pc-kernels selftest (no dumps): every kernel of every built (word, ModMul) instantiation against host references
//! (exact u128 arithmetic), and the NTT throughput sweep.
//!
//! usage (GPU only through tools/gpu.sh): pc-kernels-selftest [--all | \<instance>...] [--no-bench] [--ring | --ring-only]
//! (`--ring`: also the ring-size tables of every built word, log n 10..17; needs feature `ring`). Each group of
//! checks gets an arena sized from its peak use (printed), PC_SELFTEST_ARENA_MIB=<MiB> overrides it; a full arena is
//! followed by another. `--dry`: every check on the host device, no GPU: buffers, tables, argument checks and arena
//! sizes are real, the launches fail and their words are not looked at.
#[path = "selftest/dev.rs"]
mod dev;
#[path = "selftest/host.rs"]
mod host;
#[cfg(feature = "ring")]
#[path = "selftest/ring.rs"]
mod ring;

use dev::{Ctx, Dev};
use host::*;
use pc_kernels::*;
use pc_cuda::{Compute, Device, Event, Stream};
use std::ffi::c_void;

struct TestResult {
    name: String,
    bad: u64,
    total: u64,
    note: String,
}

fn cmp(name: &str, got: &[u64], want: &[u64]) -> TestResult {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let bad = got.iter().zip(want).filter(|(a, b)| a != b).count() as u64;
    TestResult { name: name.into(), bad, total: got.len() as u64, note: String::new() }
}

/// `--dry`: no GPU, so a launch's CUDA error is expected; a negative code (arguments refused) is not.
static DRY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn dry() -> bool {
    DRY.load(std::sync::atomic::Ordering::Relaxed)
}

#[track_caller]
fn ck(rc: i32) {
    if dry() {
        assert!(rc >= 0, "launch refused its arguments: {rc}");
        return;
    }
    assert!(rc == 0, "launch returned {rc}");
    if let Err(e) = pc_cuda::error::last_error("selftest launch") {
        panic!("{e}");
    }
}

fn prime_table(primes: &[u64], word_bits: u32) -> Vec<u64> {
    primes
        .iter()
        .flat_map(|&p| {
            let c = PrimeConst::new(p, word_bits);
            [c.p, c.mu_lo, c.mu_hi, c.neal_mu, c.bits as u64 | ((c.word_bits as u64) << 32), c.mont_pinv, c.mont_r2, c.split]
        })
        .collect()
}

struct Ntt<'a> {
    fw: Dev<'a>,
    fws: Dev<'a>,
    iw: Dev<'a>,
    iws: Dev<'a>,
    ninv: Dev<'a>,
    ninvs: Dev<'a>,
    w: Vec<Vec<u64>>,
}

struct Setup<'a> {
    ctx: Ctx<'a>,
    t: &'static KernelTable,
    inst: Instance,
    wbits: u32,
    primes: Vec<u64>,
    pr: Dev<'a>,
    ntt: Option<Ntt<'a>>,
    rng: Rng,
}

impl<'a> Setup<'a> {
    fn s(&self) -> CudaStream {
        self.ctx.s.raw()
    }
    fn pr(&self) -> *const PrimeConst {
        self.pr.c() as *const PrimeConst
    }
    fn p(&self, id: usize) -> u64 {
        self.primes[id]
    }
    fn ntt_args(&self, base: *mut c_void, roff: &Dev, rprime: &Dev, nrows: usize) -> NttArgs {
        let t = self.ntt.as_ref().expect("NTT tables");
        let lazy = match self.wbits == 32 {
            true if self.primes.iter().all(|&p| p < 1 << 28) => 2,
            true if self.primes.iter().all(|&p| p < 1 << 30) => 1,
            _ => 0,
        };
        NttArgs {
            base,
            roff: roff.c() as *const u32,
            rprime: rprime.c() as *const i32,
            fw: t.fw.c(),
            fws: t.fws.c(),
            iw: t.iw.c(),
            iws: t.iws.c(),
            ninv: t.ninv.c(),
            ninvs: t.ninvs.c(),
            pr: self.pr(),
            nrows: nrows as i32,
            chunk: 128,
            lazy,
            ..Default::default()
        }
    }
    /// rows of `nrows` limbs of prime ids pid(row) per slot of a buffer of 8-row slots
    fn rows(&self, list: &[(u32, i32)]) -> (Dev<'a>, Dev<'a>) {
        let off: Vec<u32> = list.iter().map(|r| r.0).collect();
        let pid: Vec<i32> = list.iter().map(|r| r.1).collect();
        (self.ctx.up32(&off), self.ctx.up_i32(&pid))
    }
    /// random residues for `nslots` 8-row slots (row r of a slot < prime r)
    fn rand_slots(&mut self, nslots: usize) -> Vec<u64> {
        let mut v = vec![0u64; nslots * 8 * N];
        for (i, x) in v.iter_mut().enumerate() {
            let p = self.primes[(i / N) % 8];
            *x = self.rng.below(p);
        }
        v
    }
    fn per_row(&mut self, bound2: bool) -> Vec<u64> {
        (0..8).map(|r| self.rng.below(if bound2 { 2 * self.primes[r] } else { self.primes[r] })).collect()
    }
    fn shoup_row(&self, v: &[u64]) -> Vec<u64> {
        v.iter().enumerate().map(|(r, &x)| shoup(x, self.primes[r % 8], self.wbits)).collect()
    }
}

// ================================================================================================ NTT
fn t_ntt(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let host_in = st.rand_slots(1);
    let host16 = st.rand_slots(2);
    let mut buf = st.ctx.up(&host_in);
    let list: Vec<(u32, i32)> = (0..8).map(|i| (i, i as i32)).collect();
    let (ro, rp) = st.rows(&list);
    let w = &st.ntt.as_ref().unwrap().w;
    let mut want = host_in.clone();
    for i in 0..8 {
        ntt_ref(&mut want[i * N..(i + 1) * N], &w[i], st.primes[i]);
    }
    // the lazy butterflies (when the primes allow them) and the reduced ones
    let a = st.ntt_args(buf.p(), &ro, &rp, 8);
    for lazy in (0..=a.lazy).rev() {
        let a = NttArgs { lazy, ..a };
        buf.write(&st.ctx, &host_in);
        ck(unsafe { (st.t.ntt_fwd)(&a, st.s()) });
        out.push(cmp(&format!("ntt.fwd vs host (lazy {lazy})"), &buf.read(&st.ctx), &want));
        ck(unsafe { (st.t.ntt_inv)(&a, st.s()) });
        out.push(cmp(&format!("ntt.inv(fwd(x)) == x (lazy {lazy})"), &buf.read(&st.ctx), &host_in));
    }
    // 16 rows (two 8-row slots, primes repeating): chunks above COLS8_MAX run the 16-column passes
    let mut buf16 = st.ctx.up(&host16);
    let list16: Vec<(u32, i32)> = (0..16).map(|i| (i, (i % 8) as i32)).collect();
    let (ro16, rp16) = st.rows(&list16);
    let mut want16 = host16.clone();
    for i in 0..16 {
        ntt_ref(&mut want16[i * N..(i + 1) * N], &w[i % 8], st.primes[i % 8]);
    }
    let a16 = st.ntt_args(buf16.p(), &ro16, &rp16, 16);
    for lazy in (0..=a16.lazy).rev() {
        let a = NttArgs { lazy, ..a16 };
        buf16.write(&st.ctx, &host16);
        ck(unsafe { (st.t.ntt_fwd)(&a, st.s()) });
        out.push(cmp(&format!("ntt.fwd vs host, 16 rows (lazy {lazy})"), &buf16.read(&st.ctx), &want16));
        ck(unsafe { (st.t.ntt_inv)(&a, st.s()) });
        out.push(cmp(&format!("ntt.inv(fwd(x)) == x, 16 rows (lazy {lazy})"), &buf16.read(&st.ctx), &host16));
    }
    // ABI 17: the inverse with a per-row last-pass scale (es / ess by row, in place of N^-1): inv(fwd(x)) = x * c_i
    let c: Vec<u64> = (0..16).map(|i| st.rng.below(st.primes[i % 8])).collect();
    let c_h: Vec<u64> = (0..16).map(|i| mulmod(invmod(N as u64 % st.primes[i % 8], st.primes[i % 8]), c[i], st.primes[i % 8])).collect();
    let cs_h: Vec<u64> = (0..16).map(|i| shoup(c_h[i], st.primes[i % 8], st.wbits)).collect();
    let (cd, csd) = (st.ctx.up(&c_h), st.ctx.up(&cs_h));
    let want_c: Vec<u64> = (0..16 * N).map(|e| mulmod(host16[e], c[e / N], st.primes[(e / N) % 8])).collect();
    for (lazy, chunk) in [(a16.lazy, 0), (0, 0), (a16.lazy, 5)] {
        let a = NttArgs { lazy, chunk, ..a16 };
        buf16.write(&st.ctx, &host16);
        ck(unsafe { (st.t.ntt_fwd)(&a, st.s()) });
        let a = NttArgs { es: cd.c(), ess: csd.c(), ..a };
        ck(unsafe { (st.t.ntt_inv)(&a, st.s()) });
        out.push(cmp(&format!("ntt.inv row-scaled (fwd(x)) == x c_i, 16 rows (lazy {lazy}, chunk {chunk})"), &buf16.read(&st.ctx), &want_c));
    }
    out
}

/// The lazy NTT at the edge of its range (u32): 8 primes just below 2^30 (lazy 1: words up to 4p - 1 < 2^32 between
/// stages), edge inputs (p - 1, 0, 1) and uniform ones; in place lazy and reduced vs the host, the out-of-place first
/// pass summing two sources (soff / snum), and epilogue 1 (eout = (ex - v) es) vs the host.
fn t_ntt_wide(st: &mut Setup) -> Vec<TestResult> {
    t_ntt_edge(st, 30, 1)
}
/// t_ntt_wide at lazy 2's edge: 8 primes just below 2^28 (forward words up to 16p - 1 < 2^32 between stages).
fn t_ntt_wide28(st: &mut Setup) -> Vec<TestResult> {
    t_ntt_edge(st, 28, 2)
}
fn t_ntt_edge(st: &mut Setup, bits: u32, lz: i32) -> Vec<TestResult> {
    let primes = ntt_primes(bits, 8);
    let wbits = st.wbits;
    let mut tabs = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut ws = Vec::new();
    for &p in &primes {
        let psi = psi_of(p, &mut st.rng);
        let (w, i) = twiddles(p, psi);
        tabs.1.extend(w.iter().map(|&x| shoup(x, p, wbits)));
        tabs.3.extend(i.iter().map(|&x| shoup(x, p, wbits)));
        tabs.0.extend(&w);
        tabs.2.extend(&i);
        let ni = invmod(N as u64 % p, p);
        tabs.4.push(ni);
        tabs.5.push(shoup(ni, p, wbits));
        ws.push(w);
    }
    let ctx = &st.ctx;
    let (fw, fws, iw, iws, ninv, ninvs) = (ctx.up(&tabs.0), ctx.up(&tabs.1), ctx.up(&tabs.2), ctx.up(&tabs.3), ctx.up(&tabs.4), ctx.up(&tabs.5));
    let pr = ctx.up_wb(&prime_table(&primes, wbits), 8);
    let rand = |rng: &mut Rng| -> Vec<u64> {
        (0..8 * N)
            .map(|i| {
                let p = primes[i / N];
                match i % N {
                    0..=7 => p - 1,
                    8..=11 => 0,
                    12..=15 => 1,
                    _ => rng.below(p),
                }
            })
            .collect()
    };
    let (x0, x1, xe) = (rand(&mut st.rng), rand(&mut st.rng), rand(&mut st.rng));
    let s: Vec<u64> = primes.iter().map(|&p| st.rng.below(p)).collect();
    let ss: Vec<u64> = s.iter().zip(&primes).map(|(&v, &p)| shoup(v, p, wbits)).collect();
    let ctx = &st.ctx;
    let mut want = x0.clone();
    for i in 0..8 {
        ntt_ref(&mut want[i * N..(i + 1) * N], &ws[i], primes[i]);
    }
    let list: Vec<u32> = (0..8).collect();
    let pid: Vec<i32> = (0..8).collect();
    let (ro, rp) = (ctx.up32(&list), ctx.up_i32(&pid));
    let mut buf = ctx.up(&x0);
    let args = NttArgs {
        base: buf.p(),
        roff: ro.c() as *const u32,
        rprime: rp.c() as *const i32,
        fw: fw.c(),
        fws: fws.c(),
        iw: iw.c(),
        iws: iws.c(),
        ninv: ninv.c(),
        ninvs: ninvs.c(),
        pr: pr.c() as *const PrimeConst,
        nrows: 8,
        chunk: 128,
        ..Default::default()
    };
    let mut out = Vec::new();
    for lazy in (0..=lz).rev() {
        let a = NttArgs { lazy, ..args };
        buf.write(ctx, &x0);
        ck(unsafe { (st.t.ntt_fwd)(&a, st.s()) });
        out.push(cmp(&format!("ntt.fwd vs host, primes < 2^{bits} (lazy {lazy})"), &buf.read(ctx), &want));
        ck(unsafe { (st.t.ntt_inv)(&a, st.s()) });
        out.push(cmp(&format!("ntt.inv(fwd(x)) == x, primes < 2^{bits} (lazy {lazy})"), &buf.read(ctx), &x0));
    }
    // 64 rows: the column passes of larger chunks (PC_TUNE_COLS8_MAX, PC_TUNE_NTT_FP)
    {
        let x: Vec<u64> = (0..64 * N).map(|i| if i % 5 == 0 { primes[i / N % 8] - 1 - (i % 3) as u64 } else { x0[(i + i / (8 * N)) % (8 * N)] % primes[i / N % 8] }).collect();
        let mut want = x.clone();
        for i in 0..64 {
            ntt_ref(&mut want[i * N..(i + 1) * N], &ws[i % 8], primes[i % 8]);
        }
        let (ro, rp) = (ctx.up32(&(0..64).collect::<Vec<u32>>()), ctx.up_i32(&(0..64).map(|i| i % 8).collect::<Vec<i32>>()));
        let b = ctx.up(&x);
        let a = NttArgs { base: b.p(), roff: ro.c() as *const u32, rprime: rp.c() as *const i32, nrows: 64, lazy: lz, ..args };
        ck(unsafe { (st.t.ntt_fwd)(&a, st.s()) });
        out.push(cmp(&format!("ntt.fwd vs host, 64 rows, primes < 2^{bits} (lazy {lz})"), &b.read(ctx), &want));
        ck(unsafe { (st.t.ntt_inv)(&a, st.s()) });
        out.push(cmp(&format!("ntt.inv(fwd(x)) == x, 64 rows, primes < 2^{bits} (lazy {lz})"), &b.read(ctx), &x));
    }
    // two halves of 8 rows with the same primes (NTT_HALVES, PC_TUNE_NTT_PAIR; PC_TUNE_PDL_MORE): out of place with two sources
    // summed and the ModDown epilogue, then the inverse
    if lz == 2 {
        let mut x: Vec<u64> = x0.iter().chain(&x1).copied().collect();
        x.extend(&xe);
        x.extend(&x0);
        let sum: Vec<u64> = (0..16 * N).map(|i| (x[i] + x[16 * N + i]) % primes[i / N % 8]).collect();
        let mut v = sum.clone();
        for i in 0..16 {
            ntt_ref(&mut v[i * N..(i + 1) * N], &ws[i % 8], primes[i % 8]);
        }
        let (ro, rp) = (ctx.up32(&(0..16).collect::<Vec<u32>>()), ctx.up_i32(&(0..16).map(|i| i % 8).collect::<Vec<i32>>()));
        let (sd, b, eo, esd, essd) = (ctx.up(&x), ctx.zeros(16 * N), ctx.zeros(16 * N), ctx.up(&s), ctx.up(&ss));
        let a = NttArgs { base: b.p(), roff: ro.c() as *const u32, rprime: rp.c() as *const i32, nrows: 16, lazy: 2 | NTT_HALVES, ..args };
        let f = NttArgs { src: sd.c(), soff: ro.c() as *const u32, snum: 2, sstride: (16 * N) as u64, ..a };
        ck(unsafe { (st.t.ntt_fwd)(&f, st.s()) });
        out.push(cmp("ntt.fwd vs host, two halves with the same primes, 2 sources", &b.read(ctx), &v));
        ck(unsafe { (st.t.ntt_inv)(&a, st.s()) });
        out.push(cmp("ntt.inv(fwd(x)) == x, two halves with the same primes", &b.read(ctx), &sum));
        let e = NttArgs { eout: eo.p(), ex: sd.c(), es: esd.c(), ess: essd.c(), epi: ntt_epi::SUB_MUL, ..f };
        ck(unsafe { (st.t.ntt_fwd)(&e, st.s()) });
        let want_e: Vec<u64> = (0..16 * N).map(|i| { let p = primes[i / N % 8]; mulmod((x[i] + p - v[i]) % p, s[i / N % 8], p) }).collect();
        out.push(cmp("ntt.fwd epilogue, two halves with the same primes", &eo.read(ctx), &want_e));
    }
    // out of place: the first pass reads the sum of x0 and x1 (sources 8 rows apart), the transform lands in buf
    let mut both = x0.clone();
    both.extend(&x1);
    let src = ctx.up(&both);
    let mut want_s: Vec<u64> = (0..8 * N).map(|i| (x0[i] + x1[i]) % primes[i / N]).collect();
    for i in 0..8 {
        ntt_ref(&mut want_s[i * N..(i + 1) * N], &ws[i], primes[i]);
    }
    let a = NttArgs { lazy: lz, src: src.c(), soff: ro.c() as *const u32, snum: 2, sstride: (8 * N) as u64, ..args };
    buf.write(ctx, &vec![0u64; 8 * N]);
    ck(unsafe { (st.t.ntt_fwd)(&a, st.s()) });
    out.push(cmp(&format!("ntt.fwd out of place, 2 sources summed, primes < 2^{bits} (lazy {lz})"), &buf.read(ctx), &want_s));
    // epilogue 1: eout = (ex - NTT(x0)) es
    let (exd, eo, esd, essd) = (ctx.up(&xe), ctx.zeros(8 * N), ctx.up(&s), ctx.up(&ss));
    let a = NttArgs { lazy: lz, eout: eo.p(), ex: exd.c(), es: esd.c(), ess: essd.c(), epi: ntt_epi::SUB_MUL, ..args };
    buf.write(ctx, &x0);
    ck(unsafe { (st.t.ntt_fwd)(&a, st.s()) });
    let want_e: Vec<u64> = (0..8 * N).map(|i| mulmod((xe[i] + primes[i / N] - want[i]) % primes[i / N], s[i / N], primes[i / N])).collect();
    out.push(cmp(&format!("ntt.fwd epilogue (ex - v) es, primes < 2^{bits} (lazy {lz})"), &eo.read(ctx), &want_e));
    out
}

// ================================================================================================ BConv
fn t_bconv(st: &mut Setup) -> Vec<TestResult> {
    let wb = st.ctx.wb;
    let src_h = st.rand_slots(1);
    let src = st.ctx.up(&src_h);
    // job 0: src rows 0..3 -> 5 targets (primes 3..8) at dst rows 0..5, plain
    // job 1: src rows 4..8 (src_off 4) -> 4 targets (primes 0..4) at dst rows 5..9 (dst_off 5), exact
    struct J {
        src_off: usize,
        dst_off: usize,
        sp: Vec<usize>,
        tp: Vec<usize>,
        exact: bool,
    }
    let jobs_h = [
        J { src_off: 0, dst_off: 0, sp: vec![0, 1, 2], tp: vec![3, 4, 5, 6, 7], exact: false },
        J { src_off: 4, dst_off: 5, sp: vec![4, 5, 6, 7], tp: vec![0, 1, 2, 3], exact: true },
    ];
    let mut pool: Vec<u64> = Vec::new();
    let mut jobs = Vec::new();
    let mut want = vec![0u64; 9 * N];
    // the sources times their pre factors (the prescaled jobs' input: ABI 17)
    let mut src_pre = src_h.clone();
    for j in &jobs_h {
        let (ns, nt) = (j.sp.len(), j.tp.len());
        let off = pool.len();
        let pre: Vec<u64> = j.sp.iter().map(|&s| st.rng.below(st.p(s))).collect();
        for (i, &s) in j.sp.iter().enumerate() {
            for idx in 0..N {
                src_pre[(j.src_off + i) * N + idx] = mulmod(src_h[(j.src_off + i) * N + idx], pre[i], st.p(s));
            }
        }
        let m: Vec<Vec<u64>> = j.sp.iter().map(|_| j.tp.iter().map(|&t| st.rng.below(st.p(t))).collect()).collect();
        let rb: Vec<f64> = j.sp.iter().map(|&s| 1.0 / st.p(s) as f64).collect();
        let bmod: Vec<u64> = j.tp.iter().map(|&t| st.rng.below(st.p(t))).collect();
        pool.extend((0..ns).map(|i| i as u64));
        pool.extend(j.sp.iter().map(|&s| s as u64));
        pool.extend(&pre);
        pool.extend((0..nt).map(|i| i as u64));
        pool.extend(j.tp.iter().map(|&t| t as u64));
        for row in &m {
            pool.extend(row);
        }
        if j.exact {
            while (pool.len() * wb) % 8 != 0 {
                pool.push(0);
            }
            for &x in &rb {
                let bits = x.to_bits();
                match wb {
                    8 => pool.push(bits),
                    4 => pool.extend([bits & 0xFFFF_FFFF, bits >> 32]),
                    _ => pool.extend((0..4).map(|q| (bits >> (16 * q)) & 0xFFFF)),
                }
            }
            pool.extend(&bmod);
            // ABI 30: floor(2^59 / s_i) as u64, the first 8-byte aligned
            while (pool.len() * wb) % 8 != 0 {
                pool.push(0);
            }
            for c in j.sp.iter().map(|&s| st.p(s)).map(|b| (1u64 << 59) / b) {
                match wb {
                    8 => pool.push(c),
                    4 => pool.extend([c & 0xFFFF_FFFF, c >> 32]),
                    _ => pool.extend((0..4).map(|q| (c >> (16 * q)) & 0xFFFF)),
                }
            }
        }
        jobs.push(BconvJob {
            src_off: j.src_off as u32,
            dst_off: j.dst_off as u32,
            nsrc: ns as u32,
            ntgt: nt as u32,
            pool_off: off as u32,
            exact: j.exact as u32,
            prescaled: 0,
            split: 0,
        });
        for idx in 0..N {
            let y: Vec<u64> = (0..ns)
                .map(|i| mulmod(src_h[(j.src_off + i) * N + idx], pre[i], st.p(j.sp[i])))
                .collect();
            let mut v = 0.0f64;
            if j.exact {
                for i in 0..ns {
                    v = (y[i] as f64).mul_add(rb[i], v);
                }
            }
            let u = (v + 0.5).floor() as u64;
            for (k, &t) in j.tp.iter().enumerate() {
                let p = st.p(t);
                let acc: u128 = (0..ns).map(|i| y[i] as u128 * m[i][k] as u128).sum();
                let mut r = (acc % p as u128) as u64;
                if j.exact {
                    r = submod(r, mulmod(u % p, bmod[k], p), p);
                }
                want[(j.dst_off + k) * N + idx] = r;
            }
        }
    }
    let pool_d = st.ctx.up(&pool);
    let job_words: Vec<u32> = jobs
        .iter()
        .flat_map(|j| [j.src_off, j.dst_off, j.nsrc, j.ntgt, j.pool_off, j.exact, 0, 0])
        .collect();
    let jobs_d = st.ctx.up32(&job_words);
    let dst = st.ctx.zeros(9 * N);
    let a = BconvArgs {
        src: src.c(),
        dst: dst.p(),
        jobs: jobs_d.c() as *const BconvJob,
        pool: pool_d.c(),
        pr: st.pr(),
        njobs: 2,
        max_tgt: 5,
        kind: 0,
        pad: 0,
        hjobs: std::ptr::null(),
    };
    ck(unsafe { (st.t.bconv)(&a, st.s()) });
    let got = dst.read(&st.ctx);
    // the same jobs prescaled (the source rows hold x pre) and with the split reduction (plain jobs only)
    let flagged: Vec<u32> = jobs.iter().flat_map(|j| [j.src_off, j.dst_off, j.nsrc, j.ntgt, j.pool_off, j.exact, 1, 1]).collect();
    let jobs2 = st.ctx.up32(&flagged);
    let src2 = st.ctx.up(&src_pre);
    let dst2 = st.ctx.zeros(9 * N);
    let a2 = BconvArgs { src: src2.c(), dst: dst2.p(), jobs: jobs2.c() as *const BconvJob, ..a };
    ck(unsafe { (st.t.bconv)(&a2, st.s()) });
    let got2 = dst2.read(&st.ctx);
    vec![cmp("bconv (plain + exact HPS) vs host", &got, &want), cmp("bconv prescaled + split reduction vs host", &got2, &want)]
}

// ABI 20: bconv_wide, jobs of 40 sources (prime ids cycled over the 8 test primes; the formula, not a CRT) -> 20 and
// 12 targets, plain and exact, then prescaled with the split reduction (plain job only), vs host
fn t_bconv_wide(st: &mut Setup) -> Vec<TestResult> {
    if st.ctx.wb != 4 {
        return vec![];
    }
    let ns = 40usize;
    let sp: Vec<usize> = (0..ns).map(|i| i % 8).collect();
    let src_h: Vec<u64> = (0..ns * N).map(|x| st.rng.below(st.p(sp[x / N]))).collect();
    let src = st.ctx.up(&src_h);
    struct J {
        dst_off: usize,
        tp: Vec<usize>,
        exact: bool,
    }
    let jobs_h = [J { dst_off: 0, tp: (0..20).map(|t| (3 * t + 1) % 8).collect(), exact: false }, J { dst_off: 20, tp: (0..12).map(|t| (5 * t + 2) % 8).collect(), exact: true }];
    let ndst = 32;
    let mut pool: Vec<u64> = Vec::new();
    let mut jobs = Vec::new();
    let mut want = vec![0u64; ndst * N];
    let mut src_pre = src_h.clone();
    for j in &jobs_h {
        let nt = j.tp.len();
        let off = pool.len();
        let pre: Vec<u64> = sp.iter().map(|&q| st.rng.below(st.p(q))).collect();
        let m: Vec<Vec<u64>> = sp.iter().map(|_| j.tp.iter().map(|&t| st.rng.below(st.p(t))).collect()).collect();
        let rb: Vec<f64> = sp.iter().map(|&q| 1.0 / st.p(q) as f64).collect();
        let bmod: Vec<u64> = j.tp.iter().map(|&t| st.rng.below(st.p(t))).collect();
        pool.extend((0..ns).map(|i| i as u64));
        pool.extend(sp.iter().map(|&q| q as u64));
        pool.extend(&pre);
        pool.extend((0..nt).map(|i| i as u64));
        pool.extend(j.tp.iter().map(|&t| t as u64));
        for row in &m {
            pool.extend(row);
        }
        if j.exact {
            while (pool.len() * 4) % 8 != 0 {
                pool.push(0);
            }
            for &x in &rb {
                let bits = x.to_bits();
                pool.extend([bits & 0xFFFF_FFFF, bits >> 32]);
            }
            pool.extend(&bmod);
            // ABI 30: floor(2^59 / s_i) as u64, the first 8-byte aligned
            while pool.len() % 2 != 0 {
                pool.push(0);
            }
            for c in sp.iter().map(|&q| st.p(q)).map(|b| (1u64 << 59) / b) {
                pool.extend([c & 0xFFFF_FFFF, c >> 32]);
            }
        } else {
            for i in 0..ns {
                for idx in 0..N {
                    src_pre[i * N + idx] = mulmod(src_h[i * N + idx], pre[i], st.p(sp[i]));
                }
            }
        }
        jobs.push([0u32, j.dst_off as u32, ns as u32, nt as u32, off as u32, j.exact as u32]);
        for idx in 0..N {
            let y: Vec<u64> = (0..ns).map(|i| mulmod(src_h[i * N + idx], pre[i], st.p(sp[i]))).collect();
            let mut v = 0.0f64;
            if j.exact {
                for i in 0..ns {
                    v = (y[i] as f64).mul_add(rb[i], v);
                }
            }
            let u = (v + 0.5).floor() as u64;
            for (k, &t) in j.tp.iter().enumerate() {
                let p = st.p(t);
                let acc: u128 = (0..ns).map(|i| y[i] as u128 * m[i][k] as u128).sum();
                let mut r = (acc % p as u128) as u64;
                if j.exact {
                    r = submod(r, mulmod(u % p, bmod[k], p), p);
                }
                want[(j.dst_off + k) * N + idx] = r;
            }
        }
    }
    let pool_d = st.ctx.up(&pool);
    let words = |pre: u32| -> Vec<u32> { jobs.iter().flat_map(|j| [j[0], j[1], j[2], j[3], j[4], j[5], pre, pre]).collect() };
    let jobs_d = st.ctx.up32(&words(0));
    let dst = st.ctx.zeros(ndst * N);
    let a = BconvArgs { src: src.c(), dst: dst.p(), jobs: jobs_d.c() as *const BconvJob, pool: pool_d.c(), pr: st.pr(), njobs: 2, max_tgt: 20, kind: 0, pad: 0, hjobs: std::ptr::null() };
    ck(unsafe { (st.t.bconv_wide)(&a, st.s()) });
    let mut out = vec![cmp("bconv_wide 40 sources (plain + exact HPS) vs host", &dst.read(&st.ctx), &want)];
    // the plain job prescaled (rows hold x pre) with the split reduction
    let jobs2 = st.ctx.up32(&words(1)[..8]);
    let src2 = st.ctx.up(&src_pre);
    let dst2 = st.ctx.zeros(ndst * N);
    let a2 = BconvArgs { src: src2.c(), dst: dst2.p(), jobs: jobs2.c() as *const BconvJob, njobs: 1, ..a };
    ck(unsafe { (st.t.bconv_wide)(&a2, st.s()) });
    let got2 = dst2.read(&st.ctx);
    out.push(cmp("bconv_wide prescaled + split (plain job) vs host", &got2[..20 * N], &want[..20 * N]));
    out
}

/// Lean-chain-sized conversions (u32 words): 13 sources -> 26 targets (a full digit's ModUp, two target blocks), an
/// exact 15 -> 37 (the fused ModDown + rescale: P and two tops; more targets than one block's table), and exact 13 -> 23
/// and 14 -> 22 (an alternating region's ModDown from P, a one-prime fused ModDown + rescale), prescaled, with and
/// without the split reduction; the exact jobs also by their kind's kernel (ABI 21: the rounding by `exact_round`).
fn t_bconv_lean(st: &mut Setup) -> Vec<TestResult> {
    if st.ctx.wb != 4 {
        return Vec::new();
    }
    let src_h = st.rand_slots(2);
    // (sources: rows 0..ns, prime ids r % 8; targets: prime ids k % 8 at dst rows dst_off..; exact)
    let shapes = [(13usize, 26usize, 0usize, false), (15, 37, 26, true), (13, 23, 63, true), (14, 22, 86, true)];
    let ndst = 108;
    let mut pool: Vec<u64> = Vec::new();
    let mut words: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    let mut want = vec![0u64; ndst * N];
    let mut src_pre: Vec<Vec<u64>> = Vec::new();
    for &(ns, nt, dst_off, exact) in &shapes {
        let off = pool.len();
        let pre: Vec<u64> = (0..ns).map(|i| st.rng.below(st.p(i % 8))).collect();
        let m: Vec<Vec<u64>> = (0..ns).map(|_| (0..nt).map(|k| st.rng.below(st.p(k % 8))).collect()).collect();
        let rb: Vec<f64> = (0..ns).map(|i| 1.0 / st.p(i % 8) as f64).collect();
        let bmod: Vec<u64> = (0..nt).map(|k| st.rng.below(st.p(k % 8))).collect();
        pool.extend((0..ns).map(|i| i as u64));
        pool.extend((0..ns).map(|i| (i % 8) as u64));
        pool.extend(&pre);
        pool.extend((0..nt).map(|k| k as u64));
        pool.extend((0..nt).map(|k| (k % 8) as u64));
        for row in &m {
            pool.extend(row);
        }
        if exact {
            while pool.len() % 2 != 0 {
                pool.push(0);
            }
            for &x in &rb {
                pool.extend([x.to_bits() & 0xFFFF_FFFF, x.to_bits() >> 32]);
            }
            pool.extend(&bmod);
            // ABI 30: floor(2^59 / s_i) as u64, the first 8-byte aligned
            while pool.len() % 2 != 0 {
                pool.push(0);
            }
            for c in (0..ns).map(|i| st.p(i % 8)).map(|b| (1u64 << 59) / b) {
                pool.extend([c & 0xFFFF_FFFF, c >> 32]);
            }
        }
        let y: Vec<u64> = (0..ns * N).map(|e| mulmod(src_h[e], pre[e / N], st.p((e / N) % 8))).collect();
        for idx in 0..N {
            let mut v = 0.0f64;
            if exact {
                for (i, &r) in rb.iter().enumerate() {
                    v = (y[i * N + idx] as f64).mul_add(r, v);
                }
            }
            let u = (v + 0.5).floor() as u64;
            for k in 0..nt {
                let p = st.p(k % 8);
                let acc: u128 = (0..ns).map(|i| y[i * N + idx] as u128 * m[i][k] as u128).sum();
                let mut r = (acc % p as u128) as u64;
                if exact {
                    r = submod(r, mulmod(u % p, bmod[k], p), p);
                }
                want[(dst_off + k) * N + idx] = r;
            }
        }
        src_pre.push(y);
        for (split, w) in words.iter_mut().enumerate() {
            w.extend([0, dst_off as u32, ns as u32, nt as u32, off as u32, exact as u32, 1, split as u32]);
        }
    }
    let pool_d = st.ctx.up(&pool);
    let mut out = Vec::new();
    for by_kind in [false, true] {
        for (split, w) in words.iter().enumerate() {
            // one launch per job (each reads its own prescaled rows from row 0)
            let dst = st.ctx.zeros(ndst * N);
            for (j, sp) in src_pre.iter().enumerate() {
                let sd = st.ctx.up(sp);
                let jw = st.ctx.up32(&w[8 * j..8 * j + 8]);
                let kind = if by_kind && shapes[j].3 { shapes[j].0 as i32 } else { 0 };
                let a = BconvArgs { src: sd.c(), dst: dst.p(), jobs: jw.c() as *const BconvJob, pool: pool_d.c(), pr: st.pr(), njobs: 1, max_tgt: shapes[j].1 as i32, kind, pad: (split == 1 && st.ctx.wb == 4) as i32, hjobs: std::ptr::null() };
                ck(unsafe { (st.t.bconv)(&a, st.s()) });
            }
            let got = dst.read(&st.ctx);
            let name = format!(
                "bconv 13 -> 26, exact 15 -> 37, 13 -> 23, 14 -> 22, prescaled{}{} vs host",
                if split == 1 { " + split" } else { "" },
                if by_kind { ", exact jobs by kind" } else { "" }
            );
            out.push(cmp(&name, &got, &want));
        }
    }
    out
}

// ================================================================================================ element-wise
const RS: RowSet = RowSet { nq: 3, np: 2, qmax: 5, pad: 0 };
fn rs_rows(rs: RowSet) -> Vec<usize> {
    (0..rs.nq as usize).chain((rs.qmax as usize)..(rs.qmax + rs.np) as usize).collect()
}
/// K cts x 2 parts of 8-row slots
fn ctref(d: &Dev) -> PolyRef {
    PolyRef { base: d.p(), ct_stride: (16 * N) as u64, part_stride: (8 * N) as u64 }
}
fn idx(c: usize, part: usize, row: usize, i: usize) -> usize {
    ((c * 2 + part) * 8 + row) * N + i
}

fn t_ew(st: &mut Setup) -> Vec<TestResult> {
    let k = 2;
    let (ah, bh) = (st.rand_slots(2 * k), st.rand_slots(2 * k));
    let (a, b) = (st.ctx.up(&ah), st.ctx.up(&bh));
    let sc = st.per_row(false);
    let scs = st.shoup_row(&sc);
    let (scd, scsd) = (st.ctx.up(&sc), st.ctx.up(&scs));
    let mut out = Vec::new();
    let rows = rs_rows(RS);
    for (name, kind) in [("ew_add", 0), ("ew_sub", 1), ("ew_scale (zero P)", 2), ("ew_sub_mul", 3), ("ew_copy", 4)] {
        let o = st.ctx.zeros(2 * k * 8 * N);
        let args = EwArgs {
            out: ctref(&o),
            a: ctref(&a),
            b: ctref(&b),
            rs: RS,
            sc: scd.c(),
            scs: scsd.c(),
            pr: st.pr(),
            k: k as i32,
            nparts: 2,
            sub: (kind == 1) as i32,
            zero_p: (kind == 2) as i32,
        };
        let f = match kind {
            0 | 1 => st.t.ew_add,
            2 => st.t.ew_scale,
            3 => st.t.ew_sub_mul,
            _ => st.t.ew_copy,
        };
        ck(unsafe { f(&args, st.s()) });
        let mut want = vec![0u64; 2 * k * 8 * N];
        for c in 0..k {
            for part in 0..2 {
                for (y, &r) in rows.iter().enumerate() {
                    let p = st.p(r);
                    for i in 0..N {
                        let j = idx(c, part, r, i);
                        want[j] = match kind {
                            0 => addmod(ah[j], bh[j], p),
                            1 => submod(ah[j], bh[j], p),
                            2 => if y >= RS.nq as usize { 0 } else { mulmod(ah[j], sc[r], p) },
                            3 => mulmod(submod(ah[j], bh[j], p), sc[r], p),
                            _ => ah[j],
                        };
                    }
                }
            }
        }
        out.push(cmp(&format!("{name} vs host"), &o.read(&st.ctx), &want));
    }
    out
}

fn t_pt_dot(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let (k, bstep, gstep, npts, pt_prow) = (3usize, 3usize, 2usize, 5usize, 3usize);
    let rows = rs_rows(RS);
    let slot = 16 * N; // one ciphertext (2 parts x 8 rows)
    let roth = st.rand_slots(2 * k * bstep);
    let rot = st.ctx.up(&roth);
    for (enc, ptw, label) in [(0xFFFF_FFFFu32, N, "full"), (0x7F00_0001u32, N / 2, "compact")] {
        // diagonal d: 5 rows (Q rows 0..3 at their index, specials at pt_prow + (y - nq)), ptw words each
        let pth: Vec<Vec<u64>> = (0..npts)
            .map(|_| {
                (0..5 * ptw)
                    .map(|x| {
                        let prow = x / ptw;
                        let r = if prow < 3 { prow } else { RS.qmax as usize + prow - pt_prow };
                        st.rng.below(st.p(r))
                    })
                    .collect()
            })
            .collect();
        let ptd: Vec<Dev> = pth.iter().map(|v| st.ctx.up(v)).collect();
        let ptrs: Vec<*const c_void> = ptd.iter().map(|d| d.c()).collect();
        let ptsd = st.ctx.up_ptrs(&ptrs);
        let res = st.ctx.zeros(k * gstep * slot);
        let a = PtDotArgs {
            rot: PolyRef { base: rot.p(), ct_stride: (bstep * slot) as u64, part_stride: (8 * N) as u64 },
            res: PolyRef { base: res.p(), ct_stride: (gstep * slot) as u64, part_stride: (8 * N) as u64 },
            rot_stride: slot as u64,
            res_stride: slot as u64,
            pts: ptsd.c() as *const *const c_void,
            pr: st.pr(),
            rs: RS,
            npts: npts as i32,
            bstep: bstep as i32,
            gstep: gstep as i32,
            k: k as i32,
            ptw: ptw as i32,
            pt_prow: pt_prow as i32,
            enc,
            pad: 0,
        };
        ck(unsafe { (st.t.pt_dot)(&a, st.s()) });
        let mut want = vec![0u64; k * gstep * slot];
        for c in 0..k {
            for j in 0..gstep {
                for (y, &r) in rows.iter().enumerate() {
                    let p = st.p(r) as u128;
                    let prow = if y < 3 { y } else { pt_prow + y - 3 };
                    for part in 0..2 {
                        for i in 0..N {
                            let pi = if enc == 0xFFFF_FFFF { i } else { i >> 1 };
                            let mut s = 0u128;
                            for b in 0..bstep {
                                let d = bstep * j + b;
                                if d >= npts {
                                    break;
                                }
                                let x = roth[(c * bstep + b) * slot + part * 8 * N + r * N + i];
                                s += x as u128 * pth[d][prow * ptw + pi] as u128;
                            }
                            want[(c * gstep + j) * slot + part * 8 * N + r * N + i] = (s % p) as u64;
                        }
                    }
                }
            }
        }
        let got = res.read(&st.ctx);
        out.push(cmp(&format!("pt_dot ({label}) vs host"), &got, &want));
    }
    out
}

// ================================================================================================ EvalMod kernels
fn t_em(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let (k, n) = (2usize, 4usize);
    let tot = 2 * k * 8 * N;
    let h: Vec<Vec<u64>> = (0..6).map(|_| st.rand_slots(2 * k)).collect();
    let d: Vec<Dev> = h.iter().map(|v| st.ctx.up(v)).collect();
    let pr = st.pr();
    // tensor (2 pairs, accumulate into out = d[4]), d2 and coef written
    {
        let o = st.ctx.up(&h[4]);
        let mut d2 = st.ctx.zeros(tot);
        let coef = st.ctx.zeros(k * 8 * N);
        let a = TensorArgs {
            out: ctref(&o),
            d2: ctref(&d2),
            a0: ctref(&d[0]),
            b0: ctref(&d[1]),
            a1: ctref(&d[2]),
            b1: ctref(&d[3]),
            coef: coef.p(),
            coef_ct_stride: (8 * N) as u64,
            pr,
            npairs: 2,
            acc: 1,
            n: n as i32,
            k: k as i32,
            dbl: 0,
            acc_d2: 0,
        };
        ck(unsafe { (st.t.tensor)(&a, st.s()) });
        let mut wo = h[4].clone();
        let mut wd2 = vec![0u64; tot];
        let mut wc = vec![0u64; k * 8 * N];
        for c in 0..k {
            for r in 0..n {
                let p = st.p(r) as u128;
                for i in 0..N {
                    let g = |m: usize, part: usize| h[m][idx(c, part, r, i)] as u128;
                    let s0 = g(0, 0) * g(1, 0) + g(2, 0) * g(3, 0);
                    let s1 = g(0, 0) * g(1, 1) + g(0, 1) * g(1, 0) + g(2, 0) * g(3, 1) + g(2, 1) * g(3, 0);
                    let s2 = g(0, 1) * g(1, 1) + g(2, 1) * g(3, 1);
                    wo[idx(c, 0, r, i)] = ((s0 + g(4, 0)) % p) as u64;
                    wo[idx(c, 1, r, i)] = ((s1 + g(4, 1)) % p) as u64;
                    wd2[idx(c, 1, r, i)] = (s2 % p) as u64;
                    wc[(c * 8 + r) * N + i] = (s2 % p) as u64;
                }
            }
        }
        let go = o.read(&st.ctx);
        out.push(cmp("tensor (2 pairs, acc) vs host", &go, &wo));
        out.push(cmp("tensor d2 vs host", &d2.read(&st.ctx), &wd2));
        out.push(cmp("tensor coef vs host", &coef.read(&st.ctx), &wc));
        // acc_d2: the same launch again from out = h[4], d2 (holding the first launch's) accumulating too
        let mut o = o;
        o.write(&st.ctx, &h[4]);
        ck(unsafe { (st.t.tensor)(&TensorArgs { acc_d2: 1, ..a }, st.s()) });
        let wd2x: Vec<u64> = wd2.iter().enumerate().map(|(j, &x)| if (j / N) % 8 < n { (2 * x as u128 % st.p((j / N) % 8) as u128) as u64 } else { x }).collect();
        out.push(cmp("tensor acc_d2 (2 pairs, acc) vs host", &o.read(&st.ctx), &wo));
        out.push(cmp("tensor acc_d2 d2 vs host", &d2.read(&st.ctx), &wd2x));
        d2.write(&st.ctx, &wd2);
        // dbl: the same launch again from out = h[4], every output doubled
        o.write(&st.ctx, &h[4]);
        ck(unsafe { (st.t.tensor)(&TensorArgs { dbl: 1, ..a }, st.s()) });
        // rows n.. are not the launch's: kept
        let pz: Vec<u64> = (0..8).map(|r| st.p(r)).collect();
        let two = |v: &[u64]| -> Vec<u64> {
            v.iter().enumerate().map(|(j, &x)| if (j / N) % 8 < n { (2 * x) % pz[(j / N) % 8] } else { x }).collect()
        };
        out.push(cmp("tensor dbl (2 pairs, acc) vs host", &o.read(&st.ctx), &two(&wo)));
        out.push(cmp("tensor dbl d2 vs host", &d2.read(&st.ctx), &two(&wd2)));
        out.push(cmp("tensor dbl coef vs host", &coef.read(&st.ctx), &two(&wc)));
        // tensor_y (ABI 19): the dbl launch with (c0, c1) -+= c[row] y (y = h5) in the same pass, d2 as before
        let yc = st.per_row(false);
        let ycs = st.shoup_row(&yc);
        let (ycd, ycsd) = (st.ctx.up(&yc), st.ctx.up(&ycs));
        for sub in [0, 1] {
            o.write(&st.ctx, &h[4]);
            let ya = TensorYArgs { t: TensorArgs { dbl: 1, ..a }, y: ctref(&d[5]), c: ycd.c(), cs: ycsd.c(), sub, pad: 0 };
            ck(unsafe { (st.t.tensor_y)(&ya, st.s()) });
            let mut wy = two(&wo);
            for c in 0..k {
                for part in 0..2 {
                    for r in 0..n {
                        let p = st.p(r);
                        for i in 0..N {
                            let j = idx(c, part, r, i);
                            let m = mulmod(h[5][j], yc[r], p);
                            wy[j] = if sub == 1 { submod(wy[j], m, p) } else { addmod(wy[j], m, p) };
                        }
                    }
                }
            }
            out.push(cmp(&format!("tensor_y (dbl, sub {sub}) vs host"), &o.read(&st.ctx), &wy));
            out.push(cmp(&format!("tensor_y d2 (sub {sub}) vs host"), &d2.read(&st.ctx), &two(&wd2)));
        }
    }
    // md_epilogue (dbl, k), wsum (3 sources), add_const, mul_table
    {
        let binv = st.per_row(false);
        let binvs = st.shoup_row(&binv);
        let kc = st.per_row(true);
        let (bd, bsd, kd) = (st.ctx.up(&binv), st.ctx.up(&binvs), st.ctx.up(&kc));
        let o = st.ctx.up(&h[4]);
        let a = MdEpiArgs {
            dst: ctref(&o),
            x: ctref(&d[0]),
            t: ctref(&d[1]),
            binv: bd.c(),
            binvs: bsd.c(),
            k: kd.c(),
            pr,
            dbl: 1,
            n: n as i32,
            kk: k as i32,
            pad: 0,
        };
        ck(unsafe { (st.t.md_epilogue)(&a, st.s()) });
        let mut w = h[4].clone();
        for c in 0..k {
            for part in 0..2 {
                for r in 0..n {
                    let p = st.p(r);
                    for i in 0..N {
                        let j = idx(c, part, r, i);
                        let v = mulmod(submod(h[0][j], h[1][j], p), binv[r], p);
                        let mut x = addmod(h[4][j], v, p);
                        x = addmod(x, x, p);
                        if part == 0 {
                            x = addmod(x, kc[r] % p, p);
                        }
                        w[j] = x;
                    }
                }
            }
        }
        out.push(cmp("md_epilogue (dbl, k) vs host", &o.read(&st.ctx), &w));
        // md_epilogue_to (ABI 7): out = h5 +- (h0 - h1) binv
        for sub in [0, 1] {
            let o5 = st.ctx.zeros(tot);
            let at = MdEpiToArgs { m: MdEpiArgs { dst: ctref(&o5), ..a }, a: ctref(&d[5]), sub, pad: 0 };
            ck(unsafe { (st.t.md_epilogue_to)(&at, st.s()) });
            let mut w5 = vec![0u64; tot];
            for c in 0..k {
                for part in 0..2 {
                    for r in 0..n {
                        let p = st.p(r);
                        for i in 0..N {
                            let j = idx(c, part, r, i);
                            let v = mulmod(submod(h[0][j], h[1][j], p), binv[r], p);
                            w5[j] = if sub == 1 { submod(h[5][j], v, p) } else { addmod(h[5][j], v, p) };
                        }
                    }
                }
            }
            out.push(cmp(&format!("md_epilogue_to (sub {sub}) vs host"), &o5.read(&st.ctx), &w5));
        }

        let wv: Vec<u64> = (0..3 * 8).map(|x| st.rng.below(st.p(x % 8))).collect();
        let wsv = st.shoup_row(&wv);
        let (wd, wsd) = (st.ctx.up(&wv), st.ctx.up(&wsv));
        let o2 = st.ctx.zeros(tot);
        let mut src = [PolyRef::default(); 8];
        for j in 0..3 {
            src[j] = ctref(&d[j]);
        }
        let a = WsumArgs { out: ctref(&o2), src, w: wd.c(), ws: wsd.c(), pr, nsrc: 3, rowstride: 8, n: n as i32, k: k as i32 };
        ck(unsafe { (st.t.wsum)(&a, st.s()) });
        let mut w = vec![0u64; tot];
        for c in 0..k {
            for part in 0..2 {
                for r in 0..n {
                    let p = st.p(r);
                    for i in 0..N {
                        let j = idx(c, part, r, i);
                        w[j] = (0..3).fold(0, |s, q| addmod(s, mulmod(h[q][j], wv[q * 8 + r], p), p));
                    }
                }
            }
        }
        out.push(cmp("wsum (3 sources) vs host", &o2.read(&st.ctx), &w));
        // wsum_k (ABI 7) == wsum + add_const on part 0
        let o4 = st.ctx.zeros(tot);
        let ak = WsumKArgs { w: WsumArgs { out: ctref(&o4), ..a }, k: kd.c() };
        ck(unsafe { (st.t.wsum_k)(&ak, st.s()) });
        for c in 0..k {
            for r in 0..n {
                let p = st.p(r);
                for i in 0..N {
                    let j = idx(c, 0, r, i);
                    w[j] = addmod(w[j], kc[r] % p, p);
                }
            }
        }
        out.push(cmp("wsum_k (wsum + add_const) vs host", &o4.read(&st.ctx), &w));
        // wsum_multi (ABI 19): 3 outputs over 4 sources (rows n, n, n - 1; the second without k) == their own wsum_k
        {
            let nsrc = 4;
            let wm: Vec<Vec<u64>> = (0..3).map(|_| (0..nsrc * 8).map(|x| st.rng.below(st.p(x % 8))).collect()).collect();
            let wms: Vec<Vec<u64>> = wm.iter().map(|v| st.shoup_row(v)).collect();
            let wmd: Vec<(Dev, Dev)> = wm.iter().zip(&wms).map(|(v, s)| (st.ctx.up(v), st.ctx.up(s))).collect();
            let outs: Vec<Dev> = (0..3).map(|_| st.ctx.up(&h[5])).collect();
            let rows = [n, n, n - 1];
            let mut src = [PolyRef::default(); 8];
            for j in 0..nsrc {
                src[j] = ctref(&d[j]);
            }
            let mut am = WsumMultiArgs {
                out: [PolyRef::default(); 3],
                src,
                w: [std::ptr::null(); 3],
                ws: [std::ptr::null(); 3],
                k: [kd.c(), std::ptr::null(), kd.c()],
                pr,
                nout: 3,
                nsrc: nsrc as i32,
                rowstride: 8,
                k_cts: k as i32,
                n: [rows[0] as i32, rows[1] as i32, rows[2] as i32],
                nmax: n as i32,
            };
            for m in 0..3 {
                am.out[m] = ctref(&outs[m]);
                am.w[m] = wmd[m].0.c();
                am.ws[m] = wmd[m].1.c();
            }
            ck(unsafe { (st.t.wsum_multi)(&am, st.s()) });
            for m in 0..3 {
                let mut w = h[5].clone();
                for c in 0..k {
                    for part in 0..2 {
                        for r in 0..rows[m] {
                            let p = st.p(r);
                            for i in 0..N {
                                let j = idx(c, part, r, i);
                                let mut x = (0..nsrc).fold(0, |s, q| addmod(s, mulmod(h[q][j], wm[m][q * 8 + r], p), p));
                                if part == 0 && m != 1 {
                                    x = addmod(x, kc[r] % p, p);
                                }
                                w[j] = x;
                            }
                        }
                    }
                }
                out.push(cmp(&format!("wsum_multi output {m} (rows {}) vs host", rows[m]), &outs[m].read(&st.ctx), &w));
            }
        }

        let o3 = st.ctx.up(&h[5]);
        let a = AddConstArgs { x: ctref(&o3), k: kd.c(), pr, n: n as i32, kk: k as i32 };
        ck(unsafe { (st.t.add_const)(&a, st.s()) });
        let mut w = h[5].clone();
        for c in 0..k {
            for r in 0..n {
                let p = st.p(r);
                for i in 0..N {
                    let j = idx(c, 0, r, i);
                    w[j] = addmod(h[5][j], kc[r] % p, p);
                }
            }
        }
        out.push(cmp("add_const vs host", &o3.read(&st.ctx), &w));

        let tb: Vec<u64> = (0..8 * N).map(|x| st.rng.below(st.p(x / N))).collect();
        let td = st.ctx.up(&tb);
        let o4 = st.ctx.zeros(tot);
        let a = MulTableArgs { out: ctref(&o4), inp: ctref(&d[0]), t: td.c(), pr, n: n as i32, k: k as i32 };
        ck(unsafe { (st.t.mul_table)(&a, st.s()) });
        let mut w = vec![0u64; tot];
        for c in 0..k {
            for part in 0..2 {
                for r in 0..n {
                    for i in 0..N {
                        let j = idx(c, part, r, i);
                        w[j] = mulmod(h[0][j], tb[r * N + i], st.p(r));
                    }
                }
            }
        }
        let g4 = o4.read(&st.ctx);
        out.push(cmp("mul_table vs host", &g4, &w));

        // ABI 18: mul_add_n = y + sum_j x_j t_j over 5 terms (x from d[0..5], t five tables), lazy and per term, with
        // y (in place: y = out) and without
        let tbs: Vec<Vec<u64>> = (0..5).map(|_| (0..8 * N).map(|x| st.rng.below(st.p(x / N))).collect()).collect();
        let tds: Vec<Dev> = tbs.iter().map(|v| st.ctx.up(v)).collect();
        for (lazy, with_y) in [(1, true), (0, true), (1, false), (0, false)] {
            let o5 = if with_y { st.ctx.up(&h[5]) } else { st.ctx.zeros(tot) };
            let mut a = MulAddNArgs { out: ctref(&o5), y: if with_y { ctref(&o5) } else { PolyRef::default() }, pr, n: n as i32, k: k as i32, nterm: 5, lazy, ..Default::default() };
            for j in 0..5 {
                a.x[j] = ctref(&d[j]);
                a.t[j] = tds[j].c();
            }
            ck(unsafe { (st.t.mul_add_n)(&a, st.s()) });
            let mut w = vec![0u64; tot];
            for c in 0..k {
                for part in 0..2 {
                    for r in 0..n {
                        let p = st.p(r);
                        for i in 0..N {
                            let jj = idx(c, part, r, i);
                            let mut v = if with_y { h[5][jj] % p } else { 0 };
                            for j in 0..5 {
                                v = addmod(v, mulmod(h[j][jj], tbs[j][r * N + i], p), p);
                            }
                            w[jj] = v;
                        }
                    }
                }
            }
            let g5 = o5.read(&st.ctx);
            let mask = |v: &[u64]| -> Vec<u64> { (0..k).flat_map(|c| (0..2).flat_map(move |part| (0..n).map(move |r| idx(c, part, r, 0)))).flat_map(|j| v[j..j + N].to_vec()).collect() };
            out.push(cmp(&format!("mul_add_n (5 terms, lazy {lazy}, y {with_y}) vs host"), &mask(&g5), &mask(&w)));
        }
    }
    out
}

/// General ModMul product over the strategy's whole prime range (mul_table on a dedicated prime table).
fn t_mul_range(st: &mut Setup) -> Vec<TestResult> {
    let bits: Vec<u32> = match (st.wbits, st.inst.mm()) {
        (16, _) => vec![10, 11, 12, 13, 14, 15, 15, 14],
        (32, 1) => vec![24, 26, 27, 28, 29, 30, 30, 29],
        (32, _) => vec![24, 27, 28, 29, 30, 31, 31, 30],
        _ => vec![30, 40, 50, 55, 59, 60, 61, 62],
    };
    let primes: Vec<u64> = bits.iter().enumerate().map(|(i, &b)| plain_primes(b, 1 + i % 2)[i % 2]).collect();
    let prt = st.ctx.up_wb(&prime_table(&primes, st.wbits), 8);
    let mut inp = vec![0u64; 8 * N];
    let mut tb = vec![0u64; 8 * N];
    for r in 0..8 {
        let p = primes[r];
        for i in 0..N {
            // edge values first, then uniform
            let e = [p - 1, p - 2, 1, 0, p / 2, p / 2 + 1];
            inp[r * N + i] = if i < 36 { e[i % 6] } else { st.rng.below(p) };
            tb[r * N + i] = if i < 36 { e[i / 6] } else { st.rng.below(p) };
        }
    }
    let (ind, td) = (st.ctx.up(&inp), st.ctx.up(&tb));
    let o = st.ctx.zeros(8 * N);
    let pref = |d: &Dev| PolyRef { base: d.p(), ct_stride: 0, part_stride: 0 };
    // n = 8 rows, K = 1 (both "parts" alias part 0: part_stride 0)
    let a = MulTableArgs { out: pref(&o), inp: pref(&ind), t: td.c(), pr: prt.c() as *const PrimeConst, n: 8, k: 1 };
    ck(unsafe { (st.t.mul_table)(&a, st.s()) });
    let want: Vec<u64> = (0..8 * N).map(|j| mulmod(inp[j], tb[j], primes[j / N])).collect();
    let mut r = cmp("ModMul over the prime range vs host", &o.read(&st.ctx), &want);
    r.note = format!("bits {bits:?}");
    vec![r]
}

// ================================================================================================ key switching
struct KsGeo {
    nq: usize,
    rows: Vec<u32>,
    digit_of: Vec<i32>,
    ndig: usize,
}
fn ks_geo() -> KsGeo {
    KsGeo { nq: 4, rows: vec![0, 1, 2, 3, 4, 5], digit_of: vec![0, 0, 1, 1, -1, -1, -1, -1], ndig: 2 }
}

/// ks_geo with three digits, the last a single prime.
fn ks_geo3() -> KsGeo {
    KsGeo { nq: 4, rows: vec![0, 1, 2, 3, 4, 5], digit_of: vec![0, 0, 1, 2, -1, -1, -1, -1], ndig: 3 }
}

#[allow(clippy::too_many_arguments)]
fn ks_host(st: &Setup, g: &KsGeo, c1: &[u64], mu: &[u64], c0: &[u64], kb: &[Vec<u64>], ka: &[Vec<u64>], autok: &[u32],
           pmod: &[u64], c0_mode: i32, k: usize, kds: usize) -> (Vec<u64>, Vec<u64>) {
    let r = kb.len();
    let (mut o0, mut o1) = (vec![0u64; k * r * 8 * N], vec![0u64; k * r * 8 * N]);
    for c in 0..k {
        for (ri, kr) in autok.iter().enumerate() {
            for &t in &g.rows {
                let t = t as usize;
                let p = st.p(t);
                let dt = if t < g.nq { g.digit_of[t] } else { -1 };
                for i in 0..N {
                    let (mut s0, mut s1) = (0u128, 0u128);
                    for d in 0..g.ndig {
                        let x = if d as i32 == dt { c1[c * 8 * N + t * N + i] } else { mu[(c * g.ndig + d) * 8 * N + t * N + i] };
                        s0 += x as u128 * kb[ri][d * kds + t * N + i] as u128;
                        s1 += x as u128 * ka[ri][d * kds + t * N + i] as u128;
                    }
                    let mut r0 = (s0 % p as u128) as u64;
                    let r1 = (s1 % p as u128) as u64;
                    let x0 = c0[c * 8 * N + t * N + i];
                    if c0_mode == 1 && t < g.nq {
                        r0 = addmod(r0, mulmod(x0, pmod[t], p), p);
                    } else if c0_mode == 2 {
                        r0 = addmod(r0, x0, p);
                    }
                    let o = if *kr == 1 { i } else { automorph_slot(*kr, i as u32) as usize };
                    let ob = (c * r + ri) * 8 * N + t * N + o;
                    o0[ob] = r0;
                    o1[ob] = r1;
                }
            }
        }
    }
    (o0, o1)
}

fn t_ks(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let g = ks_geo();
    let (k, r) = (2usize, 2usize);
    let kds = 8 * N;
    let c1h = st.rand_slots(k);
    let c0h = st.rand_slots(k);
    let muh = st.rand_slots(k * g.ndig);
    let kbh: Vec<Vec<u64>> = (0..r).map(|_| st.rand_slots(g.ndig)).collect();
    let kah: Vec<Vec<u64>> = (0..r).map(|_| st.rand_slots(g.ndig)).collect();
    let autok = [1u32, 125];
    let pmod = st.per_row(false);
    let pmods = st.shoup_row(&pmod);
    let (c1, c0, mu) = (st.ctx.up(&c1h), st.ctx.up(&c0h), st.ctx.up(&muh));
    let kbd: Vec<Dev> = kbh.iter().map(|v| st.ctx.up(v)).collect();
    let kad: Vec<Dev> = kah.iter().map(|v| st.ctx.up(v)).collect();
    let kbp = st.ctx.up_ptrs(&kbd.iter().map(|d| d.c()).collect::<Vec<_>>());
    let kap = st.ctx.up_ptrs(&kad.iter().map(|d| d.c()).collect::<Vec<_>>());
    let (autod, rowsd, dod) = (st.ctx.up32(&autok), st.ctx.up32(&g.rows), st.ctx.up_i32(&g.digit_of));
    let (pmd, pmsd) = (st.ctx.up(&pmod), st.ctx.up(&pmods));
    // c0 mode 2 | KS_ACC: onto outputs holding random words
    let acc0 = st.rand_slots(k * r);
    let acc1 = st.rand_slots(k * r);
    for mode in [0, 1, 2, 2 | KS_ACC] {
        let (o0, o1) = if mode & KS_ACC != 0 { (st.ctx.up(&acc0), st.ctx.up(&acc1)) } else { (st.ctx.zeros(k * r * 8 * N), st.ctx.zeros(k * r * 8 * N)) };
        let a = KsArgs {
            c1: c1.c(),
            modup: mu.c(),
            c0: c0.c(),
            out0: o0.p(),
            out1: o1.p(),
            kb: kbp.c() as *const *const c_void,
            ka: kap.c() as *const *const c_void,
            autok: autod.c() as *const u32,
            rows: rowsd.c() as *const u32,
            digit_of: dod.c() as *const i32,
            pmod: pmd.c(),
            pmods: pmsd.c(),
            pr: st.pr(),
            ct_stride: (8 * N) as u64,
            mu_ct_stride: (g.ndig * 8 * N) as u64,
            mu_digit_stride: (8 * N) as u64,
            out_ct_stride: (r * 8 * N) as u64,
            out_rot_stride: (8 * N) as u64,
            key_digit_stride: kds as u64,
            k: k as i32,
            r: r as i32,
            ndig: g.ndig as i32,
            c0_mode: mode,
            nq: g.nq as i32,
            nrows: g.rows.len() as i32,
        };
        ck(unsafe { (st.t.ks_dot)(&a, st.s()) });
        let (mut w0, mut w1) = ks_host(st, &g, &c1h, &muh, &c0h, &kbh, &kah, &autok, &pmod, mode & 3, k, kds);
        if mode & KS_ACC != 0 {
            for (i, (x0, x1)) in w0.iter_mut().zip(w1.iter_mut()).enumerate() {
                let t = (i / N) % 8;
                if g.rows.contains(&(t as u32)) {
                    let p = st.p(t);
                    (*x0, *x1) = (addmod(*x0, acc0[i], p), addmod(*x1, acc1[i], p));
                } else {
                    (*x0, *x1) = (acc0[i], acc1[i]);
                }
            }
        }
        let (g0, g1) = (o0.read(&st.ctx), o1.read(&st.ctx));
        out.push(cmp(&format!("ks_dot (K=2, R=2, c0 mode {mode}) out0 vs host"), &g0, &w0));
        out.push(cmp(&format!("ks_dot (K=2, R=2, c0 mode {mode}) out1 vs host"), &g1, &w1));
    }
    // one ciphertext, one rotation (PC_TUNE_DOT_RUN): 1 to 3 digits, the identity, a rotation and the conjugation
    let geos = [KsGeo { nq: 4, rows: vec![0, 1, 3, 4, 5], digit_of: vec![0, 0, 0, 0, -1, -1, -1, -1], ndig: 1 }, ks_geo(), ks_geo3()];
    let mu1 = st.rand_slots(3);
    let (kb1, ka1) = (vec![st.rand_slots(3)], vec![st.rand_slots(3)]);
    let (mud, kbd, kad) = (st.ctx.up(&mu1), st.ctx.up(&kb1[0]), st.ctx.up(&ka1[0]));
    let (kbp, kap) = (st.ctx.up_ptrs(&[kbd.c()]), st.ctx.up_ptrs(&[kad.c()]));
    for (g, kr, mode) in [(0, 1u32, 1), (0, 125, 1), (0, 2 * N as u32 - 1, 0), (1, 5, 2), (1, 2 * N as u32 - 1, 1), (2, 25, 1), (2, 125, 2 | KS_ACC), (0, 3125, KS_ACC)] {
        let g = &geos[g];
        let (o0, o1) = (st.ctx.up(&acc0[..8 * N]), st.ctx.up(&acc1[..8 * N]));
        let (autod, rowsd, dod) = (st.ctx.up32(&[kr]), st.ctx.up32(&g.rows), st.ctx.up_i32(&g.digit_of));
        let a = KsArgs {
            c1: c1.c(),
            modup: mud.c(),
            c0: c0.c(),
            out0: o0.p(),
            out1: o1.p(),
            kb: kbp.c() as *const *const c_void,
            ka: kap.c() as *const *const c_void,
            autok: autod.c() as *const u32,
            rows: rowsd.c() as *const u32,
            digit_of: dod.c() as *const i32,
            pmod: pmd.c(),
            pmods: pmsd.c(),
            pr: st.pr(),
            ct_stride: (8 * N) as u64,
            mu_ct_stride: (g.ndig * 8 * N) as u64,
            mu_digit_stride: (8 * N) as u64,
            out_ct_stride: (8 * N) as u64,
            out_rot_stride: (8 * N) as u64,
            key_digit_stride: kds as u64,
            k: 1,
            r: 1,
            ndig: g.ndig as i32,
            c0_mode: mode,
            nq: g.nq as i32,
            nrows: g.rows.len() as i32,
        };
        ck(unsafe { (st.t.ks_dot)(&a, st.s()) });
        let (mut w0, mut w1) = ks_host(st, g, &c1h, &mu1, &c0h, &kb1, &ka1, &[kr], &pmod, mode & 3, 1, kds);
        for i in 0..8 * N {
            let t = i / N;
            if !g.rows.contains(&(t as u32)) {
                (w0[i], w1[i]) = (acc0[i], acc1[i]);
            } else if mode & KS_ACC != 0 {
                (w0[i], w1[i]) = (addmod(w0[i], acc0[i], st.p(t)), addmod(w1[i], acc1[i], st.p(t)));
            }
        }
        out.push(cmp(&format!("ks_dot (K=1, R=1, {} digits, k {kr}, c0 mode {mode}) out0 vs host", g.ndig), &o0.read(&st.ctx), &w0));
        out.push(cmp(&format!("ks_dot (K=1, R=1, {} digits, k {kr}, c0 mode {mode}) out1 vs host", g.ndig), &o1.read(&st.ctx), &w1));
    }
    out
}

/// ksk_expand vs the host expander; ks_dot_regen vs ks_dot on the expanded `a`; the fused epilogue vs host.
fn t_regen(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let wb = st.ctx.wb;
    let g = ks_geo();
    let k = 2usize;
    let nmod = 6usize;
    let kds = nmod * N; // ksk_expand layout [digit][m][N]
    let seed: [u32; 8] = std::array::from_fn(|_| st.rng.next() as u32);
    let seedd = st.ctx.up32(&seed);
    let ids: Vec<i32> = (0..nmod as i32).collect();
    let idsd = st.ctx.up_i32(&ids);
    let ka = st.ctx.zeros(g.ndig * kds);
    let ea = KskExpandArgs { out: ka.p(), seed: seedd.c() as *const u32, prime_ids: idsd.c() as *const i32, pr: st.pr(), nmod: nmod as i32, dnum: g.ndig as i32, d0: 0, pad: 0 };
    ck(unsafe { (st.t.ksk_expand)(&ea, st.s()) });
    let kah = ka.read(&st.ctx);
    let mut want = vec![0u64; g.ndig * kds];
    for d in 0..g.ndig {
        for m in 0..nmod {
            for s in 0..N {
                want[(d * nmod + m) * N + s] = expand_slot(&seed, s, d as u32, st.p(m), TAG_KSKA, wb);
            }
        }
    }
    out.push(cmp("ksk_expand vs host ChaCha12", &kah, &want));
    // ks_dot on the expanded key (already host-checked) is the reference of the regen kernel
    let c1h = st.rand_slots(k);
    let muh = st.rand_slots(k * g.ndig);
    let mut kbh = vec![0u64; g.ndig * kds];
    for (x, v) in kbh.iter_mut().enumerate() {
        *v = st.rng.below(st.p((x / N) % nmod));
    }
    let (c1, mu, kb) = (st.ctx.up(&c1h), st.ctx.up(&muh), st.ctx.up(&kbh));
    let kbp = st.ctx.up_ptrs(&[kb.c()]);
    let kap = st.ctx.up_ptrs(&[ka.c()]);
    let (autod, dod) = (st.ctx.up32(&[1]), st.ctx.up_i32(&g.digit_of));
    let rowsd = st.ctx.up32(&g.rows);
    let (o0, o1) = (st.ctx.zeros(k * 16 * N), st.ctx.zeros(k * 16 * N));
    let base = KsArgs {
        c1: c1.c(),
        modup: mu.c(),
        c0: std::ptr::null(),
        out0: o0.p(),
        out1: o1.p(),
        kb: kbp.c() as *const *const c_void,
        ka: kap.c() as *const *const c_void,
        autok: autod.c() as *const u32,
        rows: rowsd.c() as *const u32,
        digit_of: dod.c() as *const i32,
        pmod: std::ptr::null(),
        pmods: std::ptr::null(),
        pr: st.pr(),
        ct_stride: (8 * N) as u64,
        mu_ct_stride: (g.ndig * 8 * N) as u64,
        mu_digit_stride: (8 * N) as u64,
        out_ct_stride: (16 * N) as u64,
        out_rot_stride: 0,
        key_digit_stride: kds as u64,
        k: k as i32,
        r: 1,
        ndig: g.ndig as i32,
        c0_mode: 0,
        nq: g.nq as i32,
        nrows: g.rows.len() as i32,
    };
    ck(unsafe { (st.t.ks_dot)(&base, st.s()) });
    let (r0, r1) = (o0.read(&st.ctx), o1.read(&st.ctx));
    let (q0, q1) = (st.ctx.zeros(k * 16 * N), st.ctx.zeros(k * 16 * N));
    let mut ra = KsRegenArgs { ks: base, seed: seedd.c() as *const u32, epi: EpiArgs::default(), use_epi: 0, pad: 0, key: KeyTab::default(), add: std::ptr::null() };
    ra.ks.out0 = q0.p();
    ra.ks.out1 = q1.p();
    ra.ks.ka = std::ptr::null();
    ck(unsafe { (st.t.ks_dot_regen)(&ra, st.s()) });
    let (g0, g1) = (q0.read(&st.ctx), q1.read(&st.ctx));
    out.push(cmp("ks_dot_regen out0 == ks_dot(expanded a)", &g0, &r0));
    out.push(cmp("ks_dot_regen out1 == ks_dot(expanded a)", &g1, &r1));
    // fused epilogue on the Q rows: dst = 2 (dst + (dot - conv) binv) + k on part 0
    let dsth = st.rand_slots(2 * k);
    let convh = st.rand_slots(2 * k);
    let binv = st.per_row(false);
    let binvs = st.shoup_row(&binv);
    let kc = st.per_row(true);
    let (dst, conv, bd, bsd, kd) = (st.ctx.up(&dsth), st.ctx.up(&convh), st.ctx.up(&binv), st.ctx.up(&binvs), st.ctx.up(&kc));
    let qrows = st.ctx.up32(&[0, 1, 2, 3]);
    let mut re = ra;
    re.ks.rows = qrows.c() as *const u32;
    re.ks.nrows = 4;
    re.use_epi = 1;
    re.epi = EpiArgs { dst: dst.p(), conv: conv.c(), binv: bd.c(), binvs: bsd.c(), k: kd.c(), part_stride: (8 * N) as u64, dbl: 1, pad: 0, alpha: std::ptr::null(), alphas: std::ptr::null() };
    ck(unsafe { (st.t.ks_dot_regen)(&re, st.s()) });
    let mut w = dsth.clone();
    for c in 0..k {
        for part in 0..2 {
            for t in 0..4 {
                let p = st.p(t);
                for i in 0..N {
                    let j = idx(c, part, t, i);
                    let x = if part == 0 { r0[c * 16 * N + t * N + i] } else { r1[c * 16 * N + t * N + i] };
                    let mut v = addmod(dsth[j], mulmod(submod(x, convh[j], p), binv[t], p), p);
                    v = addmod(v, v, p);
                    if part == 0 {
                        v = addmod(v, kc[t] % p, p);
                    }
                    w[j] = v;
                }
            }
        }
    }
    let ge = dst.read(&st.ctx);
    out.push(cmp("ks_dot_regen + relin epilogue vs host", &ge, &w));
    // ABI 7: + add buffer in the epilogue (both parts, after dbl / k)
    let addh = st.rand_slots(2 * k);
    let (dst3, addd) = (st.ctx.up(&dsth), st.ctx.up(&addh));
    let mut ra3 = re;
    ra3.epi.dst = dst3.p();
    ra3.add = addd.c();
    ck(unsafe { (st.t.ks_dot_regen)(&ra3, st.s()) });
    let mut w3 = w.clone();
    for c in 0..k {
        for part in 0..2 {
            for t in 0..4 {
                for i in 0..N {
                    let j = idx(c, part, t, i);
                    w3[j] = addmod(w[j], addh[j], st.p(t));
                }
            }
        }
    }
    out.push(cmp("ks_dot_regen + relin epilogue + add vs host", &dst3.read(&st.ctx), &w3));
    out
}

// ================================================================================================ CtS fused stage
fn t_cts(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let g = ks_geo();
    let (k, b, gg, npts, pt_prow, kmax) = (3usize, 3usize, 2usize, 5usize, 4usize, 2i32);
    let slot = 16 * N;
    let xh = st.rand_slots(2 * k);
    let muh = st.rand_slots(k * g.ndig);
    let kbh: Vec<Vec<u64>> = (0..b - 1).map(|_| st.rand_slots(g.ndig)).collect();
    let kah: Vec<Vec<u64>> = (0..b - 1).map(|_| st.rand_slots(g.ndig)).collect();
    let kinv = [125u32, 2 * N as u32 - 5];
    let pth: Vec<Vec<u64>> = (0..npts)
        .map(|_| {
            (0..6 * N)
                .map(|x| {
                    let prow = x / N;
                    st.rng.below(st.p(if prow < 4 { prow } else { g.nq + prow - pt_prow }))
                })
                .collect()
        })
        .collect();
    let pmod = st.per_row(false);
    let pmods = st.shoup_row(&pmod);
    let (x, mu) = (st.ctx.up(&xh), st.ctx.up(&muh));
    let kbd: Vec<Dev> = kbh.iter().map(|v| st.ctx.up(v)).collect();
    let kad: Vec<Dev> = kah.iter().map(|v| st.ctx.up(v)).collect();
    let ptd: Vec<Dev> = pth.iter().map(|v| st.ctx.up(v)).collect();
    let kbp = st.ctx.up_ptrs(&kbd.iter().map(|d| d.c()).collect::<Vec<_>>());
    let kap = st.ctx.up_ptrs(&kad.iter().map(|d| d.c()).collect::<Vec<_>>());
    let ptp = st.ctx.up_ptrs(&ptd.iter().map(|d| d.c()).collect::<Vec<_>>());
    let (kinvd, rowsd, dod) = (st.ctx.up32(&kinv), st.ctx.up32(&g.rows), st.ctx.up_i32(&g.digit_of));
    let (pmd, pmsd) = (st.ctx.up(&pmod), st.ctx.up(&pmods));
    let res = st.ctx.zeros(k * gg * slot);
    let a = CtsArgs {
        x: x.c(),
        modup: mu.c(),
        res: res.p(),
        kb: kbp.c() as *const *const c_void,
        ka: kap.c() as *const *const c_void,
        kinv: kinvd.c() as *const u32,
        pts: ptp.c() as *const *const c_void,
        rows: rowsd.c() as *const u32,
        digit_of: dod.c() as *const i32,
        pmod: pmd.c(),
        pmods: pmsd.c(),
        pr: st.pr(),
        ct_stride: slot as u64,
        part_stride: (8 * N) as u64,
        mu_ct_stride: (g.ndig * 8 * N) as u64,
        mu_digit_stride: (8 * N) as u64,
        key_digit_stride: (8 * N) as u64,
        k: k as i32,
        b: b as i32,
        g: gg as i32,
        npts: npts as i32,
        ndig: g.ndig as i32,
        nq: g.nq as i32,
        nlive: 0,
        ptw: N as i32,
        pt_prow: pt_prow as i32,
        enc: 0xFFFF_FFFF,
        ngrp: 0,
        nrows: g.rows.len() as i32,
        kmax,
        pair_cts: 0,
        x0: std::ptr::null(),
    };
    ck(unsafe { (st.t.cts_fused)(&a, st.s()) });
    let got = res.read(&st.ctx);
    let mut want = vec![0u64; k * gg * slot];
    for c in 0..k {
        for &t in &g.rows {
            let t = t as usize;
            let p = st.p(t);
            let isq = t < g.nq;
            let prow = if isq { t } else { pt_prow + t - g.nq };
            let dt = if isq { g.digit_of[t] } else { -1 };
            let xa = |part: usize, s: usize| xh[c * slot + part * 8 * N + t * N + s];
            for o in 0..N {
                let mut acc = [[0u128; 2]; 2];
                for i in 0..b {
                    let (v0, v1) = if i == 0 {
                        if isq {
                            (mulmod(xa(0, o), pmod[t], p), mulmod(xa(1, o), pmod[t], p))
                        } else {
                            (0, 0)
                        }
                    } else {
                        let s = automorph_slot(kinv[i - 1], o as u32) as usize;
                        let (mut s0, mut s1) = (0u128, 0u128);
                        for d in 0..g.ndig {
                            let xv = if d as i32 == dt { xa(1, s) } else { muh[(c * g.ndig + d) * 8 * N + t * N + s] };
                            s0 += xv as u128 * kbh[i - 1][d * 8 * N + t * N + s] as u128;
                            s1 += xv as u128 * kah[i - 1][d * 8 * N + t * N + s] as u128;
                        }
                        let mut r0 = (s0 % p as u128) as u64;
                        if isq {
                            r0 = addmod(r0, mulmod(xa(0, s), pmod[t], p), p);
                        }
                        (r0, (s1 % p as u128) as u64)
                    };
                    for (j, accj) in acc.iter_mut().enumerate() {
                        let dg = b * j + i;
                        if dg < npts {
                            let w = pth[dg][prow * N + o] as u128;
                            accj[0] += v0 as u128 * w;
                            accj[1] += v1 as u128 * w;
                        }
                    }
                }
                for (j, accj) in acc.iter().enumerate() {
                    for part in 0..2 {
                        want[(c * gg + j) * slot + part * 8 * N + t * N + o] = (accj[part] % p as u128) as u64;
                    }
                }
            }
        }
    }
    out.push(cmp("cts_fused (K=3 in groups of 2, B=3, G=2) vs host", &got, &want));
    out
}

// ================================================================================================ seeded keys
/// Host packing of key rows (KskGenArgs bit order: value i at bits [i bits, (i+1) bits) of a LE u32 stream, a zero
/// guard word, rows rounded up to 4 words).
fn pack_rows(vals: &[u64], bits: usize) -> (Vec<u32>, usize) {
    let rw = (N * bits / 32 + 1).div_ceil(4) * 4;
    let nrows = vals.len() / N;
    let mut w = vec![0u32; nrows * rw];
    for r in 0..nrows {
        for i in 0..N {
            let v = vals[r * N + i];
            let bit = i * bits;
            let (wi, o) = (bit / 32, bit % 32);
            let x = (v as u128) << o;
            w[r * rw + wi] |= x as u32;
            w[r * rw + wi + 1] |= (x >> 32) as u32;
            if o + bits > 64 {
                w[r * rw + wi + 2] |= (x >> 64) as u32;
            }
        }
    }
    (w, rw)
}

/// ks_dot_key and cts_fused_regen (keys read through KeyTab: `a` from the seed, `b` dense / packed / banded) against
/// ks_dot / cts_fused on the expanded keys (both host-checked above): bit-identical.
fn t_keytab(st: &mut Setup) -> Vec<TestResult> {
    let mut out = keytab(st, &ks_geo(), true);
    // three digits, the last one alone: ks_dot_seg's second expansion pass and an odd digit count
    out.extend(keytab(st, &ks_geo3(), false));
    out
}

/// ks_dot_pairs (ABI 32, u32): n one-digit key switches of different polynomials, each under its own key and automorphism,
/// summed in one launch == ks_dot of each, one after the other onto the same output (KS_ACC); every stored form.
fn t_pairs(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    if st.ctx.wb != 4 {
        return out;
    }
    // full key: slots = prime ids 0..5 (Q 0..3, P 4..5); band: Q ids 0..2 then P
    let (nmod, m) = (6usize, PAIRS_MAX);
    let ids: Vec<i32> = (0..nmod as i32).collect();
    let idsd = st.ctx.up_i32(&ids);
    let band_ids = [0usize, 1, 2, 4, 5];
    let bits = (0..nmod).map(|t| 64 - st.p(t).leading_zeros() as usize).max().unwrap_or(32);
    let band = |v: &[u64]| -> Vec<u64> { band_ids.iter().flat_map(|&t| v[t * N..(t + 1) * N].iter().copied()).collect() };
    let (mut seeds, mut ka, mut kb, mut sa, mut sb, mut pk, mut rw) = (vec![], vec![], vec![], vec![], vec![], vec![], 0);
    for _ in 0..m {
        let sd: [u32; 8] = std::array::from_fn(|_| st.rng.next() as u32);
        let sd = st.ctx.up32(&sd);
        let a = st.ctx.zeros(nmod * N);
        let ea = KskExpandArgs { out: a.p(), seed: sd.c() as *const u32, prime_ids: idsd.c() as *const i32, pr: st.pr(), nmod: nmod as i32, dnum: 1, d0: 0, pad: 0 };
        ck(unsafe { (st.t.ksk_expand)(&ea, st.s()) });
        let bh: Vec<u64> = (0..nmod * N).map(|x| st.rng.below(st.p(x / N))).collect();
        sa.push(st.ctx.up(&band(&a.read(&st.ctx))));
        sb.push(st.ctx.up(&band(&bh)));
        let (w, r) = pack_rows(&band(&bh), bits);
        (pk.push(st.ctx.up_raw32(&w)), rw = r);
        kb.push(st.ctx.up(&bh));
        ka.push(a);
        seeds.push(sd);
    }
    let autos: Vec<u32> = (0..m as u32).map(|r| match r { 0 => 125, 1 => 2 * N as u32 - 1, 2 => 1, _ => (r * 7919 * 2 + 1) % (2 * N as u32) }).collect();
    let (c1h, c0h, muh) = (st.rand_slots(m), st.rand_slots(m), st.rand_slots(m));
    let (c1, c0, mu) = (st.ctx.up(&c1h), st.ctx.up(&c0h), st.ctx.up(&muh));
    let pmod = st.per_row(false);
    let pmods = st.shoup_row(&pmod);
    let (pmd, pmsd) = (st.ctx.up(&pmod), st.ctx.up(&pmods));
    let dod = st.ctx.up_i32(&[0, 0, 0, 0, -1, -1, -1, -1]);
    let autod: Vec<Dev> = autos.iter().map(|&k| st.ctx.up32(&[k])).collect();
    let kbp: Vec<Dev> = kb.iter().map(|d| st.ctx.up_ptrs(&[d.c()])).collect();
    let kap: Vec<Dev> = ka.iter().map(|d| st.ctx.up_ptrs(&[d.c()])).collect();
    let pmax = (0..nmod).map(|t| st.p(t)).max().unwrap_or(2) as u128;
    let safe = (((1u128 << 64) - pmax) / ((pmax - 1) * (pmax - 1))).clamp(1, 16) as i32;
    let at = |d: &Dev, w: usize| (d.c() as *const u32).wrapping_add(w) as *const c_void;
    let full = KeyTab { kb: std::ptr::null(), seed: std::ptr::null(), row_words: N as u64, bits: 0, q_top: -1, srows: nmod as i32, nregen: KEY_STORED };
    let slots = KeyTab { q_top: 2, srows: 5, ..full };
    let forms = [
        ("stored, full layout", full, &kb, Some(&ka), false),
        ("stored slots", slots, &sb, Some(&sa), true),
        ("seeded, dense", KeyTab { nregen: 1, ..full }, &kb, None, false),
        ("seeded, packed band", KeyTab { nregen: 1, bits: bits as i32, row_words: rw as u64, ..slots }, &pk, None, true),
    ];
    let (rows_full, rows_band) = (st.ctx.up32(&[0, 1, 2, 3, 4, 5]), st.ctx.up32(&[0, 1, 2, 4, 5]));
    let (mut o0, mut o1, mut q0, mut q1) = (st.ctx.zeros(8 * N), st.ctx.zeros(8 * N), st.ctx.zeros(8 * N), st.ctx.zeros(8 * N));
    for (name, key, b, a, banded) in forms {
        let (rowsd, nrows) = if banded { (&rows_band, 5) } else { (&rows_full, 6) };
        for (n, acc, every) in [(1usize, false, safe), (3, true, 1), (m, false, safe), (m, true, safe)] {
            let pre = if acc { [st.rand_slots(1), st.rand_slots(1)] } else { [vec![0u64; 8 * N], vec![0u64; 8 * N]] };
            for (d, v) in [(&mut o0, &pre[0]), (&mut o1, &pre[1]), (&mut q0, &pre[0]), (&mut q1, &pre[1])] {
                d.write(&st.ctx, v);
            }
            let mut g = KsPairsArgs {
                modup: mu.c(),
                out0: q0.p(),
                out1: q1.p(),
                rows: rowsd.c() as *const u32,
                pmod: pmd.c(),
                pmods: pmsd.c(),
                pr: st.pr(),
                mu_stride: (8 * N) as u64,
                key,
                n: n as i32,
                nq: 4,
                nrows,
                acc: acc as i32,
                every,
                ..Default::default()
            };
            for r in 0..n {
                g.pair[r] = KsPair { c1: at(&c1, r * 8 * N), c0: at(&c0, r * 8 * N), kb: b[r].c(), ka: a.map_or(std::ptr::null(), |a| a[r].c()), seed: seeds[r].c() as *const u32, autok: autos[r], q_top: key.q_top };
                let one = KsArgs {
                    c1: at(&c1, r * 8 * N),
                    modup: at(&mu, r * 8 * N),
                    c0: at(&c0, r * 8 * N),
                    out0: o0.p(),
                    out1: o1.p(),
                    kb: kbp[r].c() as *const *const c_void,
                    ka: kap[r].c() as *const *const c_void,
                    autok: autod[r].c() as *const u32,
                    rows: rowsd.c() as *const u32,
                    digit_of: dod.c() as *const i32,
                    pmod: pmd.c(),
                    pmods: pmsd.c(),
                    pr: st.pr(),
                    ct_stride: (8 * N) as u64,
                    mu_ct_stride: (8 * N) as u64,
                    mu_digit_stride: (8 * N) as u64,
                    out_ct_stride: (8 * N) as u64,
                    out_rot_stride: (8 * N) as u64,
                    key_digit_stride: (nmod * N) as u64,
                    k: 1,
                    r: 1,
                    ndig: 1,
                    c0_mode: 1 | KS_ACC,
                    nq: 4,
                    nrows,
                };
                ck(unsafe { (st.t.ks_dot)(&one, st.s()) });
            }
            ck(unsafe { (st.t.ks_dot_pairs)(&g, st.s()) });
            let (mut want, mut got) = (o0.read(&st.ctx), q0.read(&st.ctx));
            want.extend(o1.read(&st.ctx));
            got.extend(q1.read(&st.ctx));
            out.push(cmp(&format!("ks_dot_pairs ({name}, {n} keys, onto the output {acc}, reduced every {every}) == ks_dot one by one"), &got, &want));
        }
    }
    out
}

/// t_keytab's cases on the digit geometry `g`; `all` adds the ks_dot_regen and fused CtS cases.
fn keytab(st: &mut Setup, g: &KsGeo, all: bool) -> Vec<TestResult> {
    let mut out = Vec::new();
    let nmod = 6usize; // full key: slots = prime ids 0..5 (Q 0..3, P 4..5)
    let kds = nmod * N;
    let r = 2usize;
    let seeds: Vec<[u32; 8]> = (0..r).map(|_| std::array::from_fn(|_| st.rng.next() as u32)).collect();
    let seedd: Vec<Dev> = seeds.iter().map(|sd| st.ctx.up32(sd)).collect();
    let ids: Vec<i32> = (0..nmod as i32).collect();
    let idsd = st.ctx.up_i32(&ids);
    let kad: Vec<Dev> = seedd
        .iter()
        .map(|sd| {
            let ka = st.ctx.zeros(g.ndig * kds);
            let ea = KskExpandArgs { out: ka.p(), seed: sd.c() as *const u32, prime_ids: idsd.c() as *const i32, pr: st.pr(), nmod: nmod as i32, dnum: g.ndig as i32, d0: 0, pad: 0 };
            ck(unsafe { (st.t.ksk_expand)(&ea, st.s()) });
            ka
        })
        .collect();
    let kbh: Vec<Vec<u64>> = (0..r)
        .map(|_| (0..g.ndig * kds).map(|x| st.rng.below(st.p((x / N) % nmod))).collect())
        .collect();
    let kbd: Vec<Dev> = kbh.iter().map(|v| st.ctx.up(v)).collect();
    let ptrs = |v: &[Dev]| v.iter().map(|d| d.c()).collect::<Vec<_>>();
    let (kbp, kap) = (st.ctx.up_ptrs(&ptrs(&kbd)), st.ctx.up_ptrs(&ptrs(&kad)));
    let seedp = st.ctx.up_ptrs(&ptrs(&seedd));
    // banded copy (q_top 2: slots 0..2 = Q ids 0..2, slots 3..4 = P ids 4..5), packed at u32
    let band_ids = [0usize, 1, 2, 4, 5];
    let packed = st.ctx.wb == 4;
    let bits = (0..nmod).map(|m| 64 - st.p(m).leading_zeros() as usize).max().unwrap_or(32);
    let band: Vec<(Dev, usize)> = kbh
        .iter()
        .map(|kb| {
            let rows: Vec<u64> = (0..g.ndig).flat_map(|d| band_ids.iter().flat_map(move |&t| kb[d * kds + t * N..d * kds + (t + 1) * N].iter().copied())).collect();
            if packed {
                let (w, rw) = pack_rows(&rows, bits);
                (st.ctx.up_raw32(&w), rw)
            } else {
                (st.ctx.up(&rows), N)
            }
        })
        .collect();
    let bandp = st.ctx.up_ptrs(&band.iter().map(|(d, _)| d.c()).collect::<Vec<_>>());
    let key_full = KeyTab { kb: kbp.c() as *const *const c_void, seed: seedp.c() as *const *const u32, row_words: N as u64, bits: 0, q_top: 3, srows: 6, nregen: 6 };
    let key_band = KeyTab {
        kb: bandp.c() as *const *const c_void,
        seed: seedp.c() as *const *const u32,
        row_words: band[0].1 as u64,
        bits: if packed { bits as i32 } else { 0 },
        q_top: 2,
        srows: 5,
        nregen: 6,
    };
    // the same band stored dense, `a` and `b` both in slot order (KEY_STORED)
    let slots = |v: &[u64]| -> Vec<u64> { (0..g.ndig).flat_map(|d| band_ids.iter().flat_map(move |&t| v[d * kds + t * N..d * kds + (t + 1) * N].iter().copied())).collect() };
    let sbd: Vec<Dev> = kbh.iter().map(|v| st.ctx.up(&slots(v))).collect();
    let sad: Vec<Dev> = kad.iter().map(|v| st.ctx.up(&slots(&v.read(&st.ctx)))).collect();
    let (sbp, sap) = (st.ctx.up_ptrs(&ptrs(&sbd)), st.ctx.up_ptrs(&ptrs(&sad)));
    let key_stored = KeyTab { kb: sbp.c() as *const *const c_void, seed: seedp.c() as *const *const u32, row_words: N as u64, bits: 0, q_top: 2, srows: 5, nregen: KEY_STORED };
    let band_name = if packed { format!("packed {bits}-bit + banded") } else { "banded".to_string() };
    let rows_full = st.ctx.up32(&g.rows);
    let rows_band = st.ctx.up32(&[0, 1, 2, 4, 5]);
    // ---- rotation dot: K=3 x R=2 (automorphisms 1 and 125), c0 modes 0..2
    let k = 3usize;
    let c1h = st.rand_slots(k);
    let c0h = st.rand_slots(k);
    let muh = st.rand_slots(k * g.ndig);
    let (c1, c0, mu) = (st.ctx.up(&c1h), st.ctx.up(&c0h), st.ctx.up(&muh));
    let pmod = st.per_row(false);
    let pmods = st.shoup_row(&pmod);
    let (pmd, pmsd) = (st.ctx.up(&pmod), st.ctx.up(&pmods));
    let (autod, dod) = (st.ctx.up32(&[1, 125]), st.ctx.up_i32(&g.digit_of));
    // the outputs of every case: ks_dot's, ks_dot_key's and the hybrid's (the arena never frees)
    let zero = vec![0u64; k * r * 8 * N];
    let (mut o0, mut o1, mut q0, mut q1, mut h0, mut h1) =
        (st.ctx.zeros(zero.len()), st.ctx.zeros(zero.len()), st.ctx.zeros(zero.len()), st.ctx.zeros(zero.len()), st.ctx.zeros(zero.len()), st.ctx.zeros(zero.len()));
    for (key, rowsd, nrows, name) in [(key_full, &rows_full, 6, "dense full".to_string()), (key_band, &rows_band, 5, band_name.clone())] {
        for (kc, mode) in [k, 1].into_iter().flat_map(|kc| [0, 1, 2, 2 | KS_ACC].map(|m| (kc, m))) {
            // KS_ACC: every kernel's outputs start from the same random words
            let pre = if mode & KS_ACC != 0 { st.rand_slots(k * r) } else { zero.clone() };
            o0.write(&st.ctx, &pre);
            o1.write(&st.ctx, &pre);
            let mut a = KsArgs {
                c1: c1.c(),
                modup: mu.c(),
                c0: c0.c(),
                out0: o0.p(),
                out1: o1.p(),
                kb: kbp.c() as *const *const c_void,
                ka: kap.c() as *const *const c_void,
                autok: autod.c() as *const u32,
                rows: rowsd.c() as *const u32,
                digit_of: dod.c() as *const i32,
                pmod: pmd.c(),
                pmods: pmsd.c(),
                pr: st.pr(),
                ct_stride: (8 * N) as u64,
                mu_ct_stride: (g.ndig * 8 * N) as u64,
                mu_digit_stride: (8 * N) as u64,
                out_ct_stride: (r * 8 * N) as u64,
                out_rot_stride: (8 * N) as u64,
                key_digit_stride: kds as u64,
                k: kc as i32,
                r: r as i32,
                ndig: g.ndig as i32,
                c0_mode: mode,
                nq: g.nq as i32,
                nrows,
            };
            ck(unsafe { (st.t.ks_dot)(&a, st.s()) });
            let mut want = o0.read(&st.ctx);
            want.extend(o1.read(&st.ctx));
            q0.write(&st.ctx, &pre);
            q1.write(&st.ctx, &pre);
            a.out0 = q0.p();
            a.out1 = q1.p();
            a.kb = std::ptr::null();
            a.ka = std::ptr::null();
            let ka = KsKeyArgs { ks: a, key };
            ck(unsafe { (st.t.ks_dot_key)(&ka, st.s()) });
            let mut got = q0.read(&st.ctx);
            got.extend(q1.read(&st.ctx));
            out.push(cmp(&format!("ks_dot_key ({name}, {} digits, K={kc}, R=2, c0 mode {mode}) == ks_dot(expanded a)", g.ndig), &got, &want));
            if key.q_top == 2 {
                h0.write(&st.ctx, &pre);
                h1.write(&st.ctx, &pre);
                let mut ks = KsKeyArgs { ks: a, key: key_stored };
                ks.ks.out0 = h0.p();
                ks.ks.out1 = h1.p();
                ks.ks.kb = sbp.c() as *const *const c_void;
                ks.ks.ka = sap.c() as *const *const c_void;
                ks.ks.key_digit_stride = (5 * N) as u64;
                ck(unsafe { (st.t.ks_dot_key)(&ks, st.s()) });
                let mut gh = h0.read(&st.ctx);
                gh.extend(h1.read(&st.ctx));
                out.push(cmp(&format!("ks_dot_key (stored slots, {} digits, K={kc}, R=2, c0 mode {mode}) == ks_dot", g.ndig), &gh, &want));
            }
            if key.bits == 0 && key.q_top == 3 {
                // hybrid: the first `nregen` digits regenerated, the others read from the resident `a`
                for nregen in 1..g.ndig {
                    h0.write(&st.ctx, &pre);
                    h1.write(&st.ctx, &pre);
                    let mut kh = ka;
                    kh.ks.out0 = h0.p();
                    kh.ks.out1 = h1.p();
                    kh.ks.ka = kap.c() as *const *const c_void;
                    kh.ks.key_digit_stride = kds as u64;
                    kh.key.nregen = nregen as i32;
                    ck(unsafe { (st.t.ks_dot_key)(&kh, st.s()) });
                    let mut gh = h0.read(&st.ctx);
                    gh.extend(h1.read(&st.ctx));
                    out.push(cmp(&format!("ks_dot_key (hybrid: {nregen} of {} digits regenerated, K={kc}, c0 mode {mode}) == ks_dot", g.ndig), &gh, &want));
                }
            }
        }
    }
    // ---- KS_SUM (u32): the R rotations summed into rotation 0's output (K = 1: ks_dot_seg; K > 1: ks_dot_key_sum)
    // == the sum of ks_dot's R outputs (automorphisms 125 and 2N - 5: both rotations permute)
    if st.ctx.wb == 4 {
        let autos = st.ctx.up32(&[125, 2 * N as u32 - 5]);
        for (key, rowsd, nrows, name) in [(key_full, &rows_full, 6, "dense full".to_string()), (key_band, &rows_band, 5, band_name.clone())] {
            for (kc, mode) in [1usize, 2, 3].into_iter().flat_map(|kc| [1, 2, 1 | KS_ACC].map(|m| (kc, m))) {
                let pre = if mode & KS_ACC != 0 { st.rand_slots(k * r) } else { zero.clone() };
                o0.write(&st.ctx, &zero);
                o1.write(&st.ctx, &zero);
                let mut a = KsArgs {
                    c1: c1.c(),
                    modup: mu.c(),
                    c0: c0.c(),
                    out0: o0.p(),
                    out1: o1.p(),
                    kb: kbp.c() as *const *const c_void,
                    ka: kap.c() as *const *const c_void,
                    autok: autos.c() as *const u32,
                    rows: rowsd.c() as *const u32,
                    digit_of: dod.c() as *const i32,
                    pmod: pmd.c(),
                    pmods: pmsd.c(),
                    pr: st.pr(),
                    ct_stride: (8 * N) as u64,
                    mu_ct_stride: (g.ndig * 8 * N) as u64,
                    mu_digit_stride: (8 * N) as u64,
                    out_ct_stride: (r * 8 * N) as u64,
                    out_rot_stride: (8 * N) as u64,
                    key_digit_stride: kds as u64,
                    k: kc as i32,
                    r: r as i32,
                    ndig: g.ndig as i32,
                    c0_mode: mode & 3,
                    nq: g.nq as i32,
                    nrows,
                };
                ck(unsafe { (st.t.ks_dot)(&a, st.s()) });
                // want: output (c, rotation 0) = pre + sum_r dot_r, every other output = pre
                let (d0, d1) = (o0.read(&st.ctx), o1.read(&st.ctx));
                let ctw = r * 8 * N;
                let mut want = pre.clone();
                want.extend(pre.iter().copied());
                for (part, d) in [&d0, &d1].into_iter().enumerate() {
                    for c in 0..kc {
                        for i in 0..8 * N {
                            let p = st.p(i / N);
                            let w = &mut want[part * pre.len() + c * ctw + i];
                            for rr in 0..r {
                                *w = (*w + d[c * ctw + rr * 8 * N + i]) % p;
                            }
                        }
                    }
                }
                a.kb = std::ptr::null();
                a.ka = std::ptr::null();
                q0.write(&st.ctx, &pre);
                q1.write(&st.ctx, &pre);
                a.out0 = q0.p();
                a.out1 = q1.p();
                a.c0_mode = mode | KS_SUM;
                let ka = KsKeyArgs { ks: a, key };
                ck(unsafe { (st.t.ks_dot_key)(&ka, st.s()) });
                let mut got = q0.read(&st.ctx);
                got.extend(q1.read(&st.ctx));
                out.push(cmp(&format!("ks_dot_key KS_SUM ({name}, {} digits, K={kc}, R=2, c0 mode {mode}) == sum of ks_dot", g.ndig), &got, &want));
            }
        }
    }
    if !all {
        return out;
    }
    // ---- ABI 7: ks_dot_regen with key 0's `b` read through KeyTab (dense full / packed + banded) == ks_dot (R=1)
    {
        let k = 3usize;
        let one = st.ctx.up32(&[1]);
        for (key, rowsd, nrows, name) in [(key_full, &rows_full, 6, "dense full".to_string()), (key_band, &rows_band, 5, band_name.clone())] {
            let (o0, o1) = (st.ctx.zeros(k * 8 * N), st.ctx.zeros(k * 8 * N));
            let a = KsArgs {
                c1: c1.c(),
                modup: mu.c(),
                c0: std::ptr::null(),
                out0: o0.p(),
                out1: o1.p(),
                kb: kbp.c() as *const *const c_void,
                ka: kap.c() as *const *const c_void,
                autok: one.c() as *const u32,
                rows: rowsd.c() as *const u32,
                digit_of: dod.c() as *const i32,
                pmod: std::ptr::null(),
                pmods: std::ptr::null(),
                pr: st.pr(),
                ct_stride: (8 * N) as u64,
                mu_ct_stride: (g.ndig * 8 * N) as u64,
                mu_digit_stride: (8 * N) as u64,
                out_ct_stride: (8 * N) as u64,
                out_rot_stride: 0,
                key_digit_stride: kds as u64,
                k: k as i32,
                r: 1,
                ndig: g.ndig as i32,
                c0_mode: 0,
                nq: g.nq as i32,
                nrows,
            };
            ck(unsafe { (st.t.ks_dot)(&a, st.s()) });
            let mut want = o0.read(&st.ctx);
            want.extend(o1.read(&st.ctx));
            let (q0, q1) = (st.ctx.zeros(k * 8 * N), st.ctx.zeros(k * 8 * N));
            let mut ra = KsRegenArgs { ks: a, seed: seedd[0].c() as *const u32, epi: EpiArgs::default(), use_epi: 0, pad: 0, key, add: std::ptr::null() };
            ra.ks.out0 = q0.p();
            ra.ks.out1 = q1.p();
            ra.ks.kb = std::ptr::null();
            ra.ks.ka = std::ptr::null();
            ck(unsafe { (st.t.ks_dot_regen)(&ra, st.s()) });
            let mut got = q0.read(&st.ctx);
            got.extend(q1.read(&st.ctx));
            out.push(cmp(&format!("ks_dot_regen (b through KeyTab: {name}, K=3) == ks_dot(expanded a)"), &got, &want));
        }
    }
    // ---- fused CtS stage: K=3 in groups of 1 / 2 / 4, B=3, G=2
    let (k, b, gg, npts, pt_prow) = (3usize, 3usize, 2usize, 5usize, 4usize);
    let slot = 16 * N;
    let xh = st.rand_slots(2 * k);
    let muh = st.rand_slots(k * g.ndig);
    let kinv = [125u32, 2 * N as u32 - 5];
    let pth: Vec<Vec<u64>> = (0..npts)
        .map(|_| {
            (0..6 * N)
                .map(|x| {
                    let prow = x / N;
                    st.rng.below(st.p(if prow < 4 { prow } else { g.nq + prow - pt_prow }))
                })
                .collect()
        })
        .collect();
    let (x, mu) = (st.ctx.up(&xh), st.ctx.up(&muh));
    let ptd: Vec<Dev> = pth.iter().map(|v| st.ctx.up(v)).collect();
    let ptp = st.ctx.up_ptrs(&ptrs(&ptd));
    let kinvd = st.ctx.up32(&kinv);
    for (key, rowsd, nrows, name) in [(key_full, &rows_full, 6, "dense full".to_string()), (key_band, &rows_band, 5, band_name.clone())] {
        for kmax in [1, 2, 4] {
            let res = st.ctx.zeros(k * gg * slot);
            let mut a = CtsArgs {
                x: x.c(),
                modup: mu.c(),
                res: res.p(),
                kb: kbp.c() as *const *const c_void,
                ka: kap.c() as *const *const c_void,
                kinv: kinvd.c() as *const u32,
                pts: ptp.c() as *const *const c_void,
                rows: rowsd.c() as *const u32,
                digit_of: dod.c() as *const i32,
                pmod: pmd.c(),
                pmods: pmsd.c(),
                pr: st.pr(),
                ct_stride: slot as u64,
                part_stride: (8 * N) as u64,
                mu_ct_stride: (g.ndig * 8 * N) as u64,
                mu_digit_stride: (8 * N) as u64,
                key_digit_stride: kds as u64,
                k: k as i32,
                b: b as i32,
                g: gg as i32,
                npts: npts as i32,
                ndig: g.ndig as i32,
                nq: g.nq as i32,
                nlive: 0,
                ptw: N as i32,
                pt_prow: pt_prow as i32,
                enc: 0xFFFF_FFFF,
                ngrp: 0,
                nrows,
                kmax,
                pair_cts: 0,
                x0: std::ptr::null(),
            };
            ck(unsafe { (st.t.cts_fused)(&a, st.s()) });
            let want = res.read(&st.ctx);
            let res2 = st.ctx.zeros(k * gg * slot);
            a.res = res2.p();
            a.kb = std::ptr::null();
            a.ka = std::ptr::null();
            let ra = CtsRegenArgs { cts: a, key };
            ck(unsafe { (st.t.cts_fused_regen)(&ra, st.s()) });
            out.push(cmp(&format!("cts_fused_regen ({name}, K=3 groups of {kmax}, B=3, G=2) == cts_fused(expanded a)"), &res2.read(&st.ctx), &want));
            if key.q_top == 2 {
                // stored slots: K = 3, and K = 1 (the 16-byte-load kernel at u32)
                let mut rs = CtsRegenArgs { cts: a, key: key_stored };
                rs.cts.kb = sbp.c() as *const *const c_void;
                rs.cts.ka = sap.c() as *const *const c_void;
                rs.cts.key_digit_stride = (5 * N) as u64;
                for kc in [k, 1] {
                    let res3 = st.ctx.zeros(kc * gg * slot);
                    rs.cts.res = res3.p();
                    rs.cts.k = kc as i32;
                    ck(unsafe { (st.t.cts_fused_regen)(&rs, st.s()) });
                    out.push(cmp(&format!("cts_fused_regen (stored slots, K={kc} groups of {kmax}) == cts_fused"), &res3.read(&st.ctx), &want[..kc * gg * slot]));
                }
            }
            if key.bits == 0 && key.q_top == 3 {
                // hybrid: digit 0 regenerated, digit 1 read from the resident `a`
                let res3 = st.ctx.zeros(k * gg * slot);
                let mut rh = ra;
                rh.cts.res = res3.p();
                rh.cts.ka = kap.c() as *const *const c_void;
                rh.key.nregen = 1;
                ck(unsafe { (st.t.cts_fused_regen)(&rh, st.s()) });
                out.push(cmp(&format!("cts_fused_regen (hybrid: 1 of 2 digits regenerated, groups of {kmax}) == cts_fused"), &res3.read(&st.ctx), &want));
            }
        }
    }
    // ---- K=1, B=3, G=4 in one regen launch (pair layout) == two cached launches of 2 giant steps; the queued
    // pair-layout kernel exists at 32-bit words only
    if st.wbits == 32 {
        let (b4, g4, np4, pair) = (3usize, 4usize, 11usize, 5usize);
        let pth4: Vec<Vec<u64>> = (0..np4)
            .map(|_| {
                (0..6 * N)
                    .map(|x| {
                        let prow = x / N;
                        st.rng.below(st.p(if prow < 4 { prow } else { g.nq + prow - pt_prow }))
                    })
                    .collect()
            })
            .collect();
        let ptd4: Vec<Dev> = pth4.iter().map(|v| st.ctx.up(v)).collect();
        let ptp4 = st.ctx.up_ptrs(&ptrs(&ptd4));
        let res = st.ctx.zeros(2 * pair * slot);
        let base = CtsArgs {
            x: x.c(),
            modup: mu.c(),
            res: res.p(),
            kb: kbp.c() as *const *const c_void,
            ka: kap.c() as *const *const c_void,
            kinv: kinvd.c() as *const u32,
            pts: ptp4.c() as *const *const c_void,
            rows: rows_full.c() as *const u32,
            digit_of: dod.c() as *const i32,
            pmod: pmd.c(),
            pmods: pmsd.c(),
            pr: st.pr(),
            ct_stride: slot as u64,
            part_stride: (8 * N) as u64,
            mu_ct_stride: (g.ndig * 8 * N) as u64,
            mu_digit_stride: (8 * N) as u64,
            key_digit_stride: kds as u64,
            k: 1,
            b: b4 as i32,
            g: 2,
            npts: np4 as i32,
            ndig: g.ndig as i32,
            nq: g.nq as i32,
            nlive: 0,
            ptw: N as i32,
            pt_prow: pt_prow as i32,
            enc: 0xFFFF_FFFF,
            ngrp: 0,
            nrows: 6,
            kmax: 1,
            pair_cts: 0,
            x0: std::ptr::null(),
        };
        // cached reference: giant steps 0, 1 at region 0, giant steps 2, 3 at region `pair`
        ck(unsafe { (st.t.cts_fused)(&base, st.s()) });
        let mut a2 = base;
        a2.res = (res.p() as *mut u32).wrapping_add(pair * slot) as *mut c_void;
        a2.pts = (ptp4.c() as *const u8).wrapping_add(2 * b4 * 8) as *const *const c_void;
        a2.npts = (np4 - 2 * b4) as i32;
        ck(unsafe { (st.t.cts_fused)(&a2, st.s()) });
        let want = res.read(&st.ctx);
        let res2 = st.ctx.zeros(2 * pair * slot);
        let mut r4 = CtsRegenArgs { cts: base, key: key_full };
        r4.cts.res = res2.p();
        r4.cts.kb = std::ptr::null();
        r4.cts.ka = std::ptr::null();
        r4.cts.g = g4 as i32;
        r4.cts.pair_cts = pair as i32;
        ck(unsafe { (st.t.cts_fused_regen)(&r4, st.s()) });
        out.push(cmp("cts_fused_regen (K=1, B=3, G=4 in one launch, pair layout) == 2 cts_fused launches", &res2.read(&st.ctx), &want));
        // a batch of 3 in the same layout (PC_TUNE_RQ_K: one launch; off: one per ciphertext), 3 and 4 giant steps, dense and packed keys
        let pair3 = 2 * k;
        for (key, rowsd, nrows, name) in [(key_full, &rows_full, 6, "dense full".to_string()), (key_band, &rows_band, 5, band_name.clone())] {
            for gb in [3usize, 4] {
                let (r1, r2) = (st.ctx.zeros(2 * pair3 * slot), st.ctx.zeros(2 * pair3 * slot));
                for l in 0..2 {
                    let mut a = CtsArgs { k: k as i32, kmax: 2, rows: rowsd.c() as *const u32, nrows, ..base };
                    a.res = (r1.p() as *mut u32).wrapping_add(l * pair3 * slot) as *mut c_void;
                    a.pts = (ptp4.c() as *const u8).wrapping_add(2 * l * b4 * 8) as *const *const c_void;
                    a.npts = (np4 - 2 * l * b4) as i32;
                    a.g = (gb - 2 * l).min(2) as i32;
                    ck(unsafe { (st.t.cts_fused)(&a, st.s()) });
                }
                let mut r = CtsRegenArgs { cts: CtsArgs { k: k as i32, kmax: 2, rows: rowsd.c() as *const u32, nrows, ..base }, key };
                r.cts.res = r2.p();
                r.cts.kb = std::ptr::null();
                r.cts.ka = std::ptr::null();
                r.cts.g = gb as i32;
                r.cts.pair_cts = pair3 as i32;
                ck(unsafe { (st.t.cts_fused_regen)(&r, st.s()) });
                out.push(cmp(&format!("cts_fused_regen ({name}, K=3, B=3, G={gb} in one call, pair layout) == 2 cts_fused launches"), &r2.read(&st.ctx), &r1.read(&st.ctx)));
            }
        }
    }
    out
}

// ================================================================================================ rescale
fn centered(y: u64, q: u64) -> i128 {
    if y > q / 2 {
        y as i128 - q as i128
    } else {
        y as i128
    }
}
fn modi(x: i128, p: u64) -> u64 {
    x.rem_euclid(p as i128) as u64
}

fn t_rescale(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let (k, l) = (2usize, 6usize);
    let top = l - 1;
    let has_ntt = st.ntt.is_some();
    for (ndrop, fold) in [(2usize, false), (2, true), (1, false), (1, true)] {
        let xh = st.rand_slots(2 * k);
        let kc: Vec<u64> = (0..8).map(|r| if fold { 1 + st.rng.below(st.p(r) - 1) } else { 1 }).collect();
        let nrows = l - ndrop;
        let (a, b) = (top, top - 1);
        let (qa, qb) = (st.p(a), st.p(b));
        // host: x * k, then sequential exact rescales by q_a (and q_b)
        let mut want = vec![0u64; 2 * k * 8 * N];
        for c in 0..k {
            for part in 0..2 {
                for i in 0..N {
                    let v: Vec<u64> = (0..l).map(|r| mulmod(xh[idx(c, part, r, i)], kc[r], st.p(r))).collect();
                    let ya = centered(v[a], qa);
                    let v1: Vec<u64> = (0..a).map(|r| mulmod(modi(v[r] as i128 - ya, st.p(r)), invmod(qa % st.p(r), st.p(r)), st.p(r))).collect();
                    let v2: Vec<u64> = if ndrop == 2 {
                        let yb = centered(v1[b], qb);
                        (0..b).map(|r| mulmod(modi(v1[r] as i128 - yb, st.p(r)), invmod(qb % st.p(r), st.p(r)), st.p(r))).collect()
                    } else {
                        v1
                    };
                    for r in 0..nrows {
                        want[idx(c, part, r, i)] = v2[r];
                    }
                }
            }
        }
        // device constants (OpenFHE form)
        let mut av = vec![0u64; 8];
        let mut bv = vec![0u64; 8];
        let mut al = vec![0u64; 8];
        for r in 0..nrows {
            let p = st.p(r);
            let qinv_a = invmod(qa % p, p);
            let qlql_a = (p - qinv_a) % p;
            if ndrop == 2 {
                let qinv_b = invmod(qb % p, p);
                av[r] = mulmod(qinv_b, qlql_a, p);
                bv[r] = (p - qinv_b) % p;
                al[r] = mulmod(mulmod(qinv_b, qinv_a, p), kc[r], p);
            } else {
                av[r] = qlql_a;
                al[r] = mulmod(qinv_a, kc[r], p);
            }
        }
        let qam: Vec<u64> = (0..8).map(|r| qa % st.p(r)).collect();
        let qbm: Vec<u64> = (0..8).map(|r| qb % st.p(r)).collect();
        let qinv_ab = invmod(qa % qb, qb);
        let c_ab = (qb - qinv_ab) % qb;
        let (avs, bvs, als) = (st.shoup_row(&av), st.shoup_row(&bv), st.shoup_row(&al));
        let ds: Vec<Dev> = [&av, &bv, &avs, &bvs, &qam, &qbm, &al, &als].iter().map(|v| st.ctx.up(v)).collect();
        let x = st.ctx.up(&xh);
        let tmp = st.ctx.zeros(2 * k * 8 * N);
        let ra = RescaleArgs {
            x: ctref(&x),
            tmp: ctref(&tmp),
            a: ds[0].c(),
            b: ds[1].c(),
            a_s: ds[2].c(),
            b_s: ds[3].c(),
            qam: ds[4].c(),
            qbm: ds[5].c(),
            pr: st.pr(),
            qinv_ab,
            c_ab,
            ca: kc[a],
            cb: kc[b],
            top: top as i32,
            nrows: nrows as i32,
            k: k as i32,
            ndrop: ndrop as i32,
        };
        let ca = RescaleCombineArgs { x: ctref(&x), tmp: ctref(&tmp), alpha: ds[6].c(), alphas: ds[7].c(), pr: st.pr(), n: nrows as i32, k: k as i32 };
        let mut all = Vec::new();
        let mut tops = Vec::new();
        let mut lows = Vec::new();
        for c in 0..k {
            for part in 0..2 {
                let s = ((c * 2 + part) * 8) as u32;
                for r in 0..l {
                    all.push((s + r as u32, r as i32));
                }
                tops.push((s + a as u32, a as i32));
                if ndrop == 2 {
                    tops.push((s + b as u32, b as i32));
                }
                for r in 0..nrows {
                    lows.push((s + r as u32, r as i32));
                }
            }
        }
        let label = format!("rescale (drop {ndrop}{}) vs host exact", if fold { ", folded scalar" } else { "" });
        if has_ntt {
            // NTT-domain pipeline as used: x in NTT form; INTT tops -> coef -> NTT tmp -> combine; INTT to compare
            let (ar, ap) = st.rows(&all);
            let (tr, tp) = st.rows(&tops);
            let (lr, lp) = st.rows(&lows);
            ck(unsafe { (st.t.ntt_fwd)(&st.ntt_args(x.p(), &ar, &ap, all.len()), st.s()) });
            let xntt = x.read(&st.ctx);
            ck(unsafe { (st.t.ntt_inv)(&st.ntt_args(x.p(), &tr, &tp, tops.len()), st.s()) });
            // ABI 33: the whole rescale, tops' INTT included, in one launch on a copy (PC_TUNE_RS1 >= its rows; else not taken)
            let most = (0..8).map(|t| st.p(t)).max().unwrap_or(u64::MAX);
            let x4 = st.ctx.up(&xntt);
            let one = {
                let lazy = if most < 1 << 28 { 2 } else if most < 1 << 30 { 1 } else { 0 };
                let tmp4 = st.ctx.zeros(2 * k * 8 * N);
                let inv = NttArgs { lazy, snum: 1, ..st.ntt_args(x4.p(), &tr, &tp, tops.len()) };
                let fwd = NttArgs { lazy, eout: x4.p(), ex: x4.c(), es: ds[6].c(), ess: ds[7].c(), epi: ntt_epi::MUL_ADD, ..st.ntt_args(tmp4.p(), &lr, &lp, lows.len()) };
                let rs = RescaleArgs { x: ctref(&x4), tmp: ctref(&tmp4), ..ra };
                let a = ConvNttArgs { inv, fwd, rs, jobs: std::ptr::null(), pool: std::ptr::null(), kind: 1, ns: ndrop as i32, nt: nrows as i32, njobs: 2 * k as i32 };
                match unsafe { (st.t.conv_ntt)(&a, st.s()) } {
                    -2 => false,
                    rc => {
                        ck(rc);
                        // read before tmp4 is freed
                        let _ = x4.read(&st.ctx);
                        true
                    }
                }
            };
            // ABI 14 (drop 2): the same rescale as one rescale_fwd pipeline on a copy (correction generated in the
            // column pass, combine in the row pass's epilogue)
            let x2 = st.ctx.up(&x.read(&st.ctx));
            let tmp2 = st.ctx.zeros(2 * k * 8 * N);
            ck(unsafe { (st.t.rescale_coef)(&ra, st.s()) });
            ck(unsafe { (st.t.ntt_fwd)(&st.ntt_args(tmp.p(), &lr, &lp, lows.len()), st.s()) });
            // ABI 7: the out-of-place combine first (x unchanged), then the in-place one; equal in the NTT domain
            let o3 = st.ctx.zeros(2 * k * 8 * N);
            ck(unsafe { (st.t.rescale_combine_to)(&RescaleCombineToArgs { a: ca, out: ctref(&o3) }, st.s()) });
            ck(unsafe { (st.t.rescale_combine)(&ca, st.s()) });
            let mask = |v: &[u64]| -> Vec<u64> { lows.iter().flat_map(|&(o, _)| v[o as usize * N..(o as usize + 1) * N].to_vec()).collect() };
            out.push(cmp(&format!("rescale_combine_to == rescale_combine (drop {ndrop})"), &mask(&o3.read(&st.ctx)), &mask(&x.read(&st.ctx))));
            if one {
                out.push(cmp(&format!("conv_ntt rescale == rescale_coef + NTT + combine (drop {ndrop}{})", if fold { ", folded" } else { "" }), &mask(&x4.read(&st.ctx)), &mask(&x.read(&st.ctx))));
            }
            if ndrop == 2 {
                let ntt = NttArgs { eout: x2.p(), ex: x2.c(), es: ds[6].c(), ess: ds[7].c(), epi: ntt_epi::MUL_ADD, ..st.ntt_args(tmp2.p(), &lr, &lp, lows.len()) };
                let rs = RescaleArgs { x: ctref(&x2), tmp: ctref(&tmp2), ..ra };
                ck(unsafe { (st.t.rescale_fwd)(&RescaleNttArgs { rs, ntt }, st.s()) });
                out.push(cmp(&format!("rescale_fwd == rescale_coef + NTT + combine (drop 2{})", if fold { ", folded" } else { "" }), &mask(&x2.read(&st.ctx)), &mask(&x.read(&st.ctx))));
            }
            ck(unsafe { (st.t.ntt_inv)(&st.ntt_args(x.p(), &lr, &lp, lows.len()), st.s()) });
            let got = x.read(&st.ctx);
            out.push(cmp(&label, &mask(&got), &mask(&want)));
        } else {
            // no NTT primes at this word size: the same two kernels in the coefficient domain (both are linear maps)
            ck(unsafe { (st.t.rescale_coef)(&ra, st.s()) });
            ck(unsafe { (st.t.rescale_combine)(&ca, st.s()) });
            let got = x.read(&st.ctx);
            let mask = |v: &[u64]| -> Vec<u64> { lows.iter().flat_map(|&(o, _)| v[o as usize * N..(o as usize + 1) * N].to_vec()).collect() };
            out.push(cmp(&format!("{label} (coefficient domain)"), &mask(&got), &mask(&want)));
        }
    }
    out
}

// ================================================================================================ automorphism
fn t_automorph(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let k = 2usize;
    let rows = rs_rows(RS);
    let ih = st.rand_slots(2 * k);
    let ah = st.rand_slots(2 * k);
    let (ind, add) = (st.ctx.up(&ih), st.ctx.up(&ah));
    for (kk, has_add) in [(powmod(5, 7, 2 * N as u64) as u32, false), (powmod(5, 7, 2 * N as u64) as u32, true), (2 * N as u32 - 1, false)] {
        let o = st.ctx.zeros(2 * k * 8 * N);
        let a = AutomorphArgs { out: ctref(&o), inp: ctref(&ind), add: ctref(&add), rs: RS, pr: st.pr(), k: kk, kk: k as i32, nparts: 2, has_add: has_add as i32 };
        ck(unsafe { (st.t.automorph)(&a, st.s()) });
        let mut want = vec![0u64; 2 * k * 8 * N];
        for c in 0..k {
            for part in 0..2 {
                for &r in &rows {
                    for i in 0..N {
                        let s = automorph_slot(kk, i as u32) as usize;
                        let v = ih[idx(c, part, r, s)];
                        want[idx(c, part, r, i)] = if has_add { addmod(v, ah[idx(c, part, r, i)], st.p(r)) } else { v };
                    }
                }
            }
        }
        out.push(cmp(&format!("automorph k={kk}{} vs host permutation", if has_add { " + add" } else { "" }), &o.read(&st.ctx), &want));
    }
    // the permutation is sigma_k: NTT(a(X^k))[o] == NTT(a)[automorph_slot(k, o)] (host, one row)
    if let Some(t) = &st.ntt {
        let p = st.p(0);
        let kk = powmod(5, 7, 2 * N as u64);
        let a = st.rng.vec(N, p);
        let mut b = poly_automorph(&a, kk, p);
        let mut an = a.clone();
        ntt_ref(&mut an, &t.w[0], p);
        ntt_ref(&mut b, &t.w[0], p);
        let g: Vec<u64> = (0..N).map(|o| an[automorph_slot(kk as u32, o as u32) as usize]).collect();
        out.push(cmp("automorph slot rule == sigma_k (host NTT of a(X^k))", &g, &b));
    }
    out
}

// ================================================================================================ encode
fn t_encode(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let wb = st.ctx.wb;
    let nl = if wb == 8 { 2 } else { 3 };
    let scale = (1u64 << 40) as f64;
    let v: Vec<C64> = (0..N / 2).map(|_| C64 { re: 2.0 * st.rng.f64() - 1.0, im: 2.0 * st.rng.f64() - 1.0 }).collect();
    let vflat: Vec<f64> = v.iter().flat_map(|c| [c.re, c.im]).collect();
    let vd = st.ctx.up_f64(&vflat);
    let (sa, sb) = (st.ctx.zeros_wb(2 * N, 8), st.ctx.zeros_wb(2 * N, 8));
    let sc = st.ctx.zeros_wb(N, 8);
    let cm = st.ctx.zeros_wb(1, 8);
    let primes: Vec<u64> = st.primes[..nl].to_vec();
    for (label, df) in [("deg 1", vec![1u64; nl]), ("random deg factor", primes.iter().map(|&p| st.rng.below(p)).collect::<Vec<u64>>())] {
        let dfd = st.ctx.up(&df);
        let o = st.ctx.zeros(nl * N);
        let a = EncodeArgs {
            v: vd.c(),
            a: sa.p(),
            b: sb.p(),
            c: sc.p(),
            cmax: cm.p() as *mut u64,
            out: o.p(),
            deg_factor: dfd.c(),
            pr: st.pr(),
            scale,
            nl: nl as i32,
            pad: 0,
        };
        ck(unsafe { (st.t.encode)(&a, st.s()) });
        let dc = sc.read_f64(&st.ctx);
        let limbs = o.read(&st.ctx);
        let want: Vec<u64> = encode_limbs(&dc, &primes, &df).concat();
        out.push(cmp(&format!("encode scatter ({label}) vs host exact residues"), &limbs, &want));
        if label == "deg 1" {
            // the device FFT: its unrounded coefficients decode back to the slots within 1e-14
            let back = decode(&dc, scale);
            let errs: Vec<f64> = back.iter().zip(&v).map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs())).collect();
            let maxe = errs.iter().cloned().fold(0.0, f64::max);
            let bad = errs.iter().filter(|&&e| e > 1e-14).count() as u64;
            let hc = encode_coeffs(&v, scale);
            let dmax = dc.iter().zip(&hc).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
            // the integer encoding (CRT of the first two limbs, or limb 0 for u64) decoded: CKKS precision, info only
            let ints: Vec<f64> = (0..N)
                .map(|kq| {
                    let x0 = limbs[kq];
                    if wb == 8 {
                        centered(x0, primes[0]) as f64
                    } else {
                        let (p0, p1) = (primes[0], primes[1]);
                        let x1 = limbs[N + kq];
                        let t = mulmod(submod(x1, x0 % p1, p1), invmod(p0 % p1, p1), p1);
                        let x = x0 as u128 + p0 as u128 * t as u128;
                        let m = p0 as u128 * p1 as u128;
                        (if x > m / 2 { x as i128 - m as i128 } else { x as i128 }) as f64
                    }
                })
                .collect();
            let bi = decode(&ints, scale);
            let ie = bi.iter().zip(&v).map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs())).fold(0.0, f64::max);
            out.push(TestResult {
                name: "encode FFT: decode(device coefficients) vs slots (<= 1e-14)".into(),
                bad,
                total: errs.len() as u64,
                note: format!("max err {maxe:.2e}; |dev c - host FFT c| max {dmax:.2e}; integer encode decode err {ie:.2e}"),
            });
        }
    }
    out
}

// ================================================================================================ encrypt
fn t_encrypt(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let wb = st.ctx.wb;
    let nl = 3usize;
    let seed: [u32; 8] = std::array::from_fn(|_| st.rng.next() as u32);
    let seedd = st.ctx.up32(&seed);
    let lim = |st: &mut Setup| -> Vec<u64> { (0..nl * N).map(|x| st.rng.below(st.primes[x / N])).collect() };
    let (sh, eh, mh) = (lim(st), lim(st), lim(st));
    let (sd, ed, md) = (st.ctx.up(&sh), st.ctx.up(&eh), st.ctx.up(&mh));
    let nonce = 7u32;
    for with_m in [true, false] {
        let (c0, c1) = (st.ctx.zeros(nl * N), st.ctx.zeros(nl * N));
        let a = EncryptArgs {
            c0: c0.p(),
            c1: c1.p(),
            s: sd.c(),
            e: ed.c(),
            m: if with_m { md.c() } else { std::ptr::null() },
            seed: seedd.c() as *const u32,
            pr: st.pr(),
            nonce,
            nl: nl as i32,
        };
        ck(unsafe { (st.t.encrypt)(&a, st.s()) });
        let mut w0 = vec![0u64; nl * N];
        let mut w1 = vec![0u64; nl * N];
        for l in 0..nl {
            let p = st.p(l);
            for i in 0..N {
                let j = l * N + i;
                let av = expand_slot(&seed, i, nonce, p, TAG_ENCA, wb);
                w1[j] = av;
                let m = if with_m { mh[j] } else { 0 };
                w0[j] = submod(addmod(eh[j], m, p), mulmod(av, sh[j], p), p);
            }
        }
        let tag = if with_m { "" } else { ", m = 0" };
        out.push(cmp(&format!("encrypt c0 = -a s + e + m{tag} vs host"), &c0.read(&st.ctx), &w0));
        out.push(cmp(&format!("encrypt c1 = a (ENCA expander){tag} vs host"), &c1.read(&st.ctx), &w1));
    }
    out
}

// ================================================================================================ throughput
fn bench(st: &mut Setup) -> Vec<(usize, f32)> {
    let maxrows = 640;
    // its own arena: the transform buffer is the largest single carve (640 rows of 2^16 u64 words = 320 MiB)
    let barena = dev::exact_arena(st.ctx.dev, &[(maxrows * N, st.ctx.wb)]);
    let big = st.ctx.zeros_in(&barena, maxrows * N, st.ctx.wb);
    let mut res = Vec::new();
    for &nr in &[9usize, 54, 63, 108, 324, 640] {
        let list: Vec<(u32, i32)> = (0..nr).map(|i| (i as u32, (i % 8) as i32)).collect();
        let (ro, rp) = st.rows(&list);
        let a = st.ntt_args(big.p(), &ro, &rp, nr);
        let (e0, e1) = (Event::timing(st.ctx.dev).expect("event"), Event::timing(st.ctx.dev).expect("event"));
        let reps = 20;
        let run_new = |st: &Setup| -> f32 {
            for _ in 0..3 {
                ck(unsafe { (st.t.ntt_fwd)(&a, st.s()) });
            }
            e0.record(&st.ctx.s).expect("record");
            for _ in 0..reps {
                ck(unsafe { (st.t.ntt_fwd)(&a, st.s()) });
                ck(unsafe { (st.t.ntt_inv)(&a, st.s()) });
            }
            e1.record(&st.ctx.s).expect("record");
            e1.sync().expect("sync");
            e0.elapsed_ms(&e1).expect("elapsed") / (2 * reps) as f32
        };
        // best of 3 (shared box)
        let mut tn = f32::MAX;
        for _ in 0..3 {
            tn = tn.min(run_new(st));
        }
        res.push((nr, tn * 1e3));
    }
    res
}

// ================================================================================================ sums of products
/// `tensor_sum` over 3 pairs (PC_TUNE_FP_RED) vs host; d2 lands in part 1 of its polynomial (args.cuh).
fn t_tensor_sum(st: &mut Setup) -> Vec<TestResult> {
    const J: usize = 3;
    let h: Vec<Vec<u64>> = (0..2 * J).map(|_| st.rand_slots(2)).collect();
    let d: Vec<Dev> = h.iter().map(|v| st.ctx.up(v)).collect();
    let (o, d2) = (st.ctx.zeros(2 * 8 * N), st.ctx.zeros(2 * 8 * N));
    let (mut a, mut b) = ([ctref(&d[0]); TSUM_MAX], [ctref(&d[J]); TSUM_MAX]);
    for j in 0..J {
        (a[j], b[j]) = (ctref(&d[j]), ctref(&d[J + j]));
    }
    ck(unsafe { (st.t.tensor_sum)(&TensorSumArgs { out: ctref(&o), d2: ctref(&d2), a, b, pr: st.pr(), npairs: J as i32, acc: 0, n: 8, k: 1 }, st.s()) });
    let (mut w01, mut w2) = (vec![0u64; 2 * 8 * N], vec![0u64; 8 * N]);
    for r in 0..8 {
        let p = st.p(r);
        for i in 0..N {
            for j in 0..J {
                let at = |v: &[u64], part| v[idx(0, part, r, i)];
                let (a0, a1, b0, b1) = (at(&h[j], 0), at(&h[j], 1), at(&h[J + j], 0), at(&h[J + j], 1));
                let (x, y, z) = (&mut 0u64, &mut 0u64, &mut 0u64);
                *x = (w01[idx(0, 0, r, i)] + mulmod(a0, b0, p)) % p;
                *y = (w01[idx(0, 1, r, i)] + mulmod(a0, b1, p) + mulmod(a1, b0, p)) % p;
                *z = (w2[r * N + i] + mulmod(a1, b1, p)) % p;
                (w01[idx(0, 0, r, i)], w01[idx(0, 1, r, i)], w2[r * N + i]) = (*x, *y, *z);
            }
        }
    }
    vec![cmp("tensor_sum (3 pairs) vs host: c0, c1", &o.read(&st.ctx), &w01), cmp("tensor_sum (3 pairs) vs host: d2", &d2.read(&st.ctx)[8 * N..], &w2)]
}

/// Weight sums (coeff_rows, coeff_many: PC_TUNE_COEFF_LZ, PC_TUNE_COEFF_INT, PC_TUNE_NTT_FP) vs host.
fn t_coeff(st: &mut Setup) -> Vec<TestResult> {
    const L: usize = 5;
    const T: usize = 9;
    let scale = 1.3e13f64;
    let f: Vec<f32> = (0..2 * T * N)
        .map(|i| match i % 97 {
            0 => 0.0,
            1 => -0.0,
            2 => 1e-20,
            3 => -4000.5,
            _ => (st.rng.below(1 << 32) as f64 / 4294967296.0 - 0.5) as f32,
        })
        .collect();
    let bits: Vec<u32> = f.iter().map(|x| x.to_bits()).collect();
    let fd = st.ctx.up32(&bits);
    let row = |r: usize| fd.at(r * N) as *const f32;
    let w = &st.ntt.as_ref().expect("NTT tables").w;
    // rows in NTT form: [row][l][N]
    let enc: Vec<u64> = (0..2 * T)
        .flat_map(|r| (0..L).map(move |l| (r, l)))
        .flat_map(|(r, l)| {
            let p = st.primes[l];
            let mut v: Vec<u64> = f[r * N..(r + 1) * N].iter().map(|&x| ((x as f64 * scale).round_ties_even() as i64).rem_euclid(p as i64) as u64).collect();
            ntt_ref(&mut v, &w[l], p);
            v
        })
        .collect();
    let cts: Vec<Vec<u64>> = (0..T).map(|_| (0..2 * L * N).map(|i| st.rng.below(st.primes[i / N % L])).collect()).collect();
    let ctd: Vec<Dev> = cts.iter().map(|c| st.ctx.up(c)).collect();
    let o0: Vec<Vec<u64>> = (0..2).map(|_| (0..2 * L * N).map(|i| st.rng.below(st.primes[i / N % L])).collect()).collect();
    let want = |n: usize, k: usize, acc: bool| -> Vec<u64> {
        (0..2 * L * N)
            .map(|i| {
                let (l, e) = (i / N % L, i % N);
                let s: u128 = (0..n).map(|r| enc[((k * n + r) * L + l) * N + e] as u128 * cts[r][i] as u128).sum();
                ((s + if acc { o0[k][i] as u128 } else { 0 }) % st.primes[l] as u128) as u64
            })
            .collect()
    };
    let ctx = &st.ctx;
    let scratch = ctx.zeros(2 * T * L * N);
    let ovf = ctx.zeros_wb(1, 8);
    let t = st.ntt.as_ref().expect("NTT tables");
    let lazy = if st.primes.iter().all(|&p| p < 1 << 28) { 2 } else { 1 };
    let mut out = Vec::new();
    for acc in [false, true] {
        let o = ctx.up(&o0[0]);
        let mut a = CoeffArgs {
            scratch: scratch.p(),
            out: o.p(),
            fw: t.fw.c(),
            fws: t.fws.c(),
            pr: st.pr(),
            overflow: ovf.p() as *mut u64,
            part_stride: (L * N) as u64,
            scale,
            n: T as i32,
            l: L as i32,
            accumulate: acc as i32,
            lazy,
            rows: [std::ptr::null(); COEFF_MAXT],
            ct: [std::ptr::null(); COEFF_MAXT],
            ..Default::default()
        };
        for r in 0..T {
            (a.rows[r], a.ct[r]) = (row(r), ctd[r].c());
        }
        ck(unsafe { (st.t.coeff_sum)(&a, st.s()) });
        out.push(cmp(&format!("coeff_rows (9 terms, 5 rows{}) vs host", if acc { ", accumulate" } else { "" }), &o.read(ctx), &want(T, 0, acc)));
    }
    let many = |n: usize, m: usize, op: i32, acc: bool, outs: &[*mut c_void]| {
        let mut a = CoeffManyArgs {
            scratch: scratch.p(),
            fw: t.fw.c(),
            fws: t.fws.c(),
            pr: st.pr(),
            overflow: ovf.p() as *mut u64,
            part_stride: (L * N) as u64,
            scale,
            n: n as i32,
            m: m as i32,
            l: L as i32,
            accumulate: acc as i32,
            lazy,
            op,
            rows: [std::ptr::null(); COEFF_MAXR],
            ct: [std::ptr::null(); COEFF_MAXT],
            outs: [std::ptr::null_mut(); COEFF_MAXR],
        };
        for r in 0..n * m {
            a.rows[r] = row(r) as *const c_void;
        }
        if op == COEFF_SUM {
            for r in 0..n {
                a.ct[r] = ctd[r].c();
            }
        }
        a.outs[..outs.len()].copy_from_slice(outs);
        ck(unsafe { (st.t.coeff_many)(&a, st.s()) });
    };
    let o: Vec<Dev> = o0.iter().map(|v| ctx.up(v)).collect();
    many(T, 2, COEFF_SUM, true, &[o[0].p(), o[1].p()]);
    for (k, d) in o.iter().enumerate() {
        out.push(cmp(&format!("coeff_many (9 terms, sum {k} of 2, accumulate) vs host"), &d.read(ctx), &want(T, k, true)));
    }
    let s = ctx.zeros(3 * L * N);
    many(3, 1, COEFF_STORE, false, &[s.at(0), s.at(L * N), s.at(2 * L * N)]);
    out.push(cmp("coeff_many (3 rows stored) vs host", &s.read(ctx), &enc[..3 * L * N]));
    out.push(cmp("weight sums: coefficients past the word", &ovf.read(ctx), &[0]));
    out
}

/// conv_ntt, conversions (PC_TUNE_CNTT): two jobs of 4 sources and 4 targets, plain and exact, against the launches it replaces.
fn t_conv_ntt(st: &mut Setup) -> Vec<TestResult> {
    let (ns, nt) = (4usize, 4usize);
    let xh = st.rand_slots(1);
    let xh: Vec<u64> = (0..8 * N).map(|i| xh[i] % st.p(i / N % ns)).collect();
    let (list, sp, tp): (Vec<u32>, Vec<i32>, Vec<i32>) = ((0..8).collect(), (0..8).map(|i| i % 4).collect(), (0..8).map(|i| 4 + i % 4).collect());
    let (ro, rs, rt) = (st.ctx.up32(&list), st.ctx.up_i32(&sp), st.ctx.up_i32(&tp));
    // the row scalars: a factor times N^-1
    let es: Vec<u64> = (0..8).map(|i| mulmod(1 + st.rng.below(st.p(i % 4) - 1), invmod(N as u64 % st.p(i % 4), st.p(i % 4)), st.p(i % 4))).collect();
    let ess: Vec<u64> = es.iter().enumerate().map(|(i, &v)| shoup(v, st.p(i % 4), st.wbits)).collect();
    let (esd, essd) = (st.ctx.up(&es), st.ctx.up(&ess));
    let mut out = Vec::new();
    for exact in [false, true] {
        let mut pool: Vec<u64> = (0..ns as u64).chain(0..ns as u64).chain([1; 4]).chain(0..nt as u64).chain(4..8).collect();
        for _ in 0..ns {
            pool.extend((0..nt).map(|k| st.rng.below(st.p(4 + k))));
        }
        if exact {
            pool.resize(pool.len().next_multiple_of(2), 0);
            for i in 0..ns {
                let b = (1.0 / st.p(i) as f64).to_bits();
                pool.extend([b & 0xFFFF_FFFF, b >> 32]);
            }
            pool.extend((0..nt).map(|k| st.rng.below(st.p(4 + k))));
            pool.resize(pool.len().next_multiple_of(2), 0);
            for i in 0..ns {
                let c = (1u64 << 59) / st.p(i);
                pool.extend([c & 0xFFFF_FFFF, c >> 32]);
            }
        }
        let pd = st.ctx.up(&pool);
        let jw: Vec<u32> = (0..2).flat_map(|j| [4 * j, 4 * j, ns as u32, nt as u32, 0, exact as u32, 1, 0]).collect();
        let jd = st.ctx.up32(&jw);
        let jobs = jd.c() as *const BconvJob;
        let (x, y, x1, y1) = (st.ctx.up(&xh), st.ctx.zeros(8 * N), st.ctx.up(&xh), st.ctx.zeros(8 * N));
        let inv = |b: &Dev| NttArgs { es: esd.c(), ess: essd.c(), snum: 1, ..st.ntt_args(b.p(), &ro, &rs, 8) };
        let fwd = |b: &Dev| st.ntt_args(b.p(), &ro, &rt, 8);
        ck(unsafe { (st.t.ntt_inv)(&inv(&x), st.s()) });
        ck(unsafe { (st.t.bconv)(&BconvArgs { src: x.c(), dst: y.p(), jobs, pool: pd.c(), pr: st.pr(), njobs: 2, max_tgt: nt as i32, kind: 0, pad: 0, hjobs: std::ptr::null() }, st.s()) });
        ck(unsafe { (st.t.ntt_fwd)(&fwd(&y), st.s()) });
        // SAFETY: plain integers and pointers; a conversion does not read `rs`
        let rs0: RescaleArgs = unsafe { std::mem::zeroed() };
        let a = ConvNttArgs { inv: inv(&x1), fwd: fwd(&y1), rs: rs0, jobs, pool: pd.c(), kind: 0, ns: ns as i32, nt: nt as i32, njobs: 2 };
        let name = format!("conv_ntt (2 {} jobs, 4 -> 4) == INTT + bconv + NTT", if exact { "exact" } else { "plain" });
        match unsafe { (st.t.conv_ntt)(&a, st.s()) } {
            -2 => out.push(TestResult { name, bad: 0, total: 0, note: "not taken: PC_TUNE_CNTT, PC_TUNE_SLAB and PC_TUNE_CCOLS off, or this card holds no such cluster".into() }),
            rc => {
                ck(rc);
                out.push(cmp(&name, &y1.read(&st.ctx), &y.read(&st.ctx)));
            }
        }
    }
    out
}

/// ks_steps (PC_TUNE_KS_STEPS): one key switch, 4 Q rows and 4 special ones, as five launches against the eleven they replace,
/// under the identity, a rotation and the conjugation.
fn t_steps(st: &mut Setup) -> Vec<TestResult> {
    let mut out = Vec::new();
    let (q, sp): (Vec<usize>, Vec<usize>) = ((0..4).collect(), (4..8).collect());
    // a conversion from rows `s` to rows `t` of an 8-row slot; its matrix any residues: only equal words are asked for
    let pool = |st: &mut Setup, s: &[usize], t: &[usize]| {
        let ids = |v: &[usize]| v.iter().chain(v).map(|&x| x as u64).collect::<Vec<_>>();
        let mut p = ids(s);
        p.extend(s.iter().map(|_| 1));
        p.extend(ids(t));
        for _ in s {
            p.extend(t.iter().map(|&k| st.rng.below(st.p(k))));
        }
        p.resize(p.len().next_multiple_of(2), 0);
        for &i in s {
            let b = (1.0 / st.p(i) as f64).to_bits();
            p.extend([b & 0xFFFF_FFFF, b >> 32]);
        }
        p.extend(t.iter().map(|&k| st.rng.below(st.p(k))));
        p.resize(p.len().next_multiple_of(2), 0);
        for &i in s {
            let c = (1u64 << 59) / st.p(i);
            p.extend([c & 0xFFFF_FFFF, c >> 32]);
        }
        p
    };
    let (pu, pd) = (pool(st, &q, &sp), pool(st, &sp, &q));
    let (pu, pd) = (st.ctx.up(&pu), st.ctx.up(&pd));
    let job = |o: u32| [8 * o, 8 * o, 4, 4, 0, 1, 1, 0];
    let (ju, jd) = (st.ctx.up32(&job(0)), st.ctx.up32(&[job(0), job(1)].concat()));
    let list = |v: &[usize], parts: usize| (0..parts).flat_map(|c| v.iter().map(move |&r| ((8 * c + r) as u32, r as i32))).collect::<Vec<_>>();
    let ((qr, qp), (sr, sp1)) = (st.rows(&list(&q, 1)), st.rows(&list(&sp, 1)));
    let ((qr2, qp2), (sr2, sp2)) = (st.rows(&list(&q, 2)), st.rows(&list(&sp, 2)));
    let (c1, c0, kb, ka) = (st.rand_slots(1), st.rand_slots(1), st.rand_slots(1), st.rand_slots(1));
    let (c1, c0, kb, ka) = (st.ctx.up(&c1), st.ctx.up(&c0), st.ctx.up(&kb), st.ctx.up(&ka));
    let (kbp, kap) = (st.ctx.up_ptrs(&[kb.c()]), st.ctx.up_ptrs(&[ka.c()]));
    let rows = st.ctx.up32(&(0..8).collect::<Vec<u32>>());
    let digit = st.ctx.up_i32(&[0, 0, 0, 0, -1, -1, -1, -1]);
    let pm = st.per_row(false);
    let (pmd, pms) = (st.ctx.up(&pm), st.ctx.up(&st.shoup_row(&pm)));
    for g in [1u32, 125, 2 * N as u32 - 1] {
        let auto = st.ctx.up32(&[g]);
        let run = |st: &Setup, steps: bool| -> Option<Vec<u64>> {
            let (co, mu, ext, cv, res) = (st.ctx.zeros(8 * N), st.ctx.zeros(8 * N), st.ctx.zeros(16 * N), st.ctx.zeros(16 * N), st.ctx.zeros(16 * N));
            let i1 = NttArgs { src: c1.c(), soff: qr.c() as *const u32, snum: 1, ..st.ntt_args(co.p(), &qr, &qp, 4) };
            let f1 = st.ntt_args(mu.p(), &sr, &sp1, 4);
            let i2 = NttArgs { snum: 1, ..st.ntt_args(ext.p(), &sr2, &sp2, 8) };
            let f2 = NttArgs { epi: ntt_epi::SUB_MUL, eout: res.p(), ex: ext.c(), xnum: 1, es: pmd.c(), ess: pms.c(), ..st.ntt_args(cv.p(), &qr2, &qp2, 8) };
            let ks = KsArgs {
                c1: c1.c(),
                modup: mu.c(),
                c0: c0.c(),
                out0: ext.p(),
                out1: (ext.p() as *mut u32).wrapping_add(8 * N) as *mut c_void,
                kb: kbp.c() as *const *const c_void,
                ka: kap.c() as *const *const c_void,
                autok: auto.c() as *const u32,
                rows: rows.c() as *const u32,
                digit_of: digit.c() as *const i32,
                pmod: pmd.c(),
                pmods: pms.c(),
                pr: st.pr(),
                ct_stride: 0,
                mu_ct_stride: 0,
                mu_digit_stride: 0,
                out_ct_stride: 0,
                out_rot_stride: 0,
                key_digit_stride: 0,
                k: 1,
                r: 1,
                ndig: 1,
                c0_mode: 1,
                nq: 4,
                nrows: 8,
            };
            // SAFETY: plain integers and pointers; a conversion does not read `rs`
            let rs: RescaleArgs = unsafe { std::mem::zeroed() };
            let conv = |inv, fwd, j: &Dev, p: &Dev, n| ConvNttArgs { inv, fwd, rs, jobs: j.c() as *const BconvJob, pool: p.c(), kind: 0, ns: 4, nt: 4, njobs: n };
            let (up, down) = (conv(i1, f1, &ju, &pu, 1), conv(i2, f2, &jd, &pd, 2));
            if steps {
                let key = KeyTab { q_top: -1, nregen: KEY_STORED, ..Default::default() };
                let a = KsStepsArgs { c: up, ks: KsKeyArgs { ks, key }, md: i2, steps: 0, tops: 0 };
                let go = |c: ConvNttArgs, steps: i32| unsafe { (st.t.ks_steps)(&KsStepsArgs { c, steps, ..a }, st.s()) };
                if go(up, ks_step::FIRST | ks_step::SLAB | ks_step::ASK) == -2 {
                    return None;
                }
                ck(go(up, ks_step::FIRST | ks_step::SLAB));
                ck(go(up, ks_step::MIDDLE | ks_step::MD));
                ck(go(down, ks_step::SLAB));
                ck(go(down, ks_step::LAST));
            } else {
                let all = |c: &ConvNttArgs| {
                    ck(unsafe { (st.t.ntt_inv)(&c.inv, st.s()) });
                    let b = BconvArgs { src: c.inv.base, dst: c.fwd.base, jobs: c.jobs, pool: c.pool, pr: st.pr(), njobs: c.njobs, max_tgt: 4, kind: 0, pad: 0, hjobs: std::ptr::null() };
                    ck(unsafe { (st.t.bconv)(&b, st.s()) });
                    ck(unsafe { (st.t.ntt_fwd)(&c.fwd, st.s()) });
                };
                all(&up);
                ck(unsafe { (st.t.ks_dot)(&ks, st.s()) });
                all(&down);
            }
            Some(res.read(&st.ctx))
        };
        let want = run(st, false).unwrap_or_default();
        let name = format!("ks_steps (galois {g}) == the separate launches");
        out.push(match run(st, true) {
            None => TestResult { name, bad: 0, total: 0, note: "not taken: PC_TUNE_KS_STEPS off".into() },
            Some(got) => cmp(&name, &got, &want),
        });
    }
    out
}

// ================================================================================================ driver
fn run_instance(dev: &Device, inst: Instance, do_bench: bool) -> (u64, Vec<String>) {
    let t = match table(inst) {
        Ok(t) => t,
        Err(e) => panic!("{e}"),
    };
    let wb = inst.word_bytes() as usize;
    let wbits = 8 * wb as u32;
    // the checks' peak use (MiB): u16 697, u32 1839, u64 3014
    let arena = dev::arena(dev, [1024, 2304, 3840][wb.trailing_zeros() as usize - 1]);
    let ctx = Ctx { dev, arena: std::cell::Cell::new(&arena), s: Stream::<Compute>::new(dev).expect("stream"), wb };
    let mut rng = Rng(0x1234_5678_9abc_def1 ^ (wb as u64 * 0x9E37_79B9) ^ inst.mm() as u64);
    let (primes, ntt_ok) = match wb {
        4 => (ntt_primes(28, 8), true),
        8 => (ntt_primes(60, 8), true),
        _ => (plain_primes(15, 8), false), // no p = 1 mod 2^17 below 2^16: no NTT at u16
    };
    let pr = ctx.up_wb(&prime_table(&primes, wbits), 8);
    let ntt = ntt_ok.then(|| {
        let mut fw = Vec::new();
        let mut fws = Vec::new();
        let mut iw = Vec::new();
        let mut iws = Vec::new();
        let mut ws = Vec::new();
        let mut ninv = Vec::new();
        for &p in &primes {
            let psi = psi_of(p, &mut rng);
            let (w, i) = twiddles(p, psi);
            fws.extend(w.iter().map(|&x| shoup(x, p, wbits)));
            iws.extend(i.iter().map(|&x| shoup(x, p, wbits)));
            fw.extend(&w);
            iw.extend(&i);
            ws.push(w);
            ninv.push(invmod(N as u64 % p, p));
        }
        let ninvs: Vec<u64> = ninv.iter().zip(&primes).map(|(&x, &p)| shoup(x, p, wbits)).collect();
        Ntt { fw: ctx.up(&fw), fws: ctx.up(&fws), iw: ctx.up(&iw), iws: ctx.up(&iws), ninv: ctx.up(&ninv), ninvs: ctx.up(&ninvs), w: ws }
    });
    let mut st = Setup { ctx, t, inst, wbits, primes, pr, ntt, rng };
    let name = inst.name();
    let has_ntt = st.ntt.is_some();
    type Test = fn(&mut Setup) -> Vec<TestResult>;
    let mut tests: Vec<Test> = Vec::new();
    if has_ntt {
        tests.push(t_ntt);
        if wb == 4 {
            tests.push(t_ntt_wide);
            tests.push(t_ntt_wide28);
        }
    }
    tests.extend([t_bconv as Test, t_bconv_wide, t_bconv_lean, t_ew, t_pt_dot, t_em, t_mul_range, t_ks, t_regen, t_cts, t_keytab, t_pairs, t_rescale, t_automorph]);
    if has_ntt {
        tests.push(t_encode);
    }
    tests.push(t_encrypt);
    if wb == 4 {
        tests.extend([t_tensor_sum as Test, t_coeff, t_conv_ntt, t_steps]);
    }
    let (mut total, mut nchecks) = (0, 0);
    for t in tests {
        for r in t(&mut st) {
            total += if dry() { 0 } else { r.bad };
            nchecks += 1;
            println!(
                "[selftest] {name} | {:<62} | {:>9} mismatches of {:>9}{}",
                r.name,
                r.bad,
                r.total,
                if r.note.is_empty() { String::new() } else { format!(" | {}", r.note) }
            );
        }
    }
    println!("[selftest] {name}: {nchecks} checks, {total} mismatches");
    println!("[selftest] {name}: arena used {} of {} MiB", st.ctx.arena.get().used_bytes() >> 20, st.ctx.arena.get().capacity() >> 20);
    let mut lines = Vec::new();
    if do_bench && st.ntt.is_some() {
        for (nr, us) in bench(&mut st) {
            println!("[selftest] NTT {nr:4} rows: {us:.1} us per transform ({:.2} us/row)", us / nr as f32);
            lines.push(format!("| {name} | {nr} | {us:.1} | {:.2} |", us / nr as f32));
        }
    }
    (total, lines)
}

#[cfg(feature = "ring")]
fn run_ring(dev: &Device, do_bench: bool) -> u64 {
    let mut words = vec![RingWord::U32];
    if ring_table(RingWord::U64, 10).is_ok() {
        words.push(RingWord::U64);
    }
    let (mut bad, mut lines) = (0, Vec::new());
    for w in words {
        let (b, l) = ring::run(dev, w, do_bench);
        bad += b;
        lines.extend(l);
    }
    if !lines.is_empty() {
        println!("[selftest] ring NTT throughput (us per transform of the batch, fwd/inv average; 2^16 x 324 words per batch)");
        println!("| word | log n | rows | best us | best us per 2^16 words | generic us | generic us per 2^16 words |");
        println!("|---|---|---|---|---|---|---|");
        for l in &lines {
            println!("{l}");
        }
    }
    println!("[selftest] ring tables: total mismatches {bad}");
    bad
}
#[cfg(not(feature = "ring"))]
fn run_ring(_: &Device, _: bool) -> u64 {
    panic!("--ring needs pc-kernels built with feature `ring`");
}

/// Host-only: how often FIDESlib's Neal_mult_32 with its single conditional subtraction leaves a result >= p.
fn neal_single_guard_census() {
    let mut rng = Rng(0xfeed_beef);
    for bits in [27u32, 28, 29, 30] {
        let p = plain_primes(bits, 1)[0];
        let c = PrimeConst::new(p, 32);
        let mut bad = 0;
        let n = 1_000_000;
        for it in 0..n {
            // the largest products first, then uniform
            let (a, b) = if it < 1000 { ((p - 1 - it as u64 % 32) as u32, (p - 1 - it as u64 / 32) as u32) } else { (rng.below(p) as u32, rng.below(p) as u32) };
            let prod = a as u64 * b as u64;
            let rx = (prod >> (c.bits - 2)) as u32;
            let mut rb = (((rx << (30 - c.bits)) as u64 * (c.neal_mu as u32) as u64) >> 32) as u32 >> 1;
            rb = rb.wrapping_mul(p as u32);
            let mut lo = (prod as u32).wrapping_sub(rb);
            if lo >= p as u32 {
                lo -= p as u32;
            }
            if lo as u64 != prod % p {
                bad += 1;
            }
        }
        println!("[selftest] host census: Neal_mult_32 single guard, {bits}-bit prime: {bad} of {n} products unreduced");
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let do_bench = !args.iter().any(|a| a == "--no-bench");
    let ring_only = args.iter().any(|a| a == "--ring-only");
    let do_ring = ring_only || args.iter().any(|a| a == "--ring");
    let insts: Vec<Instance> = if ring_only {
        Vec::new()
    } else if args.iter().any(|a| a == "--all") || args.iter().all(|a| a.starts_with("--")) {
        Instance::built()
    } else {
        args.iter()
            .filter(|a| !a.starts_with("--"))
            .map(|a| Instance::from_name(a).unwrap_or_else(|| panic!("unknown instance {a}")))
            .collect()
    };
    let dev = if args.iter().any(|a| a == "--dry") {
        DRY.store(true, std::sync::atomic::Ordering::Relaxed);
        Device::open_host()
    } else {
        Device::open().expect("Device::open")
    };
    let do_bench = do_bench && !dry();
    neal_single_guard_census();
    let mut grand = 0;
    let mut table_lines = Vec::new();
    for inst in &insts {
        let (bad, lines) = run_instance(&dev, *inst, do_bench);
        grand += bad;
        table_lines.extend(lines);
    }
    if do_ring {
        grand += run_ring(&dev, do_bench);
    }
    if !table_lines.is_empty() {
        println!("[selftest] NTT throughput (us per transform, fwd/inv average)");
        println!("| instance | rows | us | us/row |");
        println!("|---|---|---|---|");
        for l in &table_lines {
            println!("{l}");
        }
    }
    if dry() {
        println!("[selftest] dry run: arguments and arenas only, no word was compared");
    }
    println!("[selftest] instances {:?}: total mismatches {grand}", insts.iter().map(|i| i.name()).collect::<Vec<_>>());
    if grand != 0 {
        std::process::exit(1);
    }
}
