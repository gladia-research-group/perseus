//! Base-conversion job tables (seam `BasisConv`: exact HPS with the FMA double estimate, `bconv` kernel), built at
//! setup and launched as one kernel for all jobs. Word-generic `BconvPlan`; the pool layout
//! is the one documented at `BconvJob` in `kernels/args.cuh`.
use crate::context::{Context, DevStrategy, DevWord};
use crate::error::{shape, Result};
use pc_core::modmul::{invmod, mulmod};
use pc_cuda::{launch_result, Arena, Compute, ConstBuf, DBuf, Lane, Stream};
use pc_kernels::{BconvArgs, BconvJob};

/// Most sources one job of the register kernel may have; wider jobs (u32 words) run on `bconv_wide`.
pub const MAX_SRC: usize = 16;
/// Most sources of a wide job (u32 words; `bconv_wide`).
pub const MAX_SRC_WIDE: usize = 48;

/// One conversion: source rows `(limb offset, prime id)` -> target rows, limb offsets relative to `src_off` /
/// `dst_off` (units of N) in the src / dst buffers.
#[derive(Clone, Debug)]
pub struct JobSpec {
    pub src_off: u32,
    pub dst_off: u32,
    pub src: Vec<(u32, u32)>,
    pub tgt: Vec<(u32, u32)>,
    /// HPS-corrected (exact) conversion: the FMA double estimate's rounding (u32 words: from an integer estimate where
    /// that gives the same u, `bconv.cuh`).
    pub exact: bool,
    /// The source rows hold `x_i pre_i` already (`pre_scales`: folded into the INTT's last pass).
    pub prescaled: bool,
    /// Mean-centred fast conversion (with `exact`, at most `MAX_SRC` sources): the exact job's correction `u B` with
    /// u the fast lift's mean `ns / 2` instead of its estimate (odd ns: (ns - 1) / 2 or (ns + 1) / 2 by a hash of the
    /// coefficient), so no bias is left behind, only the lift's zero-mean spread; the fast job's cost.
    pub centre: bool,
}

/// `pre_i = (B / b_i)^-1 mod b_i` of the sources `bp` (`B` their product).
pub fn pre_factors(bp: &[u64]) -> Vec<u64> {
    let ns = bp.len();
    (0..ns).map(|i| invmod((0..ns).filter(|&k| k != i).fold(1u64, |h, k| mulmod(h, bp[k] % bp[i], bp[i])), bp[i])).collect()
}

/// Device job tables of a set of conversions.
pub struct BconvPlan<'a> {
    jobs: ConstBuf<'a, [u32; 8]>,
    pool: ConstBuf<'a, u8>,
    pub njobs: usize,
    pub max_tgt: usize,
    /// Most sources of a job (> MAX_SRC: the wide kernel).
    pub max_src: usize,
    /// `BconvArgs::kind`: 1 to 4 (the low-P key switches' conversions), 13, 14 or 15 when every job is exact with that
    /// many sources (u32 words: a kernel of that body alone), else 0.
    kind: i32,
    /// `BconvArgs::pad` bit 0: every job is one of the tensor-core kernels' (split, at most 16 sources with an exact job's u) with
    /// source primes below 2^31.
    tc: bool,
    /// `BconvArgs::pad` bit 1: every job has its table in the pool (`add_line_tables`).
    tabs: bool,
    /// `BconvArgs::hjobs`; empty: none.
    hjobs: Vec<BconvJob>,
    /// Largest limb read in src / written in dst + 1 (bounds checks at launch).
    pub src_limbs: usize,
    pub dst_limbs: usize,
    /// `src_limbs` / `dst_limbs` of the job prefix `[0, j]` (bounds checks of `run_prefix`).
    prefix_limbs: Vec<(usize, usize)>,
}

/// The pool words of `specs` at word size `W` and the job records.
pub fn build_tables<W: DevWord>(primes: &[u64], specs: &[JobSpec]) -> Result<(Vec<W>, Vec<[u32; 8]>, usize)> {
    let wb = std::mem::size_of::<W>();
    let mut pool: Vec<W> = Vec::new();
    let mut jobs = Vec::with_capacity(specs.len());
    let mut max_tgt = 0;
    let push = |pool: &mut Vec<W>, v: u64| pool.push(W::from_u64(v));
    for j in specs {
        let max = if wb == 4 { MAX_SRC_WIDE } else { MAX_SRC };
        if j.src.is_empty() || j.src.len() > max {
            return Err(shape("bconv job", format!("{} sources (1..={max})", j.src.len())));
        }
        let ns = j.src.len();
        if j.centre && (!j.exact || ns > MAX_SRC) {
            return Err(shape("bconv job", format!("a centred conversion is an exact job of at most {MAX_SRC} sources ({ns})")));
        }
        if ns > MAX_SRC {
            // lazy double-word sums: nsrc (max source - 1) (max target - 1) < 2^(2 bits)
            let ms = j.src.iter().map(|&(_, p)| primes[p as usize]).max().unwrap_or(0) as u128;
            let mt = j.tgt.iter().map(|&(_, p)| primes[p as usize]).max().unwrap_or(0) as u128;
            if ns as u128 * ms.saturating_sub(1) * mt.saturating_sub(1) >= 1u128 << (16 * wb) {
                return Err(shape("bconv job", format!("{ns} sources overflow the lazy double-word sum")));
            }
        }
        let off = pool.len();
        let bp: Vec<u64> = j.src.iter().map(|&(_, p)| primes[p as usize]).collect();
        for &(r, _) in &j.src {
            push(&mut pool, r as u64);
        }
        for &(_, p) in &j.src {
            push(&mut pool, p as u64);
        }
        // pre_i = (B / b_i)^-1 mod b_i
        for v in pre_factors(&bp) {
            push(&mut pool, v);
        }
        for &(r, _) in &j.tgt {
            push(&mut pool, r as u64);
        }
        for &(_, p) in &j.tgt {
            push(&mut pool, p as u64);
        }
        // M[i][t] = (B / b_i) mod t
        for i in 0..ns {
            for &(_, tp) in &j.tgt {
                let t = primes[tp as usize];
                push(&mut pool, (0..ns).filter(|&k| k != i).fold(1u64, |v, k| mulmod(v, bp[k] % t, t)));
            }
        }
        if j.exact {
            // rb_i = 1/b_i as f64, 8/sizeof(W) little-endian words each, the first 8-byte aligned in the pool
            while (pool.len() * wb) % 8 != 0 {
                pool.push(W::ZERO);
            }
            for &b in &bp {
                let bits = (1.0f64 / b as f64).to_bits();
                for w in 0..8 / wb {
                    let part = if wb == 8 { bits } else { (bits >> (8 * wb * w)) & ((1u64 << (8 * wb)) - 1) };
                    push(&mut pool, part);
                }
            }
            for &(_, tp) in &j.tgt {
                let t = primes[tp as usize];
                let bm = bp.iter().fold(1u64, |m, &b| mulmod(m, b % t, t));
                push(&mut pool, bm);
            }
            // c_i = floor(2^59 / b_i) as u64 (the integer estimate, u32 words), the first 8-byte aligned
            while (pool.len() * wb) % 8 != 0 {
                pool.push(W::ZERO);
            }
            for &b in &bp {
                let c = (1u64 << 59) / b;
                for w in 0..8 / wb {
                    push(&mut pool, if wb == 8 { c } else { (c >> (8 * wb * w)) & ((1u64 << (8 * wb)) - 1) });
                }
            }
        }
        max_tgt = max_tgt.max(j.tgt.len());
                // u32 words, every target below 2^30: the sums reduced as hi 2^32 + lo in 32-bit products (`BconvJob::split`)
        // (exact: the sum takes u (t - B mod t) more, u <= ns)
        let (ms, mt) = (bp.iter().max().copied().unwrap_or(0) as u128, j.tgt.iter().map(|&(_, tp)| primes[tp as usize]).max().unwrap_or(0) as u128);
        let split = wb == 4 && mt < 1 << 30 && (!j.exact || ns as u128 * (ms.saturating_sub(1) * mt.saturating_sub(1) + mt) < 1 << 64);
        jobs.push([j.src_off, j.dst_off, ns as u32, j.tgt.len() as u32, off as u32, if j.centre { 2 } else { j.exact as u32 }, j.prescaled as u32, split as u32]);
    }
    Ok((pool, jobs, max_tgt))
}

/// PC_TUNE_BCONV_TAB or PC_TUNE_BCONV_QUICK > 0: plans carry the tables of the short launches' kernels (`kernels/bconv_table.cuh`).
fn tables_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| ["PC_TUNE_BCONV_TAB", "PC_TUNE_BCONV_QUICK"].iter().any(|k| std::env::var(k).ok().and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(0) > 0))
}

/// `BconvArgs::pad` bit 0 of these jobs (`BconvPlan::tc`).
fn all_tc<W: DevWord>(primes: &[u64], specs: &[JobSpec], jobs: &[[u32; 8]]) -> bool {
    std::mem::size_of::<W>() == 4
        && jobs.iter().all(|j| j[7] & 1 == 1 && j[2] + (j[5] != 0) as u32 <= MAX_SRC as u32)
        && specs.iter().flat_map(|j| &j.src).all(|&(_, p)| primes[p as usize] < 1 << 31)
}

/// Appends every job's table to the pool, one for all jobs of the same rows, and its place to the job (`split >> 1`, in
/// 16 bytes from the pool's start).
fn add_line_tables<W: DevWord>(primes: &[u64], specs: &[JobSpec], pool: &mut Vec<W>, jobs: &mut [[u32; 8]]) {
    let words: Vec<u32> = pool.iter().map(|w| w.to_u64() as u32).collect();
    let mut at = std::collections::HashMap::new();
    for (j, r) in specs.iter().zip(jobs) {
        let place = *at.entry((&j.src, &j.tgt, j.exact, j.prescaled)).or_insert_with(|| {
            while pool.len() % 4 != 0 {
                pool.push(W::ZERO);
            }
            let place = (pool.len() / 4) as u32;
            // SAFETY: r[4] is where build_tables put this job's words; the table is as long as the kernels' side says
            let t = unsafe {
                let mut t = vec![0u32; pc_kernels::pc_bconv_table_words(r[3] as i32) as usize];
                pc_kernels::pc_bconv_table(words[r[4] as usize..].as_ptr(), r[2] as i32, r[3] as i32, j.exact as i32, j.prescaled as i32, primes.as_ptr(), t.as_mut_ptr());
                t
            };
            pool.extend(t.into_iter().map(|v| W::from_u64(v as u64)));
            place
        });
        r[7] = 1 | place << 1;
    }
}

/// `BconvArgs::hjobs` (`kernels/bconv_quick.cuh`) of jobs with their tables: the records with
/// `src_off` the first source's row and `prescaled` the table's shift; empty unless every job is prescaled and reads
/// consecutive rows.
fn host_jobs<W: DevWord>(specs: &[JobSpec], pool: &[W], jobs: &[[u32; 8]]) -> Vec<BconvJob> {
    if !specs.iter().all(|j| j.prescaled && j.src.windows(2).all(|w| w[1].0 == w[0].0 + 1)) {
        return Vec::new();
    }
    specs
        .iter()
        .zip(jobs)
        .map(|(j, r)| BconvJob {
            src_off: r[0] + j.src[0].0,
            dst_off: r[1],
            nsrc: r[2],
            ntgt: r[3],
            pool_off: r[4],
            exact: r[5],
            prescaled: if j.exact { pool[4 * (r[7] >> 1) as usize + TAB_SHIFT].to_u64() as u32 } else { 0 },
            split: r[7],
        })
        .collect()
}
/// kernels/bconv_table.cuh TAB_SHIFT.
const TAB_SHIFT: usize = 94;

impl<'a> BconvPlan<'a> {
    pub fn new<S: Lane, W: DevWord>(arena: &'a Arena, s: &Stream<S>, primes: &[u64], specs: &[JobSpec]) -> Result<Self> {
        let (mut pool, mut jobs, max_tgt) = build_tables::<W>(primes, specs)?;
        let tc = all_tc::<W>(primes, specs, &jobs);
        let tabs = tc && tables_on();
        if tabs {
            add_line_tables(primes, specs, &mut pool, &mut jobs);
        }
        let hjobs = if tabs { host_jobs(specs, &pool, &jobs) } else { Vec::new() };
        // the pool travels as bytes so the ConstBuf element type does not depend on W
        let bytes: Vec<u8> = pool.iter().flat_map(|w| w.to_u64().to_le_bytes()[..std::mem::size_of::<W>()].to_vec()).collect();
        let src_limbs = specs.iter().flat_map(|j| j.src.iter().map(move |r| (j.src_off + r.0) as usize + 1)).max().unwrap_or(0);
        let dst_limbs = specs.iter().flat_map(|j| j.tgt.iter().map(move |r| (j.dst_off + r.0) as usize + 1)).max().unwrap_or(0);
        let mut prefix_limbs = Vec::with_capacity(specs.len());
        let (mut ms, mut md) = (0, 0);
        for j in specs {
            ms = j.src.iter().map(|r| (j.src_off + r.0) as usize + 1).fold(ms, usize::max);
            md = j.tgt.iter().map(|r| (j.dst_off + r.0) as usize + 1).fold(md, usize::max);
            prefix_limbs.push((ms, md));
        }
        Ok(BconvPlan {
            jobs: ConstBuf::new(arena, "bconv.jobs", s, &jobs)?,
            pool: ConstBuf::new(arena, "bconv.pool", s, &bytes)?,
            njobs: specs.len(),
            max_tgt,
            max_src: specs.iter().map(|j| j.src.len()).max().unwrap_or(0),
            kind: match specs.first() {
                Some(f) if std::mem::size_of::<W>() == 4 && (f.src.len() <= 4 || (13..=15).contains(&f.src.len())) && specs.iter().all(|j| j.exact && j.src.len() == f.src.len()) => f.src.len() as i32,
                _ => 0,
            },
            tc,
            tabs,
            hjobs,
            src_limbs,
            dst_limbs,
            prefix_limbs,
        })
    }

    /// The job records and their pool, for a launch that runs jobs `[0, n)` inside its transforms (`ntt::conv_ntt`).
    pub(crate) fn tables(&self) -> (*const BconvJob, *const std::ffi::c_void) {
        (self.jobs.dptr() as *const BconvJob, self.pool.vptr())
    }

    /// Device bytes of a plan (MemPlan sections for owners that size ahead).
    pub fn bytes<W: DevWord>(primes: &[u64], specs: &[JobSpec]) -> Result<usize> {
        let (mut pool, mut jobs, _) = build_tables::<W>(primes, specs)?;
        if tables_on() && all_tc::<W>(primes, specs, &jobs) {
            add_line_tables(primes, specs, &mut pool, &mut jobs);
        }
        Ok(Arena::bytes_for::<[u32; 8]>(jobs.len()) + Arena::bytes_for::<W>(pool.len()))
    }

    /// Run every job: coefficient-form rows of `src` -> rows of `dst`.
    pub fn run<W: DevWord, M: DevStrategy<W>>(
        &self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        src: &DBuf<'_, Compute, W>,
        dst: &mut DBuf<'_, Compute, W>,
    ) -> Result<()> {
        self.run_prefix(ctx, s, src, 0, dst, 0, self.njobs)
    }

    /// Run jobs `[0, njobs)` with the job offsets taken relative to element offsets `src_at` / `dst_at` of the
    /// buffers (a plan built for `k_max` ciphertexts ordered by ciphertext runs the first `k` with a prefix, at any
    /// ciphertext of a larger buffer).
    #[allow(clippy::too_many_arguments)]
    pub fn run_prefix<W: DevWord, M: DevStrategy<W>>(
        &self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        src: &DBuf<'_, Compute, W>,
        src_at: usize,
        dst: &mut DBuf<'_, Compute, W>,
        dst_at: usize,
        njobs: usize,
    ) -> Result<()> {
        if njobs == 0 {
            return Ok(());
        }
        let n = ctx.lay.n;
        let (sl, dl) = *self.prefix_limbs.get(njobs - 1).ok_or_else(|| shape("bconv run", format!("{njobs} jobs of a {}-job plan", self.njobs)))?;
        if src_at + sl * n > src.len() || dst_at + dl * n > dst.len() {
            return Err(shape("bconv run", format!("plan spans {sl}/{dl} limbs at {src_at}/{dst_at}, buffers hold {}/{} words", src.len(), dst.len())));
        }
        // offsets checked against the buffer lengths above
        let (src, dst) = unsafe { (src.dptr().add(src_at) as *const std::ffi::c_void, dst.dptr_mut().add(dst_at) as *mut std::ffi::c_void) };
        self.launch(ctx, s, src, dst, njobs)
    }

    /// `run_prefix` with the source at `src`: the caller's to know that it holds `prefix_limbs` limbs.
    pub(crate) fn run_from<W: DevWord, M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, src: *const std::ffi::c_void, dst: &mut DBuf<'_, Compute, W>, njobs: usize) -> Result<()> {
        let (_, dl) = *self.prefix_limbs.get(njobs.wrapping_sub(1)).ok_or_else(|| shape("bconv run", format!("{njobs} jobs of a {}-job plan", self.njobs)))?;
        if dl * ctx.lay.n > dst.len() {
            return Err(shape("bconv run", format!("plan spans {dl} limbs, buffer holds {} words", dst.len())));
        }
        self.launch(ctx, s, src, dst.vptr_mut(), njobs)
    }

    fn launch<W: DevWord, M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, src: *const std::ffi::c_void, dst: *mut std::ffi::c_void, njobs: usize) -> Result<()> {
        const _: () = assert!(std::mem::size_of::<BconvJob>() == std::mem::size_of::<[u32; 8]>());
        let a = BconvArgs {
            src,
            dst,
            jobs: self.jobs.dptr() as *const BconvJob,
            pool: self.pool.vptr(),
            pr: ctx.pr(),
            njobs: njobs as i32,
            max_tgt: self.max_tgt as i32,
            kind: self.kind,
            pad: self.tc as i32 | (self.tabs as i32) << 1,
            hjobs: if self.hjobs.is_empty() { std::ptr::null() } else { self.hjobs.as_ptr() },
        };
        // SAFETY: job records are BconvJob-sized u32 octets; limb ranges checked above; src/dst are distinct borrows
        let f = if self.max_src > MAX_SRC { ctx.table.bconv_wide } else { ctx.table.bconv };
        launch_result("bconv", unsafe { f(&a, s.raw()) })?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `add_line_tables`: each job finds its own rows, primes and constants at its place; jobs of the same rows share one.
    #[test]
    fn line_tables() {
        let primes: Vec<u64> = vec![268369921, 268238849, 267780097, 267714561, 267386881, 266993665, 266797057, 266600449];
        let job = |off: u32, src: &[u32], tgt: &[u32], exact: bool| JobSpec {
            src_off: off,
            dst_off: off + 1,
            src: src.iter().map(|&t| (t + 3, t)).collect(),
            tgt: tgt.iter().map(|&t| (t + 5, t)).collect(),
            exact,
            prescaled: true,
            centre: false,
        };
        let specs = [job(0, &[0, 1, 2], &[3, 4, 5, 6, 7], true), job(9, &[4], &[1, 2], false), job(20, &[0, 1, 2], &[3, 4, 5, 6, 7], true)];
        let (mut pool, mut jobs, _) = build_tables::<u32>(&primes, &specs).unwrap();
        let before = pool.clone();
        assert!(all_tc::<u32>(&primes, &specs, &jobs));
        add_line_tables(&primes, &specs, &mut pool, &mut jobs);
        assert_eq!(pool[..before.len()], before[..]);
        assert!(all_tc::<u32>(&primes, &specs, &jobs));
        assert_eq!(jobs[0][7], jobs[2][7]);
        assert_ne!(jobs[0][7], jobs[1][7]);
        // the host's copy: the first source's row in src_off, the shift of u where the job is exact; none for scattered sources
        let h = host_jobs(&specs, &pool, &jobs);
        assert_eq!(h.iter().map(|j| (j.src_off, j.dst_off, j.prescaled, j.split)).collect::<Vec<_>>(), [(3, 1, 27, jobs[0][7]), (16, 10, 0, jobs[1][7]), (23, 21, 27, jobs[2][7])]);
        assert!(host_jobs(&[job(0, &[0, 2], &[3], true)], &pool, &jobs[..1]).is_empty());
        for (j, r) in specs.iter().zip(&jobs) {
            let t = &pool[4 * (r[7] >> 1) as usize..];
            let (ns, nt) = (j.src.len(), j.tgt.len());
            for (i, &(row, p)) in j.src.iter().enumerate() {
                assert_eq!(t[4 * i..4 * i + 4], [row, pool[r[4] as usize + 2 * ns + i], 0, primes[p as usize] as u32]);
                let c = t[64 + 2 * i] as u64 | (t[65 + 2 * i] as u64) << 32;
                assert_eq!(c, if j.exact { (1 << 59) / primes[p as usize] } else { 0 });
            }
            let bytes = 96 + 4 * nt.next_multiple_of(4);
            for (k, &(row, tp)) in j.tgt.iter().enumerate() {
                let p = primes[tp as usize];
                assert_eq!(t[96 + 4 * k..100 + 4 * k], [p as u32, ((1u64 << 48) / p) as u32, row, (p as u32).wrapping_neg()]);
                // source 0's constant back from its bytes: byte e of w 2^(8 a) mod p sits at byte a of the (e)th word
                let at = |e: usize| t[bytes + ((k >> 2) * 32 + 4 * (2 * (k & 3) + (e & 1))) * 8 + (e >> 1) * 2];
                let w = (0..4).fold(0u32, |v, e| v | (at(e) & 255) << (8 * e));
                assert_eq!(w, pool[r[4] as usize + 3 * ns + 2 * nt + k]);
            }
        }
    }
}
