//! Packed frames: a bottom-level ciphertext switched to the pack secret `t` so that its c1 lies in the subring
//! Z[X^k] (k = `sub`), n / k coefficients on the wire instead of n.
//!
//! The switch splits c1 (raised to the bottom key's modulus Q P') by coefficient class: d_j = the coefficients of c1
//! at the exponents = j mod k, so c1 = sum_j d_j. Key j is (b_j, a'_j) with a'_j = X^-j a_j(X^k), a_j uniform over
//! the n / k coefficients of the subring, and b_j = e_j - a'_j t + P' s on the Q rows (e_j - a'_j t on the special
//! ones). Then sum_j d_j a'_j has exponents = 0 mod k only, and
//!   P' c0 + sum_j d_j b_j + (sum_j d_j a'_j) t = P' (c0 + c1 s) + sum_j d_j e_j   (mod Q P'),
//! a ciphertext of the same plaintext under t after the division by P'. Class i of b_j is an RLWE sample of the
//! ring of n / k coefficients at Q P' under t's class (i + j) mod k (t = sum_i X^i t_i(X^k), dense ternary).
//!
//! The client decrypts on the small ring: c1(X^k) t = sum_i X^i (c1 t_i)(X^k).
use super::{mm, Client};
use crate::error::{Error, Result};
use crate::ntt::Ntt;
use crate::wire::CtWire;
use pc_core::keys::{wide_err_max, wide_err_shift_of, Prng, WideErr};
use pc_core::params::nbtheory::product_bits;
use pc_core::params::{find_ring_dim, Chain, Security};
use rayon::prelude::*;

/// Row `r` (the `r`-th of the key's rows, prime `p`) of a'_j = X^-j a_j(X^k) in coefficient form: a_j's n / k
/// coefficients drawn from `seed` (stream `j << 8 | r`), coefficient i at exponent k i - j (i = 0: -a at n - j).
pub fn pack_a_row(seed: &[u32; 8], j: usize, r: usize, p: u64, k: usize, out: &mut [u32]) {
    let n = out.len();
    let mut a = vec![0u32; n / k];
    Prng::from_seed(*seed, (j << 8 | r) as u32).fill_below(p, &mut a);
    out.fill(0);
    for (i, &v) in a.iter().enumerate() {
        if i == 0 && j > 0 {
            out[n - j] = if v == 0 { 0 } else { (p - v as u64) as u32 };
        } else {
            out[k * i - j] = v;
        }
    }
}

/// Prime ids of a pack key's rows: the bottom level's Q ids, then the bottom key's special ids.
pub fn pack_row_ids(chain: &Chain) -> Vec<usize> {
    (0..chain.level_unit).chain(chain.q.len()..chain.q.len() + chain.p_sparse).collect()
}

/// The `a` half of a pack key of stride `k` from its seed, `[k][row][N]` words in eval form over `pack_row_ids`
/// (the server's side of `pack_keygen`).
pub fn pack_a_eval(chain: &Chain, k: usize, seed: &[u32; 8]) -> Result<Vec<u32>> {
    let n = chain.n;
    check_stride_shape(n, k)?;
    let (primes, roots) = (chain.primes(), chain.roots());
    let ids = pack_row_ids(chain);
    let rows = ids.len();
    let ntt = ids.iter().map(|&id| Ntt::new(primes[id], roots[id], n)).collect::<Result<Vec<_>>>()?;
    let mut out = vec![0u32; k * rows * n];
    out.par_chunks_mut(n).enumerate().for_each(|(i, a)| {
        let (j, r) = (i / rows, i % rows);
        pack_a_row(seed, j, r, primes[ids[r]], k, a);
        ntt[r].fwd(a);
    });
    Ok(out)
}

/// Negacyclic products of real polynomials of 2 n coefficients in double precision: a polynomial is folded to the n
/// complex points (a_j + i a_{j + n}) zeta^j (zeta = e^{i pi / 2n}), whose DFT is its values at zeta^(4 k + 1). Real
/// and imaginary parts in separate arrays, so that the loops vectorize.
struct NegFft {
    /// zeta^j, j < n.
    tw: [Vec<f64>; 2],
    /// e^{i pi j / h}, j < h, at h - 1 + j, for the half block lengths h = 1, 2, .., n / 2.
    w: [Vec<f64>; 2],
}

/// 1.5 * 2^52: x + MAGIC holds round(x) in its low mantissa bits (two's complement) for |x| < 2^51.
const MAGIC: f64 = 6755399441055744.0;

impl NegFft {
    fn new(n: usize) -> Self {
        let angle = |j: usize, m: usize| std::f64::consts::PI * j as f64 / m as f64;
        let hs = || (0..n.trailing_zeros()).flat_map(|l| (0..1usize << l).map(move |j| (j, 1usize << l)));
        NegFft {
            tw: [(0..n).map(|j| angle(j, 2 * n).cos()).collect(), (0..n).map(|j| angle(j, 2 * n).sin()).collect()],
            w: [hs().map(|(j, h)| angle(j, h).cos()).collect(), hs().map(|(j, h)| angle(j, h).sin()).collect()],
        }
    }

    /// In place, the values (bit-reversed order) of the polynomial with coefficients `re` (0..n) and `im` (n..2 n).
    fn fwd(&self, re: &mut [f64], im: &mut [f64]) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is present (checked at run time)
                unsafe { fwd_avx2(self, re, im) };
                return;
            }
        }
        fwd_plain(self, re, im);
    }

    /// The coefficients, rounded and masked, of the product of the polynomials with the values `f` and `t` (`t`
    /// scaled by 1 / n).
    fn prod(&self, f: &[Vec<f64>; 2], t: &[Vec<f64>; 2], mask: u64, out: &mut [u64]) {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 is present (checked at run time)
                unsafe { prod_avx2(self, f, t, mask, out) };
                return;
            }
        }
        prod_plain(self, f, t, mask, out);
    }
}

#[inline(always)]
fn fwd_plain(t: &NegFft, re: &mut [f64], im: &mut [f64]) {
    let n = t.tw[0].len();
    for ((a, b), (&c, &s)) in re.iter_mut().zip(im.iter_mut()).zip(t.tw[0].iter().zip(&t.tw[1])) {
        (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
    }
    let mut h = n / 2;
    while h > 0 {
        let (wr, wi) = (&t.w[0][h - 1..2 * h - 1], &t.w[1][h - 1..2 * h - 1]);
        match h {
            1 => stage::<1>(re, im, wr, wi, false),
            2 => stage::<2>(re, im, wr, wi, false),
            4 => stage::<4>(re, im, wr, wi, false),
            8 => stage::<8>(re, im, wr, wi, false),
            _ => {
                for (br, bi) in re.chunks_exact_mut(2 * h).zip(im.chunks_exact_mut(2 * h)) {
                    let ((ur, vr), (ui, vi)) = (br.split_at_mut(h), bi.split_at_mut(h));
                    for ((((ur, vr), ui), vi), (&c, &s)) in ur.iter_mut().zip(vr).zip(ui).zip(vi).zip(wr.iter().zip(wi)) {
                        let (xr, xi) = (*ur - *vr, *ui - *vi);
                        (*ur, *ui) = (*ur + *vr, *ui + *vi);
                        (*vr, *vi) = (xr * c - xi * s, xr * s + xi * c);
                    }
                }
            }
        }
        h /= 2;
    }
}

/// One stage over blocks of 2 H points, H small (the block loaded, its butterflies unrolled): `inv` the inverse
/// transform's (v times the conjugate root, then the sum and the difference), else the forward one's.
#[inline(always)]
fn stage<const H: usize>(re: &mut [f64], im: &mut [f64], wr: &[f64], wi: &[f64], inv: bool) {
    let (wr, wi): ([f64; H], [f64; H]) = (wr.try_into().unwrap(), wi.try_into().unwrap());
    for (br, bi) in re.chunks_exact_mut(2 * H).zip(im.chunks_exact_mut(2 * H)) {
        let ((ur, vr), (ui, vi)) = (br.split_at_mut(H), bi.split_at_mut(H));
        let (a, b, c, d): ([f64; H], [f64; H], [f64; H], [f64; H]) = ((&*ur).try_into().unwrap(), (&*ui).try_into().unwrap(), (&*vr).try_into().unwrap(), (&*vi).try_into().unwrap());
        for j in 0..H {
            if inv {
                let (yr, yi) = (c[j] * wr[j] + d[j] * wi[j], d[j] * wr[j] - c[j] * wi[j]);
                (ur[j], ui[j], vr[j], vi[j]) = (a[j] + yr, b[j] + yi, a[j] - yr, b[j] - yi);
            } else {
                let (xr, xi) = (a[j] - c[j], b[j] - d[j]);
                (ur[j], ui[j], vr[j], vi[j]) = (a[j] + c[j], b[j] + d[j], xr * wr[j] - xi * wi[j], xr * wi[j] + xi * wr[j]);
            }
        }
    }
}

#[inline(always)]
fn prod_plain(t: &NegFft, f: &[Vec<f64>; 2], g: &[Vec<f64>; 2], mask: u64, out: &mut [u64]) {
    let n = t.tw[0].len();
    let mut re: Vec<f64> = f[0].iter().zip(&f[1]).zip(g[0].iter().zip(&g[1])).map(|((&a, &b), (&c, &d))| a * c - b * d).collect();
    let mut im: Vec<f64> = f[0].iter().zip(&f[1]).zip(g[0].iter().zip(&g[1])).map(|((&a, &b), (&c, &d))| a * d + b * c).collect();
    let mut h = 1;
    while h < n {
        let (wr, wi) = (&t.w[0][h - 1..2 * h - 1], &t.w[1][h - 1..2 * h - 1]);
        match h {
            1 => stage::<1>(&mut re, &mut im, wr, wi, true),
            2 => stage::<2>(&mut re, &mut im, wr, wi, true),
            4 => stage::<4>(&mut re, &mut im, wr, wi, true),
            8 => stage::<8>(&mut re, &mut im, wr, wi, true),
            _ => {
                for (br, bi) in re.chunks_exact_mut(2 * h).zip(im.chunks_exact_mut(2 * h)) {
                    let ((ur, vr), (ui, vi)) = (br.split_at_mut(h), bi.split_at_mut(h));
                    for ((((ur, vr), ui), vi), (&c, &s)) in ur.iter_mut().zip(vr).zip(ui).zip(vi).zip(wr.iter().zip(wi)) {
                        let (yr, yi) = (*vr * c + *vi * s, *vi * c - *vr * s);
                        (*vr, *vi) = (*ur - yr, *ui - yi);
                        (*ur, *ui) = (*ur + yr, *ui + yi);
                    }
                }
            }
        }
        h *= 2;
    }
    let (lo, hi) = out.split_at_mut(n);
    for (((lo, hi), (&a, &b)), (&c, &s)) in lo.iter_mut().zip(hi).zip(re.iter().zip(&im)).zip(t.tw[0].iter().zip(&t.tw[1])) {
        *lo = (a * c + b * s + MAGIC).to_bits() & mask;
        *hi = (b * c - a * s + MAGIC).to_bits() & mask;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fwd_avx2(t: &NegFft, re: &mut [f64], im: &mut [f64]) {
    fwd_plain(t, re, im)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prod_avx2(t: &NegFft, f: &[Vec<f64>; 2], g: &[Vec<f64>; 2], mask: u64, out: &mut [u64]) {
    prod_plain(t, f, g, mask, out)
}

/// A packed frame's plaintext: coefficient k x + i from `p[i][x]` (c1 t_i as a word of `b1` bits) and c0's word
/// `y[k x + i]` of `b0` bits, round((p / 2^b1 + y / 2^b0) q) mod q, centred.
fn pack_combine(p: &[&[u64]], y: &[u64], out: &mut [i128], q: u64, b0: u32, b1: u32) {
    let k = p.len();
    // the sum in units of 2^-63 (below 2^64): its product with q is the quotient from bit 63 up
    let (s0, s1, h) = (63 - b0, 63 - b1, (q / 2) as i64);
    for (x, (o, y)) in out.chunks_exact_mut(k).zip(y.chunks_exact(k)).enumerate() {
        for ((o, &y), p) in o.iter_mut().zip(y).zip(p) {
            let w = ((p[x] << s1) + (y << s0)) as u128 * q as u128;
            // at most 2 q: less q once past q / 2, twice past 3 q / 2 (counted: the compares are coin flips)
            let v = ((w >> 63) as u64 + (w as u64 >> 62 & 1)) as i64;
            *o = (v - q as i64 * ((v > h) as i64 + (v > h + q as i64) as i64)) as i128;
        }
    }
}

/// The pack secret on the small ring: the values (`NegFft`) of its `k` coefficient classes t_i.
pub(super) struct PackTabs {
    k: usize,
    fft: NegFft,
    t: Vec<[Vec<f64>; 2]>,
}

/// The smallest ring degree N / k a pack key's coefficient classes may have on any chain (smaller degrees are not
/// analysed); `pack_min_degree` raises it to what the key's modulus needs.
pub const PACK_MIN_DEGREE: usize = 8192;

/// Bit length of the modulus a pack key is published at, the product of its rows' primes (`pack_row_ids`), measured
/// as `Chain::generate` measures log QP.
fn pack_modulus_bits(chain: &Chain) -> u32 {
    let primes = chain.primes();
    product_bits(&pack_row_ids(chain).iter().map(|&id| primes[id]).collect::<Vec<_>>())
}

/// Error shift t of a pack key: its error is `e = g 2^t + u - 2^(t-1)` (`pc_core::keys::WideErr`), sigma 2^t wide,
/// with t from `pc_core::keys::wide_err_shift_of` over its rows, as for the sparse-secret keys of the same bottom
/// shape. The switch adds sum_j d_j e_j / P' (digits below the bottom modulus q0, N terms over the k classes), which t
/// keeps well below 1/2, the switch's own rounding (`pack_wide_error_stays_below_the_rounding`); 0 when P' leaves no
/// room.
fn pack_err_shift(chain: &Chain) -> u32 {
    wide_err_shift_of(chain, chain.level_unit - 1, chain.p_sparse)
}

/// The HE standard's ring dimension for a key of a `bits`-bit modulus and an error `shift` bits wider than sigma, at
/// `security`. The attacks see the modulus over the error, so the key reads as `bits - shift` bits (upstream's
/// `security/results/summary.md`, "Wide error vs a smaller modulus"). None without a security level
/// (`Security::NotSet`), whose log QP `Chain::generate` does not check either.
fn standard_degree(security: Security, bits: u32, shift: u32) -> Option<usize> {
    match security {
        Security::NotSet => None,
        level => Some(find_ring_dim(level, bits.saturating_sub(shift)) as usize),
    }
}

fn pack_standard_degree(chain: &Chain) -> Option<usize> {
    standard_degree(chain.spec.security, pack_modulus_bits(chain), pack_err_shift(chain))
}

/// The smallest degree N / k a pack key's coefficient classes may have on `chain`. Each class is an RLWE sample of
/// that degree at the key's modulus under a dense ternary secret, with the key's error (`pack_err_shift`), so the
/// degree meets the HE standard for that modulus over that error (`standard_degree`) and never falls below
/// `PACK_MIN_DEGREE`. With every special prime in P' the modulus is about 300 bits, which a narrow error would need
/// degree 16384 for; the wide error makes it read as about 127 bits on n32 (135 on n64), within degree 8192.
fn pack_min_degree(chain: &Chain) -> usize {
    pack_standard_degree(chain).map_or(PACK_MIN_DEGREE, |d| d.max(PACK_MIN_DEGREE))
}

/// The largest subring stride a pack key may have on `chain` (`pack_min_degree`, and at most 256): the default
/// stride of the bindings' `pack_keygen` and of a session's pack key slots. Below 2 when no stride is safe.
pub fn pack_max_stride(chain: &Chain) -> usize {
    (chain.n / pack_min_degree(chain)).min(256)
}

/// A subring stride is a power of two in 2..=256 dividing N.
fn check_stride_shape(n: usize, k: usize) -> Result<()> {
    if k < 2 || !k.is_power_of_two() || !n.is_multiple_of(k) || k > 256 {
        return Err(Error::Params(format!("pack: subring stride {k} in a ring of {n}")));
    }
    Ok(())
}

/// Refuses a stride that is not a power of two in 2..=256 dividing N, or whose coefficient classes would fall below
/// `pack_min_degree`, and every stride on a ring too small for that degree; the key's generation
/// (`Client::pack_keygen`) and a session's pack key slots run it.
pub fn check_pack_stride(chain: &Chain, k: usize) -> Result<()> {
    let (n, min) = (chain.n, pack_min_degree(chain));
    if pack_max_stride(chain) < 2 {
        return Err(Error::Params(format!("pack: no subring stride keeps degree {min} in a ring of {n}")));
    }
    check_stride_shape(n, k)?;
    if n / k < min {
        let floor = match pack_standard_degree(chain) {
            Some(d) if d >= PACK_MIN_DEGREE => match pack_err_shift(chain) {
                0 => format!("the HE standard's degree for the key's {}-bit modulus", pack_modulus_bits(chain)),
                t => format!("the HE standard's degree for the key's {}-bit modulus over its 2^{t} wider error", pack_modulus_bits(chain)),
            },
            _ => "the smallest degree analysed".to_string(),
        };
        return Err(Error::Params(format!("pack: stride {k} leaves degree {} below {min}, {floor} (largest stride {})", n / k, pack_max_stride(chain))));
    }
    Ok(())
}

impl Client {
    /// Prime ids of a pack key's rows: the bottom level's Q ids, then the bottom key's special ids.
    pub fn pack_ids(&self) -> Vec<usize> {
        pack_row_ids(&self.chain)
    }

    fn pack_secret(&self, k: usize) -> Result<&[i8]> {
        check_stride_shape(self.chain.n, k)?;
        self.pack_t()
    }

    /// The pack secret t (module doc).
    fn pack_t(&self) -> Result<&[i8]> {
        self.secret.pack.as_deref().ok_or_else(|| Error::Params("pack: the secret has no pack secret (ClientSecret::with_pack)".into()))
    }

    /// The pack key of stride `k` (module doc): `b`, `[k][row][N]` u32 words in eval form over `pack_ids`, its `a`
    /// rows `pack_a_row(seed, ..)`, its errors sigma 2^t wide (`pack_err_shift`). Refused when `check_pack_stride`
    /// refuses the stride: one that is not a power of two in 2..=256 dividing N, or whose coefficient classes would
    /// fall below `pack_min_degree`.
    pub fn pack_keygen(&self, k: usize, seed: &[u32; 8], prng: &mut Prng) -> Result<Vec<u32>> {
        check_pack_stride(&self.chain, k)?;
        let t: Vec<i64> = self.pack_t()?.iter().map(|&x| x as i64).collect();
        let (n, nq) = (self.chain.n, self.ring.nq);
        let ids = self.pack_ids();
        let rows = ids.len();
        let te: Vec<Vec<u32>> = ids.par_iter().map(|&id| self.ring.eval_row(&t, id)).collect();
        let shift = pack_err_shift(&self.chain);
        let errs: Vec<WideErr> = (0..k).map(|_| WideErr::sample(&self.gauss, prng, n, shift)).collect();
        let pm = self.ring.gadget(self.ring.kps);
        let mut out = vec![0u32; k * rows * n];
        out.par_chunks_mut(n).enumerate().for_each(|(i, b)| {
            let (j, r) = (i / rows, i % rows);
            let id = ids[r];
            let p = self.ring.primes[id];
            let mut a = vec![0u32; n];
            pack_a_row(seed, j, r, p, k, &mut a);
            self.ring.ntt[id].fwd(&mut a);
            let mut e: Vec<u32> = errs[j].residues(p).into_iter().map(|x| x as u32).collect();
            self.ring.ntt[id].fwd(&mut e);
            let s = &self.s_eval[id];
            for x in 0..n {
                let mut v = e[x] as u64 + p - mm(a[x], te[r][x], p);
                if id < nq {
                    v += mm(pm[id], s[x], p);
                }
                b[x] = (v % p) as u32;
            }
        });
        Ok(out)
    }

    /// The error rows of a pack key's relation e_j = b_j + a'_j t - P' s, in coefficient form, `[k][row]` (checks).
    fn pack_relation_rows(&self, k: usize, seed: &[u32; 8], words: &[u32]) -> Result<Vec<Vec<u32>>> {
        let t: Vec<i64> = self.pack_secret(k)?.iter().map(|&x| x as i64).collect();
        let (n, nq) = (self.chain.n, self.ring.nq);
        let ids = self.pack_ids();
        let rows = ids.len();
        if words.len() != k * rows * n {
            return Err(Error::Params(format!("pack key of {} words, stride {k} over {rows} rows", words.len())));
        }
        let te: Vec<Vec<u32>> = ids.par_iter().map(|&id| self.ring.eval_row(&t, id)).collect();
        let pm = self.ring.gadget(self.ring.kps);
        Ok(words
            .par_chunks(n)
            .enumerate()
            .map(|(i, b)| {
                let (j, r) = (i / rows, i % rows);
                let id = ids[r];
                let p = self.ring.primes[id];
                let mut a = vec![0u32; n];
                pack_a_row(seed, j, r, p, k, &mut a);
                self.ring.ntt[id].fwd(&mut a);
                let s = &self.s_eval[id];
                let mut e: Vec<u32> = (0..n).map(|x| ((b[x] as u64 + mm(a[x], te[r][x], p) + if id < nq { p - mm(pm[id], s[x], p) } else { 0 }) % p) as u32).collect();
                self.ring.ntt[id].inv(&mut e);
                e
            })
            .collect())
    }

    /// Max |e| / 2^t of a pack key's relation b_j + a'_j t - P' s over its k parts, t = `pack_err_shift` (checks): from
    /// the CRT of the rows for a wide error (`pc_core::keys::wide_err_max`), row by row for a narrow one.
    pub fn pack_relation_max_err(&self, k: usize, seed: &[u32; 8], words: &[u32]) -> Result<i64> {
        let erows = self.pack_relation_rows(k, seed, words)?;
        let primes: Vec<u64> = self.pack_ids().iter().map(|&id| self.ring.primes[id]).collect();
        let shift = pack_err_shift(&self.chain);
        Ok(erows
            .par_chunks(primes.len())
            .map(|part| {
                if shift > 0 {
                    let rs: Vec<Vec<u64>> = part.iter().map(|r| r.iter().map(|&x| x as u64).collect()).collect();
                    wide_err_max(&primes, &rs, shift).ceil() as i64
                } else {
                    part.iter().zip(&primes).map(|(r, &p)| r.iter().map(|&x| (x as i64).min(p as i64 - x as i64)).max().unwrap_or(0)).max().unwrap_or(0)
                }
            })
            .max()
            .unwrap_or(0))
    }

    fn pack_tabs(&self, k: usize) -> Result<&PackTabs> {
        let t = self.pack_secret(k)?;
        let tabs = self.pack_tabs.get_or_init(|| {
            let h = self.chain.n / k / 2;
            let fft = NegFft::new(h);
            let te = (0..k)
                .map(|i| {
                    let half = |o: usize| (0..h).map(|m| t[k * (m + o) + i] as f64 / h as f64).collect::<Vec<f64>>();
                    let (mut re, mut im) = (half(0), half(h));
                    fft.fwd(&mut re, &mut im);
                    [re, im]
                })
                .collect();
            PackTabs { k, fft, t: te }
        });
        if tabs.k != k {
            return Err(Error::Params(format!("pack: frames of stride {k} after frames of stride {}", tabs.k)));
        }
        Ok(tabs)
    }

    /// A packed frame (`CtHeader::sub1`) at q0, centred: c0 + c1(X^k) t mod q0. c1 is y q0 / 2^b1 up to its rounding
    /// (y its frame words), so c1 t_i = (y t_i mod 2^b1) q0 / 2^b1 mod q0: the products of y with t's k coefficient
    /// classes on the small ring as exact integers (below 2^45: double-precision transforms), reduced mod 2^b1.
    pub(super) fn pack_centred(&self, ct: &CtWire, c: usize, b0: u32, b1: u32) -> Result<Vec<i128>> {
        let n = ct.header.n;
        let k = ct.header.sub1.unwrap_or(1) as usize;
        let tabs = self.pack_tabs(k)?;
        let ns = n / k;
        let q = self.ring.primes[0] as u128 * self.ring.primes[1] as u128;
        if b0 > 32 || b1 > 32 || q >> 62 != 0 {
            return Err(Error::Params(format!("pack: frame words of {b0} / {b1} bits at a modulus of {} bits", 128 - q.leading_zeros())));
        }
        let (w0, w1) = (crate::wire::packed_words(n, b0), crate::wire::packed_words(ns, b1));
        let base = c * (w0 + w1);
        let y1 = crate::wire::unpack_bits(&ct.data[base + w0..base + w0 + w1], ns, b1);
        let y0 = crate::wire::unpack_bits(&ct.data[base..base + w0], n, b0);
        let (half, wrap) = (1u64 << (b1 - 1), 2f64.powi(b1 as i32));
        let centred = |y: &[u64]| y.iter().map(|&y| if y >= half { y as f64 - wrap } else { y as f64 }).collect::<Vec<f64>>();
        let mut f = [centred(&y1[..ns / 2]), centred(&y1[ns / 2..])];
        let [re, im] = &mut f;
        tabs.fft.fwd(re, im);
        let mask = u64::MAX >> (64 - b1);
        // serial: a product is 40 us, a pool's wake-up several times that
        let prods: Vec<Vec<u64>> = (0..k)
            .map(|i| {
                let mut v = vec![0u64; ns];
                tabs.fft.prod(&f, &tabs.t[i], mask, &mut v);
                v
            })
            .collect();
        let p: Vec<&[u64]> = prods.iter().map(|p| &p[..]).collect();
        let mut out = vec![0i128; n];
        pack_combine(&p, &y0, &mut out, q as u64, b0, b1);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::secret::ClientSecret;
    use crate::wire::{pack_frame_part, CtHeader};
    use pc_core::encode::{Complex, Payload};
    use pc_core::modmul::{invmod, mulmod};
    use pc_core::params::ChainSpec;

    /// x in [0, prod q) from its residues (mixed radix).
    fn crt(q: &[u64], inv: &[u64], v: &[u64]) -> u128 {
        let (mut x, mut m) = (0u128, 1u128);
        for (i, &p) in q.iter().enumerate() {
            let t = mulmod((v[i] + p - (x % p as u128) as u64) % p, inv[i], p);
            x += m * t as u128;
            m *= p as u128;
        }
        x
    }

    /// The switch in exact host arithmetic (exact raise, exact rounded division by P'), framed with only c1's
    /// subring coefficients: the frame decrypts under the pack secret to the plaintext, up to the frame's rounding.
    #[test]
    fn pack_switch_on_the_host() {
        switch_on_the_host("n32/lp4b3/lp2b1");
    }

    /// The same switch through wide-error keys: n32 (P' is all nine special primes, t = 181) and n32/lp4b3 (t = 41).
    #[test]
    fn pack_switch_on_the_host_wide() {
        switch_on_the_host("n32");
        switch_on_the_host("n32/lp4b3");
    }

    fn switch_on_the_host(preset: &str) {
        let mut g = Prng::from_seed([21, 1, 2, 3, 4, 5, 6, 7], 0);
        let sec = ClientSecret::generate_h(&mut g, 1 << 16, 72).unwrap().with_pack(&mut g);
        let sec = ClientSecret::from_bytes(&sec.to_bytes()).unwrap();
        let c = Client::new(preset, sec).unwrap();
        let (k, n, unit) = (8usize, c.chain.n, c.chain.level_unit);
        let seed = [9u32, 8, 7, 6, 5, 4, 3, 2];
        let key = c.pack_keygen(k, &seed, &mut g).unwrap();
        assert!(c.pack_relation_max_err(k, &seed, &key).unwrap() < 64);
        let ids = c.pack_ids();
        let rows = ids.len();
        let q: Vec<u64> = ids.iter().map(|&i| c.ring.primes[i]).collect();
        let inv: Vec<u64> = (0..unit).map(|i| invmod(q[..i].iter().fold(1u64, |a, &p| mulmod(a, p % q[i], q[i])), q[i])).collect();
        let level = (0..=64u32).rev().find(|&l| c.top_of(l).ok() == Some(unit - 1)).unwrap();
        let meta = c.fresh_meta(level, 1).unwrap();
        let v: Vec<Complex> = (0..n / 2).map(|i| Complex::new(((i * 37) % 101) as f64 / 50.0 - 1.0, ((i * 11) % 7) as f64 / 7.0)).collect();
        let ct = c.encrypt(&[v], &meta, Payload::Complex, &mut g).unwrap();
        let want = c.decrypt_coeffs(&ct).unwrap();
        // c1 raised to every row, coefficient form
        let c1: Vec<Vec<u32>> = (0..unit)
            .map(|r| {
                let mut x = ct.row(0, 1, r).to_vec();
                c.ring.ntt[r].inv(&mut x);
                x
            })
            .collect();
        let up: Vec<u128> = (0..n).map(|i| crt(&q[..unit], &inv[..unit], &(0..unit).map(|r| c1[r][i] as u64).collect::<Vec<_>>())).collect();
        let pm = c.ring.gadget(c.ring.kps);
        // the two dots, eval form per row, then coefficient form
        let acc: Vec<[Vec<u32>; 2]> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let (id, p) = (ids[r], q[r]);
                let mut s = [vec![0u64; n], vec![0u64; n]];
                for j in 0..k {
                    let mut d: Vec<u32> = (0..n).map(|i| if i % k == j { (up[i] % p as u128) as u32 } else { 0 }).collect();
                    c.ring.ntt[id].fwd(&mut d);
                    let mut a = vec![0u32; n];
                    pack_a_row(&seed, j, r, p, k, &mut a);
                    c.ring.ntt[id].fwd(&mut a);
                    let b = &key[(j * rows + r) * n..][..n];
                    for i in 0..n {
                        s[0][i] = (s[0][i] + mm(d[i], b[i], p)) % p;
                        s[1][i] = (s[1][i] + mm(d[i], a[i], p)) % p;
                    }
                }
                if r < unit {
                    let c0 = ct.row(0, 0, r);
                    for i in 0..n {
                        s[0][i] = (s[0][i] + mm(pm[id], c0[i], p)) % p;
                    }
                }
                s.map(|x| {
                    let mut x: Vec<u32> = x.into_iter().map(|v| v as u32).collect();
                    c.ring.ntt[id].inv(&mut x);
                    x
                })
            })
            .collect();
        // exact division by P', rounded, mod Q, in words at any width: x + (P' - 1) / 2 less its residue modulo P'
        // (Garner's mixed-radix digits over P'), times P'^-1, on each Q row
        let sp = &q[unit..];
        let ginv: Vec<u64> = (0..sp.len()).map(|j| invmod(sp[..j].iter().fold(1u64, |a, &p| mulmod(a, p % sp[j], sp[j])), sp[j])).collect();
        let pmod: Vec<u64> = (0..unit).map(|r| sp.iter().fold(1u64, |a, &p| mulmod(a, p % q[r], q[r]))).collect();
        let half: Vec<u64> = (0..unit).map(|r| mulmod((pmod[r] + q[r] - 1) % q[r], q[r].div_ceil(2), q[r])).collect();
        let pinv: Vec<u64> = (0..unit).map(|r| invmod(pmod[r], q[r])).collect();
        let pre: Vec<Vec<u64>> = (0..unit).map(|r| sp.iter().scan(1u64, |a, &p| Some(std::mem::replace(a, mulmod(*a, p % q[r], q[r])))).collect()).collect();
        let down = |part: usize| -> Vec<Vec<u32>> {
            let mut out = vec![vec![0u32; n]; unit];
            for i in 0..n {
                let mut dg = vec![0u64; sp.len()];
                for j in 0..sp.len() {
                    let x = (acc[unit + j][part][i] as u64 + (sp[j] - 1) / 2) % sp[j];
                    let (mut sum, mut base) = (0u64, 1u64);
                    for l in 0..j {
                        sum = (sum + mulmod(dg[l], base, sp[j])) % sp[j];
                        base = mulmod(base, sp[l] % sp[j], sp[j]);
                    }
                    dg[j] = mulmod((x + sp[j] - sum) % sp[j], ginv[j], sp[j]);
                }
                for r in 0..unit {
                    let res = dg.iter().zip(&pre[r]).fold(0u64, |a, (&d, &w)| (a + mulmod(d % q[r], w, q[r])) % q[r]);
                    let x = (acc[r][part][i] as u64 + half[r]) % q[r];
                    out[r][i] = mulmod((x + q[r] - res) % q[r], pinv[r], q[r]) as u32;
                }
            }
            out
        };
        let (o0, o1) = (down(0), down(1));
        assert!(o1.iter().all(|row| row.iter().enumerate().all(|(i, &x)| i % k == 0 || x == 0)), "c1 off the subring");
        let sub: Vec<Vec<u32>> = o1.iter().map(|row| row.iter().step_by(k).copied().collect()).collect();
        for (b0, b1, bound) in [(32u32, 32u32, 34), (16, 28, 40), (16, 26, 40)] {
            let mut data = Vec::new();
            pack_frame_part(&q[..unit], &o0.iter().map(|r| r.as_slice()).collect::<Vec<_>>(), b0, &mut data).unwrap();
            pack_frame_part(&q[..unit], &sub.iter().map(|r| r.as_slice()).collect::<Vec<_>>(), b1, &mut data).unwrap();
            let header = CtHeader { bits: Some(b0), bits1: Some(b1), sub1: Some(k as u32), ..ct.header.clone() };
            let frame = CtWire::from_bytes(&CtWire { header, data }.to_bytes().unwrap()).unwrap();
            assert_eq!(frame.data.len(), crate::wire::packed_words(n, b0) + crate::wire::packed_words(n / k, b1));
            let got = c.decrypt_coeffs(&frame).unwrap();
            let err = got[0].iter().zip(&want[0]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max) * meta.nf;
            eprintln!("bits {b0}/{b1}: {} words, error 2^{:.1}", frame.data.len(), err.log2());
            assert!(err < 2f64.powi(bound), "bits {b0}/{b1}: error 2^{:.1}", err.log2());
        }
    }

    /// Client cost of one packed frame (16 / 28 bits, stride 8) next to a sparse one (16 / 22, h = 72), random words:
    /// The double-precision products are the exact integer ones at the widest frame words (32 bits, dense ternary).
    #[test]
    fn neg_fft_products_are_exact() {
        let mut g = Prng::from_seed([5; 8], 0);
        let (n, b) = (1usize << 13, 32u32);
        let fft = NegFft::new(n / 2);
        let y: Vec<i64> = (0..n).map(|_| g.uniform_below(1 << b) as i64 - (1 << (b - 1))).collect();
        let t: Vec<i64> = (0..n).map(|_| g.uniform_below(3) as i64 - 1).collect();
        let vals = |a: &[i64], s: f64| {
            let (mut re, mut im): (Vec<f64>, Vec<f64>) = (a[..n / 2].iter().map(|&x| x as f64 * s).collect(), a[n / 2..].iter().map(|&x| x as f64 * s).collect());
            fft.fwd(&mut re, &mut im);
            [re, im]
        };
        let mut got = vec![0u64; n];
        fft.prod(&vals(&y, 1.0), &vals(&t, 2.0 / n as f64), u64::MAX >> (64 - b), &mut got);
        let mut want = vec![0i64; n];
        for (i, &a) in y.iter().enumerate() {
            for (j, &c) in t.iter().enumerate() {
                if i + j < n {
                    want[i + j] += a * c;
                } else {
                    want[i + j - n] -= a * c;
                }
            }
        }
        assert!(got.iter().zip(&want).all(|(&g, &w)| g == w as u64 & (u64::MAX >> (64 - b))));
    }

    /// `cargo test --release -p pc-client pack_frame_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn pack_frame_cost() {
        let mut g = Prng::from_seed([3; 8], 0);
        let (n, k) = (1usize << 16, 8usize);
        let c = Client::new("n32/lp4b3/lp2b1", ClientSecret::generate_h(&mut g, n, 72).unwrap().with_pack(&mut g)).unwrap();
        let meta = c.fresh_meta(52, 1).unwrap();
        let ct = c.encrypt(&[vec![Complex::new(0.5, 0.0); n / 2]], &meta, Payload::Complex, &mut g).unwrap();
        let mut frame = |len1: usize, b1: u32, sub1: Option<u32>| {
            let words = crate::wire::packed_words(n, 16) + crate::wire::packed_words(len1, b1);
            let data: Vec<u32> = (0..words).map(|_| g.uniform_below(1 << 32) as u32).collect();
            CtWire { header: CtHeader { bits: Some(16), bits1: Some(b1), sub1, sparse: sub1.is_none(), ..ct.header.clone() }, data }
        };
        let (packed, sparse) = (frame(n / k, 28, Some(k as u32)), frame(n, 22, None));
        c.pack_centred(&packed, 0, 16, 28).unwrap();
        let reps = 50;
        let time = |name: &str, f: &mut dyn FnMut()| {
            let t = std::time::Instant::now();
            (0..reps).for_each(|_| f());
            eprintln!("{name}: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / reps as f64);
        };
        time("pack_centred 16/28", &mut || drop(c.pack_centred(&packed, 0, 16, 28).unwrap()));
        time("sparse_centred 16/22", &mut || drop(c.sparse_centred(&sparse, 0, 16, 22)));
        time("decrypt packed", &mut || drop(c.decrypt(&packed, Payload::Complex).unwrap()));
        time("decrypt sparse", &mut || drop(c.decrypt(&sparse, Payload::Complex).unwrap()));
    }

    /// The floor follows the key's modulus over its error: with every special prime in P' the key's modulus is about
    /// 300 bits, but its error is 2^t wider (t = 181 on the n32 family, 165 on n64), so it reads as about 127 bits and
    /// keeps degree 8192 (stride 8). A low-P preset's smaller P' leaves less room (41 bits on n32/lp4b3, 127 bits
    /// left) or none (n32/lp4b3/lp2b1, whose 112-bit modulus needs none). The full-P' moduli and shifts are those of
    /// `security/results/moduli.txt` (columns q0P' and t).
    #[test]
    fn pack_floor_follows_the_key_modulus() {
        for (preset, log_q, bits, shift, degree) in [
            ("n32", 307.636, 308, 181, 8192),
            ("n32a4", 307.636, 308, 181, 8192),
            ("n32sp", 307.636, 308, 181, 8192),
            ("n32sph", 307.636, 308, 181, 8192),
            ("n64", 300.000, 300, 165, 8192),
            ("n32/lp4b3", 167.871, 168, 41, 8192),
            ("n32/lp4b3/lp2b1", 111.934, 112, 0, 8192),
        ] {
            let chain = Chain::generate(&ChainSpec::preset(preset).unwrap()).unwrap();
            let primes = chain.primes();
            let got: f64 = pack_row_ids(&chain).iter().map(|&id| (primes[id] as f64).log2()).sum();
            assert!((got - log_q).abs() < 0.001, "{preset}: log2 q {got:.4}");
            assert_eq!((pack_modulus_bits(&chain), pack_err_shift(&chain)), (bits, shift), "{preset}");
            assert_eq!((pack_min_degree(&chain), pack_max_stride(&chain)), (degree, chain.n / degree), "{preset}");
        }
    }

    /// The floor reads the error: a narrow key at n32's 308-bit pack modulus would need degree 16384, the wide one
    /// (t = 181, 127 bits) degree 8192; at 192 bits it keeps 8192 (bound 152), at 256 bits it needs 16384 (bound 118);
    /// without a security level there is no standard degree.
    #[test]
    fn pack_floor_reads_the_error_shift() {
        assert_eq!(standard_degree(Security::Classic128, 308, 0), Some(16384));
        assert_eq!(standard_degree(Security::Classic128, 308, 181), Some(8192));
        assert_eq!(standard_degree(Security::Classic192, 308, 181), Some(8192));
        assert_eq!(standard_degree(Security::Classic256, 308, 181), Some(16384));
        assert_eq!(standard_degree(Security::NotSet, 308, 0), None);
    }

    /// On n32 the stride-8 key's error is wide: its relation holds within 64 in units of 2^181, and the error itself is
    /// over 2^180. Stride 16 is refused before any key is drawn.
    #[test]
    fn pack_keygen_widens_the_error_on_n32() {
        let mut g = Prng::from_seed([5, 4, 3, 2, 1, 0, 9, 8], 0);
        let c = Client::new("n32", ClientSecret::generate(&mut g, 1 << 16).unwrap().with_pack(&mut g)).unwrap();
        let seed = [1u32, 2, 3, 4, 5, 6, 7, 8];
        let msg = c.pack_keygen(16, &seed, &mut g).unwrap_err().to_string();
        assert!(msg.contains("stride 16 ") && msg.contains("308-bit modulus over its 2^181 wider error") && msg.contains("largest stride 8"), "{msg}");
        let key = c.pack_keygen(8, &seed, &mut g).unwrap();
        assert!(c.pack_relation_max_err(8, &seed, &key).unwrap() < 64);
        let primes: Vec<u64> = c.pack_ids().iter().map(|&id| c.ring.primes[id]).collect();
        let rows: Vec<Vec<u64>> = c.pack_relation_rows(8, &seed, &key).unwrap()[..primes.len()].iter().map(|r| r.iter().map(|&x| x as u64).collect()).collect();
        assert!(wide_err_max(&primes, &rows, 0) > 180f64.exp2());
    }

    /// The wide error's cost: the switch adds sum_j d_j e_j / P' to a switched ciphertext (d_j: c1's coefficient
    /// classes raised to integers below the bottom modulus q0), which the client decrypts as it is. Measured exactly on n32 at stride 8,
    /// for a fresh bottom-level ciphertext and the key's own errors, it stays below 1/2, the rounding of the switch's
    /// division by P', even doubled.
    #[test]
    fn pack_wide_error_stays_below_the_rounding() {
        let mut g = Prng::from_seed([3, 1, 4, 1, 5, 9, 2, 6], 0);
        let c = Client::new("n32", ClientSecret::generate(&mut g, 1 << 16).unwrap().with_pack(&mut g)).unwrap();
        let (k, n, unit) = (8usize, c.chain.n, c.chain.level_unit);
        let seed = [4u32, 4, 3, 3, 2, 2, 1, 1];
        let key = c.pack_keygen(k, &seed, &mut g).unwrap();
        let erows = c.pack_relation_rows(k, &seed, &key).unwrap();
        let ids = c.pack_ids();
        let rows = ids.len();
        let q: Vec<u64> = ids.iter().map(|&i| c.ring.primes[i]).collect();
        let level = (0..=64u32).rev().find(|&l| c.top_of(l).ok() == Some(unit - 1)).unwrap();
        let meta = c.fresh_meta(level, 1).unwrap();
        let ct = c.encrypt(&[vec![Complex::new(0.5, -0.25); n / 2]], &meta, Payload::Complex, &mut g).unwrap();
        let inv: Vec<u64> = (0..unit).map(|i| invmod(q[..i].iter().fold(1u64, |a, &p| mulmod(a, p % q[i], q[i])), q[i])).collect();
        let c1: Vec<Vec<u32>> = (0..unit)
            .map(|r| {
                let mut x = ct.row(0, 1, r).to_vec();
                c.ring.ntt[r].inv(&mut x);
                x
            })
            .collect();
        let up: Vec<u128> = (0..n).map(|i| crt(&q[..unit], &inv, &(0..unit).map(|r| c1[r][i] as u64).collect::<Vec<_>>())).collect();
        // sum_j d_j e_j row by row, then its size from the CRT of all the rows
        let added: Vec<Vec<u64>> = (0..rows)
            .into_par_iter()
            .map(|r| {
                let (id, p) = (ids[r], q[r]);
                let mut acc = vec![0u64; n];
                for j in 0..k {
                    let mut d: Vec<u32> = (0..n).map(|i| if i % k == j { (up[i] % p as u128) as u32 } else { 0 }).collect();
                    let mut e = erows[j * rows + r].clone();
                    c.ring.ntt[id].fwd(&mut d);
                    c.ring.ntt[id].fwd(&mut e);
                    for i in 0..n {
                        acc[i] = (acc[i] + mm(d[i], e[i], p)) % p;
                    }
                }
                let mut x: Vec<u32> = acc.into_iter().map(|v| v as u32).collect();
                c.ring.ntt[id].inv(&mut x);
                x.into_iter().map(|v| v as u64).collect()
            })
            .collect();
        let p_bits: f64 = q[unit..].iter().map(|&p| (p as f64).log2()).sum();
        let worst = wide_err_max(&q, &added, 0) / p_bits.exp2();
        eprintln!("n32, stride 8, shift {}: the wide error adds at most {worst:.4} to a switched coefficient", pack_err_shift(&c.chain));
        // the device raises c1 on this level with a fast base conversion, which can leave a digit one q0 above its
        // value: at most twice this term
        assert!(2.0 * worst < 0.5, "{worst}");
    }

    /// The fixed floor binds where the standard asks less: on a chain without a security level (whose log QP
    /// `Chain::generate` does not check either) and on n32/lp1b0, whose one-prime P' keeps the key at 84 bits (the
    /// standard's degree 4096). A stride that is not a power of two in 2..=256 is refused on any chain, and every
    /// stride on a ring too small for the floor; the largest stride stays within 256 on a ring big enough for more.
    #[test]
    fn pack_fixed_floor() {
        let mut spec = ChainSpec::preset("n32").unwrap();
        spec.security = Security::NotSet;
        let unset = Chain::generate(&spec).unwrap();
        let lp1 = Chain::generate(&ChainSpec::preset("n32/lp1b0").unwrap()).unwrap();
        assert_eq!(pack_modulus_bits(&lp1), 84);
        for chain in [&unset, &lp1] {
            assert_eq!((pack_min_degree(chain), pack_max_stride(chain)), (PACK_MIN_DEGREE, chain.n / PACK_MIN_DEGREE));
            assert!(check_pack_stride(chain, 8).is_ok());
            let msg = check_pack_stride(chain, 16).unwrap_err().to_string();
            assert!(msg.contains("the smallest degree analysed") && msg.contains("largest stride 8"), "{msg}");
        }
        for k in [0, 1, 3, 12, 512] {
            let msg = check_pack_stride(&unset, k).unwrap_err().to_string();
            assert!(msg.contains(&format!("subring stride {k} ")), "{msg}");
        }
        spec.logn = 13;
        let small = Chain::generate(&spec).unwrap();
        assert_eq!(pack_max_stride(&small), 1);
        let msg = check_pack_stride(&small, 2).unwrap_err().to_string();
        assert!(msg.contains("no subring stride keeps degree 8192 in a ring of 8192"), "{msg}");
        let mut big = ChainSpec::preset("n64").unwrap();
        big.security = Security::NotSet;
        big.logn = 22;
        assert_eq!(pack_max_stride(&Chain::generate(&big).unwrap()), 256);
    }
}
