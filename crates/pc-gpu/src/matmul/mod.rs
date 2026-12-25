//! PCMM / CCMM: `Pcmm`, `Ccmm` over the `Gemm` backend seam (cuBLASLt int8 -> int32 via pc-cublas,
//! own kernel if alignment constraints bite).
pub mod gemm; // GemmBackend seam, cuBLASLt TN plans per shape (autotuned at setup)
pub mod pcmm; // PCMM engine (keys, ring switch, digit GEMMs, pack back) + the linear driver over BtsCall
pub mod ccmm; // CCMM engine (keys, ring switch 2^16 -> 2^13, CMT, batched PPMM GEMM, relin) + SinCBoot + leaf services

use pc_core::pcmm_keys::NttTab;
use std::ffi::c_void;
use std::sync::OnceLock;

/// Whether the faster kernels of an engine are on (PC_TUNE_PCMM, PC_TUNE_CCMM: kernels/tune.cuh): their transforms read a
/// companion table behind every twiddle table.
pub(crate) fn fast_pcmm() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_on("PC_TUNE_PCMM"))
}
pub(crate) fn fast_ccmm() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_on("PC_TUNE_CCMM"))
}
fn env_int(k: &str) -> i32 {
    std::env::var(k).ok().and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(0)
}
fn env_on(k: &str) -> bool {
    env_int(k) != 0
}
/// PC_TUNE_PCMM_KS = g > 0 (with PC_TUNE_PCMM): the PCMM's pack-back key switch transforms and sums g pieces a block
/// (KS_FWD, KS_INV) instead of digits, transforms and dot over a buffer.
pub(crate) fn pcmm_ks() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| if fast_pcmm() { env_int("PC_TUNE_PCMM_KS").max(0) as usize } else { 0 })
}
/// PC_TUNE_PCMM_JOINT=1: the plaintext-matrix product multiplies the seven digits of x mod q0 q1 instead of four digits for
/// each prime (an eighth less GEMM work, exact), where q0 q1 <= 2^56.
pub(crate) fn pcmm_joint() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| env_on("PC_TUNE_PCMM_JOINT"))
}

/// The words of one device twiddle table `[prime][n]`; with `fast` its Shoup companions behind it (mmfast.cuh `NttF`:
/// floor(w 2^32 / p); entry 0 of an inverse table's prime: the companion of the last stage's twiddle times n^-1).
pub(crate) fn table_words(tabs: &[NttTab], inverse: bool, fast: bool) -> Vec<u32> {
    let row = |t: &NttTab| if inverse { t.ipsi.clone() } else { t.psi.clone() };
    let mut v: Vec<u32> = tabs.iter().flat_map(row).collect();
    if fast {
        for t in tabs {
            let comp = |w: u64| ((w << 32) / t.p) as u32;
            let w = row(t);
            v.push(if inverse { comp(w[1] as u64 * t.ninv as u64 % t.p) } else { comp(w[0] as u64) });
            v.extend(w[1..].iter().map(|&x| comp(x as u64)));
        }
    }
    v
}
/// The companions of a table of `words` words (`PcmmArgs::z` / `CcmmArgs::z` of a transform), null when it has none.
pub(crate) fn companions(tw: *const u32, words: usize, fast: bool) -> *const c_void {
    if fast {
        tw.wrapping_add(words) as *const c_void
    } else {
        std::ptr::null()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pc_core::pcmm_keys::find_prime;

    #[test]
    fn companions_are_the_quotients() {
        let ps = [find_prime(31, 8192, &[]).unwrap(), find_prime(28, 8192, &[]).unwrap()];
        let tabs: Vec<NttTab> = ps.iter().map(|&p| NttTab::new(p, 4096).unwrap()).collect();
        for inverse in [false, true] {
            let plain = table_words(&tabs, inverse, false);
            let v = table_words(&tabs, inverse, true);
            assert_eq!((plain.len(), v.len()), (2 * 4096, 4 * 4096));
            assert_eq!(plain[..], v[..plain.len()]);
            for (i, t) in tabs.iter().enumerate() {
                let (w, c) = (&v[i * 4096..(i + 1) * 4096], &v[(i + 2) * 4096..(i + 3) * 4096]);
                let first = if inverse { w[1] as u64 * t.ninv as u64 % t.p } else { w[0] as u64 };
                for (x, &y) in std::iter::once(first).chain(w[1..].iter().map(|&x| x as u64)).zip(c) {
                    assert_eq!(((x << 32) / t.p) as u32, y);
                }
            }
        }
    }
}
