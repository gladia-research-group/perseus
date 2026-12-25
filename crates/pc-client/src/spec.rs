//! What a server asks the client to generate (`KeySpec`, sent as JSON before the bundle), and the row geometry of a
//! switching key (`KeyShape`, the same fields and rules as the device's `KskShape`).
//!
//! Relation of every switching key (eval form, slot m = prime id t of digit d, `a` = KSKA(seed, d, p_t)):
//!   b = -a s_new + e + [t in digit d] (P mod q_t) s_old
//! Roles: relin s_old = s^2, s_new = s; rotation by r (Galois g = 5^r mod 2N) and every other automorphism key
//! s_old = s, s_new = sigma_{g^-1}(s) (the evaluator switches, then applies sigma_g); dense->sparse s_old = s,
//! s_new = s_sparse; sparse->dense the reverse; the SPRU block key switch s_old = s, s_new = s_block.
//! e is Gaussian (sigma 3.19) but for the two keys under a sparse secret (dense->sparse, SPRU block: one digit at the
//! bottom over P'), whose error is sigma 2^t wide (`pc_core::keys::wide_err_shift`, `Client::err_shift`): the server
//! never sees e, so their shape and every bundle with narrow ones stay valid.
use crate::error::{Error, Result};
use pc_core::galois;
use pc_core::params::Chain;
use serde::{Deserialize, Serialize};

/// Bits a `KeyShape::stc_ps_kp` special modulus must exceed its digit by (a precision guard: pc-gpu `STC_PS_MARGIN`).
pub const STC_PS_MARGIN: f64 = 6.0;

/// Which rows a key stores: digits `0..ndig`, each the Q rows `0..=q_top` then the `kp` special rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct KeyShape {
    pub q_top: usize,
    pub ndig: usize,
    pub nq: usize,
    pub kp: usize,
}

impl KeyShape {
    pub fn full(chain: &Chain) -> Self {
        KeyShape { q_top: chain.q.len() - 1, ndig: chain.dnum(), nq: chain.q.len(), kp: chain.p.len() }
    }
    /// Rows for ciphertexts whose top limb is <= `q_top` (every digit starting at or below it).
    pub fn banded(chain: &Chain, q_top: usize) -> Result<Self> {
        if q_top >= chain.q.len() {
            return Err(Error::Spec(format!("band top {q_top} >= Q primes {}", chain.q.len())));
        }
        let ndig = chain.digits.iter().filter(|d| d.first().is_some_and(|&f| f <= q_top)).count();
        // a band at or below the `LowP` tops is made over its tier's special primes only (`Chain::band_specials`)
        let kp = chain.band_specials(q_top).unwrap_or(chain.p.len());
        Ok(KeyShape { q_top, ndig, nq: chain.q.len(), kp })
    }
    /// The bottom composite level only (digit 0, `level_unit` Q rows) over P' (`Chain::p_sparse`): the keys to the
    /// sparse secrets, whose modulus is q0 x P'.
    pub fn bottom(chain: &Chain) -> Result<Self> {
        Ok(KeyShape { kp: chain.p_sparse, ..Self::banded(chain, chain.level_unit - 1)? })
    }
    /// Q rows `0..=q_top` (one digit) over P' (`Chain::p_sparse`): a lean chain's StC-first input stages' rotation
    /// keys, under the dense secret at q_0 .. q_{q_top} x P' (a few hundred bits).
    pub fn stc_ps(chain: &Chain, q_top: usize) -> Result<Self> {
        Self::stc_ps_kp(chain, q_top, chain.p_sparse)
    }
    /// `stc_ps` over the first `kp` special primes (<= P'): their product must exceed the digit's (q_0 .. q_{q_top}) by
    /// `STC_PS_MARGIN` bits (the key-switching noise after ModDown scales as digit / special modulus).
    pub fn stc_ps_kp(chain: &Chain, q_top: usize, kp: usize) -> Result<Self> {
        let sh = KeyShape { kp, ..Self::banded(chain, q_top)? };
        let bits = |xs: &[u64]| xs.iter().map(|&x| (x as f64).log2()).sum::<f64>();
        if sh.ndig != 1 || chain.p_sparse >= chain.p.len() || kp == 0 || kp > chain.p_sparse || bits(&chain.p[..kp]) < bits(&chain.q[..=q_top]) + STC_PS_MARGIN {
            return Err(Error::Spec(format!("P' shape at top {q_top} over {kp} special primes: {} digits, P' of {} of {} special primes", sh.ndig, chain.p_sparse, chain.p.len())));
        }
        Ok(sh)
    }
    pub fn rows(&self) -> usize {
        self.q_top + 1 + self.kp
    }
    pub fn row_ids(&self) -> Vec<usize> {
        (0..=self.q_top).chain(self.nq..self.nq + self.kp).collect()
    }
    /// Is this a shape the chain can have (full, banded or bottom with the matching digit count)?
    pub fn check(&self, chain: &Chain) -> Result<()> {
        let bottom = Self::bottom(chain)?;
        let band = Self::banded(chain, self.q_top)?;
        let want = if self.q_top == bottom.q_top && self.kp == bottom.kp {
            bottom
        } else if *self == band {
            // a band at a `LowP` top is over its tier's special primes (`Chain::band_specials`)
            band
        } else if self.kp <= chain.p_sparse && self.kp < chain.p.len() {
            Self::stc_ps_kp(chain, self.q_top, self.kp)?
        } else {
            Self::banded(chain, self.q_top)?
        };
        if *self != want {
            return Err(Error::Spec(format!("shape {self:?} does not match the chain's band at q_top {} ({want:?})", self.q_top)));
        }
        Ok(())
    }
}

/// What a switching key switches (module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "snake_case")]
pub enum Role {
    Relin,
    /// Left rotation by `step` (Galois element 5^step mod 2N).
    Rot { step: i64, galois: u64 },
    Conj,
    EncDenseToSparse,
    EncSparseToDense,
    /// The SPRU route's dense -> block-binary key switch (bottom shape).
    SpruAtob,
    /// Any other automorphism key, by Galois element (the SPRU route's conj o rot(1), g = 2N - 5).
    Auto { galois: u64 },
    /// A level relinearization key for ciphertexts at limb top `top` (`Chain::level_relin_layout`): the relin
    /// relation with the level's digits and P' = (Q primes idle above `top`) x P for P; modulus Q P.
    RelinLevel { top: usize },
    /// Sparse -> dense fused with a left rotation by `step` (s_old = s_sparse, s_new = sigma_{g^-1}(s), g = 5^step):
    /// the first hoisted rotations after a bootstrap's raise switch out of the sparse secret themselves. Under the
    /// dense secret (an RLWE sample at the key's modulus <= Q P, as every rotation key).
    SparseRot { step: i64, galois: u64 },
}

impl Role {
    pub fn rot(step: i64, n: usize) -> Result<Self> {
        Ok(Role::Rot { step, galois: galois::rotation_galois(step, n)? })
    }
    /// The automorphism of an automorphism key (None for relin and the secret switches).
    pub fn galois(&self, n: usize) -> Option<u64> {
        match self {
            Role::Rot { galois, .. } | Role::Auto { galois } | Role::SparseRot { galois, .. } => Some(*galois),
            Role::Conj => Some(2 * n as u64 - 1),
            _ => None,
        }
    }
}

/// |P'| bound of the level relinearization keys: 14 (the fused conversion's P' + 2 tops within the 16-source
/// register kernel; the measured best: larger P' trades the digits it saves for a wider ModDown, no net gain).
pub const LEVEL_RELIN_CAP: usize = 14;

/// One switching key to generate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KeyReq {
    #[serde(flatten)]
    pub role: Role,
    pub shape: KeyShape,
}

/// The SPRU route's material: the block key switch (a `KeyReq` with `Role::SpruAtob`), the conj o rot(1) key
/// (`Role::Auto`), and the 2n bootstrapping-key ciphertexts Enc(S_u) at `cs_level` with scale `cs_nf`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SpruReq {
    /// Blocks of the block-binary key.
    pub h: usize,
    /// Components per slot (2).
    pub n: usize,
    pub cs_level: u32,
    pub cs_nf: f64,
}

impl SpruReq {
    /// Fewest blocks a client generates a block key for (the shipped route's h): the key has (h - 1) log2(N / h)
    /// bits of entropy, so a server asking for fewer could search it and recover the dense secret from the atob key.
    pub const H_MIN: usize = 64;

    pub fn check(&self, ring_n: usize) -> Result<()> {
        if self.h < Self::H_MIN {
            return Err(Error::Spec(format!("SPRU h = {} is below the {} blocks the block key's security needs", self.h, Self::H_MIN)));
        }
        let ok = self.h.is_power_of_two() && self.n == 2 && ring_n % self.h == 0 && (ring_n / self.h) % (2 * self.n) == 0;
        if !ok {
            return Err(Error::Spec(format!("SPRU h = {} must be a power of two dividing N/{}", self.h, 2 * self.n)));
        }
        Ok(())
    }
}

/// Everything a server's plan needs from the client (the server's `Session.key_manifest`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct KeySpec {
    /// Chain preset name ("n32").
    pub chain: String,
    /// `params_hash` of that chain: both sides must derive the same primes.
    pub params_hash: String,
    /// The plan contract: hash of the load-bearing Config both sides run.
    pub contract: String,
    pub keys: Vec<KeyReq>,
    pub spru: Option<SpruReq>,
    /// PCMM token-lane shapes t (one key set per distinct t).
    pub pcmm_t: Vec<usize>,
    pub ccmm: bool,
    /// A public key, for the server's encryptions of public values.
    pub public_key: bool,
}

impl KeySpec {
    pub fn from_json(s: &str) -> Result<Self> {
        Ok(serde_json::from_str(s)?)
    }
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    /// Shapes valid for the chain, roles unique, SPRU keys present iff SPRU is asked for.
    pub fn check(&self, chain: &Chain) -> Result<()> {
        let mut seen = std::collections::BTreeSet::new();
        for k in &self.keys {
            match k.role {
                Role::RelinLevel { top } => {
                    let (dg, _, q_top) = chain.level_relin_layout(top, LEVEL_RELIN_CAP).ok_or_else(|| Error::Spec(format!("no level relinearization key at top {top}")))?;
                    let want = KeyShape { q_top, ndig: dg.len(), nq: chain.q.len(), kp: chain.p.len() };
                    if k.shape != want {
                        return Err(Error::Spec(format!("level relinearization key at top {top}: shape {:?}, the layout's is {want:?}", k.shape)));
                    }
                }
                _ => k.shape.check(chain)?,
            }
            // a rotation over P' (`stc_ps`) is another key than the same rotation over P
            // (a `LowP` band, fewer special primes by the chain's design, is not)
            let ps = k.shape.kp < chain.p.len() && k.shape.q_top >= chain.level_unit && k.shape != KeyShape::banded(chain, k.shape.q_top)?;
            // (and a level rotation key, `PC_LOW_KEYS`, another key at every top)
            let id = format!("{}{}", serde_json::to_string(&k.role)?, if ps { format!(" over P' ({} special primes) at top {}", k.shape.kp, k.shape.q_top) } else { String::new() });
            if !seen.insert(id.clone()) {
                return Err(Error::Spec(format!("key {id} requested twice")));
            }
            // a sparse secret only at q0 x P' (the modulus its security verdict names)
            if matches!(k.role, Role::EncDenseToSparse | Role::SpruAtob) && k.shape != KeyShape::bottom(chain)? {
                return Err(Error::Spec(format!("{id}: a key to a sparse secret must have the bottom shape {:?}, not {:?}", KeyShape::bottom(chain)?, k.shape)));
            }
            // P' (below the bottom: `stc_ps`) only for rotation keys
            if ps && !matches!(k.role, Role::Rot { .. }) {
                return Err(Error::Spec(format!("{id}: only rotation keys may use the P' shape above the bottom")));
            }
            if let Role::Rot { step, galois } | Role::SparseRot { step, galois } = k.role {
                if galois::rotation_galois(step, chain.n)? != galois {
                    return Err(Error::Spec(format!("rotation {step}: Galois element {galois} is not 5^{step} mod 2N")));
                }
            }
        }
        let has = |f: &dyn Fn(&Role) -> bool| self.keys.iter().any(|k| f(&k.role));
        if let Some(s) = &self.spru {
            s.check(chain.n)?;
            if !has(&|r| matches!(r, Role::SpruAtob)) || !has(&|r| matches!(r, Role::Auto { .. })) {
                return Err(Error::Spec("SPRU material asked without its atob / conj o rot(1) keys".into()));
            }
        }
        Ok(())
    }
}

/// FNV-1a 64 (the repo's content hash: EvalMod tables, plan stamps).
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Hash of everything key material depends on: ring dimension, primes (Q then P), digit partition, level unit,
/// word size.
pub fn params_hash(chain: &Chain) -> String {
    let mut b = Vec::new();
    b.extend((chain.n as u64).to_le_bytes());
    for &p in chain.q.iter().chain(&chain.p) {
        b.extend(p.to_le_bytes());
    }
    for d in &chain.digits {
        b.extend((d.len() as u64).to_le_bytes());
        for &i in d {
            b.extend((i as u64).to_le_bytes());
        }
    }
    b.extend((chain.level_unit as u64).to_le_bytes());
    b.extend(chain.word_bits.to_le_bytes());
    format!("{:016x}", fnv1a64(&b))
}

/// The chain of a preset name.
pub fn chain_of(name: &str) -> Result<Chain> {
    let spec = pc_core::params::ChainSpec::preset(name)?;
    Ok(Chain::generate(&spec)?)
}
