//! The client: key generation from the secret on the host (every key a `KeySpec` asks for, streamed into a bundle),
//! secret-key encryption of encoded slot vectors, decryption and decoding. Host NTTs and the KSKA expander run on the
//! caller's rayon pool; samplers draw from the caller's `Prng` (per-row / per-digit sub-streams keyed from it).
use crate::error::{Error, Result};
use crate::ntt::Ring;
use crate::secret::ClientSecret;
use crate::spec::{params_hash, KeyReq, KeyShape, KeySpec, Role};
use crate::wire::{self, BundleHeader, BundleWriter, CtHeader, CtWire, Entry, WireMeta};
use pc_core::ccmm_keys::CcmmKeys;
use pc_core::encode::{Complex, Encoder, Payload};
use pc_core::galois;
use pc_core::keys::{kska_expand_row, wide_err_max, DiscreteGaussian, KskSeed, Prng, WideErr};
use pc_core::modmul::{invmod, mulmod, powmod};
use pc_core::params::Chain;
use pc_core::pcmm_keys::PcmmKeys;
use pc_core::scale::ScaleTables;
use rayon::prelude::*;
use std::io::Write;
use std::time::Instant;

mod pack;
pub use pack::{check_pack_stride, pack_a_eval, pack_a_row, pack_max_stride, pack_row_ids};

/// Seconds and sizes of one `Client::keygen`.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct KeyGenStats {
    pub keys: usize,
    pub bytes: u64,
    pub ksk_s: f64,
    pub spru_s: f64,
    pub pcmm_s: f64,
    pub ccmm_s: f64,
    pub pk_s: f64,
    pub total_s: f64,
    /// Bytes per entry kind.
    pub ksk_bytes: u64,
    pub pcmm_bytes: u64,
    pub ccmm_bytes: u64,
    pub other_bytes: u64,
}

/// The message-independent part of one seeded encryption (`Client::precompute`): the c1 row seeds and per row
/// NTT(e) - c1 s, eval form, `[row][N]` (`coeff`: coefficient form, e - INTT(c1 s), a short-c0 frame's).
pub struct PreEnc {
    pub level: u32,
    pub regen: bool,
    pub coeff: bool,
    keys: Vec<[u32; 8]>,
    base: Vec<u32>,
}

pub struct Client {
    pub name: String,
    pub chain: Chain,
    pub ring: Ring,
    pub params_hash: String,
    /// N / n of a subring client (`sub`), 1 otherwise.
    pub stride: usize,
    enc: Encoder,
    scale: ScaleTables,
    secret: ClientSecret,
    /// `s` in eval form at every prime id (Q then P).
    s_eval: Vec<Vec<u32>>,
    /// The sparse secret's eval rows (frames the server switched to it: `CtHeader::sparse`).
    s_sparse_eval: Vec<Vec<u32>>,
    gauss: DiscreteGaussian,
    /// The SPRU block key of the last keygen that asked for one (relation checks).
    spru_block: Option<Vec<i8>>,
    /// The sparse secret's eval rows at q0's two primes (`sparse_ntt`), made on first use.
    sparse_eval: std::sync::OnceLock<[Vec<u32>; 2]>,
    /// The pack secret's small-ring tables (`pack_centred`), made on first use.
    pack_tabs: std::sync::OnceLock<pack::PackTabs>,
}

/// Sparse frames decrypt by shifts of c1 up to this many nonzero secret coefficients, by NTT products above.
const SPARSE_SHIFT_H: usize = 32;

/// mod-p product of two residues below 2^32.
#[inline(always)]
fn mm(a: u32, b: u32, p: u64) -> u64 {
    a as u64 * b as u64 % p
}

/// The smallest subring a client encrypts in (`Client::sub`): its dense ternary secret is analysed at degree 8192
/// (over 260 bits at a 110-bit modulus, lattice estimator); smaller rings are not.
pub const SUB_MIN_DEGREE: usize = 8192;

impl Client {
    /// A client for chain preset `name` holding `secret` (n32: u32 words, primes below 2^31).
    pub fn new(name: &str, secret: ClientSecret) -> Result<Self> {
        let chain = crate::spec::chain_of(name)?;
        let hash = params_hash(&chain);
        Self::on(name, chain, hash, 1, secret)
    }

    /// A client on the subring Z[X^(N / n)] of chain `name` (n | N coefficients, `secret` of n): its frames
    /// (short-c0 only, `encrypt_pre(.., drop)`) are ciphertexts of the ring of n coefficients over the chain's primes,
    /// n / N the size, which the server lifts (`CtWire::lifted`) to ciphertexts under secret(X^(N / n)) and brings to
    /// the main secret with an entry key (`keygen_entry`). A frame's slots are the first n / 2 of the lift's, which
    /// repeat them; its coefficient i is the lift's i N / n. The seeds' c1 rows are coefficient form (`coeff1`).
    pub fn sub(name: &str, n: usize, secret: ClientSecret) -> Result<Self> {
        let full = crate::spec::chain_of(name)?;
        if n < SUB_MIN_DEGREE || full.n % n != 0 || !n.is_power_of_two() {
            return Err(Error::Params(format!("subring of {n} coefficients in a ring of {} (at least {SUB_MIN_DEGREE})", full.n)));
        }
        let k = full.n / n;
        // psi^k is a primitive 2n-th root where psi is a primitive 2N-th one
        let root = |ps: &[u64], rs: &[u64]| ps.iter().zip(rs).map(|(&p, &r)| powmod(r, k as u64, p)).collect();
        let chain = Chain { n, q_roots: root(&full.q, &full.q_roots), p_roots: root(&full.p, &full.p_roots), ..full.clone() };
        Self::on(name, chain, params_hash(&full), k, secret)
    }

    fn on(name: &str, chain: Chain, params_hash: String, stride: usize, secret: ClientSecret) -> Result<Self> {
        if chain.word_bits != 32 {
            return Err(Error::Params(format!("chain {name}: the client packs 32-bit words only (word {} bits)", chain.word_bits)));
        }
        if secret.sk.s.len() != chain.n || secret.sk.s_sparse.len() != chain.n || secret.pack.as_ref().is_some_and(|t| t.len() != chain.n) {
            return Err(Error::Params(format!("secret of {} / {} coefficients for N = {}", secret.sk.s.len(), secret.sk.s_sparse.len(), chain.n)));
        }
        let ring = Ring::new(&chain)?;
        let s_eval = ring.eval_all(&secret.sk.s.iter().map(|&x| x as i64).collect::<Vec<_>>());
        let s_sparse_eval = ring.eval_all(&secret.sk.s_sparse.iter().map(|&x| x as i64).collect::<Vec<_>>());
        Ok(Client {
            name: name.to_string(),
            params_hash,
            stride,
            enc: Encoder::new(&chain),
            scale: ScaleTables::precompute(&chain)?,
            ring,
            chain,
            secret,
            s_eval,
            s_sparse_eval,
            gauss: DiscreteGaussian::new(DiscreteGaussian::SIGMA)?,
            spru_block: None,
            sparse_eval: std::sync::OnceLock::new(),
            pack_tabs: std::sync::OnceLock::new(),
        })
    }

    pub fn secret(&self) -> &ClientSecret {
        &self.secret
    }

    /// Top Q prime id of a ciphertext at `level` (primes dropped).
    pub fn top_of(&self, level: u32) -> Result<usize> {
        self.chain.top_at(level).ok_or_else(|| Error::Params(format!("level {level} is not a level of the {}-prime chain", self.chain.q.len())))
    }

    /// The metadata of a fresh encryption at `level`: the level's scaling factor to the power `deg`, every slot.
    pub fn fresh_meta(&self, level: u32, deg: u8) -> Result<WireMeta> {
        let sf = self.scale.sf(self.top_of(level)? as i32)?;
        Ok(WireMeta { level, deg, nf: sf.powi(deg as i32), slots: (self.chain.n / 2) as u32, tag: serde_json::Value::Null })
    }

    // ── key generation ────────────────────────────────────────────────────────────────────────────────────────

    /// `rows[id]` = sigma_g of the eval rows `src[id]` (gather; `src` indexed by prime id) for every id of `ids`.
    fn gathered(src: &[Vec<u32>], g: u64, ids: &[usize], n: usize) -> Result<Vec<Option<Vec<u32>>>> {
        let t = galois::eval_gather_table(g, n)?;
        let mut out: Vec<Option<Vec<u32>>> = vec![None; src.len()];
        let rows: Vec<(usize, Vec<u32>)> = ids.par_iter().map(|&id| (id, t.iter().map(|&i| src[id][i as usize]).collect())).collect();
        for (id, r) in rows {
            out[id] = Some(r);
        }
        Ok(out)
    }

    /// Packed `b` of one switching key (relation in `spec` module doc).
    #[allow(clippy::too_many_arguments)]
    fn ksk_packed(&self, shape: &KeyShape, s_new: &[Option<Vec<u32>>], s_old: &[Vec<u32>], sq: bool, seed: &KskSeed, err_key: [u32; 8], bits: u32, row_words: usize) -> Vec<u32> {
        self.ksk_packed_with(shape, s_new, s_old, sq, seed, err_key, bits, row_words, None, 0)
    }

    /// Error shift of a key under a sparse secret (`Role::EncDenseToSparse`, `Role::SpruAtob`: one digit at the bottom
    /// over P'), 0 for every other role (`pc_core::keys::wide_err_shift`).
    pub fn err_shift(&self, key: &KeyReq) -> u32 {
        match key.role {
            Role::EncDenseToSparse | Role::SpruAtob if key.shape.ndig == 1 => pc_core::keys::wide_err_shift_of(&self.chain, key.shape.q_top, key.shape.kp),
            _ => 0,
        }
    }

    /// `ksk_packed` with the digit map and the gadget (P mod q_t by prime id) given (level relinearization keys) and
    /// the error shift (`err_shift`).
    #[allow(clippy::too_many_arguments)]
    fn ksk_packed_with(&self, shape: &KeyShape, s_new: &[Option<Vec<u32>>], s_old: &[Vec<u32>], sq: bool, seed: &KskSeed, err_key: [u32; 8], bits: u32, row_words: usize, ov: Option<(&[i32], &[u32])>, shift: u32) -> Vec<u32> {
        let n = self.chain.n;
        let ids = shape.row_ids();
        let rows = ids.len();
        let nq = self.ring.nq;
        let errs: Vec<WideErr> = (0..shape.ndig).into_par_iter().map(|d| WideErr::sample(&self.gauss, &mut Prng::from_seed(err_key, d as u32), n, shift)).collect();
        let mut out = vec![0u32; shape.ndig * rows * row_words];
        out.par_chunks_mut(row_words).enumerate().for_each(|(r, o)| {
            let (d, id) = (r / rows, ids[r % rows]);
            let p = self.ring.primes[id];
            let mut b: Vec<u32> = errs[d].residues(p).into_iter().map(|x| x as u32).collect();
            self.ring.ntt[id].fwd(&mut b);
            let mut a = vec![0u32; n];
            kska_expand_row(seed, d as u32, p as u32, &mut a);
            let sn = s_new[id].as_ref().expect("s_new row of every stored prime id");
            let (inq, pm) = match ov {
                Some((dof, g)) => {
                    let inq = id < nq && dof[id] == d as i32;
                    (inq, if inq { g[id] } else { 0 })
                }
                None => {
                    let inq = id < nq && self.ring.digit_of(id) == Some(d);
                    (inq, if inq { self.ring.gadget(shape.kp)[id] } else { 0 })
                }
            };
            let so = &s_old[id];
            for i in 0..n {
                let mut v = b[i] as u64 + p - mm(a[i], sn[i], p);
                if inq {
                    let x = if sq { mm(so[i], so[i], p) as u32 } else { so[i] };
                    v += mm(pm, x, p);
                }
                b[i] = (v % p) as u32;
            }
            wire::pack_row(&b, bits, o);
        });
        out
    }

    /// A level relinearization key's digit map and gadget (P' mod q_t, Q ids <= top) by prime id.
    fn level_tables(&self, top: usize) -> Result<(Vec<i32>, Vec<u32>)> {
        let chain = &self.chain;
        let (dg, sp, _) = chain.level_relin_layout(top, crate::spec::LEVEL_RELIN_CAP).ok_or_else(|| Error::Spec(format!("no level relinearization key at top {top}")))?;
        let rows = chain.q.len() + chain.p.len();
        let pr = &self.ring.primes;
        let dof: Vec<i32> = (0..rows).map(|t| dg.iter().position(|g| g.contains(&t)).map_or(-1, |d| d as i32)).collect();
        let g: Vec<u32> = (0..rows).map(|t| if t <= top { sp.iter().fold(1u64, |acc, &x| acc * (pr[x] % pr[t]) % pr[t]) as u32 } else { 0 }).collect();
        Ok((dof, g))
    }

    /// Eval rows (every prime id; None outside `ids`) of a signed small polynomial.
    fn rows_of(&self, c: &[i8], ids: &[usize]) -> Vec<Option<Vec<u32>>> {
        let ci: Vec<i64> = c.iter().map(|&x| x as i64).collect();
        let mut out: Vec<Option<Vec<u32>>> = vec![None; self.ring.primes.len()];
        let rows: Vec<(usize, Vec<u32>)> = ids.par_iter().map(|&id| (id, self.ring.eval_row(&ci, id))).collect();
        for (id, r) in rows {
            out[id] = Some(r);
        }
        out
    }

    /// Eval rows of a signed polynomial at every prime id (dense table).
    fn dense_rows(&self, c: &[i8]) -> Vec<Vec<u32>> {
        self.ring.eval_all(&c.iter().map(|&x| x as i64).collect::<Vec<_>>())
    }

    /// Generate every key of `spec` and stream the bundle into `out`. `threads`: the rayon pool size.
    pub fn keygen<Wr: Write + Send>(&mut self, spec: &KeySpec, out: Wr, prng: &mut Prng, threads: usize) -> Result<KeyGenStats> {
        self.keygen_entry(spec, out, prng, threads, &[], &[])
    }

    /// `keygen`, the rotation keys of the steps `entry` made entry keys from the subring secret `u` (`sub`'s, n | N
    /// coefficients): b + a sigma_g^-1(s) = P u(X^(N / n)) + e, so the rotation by such a step of a lifted subring
    /// frame (`CtWire::lifted`) is the rotated plaintext under this client's secret. Those steps rotate nothing else.
    pub fn keygen_entry<Wr: Write + Send>(&mut self, spec: &KeySpec, out: Wr, prng: &mut Prng, threads: usize, entry: &[i64], u: &[i8]) -> Result<KeyGenStats> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build().map_err(|e| Error::Params(format!("rayon pool of {threads}: {e}")))?;
        pool.install(|| self.keygen_in_pool(spec, out, prng, entry, u))
    }

    /// u(X^(N / n)) for a subring secret `u` of n | N coefficients.
    fn lifted_secret(&self, u: &[i8]) -> Result<Vec<i8>> {
        let n = self.chain.n;
        if u.is_empty() || n % u.len() != 0 {
            return Err(Error::Params(format!("subring secret of {} coefficients in a ring of {n}", u.len())));
        }
        let mut v = vec![0i8; n];
        for (i, &x) in u.iter().enumerate() {
            v[i * (n / u.len())] = x;
        }
        Ok(v)
    }

    /// Whether `role` is a rotation by one of the steps `entry` (mod N / 2).
    fn is_entry(&self, role: &Role, entry: &[i64]) -> bool {
        let half = (self.chain.n / 2) as i64;
        matches!(role, Role::Rot { step, .. } if entry.iter().any(|e| e.rem_euclid(half) == step.rem_euclid(half)))
    }

    fn keygen_in_pool<Wr: Write>(&mut self, spec: &KeySpec, out: Wr, prng: &mut Prng, entry: &[i64], u: &[i8]) -> Result<KeyGenStats> {
        let t0 = Instant::now();
        if self.stride != 1 {
            return Err(Error::Spec("a subring client makes no keys (the main client's keygen_entry takes its secret)".into()));
        }
        let u_eval = if entry.is_empty() { None } else { Some(self.dense_rows(&self.lifted_secret(u)?)) };
        let chain = &self.chain;
        if spec.chain != self.name || spec.params_hash != self.params_hash {
            return Err(Error::Spec(format!("spec for chain {} ({}), this client runs {} ({})", spec.chain, spec.params_hash, self.name, self.params_hash)));
        }
        spec.check(chain)?;
        let n = chain.n;
        let bits = chain.prime_bits().into_iter().max().unwrap_or(0);
        if bits == 0 || bits > 31 {
            return Err(Error::Params(format!("widest prime has {bits} bits; packing needs 1..=31")));
        }
        let row_words = wire::packed_row_words(n, bits);
        let mut st = KeyGenStats::default();
        // small entries first (generated in memory), then the switching keys streamed one by one
        let mut small: Vec<(Entry, Vec<u32>)> = vec![];
        let tp = Instant::now();
        for &t in &spec.pcmm_t {
            let k = PcmmKeys::generate(&self.secret.sk.s, &chain.q[..4], t, prng)?;
            let words = k.fwd.len() + k.back.len() + k.pack.len();
            let mut v = Vec::with_capacity(words);
            v.extend_from_slice(&k.fwd);
            v.extend_from_slice(&k.back);
            v.extend_from_slice(&k.pack);
            small.push((Entry::Pcmm { t, primes: k.primes, split: k.split, fwd: k.fwd.len(), back: k.back.len(), pack: k.pack.len(), words }, v));
            st.pcmm_bytes += 4 * words as u64;
        }
        st.pcmm_s = tp.elapsed().as_secs_f64();
        let tc = Instant::now();
        if spec.ccmm {
            let (k, _) = CcmmKeys::generate(&self.secret.sk.s, &chain.q[..4], prng)?;
            let words = k.fwd.len() + k.back.len() + k.autos.len() + k.rlk.len();
            let mut v = Vec::with_capacity(words);
            for part in [&k.fwd, &k.back, &k.autos, &k.rlk] {
                v.extend_from_slice(part);
            }
            small.push((Entry::Ccmm { primes: k.primes, fwd: k.fwd.len(), back: k.back.len(), autos: k.autos.len(), rlk: k.rlk.len(), words }, v));
            st.ccmm_bytes += 4 * words as u64;
        }
        st.ccmm_s = tc.elapsed().as_secs_f64();
        let ts = Instant::now();
        self.spru_block = None;
        if let Some(sp) = &spec.spru {
            let block = spru_block_key(prng, n, sp.h);
            let cs = self.spru_cs(&block, sp.h, sp.n, sp.cs_level, sp.cs_nf, prng)?;
            st.other_bytes += 4 * cs.data.len() as u64;
            small.push((Entry::SpruCs { k: cs.header.k, rows: cs.header.rows, level: sp.cs_level, nf: sp.cs_nf, words: cs.data.len() }, cs.data));
            self.spru_block = Some(block);
        }
        st.spru_s = ts.elapsed().as_secs_f64();
        let tk = Instant::now();
        if spec.public_key {
            let pk = self.public_key(prng)?;
            st.other_bytes += 4 * pk.len() as u64;
            small.push((Entry::PublicKey { rows: chain.q.len(), words: pk.len() }, pk));
        }
        st.pk_s = tk.elapsed().as_secs_f64();
        // header: the small entries, then one entry per switching key with its seed drawn now
        let seeds: Vec<(KskSeed, [u32; 8])> = spec.keys.iter().map(|_| (prng.ksk_seed(), prng.ksk_seed().0)).collect();
        let mut entries: Vec<Entry> = small.iter().map(|(e, _)| e.clone()).collect();
        for (k, (seed, _)) in spec.keys.iter().zip(&seeds) {
            entries.push(Entry::Ksk { key: *k, seed: seed.0, words: wire::ksk_words(&k.shape, row_words) });
        }
        let header = BundleHeader { chain: self.name.clone(), params_hash: self.params_hash.clone(), contract: spec.contract.clone(), n, bits, row_words, entries };
        let mut w = BundleWriter::new(out, header)?;
        for (_, v) in &small {
            w.put(v)?;
        }
        drop(small);
        let tks = Instant::now();
        let needs_sparse = spec.keys.iter().any(|k| matches!(k.role, Role::EncDenseToSparse | Role::EncSparseToDense | Role::SparseRot { .. }));
        let s_sparse = if needs_sparse { Some(self.dense_rows(&self.secret.sk.s_sparse)) } else { None };
        let s_all: Vec<Option<Vec<u32>>> = self.s_eval.iter().cloned().map(Some).collect();
        for (k, (seed, ek)) in spec.keys.iter().zip(&seeds) {
            let ids = k.shape.row_ids();
            let packed = match k.role {
                Role::Relin => self.ksk_packed(&k.shape, &s_all, &self.s_eval, true, seed, *ek, bits, row_words),
                Role::RelinLevel { top } => {
                    let (dof, g) = self.level_tables(top)?;
                    self.ksk_packed_with(&k.shape, &s_all, &self.s_eval, true, seed, *ek, bits, row_words, Some((&dof, &g)), 0)
                }
                Role::Rot { .. } | Role::Conj | Role::Auto { .. } => {
                    let g = k.role.galois(n).ok_or_else(|| Error::Spec(format!("{:?} without a Galois element", k.role)))?;
                    let ginv = galois::galois_inverse(g, n)?;
                    let s_new = Self::gathered(&self.s_eval, ginv, &ids, n)?;
                    let s_old = u_eval.as_ref().filter(|_| self.is_entry(&k.role, entry)).unwrap_or(&self.s_eval);
                    self.ksk_packed(&k.shape, &s_new, s_old, false, seed, *ek, bits, row_words)
                }
                Role::EncDenseToSparse => {
                    let sp = s_sparse.as_ref().ok_or_else(|| Error::Spec("sparse secret rows".into()))?;
                    let s_new: Vec<Option<Vec<u32>>> = sp.iter().cloned().map(Some).collect();
                    self.ksk_packed_with(&k.shape, &s_new, &self.s_eval, false, seed, *ek, bits, row_words, None, self.err_shift(k))
                }
                Role::EncSparseToDense => {
                    let sp = s_sparse.as_ref().ok_or_else(|| Error::Spec("sparse secret rows".into()))?;
                    self.ksk_packed(&k.shape, &s_all, sp, false, seed, *ek, bits, row_words)
                }
                Role::SparseRot { galois, .. } => {
                    let sp = s_sparse.as_ref().ok_or_else(|| Error::Spec("sparse secret rows".into()))?;
                    let s_new = Self::gathered(&self.s_eval, galois::galois_inverse(galois, n)?, &ids, n)?;
                    self.ksk_packed(&k.shape, &s_new, sp, false, seed, *ek, bits, row_words)
                }
                Role::SpruAtob => {
                    let block = self.spru_block.as_ref().ok_or_else(|| Error::Spec("SpruAtob key without a spru request".into()))?;
                    let s_new = self.rows_of(block, &ids);
                    self.ksk_packed_with(&k.shape, &s_new, &self.s_eval, false, seed, *ek, bits, row_words, None, self.err_shift(k))
                }
            };
            w.put(&packed)?;
            st.ksk_bytes += 4 * packed.len() as u64;
            st.keys += 1;
        }
        st.ksk_s = tks.elapsed().as_secs_f64();
        st.bytes = w.finish()?;
        st.total_s = t0.elapsed().as_secs_f64();
        Ok(st)
    }

    /// The SPRU bootstrapping-key ciphertexts Enc(S_u), u < 2n, at `level` (scale `nf`, every slot, real payload).
    fn spru_cs(&self, block: &[i8], h: usize, n_comp: usize, level: u32, nf: f64, prng: &mut Prng) -> Result<CtWire> {
        let n = self.chain.n;
        let meta = WireMeta { level, deg: 1, nf, slots: (n / 2) as u32, tag: serde_json::Value::Null };
        let vals: Vec<Vec<Complex>> = (0..2 * n_comp).map(|u| spru_key_slots(block, h, n_comp, n, u)).collect();
        self.encrypt(&vals, &meta, Payload::Real, prng)
    }

    /// `(pk0, pk1) = (-a s + e, a)`, eval form over every Q id: `[part][row][N]`.
    fn public_key(&self, prng: &mut Prng) -> Result<Vec<u32>> {
        let (n, nq) = (self.chain.n, self.chain.q.len());
        let e = self.gauss.sample_vec(prng, n);
        let keys: Vec<[u32; 8]> = (0..nq).map(|_| prng.ksk_seed().0).collect();
        let mut out = vec![0u32; 2 * nq * n];
        let (p0, p1) = out.split_at_mut(nq * n);
        p0.par_chunks_mut(n).zip(p1.par_chunks_mut(n)).enumerate().for_each(|(r, (c0, c1))| {
            let p = self.ring.primes[r];
            let mut g = Prng::from_seed(keys[r], 0);
            g.fill_below(p, c1);
            c0.iter_mut().zip(&e).for_each(|(x, &v)| *x = v.rem_euclid(p as i64) as u32);
            self.ring.ntt[r].fwd(c0);
            let s = &self.s_eval[r];
            for i in 0..n {
                c0[i] = ((c0[i] as u64 + p - mm(c1[i], s[i], p)) % p) as u32;
            }
        });
        Ok(out)
    }

    // ── encryption / decryption ───────────────────────────────────────────────────────────────────────────────

    /// Secret-key encryption of `values.len()` slot vectors (each zero-padded to `meta.slots`) at `meta`:
    /// `c0 = -a s + e + m`, `c1 = a` (a uniform), eval form over Q ids `0..=top`.
    pub fn encrypt(&self, values: &[Vec<Complex>], meta: &WireMeta, payload: Payload, prng: &mut Prng) -> Result<CtWire> {
        self.encrypt_as(values, meta, payload, prng, false, false)
    }

    /// `encrypt`, the frame `seeded`: c1's rows replaced by the seeds they are drawn from (half the frame). `regen`:
    /// c1 drawn with the random-access expander (`cts_expand_row`), so the server can keep the seeds.
    pub fn encrypt_as(&self, values: &[Vec<Complex>], meta: &WireMeta, payload: Payload, prng: &mut Prng, seeded: bool, regen: bool) -> Result<CtWire> {
        if self.stride != 1 {
            return Err(Error::Params("a subring client sends short-c0 frames only (encrypt_pre(.., drop))".into()));
        }
        let n = self.chain.n;
        let top = self.top_of(meta.level)?;
        let rows = top + 1;
        let slots = if meta.slots == 0 { n / 2 } else { meta.slots as usize };
        if values.is_empty() {
            return Err(Error::Params("encrypt: no values".into()));
        }
        let k = values.len();
        let mut data = vec![0u32; k * 2 * rows * n];
        for (c, v) in values.iter().enumerate() {
            let m = self.enc.encode_slots(v, slots, top, payload, meta.nf)?;
            let e = self.gauss.sample_vec(prng, n);
            let keys: Vec<[u32; 8]> = (0..rows).map(|_| prng.ksk_seed().0).collect();
            let ct = &mut data[c * 2 * rows * n..(c + 1) * 2 * rows * n];
            let (p0, p1) = ct.split_at_mut(rows * n);
            p0.par_chunks_mut(n).zip(p1.par_chunks_mut(n)).enumerate().for_each(|(r, (c0, c1))| {
                let p = self.ring.primes[r];
                if regen {
                    pc_core::keys::cts_expand_row(&keys[r], p as u32, c1);
                } else {
                    let mut g = Prng::from_seed(keys[r], 0);
                    g.fill_below(p, c1);
                }
                for i in 0..n {
                    c0[i] = ((m[r][i] % p + e[i].rem_euclid(p as i64) as u64) % p) as u32;
                }
                self.ring.ntt[r].fwd(c0);
                let s = &self.s_eval[r];
                for i in 0..n {
                    c0[i] = ((c0[i] as u64 + p - mm(c1[i], s[i], p)) % p) as u32;
                }
            });
            if seeded {
                let c1 = &mut ct[rows * n..];
                for (r, key) in keys.iter().enumerate() {
                    c1[r * 8..r * 8 + 8].copy_from_slice(key);
                }
            }
        }
        if seeded {
            // per ciphertext: c0 rows, then the seeds (written at the start of its c1 rows above)
            let mut out = Vec::with_capacity(k * rows * (n + 8));
            for c in 0..k {
                let ct = &data[c * 2 * rows * n..(c + 1) * 2 * rows * n];
                out.extend_from_slice(&ct[..rows * n]);
                out.extend_from_slice(&ct[rows * n..rows * n + rows * 8]);
            }
            data = out;
        }
        Ok(CtWire { header: CtHeader { params_hash: self.params_hash.clone(), n, k, rows, meta: meta.clone(), bits: None, seeded, regen: seeded && regen, bits1: None, sparse: false, drop: None, coeff0: false, coeff1: false, sub1: None }, data })
    }

    /// The message-independent part of one seeded encryption at `level` (drawn from `prng` in `encrypt_as`'s order: e,
    /// then the row seeds): per row NTT(e) - c1 s, so `encrypt_pre` is an encode, one NTT per row and an add.
    pub fn precompute(&self, level: u32, prng: &mut Prng, regen: bool) -> Result<PreEnc> {
        self.precompute_as(level, prng, regen, false)
    }

    /// `precompute`, the part in coefficient form when `coeff` (the same draws): a short-c0 frame's
    /// (`encrypt_pre(.., drop)`) is then an encode and an add, no transform.
    pub fn precompute_as(&self, level: u32, prng: &mut Prng, regen: bool, coeff: bool) -> Result<PreEnc> {
        let n = self.chain.n;
        let top = self.top_of(level)?;
        let e = self.gauss.sample_vec(prng, n);
        let keys: Vec<[u32; 8]> = (0..=top).map(|_| prng.ksk_seed().0).collect();
        let mut base = vec![0u32; (top + 1) * n];
        base.par_chunks_mut(n).enumerate().for_each(|(r, b)| {
            let p = self.ring.primes[r];
            let mut c1 = vec![0u32; n];
            if regen {
                pc_core::keys::cts_expand_row(&keys[r], p as u32, &mut c1);
            } else {
                let mut g = Prng::from_seed(keys[r], 0);
                g.fill_below(p, &mut c1);
            }
            if self.stride != 1 {
                // a subring frame's c1 is the seed's row as coefficients (`CtHeader::coeff1`)
                self.ring.ntt[r].fwd(&mut c1);
            }
            let s = &self.s_eval[r];
            if coeff {
                for i in 0..n {
                    b[i] = mm(c1[i], s[i], p) as u32;
                }
                self.ring.ntt[r].inv(b);
                for i in 0..n {
                    b[i] = ((e[i].rem_euclid(p as i64) as u64 + p - b[i] as u64) % p) as u32;
                }
                return;
            }
            for i in 0..n {
                b[i] = e[i].rem_euclid(p as i64) as u32;
            }
            self.ring.ntt[r].fwd(b);
            for i in 0..n {
                b[i] = ((b[i] as u64 + p - mm(c1[i], s[i], p)) % p) as u32;
            }
        });
        Ok(PreEnc { level, regen, coeff, keys, base })
    }

    /// The seeded frame of `encrypt_as(.., seeded = true, pre.regen)` from a precomputed part (the same frame for the
    /// same draws): c0 = NTT(m) + (NTT(e) - c1 s). `drop`: the short-c0 frame instead (`CtHeader::drop`), c0 = m + (e -
    /// INTT(c1 s)) in coefficient form without its low `drop` bits (not a `regen` part's).
    pub fn encrypt_pre(&self, values: &[Complex], meta: &WireMeta, payload: Payload, pre: PreEnc, drop: Option<u32>) -> Result<CtWire> {
        let n = self.chain.n;
        let slots = if meta.slots == 0 { n / 2 } else { meta.slots as usize };
        let m = self.enc.encode_slots(values, slots, self.top_of(meta.level)?, payload, meta.nf)?;
        self.encrypt_rows(m, meta, pre, drop)
    }

    /// `encrypt_pre` of a plaintext given by its coefficients (`n` reals at scale `meta.nf`, no slot FFT).
    pub fn encrypt_pre_coeffs(&self, coeffs: &[f64], meta: &WireMeta, pre: PreEnc, drop: Option<u32>) -> Result<CtWire> {
        let m = self.enc.encode_coeff_rows(coeffs, self.top_of(meta.level)?, meta.nf)?;
        self.encrypt_rows(m, meta, pre, drop)
    }

    fn encrypt_rows(&self, m: Vec<Vec<u64>>, meta: &WireMeta, pre: PreEnc, drop: Option<u32>) -> Result<CtWire> {
        let n = self.chain.n;
        let top = self.top_of(meta.level)?;
        if meta.level != pre.level {
            return Err(Error::Params(format!("encrypt_pre: precomputed at level {}, frame at {}", pre.level, meta.level)));
        }
        if drop.is_some() && pre.regen {
            return Err(Error::Params("encrypt_pre: a short-c0 frame of a regen part".into()));
        }
        if drop.is_none() && self.stride != 1 {
            return Err(Error::Params("a subring client sends short-c0 frames only (encrypt_pre(.., drop))".into()));
        }
        let rows = top + 1;
        let mut data = pre.base;
        // the sum in the frame's form: the message transformed to an eval part, an eval part brought back to a short frame
        let short = drop.is_some();
        data.par_chunks_mut(n).enumerate().for_each(|(r, b)| {
            let p = self.ring.primes[r];
            let mut c0: Vec<u32> = m[r].iter().map(|&x| (x % p) as u32).collect();
            if short && !pre.coeff {
                self.ring.ntt[r].inv(b);
            } else if !short && pre.coeff {
                self.ring.ntt[r].fwd(b);
            }
            if !short {
                self.ring.ntt[r].fwd(&mut c0);
            }
            for i in 0..n {
                b[i] = ((c0[i] as u64 + b[i] as u64) % p) as u32;
            }
        });
        if let Some(d) = drop {
            let rs: Vec<&[u32]> = data.chunks(n).collect();
            let mut out = Vec::new();
            let bits = crate::wire::pack_dropped(&self.ring.primes[..rows], &rs, d, &mut out)?;
            out.extend(pre.keys.iter().flatten());
            return Ok(CtWire { header: CtHeader { params_hash: self.params_hash.clone(), n, k: 1, rows, meta: meta.clone(), bits: Some(bits), seeded: true, regen: false, bits1: None, sparse: false, drop, coeff0: false, coeff1: self.stride != 1, sub1: None }, data: out });
        }
        data.extend(pre.keys.iter().flatten());
        Ok(CtWire { header: CtHeader { params_hash: self.params_hash.clone(), n, k: 1, rows, meta: meta.clone(), bits: None, seeded: true, regen: pre.regen, bits1: None, sparse: false, drop: None, coeff0: false, coeff1: false, sub1: None }, data })
    }

    /// Public-key encryption of `values` (one ciphertext each) with the key `pk` = (pk0, pk1) eval rows `[part][row][N]`
    /// over the first `pk_rows` Q ids (`Entry::PublicKey`): (pk0 u + m + e0, pk1 u + e1), u ternary. For a party without
    /// the secret (a user encrypting under the master public key).
    pub fn encrypt_public(&self, values: &[Vec<Complex>], meta: &WireMeta, payload: Payload, prng: &mut Prng, pk: &[u32], pk_rows: usize) -> Result<CtWire> {
        let n = self.chain.n;
        let top = self.top_of(meta.level)?;
        let slots = if meta.slots == 0 { n / 2 } else { meta.slots as usize };
        let ms = values.iter().map(|v| self.enc.encode_slots(v, slots, top, payload, meta.nf)).collect::<std::result::Result<Vec<_>, _>>()?;
        self.encrypt_public_rows(ms, meta, prng, pk, pk_rows)
    }

    /// `encrypt_public` of a plaintext given by its coefficients (`n` reals at scale `meta.nf`, no slot FFT).
    pub fn encrypt_public_coeffs(&self, coeffs: &[f64], meta: &WireMeta, prng: &mut Prng, pk: &[u32], pk_rows: usize) -> Result<CtWire> {
        let m = self.enc.encode_coeff_rows(coeffs, self.top_of(meta.level)?, meta.nf)?;
        self.encrypt_public_rows(vec![m], meta, prng, pk, pk_rows)
    }

    fn encrypt_public_rows(&self, ms: Vec<Vec<Vec<u64>>>, meta: &WireMeta, prng: &mut Prng, pk: &[u32], pk_rows: usize) -> Result<CtWire> {
        let n = self.chain.n;
        let rows = self.top_of(meta.level)? + 1;
        if pk_rows < rows || pk.len() != 2 * pk_rows * n {
            return Err(Error::Params(format!("public key of {pk_rows} rows ({} words) for a {rows}-row ciphertext", pk.len())));
        }
        let k = ms.len();
        let mut data = vec![0u32; k * 2 * rows * n];
        for (c, m) in ms.iter().enumerate() {
            let u = pc_core::keys::sample_ternary(prng, n);
            let (e0, e1) = (self.gauss.sample_vec(prng, n), self.gauss.sample_vec(prng, n));
            let ct = &mut data[c * 2 * rows * n..(c + 1) * 2 * rows * n];
            let (p0, p1) = ct.split_at_mut(rows * n);
            p0.par_chunks_mut(n).zip(p1.par_chunks_mut(n)).enumerate().for_each(|(r, (c0, c1))| {
                let p = self.ring.primes[r];
                let mut ue: Vec<u32> = u.iter().map(|&x| (x as i64).rem_euclid(p as i64) as u32).collect();
                self.ring.ntt[r].fwd(&mut ue);
                for i in 0..n {
                    c0[i] = ((m[r][i] % p + e0[i].rem_euclid(p as i64) as u64) % p) as u32;
                    c1[i] = e1[i].rem_euclid(p as i64) as u32;
                }
                self.ring.ntt[r].fwd(c0);
                self.ring.ntt[r].fwd(c1);
                let (k0, k1) = (&pk[r * n..(r + 1) * n], &pk[(pk_rows + r) * n..(pk_rows + r + 1) * n]);
                for i in 0..n {
                    c0[i] = ((c0[i] as u64 + mm(k0[i], ue[i], p)) % p) as u32;
                    c1[i] = ((c1[i] as u64 + mm(k1[i], ue[i], p)) % p) as u32;
                }
            });
        }
        Ok(CtWire { header: CtHeader { params_hash: self.params_hash.clone(), n, k, rows, meta: meta.clone(), bits: None, seeded: false, regen: false, bits1: None, sparse: false, drop: None, coeff0: false, coeff1: false, sub1: None }, data })
    }

    /// Decoded slots of every ciphertext of `ct` (`meta.slots` slots, scale `meta.nf`): `c0 + c1 s` over the bottom
    /// 4 rows (2 when the ciphertext has fewer), exact centered CRT, FFT decode.
    pub fn decrypt(&self, ct: &CtWire, payload: Payload) -> Result<Vec<Vec<Complex>>> {
        if ct.header.seeded {
            return self.decrypt(&ct.expand_seeded(&self.chain.q)?, payload);
        }
        if ct.header.coeff0 || ct.header.coeff1 {
            return self.decrypt(&self.eval_c0(ct), payload);
        }
        let (d, slots) = self.decoded_rows(ct)?;
        let h = &ct.header;
        let n = h.n;
        (0..h.k)
            .map(|c| match (h.bits, h.sparse, d) {
                (Some(b0), false, 2) if h.sub1.is_some() => Ok(self.enc.decode_centered(&self.pack_centred(ct, c, b0, h.bits1.unwrap_or(b0))?, slots, payload, h.meta.nf)?),
                (Some(b0), true, 2) => Ok(self.enc.decode_centered(&self.sparse_centred(ct, c, b0, h.bits1.unwrap_or(b0)), slots, payload, h.meta.nf)?),
                _ if d >= 3 => Ok(decode4(&self.enc, &self.chain.q[..d], &self.plain_rows(ct, c, d), slots, payload, h.meta.nf, n)),
                _ => Ok(self.enc.decode_slots(&self.plain_rows(ct, c, d), slots, payload, h.meta.nf)?),
            })
            .collect()
    }

    /// The plaintext coefficients of every ciphertext of `ct` over `meta.nf` (no slot FFT): `decrypt`'s centred
    /// coefficients before the decode, e.g. integer data carried as coefficients.
    pub fn decrypt_coeffs(&self, ct: &CtWire) -> Result<Vec<Vec<f64>>> {
        if ct.header.seeded {
            return self.decrypt_coeffs(&ct.expand_seeded(&self.chain.q)?);
        }
        if ct.header.coeff0 || ct.header.coeff1 {
            return self.decrypt_coeffs(&self.eval_c0(ct));
        }
        let (d, _) = self.decoded_rows(ct)?;
        let h = &ct.header;
        (0..h.k)
            .map(|c| {
                let x = match (h.bits, h.sparse, d) {
                    (Some(b0), false, 2) if h.sub1.is_some() => self.pack_centred(ct, c, b0, h.bits1.unwrap_or(b0))?,
                    (Some(b0), true, 2) => self.sparse_centred(ct, c, b0, h.bits1.unwrap_or(b0)),
                    _ if d >= 3 => crt_centred(&self.chain.q[..d], &self.plain_rows(ct, c, d), 0..h.n),
                    _ => self.enc.crt_bottom(&self.plain_rows(ct, c, d))?,
                };
                Ok(x.into_iter().map(|v| v as f64 / h.meta.nf).collect())
            })
            .collect()
    }

    /// A `coeff0` / `coeff1` frame (a short-c0 frame expanded, a subring client's) with those parts' rows transformed:
    /// the plain eval frame.
    fn eval_c0(&self, ct: &CtWire) -> CtWire {
        let (n, rows) = (ct.header.n, ct.header.rows);
        let mut out = CtWire { header: CtHeader { coeff0: false, coeff1: false, ..ct.header.clone() }, data: ct.data.clone() };
        for c in out.data.chunks_mut(2 * rows * n) {
            for (part, coeff) in [ct.header.coeff0, ct.header.coeff1].into_iter().enumerate() {
                if coeff {
                    c[part * rows * n..(part + 1) * rows * n].par_chunks_mut(n).enumerate().for_each(|(r, row)| self.ring.ntt[r].fwd(row));
                }
            }
        }
        out
    }

    /// Checks an unseeded frame against this client; the rows `d` its decode reads and its slot count.
    fn decoded_rows(&self, ct: &CtWire) -> Result<(usize, usize)> {
        let h = &ct.header;
        if h.params_hash != self.params_hash || h.n != self.chain.n {
            return Err(Error::Wire(format!("ciphertext for params {} (n {}), this client runs {} (n {})", h.params_hash, h.n, self.params_hash, self.chain.n)));
        }
        if h.meta.deg != 1 {
            return Err(Error::Wire(format!("ciphertext of scale degree {}: the server realizes (rescales) before export", h.meta.deg)));
        }
        if !(h.meta.nf > 0.0) {
            return Err(Error::Wire(format!("ciphertext scale (meta.nf) = {}", h.meta.nf)));
        }
        if h.rows != self.top_of(h.meta.level)? + 1 {
            return Err(Error::Wire(format!("ciphertext of {} rows at level {} (top {})", h.rows, h.meta.level, self.top_of(h.meta.level)?)));
        }
        let unit = self.chain.level_unit;
        // a lean chain's level 48 holds q0 q1 q2: its 3 rows decode together (the bottom pair alone wraps above ~2^1.3)
        let d = if h.rows >= 4 { 4 } else if h.rows == 3 && self.chain.lone_top().is_some() { 3 } else { unit };
        if h.rows < d {
            return Err(Error::Wire(format!("ciphertext of {} rows is below the bottom level ({d})", h.rows)));
        }
        let slots = if h.meta.slots == 0 { h.n / 2 } else { h.meta.slots as usize };
        if !slots.is_power_of_two() || slots > h.n / 2 {
            return Err(Error::Wire(format!("ciphertext of {slots} slots in a ring of {}", h.n)));
        }
        if h.sub1.is_some() && !(h.bits.is_some() && !h.sparse && h.rows == 2) {
            return Err(Error::Wire("packed frame: a compressed bottom-level frame under the pack secret".into()));
        }
        if h.bits.is_some() && h.rows != d {
            return Err(Error::Wire(format!("compressed ciphertext of {} rows, the client decodes {d}", h.rows)));
        }
        Ok((d, if h.meta.slots == 0 { h.n / 2 } else { h.meta.slots as usize }))
    }

    /// Coefficient-form rows `0..d` of ciphertext `c`'s plaintext, `c0 + c1 s` (a compressed frame first back to
    /// eval-form residues of its decoded rows).
    fn plain_rows(&self, ct: &CtWire, c: usize, d: usize) -> Vec<Vec<u64>> {
        let h = &ct.header;
        let n = h.n;
        let eval: Option<Vec<[Vec<u32>; 2]>> = h.bits.map(|b0| {
            let q = &self.ring.primes[..d];
            let b1 = h.bits1.unwrap_or(b0);
            let (w0, w1) = (crate::wire::packed_words(n, b0), crate::wire::packed_words(n, b1));
            let base = c * (w0 + w1);
            let v0 = crate::wire::unpack_bits(&ct.data[base..base + w0], n, b0);
            let v1 = crate::wire::unpack_bits(&ct.data[base + w0..base + w0 + w1], n, b1);
            let parts: Vec<Vec<Vec<u64>>> = vec![crate::wire::unpack_coeffs(q, &v0, b0), crate::wire::unpack_coeffs(q, &v1, b1)];
            (0..d)
                .map(|r| {
                    let mut e = [parts[0][r].iter().map(|&x| x as u32).collect::<Vec<u32>>(), parts[1][r].iter().map(|&x| x as u32).collect::<Vec<u32>>()];
                    self.ring.ntt[r].fwd(&mut e[0]);
                    self.ring.ntt[r].fwd(&mut e[1]);
                    e
                })
                .collect()
        });
        (0..d)
            .into_par_iter()
            .map(|r| {
                let p = self.ring.primes[r];
                let sk = if h.sparse { &self.s_sparse_eval[r] } else { &self.s_eval[r] };
                let (c0, c1, s) = match &eval {
                    Some(e) => (&e[r][0][..], &e[r][1][..], sk),
                    None => (ct.row(c, 0, r), ct.row(c, 1, r), sk),
                };
                let mut m: Vec<u32> = (0..n).map(|i| ((c0[i] as u64 + mm(c1[i], s[i], p)) % p) as u32).collect();
                self.ring.ntt[r].inv(&mut m);
                m.into_iter().map(|x| x as u64).collect()
            })
            .collect()
    }

    /// A compressed frame at q0 under the sparse secret, centred: c0 + c1 s mod q0, by shifts of c1 (`sparse_shift`, a
    /// weight-32 secret) or by NTT products (`sparse_ntt`, heavier secrets).
    fn sparse_centred(&self, ct: &CtWire, c: usize, b0: u32, b1: u32) -> Vec<i128> {
        let n = ct.header.n;
        let q = self.ring.primes[0] as u128 * self.ring.primes[1] as u128;
        let (w0, w1) = (crate::wire::packed_words(n, b0), crate::wire::packed_words(n, b1));
        let base = c * (w0 + w1);
        // round(y q / 2^b) <= q for y < 2^b: q itself is 0
        let lift = |words: &[u32], b: u32| -> Vec<u64> {
            let q64 = q as u64;
            crate::wire::unpack_bits(words, n, b)
                .into_iter()
                .map(|y| {
                    let v = (((y as u128 * q) + (1u128 << (b - 1))) >> b) as u64;
                    if v >= q64 { v - q64 } else { v }
                })
                .collect()
        };
        let x1 = lift(&ct.data[base + w0..base + w0 + w1], b1);
        let m = lift(&ct.data[base..base + w0], b0);
        let h = self.secret.sk.s_sparse.iter().filter(|&&x| x != 0).count();
        if (h as u128 + 1) * q < 1u128 << 63 {
            self.sparse_shift_acc(m, &x1)
        } else if h > SPARSE_SHIFT_H {
            self.sparse_ntt(m, &x1)
        } else {
            self.sparse_shift(m, &x1)
        }
    }

    /// `sparse_shift` accumulated in i64 without reductions (exact while (h + 1) q0 < 2^63: h <= 127 at q0 < 2^56),
    /// one pass of plain adds per nonzero coefficient over each output chunk (the wrapped and the unwrapped part of
    /// the shift as two contiguous slices), reduced and centred once.
    fn sparse_shift_acc(&self, m: Vec<u64>, x1: &[u64]) -> Vec<i128> {
        let n = m.len();
        let q = (self.ring.primes[0] * self.ring.primes[1]) as i64;
        let nz: Vec<(usize, i8)> = self.secret.sk.s_sparse.iter().copied().enumerate().filter(|&(_, s)| s != 0).collect();
        let chunk = n.div_ceil(32).max(1);
        let mut out = vec![0i128; n];
        out.par_chunks_mut(chunk).enumerate().for_each(|(ci, oc)| {
            let (i0, len) = (ci * chunk, oc.len());
            let mut acc: Vec<i64> = m[i0..i0 + len].iter().map(|&x| x as i64).collect();
            for &(k, sk) in &nz {
                // output i takes x1[i - k] for i >= k, -x1[i + n - k] below k
                let split = k.clamp(i0, i0 + len) - i0;
                let (a, b) = acc.split_at_mut(split);
                if split > 0 {
                    acc_add(a, &x1[i0 + n - k..i0 + n - k + split], sk > 0);
                }
                if split < len {
                    acc_add(b, &x1[i0 + split - k..i0 + len - k], sk < 0);
                }
            }
            for (o, &v) in oc.iter_mut().zip(&acc) {
                let r = v.rem_euclid(q);
                *o = if r > q / 2 { (r - q) as i128 } else { r as i128 };
            }
        });
        out
    }

    /// c0 + c1 s mod q0 (q0 = the first two primes, `m` = c0 and `x1` = c1 lifted there) by signed negacyclic shifts
    /// of c1, one per nonzero coefficient of the sparse secret; centred.
    fn sparse_shift(&self, mut m: Vec<u64>, x1: &[u64]) -> Vec<i128> {
        let n = m.len();
        let q = self.ring.primes[0] * self.ring.primes[1];
        let nz: Vec<(usize, i8)> = self.secret.sk.s_sparse.iter().copied().enumerate().filter(|&(_, s)| s != 0).collect();
        // output rows in parallel chunks, every shift of c1 over a chunk's indices
        let chunk = n.div_ceil(16).max(1);
        m.par_chunks_mut(chunk).enumerate().for_each(|(ci, mc)| {
            let i0 = ci * chunk;
            for &(k, sk) in &nz {
                for (di, mi) in mc.iter_mut().enumerate() {
                    let i = i0 + di;
                    let (t, neg) = if i >= k { (x1[i - k], false) } else { (x1[i + n - k], true) };
                    *mi = if (sk > 0) != neg { let s = *mi + t; if s >= q { s - q } else { s } } else if *mi >= t { *mi - t } else { *mi + q - t };
                }
            }
        });
        m.into_iter().map(|x| if x > q / 2 { x as i128 - q as i128 } else { x as i128 }).collect()
    }

    /// `sparse_shift` by NTT products at q0's two primes and a CRT (a cost independent of the secret's weight).
    fn sparse_ntt(&self, m: Vec<u64>, x1: &[u64]) -> Vec<i128> {
        let (p0, p1) = (self.ring.primes[0], self.ring.primes[1]);
        let se = self.sparse_eval.get_or_init(|| {
            let sp: Vec<i64> = self.secret.sk.s_sparse.iter().map(|&x| x as i64).collect();
            [self.ring.eval_row(&sp, 0), self.ring.eval_row(&sp, 1)]
        });
        let r: Vec<Vec<u64>> = [0usize, 1]
            .par_iter()
            .map(|&id| {
                let p = self.ring.primes[id];
                let s = &se[id];
                let mut c: Vec<u32> = x1.iter().map(|&x| (x % p) as u32).collect();
                self.ring.ntt[id].fwd(&mut c);
                c.iter_mut().zip(s).for_each(|(x, &y)| *x = mm(*x, y, p) as u32);
                self.ring.ntt[id].inv(&mut c);
                c.iter().zip(&m).map(|(&x, &y)| (x as u64 + y % p) % p).collect()
            })
            .collect();
        let q = p0 * p1;
        let inv = pc_core::modmul::invmod(p0 % p1, p1);
        r[0].iter()
            .zip(&r[1])
            .map(|(&a, &b)| {
                let t = ((b + p1 - a % p1) % p1) as u128 * inv as u128 % p1 as u128;
                let x = (a as u128 + p0 as u128 * t) as u64;
                if x > q / 2 { x as i128 - q as i128 } else { x as i128 }
            })
            .collect()
    }

    // ── checks ────────────────────────────────────────────────────────────────────────────────────────────────

    /// Max |e| of the switch relation of one bundle key (`b` packed as in the bundle, `a` regenerated from the seed);
    /// of a wide-error key (`err_shift` > 0) max |e| / 2^shift.
    pub fn ksk_relation_max_err(&self, key: &KeyReq, seed: &KskSeed, packed: &[u32], bits: u32, row_words: usize) -> Result<i64> {
        self.ksk_relation_max_err_from(key, seed, packed, bits, row_words, None)
    }

    /// `ksk_relation_max_err` of a rotation key, `u`: as the entry key from that subring secret (`keygen_entry`).
    pub fn ksk_relation_max_err_from(&self, key: &KeyReq, seed: &KskSeed, packed: &[u32], bits: u32, row_words: usize, u: Option<&[i8]>) -> Result<i64> {
        let n = self.chain.n;
        let ids = key.shape.row_ids();
        let rows = ids.len();
        let s_all: Vec<Option<Vec<u32>>> = self.s_eval.iter().cloned().map(Some).collect();
        let (s_new, s_old, sq): (Vec<Option<Vec<u32>>>, Vec<Vec<u32>>, bool) = match key.role {
            Role::Relin | Role::RelinLevel { .. } => (s_all, self.s_eval.clone(), true),
            Role::Rot { .. } | Role::Conj | Role::Auto { .. } => {
                let g = key.role.galois(n).ok_or_else(|| Error::Spec("automorphism key without a Galois element".into()))?;
                let s_old = match u {
                    Some(u) => self.dense_rows(&self.lifted_secret(u)?),
                    None => self.s_eval.clone(),
                };
                (Self::gathered(&self.s_eval, galois::galois_inverse(g, n)?, &ids, n)?, s_old, false)
            }
            Role::EncDenseToSparse => (self.dense_rows(&self.secret.sk.s_sparse).into_iter().map(Some).collect(), self.s_eval.clone(), false),
            Role::EncSparseToDense => (s_all, self.dense_rows(&self.secret.sk.s_sparse), false),
            Role::SparseRot { galois, .. } => (Self::gathered(&self.s_eval, galois::galois_inverse(galois, n)?, &ids, n)?, self.dense_rows(&self.secret.sk.s_sparse), false),
            Role::SpruAtob => {
                let b = self.spru_block.as_ref().ok_or_else(|| Error::Spec("no SPRU block key in this client".into()))?;
                (self.rows_of(b, &ids), self.s_eval.clone(), false)
            }
        };
        let nq = self.ring.nq;
        let lvl = match key.role {
            Role::RelinLevel { top } => Some(self.level_tables(top)?),
            _ => None,
        };
        let shift = self.err_shift(key);
        let erows: Vec<Vec<u32>> = (0..key.shape.ndig * rows)
            .into_par_iter()
            .map(|r| {
                let (d, id) = (r / rows, ids[r % rows]);
                let p = self.ring.primes[id];
                let mut b = vec![0u32; n];
                wire::unpack_row(&packed[r * row_words..(r + 1) * row_words], bits, &mut b);
                let mut a = vec![0u32; n];
                kska_expand_row(seed, d as u32, p as u32, &mut a);
                let sn = s_new[id].as_ref().expect("row");
                let (inq, gm) = match &lvl {
                    Some((dof, g)) => (id < nq && dof[id] == d as i32, g[id]),
                    None => (id < nq && self.ring.digit_of(id) == Some(d), if id < nq { self.ring.gadget(key.shape.kp)[id] } else { 0 }),
                };
                let mut e: Vec<u32> = (0..n)
                    .map(|i| {
                        let mut v = b[i] as u64 + mm(a[i], sn[i], p);
                        if inq {
                            let so = s_old[id][i];
                            let x = if sq { mm(so, so, p) as u32 } else { so };
                            v += p - mm(gm, x, p);
                        }
                        (v % p) as u32
                    })
                    .collect();
                self.ring.ntt[id].inv(&mut e);
                e
            })
            .collect();
        // a wide-error key (one digit): |e| / 2^shift from the CRT of its rows
        let mx = if shift > 0 {
            let pr: Vec<u64> = ids.iter().map(|&id| self.ring.primes[id]).collect();
            let rs: Vec<Vec<u64>> = erows.iter().map(|r| r.iter().map(|&x| x as u64).collect()).collect();
            wide_err_max(&pr, &rs, shift).ceil() as i64
        } else {
            erows
                .par_iter()
                .enumerate()
                .map(|(r, e)| {
                    let p = self.ring.primes[ids[r % rows]];
                    e.iter().map(|&x| if x as u64 > p / 2 { p - x as u64 } else { x as u64 } as i64).max().unwrap_or(0)
                })
                .max()
                .unwrap_or(0)
        };
        Ok(mx)
    }
}

/// The SPRU block-binary key: block b holds its single 1 at b B + pos[b], pos[0] = 0 (s'_0 = 1), B = N / h.
pub fn spru_block_key(prng: &mut Prng, n: usize, h: usize) -> Vec<i8> {
    let b = n / h;
    let mut s = vec![0i8; n];
    for i in 0..h {
        let p = if i == 0 { 0 } else { prng.uniform_below(b as u64) as usize };
        s[i * b + p] = 1;
    }
    s
}

/// The slot vector S_u of SPRU bootstrapping-key ciphertext u: slot k h n + b n + a = s'_(b B + u B/(2n) + k).
pub fn spru_key_slots(block: &[i8], h: usize, n_comp: usize, ring_n: usize, u: usize) -> Vec<Complex> {
    let b_sz = ring_n / h;
    let sub = b_sz / (2 * n_comp);
    let mut v = vec![Complex::default(); ring_n / 2];
    for k in 0..sub {
        for b in 0..h {
            for a in 0..n_comp {
                v[k * h * n_comp + b * n_comp + a] = Complex::new(block[b * b_sz + u * sub + k] as f64, 0.0);
            }
        }
    }
    v
}

/// Slots from 4 coefficient rows: exact centered CRT over q0..q3 (u128), then the FFT decode (a value above
/// q0 q1 / 2 at its scale needs the 4 rows).
fn decode4(enc: &Encoder, q: &[u64], rows: &[Vec<u64>], slots: usize, payload: Payload, scale: f64, n: usize) -> Vec<Complex> {
    let gap = n / (2 * slots);
    let c = crt_centred(q, rows, (0..slots).flat_map(|i| [gap * i, gap * i + n / 2]));
    let mut v: Vec<Complex> = c.chunks(2).map(|x| Complex::new(x[0] as f64 / scale, x[1] as f64 / scale)).collect();
    enc.fft_special(&mut v);
    if payload == Payload::Real {
        v.iter_mut().for_each(|x| x.im = 0.0);
    }
    v
}

/// Exact centred CRT over the rows of primes `q` (u128: up to 4 rows) of the coefficients `idx`, in that order.
fn crt_centred(q: &[u64], rows: &[Vec<u64>], idx: impl Iterator<Item = usize>) -> Vec<i128> {
    let big: u128 = q.iter().fold(1u128, |a, &x| a * x as u128);
    let hats: Vec<(u128, u64)> = q
        .iter()
        .map(|&qi| {
            let hat = big / qi as u128;
            (hat, invmod((hat % qi as u128) as u64, qi))
        })
        .collect();
    idx.map(|j| {
        let mut x: u128 = 0;
        for (i, &(hat, hinv)) in hats.iter().enumerate() {
            let t = mulmod(rows[i][j] % q[i], hinv, q[i]) as u128;
            x = (x + t * hat) % big;
        }
        if x > big / 2 {
            -((big - x) as i128)
        } else {
            x as i128
        }
    })
    .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::KeyShape;

    fn client(seed: u32) -> Client {
        client_on("n32", seed)
    }

    fn client_on(chain: &str, seed: u32) -> Client {
        let mut g = Prng::from_seed([seed, 1, 2, 3, 4, 5, 6, 7], 0);
        let sec = ClientSecret::generate(&mut g, 1 << 16).unwrap();
        Client::new(chain, sec).unwrap()
    }

    /// sigma_{g^-1}(s) gathered in eval form == the coefficient-form automorphism transformed.
    #[test]
    fn gather_is_the_automorphism() {
        let c = client(1);
        let n = c.chain.n;
        let g = galois::rotation_galois(5, n).unwrap();
        let gi = galois::galois_inverse(g, n).unwrap();
        let s: Vec<i64> = c.secret.sk.s.iter().map(|&x| x as i64).collect();
        let coeff = galois::apply_coeff_signed(&s, gi).unwrap();
        let want = c.ring.eval_row(&coeff, 7);
        let got = Client::gathered(&c.s_eval, gi, &[7], n).unwrap();
        assert_eq!(got[7].as_ref().unwrap(), &want);
    }

    /// Every role's key satisfies its switch relation (max |e| within 14 sigma), and the bundle round-trips: on n32 and
    /// on the lean n32a4, whose bottom-shape keys (the sparse secrets') switch over P' only.
    #[test]
    fn keygen_relations_and_bundle() {
        for name in ["n32", "n32a4"] {
            keygen_relations_and_bundle_on(name);
        }
    }

    /// Level relinearization keys (n32a4: tops 26, 40 = 2, 3 digits over P' = P x one idle Q prime): the relation
    /// holds with the level's digits and gadget (small |e|), and a wrong shape is refused.
    #[test]
    fn level_relin_keys() {
        let name = "n32a4";
        let mut c = client_on(name, 3);
        let chain = c.chain.clone();
        let keys: Vec<KeyReq> = [26usize, 40]
            .iter()
            .map(|&top| {
                let (dg, _, q_top) = chain.level_relin_layout(top, crate::spec::LEVEL_RELIN_CAP).unwrap();
                KeyReq { role: Role::RelinLevel { top }, shape: KeyShape { q_top, ndig: dg.len(), nq: chain.q.len(), kp: chain.p.len() } }
            })
            .collect();
        let spec = KeySpec { chain: name.into(), params_hash: c.params_hash.clone(), contract: "test".into(), keys, spru: None, pcmm_t: vec![], ccmm: false, public_key: false };
        spec.check(&chain).unwrap();
        let mut bad = spec.clone();
        bad.keys[0].shape = KeyShape::full(&chain);
        assert!(bad.check(&chain).is_err());
        let dir = std::env::temp_dir().join(format!("pc_client_level_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("b.pckb");
        let f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let st = c.keygen(&spec, f, &mut Prng::from_seed([7; 8], 0), 8).unwrap();
        assert_eq!(st.keys, 2);
        let mut r = wire::BundleReader::open(&path).unwrap();
        let (bits, rw) = (r.header.bits, r.header.row_words);
        for i in 0..r.header.entries.len() {
            if let Entry::Ksk { key, seed, .. } = r.header.entries[i].clone() {
                let v = r.read(i).unwrap();
                let mx = c.ksk_relation_max_err(&key, &KskSeed(seed), &v, bits, rw).unwrap();
                assert!(mx > 0 && mx <= 45, "{:?}: max |e| {mx}", key.role);
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    fn keygen_relations_and_bundle_on(name: &str) {
        let mut c = client_on(name, 2);
        let chain = c.chain.clone();
        let full = KeyShape::full(&chain);
        let keys = vec![
            KeyReq { role: Role::Relin, shape: full },
            KeyReq { role: Role::rot(1, chain.n).unwrap(), shape: full },
            KeyReq { role: Role::rot(-3, chain.n).unwrap(), shape: KeyShape::banded(&chain, 21).unwrap() },
            KeyReq { role: Role::Conj, shape: full },
            KeyReq { role: Role::EncDenseToSparse, shape: KeyShape::bottom(&chain).unwrap() },
            KeyReq { role: Role::EncSparseToDense, shape: full },
            KeyReq { role: Role::SpruAtob, shape: KeyShape::bottom(&chain).unwrap() },
            KeyReq { role: Role::Auto { galois: 2 * chain.n as u64 - 5 }, shape: full },
            KeyReq { role: Role::SparseRot { step: 2048, galois: galois::rotation_galois(2048, chain.n).unwrap() }, shape: full },
        ];
        let mut keys = keys;
        if chain.p_sparse < chain.p.len() {
            // a lean chain's StC-first input stages: a rotation key over P' at the single primes
            keys.push(KeyReq { role: Role::rot(1, chain.n).unwrap(), shape: KeyShape::stc_ps(&chain, chain.level_unit + 2).unwrap() });
            // and over a shorter prefix of P (6 special primes still exceed the digit by 16 bits; 5 do not)
            keys.push(KeyReq { role: Role::rot(2, chain.n).unwrap(), shape: KeyShape::stc_ps_kp(&chain, chain.level_unit + 2, 6).unwrap() });
            assert!(KeyShape::stc_ps_kp(&chain, chain.level_unit + 2, 5).is_err());
        }
        let nkeys = keys.len();
        let spec = KeySpec {
            chain: name.into(),
            params_hash: c.params_hash.clone(),
            contract: "test".into(),
            keys,
            spru: Some(crate::spec::SpruReq { h: 64, n: 2, cs_level: 0, cs_nf: c.fresh_meta(0, 1).unwrap().nf }),
            pcmm_t: vec![],
            ccmm: false,
            public_key: true,
        };
        if chain.p_sparse < chain.p.len() {
            // a key to a sparse secret over the whole of P is refused
            let mut wide = spec.clone();
            wide.keys[4].shape = KeyShape::banded(&chain, 1).unwrap();
            assert!(wide.check(&chain).is_err());
            // P' above the bottom only for rotation keys
            let mut ps_relin = spec.clone();
            ps_relin.keys[0].shape = KeyShape::stc_ps(&chain, chain.level_unit + 2).unwrap();
            assert!(ps_relin.check(&chain).is_err());
        }
        let dir = std::env::temp_dir().join(format!("pc_client_test_{name}_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("b.pckb");
        let f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let mut g = Prng::from_seed([9; 8], 0);
        let st = c.keygen(&spec, f, &mut g, 8).unwrap();
        assert_eq!(st.keys, nkeys);
        let mut r = wire::BundleReader::open(&path).unwrap();
        assert_eq!(r.bytes(), st.bytes);
        let (bits, rw) = (r.header.bits, r.header.row_words);
        assert_eq!(bits, 28);
        for i in 0..r.header.entries.len() {
            let e = r.header.entries[i].clone();
            let v = r.read(i).unwrap();
            match e {
                Entry::Ksk { key, seed, .. } => {
                    let mx = c.ksk_relation_max_err(&key, &KskSeed(seed), &v, bits, rw).unwrap();
                    assert!(mx > 0 && mx <= 45, "{:?}: max |e| {mx}", key.role);
                }
                Entry::SpruCs { k, rows, level, nf, .. } => {
                    let w = CtWire { header: CtHeader { params_hash: c.params_hash.clone(), n: chain.n, k, rows, meta: WireMeta { level, deg: 1, nf, slots: (chain.n / 2) as u32, tag: serde_json::Value::Null }, bits: None, seeded: false, regen: false, bits1: None, sparse: false, drop: None, coeff0: false, coeff1: false, sub1: None }, data: v };
                    let d = c.decrypt(&w, Payload::Real).unwrap();
                    let block = c.spru_block.as_ref().unwrap();
                    for (u, du) in d.iter().enumerate() {
                        let want = spru_key_slots(block, 64, 2, chain.n, u);
                        let err = du.iter().zip(&want).map(|(a, b)| (a.re - b.re).abs()).fold(0.0, f64::max);
                        assert!(err < 1e-9, "cs {u}: {err}");
                    }
                }
                Entry::PublicKey { rows, .. } => {
                    // pk0 + pk1 s = e: small after the inverse transform
                    let n = chain.n;
                    for r in [0usize, rows - 1] {
                        let p = c.ring.primes[r];
                        let mut x: Vec<u32> = (0..n).map(|i| ((v[r * n + i] as u64 + mm(v[(rows + r) * n + i], c.s_eval[r][i], p)) % p) as u32).collect();
                        c.ring.ntt[r].inv(&mut x);
                        let mx = x.iter().map(|&y| if y as u64 > p / 2 { p - y as u64 } else { y as u64 }).max().unwrap();
                        assert!(mx <= 45, "pk row {r}: {mx}");
                    }
                }
                _ => {}
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// encrypt -> decrypt, 4-row and 2-row decodes, complex payload.
    #[test]
    fn encrypt_decrypt() {
        let c = client(3);
        let mut g = Prng::from_seed([4; 8], 0);
        for level in [0u32, 20, 50] {
            let meta = c.fresh_meta(level, 1).unwrap();
            let v: Vec<Complex> = (0..c.chain.n / 2).map(|i| Complex::new(((i * 37) % 101) as f64 / 50.0 - 1.0, ((i * 11) % 7) as f64 / 7.0)).collect();
            let ct = c.encrypt(&[v.clone()], &meta, Payload::Complex, &mut g).unwrap();
            let back = CtWire::from_bytes(&ct.to_bytes().unwrap()).unwrap();
            let d = c.decrypt(&back, Payload::Complex).unwrap();
            let err = d[0].iter().zip(&v).map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs())).fold(0.0, f64::max);
            assert!(err < 2f64.powi(-36), "level {level}: {err:e}");
        }
    }

    /// Frames whose header no writer produces (a seeded frame claiming compression without `drop`, compressed words of
    /// 0 or more than 64 bits, `bits1` / `sub1` without `bits`, `regen` without `seeded`) are refused on read, not
    /// left to panic the server's `expand_seeded` or the client's decode.
    #[test]
    fn malformed_frames_refused() {
        let c = client(3);
        let mut g = Prng::from_seed([4; 8], 0);
        let meta = c.fresh_meta(50, 1).unwrap();
        let v = vec![Complex::new(0.5, 0.0); 8];
        let seeded = c.encrypt_as(&[v.clone()], &meta, Payload::Complex, &mut g, true, false).unwrap();
        let plain = c.encrypt(&[v], &meta, Payload::Complex, &mut g).unwrap();
        let reframe = |w: &CtWire, f: &dyn Fn(&mut CtHeader)| -> Vec<u8> {
            let mut header = w.header.clone();
            f(&mut header);
            let data: Vec<u32> = (0..CtWire::words(&header) as u32).map(|i| i.wrapping_mul(2654435761) % 95027201).collect();
            let mut b = Vec::new();
            b.extend_from_slice(crate::wire::CT_MAGIC);
            b.extend_from_slice(&crate::wire::VERSION.to_le_bytes());
            let h = serde_json::to_vec(&header).unwrap();
            b.extend_from_slice(&(h.len() as u64).to_le_bytes());
            b.extend_from_slice(&h);
            data.iter().for_each(|x| b.extend_from_slice(&x.to_le_bytes()));
            b.extend_from_slice(&crate::wire::sum64(&data).to_le_bytes());
            b
        };
        let bad: Vec<(&str, Vec<u8>)> = vec![
            ("seeded + bits, no drop", reframe(&seeded, &|h| h.bits = Some(16))),
            ("bits 0", reframe(&plain, &|h| h.bits = Some(0))),
            ("bits 65", reframe(&plain, &|h| h.bits = Some(65))),
            ("bits1 0", reframe(&plain, &|h| (h.bits, h.bits1) = (Some(16), Some(0)))),
            ("bits1 without bits", reframe(&plain, &|h| h.bits1 = Some(16))),
            ("sub1 without bits", reframe(&plain, &|h| h.sub1 = Some(8))),
            ("regen without seeded", reframe(&plain, &|h| h.regen = true)),
            ("n not a power of two", reframe(&plain, &|h| h.n = 3 << 14)),
        ];
        let wrong: Vec<String> = bad
            .iter()
            .filter_map(|(what, b)| match std::panic::catch_unwind(|| CtWire::from_bytes(b).and_then(|w| w.expand_seeded(&c.chain.q)).and_then(|w| c.decrypt(&w, Payload::Complex))) {
                Ok(Err(_)) => None,
                Ok(Ok(_)) => Some(format!("{what}: accepted")),
                Err(_) => Some(format!("{what}: panicked")),
            })
            .collect();
        assert!(wrong.is_empty(), "{wrong:?}");
    }

    /// Short-c0 frames from either form of the precomputed part: the plain frame's values up to the dropped bits'
    /// rounding, at the short size.
    #[test]
    fn short_frame() {
        let c = client(3);
        let mut g = Prng::from_seed([5; 8], 0);
        let n = c.chain.n;
        for level in [50u32, 52] {
            let meta = c.fresh_meta(level, 1).unwrap();
            let rows = c.top_of(level).unwrap() + 1;
            let v: Vec<Complex> = (0..n / 2).map(|i| Complex::new(((i * 37) % 101) as f64 / 50.0 - 1.0, ((i * 11) % 7) as f64 / 7.0)).collect();
            for (coeff, drop) in [(true, 6u32), (false, 12)] {
                let pre = c.precompute_as(level, &mut g, false, coeff).unwrap();
                let ct = c.encrypt_pre(&v, &meta, Payload::Complex, pre, Some(drop)).unwrap();
                let bits = crate::wire::dropped_bits(&c.chain.q[..rows], drop).unwrap();
                assert_eq!(ct.data.len(), crate::wire::packed_words(n, bits) + 8 * rows);
                let back = CtWire::from_bytes(&ct.to_bytes().unwrap()).unwrap();
                let d = c.decrypt(&back, Payload::Complex).unwrap();
                let err = d[0].iter().zip(&v).map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs())).fold(0.0, f64::max);
                // the rounding (below 2^(drop - 1) per coefficient) through the decode's n-term sum, over the scale
                let bound = 2f64.powi(-36) + 2f64.powi(drop as i32 - 1) * (n as f64).sqrt() * 6.0 / meta.nf;
                assert!(err < bound, "level {level}, {drop} dropped: {err:e} (bound {bound:e})");
            }
            // a coefficient-form part into a plain frame
            let pre = c.precompute_as(level, &mut g, false, true).unwrap();
            let d = c.decrypt(&c.encrypt_pre(&v, &meta, Payload::Complex, pre, None).unwrap(), Payload::Complex).unwrap();
            let err = d[0].iter().zip(&v).map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs())).fold(0.0, f64::max);
            assert!(err < 2f64.powi(-36), "level {level}: {err:e}");
        }
    }

    /// A subring client's frames lifted to the ring: the slots repeated (the coefficients spread) under the lifted
    /// secret, at 1/8 the size; an entry key holds its relation from the subring secret, not from the client's own.
    #[test]
    fn subring_frames_and_entry_keys() {
        let mut g = Prng::from_seed([6; 8], 0);
        let ns = 1usize << 13;
        let usec = ClientSecret::generate(&mut g, ns).unwrap();
        let u = usec.sk.s.clone();
        let mut up = Client::sub("n32", ns, usec).unwrap();
        let mut c = client(3);
        let n = c.chain.n;
        let k = n / ns;
        assert_eq!(up.params_hash, c.params_hash);
        let lift = Client::new("n32", ClientSecret { sk: pc_core::keys::SecretKey { s: c.lifted_secret(&u).unwrap(), s_sparse: c.secret.sk.s_sparse.clone() }, pack: None }).unwrap();
        for (level, drop) in [(50u32, 12u32), (52, 8)] {
            let meta = up.fresh_meta(level, 1).unwrap();
            let rows = up.top_of(level).unwrap() + 1;
            let bound = 2f64.powi(-36) + 2f64.powi(drop as i32 - 1) * (n as f64).sqrt() * 6.0 / meta.nf;
            let v: Vec<Complex> = (0..ns / 2).map(|i| Complex::new(((i * 37) % 101) as f64 / 50.0 - 1.0, ((i * 11) % 7) as f64 / 7.0)).collect();
            let pre = up.precompute_as(level, &mut g, false, true).unwrap();
            let ct = up.encrypt_pre(&v, &meta, Payload::Complex, pre, Some(drop)).unwrap();
            let bits = crate::wire::dropped_bits(&c.chain.q[..rows], drop).unwrap();
            assert_eq!(ct.data.len(), crate::wire::packed_words(ns, bits) + 8 * rows);
            let back = CtWire::from_bytes(&ct.to_bytes().unwrap()).unwrap();
            let d = up.decrypt(&back, Payload::Complex).unwrap();
            let err = d[0].iter().zip(&v).map(|(a, b)| (a.re - b.re).abs().max((a.im - b.im).abs())).fold(0.0, f64::max);
            assert!(err < bound, "level {level}: {err:e} (bound {bound:e})");
            let big = back.expand_seeded(&c.chain.q).unwrap().lifted(n).unwrap();
            assert_eq!((big.header.n, big.header.meta.slots as usize), (n, n / 2));
            let d = lift.decrypt(&big, Payload::Complex).unwrap();
            let err = d[0].iter().enumerate().map(|(j, a)| (a.re - v[j % (ns / 2)].re).abs().max((a.im - v[j % (ns / 2)].im).abs())).fold(0.0, f64::max);
            assert!(err < bound, "level {level}, lifted: {err:e} (bound {bound:e})");
            assert!(c.decrypt(&big, Payload::Complex).unwrap()[0].iter().any(|a| a.re.abs() > 1e3), "the client's own secret must not open it");
            // a plaintext given by its coefficients: coefficient i at i N / n
            let co: Vec<f64> = (0..ns).map(|i| if i % 97 == 3 { 1.0 - (i % 5) as f64 / 8.0 } else { 0.0 }).collect();
            let pre = up.precompute_as(level, &mut g, false, false).unwrap();
            let ct = up.encrypt_pre_coeffs(&co, &meta, pre, Some(drop)).unwrap();
            let big = ct.expand_seeded(&c.chain.q).unwrap().lifted(n).unwrap();
            let d = lift.decrypt_coeffs(&big).unwrap();
            let err = d[0].iter().enumerate().map(|(i, &x)| (x - if i % k == 0 { co[i / k] } else { 0.0 }).abs()).fold(0.0, f64::max);
            assert!(err < 2f64.powi(drop as i32 + 3) / meta.nf, "level {level}, coefficients: {err:e}");
            // a full frame is refused
            let pre = up.precompute_as(level, &mut g, false, true).unwrap();
            assert!(up.encrypt_pre(&v, &meta, Payload::Complex, pre, None).is_err());
        }
        assert!(up.encrypt(&[vec![Complex::new(1.0, 0.0)]], &up.fresh_meta(50, 1).unwrap(), Payload::Complex, &mut g).is_err());
        let chain = c.chain.clone();
        let keys = vec![
            KeyReq { role: Role::rot(1, n).unwrap(), shape: KeyShape::full(&chain) },
            KeyReq { role: Role::rot(7, n).unwrap(), shape: KeyShape::full(&chain) },
            KeyReq { role: Role::rot(-3, n).unwrap(), shape: KeyShape::banded(&chain, 3).unwrap() },
        ];
        let spec = KeySpec { chain: "n32".into(), params_hash: c.params_hash.clone(), contract: "test".into(), keys, spru: None, pcmm_t: vec![], ccmm: false, public_key: false };
        let dir = std::env::temp_dir().join(format!("pc_client_test_entry_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("b.pckb");
        let f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
        let entry = [7i64, n as i64 / 2 - 3];
        assert_eq!(c.keygen_entry(&spec, f, &mut g, 8, &entry, &u).unwrap().keys, 3);
        let mut r = wire::BundleReader::open(&path).unwrap();
        let (bits, rw) = (r.header.bits, r.header.row_words);
        for i in 0..r.header.entries.len() {
            let Entry::Ksk { key, seed, .. } = r.header.entries[i].clone() else { continue };
            let v = r.read(i).unwrap();
            let is_entry = c.is_entry(&key.role, &entry);
            let own = c.ksk_relation_max_err(&key, &KskSeed(seed), &v, bits, rw).unwrap();
            let from = c.ksk_relation_max_err_from(&key, &KskSeed(seed), &v, bits, rw, Some(&u)).unwrap();
            let (good, bad) = if is_entry { (from, own) } else { (own, from) };
            assert!(good > 0 && good <= 45 && bad > 1 << 20, "{:?}: max |e| {good} / {bad}", key.role);
        }
        std::fs::remove_dir_all(&dir).ok();
        assert!(up.keygen(&spec, std::io::sink(), &mut g, 2).is_err());
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// Phase times of one full key (cargo test --release -- --ignored --nocapture keygen_phases).
    #[test]
    #[ignore]
    fn keygen_phases() {
        let mut g = Prng::from_seed([1; 8], 0);
        let c = Client::new("n32", ClientSecret::generate(&mut g, 1 << 16).unwrap()).unwrap();
        let n = c.chain.n;
        let p = c.ring.primes[5];
        let t = Instant::now();
        let mut a = vec![0u32; n];
        for _ in 0..100 {
            kska_expand_row(&KskSeed([3; 8]), 0, p as u32, &mut a);
        }
        println!("kska row {:.3} ms", t.elapsed().as_secs_f64() * 10.0);
        let t = Instant::now();
        for _ in 0..100 {
            c.ring.ntt[5].fwd(&mut a);
        }
        println!("ntt row {:.3} ms", t.elapsed().as_secs_f64() * 10.0);
        let t = Instant::now();
        let e = c.gauss.sample_vec(&mut g, n);
        println!("gauss row {:.3} ms", t.elapsed().as_secs_f64() * 1e3);
        let s = &c.s_eval[5];
        let t = Instant::now();
        let mut acc = 0u64;
        for _ in 0..100 {
            for i in 0..n {
                acc = acc.wrapping_add(mm(a[i], s[i], p) + e[i].rem_euclid(p as i64) as u64);
            }
        }
        println!("mulmod row {:.3} ms ({acc})", t.elapsed().as_secs_f64() * 10.0);
        let full = KeyShape::full(&c.chain);
        let s_all: Vec<Option<Vec<u32>>> = c.s_eval.iter().cloned().map(Some).collect();
        let t = Instant::now();
        let rw = wire::packed_row_words(n, 28);
        let v = c.ksk_packed(&full, &s_all, &c.s_eval, false, &KskSeed([4; 8]), [5; 8], 28, rw);
        println!("full key {:.3} s ({} words)", t.elapsed().as_secs_f64(), v.len());
    }
}

/// `acc[i] -= src[i]` (`neg`) or `+=`, as i64: AVX2 when the CPU has it (the loop vectorized 4 wide), else plain.
fn acc_add(acc: &mut [i64], src: &[u64], neg: bool) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 is present (checked at run time)
            unsafe { acc_add_avx2(acc, src, neg) };
            return;
        }
    }
    acc_add_plain(acc, src, neg);
}

#[inline(always)]
fn acc_add_plain(acc: &mut [i64], src: &[u64], neg: bool) {
    if neg {
        acc.iter_mut().zip(src).for_each(|(o, &x)| *o = o.wrapping_sub(x as i64));
    } else {
        acc.iter_mut().zip(src).for_each(|(o, &x)| *o = o.wrapping_add(x as i64));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn acc_add_avx2(acc: &mut [i64], src: &[u64], neg: bool) {
    acc_add_plain(acc, src, neg)
}

#[cfg(test)]
mod sparse_decrypt_tests {
    use super::*;

    /// Per-stage client cost of one compressed sparse frame (12 / 18 bits): `cargo test --release -p pc-client
    /// sparse_frame_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn sparse_frame_cost() {
        let mut g = Prng::from_seed([9; 8], 0);
        let n = 1usize << 16;
        for h in [32usize, 72] {
            let c = Client::new("n32", ClientSecret::generate_h(&mut g, n, h).unwrap()).unwrap();
            let q = c.ring.primes[0] * c.ring.primes[1];
            let m: Vec<u64> = (0..n).map(|_| g.uniform_below(q)).collect();
            let x1: Vec<u64> = (0..n).map(|_| g.uniform_below(q)).collect();
            let words: Vec<u32> = (0..crate::wire::packed_words(n, 18)).map(|_| g.uniform_below(1 << 32) as u32).collect();
            let reps = 20;
            let time = |name: &str, f: &mut dyn FnMut()| {
                f();
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    f();
                }
                println!("h {h} {name}: {:.3} ms", t.elapsed().as_secs_f64() * 1e3 / reps as f64);
            };
            time("unpack_bits 18", &mut || {
                std::hint::black_box(crate::wire::unpack_bits(&words, n, 18));
            });
            time("shift", &mut || {
                std::hint::black_box(c.sparse_shift(m.clone(), &x1));
            });
            time("shift_acc", &mut || {
                std::hint::black_box(c.sparse_shift_acc(m.clone(), &x1));
            });
            time("ntt", &mut || {
                std::hint::black_box(c.sparse_ntt(m.clone(), &x1));
            });
            let w0 = crate::wire::packed_words(n, 12);
            let frame = CtWire {
                header: CtHeader { params_hash: c.params_hash.clone(), n, k: 1, rows: 2, meta: WireMeta { level: 52, deg: 1, nf: 2f64.powi(50), slots: (n / 2) as u32, tag: serde_json::Value::Null }, bits: Some(12), seeded: false, regen: false, bits1: Some(18), sparse: true, drop: None, coeff0: false, coeff1: false, sub1: None },
                data: words[..w0].iter().chain(&words).copied().collect(),
            };
            time("decrypt (whole frame)", &mut || {
                std::hint::black_box(c.decrypt(&frame, Payload::Complex).unwrap());
            });
            let cc: Vec<i128> = c.sparse_ntt(m.clone(), &x1);
            time("decode", &mut || {
                std::hint::black_box(c.enc.decode_centered(&cc, n / 2, Payload::Complex, 2f64.powi(40)).unwrap());
            });
        }
    }

    #[test]
    fn shift_and_ntt_agree() {
        let mut g = Prng::from_seed([7; 8], 0);
        for h in [32usize, 72, 256] {
            let c = Client::new("n32", ClientSecret::generate_h(&mut g, 1 << 16, h).unwrap()).unwrap();
            let q = c.ring.primes[0] * c.ring.primes[1];
            let m: Vec<u64> = (0..1 << 16).map(|_| g.uniform_below(q)).collect();
            let x1: Vec<u64> = (0..1 << 16).map(|_| g.uniform_below(q)).collect();
            assert_eq!(c.sparse_shift(m.clone(), &x1), c.sparse_ntt(m.clone(), &x1), "h {h}");
            if h < 128 {
                assert_eq!(c.sparse_shift_acc(m.clone(), &x1), c.sparse_ntt(m, &x1), "acc h {h}");
            }
        }
    }
}
