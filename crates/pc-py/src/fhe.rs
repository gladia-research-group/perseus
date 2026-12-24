//! The eager `Fhe`: the method names `perseus.impl.ops.FheOps` / `rt.Rt` / the GPT-2 example call on
//! `inf`, `inf.fhe` and `core` (perseus `_core.Inference` + `CKKSContext` + module functions), each op = the pc-shadow
//! Recipe executed by pc-gpu on pool ciphertexts. `Fhe` is both the `inf` and the `fhe` of the impl layer
//! (`fhe.fhe is fhe`); the module-level data-plane functions (`_pc.encode_token_input(inf, x)`, ...) forward to it.
//!
//! Every op allocates its output from the session's bounded `CtPool` (full = an error naming `Session(pool=...)`);
//! a `Ct` returns its slot when Python drops it (stream order is the fence).
//!
//! Bootstraps: the eager session has no bootstrap routes (planned runs refresh in the replay); the bootstrap family
//! raises NotImplementedError unless the session was built with `debug_refresh=True` (tests): then a refresh
//! decrypts and re-encrypts at the landing the Shadow gives for the route (`refresh_via_decrypt`).
use crate::meta::{PyCtMeta, PyRoute};
use crate::session::{gerr, nogil, Dev, Named, State, W};
use crate::tag::PyTag;
use pc_core::encode::{Complex, Payload};
use pc_gpu::encode_dev::{EncoderKind, Payload2, PtForm};
use pc_gpu::pt_store::{PtKey, StageItem, StageValues};
use pc_gpu::rotate::{self, KsCfg, RotKeys};
use pc_gpu::{Ct, PoolCt};
use pc_shadow::{CtMeta, PtMeta, Route};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyKeyError, PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::collections::BTreeSet;
use std::rc::Rc;

type Slot = PoolCt<'static, 'static, W>;

fn rt_err(msg: impl Into<String>) -> PyErr {
    PyRuntimeError::new_err(msg.into())
}

fn cuda(e: pc_cuda::Error) -> PyErr {
    gerr(e.into())
}

/// A device ciphertext of the session (opaque). Field order = drop order: the pool slot before the session.
#[pyclass(name = "Ct", module = "perseus._pc", unsendable, dict)]
pub struct PyCt {
    slot: Slot,
    dev: Rc<Dev>,
}

impl PyCt {
    /// The ciphertext an op reads (a low slot is refused: `check_full`).
    fn ct(&self) -> PyResult<&Ct<'static, W>> {
        self.check_full()?;
        Ok(&self.slot)
    }
    /// The ciphertext, low slots included (the ops that read only its live rows through its own layout).
    fn ct_low(&self) -> &Ct<'static, W> {
        &self.slot
    }
    pub(crate) fn ct_ref(&self) -> &Ct<'static, W> {
        &self.slot
    }
    /// Write access, low slots included (`import_ct` fills them).
    pub(crate) fn ct_mut_ref(&mut self) -> PyResult<&mut Ct<'static, W>> {
        self.slot.get_mut().ok_or_else(|| rt_err("Ct: shared slot (internal)"))
    }
    /// A pool ciphertext of the session with metadata `meta` (contents unspecified).
    pub(crate) fn acquire(dev: &Rc<Dev>, meta: CtMeta) -> PyResult<PyCt> {
        dev.check_frozen()?;
        let slot = dev.pool().acquire(1, meta).map_err(gerr)?;
        Ok(PyCt { slot, dev: dev.clone() })
    }
    fn ct_mut(&mut self) -> PyResult<&mut Ct<'static, W>> {
        self.check_full()?;
        self.slot.get_mut().ok_or_else(|| rt_err("Ct: shared slot (internal)"))
    }
    fn meta(&self) -> CtMeta {
        self.slot.meta
    }
    /// Refuses a low-slot ciphertext: it is only an input of `mult_sum` and `export_ct` (its slot holds only its own
    /// rows, and the other ops write or read rows past them).
    pub(crate) fn check_full(&self) -> PyResult<()> {
        if self.slot.is_low() {
            return Err(PyValueError::new_err("a low-slot ciphertext (import_ct(low=True)) is only an input of mult_sum and export_ct"));
        }
        Ok(())
    }
    /// A low slot (`size={"lowPool", "lowRows"}`) for a ciphertext with metadata `meta` and top limb `top`.
    pub(crate) fn acquire_low(dev: &Rc<Dev>, meta: CtMeta, top: usize, seeded: bool) -> PyResult<PyCt> {
        dev.check_frozen()?;
        let slot = dev.pool().acquire_low(meta, top, seeded).map_err(gerr)?;
        Ok(PyCt { slot, dev: dev.clone() })
    }
}

#[pymethods]
impl PyCt {
    /// Levels consumed (primes dropped; the Shadow's convention).
    #[getter]
    fn level(&self) -> u32 {
        self.meta().level
    }
    /// 2 = a rescale is pending.
    #[getter]
    fn deg(&self) -> u8 {
        self.meta().deg
    }
    /// Held in a low slot (`import_ct(..., low=True)`).
    #[getter]
    fn low(&self) -> bool {
        self.slot.is_low()
    }
    #[getter]
    fn noise_deg(&self) -> u8 {
        self.meta().deg
    }
    /// Scale (OpenFHE NoiseFactor).
    #[getter]
    fn nf(&self) -> f64 {
        self.meta().nf
    }
    #[getter]
    fn slots(&self) -> u32 {
        self.meta().slots
    }
    /// A copy of the pack tag (assign to change it).
    #[getter]
    fn tag(&self) -> PyTag {
        PyTag(self.meta().tag)
    }
    #[setter]
    fn set_tag(&mut self, t: PyTag) -> PyResult<()> {
        self.ct_mut()?.meta.tag = t.0;
        Ok(())
    }
    #[getter(meta)]
    fn py_meta(&self) -> PyCtMeta {
        PyCtMeta(self.meta())
    }
    fn __repr__(&self) -> String {
        let m = self.meta();
        format!("<Ct L{} d{} slots {}>", m.level, m.deg, m.slots)
    }
}

/// The geometry the impl layer reads as `inf.size`.
#[pyclass(name = "Size", module = "perseus._pc", frozen)]
pub struct PySize {
    #[pyo3(get, name = "hidDim")]
    hid: usize,
    #[pyo3(get)]
    dim: usize,
    #[pyo3(get, name = "numHeads")]
    heads: usize,
    #[pyo3(get, name = "numHeadsReal")]
    heads_real: usize,
    #[pyo3(get, name = "expDim")]
    exp: usize,
    #[pyo3(get)]
    expanded: usize,
    #[pyo3(get, name = "seqLen")]
    seq_len: usize,
}

/// `with inf.step(label):` (graph scoping is the capture's; eager: nothing).
#[pyclass(module = "perseus._pc")]
pub struct NullScope;

#[pymethods]
impl NullScope {
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    #[pyo3(signature = (*_a))]
    fn __exit__(&self, _a: &Bound<'_, PyTuple>) -> bool {
        false
    }
}

/// `with fhe.suppress_auto_bts():` no reactive refresh inside.
#[pyclass(module = "perseus._pc", unsendable)]
pub struct SuppressScope {
    fhe: Py<PyFhe>,
    saved: bool,
}

#[pymethods]
impl SuppressScope {
    fn __enter__<'p>(mut slf: PyRefMut<'p, Self>, py: Python<'p>) -> PyRefMut<'p, Self> {
        let mut f = slf.fhe.borrow_mut(py);
        let saved = f.auto_bts_suppressed;
        f.auto_bts_suppressed = true;
        drop(f);
        slf.saved = saved;
        slf
    }
    #[pyo3(signature = (*_a))]
    fn __exit__(&self, py: Python<'_>, _a: &Bound<'_, PyTuple>) -> bool {
        self.fhe.borrow_mut(py).auto_bts_suppressed = self.saved;
        false
    }
}

/// What `stage_pts` returns: the keys `adopt_pts` joins.
#[pyclass(module = "perseus._pc", unsendable)]
pub struct StageHandle {
    keys: Vec<PtKey>,
}

/// The eager op surface. See the module doc.
#[pyclass(name = "Fhe", module = "perseus._pc", unsendable, dict)]
pub struct PyFhe {
    dev: Rc<Dev>,
    np: Option<Py<PyModule>>,
    #[pyo3(get, set)]
    block_prefix: String,
    #[pyo3(get, set)]
    capture_b: i64,
    #[pyo3(get, set)]
    capture_t: i64,
    #[pyo3(get, set)]
    magnitude_suppressed: bool,
    #[pyo3(get, set)]
    auto_bts_suppressed: bool,
    /// every refresh (deliberate, hint, reactive, fold)
    #[pyo3(get)]
    total_bootstraps: u64,
    #[pyo3(get)]
    n_reactive: u64,
}

impl PyFhe {
    pub(crate) fn new(dev: Rc<Dev>) -> Self {
        PyFhe { dev, np: None, block_prefix: String::new(), capture_b: 0, capture_t: 0, magnitude_suppressed: false, auto_bts_suppressed: false, total_bootstraps: 0, n_reactive: 0 }
    }

    fn numpy<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyModule>> {
        if let Some(m) = &self.np {
            return Ok(m.bind(py).clone());
        }
        let m = py.import("numpy")?;
        self.np = Some(m.clone().unbind());
        Ok(m)
    }

    fn new_ct(&self, meta: CtMeta) -> PyResult<PyCt> {
        self.dev.check_frozen()?;
        let slot = self.dev.pool().acquire(1, meta).map_err(gerr)?;
        Ok(PyCt { slot, dev: self.dev.clone() })
    }

    /// An output slot for `meta`: a pool slot, or (`low`) a low slot that holds its top limb.
    fn out_ct(&self, meta: CtMeta, low: bool) -> PyResult<PyCt> {
        if low {
            PyCt::acquire_low(&self.dev, meta, self.dev.ctx.top_of(meta.level).map_err(gerr)?, false)
        } else {
            self.new_ct(meta)
        }
    }

    fn same_session(&self, c: &PyCt) -> PyResult<()> {
        self.same_session_low(c)?;
        c.check_full()
    }

    /// `same_session` admitting low-slot ciphertexts (the ops that only read their operands' live rows).
    fn same_session_low(&self, c: &PyCt) -> PyResult<()> {
        if !Rc::ptr_eq(&self.dev, &c.dev) {
            return Err(PyValueError::new_err("ciphertext belongs to another Session"));
        }
        Ok(())
    }

    // ── host vectors ──────────────────────────────────────────────────────────────────────────────────────────────

    /// A slot vector (numpy / sequence; real or complex) as host complex values.
    fn values(&mut self, py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<Complex>> {
        let np = self.numpy(py)?;
        let arr = np.call_method1("ascontiguousarray", (obj,))?.call_method0("ravel")?;
        let kind: String = arr.getattr("dtype")?.getattr("kind")?.extract()?;
        if kind == "c" {
            let a = np.call_method1("ascontiguousarray", (arr, "complex128"))?.call_method1("view", ("float64",))?;
            let v = PyBuffer::<f64>::get(&a)?.to_vec(py)?;
            Ok(v.chunks_exact(2).map(|p| Complex::new(p[0], p[1])).collect())
        } else {
            let a = np.call_method1("ascontiguousarray", (arr, "float64"))?;
            let v = PyBuffer::<f64>::get(&a)?.to_vec(py)?;
            Ok(v.into_iter().map(|x| Complex::new(x, 0.0)).collect())
        }
    }

    /// Rows of a 2-D array as float64 vectors.
    fn rows_f64(&mut self, py: Python<'_>, obj: &Bound<'_, PyAny>) -> PyResult<Vec<Vec<f64>>> {
        let np = self.numpy(py)?;
        let arr = np.call_method1("ascontiguousarray", (obj, "float64"))?;
        let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
        if shape.len() != 2 {
            return Err(PyValueError::new_err(format!("expected a 2-D array, got shape {shape:?}")));
        }
        let v = PyBuffer::<f64>::get(&arr)?.to_vec(py)?;
        Ok(v.chunks(shape[1].max(1)).map(|r| r.to_vec()).collect())
    }

    fn np_f64(&mut self, py: Python<'_>, v: &[f64]) -> PyResult<Py<PyAny>> {
        let np = self.numpy(py)?;
        let a = np.call_method1("empty", (v.len(), "float64"))?;
        PyBuffer::<f64>::get(&a)?.copy_from_slice(py, v)?;
        Ok(a.unbind())
    }

    fn np_c128(&mut self, py: Python<'_>, v: &[Complex]) -> PyResult<Py<PyAny>> {
        let np = self.numpy(py)?;
        let a = np.call_method1("empty", (v.len(), "complex128"))?;
        let flat: Vec<f64> = v.iter().flat_map(|c| [c.re, c.im]).collect();
        PyBuffer::<f64>::get(&a.call_method1("view", ("float64",))?)?.copy_from_slice(py, &flat)?;
        Ok(a.unbind())
    }

    fn np_u64_2d(&mut self, py: Python<'_>, rows: &[Vec<W>]) -> PyResult<Py<PyAny>> {
        let np = self.numpy(py)?;
        let n = rows.first().map_or(0, |r| r.len());
        let a = np.call_method1("empty", ((rows.len(), n), "uint64"))?;
        let flat: Vec<u64> = rows.iter().flatten().map(|&x| x as u64).collect();
        PyBuffer::<u64>::get(&a)?.copy_from_slice(py, &flat)?;
        Ok(a.unbind())
    }

    // ── encrypt / decrypt ─────────────────────────────────────────────────────────────────────────────────────────

    /// Fresh encryption of `values` (zero-padded to `meta.slots`) at `meta` (level, degree, scale): secret-key, or
    /// with the client's public key on a session that holds no secret.
    fn encrypt_meta(&self, py: Python<'_>, values: &[Complex], meta: CtMeta) -> PyResult<PyCt> {
        let mut o = self.new_ct(meta)?;
        let d = &*self.dev;
        let slots = if meta.slots == 0 { d.slots() } else { meta.slots as usize };
        let payload = d.payload();
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { enc, ex, secret, prng, pts, .. } = &mut *st;
        nogil(py, || -> pc_gpu::Result<()> {
            let top = d.ctx.top_of(meta.level)?;
            let rows = pts.enc.host().encode_slots(values, slots, top, payload, meta.nf)?;
            match secret {
                Some(sec) => enc.encrypt_sk(&d.ctx, &ex.compute, &sec.secret, &[rows], meta, om, prng),
                None => enc.encrypt_pk(&d.ctx, ex, &[rows], meta, om, prng),
            }
        })
        .map_err(gerr)?;
        Ok(o)
    }

    /// The meta of a fresh encryption at `level` (degree `deg`, the level's scaling factor, every slot).
    fn fresh_meta(&self, level: u32, deg: u8) -> PyResult<CtMeta> {
        let d = &*self.dev;
        let top = d.ctx.top_of(level).map_err(gerr)?;
        let sf = d.ctx.scale.sf(top as i32).map_err(|e| gerr(e.into()))?;
        Ok(CtMeta { level, deg, nf: sf.powi(deg as i32), slots: d.slots() as u32, tag: Default::default() })
    }

    /// Decoded slots of `x` (a pending rescale is paid on a copy first; 4 rows decode when the ciphertext has them).
    fn decrypt_values(&self, py: Python<'_>, x: &PyCt) -> PyResult<Vec<Complex>> {
        self.same_session(x)?;
        let d = &*self.dev;
        let tmp = if x.meta().deg == 2 {
            let mut t = self.new_ct(x.meta())?;
            {
                let tm = t.ct_mut()?;
                let mut st = d.st.borrow_mut();
                let State { ops, ex, .. } = &mut *st;
                let words = tm.buf.buf.len();
                tm.buf.buf.copy_from(&ex.compute, &x.ct()?.buf.buf, words).map_err(cuda)?;
                ops.realize(&d.ctx, ex, &d.sh, std::slice::from_mut(tm)).map_err(gerr)?;
            }
            Some(t)
        } else {
            None
        };
        let c: &Ct<'static, W> = match tmp.as_ref() {
            Some(t) => t.ct()?,
            None => x.ct()?,
        };
        let mut st = d.st.borrow_mut();
        let State { ex, secret, pts, .. } = &mut *st;
        let crate::session::SecretSide { dec2, dec3, dec4, .. } = secret
            .as_mut()
            .ok_or_else(|| rt_err("decrypt: this session holds no secret (built from a client's key bundle); decrypt on the client"))?;
        let payload = d.payload();
        let n = d.n();
        nogil(py, || -> pc_gpu::Result<Vec<Complex>> {
            let slots = if c.meta.slots == 0 { n / 2 } else { c.meta.slots as usize };
            if !(c.meta.nf > 0.0) {
                return Err(pc_gpu::Error::Shape { what: "decrypt", msg: format!("ciphertext scale (meta.nf) = {}", c.meta.nf) });
            }
            let top = c.top(d.ctx.shape)?;
            let enc = pts.enc.host();
            if top + 1 >= 4 {
                let rows = dec4.decrypt_rows(&d.ctx, &ex.compute, c, pc_gpu::decrypt::Which::Dense)?;
                Ok(decode4(enc, &d.ctx.chain.q[..4], &rows[0], slots, payload, c.meta.nf, n))
            } else if top + 1 == 3 && d.ctx.chain.lone_top().is_some() {
                // a lean chain's level 48: q0 q1 alone would wrap a value above ~2^1.3 at the 2^54 scale
                let rows = dec3.decrypt_rows(&d.ctx, &ex.compute, c, pc_gpu::decrypt::Which::Dense)?;
                Ok(decode4(enc, &d.ctx.chain.q[..3], &rows[0], slots, payload, c.meta.nf, n))
            } else {
                let rows = dec2.decrypt_rows(&d.ctx, &ex.compute, c, pc_gpu::decrypt::Which::Dense)?;
                Ok(enc.decode_slots(&rows[0], slots, payload, c.meta.nf)?)
            }
        })
        .map_err(gerr)
    }

    // ── refreshes ─────────────────────────────────────────────────────────────────────────────────────────────────

    fn no_bts(&self, what: &str) -> PyErr {
        PyNotImplementedError::new_err(format!(
            "Fhe.{what}: the eager session has no bootstrap routes (planned runs refresh in Program.run). Tests can \
             build the Session with debug_refresh=True to refresh by decrypt + re-encrypt."
        ))
    }

    /// In place: decrypt `x` and encrypt `values_fn(decrypted)` fresh at `land` (TEST ONLY: `debug_refresh`).
    fn refresh_to(&mut self, py: Python<'_>, x: &mut PyCt, land: CtMeta, what: &str, f: impl FnOnce(&mut Vec<Complex>)) -> PyResult<()> {
        if !self.dev.debug_refresh {
            return Err(self.no_bts(what));
        }
        let mut v = self.decrypt_values(py, x)?;
        f(&mut v);
        let meta = CtMeta { slots: x.meta().slots, ..land };
        let mut fresh = self.encrypt_meta(py, &v, meta)?;
        // x takes the fresh ciphertext's slot; its old slot goes back to the pool with `fresh`
        std::mem::swap(&mut x.slot, &mut fresh.slot);
        drop(fresh);
        self.total_bootstraps += 1;
        Ok(())
    }

    fn refresh_route(&mut self, py: Python<'_>, x: &mut PyCt, route: Route, what: &str) -> PyResult<()> {
        let land = self.dev.sh.bootstrap(&x.meta(), &route).map_err(|e| gerr(e.into()))?.out;
        self.refresh_to(py, x, land, what, |_| {})
    }

    /// The reactive refresh after a product (`maybe_bootstrap`).
    fn reactive(&mut self, py: Python<'_>, x: &mut PyCt) -> PyResult<()> {
        if self.auto_bts_suppressed || x.meta().level < self.dev.level_limit() {
            return Ok(());
        }
        self.n_reactive += 1;
        self.refresh_route(py, x, Route::dense(), "maybe_bootstrap (reactive, after a product)")
    }

    // ── op helpers ────────────────────────────────────────────────────────────────────────────────────────────────

    /// A copy of `a`'s live rows (Q rows 0..=top of both parts; a slot is sized for the whole chain, so a whole-slot
    /// copy of a bottom ciphertext moved ~15x its data).
    fn copy_ct(&self, a: &PyCt) -> PyResult<PyCt> {
        let mut o = self.new_ct(a.meta())?;
        let st = self.dev.st.borrow();
        pc_program::replay::copy_ct(&self.dev.ctx, &st.ex.compute, o.ct_mut()?, a.ct()?).map_err(|x| rt_err(x.to_string()))?;
        Ok(o)
    }

    fn pt_meta(&self, a: &CtMeta) -> PtMeta {
        PtMeta { level: a.effective_level(self.dev.sh.unit()), deg: 1, nf: 0.0, tag: Default::default() }
    }

    /// Ensure `key` holds `values` (encode on the device when missing or `force`).
    fn ensure_pt(st: &mut State, d: &Dev, key: &PtKey, values: &[Complex], force: bool) -> PyResult<bool> {
        if !force && st.pts.has(key) {
            return Ok(false);
        }
        let State { pts, ex, ops, .. } = st;
        let what = Payload2::Slots { values, slots: d.slots(), payload: d.payload() };
        pts.encode_into(&d.ctx, ex, ops, &d.sh, key.clone(), what, 1).map_err(gerr)?;
        Ok(true)
    }

    /// `a * pt` / `a + pt` with the plaintext under `key` (resident after `ensure_pt`).
    fn pt_op(&self, a: &PyCt, key: &PtKey, add: bool) -> PyResult<PyCt> {
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { pts, ex, ops, .. } = &mut *st;
        let pt = pts.get(&d.ctx, ex, key).map_err(gerr)?;
        let r = if add {
            ops.add_pt(&d.ctx, ex, &d.sh, std::slice::from_mut(om), &[a.ct()?], &[pt])
        } else {
            ops.mult_pt(&d.ctx, ex, &d.sh, std::slice::from_mut(om), &[a.ct()?], &[pt])
        };
        r.map_err(gerr)?;
        Ok(o)
    }

    /// Unkeyed plaintext operand: encoded at `a`'s level into the eager scratch key, then used.
    fn pt_values_op(&mut self, py: Python<'_>, a: &PyCt, v: &Bound<'_, PyAny>, add: bool) -> PyResult<PyCt> {
        self.same_session(a)?;
        let values = self.values(py, v)?;
        let key = PtKey::new("__eager", self.pt_meta(&a.meta()).level, PtForm::Eval);
        Self::ensure_pt(&mut self.dev.st.borrow_mut(), &self.dev, &key, &values, true)?;
        let mut o = self.pt_op(a, &key, add)?;
        if !add {
            self.reactive(py, &mut o)?;
        }
        Ok(o)
    }

    /// A named/cached plaintext product at `a`'s level (`cached`: the encode cache's tag map, else the slot names;
    /// `values` registers the tag on its first use).
    fn named_op(&mut self, py: Python<'_>, a: &PyCt, name: &str, values: Option<Vec<Complex>>, cached: bool, add: bool) -> PyResult<PyCt> {
        self.same_session(a)?;
        let d = self.dev.clone();
        let level = self.pt_meta(&a.meta()).level;
        let key = PtKey::new(name, level, PtForm::Eval);
        {
            let mut st = d.st.borrow_mut();
            let State { named, cached: cmap, pts, ex, ops, enc_hits, enc_misses, .. } = &mut *st;
            let map = if cached { cmap } else { named };
            if let Some(v) = values {
                map.entry(name.to_string()).or_insert_with(|| Named { values: v, levels: BTreeSet::new() });
            }
            let ent = map.get_mut(name).ok_or_else(|| PyKeyError::new_err(format!("slot plaintext '{name}' is not set (set_slot_pt)")))?;
            ent.levels.insert(level);
            if pts.has(&key) {
                *enc_hits += cached as u64;
            } else {
                *enc_misses += cached as u64;
                let what = Payload2::Slots { values: &ent.values, slots: d.slots(), payload: d.payload() };
                pts.encode_into(&d.ctx, ex, ops, &d.sh, key.clone(), what, 1).map_err(gerr)?;
            }
        }
        let mut o = self.pt_op(a, &key, add)?;
        if !add {
            self.reactive(py, &mut o)?;
        }
        Ok(o)
    }

    /// `out = a * b` (ct x ct, relinearized), no reactive check.
    fn mult_ct(&self, a: &PyCt, b: &PyCt) -> PyResult<PyCt> {
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let source = d.source;
        let State { ops, ex, plans, groups, .. } = &mut *st;
        let kc = KsCfg { plans, source };
        if std::ptr::eq(a, b) {
            ops.square(&d.ctx, ex, kc, &d.sh, &groups.relin, om, a.ct()?).map_err(gerr)?;
        } else {
            ops.mult(&d.ctx, ex, kc, &d.sh, &groups.relin, om, a.ct()?, b.ct()?).map_err(gerr)?;
        }
        Ok(o)
    }

    fn mult_scalar_ct(&self, a: &PyCt, c: Complex) -> PyResult<PyCt> {
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { ops, ex, .. } = &mut *st;
        ops.mult_scalar(&d.ctx, ex, &d.sh, std::slice::from_mut(om), &[a.ct()?], &[c]).map_err(gerr)?;
        Ok(o)
    }

    fn add_inplace_ct(&self, a: &mut PyCt, b: &PyCt) -> PyResult<()> {
        let d = &*self.dev;
        let am = a.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { ops, ex, .. } = &mut *st;
        ops.add_inplace(&d.ctx, ex, &d.sh, std::slice::from_mut(am), &[b.ct()?]).map_err(gerr)
    }

    fn check_steps(&self, steps: &[i64]) -> PyResult<()> {
        let st = self.dev.st.borrow();
        for &s in steps {
            if !st.groups.has_step(s) {
                return Err(PyKeyError::new_err(format!("no rotation key for {s} (KeySource rot_steps)")));
            }
        }
        Ok(())
    }

    fn rotate_ct(&self, a: &PyCt, k: i64) -> PyResult<PyCt> {
        self.same_session(a)?;
        self.check_steps(&[k])?;
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let source = d.source;
        let State { ex, plans, groups, .. } = &mut *st;
        let kc = KsCfg { plans, source };
        let g = groups.group(&[k]).ok_or_else(|| PyKeyError::new_err(format!("no rotation key for {k}")))?;
        rotate::rotate(&d.ctx, ex, kc, &d.sh, g, a.ct()?, k, om).map_err(gerr)?;
        Ok(o)
    }

    fn sum_terms(&mut self, py: Python<'_>, cts: &[PyRef<'_, PyCt>], pts: Vec<Payload2Owned>) -> PyResult<PyCt> {
        if cts.is_empty() || cts.len() != pts.len() {
            return Err(PyValueError::new_err(format!("{} ciphertexts, {} plaintexts", cts.len(), pts.len())));
        }
        let d = self.dev.clone();
        let mut out: Option<PyCt> = None;
        for (c, p) in cts.iter().zip(&pts) {
            self.same_session(c)?;
            let pm = self.pt_meta(&c.meta());
            let key = PtKey::new("__sum", pm.level, PtForm::Eval);
            {
                let mut st = d.st.borrow_mut();
                let State { pts: store, ex, ops, .. } = &mut *st;
                let (kind, what) = match p {
                    Payload2Owned::Slots(v) => (EncoderKind::DeviceFft, Payload2::Slots { values: v, slots: d.slots(), payload: d.payload() }),
                    Payload2Owned::Coeffs(v) => (EncoderKind::CoeffRows, Payload2::Coeffs(v)),
                };
                store.encode_with(&d.ctx, ex, ops, &d.sh, kind, key.clone(), what, 1).map_err(gerr)?;
            }
            self.sum_term(&mut out, c, &key)?;
        }
        let mut o = out.ok_or_else(|| rt_err("empty sum"))?;
        self.reactive(py, &mut o)?;
        Ok(o)
    }

    /// `out += c * pt[key]` (the first term's product when `out` is empty).
    fn sum_term(&self, out: &mut Option<PyCt>, c: &PyCt, key: &PtKey) -> PyResult<()> {
        let d = &*self.dev;
        let Some(acc) = out.as_mut() else {
            *out = Some(self.pt_op(c, key, false)?);
            return Ok(());
        };
        // fused accumulation when the term needs no adjustment, else the loop (Ops::mult_add_many refuses terms with
        // preludes)
        let fast = {
            let r = d.sh.mult_pt(&c.meta(), &PtMeta { level: key.level, deg: 1, nf: 0.0, tag: Default::default() }).map_err(|e| gerr(e.into()))?;
            r.pre.is_empty() && d.sh.add(&acc.meta(), &r.out).map_err(|e| gerr(e.into()))?.pre.is_empty()
        };
        if fast {
            let am = acc.ct_mut()?;
            let mut st = d.st.borrow_mut();
            let State { pts: store, ex, ops, .. } = &mut *st;
            let pt = store.get(&d.ctx, ex, key).map_err(gerr)?;
            ops.mult_add_many(&d.ctx, ex, &d.sh, am, &[c.ct()?], &[pt]).map_err(gerr)?;
        } else {
            let t = self.pt_op(c, key, false)?;
            self.add_inplace_ct(acc, &t)?;
        }
        Ok(())
    }
}

enum Payload2Owned {
    Slots(Vec<Complex>),
    Coeffs(Vec<f64>),
}

/// Centered CRT over 4 rows + the slot decode (`Encoder::decode_slots` reads only the bottom pair).
fn decode4(enc: &pc_core::encode::Encoder, q: &[u64], rows: &[Vec<u64>], slots: usize, payload: Payload, scale: f64, n: usize) -> Vec<Complex> {
    let big: u128 = q.iter().fold(1u128, |a, &x| a * x as u128);
    let hats: Vec<(u128, u64)> = q
        .iter()
        .map(|&qi| {
            let hat = big / qi as u128;
            (hat, pc_core::modmul::invmod((hat % qi as u128) as u64, qi))
        })
        .collect();
    let coef = |j: usize| -> f64 {
        let mut x: u128 = 0;
        for (i, &(hat, hinv)) in hats.iter().enumerate() {
            let t = pc_core::modmul::mulmod(rows[i][j] % q[i], hinv, q[i]) as u128;
            x = (x + t * hat) % big;
        }
        if x > big / 2 {
            -((big - x) as f64)
        } else {
            x as f64
        }
    };
    let gap = n / (2 * slots);
    let mut v: Vec<Complex> = (0..slots).map(|i| Complex::new(coef(gap * i) / scale, coef(gap * i + n / 2) / scale)).collect();
    enc.fft_special(&mut v);
    if payload == Payload::Real {
        v.iter_mut().for_each(|x| x.im = 0.0);
    }
    v
}

fn as_ct<'py>(b: &Bound<'py, PyAny>) -> Option<PyRef<'py, PyCt>> {
    b.extract::<PyRef<'py, PyCt>>().ok()
}

#[pymethods]
impl PyFhe {
    // ── identity / geometry ───────────────────────────────────────────────────────────────────────────────────────

    /// The impl layer reads `inf.fhe`: this object.
    #[getter]
    fn fhe(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    #[getter]
    fn slots(&self) -> usize {
        self.dev.slots()
    }
    #[getter(logN)]
    fn log_n(&self) -> u32 {
        (self.dev.slots() as u64).ilog2() + 1
    }
    #[getter]
    fn size(&self) -> PySize {
        let g = &self.dev.geometry;
        PySize { hid: g.hid, dim: g.dim, heads: g.heads, heads_real: g.heads_real, exp: g.exp, expanded: g.exp_real, seq_len: g.seq_len }
    }
    /// CKKS_COMPLEX: the slots carry complex values.
    #[getter]
    fn complex(&self) -> bool {
        self.dev.complex
    }
    #[getter]
    fn complex_payload(&self) -> bool {
        self.dev.complex
    }
    /// Primes per CKKS level (composite degree).
    #[getter]
    fn unit(&self) -> u32 {
        self.dev.sh.unit()
    }
    #[getter]
    fn has_secret_key(&self) -> bool {
        self.dev.st.borrow().secret.is_some()
    }
    /// Rotation steps with a key (normalized to [0, slots)).
    #[getter]
    fn loaded_rot_steps(&self) -> Vec<i64> {
        self.dev.st.borrow().groups.steps.iter().copied().collect()
    }
    #[getter]
    fn debug_refresh(&self) -> bool {
        self.dev.debug_refresh
    }
    fn has_rot_keys(&self, steps: Vec<i64>) -> bool {
        let st = self.dev.st.borrow();
        steps.iter().all(|&s| st.groups.has_step(s))
    }
    fn level_limit(&self) -> u32 {
        self.dev.level_limit()
    }
    fn bootstrap_output_level(&self) -> u32 {
        self.dev.bts_out()
    }
    #[pyo3(signature = (_label, _shape=None))]
    fn step(&self, _label: &Bound<'_, PyAny>, _shape: Option<&Bound<'_, PyAny>>) -> NullScope {
        NullScope
    }
    #[pyo3(signature = (*_a))]
    fn name_ct(&self, _a: &Bound<'_, PyTuple>) {}
    #[pyo3(signature = (*_a))]
    fn name_ct_if_absent(&self, _a: &Bound<'_, PyTuple>) {}
    fn var_name(&self, _a: &Bound<'_, PyAny>) -> &'static str {
        "x"
    }
    #[pyo3(signature = (_a, _level))]
    fn level_hint(&self, _a: &Bound<'_, PyAny>, _level: i64) {}
    /// Bookkeeping for a refresh computed outside the recorded ops (PCMM / CCMM finishes).
    #[pyo3(signature = (_a, _inputs, _input_levels, landing=None, desc=None))]
    fn record_external_bootstrap(&mut self, _a: &Bound<'_, PyAny>, _inputs: &Bound<'_, PyAny>, _input_levels: &Bound<'_, PyAny>, landing: Option<&Bound<'_, PyAny>>, desc: Option<&Bound<'_, PyAny>>) {
        let _ = (landing, desc);
        self.total_bootstraps += 1;
    }
    fn suppress_auto_bts(slf: Bound<'_, Self>) -> SuppressScope {
        SuppressScope { fhe: slf.unbind(), saved: false }
    }

    // ── arithmetic ────────────────────────────────────────────────────────────────────────────────────────────────

    /// `a + b` (ciphertext or scalar).
    fn add(&self, a: PyRef<'_, PyCt>, b: &Bound<'_, PyAny>) -> PyResult<PyCt> {
        self.same_session(&a)?;
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { ops, ex, .. } = &mut *st;
        match as_ct(b) {
            Some(b) => {
                self.same_session(&b)?;
                ops.add(&d.ctx, ex, &d.sh, std::slice::from_mut(om), &[a.ct()?], &[b.ct()?]).map_err(gerr)?
            }
            None => ops.add_scalar(&d.ctx, ex, &d.sh, std::slice::from_mut(om), &[a.ct()?], &[b.extract::<f64>()?]).map_err(gerr)?,
        }
        Ok(o)
    }

    /// `a - b` (ciphertext or scalar).
    fn sub(&self, a: PyRef<'_, PyCt>, b: &Bound<'_, PyAny>) -> PyResult<PyCt> {
        self.same_session(&a)?;
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { ops, ex, .. } = &mut *st;
        match as_ct(b) {
            Some(b) => {
                self.same_session(&b)?;
                ops.sub(&d.ctx, ex, &d.sh, std::slice::from_mut(om), &[a.ct()?], &[b.ct()?]).map_err(gerr)?
            }
            None => ops.add_scalar(&d.ctx, ex, &d.sh, std::slice::from_mut(om), &[a.ct()?], &[-b.extract::<f64>()?]).map_err(gerr)?,
        }
        Ok(o)
    }

    /// `a * b` (ciphertext, relinearized; or scalar), then the reactive refresh check.
    fn mult(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, b: &Bound<'_, PyAny>) -> PyResult<PyCt> {
        self.same_session(&a)?;
        let mut o = match as_ct(b) {
            Some(b) => {
                self.same_session(&b)?;
                self.mult_ct(&a, &b)?
            }
            None => self.mult_scalar_ct(&a, Complex::new(b.extract::<f64>()?, 0.0))?,
        };
        self.reactive(py, &mut o)?;
        Ok(o)
    }

    fn square(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>) -> PyResult<PyCt> {
        self.same_session(&a)?;
        let mut o = self.mult_ct(&a, &a)?;
        self.reactive(py, &mut o)?;
        Ok(o)
    }

    fn negate(&self, a: PyRef<'_, PyCt>) -> PyResult<PyCt> {
        self.same_session(&a)?;
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { ops, ex, .. } = &mut *st;
        ops.negate(&d.ctx, ex, &d.sh, std::slice::from_mut(om), &[a.ct()?]).map_err(gerr)?;
        Ok(o)
    }

    /// `i * a` (the monomial X^{N/2}; level-free).
    fn mult_i(&self, a: PyRef<'_, PyCt>) -> PyResult<PyCt> {
        self.same_session(&a)?;
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { ops, ex, .. } = &mut *st;
        ops.mult_i(&d.ctx, ex, &d.sh, std::slice::from_mut(om), &[a.ct()?]).map_err(gerr)?;
        Ok(o)
    }

    /// In place: `a += b`.
    fn inplace_add(&self, a: &Bound<'_, PyCt>, b: &Bound<'_, PyCt>) -> PyResult<()> {
        let bb = if a.is(b) { Some(self.copy_ct(&b.borrow())?) } else { None };
        let mut am = a.borrow_mut();
        self.same_session(&am)?;
        match &bb {
            Some(c) => self.add_inplace_ct(&mut am, c),
            None => {
                let br = b.borrow();
                self.same_session(&br)?;
                self.add_inplace_ct(&mut am, &br)
            }
        }
    }

    /// `acc += sum_j vs[j] * ss[j]` (ciphertexts or scalars), as the loop of products and adds. Returns True.
    fn mult_add_many(&mut self, py: Python<'_>, acc: &Bound<'_, PyCt>, vs: Vec<Bound<'_, PyAny>>, ss: Vec<Bound<'_, PyAny>>) -> PyResult<bool> {
        if vs.len() != ss.len() {
            return Err(PyValueError::new_err(format!("mult_add_many: {} values, {} factors", vs.len(), ss.len())));
        }
        for (v, s) in vs.iter().zip(&ss) {
            let t = {
                let vr: PyRef<'_, PyCt> = v.extract()?;
                self.mult(py, vr, s)?
            };
            let mut am = acc.borrow_mut();
            self.add_inplace_ct(&mut am, &t)?;
        }
        Ok(true)
    }

    /// `sum_j a[j] * b[j]` over ciphertext pairs, relinearized once (every operand at one level, degree 1), then the
    /// reactive refresh check.
    fn mult_sum(&mut self, py: Python<'_>, a: Vec<PyRef<'_, PyCt>>, b: Vec<PyRef<'_, PyCt>>) -> PyResult<PyCt> {
        if a.is_empty() || a.len() != b.len() {
            return Err(PyValueError::new_err(format!("mult_sum: {} and {} operands", a.len(), b.len())));
        }
        for x in a.iter().chain(&b) {
            self.same_session_low(x)?;
        }
        let d = &*self.dev;
        let mut o = self.new_ct(a[0].meta())?;
        {
            let om = o.ct_mut()?;
            let mut st = d.st.borrow_mut();
            let source = d.source;
            let State { ops, ex, plans, groups, .. } = &mut *st;
            let kc = KsCfg { plans, source };
            let ar: Vec<&Ct<'static, W>> = a.iter().map(|x| x.ct_low()).collect();
            let br: Vec<&Ct<'static, W>> = b.iter().map(|x| x.ct_low()).collect();
            ops.mult_sum_ab(&d.ctx, ex, kc, &d.sh, &groups.relin, om, &ar, &br).map_err(gerr)?;
        }
        self.reactive(py, &mut o)?;
        Ok(o)
    }

    /// Several `mult_sum`s in one pass: output g = `sum_j a[g][j] * b[g][j]` relinearized once (groups of one level, any
    /// lengths; an operand the groups share at the same j is read once per launch). Low-slot operands are admitted.
    fn mult_sum_many(&mut self, py: Python<'_>, a: Vec<Vec<PyRef<'_, PyCt>>>, b: Vec<Vec<PyRef<'_, PyCt>>>) -> PyResult<Vec<PyCt>> {
        if a.is_empty() || a.len() != b.len() || a.iter().zip(&b).any(|(x, y)| x.is_empty() || x.len() != y.len()) {
            return Err(PyValueError::new_err("mult_sum_many: matching, non-empty operand groups"));
        }
        for x in a.iter().chain(&b).flatten() {
            self.same_session_low(x)?;
        }
        let mut outs = a.iter().map(|g| self.new_ct(g[0].meta())).collect::<PyResult<Vec<_>>>()?;
        // seeded first operands: d2 in the executor's workspace (no scratch ciphertexts)
        let ws = a[0][0].ct_low().buf.seeds && self.dev.st.borrow().ex.seeded_d2.is_some();
        let mut d2s = if ws { Vec::new() } else { a.iter().map(|g| self.new_ct(g[0].meta())).collect::<PyResult<Vec<_>>>()? };
        {
            let d = &*self.dev;
            let mut om = outs.iter_mut().map(|o| o.ct_mut()).collect::<PyResult<Vec<_>>>()?;
            let mut dm = d2s.iter_mut().map(|o| o.ct_mut()).collect::<PyResult<Vec<_>>>()?;
            let mut st = d.st.borrow_mut();
            let source = d.source;
            let State { ops, ex, plans, groups, .. } = &mut *st;
            let kc = KsCfg { plans, source };
            let ar: Vec<Vec<&Ct<'static, W>>> = a.iter().map(|g| g.iter().map(|x| x.ct_low()).collect()).collect();
            let br: Vec<Vec<&Ct<'static, W>>> = b.iter().map(|g| g.iter().map(|x| x.ct_low()).collect()).collect();
            ops.mult_sum_many(&d.ctx, ex, kc, &d.sh, &groups.relin, &mut om, &mut dm, &ar, &br).map_err(gerr)?;
        }
        drop(d2s);
        for o in outs.iter_mut() {
            self.reactive(py, o)?;
        }
        Ok(outs)
    }

    /// `mult_sum_many` (unseeded operands) with every output then settled, rescaled by its `drops` top primes one at a
    /// time and, with `raised` = a level, mod-raised to it: the same words as `settle`, `rescale_one` and `mod_raise`
    /// output by output, each step shared by a batch of outputs. `low`: the outputs in low slots.
    #[pyo3(signature = (a, b, drops, raised=None, low=false))]
    fn mult_sum_settle(&mut self, a: Vec<Vec<PyRef<'_, PyCt>>>, b: Vec<Vec<PyRef<'_, PyCt>>>, drops: usize, raised: Option<u32>, low: bool) -> PyResult<Vec<PyCt>> {
        if a.is_empty() || a.len() != b.len() || a.iter().zip(&b).any(|(x, y)| x.is_empty() || x.len() != y.len()) {
            return Err(PyValueError::new_err("mult_sum_settle: matching, non-empty operand groups"));
        }
        for x in a.iter().chain(&b).flatten() {
            self.same_session_low(x)?;
        }
        let level = raised.unwrap_or(a[0][0].meta().level + drops as u32);
        let mut outs = a.iter().map(|g| self.out_ct(CtMeta { level, ..g[0].meta() }, low)).collect::<PyResult<Vec<_>>>()?;
        {
            let d = &*self.dev;
            let mut om = outs.iter_mut().map(|o| o.ct_mut_ref()).collect::<PyResult<Vec<_>>>()?;
            let mut st = d.st.borrow_mut();
            let source = d.source;
            let State { ops, ex, plans, groups, .. } = &mut *st;
            let kc = KsCfg { plans, source };
            let ar: Vec<Vec<&Ct<'static, W>>> = a.iter().map(|g| g.iter().map(|x| x.ct_low()).collect()).collect();
            let br: Vec<Vec<&Ct<'static, W>>> = b.iter().map(|g| g.iter().map(|x| x.ct_low()).collect()).collect();
            ops.mult_sum_settle(&d.ctx, ex, kc, &d.sh, &groups.relin, &mut om, &ar, &br, drops, raised).map_err(gerr)?;
        }
        Ok(outs)
    }

    /// `sum_j ts[j] * cs[j]`: one fused weighted sum when every term shares level and degree 1, else the loop.
    fn mult_scalar_sum(&mut self, py: Python<'_>, ts: Vec<PyRef<'_, PyCt>>, cs: Vec<f64>) -> PyResult<PyCt> {
        if ts.is_empty() || ts.len() != cs.len() {
            return Err(PyValueError::new_err(format!("mult_scalar_sum: {} terms, {} scalars", ts.len(), cs.len())));
        }
        for t in &ts {
            self.same_session(t)?;
        }
        let m0 = ts[0].meta();
        let mut o = if ts.iter().all(|t| t.meta().level == m0.level && t.meta().deg == 1) {
            let d = &*self.dev;
            let mut o = self.new_ct(m0)?;
            {
                let om = o.ct_mut()?;
                let mut st = d.st.borrow_mut();
                let State { ops, ex, .. } = &mut *st;
                let refs = ts.iter().map(|t| t.ct()).collect::<PyResult<Vec<&Ct<'static, W>>>>()?;
                ops.mult_scalar_sum(&d.ctx, ex, &d.sh, om, &refs, &cs).map_err(gerr)?;
            }
            o
        } else {
            let mut r = self.mult_scalar_ct(&ts[0], Complex::new(cs[0], 0.0))?;
            for (t, &c) in ts.iter().zip(&cs).skip(1) {
                let p = self.mult_scalar_ct(t, Complex::new(c, 0.0))?;
                self.add_inplace_ct(&mut r, &p)?;
            }
            r
        };
        self.reactive(py, &mut o)?;
        Ok(o)
    }

    /// A pending rescale given up: degree-2 `a` read as degree 1 at its own (product) scale, no prime dropped. For
    /// products at the bottom level, where no prime is left: the values must stay below q / 2 at that scale.
    fn settle(&self, a: PyRef<'_, PyCt>) -> PyResult<PyCt> {
        self.same_session(&a)?;
        if a.meta().deg != 2 {
            return Err(PyValueError::new_err(format!("settle: a degree-2 ciphertext (degree {})", a.meta().deg)));
        }
        let mut o = self.copy_ct(&a)?;
        o.ct_mut()?.meta.deg = 1;
        Ok(o)
    }

    /// `a * X^k`: an exact negacyclic shift of the plaintext's coefficients (X^N = -1), level and scale kept. The
    /// monomial is a plaintext of the session's store (one per k and level).
    fn mult_monomial(&mut self, a: PyRef<'_, PyCt>, k: i64) -> PyResult<PyCt> {
        self.same_session(&a)?;
        let d = self.dev.clone();
        let n = d.n() as i64;
        let k = k.rem_euclid(2 * n);
        let (pos, sign) = if k < n { (k as usize, 1) } else { ((k - n) as usize, -1) };
        let key = PtKey::new(format!("__mono{k}"), self.pt_meta(&a.meta()).level, PtForm::Eval);
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { pts: store, ex, ops, .. } = &mut *st;
        if store.get(&d.ctx, ex, &key).is_err() {
            // the exact monomial at unit scale (any level, on the composite grid or off it)
            let mut c = vec![0i64; n as usize];
            c[pos] = sign;
            store.encode_ints_many(&d.ctx, ex, &d.sh, std::slice::from_ref(&key), &[&c], Some(1.0)).map_err(gerr)?;
        }
        let pt = store.get(&d.ctx, ex, &key).map_err(gerr)?;
        ops.mult_pt_exact(&d.ctx, ex, om, a.ct()?, &pt).map_err(gerr)?;
        Ok(o)
    }

    // ── rotations ─────────────────────────────────────────────────────────────────────────────────────────────────

    /// Rotation by `k` slots (left: `np.roll(x, -k)`).
    fn rotate(&self, a: PyRef<'_, PyCt>, k: i64) -> PyResult<PyCt> {
        self.rotate_ct(&a, k)
    }

    /// `[rotate(x, k) for x in cts]` (one level), `batch` ciphertexts per key switch (default and at most the session's
    /// kMax): one ModUp, one dot launch reading the key once and one ModDown per batch, bit-identical to `rotate` one by
    /// one.
    #[pyo3(signature = (cts, k, batch=None))]
    fn rotate_many(&mut self, cts: Vec<PyRef<'_, PyCt>>, k: i64, batch: Option<usize>) -> PyResult<Vec<PyCt>> {
        for x in &cts {
            self.same_session(x)?;
        }
        if cts.is_empty() {
            return Ok(Vec::new());
        }
        self.check_steps(&[k])?;
        let m = cts[0].meta();
        if cts.iter().any(|x| x.meta() != m) {
            return Err(PyValueError::new_err("rotate_many: ciphertexts of one level and scale"));
        }
        let mut outs = cts.iter().map(|_| self.new_ct(m)).collect::<PyResult<Vec<_>>>()?;
        {
            let d = &*self.dev;
            let xr = cts.iter().map(|x| x.ct()).collect::<PyResult<Vec<_>>>()?;
            let mut om = outs.iter_mut().map(|o| o.ct_mut()).collect::<PyResult<Vec<_>>>()?;
            let mut st = d.st.borrow_mut();
            let source = d.source;
            let State { ex, plans, groups, .. } = &mut *st;
            let kc = KsCfg { plans, source };
            let g = groups.group(&[k]).ok_or_else(|| PyKeyError::new_err(format!("no rotation key for {k}")))?;
            rotate::rotate_many(&d.ctx, ex, kc, &d.sh, g, &xr, k, &mut om, batch.unwrap_or(usize::MAX)).map_err(gerr)?;
        }
        Ok(outs)
    }

    /// A tree of rotations of `a`: `[a]`, then round by round the list so far followed by its rotation by each of the
    /// round's steps (so offsets `offs = offs + [o + r for r in round for o in offs]` from `[0]`). One ModUp per
    /// `batch` ciphertexts of a round shared by the round's steps, no copies between the rounds; every ciphertext
    /// bit-identical to `rotate`. `low`: the results in low slots.
    #[pyo3(signature = (a, rounds, low=false, batch=None))]
    fn rotate_tree(&mut self, a: PyRef<'_, PyCt>, rounds: Vec<Vec<i64>>, low: bool, batch: Option<usize>) -> PyResult<Vec<PyCt>> {
        self.same_session(&a)?;
        for r in &rounds {
            self.check_steps(r)?;
        }
        let count = rounds.iter().map(|r| r.len() + 1).product::<usize>();
        let mut outs = (0..count).map(|_| self.out_ct(a.meta(), low)).collect::<PyResult<Vec<_>>>()?;
        {
            let d = &*self.dev;
            let mut om = outs.iter_mut().map(|o| o.ct_mut_ref()).collect::<PyResult<Vec<_>>>()?;
            let mut st = d.st.borrow_mut();
            let source = d.source;
            let State { ex, plans, groups, .. } = &mut *st;
            let kc = KsCfg { plans, source };
            let rk = rounds
                .iter()
                .map(|r| r.iter().map(|&k| Ok((groups.group(&[k]).ok_or_else(|| PyKeyError::new_err(format!("no rotation key for {k}")))?, k))).collect::<PyResult<Vec<_>>>())
                .collect::<PyResult<Vec<_>>>()?;
            rotate::rotate_tree(&d.ctx, ex, kc, &d.sh, &rk, a.ct()?, &mut om, batch.unwrap_or(usize::MAX)).map_err(gerr)?;
        }
        Ok(outs)
    }

    /// One round of an expansion by rotations on `cts` (one level; low slots allowed): with `y = rotate(x, step)`
    /// where `rot` (else `y = x`), `([x + y], [mult_monomial(x - y, mono) where diff else None])`. `batch` rotations
    /// per key switch, the sums and differences one launch each per batch; every ciphertext bit-identical to the ops
    /// one by one. `low`: the results in low slots.
    #[pyo3(signature = (cts, step, mono, rot, diff, low=false, batch=None))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn expand_round(&mut self, cts: Vec<PyRef<'_, PyCt>>, step: i64, mono: i64, rot: Vec<bool>, diff: Vec<bool>, low: bool, batch: Option<usize>) -> PyResult<(Vec<PyCt>, Vec<Option<PyCt>>)> {
        for x in &cts {
            self.same_session_low(x)?;
        }
        if cts.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if rot.len() != cts.len() || diff.len() != cts.len() {
            return Err(PyValueError::new_err("expand_round: one rot and one diff flag per ciphertext"));
        }
        self.check_steps(&[step])?;
        let d = self.dev.clone();
        let n = d.n() as i64;
        let k = mono.rem_euclid(2 * n);
        let (pos, sign) = if k < n { (k as usize, 1) } else { ((k - n) as usize, -1) };
        let key = PtKey::new(format!("__mono{k}"), self.pt_meta(&cts[0].meta()).level, PtForm::Eval);
        let mut sums = cts.iter().map(|x| self.out_ct(x.meta(), low)).collect::<PyResult<Vec<_>>>()?;
        let mut diffs = cts.iter().zip(&diff).map(|(x, &t)| if t { self.out_ct(x.meta(), low).map(Some) } else { Ok(None) }).collect::<PyResult<Vec<_>>>()?;
        {
            let xs: Vec<_> = cts.iter().map(|x| x.ct_low()).collect();
            let mut sm = sums.iter_mut().map(|o| o.ct_mut_ref()).collect::<PyResult<Vec<_>>>()?;
            let mut dm = diffs.iter_mut().map(|o| o.as_mut().map(|o| o.ct_mut_ref()).transpose()).collect::<PyResult<Vec<_>>>()?;
            let mut st = d.st.borrow_mut();
            let source = d.source;
            let State { pts: store, ex, plans, groups, .. } = &mut *st;
            if store.get(&d.ctx, ex, &key).is_err() {
                // the exact monomial at unit scale (as `mult_monomial`)
                let mut c = vec![0i64; n as usize];
                c[pos] = sign;
                store.encode_ints_many(&d.ctx, ex, &d.sh, std::slice::from_ref(&key), &[&c], Some(1.0)).map_err(gerr)?;
            }
            let t = store.get(&d.ctx, ex, &key).map_err(gerr)?.rows;
            let g = groups.group(&[step]).ok_or_else(|| PyKeyError::new_err(format!("no rotation key for {step}")))?;
            rotate::expand_round(&d.ctx, ex, KsCfg { plans, source }, &d.sh, g, step, t, &xs, &rot, &mut sm, &mut dm, batch.unwrap_or(usize::MAX)).map_err(gerr)?;
        }
        Ok((sums, diffs))
    }

    fn conjugate(&self, a: PyRef<'_, PyCt>) -> PyResult<PyCt> {
        self.same_session(&a)?;
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let source = d.source;
        let State { ex, plans, groups, .. } = &mut *st;
        let g = groups.conj.as_ref().ok_or_else(|| PyKeyError::new_err("no conjugation key (KeySource conj=True)"))?;
        rotate::conjugate(&d.ctx, ex, KsCfg { plans, source }, &d.sh, g, a.ct()?, om).map_err(gerr)?;
        Ok(o)
    }

    /// Rotations of `a` by each step from one shared decomposition (outputs equal plain rotations).
    fn rotate_hoisted(&self, a: PyRef<'_, PyCt>, steps: Vec<i64>) -> PyResult<Vec<PyCt>> {
        self.same_session(&a)?;
        self.check_steps(&steps)?;
        let d = &*self.dev;
        let mut outs = steps.iter().map(|_| self.new_ct(a.meta())).collect::<PyResult<Vec<_>>>()?;
        {
            let mut refs = outs.iter_mut().map(|o| o.ct_mut()).collect::<PyResult<Vec<_>>>()?;
            let nz: Vec<i64> = steps.iter().copied().filter(|s| s.rem_euclid(d.slots() as i64) != 0).collect();
            let mut st = d.st.borrow_mut();
            let source = d.source;
            let State { ex, plans, groups, .. } = &mut *st;
            let kc = KsCfg { plans, source };
            if nz.is_empty() {
                for (r, &s) in refs.iter_mut().zip(&steps) {
                    let g = groups.relin_or_all();
                    rotate::rotate(&d.ctx, ex, kc, &d.sh, g, a.ct()?, s, &mut **r).map_err(gerr)?;
                }
            } else {
                let g = groups.group(&nz).ok_or_else(|| PyKeyError::new_err(format!("no rotation keys for {nz:?}")))?;
                rotate::rotate_hoisted(&d.ctx, ex, kc, &d.sh, g, a.ct()?, &steps, &mut refs).map_err(gerr)?;
            }
        }
        Ok(outs)
    }

    /// `a + sum_k rot(a, steps[k])` (one hoisted radix group, one ModDown).
    fn rotate_sum(&self, a: PyRef<'_, PyCt>, steps: Vec<i64>) -> PyResult<PyCt> {
        self.same_session(&a)?;
        self.check_steps(&steps)?;
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let source = d.source;
        let State { ex, plans, groups, .. } = &mut *st;
        let g = groups.group(&steps).ok_or_else(|| PyKeyError::new_err(format!("no rotation keys for {steps:?}")))?;
        rotate::rotate_sum(&d.ctx, ex, KsCfg { plans, source }, &d.sh, g, a.ct()?, &steps, om).map_err(gerr)?;
        Ok(o)
    }

    /// The C++ ladder: x += rot(x, g) for g = start, 2 start, ... (|g| < stop), in radix groups of
    /// `model.ladder_radix_bits` (a group with all its keys is one rotate_sum).
    fn rotate_and_sum(&self, a: PyRef<'_, PyCt>, start: i64, stop: i64) -> PyResult<PyCt> {
        self.same_session(&a)?;
        let d = &*self.dev;
        let mut o = self.new_ct(a.meta())?;
        let mut tmp = self.new_ct(a.meta())?;
        let om = o.ct_mut()?;
        let tm = tmp.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let source = d.source;
        let State { ex, plans, groups, .. } = &mut *st;
        let keys: &dyn RotKeys = groups;
        rotate::rotate_and_sum(&d.ctx, ex, KsCfg { plans, source }, &d.sh, keys, a.ct()?, start, stop, d.radix_bits, om, tm).map_err(gerr)?;
        Ok(o)
    }

    // ── levels ────────────────────────────────────────────────────────────────────────────────────────────────────

    /// In place: pay a pending rescale (`core.realize_pending_rescale`).
    fn realize(&self, a: &Bound<'_, PyCt>) -> PyResult<()> {
        let mut am = a.borrow_mut();
        self.same_session(&am)?;
        let d = &*self.dev;
        let c = am.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { ops, ex, .. } = &mut *st;
        ops.realize(&d.ctx, ex, &d.sh, std::slice::from_mut(c)).map_err(gerr)
    }

    /// In place: divide by the top prime alone and drop it, off the composite grid if need be (level + 1, degree 1,
    /// scale / that prime): one prime of a pending rescale, or a degree-1 ciphertext's scale lowered by it.
    fn rescale_one(&self, a: &Bound<'_, PyCt>) -> PyResult<()> {
        let mut am = a.borrow_mut();
        self.same_session(&am)?;
        let d = &*self.dev;
        let c = am.ct_mut()?;
        let mut st = d.st.borrow_mut();
        let State { ops, ex, .. } = &mut *st;
        ops.rescale_one(&d.ctx, ex, std::slice::from_mut(c)).map_err(gerr)
    }

    /// A copy of `a`'s live rows in a low slot (`size={"lowPool", "lowRows"}`): a ciphertext only `mult_sum_many` reads
    /// next (baby steps, score parts, weights at the bottom levels) held in its rows alone.
    fn to_low(&self, a: PyRef<'_, PyCt>) -> PyResult<PyCt> {
        self.same_session(&a)?;
        let d = &self.dev;
        let top = d.ctx.top_of(a.meta().level).map_err(gerr)?;
        let mut o = PyCt::acquire_low(d, a.meta(), top, false)?;
        let st = d.st.borrow();
        pc_program::replay::copy_ct(&d.ctx, &st.ex.compute, o.ct_mut_ref()?, a.ct()?).map_err(|x| rt_err(x.to_string()))?;
        Ok(o)
    }

    /// `a` (full or low slot) at a level whose live rows are the composite bottom q0 (level 52 on n32) raised to
    /// `level` without scaling: rows above q0 hold the centred lift of each coefficient (the bootstrap's `mod_raise`
    /// kernel alone), the scale and degree are `a`'s, and the phase becomes a's phase + q0 I for a small integer
    /// polynomial I. A product with a ciphertext encrypting multiples of Q_level / q0, rescaled back to q0, cancels
    /// q0 I: an exact product at the bottom. `low`: the
    /// result in a low slot that holds `level`'s rows (`size={"lowPool2", "lowRows2"}`).
    #[pyo3(signature = (a, level, low=false))]
    fn mod_raise(&self, a: PyRef<'_, PyCt>, level: u32, low: bool) -> PyResult<PyCt> {
        self.same_session_low(&a)?;
        let d = &self.dev;
        let m = a.meta();
        let from = d.ctx.top_of(m.level).map_err(gerr)?;
        let top = d.ctx.top_of(level).map_err(gerr)?;
        if top <= from {
            return Err(PyValueError::new_err(format!("mod_raise: level {level} is not above the input's level {}", m.level)));
        }
        let mut o = PyCt::acquire(d, m)?;
        {
            let st = d.st.borrow();
            let c = o.ct_mut_ref()?;
            pc_program::replay::copy_ct(&d.ctx, &st.ex.compute, c, a.ct_low()).map_err(|x| rt_err(x.to_string()))?;
            pc_gpu::bts::raise::raise_rows(&d.ctx, &st.ex.compute, &mut c.buf, 1, from + 1, top).map_err(gerr)?;
            c.meta.level = level;
        }
        if !low {
            return Ok(o);
        }
        let mut l = PyCt::acquire_low(d, o.meta(), top, false)?;
        let st = d.st.borrow();
        pc_program::replay::copy_ct(&d.ctx, &st.ex.compute, l.ct_mut_ref()?, o.ct_ref()).map_err(|x| rt_err(x.to_string()))?;
        Ok(l)
    }

    /// In place: drop to `level` if above it (value-preserving modulus reduction; no data moves). A level past the
    /// chain's bottom (`bottom_level`) or off its level grid is refused.
    fn drop_to_level(&self, a: &Bound<'_, PyCt>, level: u32) -> PyResult<()> {
        let mut am = a.borrow_mut();
        let d = &*self.dev;
        let c = am.ct_mut()?;
        let to = d.sh.drop_to_level(&c.meta, level).out.level;
        if to != c.meta.level && !d.ctx.is_live_level(to) {
            return Err(PyValueError::new_err(format!("drop_to_level({level}): past the bottom of the chain (level {}) or off its level grid", d.ctx.bottom_level())));
        }
        let st = d.st.borrow();
        st.ops.drop_to_level(&d.sh, std::slice::from_mut(c), level);
        Ok(())
    }

    /// The chain's bottom level: the deepest a ciphertext can be dropped to (`drop_to_level`).
    #[getter]
    fn bottom_level(&self) -> u32 {
        self.dev.ctx.bottom_level()
    }

    /// The deepest level `a` (degree 1) drops to before `export_ct` with its decryption unchanged. The client decodes
    /// the bottom rows of a frame only (4 of a frame of 4 or more, a lean chain's 3-row level whole, else the bottom
    /// pair): a drop that keeps those rows changes no decoded bit. `bound`: the values' magnitude bound; the drop then
    /// goes further, while the rows the client decodes still hold 4 x bound x the scale (the values unwrapped).
    #[pyo3(signature = (a, bound=None))]
    fn export_level(&self, a: PyRef<'_, PyCt>, bound: Option<f64>) -> PyResult<u32> {
        let d = &*self.dev;
        let m = a.meta();
        if m.deg != 1 {
            return Err(PyValueError::new_err("export_level: a degree-1 ciphertext (realize it first)"));
        }
        let chain = &d.ctx.chain;
        let read = |top: usize| if top >= 3 { 4 } else if top == 2 && chain.lone_top().is_some() { 3 } else { chain.level_unit };
        let rows = d.ctx.top_of(m.level).map_err(gerr)? + 1;
        let keep = read(rows - 1).min(rows);
        let cap = |top: usize| chain.q[..read(top).min(top + 1)].iter().map(|&p| (p as f64).log2()).sum::<f64>();
        let need = bound.map(|b| (4.0 * b * m.nf).log2());
        Ok((m.level..=d.ctx.bottom_level())
            .filter(|&l| d.ctx.is_live_level(l))
            .filter(|&l| {
                let top = d.ctx.top_of(l).unwrap_or(0);
                top + 1 >= keep || need.is_some_and(|n| cap(top) >= n)
            })
            .max()
            .unwrap_or(m.level))
    }

    /// In place: stamp a reduction output's slot period (pack tag).
    fn tag_reduce(&self, a: &Bound<'_, PyCt>, stride: i64) -> PyResult<()> {
        let mut am = a.borrow_mut();
        let m = self.dev.sh.tag_reduce(&am.meta(), stride).out;
        am.ct_mut()?.meta = m;
        Ok(())
    }

    /// The (level, degree) a plaintext must carry to meet `a` with no forced rescale.
    fn encode_like_level(&self, a: PyRef<'_, PyCt>) -> (u32, u8) {
        (self.pt_meta(&a.meta()).level, 1)
    }

    // ── bootstrap family ──────────────────────────────────────────────────────────────────────────────────────────

    /// In place: refresh `ct` on `route` (dense by default). NotImplemented without `debug_refresh` (module doc).
    #[pyo3(signature = (ct, route=None))]
    fn bootstrap(&mut self, py: Python<'_>, ct: &Bound<'_, PyCt>, route: Option<PyRoute>) -> PyResult<()> {
        let r = route.map(|r| r.0).unwrap_or_else(Route::dense);
        let mut c = ct.borrow_mut();
        self.refresh_route(py, &mut c, r, "bootstrap")
    }

    /// In place: refresh iff the (effective, when `account_pending_rescale`) level is past `level_threshold`.
    #[pyo3(signature = (ct, level_threshold, account_pending_rescale=false))]
    fn bootstrap_hint(&mut self, py: Python<'_>, ct: &Bound<'_, PyCt>, level_threshold: u32, account_pending_rescale: bool) -> PyResult<()> {
        let mut c = ct.borrow_mut();
        let route = Route::dense();
        let h = self.dev.sh.hint(&c.meta(), level_threshold, account_pending_rescale, &route).map_err(|e| gerr(e.into()))?;
        if h.fired {
            self.refresh_to(py, &mut c, h.recipe.out, "bootstrap_hint", |_| {})?;
        }
        Ok(())
    }

    /// In place: the reactive refresh, only if `ct` is at or past `level_limit` (and not suppressed).
    fn maybe_bootstrap(&mut self, py: Python<'_>, ct: &Bound<'_, PyCt>) -> PyResult<()> {
        let mut c = ct.borrow_mut();
        if self.auto_bts_suppressed || c.meta().level < self.dev.level_limit() {
            return Ok(());
        }
        self.refresh_route(py, &mut c, Route::dense(), "maybe_bootstrap")
    }

    /// The sparse slot count a fold for `s_wanted` runs at (the eager session has no sparse routes: the full count).
    fn fold_slots_for(&self, s_wanted: usize) -> usize {
        let _ = s_wanted;
        self.dev.slots()
    }

    /// In place: the sparse refresh finishing a ladder stopped at stride `s` (class sums over the slots/s copies,
    /// divided by `n_live`). NotImplemented without `debug_refresh`.
    #[pyo3(signature = (ct, s, n_live, prescale=1.0))]
    fn fold_bootstrap(&mut self, py: Python<'_>, ct: &Bound<'_, PyCt>, s: usize, n_live: u32, prescale: f64) -> PyResult<()> {
        let mut c = ct.borrow_mut();
        let land = self.dev.sh.fold_bootstrap(&c.meta(), s as u32, n_live, prescale).map_err(|e| gerr(e.into()))?.out;
        let total = self.dev.slots();
        if s == 0 || total % s != 0 {
            return Err(PyValueError::new_err(format!("fold_bootstrap: s = {s} does not divide {total} slots")));
        }
        self.refresh_to(py, &mut c, land, "fold_bootstrap", |v| {
            let mut x: Vec<Complex> = v.iter().map(|&z| z * prescale).collect();
            let mut gap = s;
            while gap < total {
                let y: Vec<Complex> = (0..total).map(|i| x[i] + x[(i + gap) % total]).collect();
                x = y;
                gap *= 2;
            }
            *v = x.into_iter().map(|z| z * (1.0 / n_live as f64 / prescale)).collect();
        })
    }


    // ── plaintext operands ────────────────────────────────────────────────────────────────────────────────────────

    /// `a * values` (encoded at `a`'s level at every call).
    fn mult_pt(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, values: &Bound<'_, PyAny>) -> PyResult<PyCt> {
        self.pt_values_op(py, &a, values, false)
    }
    fn add_pt(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, values: &Bound<'_, PyAny>) -> PyResult<PyCt> {
        self.pt_values_op(py, &a, values, true)
    }

    /// `a * (re + i im)`: a plaintext product with a constant vector (costs a level like a mask).
    fn mult_const(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, re: f64, im: f64) -> PyResult<PyCt> {
        let c = if self.dev.complex { Complex::new(re, im) } else { Complex::new(re, 0.0) };
        let name = format!("__const:{re:e}:{im:e}");
        let v = vec![c; self.dev.slots()];
        self.named_op(py, &a, &name, Some(v), true, false)
    }

    /// Register the named plaintext `name` (host values; encoded per level on first use).
    #[pyo3(signature = (name, values, level=0, deg=1))]
    fn set_slot_pt(&mut self, py: Python<'_>, name: &str, values: &Bound<'_, PyAny>, level: u32, deg: u8) -> PyResult<()> {
        let _ = (level, deg);
        let v = self.values(py, values)?;
        let mut st = self.dev.st.borrow_mut();
        st.named.insert(name.to_string(), Named { values: v, levels: BTreeSet::new() });
        Ok(())
    }
    fn has_slot_pt(&self, name: &str) -> bool {
        self.dev.st.borrow().named.contains_key(name)
    }
    fn mult_slot_pt(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, name: &str) -> PyResult<PyCt> {
        self.named_op(py, &a, name, None, false, false)
    }
    fn add_slot_pt(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, name: &str) -> PyResult<PyCt> {
        self.named_op(py, &a, name, None, false, true)
    }
    fn mult_slot_pt_many(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, names: Vec<String>) -> PyResult<Vec<PyCt>> {
        names.iter().map(|n| self.named_op(py, &a, n, None, false, false)).collect()
    }
    /// Named plaintexts with `prefix` (their encodings are made on use).
    fn load_slot_pts(&self, prefix: &str) -> usize {
        self.dev.st.borrow().named.keys().filter(|k| k.starts_with(prefix)).count()
    }
    /// Drop the device encodings of the named plaintexts with `prefix` (host values stay).
    fn evict_slot_pts(&self, prefix: &str) -> PyResult<usize> {
        let mut st = self.dev.st.borrow_mut();
        let State { named, pts, ex, .. } = &mut *st;
        let mut n = 0;
        for (k, v) in named.iter_mut().filter(|(k, _)| k.starts_with(prefix)) {
            for &l in &v.levels {
                pts.evict(ex, &PtKey::new(k.clone(), l, PtForm::Eval)).map_err(gerr)?;
            }
            v.levels.clear();
            n += 1;
        }
        Ok(n)
    }
    /// Forget the named plaintexts with `prefix` (device encodings and host values).
    fn drop_slot_pts(&self, prefix: &str) -> PyResult<usize> {
        let n = self.evict_slot_pts(prefix)?;
        self.dev.st.borrow_mut().named.retain(|k, _| !k.starts_with(prefix));
        Ok(n)
    }

    /// `a * values` through the encode cache (keyed by `tag` and `a`'s level; encoded on a miss).
    #[pyo3(signature = (a, tag, values, tagged=true))]
    fn mult_cached(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, tag: &str, values: &Bound<'_, PyAny>, tagged: bool) -> PyResult<PyCt> {
        let _ = tagged;
        let v = self.cached_values(py, tag, values)?;
        self.named_op(py, &a, tag, v, true, false)
    }
    #[pyo3(signature = (a, tag, values, tagged=true))]
    fn add_cached(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, tag: &str, values: &Bound<'_, PyAny>, tagged: bool) -> PyResult<PyCt> {
        let _ = tagged;
        let v = self.cached_values(py, tag, values)?;
        self.named_op(py, &a, tag, v, true, true)
    }
    fn mult_cached_many(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, tags: Vec<String>, values: Vec<Bound<'_, PyAny>>) -> PyResult<Vec<PyCt>> {
        let mut out = Vec::with_capacity(tags.len());
        for (t, v) in tags.iter().zip(&values) {
            let vv = self.cached_values(py, t, v)?;
            out.push(self.named_op(py, &a, t, vv, true, false)?);
        }
        Ok(out)
    }
    /// Encode `values` under `tag` at `level` now (synchronously, on the device).
    fn prime_pt(&mut self, py: Python<'_>, tag: &str, values: &Bound<'_, PyAny>, level: u32) -> PyResult<()> {
        let v = self.values(py, values)?;
        let d = self.dev.clone();
        let mut st = d.st.borrow_mut();
        let key = PtKey::new(tag, level, PtForm::Eval);
        st.cached.entry(tag.to_string()).or_insert_with(|| Named { values: v.clone(), levels: BTreeSet::new() }).levels.insert(level);
        Self::ensure_pt(&mut st, &d, &key, &v, false)?;
        Ok(())
    }
    /// Encode `[(tag, level, values)]` on the host workers and upload them on the copy lane; `adopt_pts(handle)`
    /// joins them into the compute lane.
    fn stage_pts(&mut self, py: Python<'_>, items: Vec<(String, u32, Bound<'_, PyAny>)>) -> PyResult<StageHandle> {
        let d = self.dev.clone();
        let mut work = Vec::with_capacity(items.len());
        for (tag, level, v) in &items {
            let values = self.values(py, v)?;
            work.push(StageItem {
                key: PtKey::new(tag.clone(), *level, PtForm::Eval),
                values: StageValues::Slots { values, slots: d.slots(), payload: d.payload() },
                deg: 1,
                scale: None,
            });
        }
        let mut st = d.st.borrow_mut();
        for it in &work {
            if let StageValues::Slots { values, .. } = &it.values {
                st.cached.entry(it.key.name.clone()).or_insert_with(|| Named { values: values.clone(), levels: BTreeSet::new() }).levels.insert(it.key.level);
            }
        }
        let State { pts, ex, .. } = &mut *st;
        nogil(py, || pts.stage(ex, &d.sh, &work)).map_err(gerr)?;
        Ok(StageHandle { keys: work.into_iter().map(|w| w.key).collect() })
    }
    /// Join a `stage_pts` handle; returns the number adopted.
    fn adopt_pts(&self, handle: &StageHandle) -> PyResult<usize> {
        let d = &*self.dev;
        let mut st = d.st.borrow_mut();
        let State { pts, ex, .. } = &mut *st;
        let keys: Vec<PtKey> = handle.keys.iter().filter(|k| pts.has(k)).cloned().collect();
        pts.adopt(&d.ctx, ex, &keys).map_err(gerr)?;
        Ok(keys.len())
    }
    /// Evict every level of each cached `tag`; returns the number of plaintexts freed.
    fn erase_pts(&self, tags: Vec<String>) -> PyResult<usize> {
        let mut st = self.dev.st.borrow_mut();
        let State { cached, pts, ex, .. } = &mut *st;
        let mut n = 0;
        for t in &tags {
            if let Some(e) = cached.remove(t) {
                for l in e.levels {
                    if pts.evict(ex, &PtKey::new(t.clone(), l, PtForm::Eval)).map_err(gerr)? {
                        n += 1;
                    }
                }
            }
        }
        Ok(n)
    }
    fn enc_cache_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let st = self.dev.st.borrow();
        let d = PyDict::new(py);
        d.set_item("size", st.cached.values().map(|e| e.levels.len()).sum::<usize>())?;
        d.set_item("hits", st.enc_hits)?;
        d.set_item("misses", st.enc_misses)?;
        d.set_item("strict_misses", 0)?;
        Ok(d)
    }

    /// `sum_i cts[i] * vecs[i]`, each plaintext encoded on the device at its ciphertext's level (the loop's
    /// bookkeeping: product, then add; fused accumulation where no term needs an adjustment).
    fn mult_pt_sum(&mut self, py: Python<'_>, cts: Vec<PyRef<'_, PyCt>>, vecs: &Bound<'_, PyAny>) -> PyResult<PyCt> {
        let mut terms = Vec::with_capacity(cts.len());
        for v in vecs.try_iter()? {
            terms.push(Payload2Owned::Slots(self.values(py, &v?)?));
        }
        self.sum_terms(py, &cts, terms)
    }
    /// `mult_pt_sum` from the plaintexts' coefficient rows (`layout.coeff_rows`: values / scale per coefficient),
    /// encoded without an FFT. `tags` (pack-tag fields) are not needed eagerly.
    fn mult_coeff_sum(&mut self, py: Python<'_>, cts: Vec<PyRef<'_, PyCt>>, rows: &Bound<'_, PyAny>, tags: &Bound<'_, PyAny>) -> PyResult<PyCt> {
        let _ = tags;
        let r = self.rows_f64(py, rows)?;
        let terms = r.into_iter().take(cts.len()).map(Payload2Owned::Coeffs).collect();
        self.sum_terms(py, &cts, terms)
    }

    /// Encode coefficient rows (as `mult_coeff_sum`'s) once into the plaintext store, row i as `name#i` at `level`
    /// (an earlier batch of that name rewritten in place), for `mult_coeff_sum_stored`; returns the row count. The
    /// store needs a slot per row (`Session(pt_slots=...)`).
    fn store_coeff_pts(&mut self, py: Python<'_>, name: &str, rows: &Bound<'_, PyAny>, level: u32) -> PyResult<usize> {
        let r = self.rows_f64(py, rows)?;
        let keys: Vec<PtKey> = (0..r.len()).map(|i| PtKey::new(format!("{name}#{i}"), level, PtForm::Eval)).collect();
        let d = self.dev.clone();
        let mut st = d.st.borrow_mut();
        let State { pts, ex, .. } = &mut *st;
        nogil(py, || pts.encode_coeffs_many(&d.ctx, ex, &d.sh, &keys, &r)).map_err(gerr)?;
        Ok(keys.len())
    }
    /// `store_coeff_pts` of exact integer coefficients (int64 rows: the plaintexts' coefficients at the level's scaling
    /// factor, no rounding), rows `start..` of `name`: e.g. a batch at a time as the rows become ready.
    #[pyo3(signature = (name, ints, level, start=0))]
    fn store_int_pts(&mut self, py: Python<'_>, name: &str, ints: &Bound<'_, PyAny>, level: u32, start: usize) -> PyResult<usize> {
        let np = self.numpy(py)?;
        let arr = np.call_method1("ascontiguousarray", (ints, "int64"))?;
        let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
        if shape.len() != 2 {
            return Err(PyValueError::new_err(format!("expected a 2-D array, got shape {shape:?}")));
        }
        let v = PyBuffer::<i64>::get(&arr)?.to_vec(py)?;
        let rows: Vec<&[i64]> = v.chunks(shape[1].max(1)).collect();
        let keys: Vec<PtKey> = (start..start + rows.len()).map(|i| PtKey::new(format!("{name}#{i}"), level, PtForm::Eval)).collect();
        let d = self.dev.clone();
        let mut st = d.st.borrow_mut();
        let State { pts, ex, .. } = &mut *st;
        nogil(py, || pts.encode_ints_many(&d.ctx, ex, &d.sh, &keys, &rows, None)).map_err(gerr)?;
        Ok(keys.len())
    }
    /// `mult_coeff_sum` over the rows `store_coeff_pts` keeps as `name`: term i is `cts[i]` times row i, stored at the
    /// ciphertexts' plaintext level.
    fn mult_coeff_sum_stored(&mut self, py: Python<'_>, cts: Vec<PyRef<'_, PyCt>>, name: &str) -> PyResult<PyCt> {
        let mut out: Option<PyCt> = None;
        for (i, c) in cts.iter().enumerate() {
            self.same_session(c)?;
            let key = PtKey::new(format!("{name}#{i}"), self.pt_meta(&c.meta()).level, PtForm::Eval);
            if !self.dev.st.borrow().pts.has(&key) {
                return Err(PyKeyError::new_err(format!("no stored plaintext '{}' at level {} (store_coeff_pts)", key.name, key.level)));
            }
            self.sum_term(&mut out, c, &key)?;
        }
        let mut o = out.ok_or_else(|| rt_err("empty sum"))?;
        self.reactive(py, &mut o)?;
        Ok(o)
    }

    // ── data plane ────────────────────────────────────────────────────────────────────────────────────────────────

    /// Fresh encryption of `values` (slot vector) at `level` (degree `deg`). Tests and public-value inputs.
    #[pyo3(signature = (values, level, deg=1))]
    fn encrypt(&mut self, py: Python<'_>, values: &Bound<'_, PyAny>, level: u32, deg: u8) -> PyResult<PyCt> {
        let v = self.values(py, values)?;
        if v.len() > self.dev.slots() {
            return Err(PyValueError::new_err(format!("{} values exceed {} slots", v.len(), self.dev.slots())));
        }
        let meta = self.fresh_meta(level, deg)?;
        self.encrypt_meta(py, &v, meta)
    }

    /// `encrypt` of several slot vectors (`metas[j] = (level, deg)`), the same ciphertexts as `encrypt` one after
    /// another: the errors drawn from the session's stream in that order (one vector per ciphertext), beside the
    /// encodings, which run in parallel; the rows of m + e in parallel; the uploads, NTTs and kernels in order (one
    /// nonce each). A session without the secret (public-key encryption) encrypts them one at a time.
    fn encrypt_many(&mut self, py: Python<'_>, values: Vec<Bound<'_, PyAny>>, metas: Vec<(u32, u8)>) -> PyResult<Vec<PyCt>> {
        use rayon::prelude::*;
        if values.len() != metas.len() {
            return Err(PyValueError::new_err(format!("encrypt_many: {} vectors, {} metas", values.len(), metas.len())));
        }
        let vs: Vec<Vec<Complex>> = values.iter().map(|x| self.values(py, x)).collect::<PyResult<_>>()?;
        if let Some(v) = vs.iter().find(|v| v.len() > self.dev.slots()) {
            return Err(PyValueError::new_err(format!("{} values exceed {} slots", v.len(), self.dev.slots())));
        }
        let ms: Vec<CtMeta> = metas.iter().map(|&(l, g)| self.fresh_meta(l, g)).collect::<PyResult<_>>()?;
        if self.dev.st.borrow().secret.is_none() {
            return vs.iter().zip(&ms).map(|(v, &m)| self.encrypt_meta(py, v, m)).collect();
        }
        let mut outs: Vec<PyCt> = ms.iter().map(|&m| self.new_ct(m)).collect::<PyResult<_>>()?;
        let mut oms: Vec<&mut Ct<'static, W>> = outs.iter_mut().map(|o| o.ct_mut()).collect::<PyResult<_>>()?;
        let d = &*self.dev;
        let payload = d.payload();
        let mut st = d.st.borrow_mut();
        let State { enc, ex, secret, prng, pts, .. } = &mut *st;
        let sec = secret.as_ref().ok_or_else(|| PyRuntimeError::new_err("encrypt_many: no secret"))?;
        nogil(py, || -> pc_gpu::Result<()> {
            let n = d.ctx.lay.n;
            let primes = d.ctx.chain.primes();
            let tops: Vec<usize> = ms.iter().map(|m| d.ctx.top_of(m.level)).collect::<pc_gpu::Result<_>>()?;
            let host = pts.enc.host();
            let g = enc.gauss();
            let (rows, errs) = rayon::join(
                || {
                    vs.par_iter()
                        .zip(&ms)
                        .zip(&tops)
                        .map(|((v, m), &t)| host.encode_slots(v, m.slots as usize, t, payload, m.nf))
                        .collect::<pc_core::error::Result<Vec<_>>>()
                },
                || vs.iter().map(|_| g.sample_vec(prng, n)).collect::<Vec<_>>(),
            );
            let rows = rows?;
            let h: Vec<Vec<W>> = rows
                .par_iter()
                .zip(&errs)
                .zip(&tops)
                .map(|((r, e), &t)| pc_gpu::encrypt::Encryptor::<W>::noisy_rows_of(&primes, n, t + 1, Some(r), e))
                .collect();
            for ((x, &m), om) in h.into_iter().zip(&ms).zip(oms.iter_mut()) {
                enc.encrypt_sk_rows(&d.ctx, &ex.compute, &sec.secret, std::slice::from_ref(&x), m, om)?;
            }
            Ok(())
        })
        .map_err(gerr)?;
        drop(oms);
        Ok(outs)
    }

    /// One token's features `x` (<= dim) at slots i*t (t = slots / hidDim), at the bootstrap output level.
    fn encode_token_input(&mut self, py: Python<'_>, x: &Bound<'_, PyAny>) -> PyResult<PyCt> {
        let v = self.values(py, x)?;
        if v.len() > self.dev.geometry.dim {
            return Err(PyValueError::new_err(format!("encode_token_input: {} features > dim {}", v.len(), self.dev.geometry.dim)));
        }
        let rows = vec![v];
        self.pack_rows(py, &rows, self.dev.bts_out())
    }

    /// Tokens `rows[tok]` (features <= dim each) at slots i*t + tok, at `level`.
    #[pyo3(signature = (rows, level=0))]
    fn pack_tokens(&mut self, py: Python<'_>, rows: &Bound<'_, PyAny>, level: u32) -> PyResult<PyCt> {
        let r: Vec<Vec<Complex>> = rows.try_iter()?.map(|x| self.values(py, &x?)).collect::<PyResult<_>>()?;
        self.pack_rows(py, &r, level)
    }

    /// The prefill input: `pack_tokens` at the bootstrap output level.
    fn encode_prefill_input(&mut self, py: Python<'_>, rows: &Bound<'_, PyAny>) -> PyResult<PyCt> {
        let l = self.dev.bts_out();
        self.pack_tokens(py, rows, l)
    }

    /// Real parts of every slot (float64).
    fn decrypt_slots(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>) -> PyResult<Py<PyAny>> {
        let v = self.decrypt_values(py, &a)?;
        let re: Vec<f64> = v.iter().map(|c| c.re).collect();
        self.np_f64(py, &re)
    }
    fn decrypt_slots_complex(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>) -> PyResult<Py<PyAny>> {
        let v = self.decrypt_values(py, &a)?;
        self.np_c128(py, &v)
    }
    /// One token's features (slots i*t, i < dim).
    fn decode_token_output(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>) -> PyResult<Py<PyAny>> {
        let v = self.decrypt_values(py, &a)?;
        let g = &self.dev.geometry;
        let t = self.dev.slots() / g.hid.max(1);
        let out: Vec<f64> = (0..g.dim).map(|i| v[i * t].re).collect();
        self.np_f64(py, &out)
    }
    /// `layout.decode_linear_output` of the decrypted real slots.
    fn decode_linear_output(&mut self, py: Python<'_>, a: PyRef<'_, PyCt>, d_in: usize, d_out: usize) -> PyResult<Py<PyAny>> {
        let slots = self.decrypt_slots(py, a)?;
        let f = py.import("perseus.impl.layout")?.getattr("decode_linear_output")?;
        Ok(f.call1((slots, self.dev.slots(), d_in, d_out))?.unbind())
    }

    /// Coefficient residues of the live limbs: {"c0", "c1": (limbs, N) uint64, "moduli", "level" (top limb),
    /// "noise_level", "noise_factor"} (perseus `bts.export_limbs`).
    fn export_limbs<'py>(&mut self, py: Python<'py>, a: PyRef<'_, PyCt>) -> PyResult<Bound<'py, PyDict>> {
        self.same_session(&a)?;
        let l = {
            let d = &*self.dev;
            let mut st = d.st.borrow_mut();
            let State { ex, .. } = &mut *st;
            let c = a.ct()?;
            nogil(py, || pc_gpu::limbs::export_limbs(&d.ctx, ex, c, 0)).map_err(gerr)?
        };
        let out = PyDict::new(py);
        out.set_item("c0", self.np_u64_2d(py, &l.c[0])?)?;
        out.set_item("c1", self.np_u64_2d(py, &l.c[1])?)?;
        out.set_item("moduli", PyList::new(py, &l.moduli)?)?;
        out.set_item("level", l.level)?;
        out.set_item("noise_level", l.noise_level)?;
        out.set_item("noise_factor", l.noise_factor)?;
        Ok(out)
    }
    /// Overwrite `a` (at its current level) from coefficient residues (`export_limbs`' inverse).
    fn import_limbs(&self, py: Python<'_>, a: &Bound<'_, PyCt>, c0: &Bound<'_, PyAny>, c1: &Bound<'_, PyAny>, noise_factor: f64, noise_level: u8) -> PyResult<()> {
        let mut am = a.borrow_mut();
        self.same_session(&am)?;
        let d = &*self.dev;
        let n = d.n();
        let mut parts: [Vec<Vec<W>>; 2] = [Vec::new(), Vec::new()];
        for (p, src) in parts.iter_mut().zip([c0, c1]) {
            let v = PyBuffer::<u64>::get(src)?.to_vec(py)?;
            *p = v.chunks(n).map(|r| r.iter().map(|&x| x as W).collect()).collect();
        }
        let c = am.ct_mut()?;
        let top = c.top(d.ctx.shape).map_err(gerr)?;
        let l = pc_gpu::limbs::Limbs { c: parts, moduli: d.ctx.chain.q[..=top].to_vec(), level: top, noise_level, noise_factor };
        let mut st = d.st.borrow_mut();
        let State { ex, .. } = &mut *st;
        pc_gpu::limbs::import_limbs(&d.ctx, ex, c, 0, &l).map_err(gerr)
    }

    /// Host wait for every op issued so far (tests, timing).
    fn device_sync(&self, py: Python<'_>) -> PyResult<()> {
        let st = self.dev.st.borrow();
        nogil(py, || st.ex.compute.sync()).map_err(cuda)
    }
    /// (free, total) device bytes.
    fn mem_info(&self) -> PyResult<(usize, usize)> {
        self.dev.device.mem_info().map_err(cuda)
    }
    /// Free ciphertext pool slots.
    fn pool_free(&self) -> usize {
        self.dev.pool.free(1).unwrap_or(0)
    }
}

impl PyFhe {
    fn cached_values(&mut self, py: Python<'_>, tag: &str, values: &Bound<'_, PyAny>) -> PyResult<Option<Vec<Complex>>> {
        if self.dev.st.borrow().cached.contains_key(tag) {
            return Ok(None);
        }
        Ok(Some(self.values(py, values)?))
    }

    fn pack_rows(&mut self, py: Python<'_>, rows: &[Vec<Complex>], level: u32) -> PyResult<PyCt> {
        let d = &*self.dev;
        let g = &d.geometry;
        let slots = d.slots();
        let t = slots / g.hid.max(1);
        if rows.len() > t {
            return Err(PyValueError::new_err(format!("{} tokens > {t} token lanes", rows.len())));
        }
        let mut v = vec![Complex::default(); slots];
        for (tok, r) in rows.iter().enumerate() {
            for (i, x) in r.iter().take(g.dim).enumerate() {
                v[i * t + tok] = Complex::new(x.re, 0.0);
            }
        }
        let meta = self.fresh_meta(level, 1)?;
        self.encrypt_meta(py, &v, meta)
    }
}

impl crate::session::Groups {
    /// A group for a step-0 rotation (a copy; any group works).
    fn relin_or_all(&self) -> &pc_gpu::ks::KeyGroup<'static> {
        self.all.as_ref().unwrap_or(&self.relin)
    }
}

// ── module-level data plane (perseus `_core.*(inf, ...)` functions) ──────────────────────────────────────────────

#[pyfunction]
fn encode_token_input(inf: &Bound<'_, PyAny>, x: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(inf.call_method1("encode_token_input", (x,))?.unbind())
}
#[pyfunction]
#[pyo3(signature = (inf, rows, target_level=0))]
fn pack_tokens(inf: &Bound<'_, PyAny>, rows: &Bound<'_, PyAny>, target_level: u32) -> PyResult<Py<PyAny>> {
    Ok(inf.call_method1("pack_tokens", (rows, target_level))?.unbind())
}
#[pyfunction]
fn encode_prefill_input(inf: &Bound<'_, PyAny>, rows: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(inf.call_method1("encode_prefill_input", (rows,))?.unbind())
}
#[pyfunction]
fn decrypt_slots(inf: &Bound<'_, PyAny>, a: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(inf.call_method1("decrypt_slots", (a,))?.unbind())
}
#[pyfunction]
fn decrypt_slots_complex(inf: &Bound<'_, PyAny>, a: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(inf.call_method1("decrypt_slots_complex", (a,))?.unbind())
}
#[pyfunction]
fn decode_token_output(inf: &Bound<'_, PyAny>, a: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(inf.call_method1("decode_token_output", (a,))?.unbind())
}
#[pyfunction]
fn decode_linear_output(inf: &Bound<'_, PyAny>, a: &Bound<'_, PyAny>, d_in: usize, d_out: usize) -> PyResult<Py<PyAny>> {
    Ok(inf.call_method1("decode_linear_output", (a, d_in, d_out))?.unbind())
}
#[pyfunction]
fn realize_pending_rescale(inf: &Bound<'_, PyAny>, a: &Bound<'_, PyAny>) -> PyResult<()> {
    inf.call_method1("realize", (a,))?;
    Ok(())
}
#[pyfunction]
fn export_limbs(inf: &Bound<'_, PyAny>, a: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    Ok(inf.call_method1("export_limbs", (a,))?.unbind())
}
#[pyfunction]
fn import_limbs(inf: &Bound<'_, PyAny>, a: &Bound<'_, PyAny>, c0: &Bound<'_, PyAny>, c1: &Bound<'_, PyAny>, noise_factor: f64, noise_level: u8) -> PyResult<()> {
    inf.call_method1("import_limbs", (a, c0, c1, noise_factor, noise_level))?;
    Ok(())
}
#[pyfunction]
fn block_scope(b: i64) -> String {
    format!("block_{b}.")
}
#[pyfunction]
fn reset_graph_runtime(_inf: &Bound<'_, PyAny>) {}
#[pyfunction]
fn begin_subgraph_capture(_inf: &Bound<'_, PyAny>, _b: i64) -> bool {
    false
}
#[pyfunction]
fn end_subgraph_capture(_inf: &Bound<'_, PyAny>, _b: i64) {}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyFhe>()?;
    m.add_class::<PyCt>()?;
    m.add_class::<PySize>()?;
    m.add_class::<NullScope>()?;
    m.add_class::<SuppressScope>()?;
    m.add_class::<StageHandle>()?;
    m.add_function(wrap_pyfunction!(encode_token_input, m)?)?;
    m.add_function(wrap_pyfunction!(pack_tokens, m)?)?;
    m.add_function(wrap_pyfunction!(encode_prefill_input, m)?)?;
    m.add_function(wrap_pyfunction!(decrypt_slots, m)?)?;
    m.add_function(wrap_pyfunction!(decrypt_slots_complex, m)?)?;
    m.add_function(wrap_pyfunction!(decode_token_output, m)?)?;
    m.add_function(wrap_pyfunction!(decode_linear_output, m)?)?;
    m.add_function(wrap_pyfunction!(realize_pending_rescale, m)?)?;
    m.add_function(wrap_pyfunction!(export_limbs, m)?)?;
    m.add_function(wrap_pyfunction!(import_limbs, m)?)?;
    m.add_function(wrap_pyfunction!(block_scope, m)?)?;
    m.add_function(wrap_pyfunction!(reset_graph_runtime, m)?)?;
    m.add_function(wrap_pyfunction!(begin_subgraph_capture, m)?)?;
    m.add_function(wrap_pyfunction!(end_subgraph_capture, m)?)?;
    Ok(())
}
