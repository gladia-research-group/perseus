//! `Program` (pc-program) for Python: compile a captured graph against its plan, inspect it, bind it to a session's
//! runtime and run it (the planned mode of `impl/driver.py`).
//!
//! A `Program` is the CUDA-free compile result. `bind(session, store)` (before `Session.complete_setup`) carves its
//! ciphertext slots and key groups in the session's arena and resolves its plaintexts in the session's `PtStore`;
//! the bound block lives in the session (`Planned::bounds`), the Python object keeps its index. `run` executes the
//! whole block in Rust with the GIL released: the dynamic steps (per-position scalars and rotations the driver set
//! with `set_scalar` / `set_rotation`) eagerly, every static segment between them as a captured CUDA graph after the
//! first run (`exec.use_graphs`), then the KV links (cache outputs -> cache inputs for the next token).
use crate::session::{gerr, nogil, Dev, State, W};
use pc_gpu::Ct;
use pc_program::bind::BindEnv;
use pc_program::replay::{copy_ct, Rt, Served};
use pc_program::compile::{compile_dir, CompileOpts};
use pc_program::program::{PtForm, SiteKind};
use pc_program::{Kind, Program};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;
use std::path::Path;

pub(crate) fn perr(e: pc_program::Error) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

/// One compiled block program; `bound` = its index in the session's bound blocks once `bind` ran.
#[pyclass(name = "Program", module = "perseus._pc", unsendable)]
pub struct PyProgram {
    pub(crate) prog: Program,
    /// The plan's runtime Shadow (`compile::runtime_shadow`: the landings the replay's refreshes take).
    pub(crate) sh_cfg: Option<pc_shadow::ShadowConfig>,
    pub(crate) bound: Option<(std::rc::Rc<crate::session::Dev>, usize)>,
}

impl PyProgram {
    pub(crate) fn bound_index(&self) -> PyResult<usize> {
        self.bound.as_ref().map(|b| b.1).ok_or_else(|| PyRuntimeError::new_err(format!("{}: not bound (Program.bind)", self.prog.block)))
    }
    fn dev(&self) -> PyResult<std::rc::Rc<Dev>> {
        self.bound.as_ref().map(|b| b.0.clone()).ok_or_else(|| PyRuntimeError::new_err(format!("{}: not bound (Program.bind)", self.prog.block)))
    }
}

/// One input of `Program.run`.
enum In<'p> {
    Reg(usize),
    Ct(&'p Ct<'static, W>),
    Zero,
}

fn meta_t(m: &pc_shadow::CtMeta) -> (u32, u8, f64) {
    (m.level, m.deg, m.nf)
}

/// The graph name of a var (`v_12~pre` -> `v_12`).
pub(crate) fn base_name(n: &str) -> &str {
    n.split('~').next().unwrap_or(n)
}

/// The runtime Shadow config of each block of `plan_dir` ({label: config}; `only`: that label alone).
fn shadow_cfgs(plan_dir: &str, only: Option<&str>) -> PyResult<BTreeMap<String, pc_shadow::ShadowConfig>> {
    let pdir = pc_program::plan::PlanDir::open(plan_dir).map_err(perr)?;
    let plan_cfg = pdir.plan_config().map_err(perr)?;
    let mut out = BTreeMap::new();
    for (b, v, path) in &pdir.blocks {
        let label = match v {
            Some(v) => format!("block_{b}_{v}"),
            None => format!("block_{b}"),
        };
        if only.is_some_and(|o| o != label) {
            continue;
        }
        let bp = pc_program::plan::BlockPlan::load(path).map_err(perr)?;
        let cfg = pdir.config(&bp).map_err(perr)?;
        let sh = pc_program::compile::runtime_shadow(&cfg, &plan_cfg, bp.file.rules.bootstrap_level).map_err(perr)?;
        out.insert(label, sh.cfg.clone());
    }
    Ok(out)
}

#[pymethods]
impl PyProgram {
    /// Compile every block of `plan_dir` against `graph_dir` (`compile_dir`: each block entered at the previous
    /// block's compiled exit). Returns {label: Program} ("block_<b>", "block_<b>_<variant>"). `config`: the session
    /// Config; every load-bearing field a block plan's stamp sets must match it (the contract check; None = skip).
    /// `blocks`: labels to keep (None = all). A block whose compile check fails raises listing the errors, unless
    /// `keep_going`. `live_out` {label: [names]}: final states kept as outputs (K/V states); `input_metas` {label:
    /// {name: (level, deg)}}: the entry state of inputs the driver knows. `schedule`: "program" (the capture's order,
    /// siblings hoisted), "siblings" (the capture's order with the siblings of rotate_sums and dense refreshes pulled
    /// forward with what they wait for: K-batched key switches and refreshes, a few more live ciphertexts) or
    /// "lockstep" (independent chains advance together: more K-batched refreshes, many more live ciphertexts).
    #[staticmethod]
    /// `routes_built`: the sparse routes the runtime holds while these blocks run (SM_PERIODIC=2: a planned refresh
    /// of a value whose period outgrew its planned slot count takes the smallest built route its period allows).
    /// `dense_fallback`: a refresh whose value outgrew every built sparse route runs dense.
    #[pyo3(signature = (graph_dir, plan_dir, config=None, blocks=None, keep_going=false, no_batch=false, live_out=None, input_metas=None, schedule="program", cf_free=false, routes_built=None, dense_fallback=false))]
    #[allow(clippy::too_many_arguments)]
    fn compile(py: Python<'_>, graph_dir: &str, plan_dir: &str, config: Option<&crate::config::PyConfig>, blocks: Option<Vec<String>>, keep_going: bool, no_batch: bool, live_out: Option<BTreeMap<String, Vec<String>>>, input_metas: Option<BTreeMap<String, BTreeMap<String, (u32, u8)>>>, schedule: &str, cf_free: bool, routes_built: Option<Vec<u32>>, dense_fallback: bool) -> PyResult<Py<PyDict>> {
        let schedule = match schedule {
            "program" => pc_program::compile::batch::Schedule::Program,
            "lockstep" => pc_program::compile::batch::Schedule::Lockstep,
            "siblings" => pc_program::compile::batch::Schedule::Siblings,
            x => return Err(PyValueError::new_err(format!("Program.compile(schedule={x:?}): program | siblings | lockstep"))),
        };
        let opts = CompileOpts { keep_going, no_batch, live_out: live_out.unwrap_or_default(), input_metas: input_metas.unwrap_or_default(), schedule, batch_cf_free: cf_free, routes_built: routes_built.unwrap_or_default(), dense_fallback, ..CompileOpts::default() };
        let (gd, pd) = (graph_dir.to_string(), plan_dir.to_string());
        let dc = nogil(py, || compile_dir(Path::new(&pd), Path::new(&gd), &opts)).map_err(perr)?;
        if let Some(cfg) = config {
            let pdir = pc_program::plan::PlanDir::open(plan_dir).map_err(perr)?;
            let want = cfg.0.load_bearing();
            let mut bad = vec![];
            for (b, v, path) in &pdir.blocks {
                let bp = pc_program::plan::BlockPlan::load(path).map_err(perr)?;
                let stamp = pdir.config(&bp).map_err(perr)?.load_bearing();
                let (a, s) = (serde_json::to_value(&want).map_err(|e| PyValueError::new_err(e.to_string()))?, serde_json::to_value(&stamp).map_err(|e| PyValueError::new_err(e.to_string()))?);
                let diff = json_diff(&a, &s);
                if !diff.is_empty() {
                    bad.push(format!("block_{b}{}: {}", v.as_deref().map(|x| format!("_{x}")).unwrap_or_default(), diff.join(", ")));
                }
            }
            if !bad.is_empty() {
                return Err(crate::ConfigError::new_err(format!("plan {plan_dir} was cut for another Config (session vs stamp): {}", bad.join("; "))));
            }
        }
        let shadow_of = shadow_cfgs(plan_dir, None)?;
        let out = PyDict::new(py);
        let mut errs = vec![];
        for (label, r) in dc.programs {
            if let Some(keep) = &blocks {
                if !keep.contains(&label) {
                    continue;
                }
            }
            match r {
                Ok(p) => {
                    if !p.check.errors.is_empty() && !keep_going {
                        errs.push(format!("{label}: {} check error(s): {}", p.check.errors.len(), p.check.errors.iter().take(4).cloned().collect::<Vec<_>>().join(" | ")));
                    }
                    let sh_cfg = shadow_of.get(&label).cloned();
                    out.set_item(label, Py::new(py, PyProgram { prog: p, sh_cfg, bound: None })?)?;
                }
                Err(e) => errs.push(format!("{label}: {e}")),
            }
        }
        if !errs.is_empty() {
            return Err(PyRuntimeError::new_err(format!("compile {graph_dir} x {plan_dir}: {}", errs.join("; "))));
        }
        Ok(out.unbind())
    }

    /// Rename the program (before `bind`): one plan block compiled for several program classes (structures of the
    /// per-position stream) binds once per class under distinct labels.
    fn relabel(&mut self, label: &str) -> PyResult<()> {
        if self.bound.is_some() {
            return Err(PyRuntimeError::new_err(format!("{}: relabel after bind", self.prog.block)));
        }
        self.prog.block = label.to_string();
        Ok(())
    }

    /// A program saved by `save`. `plan_dir`: the plan it was compiled for, which gives it the runtime Shadow of its
    /// block (the saved label, before any `relabel`) as `compile` does, so it binds; None: inspection only.
    #[staticmethod]
    #[pyo3(signature = (path, plan_dir=None))]
    fn load(path: &str, plan_dir: Option<&str>) -> PyResult<Self> {
        let prog = Program::load(Path::new(path)).map_err(perr)?;
        let sh_cfg = match plan_dir {
            Some(d) => Some(shadow_cfgs(d, Some(&prog.block))?.remove(&prog.block).ok_or_else(|| PyValueError::new_err(format!("Program.load: plan {d} has no {}", prog.block)))?),
            None => None,
        };
        Ok(PyProgram { prog, sh_cfg, bound: None })
    }
    fn save(&self, path: &str) -> PyResult<()> {
        self.prog.save(Path::new(path)).map_err(perr)
    }

    #[getter]
    fn label(&self) -> String {
        self.prog.block.clone()
    }
    /// Ops (launch members) / launches / refresh sites.
    #[getter]
    fn n_ops(&self) -> usize {
        self.prog.ops.iter().map(|o| o.members().len()).sum()
    }
    #[getter]
    fn n_launches(&self) -> usize {
        self.prog.ops.len()
    }
    #[getter]
    fn n_bootstraps(&self) -> usize {
        self.prog.bts_sites.len()
    }
    /// K-batching of the refresh sites: (k_max, refresh launches, {batch size: launches}, {route: (sites, launches)}).
    #[getter]
    fn bts_batches(&self) -> (u32, usize, BTreeMap<usize, usize>, BTreeMap<String, (usize, usize)>) {
        let r = &self.prog.batch_report;
        let mut per: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for op in &self.prog.ops {
            let ms = op.members();
            if let Kind::Bootstrap(s) = ms[0].kind {
                let route = self.prog.bts_sites.get(s as usize).map(|x| format!("{:?}", pc_gpu::bts::RouteKind::of(&x.route, 1 << 16))).unwrap_or_default();
                let e = per.entry(route).or_default();
                e.0 += ms.len();
                e.1 += 1;
            }
        }
        (r.k_max, r.bootstrap_launches, r.bootstrap_hist.clone(), per)
    }
    /// Refresh pairs the batching formed (config `bts.pair`: two real refreshes as one complex refresh).
    #[getter]
    fn n_pairs(&self) -> usize {
        self.prog.batch_report.pairs
    }
    /// External finishes (PCMM / CCMM ops): (ops, refreshed outputs).
    #[getter]
    fn n_finishes(&self) -> (usize, usize) {
        let mut n = (0, 0);
        for op in &self.prog.ops {
            for m in op.members() {
                if let Kind::Finish { .. } = m.kind {
                    n.0 += 1;
                    n.1 += m.outs.len();
                }
            }
        }
        n
    }
    /// The distinct PCMM linears its finishes name (op order).
    #[getter]
    fn pcmm_linears(&self) -> Vec<String> {
        crate::pcmm::program_linears(&self.prog)
    }
    /// Term counts of the streamed-weight sums (`CoeffSum` ops), op order.
    #[getter]
    fn coeff_sums(&self) -> Vec<usize> {
        let mut v = vec![];
        for op in &self.prog.ops {
            for m in op.members() {
                if let Kind::CoeffSum { pts, .. } = &m.kind {
                    v.push(pts.len());
                }
            }
        }
        v
    }
    /// [(graph name, level, deg, nf)] of the block inputs (first-use order: the driver's write order).
    #[getter]
    fn inputs(&self) -> Vec<(String, u32, u8, f64)> {
        self.prog.inputs.iter().map(|&v| {
            let x = &self.prog.vars[v as usize];
            let (l, d, nf) = meta_t(&x.meta);
            (x.name.clone(), l, d, nf)
        }).collect()
    }
    /// [(graph name, level, deg, nf)] of the outputs (exit var first, then the final states nothing in the block read).
    #[getter]
    fn outputs(&self) -> Vec<(String, u32, u8, f64)> {
        self.prog.outputs.iter().map(|&v| {
            let x = &self.prog.vars[v as usize];
            let (l, d, nf) = meta_t(&x.meta);
            (base_name(&x.name).to_string(), l, d, nf)
        }).collect()
    }
    /// The output position of graph name `name` (aliases included: a `level_hint` / clone names its input's var).
    fn output_index(&self, name: &str) -> PyResult<usize> {
        let v = self.prog.names.get(name).ok_or_else(|| PyValueError::new_err(format!("{}: no var {name}", self.prog.block)))?;
        self.prog.outputs.iter().position(|o| o == v).ok_or_else(|| PyValueError::new_err(format!("{}: {name} is not an output (compile live_out)", self.prog.block)))
    }

    /// [(name, level, deg, form)] of the plaintext operands (one per use).
    #[getter]
    fn pt_refs(&self) -> Vec<(String, u32, u8, &'static str)> {
        self.prog.pt_refs.iter().map(|r| (r.name.clone(), r.level, r.deg, match r.form {
            PtForm::AtUse => "at_use",
            PtForm::Slot => "slot",
            PtForm::Cached => "cached",
            PtForm::CoeffStream => "stream",
        })).collect()
    }
    /// [(var, kind, slots, cf, real, raise_drop, stc_first)] of the refresh sites.
    #[getter]
    fn bts_sites(&self) -> Vec<(String, &'static str, u32, Option<u32>, bool, u32, bool)> {
        self.prog.bts_sites.iter().map(|s| (s.var.clone(), match s.kind {
            SiteKind::Placement => "placement",
            SiteKind::Hint => "hint",
            SiteKind::Deliberate => "deliberate",
        }, s.route.slots, s.route.cf, s.route.real, s.route.raise_drop, s.route.stc_first)).collect()
    }
    /// [(var, input level, input deg, landing level, landing deg)] of the refresh sites, in `bts_sites` order: a dense
    /// StC-first site entering past the entry shows here as a landing at the shipped order's level.
    #[getter]
    fn bts_site_levels(&self) -> Vec<(String, u32, u8, u32, u8)> {
        self.prog.bts_sites.iter().map(|s| (s.var.clone(), s.input.level, s.input.deg, s.landing.level, s.landing.deg)).collect()
    }
    /// {graph name: scalar} of every scalar op (add / mult by a constant; `sub` of c records -c).
    fn scalars(&self) -> BTreeMap<String, f64> {
        let mut m = BTreeMap::new();
        for op in &self.prog.ops {
            for o in op.members() {
                if let Kind::AddConst(c) | Kind::MultConst(c) = &o.kind {
                    if let Some(&v) = o.outs.first() {
                        m.insert(base_name(&self.prog.vars[v as usize].name).to_string(), c.value);
                    }
                }
            }
        }
        m
    }
    /// {graph name: k} of every single rotation.
    fn rotations(&self) -> BTreeMap<String, i64> {
        let mut m = BTreeMap::new();
        for op in &self.prog.ops {
            for o in op.members() {
                if let Kind::Rotate(k) = &o.kind {
                    if let Some(&v) = o.outs.first() {
                        m.insert(base_name(&self.prog.vars[v as usize].name).to_string(), *k);
                    }
                }
            }
        }
        m
    }
    /// Every rotation step the block's ops use (normalized as written).
    fn rot_steps(&self) -> Vec<i64> {
        let mut s = std::collections::BTreeSet::new();
        for op in &self.prog.ops {
            for o in op.members() {
                match &o.kind {
                    Kind::Rotate(k) => {
                        s.insert(*k);
                    }
                    Kind::RotateSum(v) => s.extend(v.iter().copied()),
                    _ => {}
                }
            }
        }
        s.into_iter().collect()
    }
    /// The compile check: (pinned vars, errors).
    #[getter]
    fn check(&self) -> (usize, Vec<String>) {
        (self.prog.check.pinned, self.prog.check.errors.clone())
    }
    /// Compiled slab bytes (limb-exact) and slot count.
    #[getter]
    fn mem(&self) -> (u64, usize) {
        (self.prog.mem.bytes, self.prog.mem.slot_bytes.len())
    }
    /// Bind to a planned `session` (before `complete_setup`): key groups (+ one over `dyn_rot`, the session's
    /// by default), the slab's slots, the routes. `store`: the session's `PtStore` (plaintexts are resolved before
    /// every run, so they may be staged after binding).
    #[pyo3(signature = (session, store=None, dyn_rot=None))]
    fn bind(&mut self, session: &crate::session::PySession, store: Option<&crate::store::PyPtStore>, dyn_rot: Option<Vec<i64>>) -> PyResult<()> {
        let _ = store;
        if self.bound.is_some() {
            return Err(PyRuntimeError::new_err(format!("{} is bound already", self.prog.block)));
        }
        let dev = session.dev.clone();
        if dev.frozen.get() {
            return Err(PyRuntimeError::new_err("Program.bind after Session.complete_setup (the arena is frozen)"));
        }
        let sh_cfg = self.sh_cfg.clone().ok_or_else(|| PyValueError::new_err(format!("{}: no runtime Shadow (compile it with Program.compile)", self.prog.block)))?;
        let mut st = dev.st.borrow_mut();
        let State { planned, ex, keys, .. } = &mut *st;
        let pl = planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("Program.bind: the Session was not built with programs=[...]"))?;
        if !pl.spec.programs.iter().any(|p| p.block == self.prog.block && p.mem.slot_bytes.len() >= self.prog.mem.slot_bytes.len()) {
            return Err(PyValueError::new_err(format!("{}: not among the programs the Session was sized for", self.prog.block)));
        }
        let dr = dyn_rot.unwrap_or_else(|| pl.spec.dyn_rot.clone());
        if dr.len() > pl.spec.dyn_rot.len() {
            return Err(PyValueError::new_err(format!("dyn_rot of {} steps, the Session reserved {}", dr.len(), pl.spec.dyn_rot.len())));
        }
        let scalars = pc_program::bind::ScalarTable::new();
        let stage = ex.ks.stage_ptrs();
        let b = {
            let env = BindEnv { arena: dev.arena_static(), stream: &ex.compute, lay: dev.ctx.lay, keys: &*keys, stage, scalars: &scalars, streams: Some(&pl.streams) };
            let routes = pl.routes();
            pc_program::bind::Bound::new_shared(&self.prog, &env, &routes, &dr).map_err(perr)?
        };
        // the weight frame's content id: blocks of different program classes streaming the same linears share it
        let tag = if b.coeff_sums.is_empty() {
            None
        } else {
            Some(match pl.tag_layouts.iter().position(|l| *l == b.streams) {
                Some(t) => t,
                None => {
                    pl.tag_layouts.push(b.streams.clone());
                    pl.tag_layouts.len() - 1
                }
            })
        };
        pl.stream_tag.push(tag);
        pl.bounds.push(b);
        // PC_REPLICA: the same block bound on the remote device's replica lane (the session's route checks)
        let mut rem = pl.remote.take();
        let rb = match rem.as_mut() {
            Some(r) => r.replica_bind(&self.prog, &dr, Some(&pl.streams), &pl.routes()),
            None => Ok(()),
        };
        pl.remote = rem;
        let mut hs = std::mem::take(&mut pl.helpers);
        let rb = rb.and_then(|_| hs.iter_mut().try_for_each(|r| r.replica_bind(&self.prog, &dr, Some(&pl.streams), &pl.routes())));
        pl.helpers = hs;
        rb.map_err(|x| {
            eprintln!("[replica] {}: {x}", self.prog.block);
            x
        })?;
        pl.shadows.push(pc_shadow::Shadow::new(sh_cfg, Some(std::sync::Arc::new(dev.ctx.scale.clone()))));
        let i = pl.bounds.len() - 1;
        drop(st);
        self.bound = Some((dev, i));
        Ok(())
    }

    /// The plaintext keys the bound block reads: [(store name, level)] (`<block>/pt_N` for the graph's `pt_N`).
    fn pt_keys(&self) -> PyResult<Vec<(String, u32)>> {
        let dev = self.dev()?;
        let st = dev.st.borrow();
        let pl = st.planned.as_ref().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        Ok(pl.bounds[self.bound_index()?].pt_keys().into_iter().map(|k| (k.name, k.level)).collect())
    }

    /// Re-key the bound block's plaintexts: `alias` {store name: shared name} (e.g. a content hash), so blocks
    /// whose plaintexts carry equal values at one level read one resident slot (the prefill's masks repeat across
    /// blocks: GPT-2 T=64 reads 3465 plaintext keys holding 842 distinct values). Before the first run. Returns the
    /// keys renamed.
    fn alias_pts(&self, alias: std::collections::HashMap<String, String>) -> PyResult<usize> {
        let dev = self.dev()?;
        let mut st = dev.st.borrow_mut();
        let pl = st.planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        let b = &mut pl.bounds[self.bound_index()?];
        if b.n_graphs() > 0 {
            return Err(PyRuntimeError::new_err(format!("{}: alias_pts after a graph capture", b.label)));
        }
        let mut n = 0;
        for p in b.pts.iter_mut() {
            if let Some(to) = alias.get(&p.key.name) {
                p.key.name = to.clone();
                p.meta = None;
                p.rows = std::ptr::null();
                n += 1;
            }
        }
        Ok(n)
    }

    /// Point plaintext operands at other store keys: `pairs` [(index into `pt_refs`, store name)] (the level stays
    /// the compiled one). Eager runs only (a captured graph baked the rows): the per-token value aliasing of a
    /// streamed planned run (`StreamedPlannedRun`: equal values across blocks share one slot, every token).
    fn retarget_pts(&self, pairs: Vec<(usize, String)>) -> PyResult<usize> {
        let dev = self.dev()?;
        let mut st = dev.st.borrow_mut();
        let pl = st.planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        let b = &mut pl.bounds[self.bound_index()?];
        if b.n_graphs() > 0 {
            return Err(PyRuntimeError::new_err(format!("{}: retarget_pts after a graph capture", b.label)));
        }
        let n = b.pts.len();
        let mut k = 0;
        for (i, name) in pairs {
            let p = b.pts.get_mut(i).ok_or_else(|| PyValueError::new_err(format!("plaintext {i} of {n}")))?;
            if p.stream {
                return Err(PyValueError::new_err(format!("plaintext {i} is a streamed weight row")));
            }
            if p.key.name != name {
                p.key.name = name;
                p.meta = None;
                p.rows = std::ptr::null();
                k += 1;
            }
        }
        Ok(k)
    }

    /// Set the scalar of the constant op producing graph name `name` (dynamic step from now on).
    fn set_scalar(&self, name: &str, value: f64) -> PyResult<()> {
        let dev = self.dev()?;
        let mut st = dev.st.borrow_mut();
        let pl = st.planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        pl.bounds[self.bound_index()?].set_scalar(name, value).map_err(perr)
    }

    /// Set the rotation of the rotate op producing `name` (dynamic step from now on).
    fn set_rotation(&self, name: &str, k: i64) -> PyResult<()> {
        let dev = self.dev()?;
        let mut st = dev.st.borrow_mut();
        let pl = st.planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        pl.bounds[self.bound_index()?].set_rotation(name, k).map_err(perr)
    }

    /// Declare the steps producing `names` dynamic (before the first run).
    fn mark_dynamic(&self, names: Vec<String>) -> PyResult<()> {
        let dev = self.dev()?;
        let mut st = dev.st.borrow_mut();
        let pl = st.planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        let b = &mut pl.bounds[self.bound_index()?];
        for n in names {
            b.mark_dynamic(&n).map_err(perr)?;
        }
        Ok(())
    }

    /// Run the bound block. `inputs[i]` (one per `Program.inputs`): a register index, a `Ct`, or None (an
    /// encryption of 0 at the compiled metadata, e.g. a KV state before its first token). `outputs`: [(output
    /// index, register)] copied out after the run. The block runs in Rust with the GIL released: dynamic steps
    /// eagerly, static segments as CUDA graphs once captured. Asynchronous on the compute lane. Returns {served,
    /// host_us, launch_us}.
    ///
    /// Pinned KV (Session(kv=...)): `kv_in` [(input position, unit)] reads a unit's state (joined on compute),
    /// `kv_out` [(output index, unit)] writes one back and enqueues its copy-out, `kv_next` units to reload now
    /// (the next block's, overlapping this one), `kv_done` units whose copy-out is final (the previous block's).
    /// Streamed weights: the block's frame is adopted (staged now if it was not), released after the block, and
    /// the next block of `Session.stream_order` staged behind it.
    #[pyo3(signature = (inputs, outputs=Vec::new(), kv_in=Vec::new(), kv_out=Vec::new(), kv_next=Vec::new(), kv_done=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn run(&self, py: Python<'_>, inputs: Vec<Bound<'_, PyAny>>, outputs: Vec<(usize, usize)>, kv_in: Vec<(usize, usize)>, kv_out: Vec<(usize, usize)>, kv_next: Vec<usize>, kv_done: Vec<usize>) -> PyResult<Py<PyDict>> {
        let dev = self.dev()?;
        dev.check_frozen()?;
        let idx = self.bound_index()?;
        let mut cts: Vec<Option<PyRef<'_, crate::fhe::PyCt>>> = vec![];
        let mut kinds: Vec<(u8, usize)> = vec![];
        for x in &inputs {
            if x.is_none() {
                kinds.push((0, 0));
                cts.push(None);
            } else if let Ok(r) = x.extract::<usize>() {
                kinds.push((1, r));
                cts.push(None);
            } else {
                let c: PyRef<'_, crate::fhe::PyCt> = x.extract()?;
                c.check_full()?;
                kinds.push((2, 0));
                cts.push(Some(c));
            }
        }
        let ins: Vec<In<'_>> = kinds
            .iter()
            .zip(&cts)
            .map(|(&(k, r), c)| match (k, c) {
                (1, _) => In::Reg(r),
                (2, Some(c)) => In::Ct(c.ct_ref()),
                _ => In::Zero,
            })
            .collect();
        let kv = KvIo { inp: &kv_in, out: &kv_out, next: &kv_next, done: &kv_done };
        let info = nogil(py, || run_block(&dev, idx, &ins, &outputs, &kv))?;
        let d = PyDict::new(py);
        d.set_item("served", match info.served {
            Served::Eager => "eager",
            Served::Captured => "captured",
            Served::Replayed => "replayed",
        })?;
        d.set_item("host_us", info.host_us)?;
        d.set_item("launch_us", info.launch_us)?;
        d.set_item("meta_mismatches", info.meta_mismatches)?;
        d.set_item("first_mismatches", info.first_mismatches.clone())?;
        Ok(d.unbind())
    }

    /// Place the bound block on the session's devices now (its schedule, kept for its runs) and run nothing: the first
    /// block of a layer to be placed decides where the layer's streamed weights are kept (PC_STREAM_HELD).
    fn place(&self, py: Python<'_>) -> PyResult<()> {
        let dev = self.dev()?;
        dev.check_frozen()?;
        let idx = self.bound_index()?;
        let kv = KvIo { inp: &[], out: &[], next: &[], done: &[] };
        let only = |on: bool| -> PyResult<usize> {
            let mut st = dev.st.borrow_mut();
            let pl = st.planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
            pl.replayer.place_only = on;
            Ok(pl.bounds[idx].inputs.len())
        };
        let ins: Vec<In<'_>> = (0..only(true)?).map(|_| In::Zero).collect();
        let r = nogil(py, || run_block(&dev, idx, &ins, &[], &kv));
        only(false)?;
        r.map(|_| ())
    }

    /// A copy of register `r` as an eager `Ct` (to decrypt it).
    #[staticmethod]
    fn reg_ct(session: &crate::session::PySession, r: usize) -> PyResult<crate::fhe::PyCt> {
        let dev = session.dev.clone();
        dev.check_frozen()?;
        let meta = {
            let st = dev.st.borrow();
            let pl = st.planned.as_ref().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
            pl.regs.get(r).map(|c| c.meta).ok_or_else(|| PyValueError::new_err(format!("register {r}")))?
        };
        let mut out = crate::fhe::PyCt::acquire(&dev, meta)?;
        let st = dev.st.borrow();
        let pl = st.planned.as_ref().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
        copy_ct(&dev.ctx, &st.ex.compute, out.ct_mut_ref()?, &pl.regs[r]).map_err(perr)?;
        Ok(out)
    }

    fn __repr__(&self) -> String {
        format!(
            "Program({}: {} ops, {} launches, {} bootstraps, {} inputs, {} outputs, {} pt refs, {} check errors{})",
            self.prog.block,
            self.n_ops(),
            self.prog.ops.len(),
            self.prog.bts_sites.len(),
            self.prog.inputs.len(),
            self.prog.outputs.len(),
            self.prog.pt_refs.len(),
            self.prog.check.errors.len(),
            if self.bound.is_some() { ", bound" } else { "" }
        )
    }
}

/// The pinned-KV arguments of one `Program.run`.
struct KvIo<'k> {
    inp: &'k [(usize, usize)],
    out: &'k [(usize, usize)],
    next: &'k [usize],
    done: &'k [usize],
}

/// PC_TL=<prefix>*: the run of block `label` opens in the trace; past PC_TL_RUNS runs (default 99) the trace goes to
/// $PC_TL_OUT/token.tl (`run label step device ns` lines) once, the devices synchronized, and stops.
fn tl_run(prefix: &str, label: String, here: &pc_cuda::Device, there: Option<&pc_cuda::Device>) -> PyResult<()> {
    use pc_program::replay::{tl_stage, Tl, TL};
    const CAP: usize = 1 << 20;
    let e = |x: pc_cuda::Error| gerr(x.into());
    let max = std::env::var("PC_TL_RUNS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(99usize);
    let full = TL.with(|t| t.borrow().as_ref().is_some_and(|tl| tl.runs.len() == max && tl.cap > 0));
    if full {
        here.synchronize().map_err(e)?;
        if let Some(th) = there {
            th.make_current().map_err(e)?;
            th.synchronize().map_err(e)?;
            here.make_current().map_err(e)?;
        }
        TL.with(|t| {
            let mut g = t.borrow_mut();
            let Some(tl) = g.as_mut() else { return };
            let mut out = String::new();
            for (r, (label, lo)) in tl.runs.iter().enumerate() {
                let hi = tl.runs.get(r + 1).map_or(tl.marks.len(), |x| x.1);
                for &(i, d, k) in &tl.marks[*lo..hi] {
                    // SAFETY: k < cap, written by a completed stamp kernel or the host
                    let ns = unsafe { std::ptr::read_volatile(tl.buf.add(k as usize)) };
                    out.push_str(&format!("{r} {label} {i} {d} {ns}\n"));
                }
            }
            let dir = std::env::var("PC_TL_OUT").unwrap_or_else(|_| ".".into());
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(std::path::Path::new(&dir).join("token.tl"), out);
            tl.cap = 0;
        });
    }
    if label.starts_with(prefix) {
        TL.with(|t| -> PyResult<()> {
            let mut g = t.borrow_mut();
            if g.is_none() {
                // SAFETY: plain allocation call
                let buf = unsafe { pc_kernels::pc_stamp_alloc(CAP) };
                if buf.is_null() {
                    return Err(PyRuntimeError::new_err("PC_TL: cudaHostAlloc failed"));
                }
                *g = Some(Tl { label: prefix.into(), buf, cap: CAP, marks: vec![], n: 0, on: false, cur: 0, runs: vec![] });
            }
            if let Some(tl) = g.as_mut().filter(|tl| tl.cap > 0) {
                tl.runs.push((label, tl.marks.len()));
            }
            Ok(())
        })?;
        tl_stage(0);
    }
    Ok(())
}

/// `Program.run` without the GIL: inputs into the slab, the replay, outputs into registers.
fn run_block(dev: &Dev, idx: usize, ins: &[In<'_>], outputs: &[(usize, usize)], kvio: &KvIo<'_>) -> PyResult<pc_program::replay::RunInfo> {
    use pc_program::kv::KvStore;
    let t_prof = host_prof().then(std::time::Instant::now);
    let mut st = dev.st.borrow_mut();
    let State { planned, ex, ops, plans, pts, .. } = &mut *st;
    let pl = planned.as_mut().ok_or_else(|| PyRuntimeError::new_err("not a planned session"))?;
    if let Some(p) = pc_program::replay::tl_prefix() {
        let label = pl.bounds.get(idx).map(|b| b.label.clone()).unwrap_or_default();
        tl_run(p, label, &dev.device, pl.remote.as_ref().map(|r| &r.device))?;
    }
    let crate::session::Planned { bounds, shadows, replayer, slab, regs, work, dense, plain, sparse, classic, spru, stats, pcmm, ccmm, tfhe, fbs, side, remote, helpers, coeff, ring, streams, stream_tag, tag_layouts, stream_order, stream_need, kv, spec, .. } = pl;
    host_lag(&dev.device, &ex.compute)?;
    // PC_KV_HOMES: the K/V units a helper keeps. Its page there stands in for the replica's slot during the run (each is
    // a state the block only reads; one a block writes, a new K bucket, is copied there after it); this device neither
    // loads nor stores them, but under PC_REPLICA_CHECK (whose reruns read them here: both)
    let homes = KvHomes::of(&bounds[idx], kvio, &spec.kv_home).map_err(perr)?;
    let (f_in, f_out, f_next, f_done);
    let kvio_here;
    let kvio = if homes.is_empty() || homes.check {
        kvio
    } else {
        let mine = |u: &usize| spec.kv_home.get(*u).is_none_or(|h| h.0 == 0);
        f_in = kvio.inp.iter().copied().filter(|x| mine(&x.1)).collect::<Vec<_>>();
        f_out = kvio.out.iter().copied().filter(|x| mine(&x.1)).collect::<Vec<_>>();
        f_next = kvio.next.iter().copied().filter(mine).collect::<Vec<_>>();
        f_done = kvio.done.iter().copied().filter(mine).collect::<Vec<_>>();
        kvio_here = KvIo { inp: &f_in, out: &f_out, next: &f_next, done: &f_done };
        &kvio_here
    };
    if !homes.is_empty() {
        bounds[idx].slot_home = homes.inp.iter().map(|h| (h.2, h.3)).collect();
        // PC_KV_VHOMES: the states the helpers update, there (under PC_REPLICA_CHECK they come back here too: the check
        // compares them, and this device stores its own)
        bounds[idx].slot_keep = homes.rw.iter().map(|h| (h.2, h.3)).collect();
    }
    // the pages a written state goes to (raw: the lanes borrow the helpers below; the pages stay put until the run ends)
    let mut out_pages: Vec<(usize, *mut Ct<'static, W>)> = vec![];
    for &(j, u, d) in &homes.out {
        if homes.inp.iter().any(|h| h.1 == u) {
            continue;
        }
        let r = if d == 1 { remote.as_mut() } else { helpers.get_mut(d as usize - 2) };
        let page = r.and_then(|r| r.replica.as_mut()).and_then(|rp| rp.kv.get_mut(&u)).ok_or_else(|| PyRuntimeError::new_err(format!("{}: K/V unit {u} kept on device {d}, which has no page for it", bounds[idx].label)))?;
        out_pages.push((j, page as *mut Ct<'static, W>));
    }
    // the block's weight frame: staged while the block before ran (else now), joined into compute
    let spos = match stream_tag.get(idx).copied().flatten() {
        // PC_STREAM_HELD: the rows each device's sums read go there once, at their first sum
        Some(tag) if coeff.as_ref().is_some_and(|c| c.held.is_some()) => {
            if bounds[idx].stream_src.linears.is_empty() {
                let linears = tag_layouts[tag].linears.iter().map(|(lin, off, rows)| {
                    let p = streams.pinned.get(lin).ok_or_else(|| PyRuntimeError::new_err(format!("streamed linear {lin} has no pinned host rows")))?;
                    Ok((*off, *rows, p as *const _))
                });
                let homes = if pc_program::replica::held_block() { tag_layouts[tag].linears.iter().map(|l| pc_program::replica::block_home(&l.0, crate::remote::devices())).collect() } else { vec![] };
                let src = pc_gpu::encode_dev::HostRows { tag, linears: linears.collect::<PyResult<Vec<_>>>()?, homes };
                for rb in remote.iter_mut().chain(helpers.iter_mut()).filter_map(|r| r.replica.as_mut()?.bounds.get_mut(idx)) {
                    rb.stream_src = src.clone();
                }
                bounds[idx].stream_src = src;
            }
            None
        }
        Some(tag) => {
            let r = ring.as_mut().ok_or_else(|| PyRuntimeError::new_err("a streaming block in a session without weight frames"))?;
            let pos = stream_order.iter().position(|&t| t == tag).ok_or_else(|| PyRuntimeError::new_err(format!("{}: its weight frame is not in Session.stream_order", bounds[idx].label)))?;
            // the rows each device reads of this block's frame, as its schedule places the sums (None: every row)
            let here = replayer.stream_rows(&bounds[idx]).map(|rows| {
                for (d, r) in rows.iter().enumerate() {
                    let e = stream_need.entry((tag, d)).or_default();
                    *e = pc_program::residency::join_rows(e, r);
                }
            });
            let need = |t: usize, d: usize| stream_need.get(&(t, d)).filter(|_| t != tag || here.is_some());
            let f = pos % r.cfg.frames;
            if !r.ready(f, tag, need(tag, 0)) {
                r.stage(ex, f, tag, &tag_layouts[tag], &*streams, need(tag, 0)).map_err(perr)?;
                r.stats.cold += 1;
            }
            bounds[idx].stream_base = r.adopt(ex, f, tag).map_err(perr)?;
            // the next streaming blocks' rows now, into their frames (released after the blocks that read them last):
            // enqueued after this block's K/V copy-outs they would wait for this block's compute
            for np in r.ahead(pos, stream_order.len()) {
                let (ntag, nf) = (stream_order[np], np % r.cfg.frames);
                if !r.ready(nf, ntag, need(ntag, 0)) {
                    r.stage(ex, nf, ntag, &tag_layouts[ntag], &*streams, need(ntag, 0)).map_err(perr)?;
                }
            }
            Some((pos, f))
        }
        None => None,
    };
    pc_program::replay::tl_stage(1);
    pc_program::replay::tl_stream(1, 60, ex.compute.raw() as *mut std::ffi::c_void);
    pc_program::replay::tl_stream(1, 70, ex.copy.raw() as *mut std::ffi::c_void);
    // pinned KV: this block's units joined, the next block's reloads enqueued (Copy, overlapping this block)
    if !(kvio.inp.is_empty() && kvio.out.is_empty() && kvio.next.is_empty() && kvio.done.is_empty()) {
        let k = kv.as_mut().ok_or_else(|| PyRuntimeError::new_err("Program.run(kv_*): the Session has no pinned KV (kv=)"))?;
        if pc_program::kv::kv_log() {
            eprintln!("[kv] block {} in {} out {} next {}", bounds[idx].label, kvio.inp.len(), kvio.out.len(), kvio.next.len());
        }
        for &(_, u) in kvio.out.iter().filter(|o| !kvio.inp.iter().any(|i| i.1 == o.1)) {
            k.fresh(u);
        }
        for &(_, u) in kvio.inp.iter().chain(kvio.out.iter()) {
            k.prefetch(ex, u).map_err(perr)?;
            k.join(ex, u).map_err(perr)?;
        }
        if pc_program::kv::kv_log() {
            eprintln!("[kv]  next");
        }
        // what the block before left goes first: this block's reloads may need its pages
        for &u in kvio.next {
            if kv_spread() > 1 {
                k.defer(ex, u, true).map_err(perr)?;
            } else {
                k.prefetch(ex, u).map_err(perr)?;
            }
        }
    }
    pc_program::replay::tl_stage(2);
    pc_program::replay::tl_stream(2, 60, ex.compute.raw() as *mut std::ffi::c_void);
    pc_program::replay::tl_stream(2, 70, ex.copy.raw() as *mut std::ffi::c_void);
    // the block's per-run arguments on the replicas, where no graph cuts it at them
    if replayer.free_args() && remote.as_ref().is_some_and(|r| r.replica.is_some()) {
        let b = bounds.get_mut(idx).ok_or_else(|| PyRuntimeError::new_err(format!("bound block {idx}")))?;
        b.free_args = true;
        for r in remote.iter_mut().chain(helpers.iter_mut()) {
            if let Some(rb) = r.replica.as_mut().and_then(|rp| rp.bounds.get_mut(idx)) {
                rb.take_args(b);
            }
        }
    }
    // PC_REPLICA_PT: the replica's copies of this block's plaintexts (the session's rows resolved first); skipped when
    // the block's cached schedule runs nothing on the replica (decode blocks: a per-token host cost otherwise)
    if let Some(r) = remote.as_mut().filter(|r| r.replica.as_ref().is_some_and(|rp| rp.pts.is_some())) {
        let b = bounds.get_mut(idx).ok_or_else(|| PyRuntimeError::new_err(format!("bound block {idx}")))?;
        if !replayer.replica_idle(b) {
            b.resolve_pts(pts).map_err(perr)?;
            r.replica_pts(idx, b, pts, &dev.device, &ex.compute)?;
            for h in helpers.iter_mut() {
                h.replica_pts(idx, b, pts, &dev.device, &ex.compute)?;
            }
        }
    }
    pc_program::replay::tl_stage(3);
    pc_program::replay::tl_stream(3, 60, ex.compute.raw() as *mut std::ffi::c_void);
    pc_program::replay::tl_stream(3, 70, ex.copy.raw() as *mut std::ffi::c_void);
    // the replicas' weight frames, staged as the session's (skipped for a block whose schedule runs nothing there)
    let rpos = spos.map(|(pos, _)| pos).filter(|_| !replayer.replica_idle(&bounds[idx]));
    if let Some(pos) = rpos {
        let known = replayer.stream_rows(&bounds[idx]).is_some();
        for (d, r) in remote.iter_mut().chain(helpers.iter_mut()).enumerate() {
            let need = |t: usize| stream_need.get(&(t, d + 1)).filter(|_| t != stream_order[pos] || known);
            r.replica_stream(idx, pos, stream_order, tag_layouts, &*streams, &need, &dev.device)?;
        }
    }
    pc_program::replay::tl_stage(4);
    pc_program::replay::tl_stream(4, 60, ex.compute.raw() as *mut std::ffi::c_void);
    pc_program::replay::tl_stream(4, 70, ex.copy.raw() as *mut std::ffi::c_void);
    let t_pts = t_prof.map(|t| t.elapsed().as_secs_f64());
    let mut routes = pc_program::replay::Routes::new();
    if let Some(d) = dense.as_ref() {
        routes.add(d);
    }
    if let Some(d) = plain.as_ref() {
        routes.add(d);
    }
    for x in sparse.iter() {
        routes.add(x);
    }
    for x in classic.iter() {
        routes.add(x);
    }
    if let Some(x) = spru.as_ref() {
        routes.add(x);
    }
    // the remote refresh device (PC_REMOTE_DEVICE): its routes, and its stage caches locked with ours while capturing
    let (rroutes, rparts) = match remote.as_mut() {
        Some(r) => {
            let crate::remote::RemoteDev { ccmm: rcc, replica: rrep, pcmm: rpc, routes: rset, gather, ring, ring_done, lane_in, cb_ev, cb, lane_fork, lane_join, cb_join, fcb, fcb_ev, work: rwork, ops: rops, plans: rplans, ctx: rctx, ex: rex, fork, join, device, .. } = r;
            let rfcb = pc_program::replay::remote_cb().then_some((&*fcb, &*fcb_ev));
            // the replica lane (PC_REPLICA): this block's second binding, the mirrored slab swapped in for the run
            let rrep = rrep.as_mut();
            let rset: &crate::routes::RouteSet = rset;
            let lane = pc_program::replay::RemoteAsync {
                ring: &mut ring[..],
                done: &ring_done[..],
                ev_in: &lane_in[..],
                cb: &*cb,
                cb_ev: &cb_ev[..],
                fork: &*lane_fork,
                join: &*lane_join,
                cb_join: &*cb_join,
                next: 0,
                last: vec![None; ring_done.len()],
                pending: None,
            };
            let rpcmm = rpc.as_mut().map(|p| pc_program::replay::RemotePcmm { engine: &mut p.engine, planes: &p.planes, ins: &mut p.ins[..], outs: &mut p.outs[..] });
            let rccmm = rcc.as_mut().filter(|_| pc_program::replay::ccmm_split()).map(|c| pc_program::replay::RemoteCcmm {
                engine: &mut c.engine,
                cts: &mut c.cts[..],
                mono: &c.mono,
                ev_t: &c.ev_t[..],
                cp_t: &c.cp_t,
                ph_t: c.ph_t.as_deref(),
                ev_h: &c.ev_h[..],
                cp_h: &*c.cp_h,
                ph_h: c.ph_h.as_deref(),
                back: &c.back,
            });
            (Some((rset.routes(), rset)), Some((gather, rwork, rops, rplans, rctx, rex, fork, join, device, lane, rpcmm, rrep, rfcb, rccmm)))
        }
        None => (None, None),
    };
    // the helpers after the first (PC_REMOTE_DEVICE=1,2,3): refreshes, joint linears and their replica lanes
    let (mut hroutes, mut hparts) = (vec![], vec![]);
    for r in helpers.iter_mut() {
        let crate::remote::RemoteDev { replica, pcmm: rpc, routes: rset, gather, work, ops, plans, ctx, ex, fork, join, device, .. } = r;
        let rset: &crate::routes::RouteSet = rset;
        let pcmm = rpc.as_mut().map(|p| pc_program::replay::RemotePcmm { engine: &mut p.engine, planes: &p.planes, ins: &mut p.ins[..], outs: &mut p.outs[..] });
        hroutes.push((rset.routes(), rset));
        hparts.push((gather, work, ops, plans, ctx, ex, fork, join, device, pcmm, replica.as_mut()));
    }
    // the CCMM's stc_high caches (keys change per call): no capture may read them (ForbidLock), their callers run
    // eager between the graph segments; their evictions are not watched
    let forbid: Vec<pc_gpu::graph::ForbidLock<'_, '_, W>> =
        dense
            .iter()
            .chain(rroutes.iter().chain(&hroutes).filter_map(|(_, rs)| rs.dense.as_ref()))
            .flat_map(|d| d.high.iter().flat_map(|h| h.caches.iter().map(|(_, c)| pc_gpu::graph::ForbidLock(c))))
            .collect();
    let locks: Vec<&dyn pc_program::replay::CaptureLock> = dense
        .iter()
        .flat_map(|d| d.last.iter().map(|l| l as &dyn pc_program::replay::CaptureLock))
        .chain(forbid.iter().map(|f| f as &dyn pc_program::replay::CaptureLock))
        .chain(rroutes.iter().chain(&hroutes).flat_map(|(_, rs)| rs.dense.iter().flat_map(|d| d.last.iter().map(|l| l as &dyn pc_program::replay::CaptureLock))))
        .collect();
    // the replica lanes' slabs swapped back when the run ends (declared before the lanes, dropped after them)
    let mut slab_back: Vec<SlabBack> = vec![];
    let rlane = match (rroutes.as_ref(), rparts) {
        (Some((rr, _)), Some((gather, rwork, rops, rplans, rctx, rex, fork, join, device, lane, rpcmm, rrep, rfcb, rccmm))) => Some(pc_program::replay::Remote {
            here: &dev.device,
            there: &*device,
            here_ctx: &dev.ctx,
            ctx: &*rctx,
            ex: rex,
            ks: &*rplans,
            ops: rops,
            work: rwork,
            routes: rr,
            stcf: rroutes.as_ref().and_then(|(_, rs)| rs.dense.as_ref()),
            gather,
            fork: &*fork,
            join: &*join,
            lane: Some(lane),
            pcmm: rpcmm,
            fcb: rfcb,
            own: Default::default(),
            ccmm: rccmm,
            replica: replica_lane(rrep, idx, &homes.on(1), &homes.kept_on(1), (&*rctx, &*device, &dev.device), &mut slab_back)?,
        }),
        _ => None,
    };
    let hreps: Vec<_> = hparts.iter_mut().enumerate().map(|(k, p)| replica_lane(p.10.take(), idx, &homes.on(k as u8 + 2), &homes.kept_on(k as u8 + 2), (&*p.4, &*p.8, &dev.device), &mut slab_back)).collect::<PyResult<_>>()?;
    let more: Vec<pc_program::replay::Remote<'_, 'static, W, crate::session::M>> = hroutes
        .iter()
        .zip(hparts)
        .zip(hreps)
        .map(|(((rr, rs), (gather, work, ops, plans, rctx, ex, fork, join, device, pcmm, _)), replica)| pc_program::replay::Remote {
            here: &dev.device,
            there: &*device,
            here_ctx: &dev.ctx,
            ctx: &*rctx,
            ex,
            ks: &*plans,
            ops,
            work,
            routes: rr,
            stcf: rs.dense.as_ref(),
            gather,
            fork: &*fork,
            join: &*join,
            lane: None,
            pcmm,
            fcb: None,
            own: Default::default(),
            ccmm: None,
            replica,
        })
        .collect();
    // PC_TL: the remote device (its timing events)
    let rlane_there: Option<*const pc_cuda::Device> = rlane.as_ref().map(|l| l.there as *const pc_cuda::Device);
    // one helper: its lane itself, as a two-device run always was; several: a fleet over them
    let mut rlane: Option<Box<dyn pc_program::replay::RemoteLane<'static, W, crate::session::M> + '_>> = rlane.map(|l| -> Box<dyn pc_program::replay::RemoteLane<'static, W, crate::session::M> + '_> {
        if more.is_empty() {
            Box::new(l)
        } else {
            Box::new(pc_program::fleet::Fleet::new(l, more))
        }
    });
    let t_lane = t_prof.map(|t| t.elapsed().as_secs_f64());
    let ev0: u64 = locks.iter().map(|l| l.evictions()).sum();
    let b = bounds.get_mut(idx).ok_or_else(|| PyRuntimeError::new_err(format!("bound block {idx}")))?;
    if ins.len() != b.inputs.len() {
        return Err(PyValueError::new_err(format!("{}: {} inputs for {} program inputs", b.label, ins.len(), b.inputs.len())));
    }
    b.resolve_pts(pts).map_err(perr)?;
    let ctx = &dev.ctx;
    let sh = &shadows[idx];
    let lent = lent_slots(ctx, b, ins, outputs, kvio, regs);
    let lent_kv = match kv.as_mut() {
        Some(k) if kv_lend() => lent_pages(ctx, b, kvio, &|u| k.rows(u)),
        _ => vec![],
    };
    if std::env::var_os("PC_KV_LOG").is_some() {
        eprintln!("[kv] {}: {} states in, {} out, {} run in their pages", b.label, kvio.inp.len(), kvio.out.len(), lent_kv.len());
    }
    let info = b
        .with_slab(slab, |b| {
            // the registers lent to their slots for the run: the input read and the output left in place
            for &(i, _, _, r) in &lent {
                let want = b.inputs[i].2;
                let c = &mut regs[r];
                if matches!(ins[i], In::Zero) {
                    c.buf.buf.zero(&ex.compute).map_err(pc_gpu::Error::from)?;
                    c.meta = zero_meta(ctx, want).map_err(|x| pc_program::Error::Replay { block: b.label.clone(), msg: x })?;
                } else if (c.meta.level, c.meta.deg) != (want.level, want.deg) {
                    return Err(pc_program::Error::Replay { block: b.label.clone(), msg: format!("input {i} ({}) at level {} deg {}, compiled level {} deg {}", b.inputs[i].0, c.meta.level, c.meta.deg, want.level, want.deg) });
                }
            }
            for &(i, _, _, u) in &lent_kv {
                // as the copy below checks
                let (want, c) = (b.inputs[i].2, kv.as_mut().ok_or_else(|| pc_program::Error::Replay { block: b.label.clone(), msg: "no pinned KV".into() })?.page(u)?);
                if (c.meta.level, c.meta.deg) != (want.level, want.deg) {
                    return Err(pc_program::Error::Replay { block: b.label.clone(), msg: format!("K/V unit {u} at level {} deg {}, compiled level {} deg {}", c.meta.level, c.meta.deg, want.level, want.deg) });
                }
            }
            for &(_, _, s, r) in &lent {
                std::mem::swap(&mut b.slots[s as usize], &mut regs[r]);
            }
            if let Some(k) = kv.as_mut() {
                for &(_, _, s, u) in &lent_kv {
                    std::mem::swap(&mut b.slots[s as usize], k.page(u)?);
                }
            }
            let res = (|| -> pc_program::Result<pc_program::replay::RunInfo> {
                for (i, x) in ins.iter().enumerate() {
                    if lent.iter().chain(&lent_kv).any(|l| l.0 == i) || !homes.check && homes.inp.iter().any(|h| h.0 == i) {
                        continue;
                    }
                    let want = b.inputs[i].2;
                    let label = b.label.clone();
                    let name = b.inputs[i].0.clone();
                    let kv_unit = kvio.inp.iter().find(|(p, _)| *p == i).map(|&(_, u)| u);
                    let dst = b.input_mut(i)?;
                    let src: Option<&Ct<'static, W>> = match (kv_unit, x) {
                        (Some(u), _) => Some(&*kv.as_mut().ok_or_else(|| pc_program::Error::Replay { block: label.clone(), msg: "no pinned KV".into() })?.page(u)?),
                        (None, In::Reg(r)) => Some(regs.get(*r).ok_or_else(|| pc_program::Error::Replay { block: label.clone(), msg: format!("register {r}") })?),
                        (None, In::Ct(c)) => Some(*c),
                        (None, In::Zero) => None,
                    };
                    match src {
                        Some(c) => {
                            copy_ct(ctx, &ex.compute, dst, c)?;
                            if (c.meta.level, c.meta.deg) != (want.level, want.deg) {
                                return Err(pc_program::Error::Replay { block: label, msg: format!("input {i} ({name}) at level {} deg {}, compiled level {} deg {}", c.meta.level, c.meta.deg, want.level, want.deg) });
                            }
                        }
                        None => {
                            dst.buf.buf.zero(&ex.compute).map_err(pc_gpu::Error::from)?;
                            dst.meta = zero_meta(ctx, want).map_err(|x| pc_program::Error::Replay { block: label.clone(), msg: x })?;
                        }
                    }
                }
                let info = {
                    // the PCMM / CCMM / TFHE services run the program's finishes on the StC-first route
                    let mut fx = match dense.as_ref() {
                        Some(route) if pcmm.is_some() || ccmm.is_some() || tfhe.is_some() || fbs.is_some() => Some(crate::matmul::FinishSvc { pcmm: pcmm.as_mut(), ccmm: ccmm.as_mut(), tfhe: tfhe.as_mut(), fbs: fbs.as_mut(), route }),
                        _ => None,
                    };
                    let finish = fx.as_mut().map(|f| f as &mut dyn pc_program::replay::FinishExec<'static, W, crate::session::M>);
                    // PC_KV_SPREAD: the cache's host copies while the block's later launches run: the copies between the
                    // GPUs fill the link at its start
                    let (w0, w1) = kv_window().unwrap_or((0, 0));
                    let mut spread = |ex: &pc_gpu::executor::Executor<'static, W>, at: usize, of: usize, idle: Option<f32>| match kv.as_mut() {
                        Some(k) if w1 == 0 => idle.map_or(Ok(()), |p| k.trickle(ex, (p * 1e4) as usize, 10_000)).map_err(|e| pc_program::Error::Replay { block: String::new(), msg: format!("cache pages: {e}") }),
                        Some(k) if at >= of * w0 / 100 => k.trickle(ex, at - of * w0 / 100, (of * (w1 - w0) / 100).max(1)).map_err(|e| pc_program::Error::Replay { block: String::new(), msg: e.to_string() }),
                        _ => Ok(()),
                    };
                    let between = (kv_spread() > 0).then_some(&mut spread as &mut dyn FnMut(&pc_gpu::executor::Executor<'static, W>, usize, usize, Option<f32>) -> pc_program::Result<()>);
                    let mut rt = Rt { ctx, ex: &mut *ex, sh, ks: &*plans, ops: &mut *ops, work: &mut *work, routes: &routes, source: dev.source, locks: &locks, finish, side: side.as_mut(), coeff: coeff.as_mut(), remote: rlane.as_mut().map(|l| &mut **l as &mut dyn pc_program::replay::RemoteLane<'static, W, crate::session::M>), between };
                    // PC_BLOCK_TIMING=1 (diagnostic): this block's device time (timing events on this device's compute stream
                    // around the replay, which joins every lane back into it), synchronized and printed per run
                    let tev = if block_timing() {
                        let e0 = pc_cuda::stream::Event::timing(&dev.device).map_err(pc_gpu::Error::from)?;
                        let e1 = pc_cuda::stream::Event::timing(&dev.device).map_err(pc_gpu::Error::from)?;
                        rt.ex.compute.record(&e0).map_err(pc_gpu::Error::from)?;
                        Some((e0, e1))
                    } else {
                        None
                    };
                    if seg_timing() && replayer.seg_ev.len() < 64 {
                        for _ in 0..64 {
                            replayer.seg_ev.push(pc_cuda::stream::Event::timing(&dev.device).map_err(pc_gpu::Error::from)?);
                        }
                    }
                    // PC_TL=<block label> (diagnostic): timing events after every step of that block where it ran (both
                    // devices), written to $PC_TL_OUT/<label>.tl after each run
                    let tl_all = pc_program::replay::tl_prefix().is_some_and(|p| b.label.starts_with(p));
                    if tl_all {
                        pc_program::replay::tl_stage(6);
                        pc_program::replay::TL.with(|t| t.borrow_mut().iter_mut().for_each(|tl| tl.on = true));
                    }
                    let tl_here = std::env::var("PC_TL").is_ok_and(|v| v == b.label);
                    if tl_here {
                        pc_program::replay::TL.with(|t| -> pc_program::Result<()> {
                            let mut g = t.borrow_mut();
                            if g.is_none() {
                                let cap = 4 * b.steps.len() + 256;
                                // SAFETY: plain allocation call
                                let buf = unsafe { pc_kernels::pc_stamp_alloc(cap) };
                                if buf.is_null() {
                                    return Err(pc_program::Error::Replay { block: b.label.clone(), msg: "PC_TL: cudaHostAlloc failed".into() });
                                }
                                *g = Some(pc_program::replay::Tl { label: b.label.clone(), buf, cap, marks: vec![], n: 0, on: false, cur: 0, runs: vec![] });
                            }
                            // marks accumulate over the runs: a graph segment's stamps carry the indices of its capture
                            // (written again at every replay), an eager step's those of its latest issue
                            let tl = g.as_mut().unwrap();
                            tl.on = true;
                            Ok(())
                        })?;
                    }
                    let info = replayer.run(b, &mut rt)?;
                    if tl_all {
                        pc_program::replay::TL.with(|t| t.borrow_mut().iter_mut().for_each(|tl| tl.on = false));
                        pc_program::replay::tl_stage(7);
                    }
                    if tl_here {
                        let there = rt.remote.as_deref().and(rlane_there);
                        pc_program::replay::TL.with(|t| -> pc_program::Result<()> {
                            let mut g = t.borrow_mut();
                            let tl = g.as_mut().unwrap();
                            tl.on = false;
                            dev.device.synchronize().map_err(pc_gpu::Error::from)?;
                            if let Some(th) = there {
                                // SAFETY: the remote device outlives the session's runs
                                let th: &pc_cuda::Device = unsafe { &*th };
                                th.make_current().map_err(pc_gpu::Error::from)?;
                                th.synchronize().map_err(pc_gpu::Error::from)?;
                                dev.device.make_current().map_err(pc_gpu::Error::from)?;
                            }
                            let mut out = String::new();
                            let mut last: std::collections::BTreeMap<(u32, u8), Vec<u32>> = std::collections::BTreeMap::new();
                            for &(i, d, k) in &tl.marks {
                                // the latest registration per (step, device); a step's several remote parts all
                                let e = last.entry((i, d)).or_default();
                                if d != 4 {
                                    e.clear();
                                }
                                e.push(k);
                            }
                            for (&(i, d), ks) in &last {
                              for &k in ks {
                                // SAFETY: k < cap, written by a completed stamp kernel (both devices synchronized)
                                let ns = unsafe { std::ptr::read_volatile(tl.buf.add(k as usize)) };
                                out.push_str(&format!("{i} {d} {ns}\n"));
                              }
                            }
                            let dir = std::env::var("PC_TL_OUT").unwrap_or_else(|_| ".".into());
                            let _ = std::fs::create_dir_all(&dir);
                            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{}.tl", b.label)), out);
                            Ok(())
                        })?;
                    }
                    if seg_timing() && !replayer.seg_kinds.is_empty() {
                        // PC_SEG_TIMING=1 (diagnostic): per replayed item (graph segment G / dynamic step D<i>), its span on
                        // this device's compute stream (every lane joins it at the item's end) and its host issue time
                        let n = replayer.seg_kinds.len();
                        replayer.seg_ev[n].sync().map_err(pc_gpu::Error::from)?;
                        let mut line = String::new();
                        for k in 0..n {
                            let ms = replayer.seg_ev[k].elapsed_ms(&replayer.seg_ev[k + 1]).map_err(pc_gpu::Error::from)?;
                            let kd = replayer.seg_kinds[k];
                            let nm = if kd == usize::MAX { "G".to_string() } else { format!("D{kd}") };
                            line.push_str(&format!(" {nm}:{ms:.2}/{:.2}", replayer.seg_host_us[k] / 1e3));
                        }
                        eprintln!("[seg] {}{line}", b.label);
                    }
                    if let Some((e0, e1)) = tev {
                        rt.ex.compute.record(&e1).map_err(pc_gpu::Error::from)?;
                        e1.sync().map_err(pc_gpu::Error::from)?;
                        let ms = e0.elapsed_ms(&e1).map_err(pc_gpu::Error::from)?;
                        eprintln!("[block-time] {} {:.3} ms ({})", b.label, ms, match info.served { Served::Replayed => "graph", Served::Captured => "captured", Served::Eager => "eager" });
                    }
                    info
                };
                pc_program::replay::tl_stream(6, 60, ex.compute.raw() as *mut std::ffi::c_void);
                if let Some(k) = kv.as_mut().filter(|_| kv_spread() > 0) {
                    k.trickle(ex, 1, 1)?;
                }
                for &(j, r) in outputs {
                    if lent.iter().any(|l| l.1 == j && l.3 == r) {
                        continue;
                    }
                    let o = b.output(j)?;
                    let label = b.label.clone();
                    let dst = regs.get_mut(r).ok_or_else(|| pc_program::Error::Replay { block: label, msg: format!("register {r}") })?;
                    copy_ct(ctx, &ex.compute, dst, o)?;
                }
                for &(j, u) in kvio.out {
                    if lent_kv.iter().any(|l| l.3 == u) {
                        continue;
                    }
                    // a state the block only read: its page and host copy stand
                    if kv_kept() && kvio.inp.iter().any(|&(i, v)| v == u && b.kept(i, j)) {
                        KV_KEPT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        continue;
                    }
                    KV_STORED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let o = b.output(j)?;
                    let k = kv.as_mut().ok_or_else(|| pc_program::Error::Replay { block: b.label.clone(), msg: "no pinned KV".into() })?;
                    copy_ct(ctx, &ex.compute, k.page(u)?, o)?;
                    if kv_held() && kvio.next.contains(&u) {
                        k.hold(ex, u)?;
                    } else {
                        if kv_spread() > 0 {
                            k.defer(ex, u, false)?;
                        } else {
                            k.store(ex, u)?;
                        }
                    }
                }
                // PC_KV_HOMES: a state written here that a helper keeps (a new K bucket), into its page there (this
                // device's stream writes it: the helper's next run forks after it)
                for &(j, page) in &out_pages {
                    let o = b.output(j)?;
                    // SAFETY: the page lives in the helper's replica lane for the session's life; nothing else touches it
                    // during this run (no input of the block is in it)
                    copy_ct(ctx, &ex.compute, unsafe { &mut *page }, o)?;
                }
                Ok(info)
            })();
            for &(_, _, s, r) in &lent {
                std::mem::swap(&mut b.slots[s as usize], &mut regs[r]);
            }
            if let Some(k) = kv.as_mut() {
                for &(_, _, s, u) in &lent_kv {
                    std::mem::swap(&mut b.slots[s as usize], k.page(u)?);
                    if res.is_ok() {
                        KV_STORED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if kv_held() && kvio.next.contains(&u) {
                            k.hold(ex, u)?;
                        } else {
                            if kv_spread() > 0 {
                                k.defer(ex, u, false)?;
                            } else {
                                k.store(ex, u)?;
                            }
                        }
                    }
                }
                // what the block before left to this one, which only read it
                for &(_, u) in kvio.inp.iter().filter(|_| res.is_ok()) {
                    if k.held(u) && !kvio.next.contains(&u) {
                        if kv_spread() > 0 {
                            k.defer(ex, u, false)?;
                        } else {
                            k.store(ex, u)?;
                        }
                    }
                }
            }
            res
        })
        .map_err(perr)?;
    if let Some(k) = kv.as_mut() {
        for &u in kvio.done {
            k.finalize(ex, u).map_err(perr)?;
        }
    }
    // the frame goes back to Copy behind this block (the next streaming block's rows were enqueued before it ran)
    if let (Some((_pos, f)), Some(r)) = (spos, ring.as_mut()) {
        r.release(ex, f).map_err(perr)?;
    }
    let ev1: u64 = locks.iter().map(|l| l.evictions()).sum();
    drop(rlane);
    pc_program::replay::tl_stream(7, 60, ex.compute.raw() as *mut std::ffi::c_void);
    // PC_PT_MIRROR_ASYNC: the session stream after this block's mirror copies (before its next staging)
    for r in remote.iter_mut().chain(helpers.iter_mut()) {
        r.replica_pts_done(&ex.compute)?;
        if rpos.is_some() {
            r.replica_stream_done(&dev.device)?;
        }
    }
    pc_program::replay::tl_stream(8, 60, ex.compute.raw() as *mut std::ffi::c_void);
    pc_program::replay::tl_stream(8, 70, ex.copy.raw() as *mut std::ffi::c_void);
    stats.runs += 1;
    stats.host_us += info.host_us;
    stats.launch_us += info.launch_us;
    if ev1 > ev0 {
        stats.cache_evictions_seen += ev1 - ev0;
        if replayer.stats.captures > 0 {
            return Err(PyRuntimeError::new_err(format!(
                "StC-first stage cache evicted {} entr(ies) while CUDA graphs that read it exist: raise Session(stc_cache=...)",
                ev1 - ev0
            )));
        }
    }
    let _ = gerr;
    if let (Some(t), Some(p), Some(l)) = (t_prof, t_pts, t_lane) {
        // PC_HOST_PROF=1 (diagnostic): this block's host time to the plaintext mirror, to the lanes' set-up, in all (ms)
        eprintln!("[host-prof] {} pts {:.3} lane {:.3} total {:.3} replay-host {:.3}", bounds[idx].label, p * 1e3, l * 1e3, t.elapsed().as_secs_f64() * 1e3, info.host_us / 1e3);
    }
    Ok(info)
}

/// PC_BLOCK_TIMING=1 (diagnostic): per block run, its device time (stderr).
fn block_timing() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_BLOCK_TIMING").is_ok_and(|v| v.trim() == "1"))
}

/// PC_SEG_TIMING=1 (diagnostic): per graph replay, each item's device span and host issue time (stderr).
fn seg_timing() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_SEG_TIMING").is_ok_and(|v| v.trim() == "1"))
}

/// PC_HOST_PROF=1 (diagnostic): per block, the host time of `run_block`'s parts (stderr).
/// PC_HOST_LAG=<runs> (diagnostic): at the start of each run, whether this device's compute stream had finished all
/// the work issued before it (an event recorded there and queried at once: the device waits for the host); every
/// <runs> runs a line with that count and the host time between run starts.
fn host_lag(dev: &pc_cuda::Device, s: &pc_cuda::Stream<pc_cuda::Compute>) -> PyResult<()> {
    use std::cell::RefCell;
    static EVERY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let every = *EVERY.get_or_init(|| std::env::var("PC_HOST_LAG").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    if every == 0 {
        return Ok(());
    }
    thread_local! {
        static LAG: RefCell<Option<(pc_cuda::Event, usize, usize, std::time::Instant)>> = const { RefCell::new(None) };
    }
    let e = |x: pc_cuda::Error| gerr(x.into());
    LAG.with(|l| -> PyResult<()> {
        let mut l = l.borrow_mut();
        if l.is_none() {
            *l = Some((pc_cuda::Event::new(dev).map_err(e)?, 0, 0, std::time::Instant::now()));
        }
        let (ev, runs, idle, t0) = l.as_mut().expect("set above");
        ev.record(s).map_err(e)?;
        *idle += ev.done().map_err(e)? as usize;
        *runs += 1;
        if *runs == every {
            eprintln!("[host-lag] {} runs: device idle at the run's start in {} ({:.1} ms of host per run)", runs, idle, t0.elapsed().as_secs_f64() * 1e3 / *runs as f64);
            (*runs, *idle, *t0) = (0, 0, std::time::Instant::now());
        }
        Ok(())
    })
}

fn host_prof() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_HOST_PROF").is_ok_and(|v| v.trim() == "1"))
}

/// K/V states written back / left as they are (PC_REPLICA_LOG prints them).
pub(crate) static KV_STORED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static KV_KEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// PC_KV_SPREAD (0 off): a block's cache copy-outs are issued a few at a time while the next block is launched (1), and
/// the reloads for the block after it too (2).
fn kv_spread() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_KV_SPREAD").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// PC_KV_WINDOW=<from>:<to>: where in a block's launches its cache copies go (PC_KV_SPREAD), in percent; 55:95.
/// `plan` (None): where the replica's plan has this device's link to the others idle.
fn kv_window() -> Option<(usize, usize)> {
    static V: std::sync::OnceLock<Option<(usize, usize)>> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let v = std::env::var("PC_KV_WINDOW").unwrap_or_default();
        let mut x = v.trim().split(':').map(|p| p.parse::<usize>().ok());
        match (x.next().flatten(), x.next().flatten()) {
            (Some(a), Some(b)) if a < b && b <= 100 => Some((a, b)),
            _ if v.trim() == "plan" => None,
            _ => Some((55, 95)),
        }
    })
}

/// PC_KV_HOLD (on by default, `0` / `off` off): a K/V state the next block reads stays on the device, that block stores it.
fn kv_held() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("PC_KV_HOLD").is_ok_and(|v| matches!(v.trim(), "0" | "off")))
}

/// PC_KV_KEEP (on by default, `0` / `off` off): a K/V state the block does not change is not written back.
fn kv_kept() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("PC_KV_KEEP").is_ok_and(|v| matches!(v.trim(), "0" | "off")))
}

/// PC_KV_LEND (on by default, `0` / `off` off): a K/V state a block updates in place is run in its page, not copied into
/// the block's slot and back.
fn kv_lend() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("PC_KV_LEND").is_ok_and(|v| matches!(v.trim(), "0" | "off")))
}

/// The K/V states whose page can stand in for the block's slot (input, output, slot, unit): in and out in one slot that
/// only ever holds ciphertexts the page's `rows` (by unit) limbs fit.
fn lent_pages(ctx: &pc_gpu::Context<'static, W, crate::session::M>, b: &pc_program::bind::Bound<'static, W>, kvio: &KvIo<'_>, rows: &dyn Fn(usize) -> usize) -> Vec<(usize, usize, u32, usize)> {
    let mut out: Vec<(usize, usize, u32, usize)> = vec![];
    for &(i, u) in kvio.inp {
        let Some(&(j, _)) = kvio.out.iter().find(|o| o.1 == u) else { continue };
        let (Some(x), Some(y)) = (b.inputs.get(i), b.outputs.get(j)) else { continue };
        let (Some(Some(l)), true) = (b.plain.get(x.1 as usize), x.1 == y.1) else { continue };
        if out.iter().any(|o| o.2 == x.1) || b.inputs.iter().filter(|z| z.1 == x.1).count() > 1 || b.outputs.iter().filter(|z| z.1 == x.1).count() > 1 {
            continue;
        }
        if pc_shadow::meta::top_limb(ctx.shape, (*l).min(x.2.level)).is_ok_and(|top| (top as usize) < rows(u)) {
            out.push((i, j, x.1, u));
        }
    }
    out
}

/// The block inputs whose register can stand in for their slot during the run, as (input, output, slot, register):
/// output (j, r) lands in input i's slot, input i reads register r (or zero), no other input reads r and no other
/// output writes it, and the slot is plain (`Bound::plain`) at levels within r's rows. Such a register is swapped
/// into the slot for the run: no copy in, no copy out (the graphs bake the register's address: `Captured`).
fn lent_slots(ctx: &pc_gpu::Context<'static, W, crate::session::M>, b: &pc_program::bind::Bound<'static, W>, ins: &[In<'_>], outputs: &[(usize, usize)], kvio: &KvIo<'_>, regs: &[Ct<'static, W>]) -> Vec<(usize, usize, u32, usize)> {
    let mut out = vec![];
    for (i, x) in ins.iter().enumerate() {
        let s = b.inputs[i].1;
        if kvio.inp.iter().any(|(p, _)| *p == i) {
            continue;
        }
        let Some(&(j, r)) = outputs.iter().find(|(j, _)| b.outputs.get(*j).is_some_and(|o| o.1 == s)) else { continue };
        let reads = |k: usize, y: &In<'_>| k != i && matches!(y, In::Reg(q) if *q == r);
        if !(matches!(x, In::Zero) || matches!(x, In::Reg(q) if *q == r)) || ins.iter().enumerate().any(|(k, y)| reads(k, y)) || outputs.iter().filter(|o| o.1 == r).count() != 1 {
            continue;
        }
        let (Some(Some(l)), Some(reg)) = (b.plain.get(s as usize), regs.get(r)) else { continue };
        match pc_shadow::meta::top_limb(ctx.shape, (*l).min(b.inputs[i].2.level)) {
            Ok(top) if reg.k() == 1 && (top as usize) < reg.buf.lay.nq => out.push((i, j, s, r)),
            _ => {}
        }
    }
    out
}

/// A zero block input's metadata: the compiled one, whose unknown scale (the compile leaves block-input scales
/// unknown) is the level's own scaling factor (what a rescaled K/V state carries, so the add it meets adjusts nothing).
fn zero_meta(ctx: &pc_gpu::Context<'static, W, crate::session::M>, want: pc_shadow::CtMeta) -> std::result::Result<pc_shadow::CtMeta, String> {
    let mut m = want;
    if want.nf == 0.0 {
        let top = pc_shadow::meta::top_limb(ctx.shape, want.level).map_err(|x| x.to_string())? as i32;
        m.nf = ctx.scale.sf(top).map_err(|x| x.to_string())?.powi(want.deg as i32);
    }
    Ok(m)
}

fn json_diff(a: &serde_json::Value, b: &serde_json::Value) -> Vec<String> {
    let mut out = vec![];
    fn walk(p: &str, a: &serde_json::Value, b: &serde_json::Value, out: &mut Vec<String>) {
        match (a, b) {
            (serde_json::Value::Object(x), serde_json::Value::Object(y)) => {
                let keys: std::collections::BTreeSet<&String> = x.keys().chain(y.keys()).collect();
                for k in keys {
                    let n = serde_json::Value::Null;
                    walk(&format!("{p}{}{k}", if p.is_empty() { "" } else { "." }), x.get(k).unwrap_or(&n), y.get(k).unwrap_or(&n), out);
                }
            }
            // the stamp's set fields bind (the plan contract); a field the plan left unset binds nothing
            _ if !b.is_null() && a != b => out.push(format!("{p}: {a} vs {b}")),
            _ => {}
        }
    }
    walk("", a, b, &mut out);
    out
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyProgram>()?;
    Ok(())
}

/// The replica lane (PC_REPLICA) of one helper for bound block `idx`: its binding with the mirrored slab swapped in,
/// `back` swapping it out again.
fn replica_lane<'r>(rp: Option<&'r mut crate::remote::ReplicaDev>, idx: usize, homed: &[(u32, usize)], kept: &[(u32, usize)], (ctx, there, here): (&pc_gpu::Context<'static, W, crate::session::M>, &pc_cuda::Device, &pc_cuda::Device), back: &mut Vec<SlabBack>) -> PyResult<Option<pc_program::replay::RemoteReplica<'r, 'static, W>>> {
    let Some(rp) = rp.filter(|rp| pc_program::lanes::mode() > 0 && rp.bounds.len() > idx) else {
        if !homed.is_empty() {
            return Err(PyRuntimeError::new_err("PC_KV_HOMES: a K/V state kept on a device without a replica lane"));
        }
        return Ok(None);
    };
    let crate::remote::ReplicaDev { bounds, slab, ev, join, fork, ops, ex, hand, work, dma, stream, kv, .. } = rp;
    bounds[idx].swap_slab(slab).map_err(perr)?;
    let (bp, sp): (*mut pc_program::bind::Bound<'static, W>, *mut pc_program::bind::Slab<'static, W>) = (&mut bounds[idx], slab);
    back.push(SlabBack(bp, sp));
    // PC_KV_HOMES: the states kept here into their slots, on the replica's stream ahead of the run. A page is written
    // only by this device's stream after a block that makes its bucket (program::run_block); the replica's stream has
    // waited on a later fork since (every block forks the lanes that keep its buckets). A copy, not the page in the
    // slot: a batched launch gathers whole-layout ciphertexts.
    if !homed.is_empty() {
        there.make_current().map_err(|x| gerr(x.into()))?;
        let r = homed.iter().try_for_each(|&(s, u)| {
            let page = kv.get(&u).ok_or_else(|| PyRuntimeError::new_err(format!("PC_KV_HOMES: no page for K/V unit {u} on this device")))?;
            let slot = bounds[idx].slots.get_mut(s as usize).ok_or_else(|| PyRuntimeError::new_err(format!("PC_KV_HOMES: replica slot {s}")))?;
            copy_ct(ctx, &ex.compute, slot, page).map_err(perr)
        });
        here.make_current().map_err(|x| gerr(x.into()))?;
        r?;
    }
    let dma = dma.as_ref().map(|(st, evs, j)| (st, &evs[..], j));
    // SAFETY: `bp` is this block's replica binding, borrowed by the run only; `back` (dropped after the lane) swaps the
    // slab back out
    // PC_KV_VHOMES: the pages the states this replica updates go back into after the run (replay `replica_keep`)
    let keep = kept
        .iter()
        .map(|&(sl, u)| kv.get_mut(&u).map(|pg| (sl, pg as *mut Ct<'static, W>)).ok_or_else(|| PyRuntimeError::new_err(format!("PC_KV_VHOMES: no page for K/V unit {u} on this device"))))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(Some(pc_program::replay::RemoteReplica { hand: &hand[..], work: work.as_mut(), ex, ops, b: unsafe { &mut *bp }, ev: &ev[..], fork: &*fork, join: &*join, owners: (None, None), dma, coeff: stream.as_mut().map(|s| &mut s.coeff), keep }))
}

/// Swaps the replica lane's slab back out of its binding when the run ends, whatever happened (`Bound::swap_slab`).
struct SlabBack(*mut pc_program::bind::Bound<'static, W>, *mut pc_program::bind::Slab<'static, W>);

impl Drop for SlabBack {
    fn drop(&mut self) {
        // SAFETY: both outlive the run (the session's replica lane); nothing else borrows them once the lane is gone
        let _ = unsafe { (*self.0).swap_slab(&mut *self.1) };
    }
}

/// PC_KV_VHOMES=1: a K/V state a helper keeps may be one the block updates (the V pair buckets).
fn vhomes() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_KV_VHOMES").is_ok_and(|v| !matches!(v.trim(), "" | "0" | "off")))
}

/// PC_KV_HOMES: a block's K/V states kept on helpers (`PlanSpec::kv_home`).
struct KvHomes {
    /// (input, unit, slot, device): read here from the helper's page
    inp: Vec<(usize, usize, u32, u8)>,
    /// (output, unit, device)
    out: Vec<(usize, usize, u8)>,
    /// PC_KV_VHOMES: (output, unit, slot, device) of the states a helper reads and updates in place
    rw: Vec<(usize, usize, u32, u8)>,
    /// PC_REPLICA_CHECK: this device holds and loads them too
    check: bool,
}

impl KvHomes {
    fn of(b: &pc_program::bind::Bound<'static, W>, kvio: &KvIo<'_>, homes: &[(u8, usize)]) -> pc_program::Result<Self> {
        let home = |u: usize| homes.get(u).map_or(0, |h| h.0);
        let inp: Vec<(usize, usize, u32, u8)> = kvio.inp.iter().filter(|x| home(x.1) > 0).map(|&(i, u)| (i, u, b.inputs[i].1, home(u))).collect();
        let out: Vec<(usize, usize, u8)> = kvio.out.iter().filter(|x| home(x.1) > 0).map(|&(j, u)| (j, u, home(u))).collect();
        let mut rw = vec![];
        for &(i, u, s, d) in &inp {
            // the helper's page stands in for the slot: a state in a slot of its own, which the block only reads, or
            // (PC_KV_VHOMES: a V state) updates there: the writer runs there and the helper puts the new version into
            // its page after the run
            if b.inputs.iter().filter(|x| x.1 == s).count() != 1 {
                return Err(pc_program::Error::Replay { block: b.label.clone(), msg: format!("PC_KV_HOMES: K/V unit {u} (input {i}, slot {s}) is kept on device {d} but shares its slot") });
            }
            for o in kvio.out.iter().filter(|o| o.1 == u && !b.kept(i, o.0)) {
                if !vhomes() {
                    return Err(pc_program::Error::Replay { block: b.label.clone(), msg: format!("PC_KV_HOMES: K/V unit {u} (input {i}, slot {s}) is kept on device {d} but the block writes it (PC_KV_VHOMES off)") });
                }
                rw.push((o.0, u, b.outputs[o.0].1, d));
            }
        }
        Ok(KvHomes { inp, out, rw, check: pc_program::replay::replica_check() })
    }
    fn is_empty(&self) -> bool {
        self.inp.is_empty() && self.out.is_empty()
    }
    /// (slot, unit) of the states device `d` keeps
    fn on(&self, d: u8) -> Vec<(u32, usize)> {
        self.inp.iter().filter(|h| h.3 == d).map(|h| (h.2, h.1)).collect()
    }
    /// (output slot, unit) of the states device `d` updates and keeps
    fn kept_on(&self, d: u8) -> Vec<(u32, usize)> {
        self.rw.iter().filter(|h| h.3 == d).map(|h| (h.2, h.1)).collect()
    }
}
