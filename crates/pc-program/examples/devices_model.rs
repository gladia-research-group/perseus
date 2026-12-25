//! Offline model of a prefill block on several GPUs (no GPU, no keys): saved programs (`Program::save`) bound on the host
//! device with stand-in keys and routes, placed by the runtime's own planner (`replica::plan`), then replayed step by step
//! on the plan's devices, copies and waits with measured step times.
//!   devices_model <devices> <program>...     (PC_* switches as in a run; PC_REMOTE_DEVICE set, so they read as one)
//! Prints per block: the planner's estimate, the replay (ms), the bound max(work / devices, critical path), slots, bytes
//! copied. MODEL_BW=<GB/s> MODEL_LAT=<ms>: the links. Times: a step profile of the Llama prefill on one RTX PRO 6000.
use pc_cuda::{Arena, Compute, Device, Stream};
use pc_core::modmul::Barrett64;
use pc_gpu::bts::{BtsCx, BtsKeyRing, BtsRoute, BtsWorkShape, MemReq, RouteKind, Staged};
use pc_gpu::ks::KsKeyRef;
use pc_gpu::matmul::pcmm::{even_parts, finish_groups_parts};
use pc_gpu::{Ct, Layout};
use pc_program::bind::{BindEnv, Bound, ScalarTable, StepOp, UnitKind, NONE};
use pc_program::replica::{plan, PlanInputs, ReplicaSched};
use pc_program::replay::Routes;
use pc_program::Program;
use pc_shadow::{CtMeta, Route, Shadow};
use std::collections::HashMap;
use std::ffi::c_void;

type W = u32;
type M = Barrett64;

struct Key;
impl KsKeyRef for Key {
    fn b_ptr(&self) -> *const c_void {
        std::ptr::null()
    }
    fn a_ptr(&self) -> Option<*const c_void> {
        Some(std::ptr::null())
    }
    fn seed_ptr(&self) -> Option<*const u32> {
        None
    }
    fn galois(&self) -> u64 {
        1
    }
    fn digit_stride(&self) -> usize {
        1
    }
    fn dnum(&self) -> usize {
        3
    }
    fn q_band(&self) -> usize {
        50
    }
}
struct Ring;
impl BtsKeyRing for Ring {
    fn rot(&self, _: i64) -> pc_gpu::Result<&dyn KsKeyRef> {
        Ok(&Key)
    }
    fn conj(&self) -> pc_gpu::Result<&dyn KsKeyRef> {
        Ok(&Key)
    }
    fn relin(&self) -> pc_gpu::Result<&dyn KsKeyRef> {
        Ok(&Key)
    }
    fn dense_to_sparse(&self) -> pc_gpu::Result<&dyn KsKeyRef> {
        Ok(&Key)
    }
    fn sparse_to_dense(&self) -> pc_gpu::Result<&dyn KsKeyRef> {
        Ok(&Key)
    }
}
struct NoRoute(RouteKind, usize);
impl BtsRoute<'static, W, M> for NoRoute {
    fn kind(&self) -> RouteKind {
        self.0
    }
    fn landing(&self, _: &Shadow, m: &CtMeta, _: &Route) -> pc_gpu::Result<CtMeta> {
        Ok(*m)
    }
    fn run(&self, _: &mut BtsCx<'_, 'static, W, M>, _: &mut [Ct<'static, W>], _: &Route) -> pc_gpu::Result<()> {
        unreachable!("the model runs nothing")
    }
    fn staged(&self) -> Option<&dyn Staged<'static, W, M>> {
        None
    }
    fn mem(&self) -> (MemReq, BtsWorkShape) {
        (MemReq::default(), BtsWorkShape { k_max: self.1, g_max: 1, em_slots: 0, em_kk: 1, spare: 0 })
    }
}

fn env(k: &str, d: f64) -> f64 {
    std::env::var(k).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(d)
}

/// A finish's descriptor: (ccmm, inputs, outputs' raise drops, linear or site).
fn finish(desc: &str) -> (bool, usize, Vec<u32>, String) {
    let v: serde_json::Value = serde_json::from_str(desc).expect("a finish descriptor");
    let u = |k: &str| v[k].as_u64().unwrap_or(0) as usize;
    let d = u("raise_drop") as u32;
    let drops = v["raise_drops"].as_array().map_or(vec![d; u("n_out")], |a| a.iter().map(|x| x.as_u64().unwrap_or(0) as u32).collect());
    (v["op"] == "ccmm", u("n_in"), drops, v["linear"].as_str().or(v["site"].as_str()).unwrap_or("").to_string())
}

/// The outputs a finish leaves on the helpers, as its service deals them (PCMM batch 2, per drop; CCMM).
fn owned(b: &Bound<'_, W>, i: usize, devs: usize) -> Vec<(u32, u8)> {
    if let StepOp::Finish { f } = &b.steps[i].op {
        let fs = &b.finishes[*f as usize];
        let (ccmm, _, drops, _) = finish(&fs.desc);
        if ccmm {
            return fs.outs.iter().copied().zip(pc_program::fleet::output_devices(drops.len(), devs)).filter(|o| o.1 > 0).collect();
        }
        let (gs, parts) = finish_groups_parts(&drops, 2, true, devs).expect("groups");
        let mut at = gs.len() - parts.iter().sum::<usize>();
        let mut v = vec![];
        for (h, p) in parts.iter().enumerate() {
            v.extend(gs[at..at + p].iter().flatten().map(|&m| (fs.outs[m], h as u8 + 1)));
            at += p;
        }
        return v;
    }
    match b.unit_of.get(i).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]) {
        Some(u) if u.lo as usize == i && matches!(u.kind, UnitKind::Refresh { .. }) => {
            let of = even_parts((u.hi - u.lo) as usize, devs).into_iter().enumerate().flat_map(|(d, n)| std::iter::repeat_n(d as u8, n));
            (u.lo as usize..).zip(of).filter(|x| x.1 > 0).map(|(j, d)| (b.steps[j].out, d)).collect()
        }
        _ => vec![],
    }
}

/// Measured ms of a step (one RTX PRO 6000, 128-token Llama prefill, 23 Dec kernels scaled by MODEL_SCALE).
fn ms(b: &Bound<'_, W>, i: usize) -> f64 {
    match &b.steps[i].op {
        StepOp::Bootstrap { route, kind, .. } => match kind {
            RouteKind::Dense if route.real => 10.5,
            RouteKind::Dense => 12.08,
            RouteKind::Sparse(n) if *n >= 2048 => 10.95,
            _ => 6.78,
        },
        StepOp::Rotate { g, .. } if *g == NONE => 0.005,
        StepOp::Rotate { .. } | StepOp::Conjugate { .. } => 0.052,
        StepOp::RotateSum { l, .. } => 0.052 * (b.step_lists.get(*l as usize).map_or(1, |v| v.len()) as f64 + 1.0),
        StepOp::Mult | StepOp::Square | StepOp::MultRescale { .. } => 0.089,
        StepOp::Rescale => 0.03,
        StepOp::MultPt(_) | StepOp::AddPt(_) => 0.007,
        _ => 0.016,
    }
}

/// A finish on `devs` devices: each device's busy ms. PCMM: the measured ms an output, dealt with the outputs (the inputs'
/// stage and the product are dealt alike). CCMM (measured shares): 32 conversions of 0.93, a product of 8, the refreshes;
/// `conv`: the devices the conversions are dealt to (2 before `Fleet` deals them).
fn finish_ms(desc: &str, own: &[(u32, u8)], devs: usize, conv: usize) -> Vec<f64> {
    let (ccmm, _, drops, name) = finish(desc);
    let n = drops.len();
    let mut cnt = vec![0usize; devs];
    own.iter().for_each(|o| cnt[o.1 as usize] += 1);
    cnt[0] = n - own.len();
    let has = |x: &str| name.contains(x);
    if ccmm {
        let r = if has("qk") { 12.3 } else { 9.1 };
        let c = even_parts(32, conv.min(devs));
        return (0..devs).map(|d| c.get(d).map_or(0.0, |&k| 0.93 * k as f64) + if devs == 1 { 8.0 } else if d < 2 { 4.4 } else { 0.0 } + r * cnt[d] as f64).collect();
    }
    let per = if has("gate_up") { 8.536 } else if has("qkv") { 9.83 } else if has("down") { 12.552 } else { 9.4 };
    cnt.iter().map(|&k| per * k as f64).collect()
}

struct Out {
    end: f64,
    busy: Vec<f64>,
    bytes: f64,
}

/// The plan replayed: in-order streams per device, a copy stream per receiver, a sender's link shared.
fn replay(b: &Bound<'_, W>, rs: &ReplicaSched, devs: usize, scale: f64, copy: &dyn Fn(u32) -> f64, conv: usize, order: bool) -> Out {
    let n = b.steps.len();
    let (mut t, mut ce) = (vec![0.0f64; devs], vec![0.0f64; devs]);
    let mut link: Vec<Vec<(f64, f64)>> = vec![vec![]; devs];
    let mut busy = vec![0.0; devs];
    let mut ev: HashMap<u32, f64> = HashMap::new();
    let (mut bytes, mut lv) = (0.0, HashMap::<u32, u32>::new());
    b.inputs.iter().for_each(|x| {
        lv.insert(x.1, x.2.level);
    });
    let at = |ev: &HashMap<u32, f64>, w: &[u32]| w.iter().map(|q| ev.get(q).copied().unwrap_or(0.0)).fold(0.0, f64::max);
    let mut i = 0;
    while i < n {
        for &c in rs.early.get(i).into_iter().flatten() {
            let x = &rs.xc[c as usize];
            let m = copy(lv.get(&x.slot).copied().unwrap_or(0));
            let from = at(&ev, &x.waits).max(if order { ce[x.to as usize] } else { 0.0 });
            let s = pc_program::replica::sim::link(&mut link[x.from as usize], from, m);
            ce[x.to as usize] = s + m;
            ev.insert(n as u32 + c, s + m);
            bytes += m;
        }
        let hi = match b.unit_of.get(i).filter(|&&u| u != NONE).map(|&u| u as usize) {
            Some(u) if !rs.split_unit.get(u).copied().unwrap_or(false) => b.units[u].hi as usize,
            _ => i + 1,
        };
        let c: f64 = (i..hi).map(|j| ms(b, j)).sum::<f64>() * scale * if hi > i + 1 && matches!(b.steps[i].op, StepOp::Bootstrap { .. }) { env("MODEL_PAIR", 1.0) } else { 1.0 };
        let own = &rs.own[i];
        let d0 = rs.dev[i] as usize;
        let w0 = at(&ev, &rs.wait[i]).max(rs.copies[i].iter().map(|x| ev.get(&x.1).copied().unwrap_or(0.0)).fold(0.0, f64::max));
        let split = match &b.steps[i].op {
            StepOp::Finish { f } => Some(finish_ms(&b.finishes[*f as usize].desc, own, devs, conv).into_iter().map(|x| x * scale).collect::<Vec<_>>()),
            _ if !own.is_empty() => Some(even_parts(hi - i, devs).into_iter().map(|k| c * k as f64 / (hi - i) as f64).collect()),
            _ => None,
        };
        let end = if let Some(v) = split {
            // the inputs lie on this device: every part starts after its stream reaches the step
            let s = t[0].max(w0);
            let mut end = 0.0f64;
            for (d, x) in v.into_iter().enumerate().filter(|x| x.1 > 0.0 || x.0 == 0) {
                t[d] = t[d].max(s) + x;
                busy[d] += x;
                end = end.max(t[d]);
            }
            t[0] = t[0].max(end);
            end
        } else {
            for e in (0..devs).filter(|&e| rs.dup[i] >> e & 1 != 0) {
                let w = rs.dup_wait.get(&(i as u32, e as u8)).map_or(0.0, |w| at(&ev, w));
                t[e] = t[e].max(w) + c;
                busy[e] += c;
                ev.insert(pc_program::replica::dup_id(i as u32, e as u8), t[e]);
            }
            t[d0] = t[d0].max(w0) + c;
            busy[d0] += c;
            t[d0]
        };
        if std::env::var_os("MODEL_REGIONS").is_some() && matches!(b.steps[i].op, StepOp::Finish { .. }) {
            eprintln!("  finish at step {i}: from {:.1} to {end:.1}, busy {busy:.1?}", w0);
        }
        for j in i..hi {
            ev.insert(j as u32, end);
            let (_, w) = pc_program::schedule::rw(b, &b.steps[j]);
            for s in w {
                lv.insert(s, b.steps[j].meta.level);
            }
        }
        i = hi;
    }
    for x in &rs.out_copies {
        ce[0] = ce[0].max(ev.get(&x.1).copied().unwrap_or(0.0)) + copy(lv.get(&x.0).copied().unwrap_or(0));
    }
    Out { end: t.iter().chain(&ce).copied().fold(0.0, f64::max), busy, bytes }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let devs: usize = args[0].parse().expect("devices");
    let dev = Device::open_host();
    let lay = Layout { n: 65536, nq: 51, kp: 17 };
    let (bw, lat, scale) = (env("MODEL_BW", 38.0), env("MODEL_LAT", 0.02), env("MODEL_SCALE", 48.42 / 53.93));
    let conv = env("MODEL_CONV", devs as f64) as usize;
    let cp = |level: u32| lat + 2.0 * f64::from(51u32.saturating_sub(level).max(1)) * 65536.0 * 4.0 / (bw * 1e6);
    let (mut tot, mut est, mut busy, mut mb, mut lone) = (0.0, 0.0, vec![0.0; devs], 0.0, 0.0);
    for f in &args[1..] {
        let mut p = Program::load(f).expect("a saved program");
        let (b0, s0) = (p.mem.bytes, p.mem.slot_bytes.len());
        if let Some(d) = std::env::var("MODEL_ORDER").ok().and_then(|v| v.parse::<usize>().ok()) {
            if d > 0 {
                pc_program::compile::weave::list(&mut p, d);
            }
            for o in &mut p.ops {
                o.inplace = false;
                if let pc_program::Kind::Batched(m) = &mut o.kind {
                    m.iter_mut().for_each(|x| x.inplace = false);
                }
            }
            pc_program::compile::alloc::alloc(&mut p, 51, 262144);
        }
        let arena: &'static Arena = Box::leak(Box::new(Arena::new(&dev, (2 << 20) - 256).expect("arena")));
        let s = Stream::<Compute>::new(&dev).expect("stream");
        let km = env("MODEL_KMAX", 4.0) as usize;
        let rl: Vec<NoRoute> = p.bts_sites.iter().map(|x| RouteKind::of(&x.route, 65536)).fold(vec![], |mut v: Vec<RouteKind>, k| {
            if !v.contains(&k) {
                v.push(k);
            }
            v
        }).into_iter().map(|k| NoRoute(k, if k == RouteKind::Dense || k == RouteKind::StcFirst { km } else { 1 })).collect();
        let mut routes = Routes::<'_, 'static, W, M>::new();
        rl.iter().for_each(|r| routes.add(r));
        let sc = ScalarTable::new();
        let b = Bound::<'static, W>::new_shared(&p, &BindEnv { arena, stream: &s, lay, keys: &Ring, stage: None, scalars: &sc, streams: None }, &routes, &[]).expect("bind");
        let one = ReplicaSched { dev: vec![0; b.steps.len()], copies: vec![vec![]; b.steps.len()], wait: vec![vec![]; b.steps.len()], own: vec![vec![]; b.steps.len()], dup: vec![0; b.steps.len()], ..Default::default() };
        let base = replay(&b, &one, 1, scale, &cp, 1, true);
        let own = |i: usize| owned(&b, i, devs);
        let rs = plan(&b, &PlanInputs { devs, holds: &|_| true, pt_ok: &|_| true, sums: false, owned: &own, copy_ms: &cp, home_of: &|_| None, force_all: false });
        let o = replay(&b, &rs, devs, scale, &cp, conv, true);
        println!("{} one {:.1} plan {:.1} replay {:.1} busy {:.1?} moved {} copies {} slots {s0} -> {}, {:.2} -> {:.2} GB", p.block, base.end, rs.base_ms - rs.saving_ms, o.end, o.busy, rs.moved, rs.n_copies, p.mem.slot_bytes.len(), b0 as f64 / 1e9, p.mem.bytes as f64 / 1e9);
        tot += o.end;
        lone += base.end;
        est += rs.base_ms - rs.saving_ms;
        mb += o.bytes;
        busy.iter_mut().zip(&o.busy).for_each(|(a, x)| *a += x);
    }
    println!("TOTAL devices {devs}: one {:.2} s, replay {:.2} s (x{:.2}), planner {:.2} s, busy {:.2?} s, copies {:.2} s of link time", lone / 1e3, tot / 1e3, lone / tot, est / 1e3, busy.iter().map(|x| x / 1e3).collect::<Vec<_>>(), mb / 1e3);
}
