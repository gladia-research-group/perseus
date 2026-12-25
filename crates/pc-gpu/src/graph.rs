//! CUDA-graph capture and replay of a whole bootstrap batch (replay = one `GraphExec` per program on `compute`).
//!
//! A graph bakes every device address and host-side decision of the captured refresh, so an entry is keyed by
//! everything those depend on: `GraphKey` = (route, entry level, degree, scale, K, entry phase). The batch is gathered
//! into the fixed `BatchSlots` buffer before a launch and scattered back after (two copy launches per member, cheaper
//! than a capture + instantiate per input address). Per-call constants are held by a `ConstRing` lease, on-demand
//! route caches refuse a miss during capture (`CaptureLock`); details: docs/ARCHITECTURE.md "pc-gpu CUDA graphs".
//! The first call of a key computes its result eagerly (a capture records without executing), then captures;
//! later calls replay.
use crate::bts::batch::{put, take, BatchKey, BatchSlots, BtsBatch};
use crate::bts::{BtsCx, BtsRoute, RouteKind};
use crate::context::{DevStrategy, DevWord};
use crate::ct::Ct;
use crate::error::{shape, Error, Result};
use crate::poly::Layout;
use pc_cuda::{Arena, Compute, GraphExec, Stream};
use pc_shadow::{CtMeta, Route};
use std::time::Instant;

/// A cache a refresh fills on demand: locked while a capture runs, watched for evictions.
pub trait CaptureLock {
    fn set_locked(&self, on: bool);
    /// Monotone eviction counter.
    fn evictions(&self) -> u64;
}

impl<W: DevWord> CaptureLock for crate::bts::stc_first::StageCache<'_, W> {
    fn set_locked(&self, on: bool) {
        crate::bts::stc_first::StageCache::set_locked(self, on)
    }
    fn evictions(&self) -> u64 {
        self.stats().evictions
    }
}

/// A cache a captured graph must not read at all (an LRU whose keys change per call, e.g. the CCMM's stc_high
/// caches): any access while a capture runs is refused, so its callers run eager between the graph segments.
/// Its evictions are not watched (no graph reads it).
pub struct ForbidLock<'r, 'a, W: DevWord>(pub &'r crate::bts::stc_first::StageCache<'a, W>);

impl<W: DevWord> CaptureLock for ForbidLock<'_, '_, W> {
    fn set_locked(&self, on: bool) {
        self.0.set_forbidden(on)
    }
    fn evictions(&self) -> u64 {
        0
    }
}

/// What one graph is specialized to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GraphKey {
    pub batch: BatchKey,
    /// Ciphertexts per launch.
    pub k: usize,
    /// Which program of the route (0 = the whole refresh `BtsRoute::run`; callers capturing a staged sub-sequence
    /// pick their own tags, e.g. the PCMM finish from `Phase::Folded`).
    pub entry: u32,
}

/// Counters (setup report / bench).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GraphStats {
    pub captures: usize,
    pub replays: usize,
    pub invalidations: usize,
    /// Host ms spent capturing + instantiating (sum).
    pub capture_ms: f64,
}

struct Entry {
    key: GraphKey,
    exec: GraphExec,
    out: CtMeta,
    lease: Vec<usize>,
}

/// How a call was served.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Served {
    /// First call of the key: eager run, then captured.
    Captured,
    Replayed,
}

/// The graphs of the bootstrap batches of a session, over one fixed gather/scatter buffer.
pub struct BtsGraphs<'a, W: DevWord> {
    pub slots: BatchSlots<'a, W>,
    entries: Vec<Entry>,
    /// Entry bound (`bts.graphs`): graphs are host and device resources; the compiler knows the key set.
    pub cap: usize,
    pub stats: GraphStats,
}

/// Raw stream access for a capture while the refresh borrows the executor mutably: the capture only begins and
/// ends on the handle, the refresh issues its work on the same stream through `cx`.
fn capture<R>(s: *const Stream<Compute>, f: impl FnOnce() -> Result<R>) -> Result<(GraphExec, R)> {
    // SAFETY: `s` points at the executor's compute stream, alive for the call
    let s = unsafe { &*s };
    let mut err = None;
    let r = s.capture(|_| {
        f().map_err(|e| {
            err = Some(e);
            pc_cuda::Error::Unavailable("bootstrap under capture")
        })
    });
    match (r, err) {
        (_, Some(e)) => Err(e),
        (r, None) => Ok(r?),
    }
}

impl<'a, W: DevWord> BtsGraphs<'a, W> {
    /// Arena bytes (MemPlan section "bts.batch").
    pub fn bytes(lay: &Layout, k_max: usize) -> usize {
        BatchSlots::<W>::bytes(lay, k_max)
    }
    pub fn new(arena: &'a Arena, lay: Layout, k_max: usize, cap: usize) -> Result<Self> {
        Ok(BtsGraphs { slots: BatchSlots::new(arena, lay, k_max)?, entries: Vec::new(), cap, stats: GraphStats::default() })
    }
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn keys(&self) -> Vec<GraphKey> {
        self.entries.iter().map(|e| e.key).collect()
    }

    /// Drop every graph (after the lane drained) and return their constant slots.
    pub fn clear<M: DevStrategy<W>>(&mut self, cx: &mut BtsCx<'_, 'a, W, M>) -> Result<()> {
        cx.ex.compute.sync()?;
        for e in self.entries.drain(..) {
            cx.ops.ring.release(&e.lease);
        }
        Ok(())
    }

    /// Refresh batch `b` with the whole route (graph program 0).
    pub fn run_route<M: DevStrategy<W>>(
        &mut self,
        route: &dyn BtsRoute<'a, W, M>,
        cx: &mut BtsCx<'_, 'a, W, M>,
        b: &mut BtsBatch<'_, 'a, W>,
        locks: &[&dyn CaptureLock],
    ) -> Result<Served> {
        let r = b.route;
        self.run(cx, b, 0, locks, |cx, x| route.run(cx, std::slice::from_mut(x), &r))
    }

    /// Run `f` (a refresh program over one K-batch `Ct`, deterministic in its key) on batch `b` through the fixed
    /// slots: replay its graph, or, on the first call of the key, run it eagerly and capture it.
    pub fn run<M: DevStrategy<W>>(
        &mut self,
        cx: &mut BtsCx<'_, 'a, W, M>,
        b: &mut BtsBatch<'_, 'a, W>,
        entry: u32,
        locks: &[&dyn CaptureLock],
        mut f: impl FnMut(&mut BtsCx<'_, 'a, W, M>, &mut Ct<'a, W>) -> Result<()>,
    ) -> Result<Served> {
        self.slots.gather(cx, b)?;
        let key = GraphKey { batch: b.key(), k: b.k(), entry };
        if let Some(e) = self.entries.iter().find(|e| e.key == key) {
            e.exec.launch(&cx.ex.compute)?;
            self.slots.x.meta = e.out;
            self.slots.scatter(cx, b)?;
            self.stats.replays += 1;
            return Ok(Served::Replayed);
        }
        if self.entries.len() >= self.cap {
            return Err(Error::Mem { knob: "bts.graphs", value: self.cap, msg: format!("graph table full; key {key:?} not captured") });
        }
        // first call: eager (warms the route's caches), result scattered
        let in_meta = self.slots.x.meta;
        let ev0: Vec<u64> = locks.iter().map(|l| l.evictions()).collect();
        f(cx, &mut self.slots.x)?;
        let out = self.slots.x.meta;
        self.slots.scatter(cx, b)?;
        if locks.iter().zip(&ev0).any(|(l, &e)| l.evictions() != e) && !self.entries.is_empty() {
            // a cache entry an earlier graph reads may have been rebuilt for another key
            self.clear(cx)?;
            self.stats.invalidations += 1;
        }
        // capture (no execution): fixed slots, leased constants, locked caches
        let t = Instant::now();
        self.slots.x.meta = in_meta;
        cx.ops.ring.lease_begin(&cx.ex.compute)?;
        locks.iter().for_each(|l| l.set_locked(true));
        let sp: *const Stream<Compute> = &cx.ex.compute;
        let x = &mut self.slots.x;
        let r = capture(sp, || f(cx, x));
        locks.iter().for_each(|l| l.set_locked(false));
        let lease = cx.ops.ring.lease_end(&cx.ex.compute);
        let (exec, ()) = match r {
            Ok(v) => v,
            Err(e) => {
                if let Ok(l) = &lease {
                    cx.ops.ring.release(l);
                }
                return Err(e);
            }
        };
        let lease = lease?;
        if self.slots.x.meta != out {
            cx.ops.ring.release(&lease);
            return Err(shape("bts graph", format!("captured refresh lands at {:?}, its eager run at {out:?} (non-deterministic program)", self.slots.x.meta)));
        }
        self.stats.capture_ms += t.elapsed().as_secs_f64() * 1e3;
        self.stats.captures += 1;
        self.entries.push(Entry { key, exec, out, lease });
        Ok(Served::Captured)
    }
}

/// PC_BTS_GRAPHS (read once; off by default): the single refreshes of a program that is issued eagerly run from graphs of
/// their own (`RefreshGraphs`). `1`: up to 256 of them, `<n>` > 1: up to n.
pub fn refresh_graphs() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("PC_BTS_GRAPHS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0) {
        1 => 256,
        n => n,
    })
}

/// Level, degree, scale (bits) and slots of a refresh's input.
type RefreshKey = (u32, u8, u64, u32);

/// PC_BTS_GRAPHS_CHECK=1 (diagnostic): every replay also runs eagerly from the same input; differing words are an error.
fn refresh_check() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_BTS_GRAPHS_CHECK").is_ok_and(|v| v.trim() == "1"))
}

struct Refresh {
    route: Route,
    key: RefreshKey,
    exec: GraphExec,
    out: CtMeta,
}

/// Graphs of single refreshes inside an eagerly issued program. A block's own constants change with the token, a refresh's
/// follow from its route and its input's metadata, so one graph per such key serves every block and token. The input is
/// copied into one fixed ciphertext, refreshed there and copied out: the same launches on the same words.
///
/// What a graph bakes besides that buffer: constant-ring units (leased, never returned while the graph lives) and the
/// entries of the on-demand caches (`locks`). An eviction from one of them rebuilds an entry some graph may read, so the
/// first one seen drops every graph and the refreshes run eagerly from then on: size the caches for every key.
pub struct RefreshGraphs {
    list: Vec<Refresh>,
    cap: usize,
    /// the caches' evictions at the first call; the stream the graphs were captured on; the fixed buffer
    base: Option<(u64, pc_cuda::RawStream, *const std::ffi::c_void)>,
    lease: Vec<usize>,
    /// no further captures (table full, memory, ring); no graphs at all
    full: bool,
    off: bool,
    /// keys whose landing does not follow from the input's metadata: always eager
    skip: Vec<(Route, RefreshKey)>,
    /// Set while whole blocks replay from graphs of their own (their eager first run needs none of these).
    pub paused: bool,
    pub stats: GraphStats,
    /// Refreshes left to the caller while switched on.
    pub eager: usize,
}

impl RefreshGraphs {
    pub fn new(cap: usize) -> Self {
        RefreshGraphs { list: Vec::new(), cap, base: None, lease: Vec::new(), full: false, off: cap == 0, skip: Vec::new(), paused: false, stats: GraphStats::default(), eager: 0 }
    }
    pub fn len(&self) -> usize {
        self.list.len()
    }
    pub fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    fn say(&self, what: &str) {
        eprintln!("[bts graphs] {what}; {} graphs, {} replays, {} eager", self.list.len(), self.stats.replays, self.eager);
    }

    /// Drop every graph (after the lane drained), return their constants.
    pub fn clear<W: DevWord, M: DevStrategy<W>>(&mut self, cx: &mut BtsCx<'_, '_, W, M>) -> Result<()> {
        cx.ex.compute.sync()?;
        self.list.clear();
        cx.ops.ring.release(&std::mem::take(&mut self.lease));
        Ok(())
    }

    /// `x` = the refresh of `src` (None: of `x` itself) on `r` through the fixed buffer `slot` (one that nothing else holds
    /// words in across this call). False: not done, the caller runs the route itself.
    #[allow(clippy::too_many_arguments)]
    pub fn refresh<'a, W: DevWord, M: DevStrategy<W>>(&mut self, r: &dyn BtsRoute<'a, W, M>, cx: &mut BtsCx<'_, 'a, W, M>, slot: &mut Ct<'a, W>, src: Option<&Ct<'a, W>>, x: &mut Ct<'a, W>, route: &Route, locks: &[&dyn CaptureLock]) -> Result<bool> {
        let lay = cx.ctx.lay;
        let fits = |c: &Ct<'a, W>| c.k() == 1 && c.buf.lay == lay;
        // under a block's own capture the refresh is part of that graph; SPRU holds state of its own
        if self.off || self.paused || !fits(x) || !src.map_or(true, fits) || matches!(r.kind(), RouteKind::Spru { .. }) || cx.ops.ring.leasing() {
            return Ok(false);
        }
        let evictions = locks.iter().map(|l| l.evictions()).sum::<u64>();
        let here = (cx.ex.compute.raw(), slot.buf.buf.vptr());
        let &mut (ev, stream, buf) = self.base.get_or_insert((evictions, here.0, here.1));
        if evictions != ev {
            self.clear(cx)?;
            self.stats.invalidations += 1;
            self.off = true;
            self.say("a cached stage was evicted (raise --stc-cache): off");
            return Ok(false);
        }
        let m = src.map_or(x.meta, |c| c.meta);
        let key = (m.level, m.deg, m.nf.to_bits(), m.slots);
        let at = self.list.iter().position(|e| e.route == *route && e.key == key);
        if (stream, buf) != here || (at.is_none() && (self.full || self.list.len() >= self.cap || self.skip.contains(&(*route, key)))) {
            self.eager += 1;
            return Ok(false);
        }
        // work forked off compute may still use the workspaces, and a graph waits for compute's tail only
        cx.ex.join_aux()?;
        slot.buf.k = 1;
        slot.meta = m;
        put(cx.ctx, &cx.ex.compute, slot, 0, src.unwrap_or(x))?;
        let landing = |out: CtMeta| CtMeta { tag: r.landing(cx.sh, &m, route).map_or(out.tag, |l| l.tag), ..out };
        if let Some(e) = at.and_then(|i| self.list.get(i)) {
            let words = |cx: &BtsCx<'_, 'a, W, M>, c: &Ct<'a, W>, m: &CtMeta| -> Result<[Vec<W>; 2]> {
                let rows: Vec<usize> = (0..=pc_shadow::meta::top_limb(cx.ctx.shape, m.level)? as usize).collect();
                Ok([c.buf.download_rows(&cx.ex.compute, 0, 0, &rows)?, c.buf.download_rows(&cx.ex.compute, 0, 1, &rows)?])
            };
            let want = if refresh_check() {
                r.run(cx, std::slice::from_mut(slot), route)?;
                cx.ex.join_aux()?;
                let w = words(cx, slot, &e.out)?;
                slot.meta = m;
                put(cx.ctx, &cx.ex.compute, slot, 0, src.unwrap_or(x))?;
                Some(w)
            } else {
                None
            };
            e.exec.launch(&cx.ex.compute)?;
            if want.is_some_and(|w| words(cx, slot, &e.out).map_or(true, |g| g != w)) {
                return Err(shape("refresh graph", format!("PC_BTS_GRAPHS_CHECK: {:?} at level {}: a replay's words differ from its eager run's", r.kind(), m.level)));
            }
            take(cx.ctx, &cx.ex.compute, x, slot, 0, landing(e.out))?;
            self.stats.replays += 1;
            return Ok(true);
        }
        r.run(cx, std::slice::from_mut(slot), route)?;
        cx.ex.join_aux()?;
        let out = slot.meta;
        take(cx.ctx, &cx.ex.compute, x, slot, 0, out)?;
        self.eager += 1;
        if landing(out) != out {
            self.skip.push((*route, key));
            return Ok(true);
        }
        // the caches moved under this refresh: the next call sees it
        if locks.iter().map(|l| l.evictions()).sum::<u64>() != ev {
            return Ok(true);
        }
        let reserve = std::env::var("PC_GRAPH_RESERVE_GB").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0);
        if !cx.ex.compute.is_host() && pc_cuda::device::mem_info_current().is_ok_and(|(free, _)| (free as f64) < reserve * 1e9) {
            self.full = true;
            self.say(&format!("under {reserve} GB of device memory free: no more captures"));
            return Ok(true);
        }
        let t = Instant::now();
        slot.meta = m;
        cx.ops.ring.lease_begin(&cx.ex.compute)?;
        locks.iter().for_each(|l| l.set_locked(true));
        let sp: *const Stream<Compute> = &cx.ex.compute;
        let got = capture(sp, || {
            r.run(cx, std::slice::from_mut(slot), route)?;
            cx.ex.join_aux()
        });
        locks.iter().for_each(|l| l.set_locked(false));
        let lease = cx.ops.ring.lease_end(&cx.ex.compute)?;
        let landed = slot.meta;
        match got {
            Ok((exec, ())) if landed == out => {
                self.lease.extend(lease);
                self.list.push(Refresh { route: *route, key, exec, out });
                self.stats.captures += 1;
                self.stats.capture_ms += t.elapsed().as_secs_f64() * 1e3;
                if std::env::var_os("PC_GRAPH_LOG").is_some() {
                    let free = pc_cuda::device::mem_info_current().map_or(-1.0, |f| f.0 as f64 / 1e9);
                    let nodes = self.list.last().map_or(0, |e| e.exec.nodes());
                    self.say(&format!("captured {:?} level {} deg {} ({nodes} nodes, {:.0} ms), constants {:?} units, device free {free:.2} GB", r.kind(), m.level, m.deg, t.elapsed().as_secs_f64() * 1e3, cx.ops.ring.leased_units()));
                }
                Ok(true)
            }
            Ok(_) => {
                cx.ops.ring.release(&lease);
                Err(shape("refresh graph", format!("captured refresh lands at {landed:?}, its eager run at {out:?}")))
            }
            Err(e) => {
                cx.ops.ring.release(&lease);
                let s = e.to_string();
                let known = matches!(&e, Error::Cuda(pc_cuda::Error::Cuda { code: 2, .. } | pc_cuda::Error::GraphTooLarge { .. })) || s.contains("OpsCfg::const_slots") || s.contains("while locked");
                if !known {
                    return Err(e);
                }
                self.full = true;
                self.say(&format!("not captured ({s}): no more captures"));
                Ok(true)
            }
        }
    }
}
