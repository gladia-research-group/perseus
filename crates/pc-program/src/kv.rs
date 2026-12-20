//! KV cache residency (seam `KvStore`): KV pages in the pinned arena, H2D/D2H on the `Copy` lane with `Ready`
//! tokens, per layer `join(i)`, `prefetch(i + 1)`, run block i, `store(i)`, `finalize(i - 1)` (the perseus
//! `driver.py::_with_kv_residency` choreography without device syncs). Ordering is carried by the two streams and
//! events only (`DBuf::handoff`, `Ready::join`); the host never waits (`wait_stored` is for checkpoints and tests).
//!
//! Implementations: `PinnedKv` (every layer's live rows in pinned host pages, `n_dev` device pages reused round
//! robin: long contexts) and `DeviceKv` (every layer resident on the device: small contexts; the choreography
//! calls are no-ops). The choreography diagram is in docs/ARCHITECTURE.md "pc-program kv".
//!
//! The policy of a block run (`hold_on`, `keep_on`, `lend_on`, `write_back`, `lent_pages`, `KvHomes`): which states
//! stay on the device for the next block, which are written back, which run in their page, which a helper keeps.
use crate::bind::Bound;
use crate::error::{Error, Result};
use pc_cuda::{lane, Arena, Compute, Device, Event, EventPool, PinnedBuf, Ready};
use pc_gpu::{Ct, CtBuf, DevWord, Executor, Layout};
use pc_shadow::CtMeta;

fn kerr(msg: impl Into<String>) -> Error {
    Error::Replay { block: "kv".into(), msg: msg.into() }
}

/// Seam `KvStore`: where a layer's cache ciphertext lives between the blocks that read it.
pub trait KvStore<'a, W: DevWord> {
    /// Layers held.
    fn layers(&self) -> usize;
    /// Enqueue layer `i`'s reload into its device page (Copy lane; a no-op for a layer never stored).
    fn prefetch(&mut self, ex: &Executor<'a, W>, i: usize) -> Result<()>;
    /// Make compute wait for layer `i`'s reload; afterwards `page(i)` is readable / writable on compute.
    fn join(&mut self, ex: &Executor<'a, W>, i: usize) -> Result<()>;
    /// Layer `i`'s device ciphertext (joined).
    fn page(&mut self, i: usize) -> Result<&mut Ct<'a, W>>;
    /// Enqueue layer `i`'s copy-out behind the compute issued so far (Copy waits a compute event).
    fn store(&mut self, ex: &Executor<'a, W>, i: usize) -> Result<()>;
    /// Layer `i`, written by the block that just ran, stays on compute: the next block reads it and stores it after its
    /// own write, so a copy-out now would only make that block wait for the bus.
    fn hold(&mut self, ex: &Executor<'a, W>, i: usize) -> Result<()>;
    /// Whether layer `i` is held and not stored yet: the last block that reads it stores it.
    fn held(&self, _i: usize) -> bool {
        false
    }
    /// Layer `i` is parked on the host from now on (its device page may be refilled by a later prefetch).
    fn finalize(&mut self, ex: &Executor<'a, W>, i: usize) -> Result<()>;
}

/// Every layer resident on the device (small contexts): one ciphertext per layer, the choreography is free.
pub struct DeviceKv<'a, W: DevWord> {
    pages: Vec<Ct<'a, W>>,
}

impl<'a, W: DevWord> DeviceKv<'a, W> {
    pub fn bytes(lay: &Layout, layers: usize) -> usize {
        layers * Arena::bytes_for::<W>(CtBuf::<Compute, W>::words(lay, 1))
    }
    pub fn new(arena: &'a Arena, lay: Layout, layers: usize) -> Result<Self> {
        Ok(DeviceKv { pages: (0..layers).map(|_| Ok(Ct::new(CtMeta::new(0, 1), CtBuf::new(arena, "kv.device", lay, 1)?))).collect::<Result<_>>()? })
    }
}

impl<'a, W: DevWord> KvStore<'a, W> for DeviceKv<'a, W> {
    fn layers(&self) -> usize {
        self.pages.len()
    }
    fn prefetch(&mut self, _ex: &Executor<'a, W>, _i: usize) -> Result<()> {
        Ok(())
    }
    fn join(&mut self, _ex: &Executor<'a, W>, _i: usize) -> Result<()> {
        Ok(())
    }
    fn page(&mut self, i: usize) -> Result<&mut Ct<'a, W>> {
        let n = self.pages.len();
        self.pages.get_mut(i).ok_or_else(|| kerr(format!("layer {i} of {n}")))
    }
    fn store(&mut self, _ex: &Executor<'a, W>, _i: usize) -> Result<()> {
        Ok(())
    }
    fn hold(&mut self, _ex: &Executor<'a, W>, _i: usize) -> Result<()> {
        Ok(())
    }
    fn finalize(&mut self, _ex: &Executor<'a, W>, _i: usize) -> Result<()> {
        Ok(())
    }
}

/// A device page and where it is.
enum Page<'a, 'e, W: DevWord> {
    /// On compute (holding `layer`, or nothing yet).
    Compute(Ct<'a, W>, Option<usize>),
    /// An H2D of `layer` in flight on Copy (joined by `join`).
    Loading(Ready<'e, lane::Copy, CtBuf<'a, lane::Copy, W>>, usize),
    /// On Copy after the D2H of `layer`, its completion recorded (a later prefetch on Copy reuses it in stream order).
    Parked(Ready<'e, lane::Copy, CtBuf<'a, lane::Copy, W>>, usize),
    Moving,
}

/// Layer state (host bookkeeping).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerState {
    /// Never stored (no host copy yet).
    Empty,
    /// Reloading or resident in a device page.
    OnDevice,
    /// Copy-out enqueued.
    Storing,
    /// Host copy authoritative; the device page may be reused.
    Parked,
}

/// Pinned host pages per layer (live Q rows `0..rows` of both parts), fewer device pages, each reused by several layers
/// (`on`: the page of each layer; `rotate`: layer i in page `i % n`).
pub struct PinnedKv<'a, 'e, W: DevWord> {
    /// per device page
    lays: Vec<Layout>,
    /// Q primes of the full chain (a page holds the rows of its layout)
    nq: usize,
    /// live rows per layer
    rows: Vec<usize>,
    /// the device page of each layer
    on: Vec<usize>,
    layers: usize,
    /// Empty when every layer has a device page of its own: nothing moves between the blocks then.
    host: Vec<[PinnedBuf<W>; 2]>,
    metas: Vec<CtMeta>,
    state: Vec<LayerState>,
    pages: Vec<Page<'a, 'e, W>>,
    /// D2H completion of each layer (host checkpoints only).
    stored: Vec<Event>,
    /// Whether the layer has a host copy (stored at least once).
    ever_stored: Vec<bool>,
    /// Whether the layer's device page is newer than its host copy (`hold`).
    dirty: Vec<bool>,
    hand: Event,
    events: &'e EventPool,
}

impl<'a, 'e, W: DevWord> PinnedKv<'a, 'e, W> {
    /// `layers` layers over `n` pages in turn.
    pub fn rotate(layers: usize, n: usize) -> Vec<usize> {
        (0..layers).map(|i| i % n.max(1)).collect()
    }
    /// The device pages' layouts: the live rows of the richest layer a page holds.
    fn layouts(lay: &Layout, rows: &[usize], on: &[usize]) -> Vec<Layout> {
        let mut nq = vec![1; on.iter().max().map_or(0, |m| m + 1)];
        for (&p, &r) in on.iter().zip(rows) {
            nq[p] = r.max(nq[p]);
        }
        nq.into_iter().map(|nq| Layout { n: lay.n, nq, kp: 0 }).collect()
    }
    /// Device bytes (MemPlan section "kv").
    pub fn bytes(lay: &Layout, rows: &[usize], on: &[usize]) -> usize {
        Self::layouts(lay, rows, on).iter().map(|l| Arena::bytes_for::<W>(CtBuf::<Compute, W>::words(l, 1))).sum()
    }
    fn resident(&self) -> bool {
        self.host.is_empty()
    }
    /// The limbs of each part layer `i`'s device page holds.
    pub fn rows(&self, i: usize) -> usize {
        self.lays[self.page_of(i)].nq
    }
    /// Pinned host bytes (the pinned arena's KV pages).
    pub fn host_bytes(lay: &Layout, rows: &[usize]) -> usize {
        rows.iter().sum::<usize>() * 2 * lay.n * std::mem::size_of::<W>()
    }
    /// `rows.len()` caches of one ciphertext each, live rows `0..rows[i]` (the cache level's top + 1), in the
    /// device pages `on` (two or more: a prefetch overlaps the compute of the layer before it). Setup: allocates and first-touches
    /// the pinned pages (zero-filled by the allocating thread).
    pub fn new(arena: &'a Arena, dev: &Device, lay: Layout, rows: Vec<usize>, on: Vec<usize>, events: &'e EventPool) -> Result<Self> {
        let layers = rows.len();
        let lays = Self::layouts(&lay, &rows, &on);
        let n_dev = lays.len();
        if n_dev < 2 || layers == 0 || on.len() != layers || rows.iter().any(|&r| r == 0 || r > lay.nq) {
            return Err(Error::Config { knob: "kv", msg: format!("layers {layers}, rows {rows:?} (<= {}), device pages {n_dev} (>= 2)", lay.nq) });
        }
        let nq = lay.nq;
        let resident = on.iter().collect::<std::collections::HashSet<_>>().len() == layers;
        let host = rows.iter().take(if resident { 0 } else { layers }).map(|&r| Ok([PinnedBuf::new(dev, r * lay.n)?, PinnedBuf::new(dev, r * lay.n)?])).collect::<std::result::Result<Vec<_>, pc_cuda::Error>>()?;
        let pages = lays.iter().map(|l| Ok(Page::Compute(Ct::new(CtMeta::new(0, 1), CtBuf::new(arena, "kv.page", *l, 1)?), None))).collect::<Result<Vec<_>>>()?;
        let stored = (0..layers).map(|_| Event::new(dev)).collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(PinnedKv { lays, nq, rows, on, layers, host, metas: vec![CtMeta::new(0, 1); layers], state: vec![LayerState::Empty; layers], pages, stored, ever_stored: vec![false; layers], dirty: vec![false; layers], hand: Event::new(dev)?, events })
    }
    fn page_of(&self, i: usize) -> usize {
        self.on[i]
    }
    pub fn state(&self, i: usize) -> LayerState {
        self.state[i]
    }
    /// The running block writes layer `i` without reading it: nothing to reload unless it is on its way already.
    pub fn fresh(&mut self, i: usize) {
        if i < self.layers && !self.resident() && self.state[i] != LayerState::OnDevice {
            self.state[i] = LayerState::Empty;
        }
    }
    /// Host wait for layer `i`'s copy-out (checkpoints / tests; the choreography never calls it).
    pub fn wait_stored(&self, i: usize) -> Result<()> {
        Ok(self.stored[i].sync()?)
    }
    /// Host rows of a stored layer (after `wait_stored`): part 0, part 1, each `[rows][N]`.
    pub fn host_rows(&self, i: usize) -> (&[W], &[W]) {
        (self.host[i][0].as_slice(), self.host[i][1].as_slice())
    }
    /// The page buffer on the Copy lane (from wherever it is), for layer `want`. A layer that only sat in the page
    /// (reloaded, maybe read, never written since its last copy-out) is parked again: its host copy is the state (a
    /// reload nobody joined, e.g. a cache key the next token's stream no longer reads, must not stay `OnDevice`).
    fn to_copy(&mut self, p: usize, ex: &Executor<'a, W>, want: usize) -> Result<CtBuf<'a, lane::Copy, W>> {
        let holder = match &self.pages[p] {
            Page::Compute(_, l) => *l,
            Page::Loading(_, l) | Page::Parked(_, l) => Some(*l),
            Page::Moving => None,
        };
        let held = holder.filter(|&l| l != want && self.dirty[l]);
        if let Some(l) = holder.filter(|&l| l != want) {
            self.leave(l);
        }
        let mut b = match std::mem::replace(&mut self.pages[p], Page::Moving) {
            Page::Compute(c, _) => CtBuf { buf: c.buf.buf.handoff(&ex.compute, &ex.copy, &self.hand)?, k: 1, lay: self.lays[p], seeds: false, packed: false },
            // parked, or a reload nobody joined: Copy is its producer lane, stream order covers it
            Page::Parked(r, _) | Page::Loading(r, _) => r.join_as_is(&ex.copy)?,
            Page::Moving => return Err(kerr("device page in an inconsistent state")),
        };
        // a held layer that no later block stored leaves its page: its copy-out first
        if let Some(l) = held {
            self.copy_out(&mut b, ex, l)?;
            self.state[l] = LayerState::Parked;
        }
        Ok(b)
    }
    /// Layer `l` leaves its device page: its host copy is its state from now on.
    fn leave(&mut self, l: usize) {
        if self.state[l] == LayerState::OnDevice {
            self.state[l] = if self.ever_stored[l] { LayerState::Parked } else { LayerState::Empty };
        }
    }
    /// The copy-out of layer `i` from its page's buffer, on Copy.
    fn copy_out(&mut self, b: &mut CtBuf<'a, lane::Copy, W>, ex: &Executor<'a, W>, i: usize) -> Result<()> {
        for part in 0..2 {
            let off = self.lays[self.on[i]].offset(0, part, 0);
            // SAFETY: the host reads the pinned page only after `stored[i]` (wait_stored); the next H2D from it is
            // on the same Copy stream after this copy
            unsafe { b.buf.download_pinned_async(&ex.copy, off, &mut self.host[i][part])? };
        }
        self.stored[i].record(&ex.copy)?;
        self.ever_stored[i] = true;
        self.dirty[i] = false;
        Ok(())
    }
    /// Layer `i`'s metadata as its block left it, checked against the rows its page holds.
    fn written(&mut self, i: usize) -> Result<()> {
        let meta = match &self.pages[self.page_of(i)] {
            Page::Compute(c, Some(l)) if *l == i => c.meta,
            _ => return Err(kerr(format!("layer {i} is not on compute"))),
        };
        let top = (self.nq - 1).checked_sub(meta.level as usize).ok_or_else(|| kerr(format!("layer {i} level {}", meta.level)))?;
        if top + 1 > self.rows[i] {
            return Err(Error::Config { knob: "kv", msg: format!("layer {i} at level {} has {} rows, its page holds {}", meta.level, top + 1, self.rows[i]) });
        }
        self.metas[i] = meta;
        Ok(())
    }
}

impl<'a, 'e, W: DevWord> KvStore<'a, W> for PinnedKv<'a, 'e, W> {
    fn layers(&self) -> usize {
        self.layers
    }
    fn prefetch(&mut self, ex: &Executor<'a, W>, i: usize) -> Result<()> {
        if i >= self.layers() || self.resident() || matches!(self.state[i], LayerState::Empty | LayerState::OnDevice) {
            return Ok(());
        }
        let p = self.page_of(i);
        // written a block ago and still there
        if matches!(&self.pages[p], Page::Parked(_, l) | Page::Compute(_, Some(l)) if *l == i) {
            return Ok(());
        }
        let mut b = self.to_copy(p, ex, i)?;
        for part in 0..2 {
            let off = self.lays[p].offset(0, part, 0);
            // SAFETY: the pinned page is rewritten only by a later D2H of this layer, issued on the same Copy stream
            unsafe { b.buf.upload_pinned_async(&ex.copy, off, &self.host[i][part])? };
        }
        self.pages[p] = Page::Loading(Ready::record(b, &ex.copy, self.events.get()?)?, i);
        self.state[i] = LayerState::OnDevice;
        Ok(())
    }
    fn join(&mut self, ex: &Executor<'a, W>, i: usize) -> Result<()> {
        if i >= self.layers() {
            return Err(kerr(format!("layer {i} of {}", self.layers())));
        }
        let p = self.page_of(i);
        if self.resident() {
            if let Page::Compute(_, l) = &mut self.pages[p] {
                *l = Some(i);
                self.state[i] = LayerState::OnDevice;
            }
            return Ok(());
        }
        let lay = self.lays[p];
        let page = match std::mem::replace(&mut self.pages[p], Page::Moving) {
            Page::Loading(r, l) if l == i => Page::Compute(Ct::new(self.metas[i], r.join(&ex.compute)?), Some(i)),
            Page::Compute(c, l) if l == Some(i) => Page::Compute(c, l),
            Page::Parked(r, l) if l == i => Page::Compute(Ct::new(self.metas[i], r.join(&ex.compute)?), Some(i)),
            // a fresh layer: the compute fills the page once its own last copy is done, not the whole Copy stream
            Page::Parked(r, l) | Page::Loading(r, l) if self.state[i] == LayerState::Empty => {
                self.leave(l);
                self.state[i] = LayerState::OnDevice;
                Page::Compute(Ct::new(CtMeta::new(0, 1), r.join(&ex.compute)?), Some(i))
            }
            Page::Compute(c, l) if self.state[i] == LayerState::Empty && !l.is_some_and(|l| self.dirty[l]) => {
                if let Some(l) = l {
                    self.leave(l);
                }
                self.state[i] = LayerState::OnDevice;
                Page::Compute(Ct::new(CtMeta::new(0, 1), c.buf), Some(i))
            }
            other if self.state[i] == LayerState::Empty => {
                // .. and a held layer's page, after its copy-out
                self.pages[p] = other;
                let b = self.to_copy(p, ex, i)?;
                self.state[i] = LayerState::OnDevice;
                Page::Compute(Ct::new(CtMeta::new(0, 1), CtBuf { buf: b.buf.handoff(&ex.copy, &ex.compute, &self.hand)?, k: 1, lay, seeds: false, packed: false }), Some(i))
            }
            other => {
                self.pages[p] = other;
                return Err(kerr(format!("layer {i}: its device page holds another layer (prefetch {i} first)")));
            }
        };
        self.pages[p] = page;
        Ok(())
    }
    fn page(&mut self, i: usize) -> Result<&mut Ct<'a, W>> {
        let p = self.page_of(i);
        match &mut self.pages[p] {
            Page::Compute(c, Some(l)) if *l == i => Ok(c),
            _ => Err(kerr(format!("layer {i} is not joined"))),
        }
    }
    fn store(&mut self, ex: &Executor<'a, W>, i: usize) -> Result<()> {
        self.written(i)?;
        if self.resident() {
            self.ever_stored[i] = true;
            return Ok(());
        }
        let p = self.page_of(i);
        let mut b = self.to_copy(p, ex, i)?;
        self.copy_out(&mut b, ex, i)?;
        self.pages[p] = Page::Parked(Ready::record(b, &ex.copy, self.events.get()?)?, i);
        self.state[i] = LayerState::Storing;
        Ok(())
    }
    fn held(&self, i: usize) -> bool {
        self.dirty.get(i).is_some_and(|&d| d)
    }
    fn hold(&mut self, _ex: &Executor<'a, W>, i: usize) -> Result<()> {
        self.written(i)?;
        self.dirty[i] = !self.resident();
        self.state[i] = LayerState::OnDevice;
        Ok(())
    }
    fn finalize(&mut self, _ex: &Executor<'a, W>, i: usize) -> Result<()> {
        if i < self.layers() && self.state[i] == LayerState::Storing {
            self.state[i] = LayerState::Parked;
        }
        Ok(())
    }
}

/// PC_KV_HOLD (on by default, `0` / `off` off): a K/V state the next block reads stays on the device, that block stores
/// it.
pub fn hold_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::switch::default_on("PC_KV_HOLD"))
}

/// PC_KV_KEEP (on by default, `0` / `off` off): a K/V state the block does not change is not written back.
pub fn keep_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::switch::default_on("PC_KV_KEEP"))
}

/// PC_KV_LEND (on by default, `0` / `off` off): a K/V state a block updates in place is run in its page, not copied into
/// the block's slot and back.
pub fn lend_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| crate::switch::default_on("PC_KV_LEND"))
}

/// K/V state `u`, which the block just wrote into its page: held on the device when one of the `next` block's states
/// (`hold_on`), else written back to the host.
pub fn write_back<'a, W: DevWord>(k: &mut impl KvStore<'a, W>, ex: &Executor<'a, W>, u: usize, next: &[usize]) -> Result<()> {
    if hold_on() && next.contains(&u) {
        k.hold(ex, u)
    } else {
        k.store(ex, u)
    }
}

/// The K/V states of a block run (`inp`: (input, unit) read, `out`: (output, unit) written) whose page can stand in for
/// the block's slot, as (input, output, slot, unit): in and out in one slot that only ever holds ciphertexts the page's
/// `rows` (by unit) limbs fit.
pub fn lent_pages<W: DevWord>(shape: pc_shadow::meta::ChainShape, b: &Bound<'_, W>, inp: &[(usize, usize)], out: &[(usize, usize)], rows: &dyn Fn(usize) -> usize) -> Vec<(usize, usize, u32, usize)> {
    let mut lent: Vec<(usize, usize, u32, usize)> = vec![];
    for &(i, u) in inp {
        let Some(&(j, _)) = out.iter().find(|o| o.1 == u) else { continue };
        let (Some(x), Some(y)) = (b.inputs.get(i), b.outputs.get(j)) else { continue };
        let (Some(Some(l)), true) = (b.plain.get(x.1 as usize), x.1 == y.1) else { continue };
        if lent.iter().any(|o| o.2 == x.1) || b.inputs.iter().filter(|z| z.1 == x.1).count() > 1 || b.outputs.iter().filter(|z| z.1 == x.1).count() > 1 {
            continue;
        }
        if pc_shadow::meta::top_limb(shape, (*l).min(x.2.level)).is_ok_and(|top| (top as usize) < rows(u)) {
            lent.push((i, j, x.1, u));
        }
    }
    lent
}

/// PC_KV_HOMES: a block run's K/V states kept on helpers (by unit, `homes`: (device, ..), device 0 = this one). The
/// helper's page stands in for the replica's slot during the run: a state in a slot of its own that the block only
/// reads.
pub struct KvHomes {
    /// (input, unit, slot, device): read from the helper's page
    pub inp: Vec<(usize, usize, u32, u8)>,
    /// (output, unit, device)
    pub out: Vec<(usize, usize, u8)>,
    /// PC_REPLICA_CHECK: this device holds and loads them too
    pub check: bool,
}

impl KvHomes {
    pub fn of<W: DevWord>(b: &Bound<'_, W>, inp: &[(usize, usize)], out: &[(usize, usize)], homes: &[(u8, usize)]) -> Result<Self> {
        let home = |u: usize| homes.get(u).map_or(0, |h| h.0);
        let kept: Vec<(usize, usize, u32, u8)> = inp.iter().filter(|x| home(x.1) > 0).map(|&(i, u)| (i, u, b.inputs[i].1, home(u))).collect();
        for &(i, u, s, d) in &kept {
            if b.inputs.iter().filter(|x| x.1 == s).count() != 1 {
                return Err(Error::Replay { block: b.label.clone(), msg: format!("PC_KV_HOMES: K/V unit {u} (input {i}, slot {s}) is kept on device {d} but shares its slot") });
            }
            if out.iter().any(|o| o.1 == u && !b.kept(i, o.0)) {
                return Err(Error::Replay { block: b.label.clone(), msg: format!("PC_KV_HOMES: K/V unit {u} (input {i}, slot {s}) is kept on device {d} but the block writes it") });
            }
        }
        let out = out.iter().filter(|x| home(x.1) > 0).map(|&(j, u)| (j, u, home(u))).collect();
        Ok(KvHomes { inp: kept, out, check: crate::replay::replica_check() })
    }
    pub fn is_empty(&self) -> bool {
        self.inp.is_empty() && self.out.is_empty()
    }
    /// (slot, unit) of the states device `d` keeps
    pub fn on(&self, d: u8) -> Vec<(u32, usize)> {
        self.inp.iter().filter(|h| h.3 == d).map(|h| (h.2, h.1)).collect()
    }
}
