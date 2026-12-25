//! Lane-typed streams, events (single and pooled), captured graphs and the `Ready` hand-over token. Each handle is a
//! CUDA one or, on the host device, a pc-hostrt one (inline streams, recorded graphs).
use crate::device::Device;
use crate::error::{check, Error, Result};
use crate::ffi;
use crate::lane::Lane;
use crate::RawStream;
use std::cell::RefCell;
use std::marker::PhantomData;
use std::ops::Deref;

/// An owned non-blocking CUDA stream of lane `S`. Not `Clone`, not `Send`: one host thread issues it.
pub struct Stream<S: Lane> {
    raw: ffi::cudaStream_t,
    host: bool,
    _s: PhantomData<(S, *const ())>,
}

impl<S: Lane> Stream<S> {
    pub fn new(dev: &Device) -> Result<Self> {
        if dev.is_host() {
            return Ok(Self::host());
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: out-pointer to a local
        check(unsafe { ffi::cudaStreamCreateWithFlags(&mut raw, ffi::STREAM_NON_BLOCKING) }, "cudaStreamCreateWithFlags")?;
        Ok(Stream { raw, host: false, _s: PhantomData })
    }
    fn host() -> Self {
        Stream { raw: pc_hostrt::new_stream(), host: true, _s: PhantomData }
    }
    /// A stream of the device's highest priority (its blocks are scheduled before the default streams' pending ones).
    pub fn high_priority(dev: &Device) -> Result<Self> {
        if dev.is_host() {
            return Ok(Self::host());
        }
        let (mut least, mut greatest) = (0, 0);
        // SAFETY: out-pointers to locals
        check(unsafe { ffi::cudaDeviceGetStreamPriorityRange(&mut least, &mut greatest) }, "cudaDeviceGetStreamPriorityRange")?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: out-pointer to a local
        check(unsafe { ffi::cudaStreamCreateWithPriority(&mut raw, ffi::STREAM_NON_BLOCKING, greatest) }, "cudaStreamCreateWithPriority")?;
        Ok(Stream { raw, host: false, _s: PhantomData })
    }
    /// A stream `steps` priorities above the default ones, at most the device's highest (0: a default stream). A hint
    /// about which pending kernel goes first: running work is not preempted.
    pub fn above_default(dev: &Device, steps: i32) -> Result<Self> {
        if dev.is_host() || steps <= 0 {
            return Self::new(dev);
        }
        let (mut least, mut greatest) = (0, 0);
        // SAFETY: out-pointers to locals
        check(unsafe { ffi::cudaDeviceGetStreamPriorityRange(&mut least, &mut greatest) }, "cudaDeviceGetStreamPriorityRange")?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: out-pointer to a local; lower numbers are higher priorities, the default is 0
        check(unsafe { ffi::cudaStreamCreateWithPriority(&mut raw, ffi::STREAM_NON_BLOCKING, greatest.max(-steps)) }, "cudaStreamCreateWithPriority")?;
        Ok(Stream { raw, host: false, _s: PhantomData })
    }
    /// Tag this stream's launches with memory sync domain `id` modulo the device's count (4 from sm_90, 1 before): the
    /// flush at a kernel's end then does not wait for the writes of streams in other domains. Returns the domain. Between
    /// domains a kernel's writes reach a later kernel only through an order the driver flushes to system scope: a stream's
    /// end-of-kernel release and an event wait, never a programmatic dependent launch.
    pub fn sync_domain(&self, dev: &Device, id: u32) -> Result<u32> {
        if self.host {
            return Ok(0);
        }
        let mut n = 0;
        // SAFETY: out-pointer to a local
        check(unsafe { ffi::cudaDeviceGetAttribute(&mut n, ffi::DEV_SYNC_DOMAINS, dev.ordinal() as i32) }, "cudaDeviceGetAttribute(sync domains)")?;
        let d = (id % n.max(1) as u32) as u8;
        let v = ffi::StreamAttrValue { domains: [d, d], pad: [0; 62] };
        // SAFETY: owned stream; `v` has the union's size and lives through the call
        check(unsafe { ffi::cudaStreamSetAttribute(self.raw, ffi::ATTR_SYNC_DOMAIN_MAP, &v) }, "cudaStreamSetAttribute(sync domain)")?;
        Ok(d as u32)
    }
    /// The `cudaStream_t` for a kernel launcher.
    pub fn raw(&self) -> RawStream {
        self.raw
    }
    /// Whether this is a host stream (its launches take the host kernel tables).
    pub fn is_host(&self) -> bool {
        self.host
    }
    /// Block the host until everything issued on this stream finished (host reads of this lane's buffers).
    pub fn sync(&self) -> Result<()> {
        if self.host {
            pc_hostrt::drain();
            return Ok(());
        }
        // SAFETY: valid stream handle owned by self
        check(unsafe { ffi::cudaStreamSynchronize(self.raw) }, "cudaStreamSynchronize")
    }
    /// Make this stream wait for `e` (recorded on any stream).
    pub fn wait(&self, e: &Event) -> Result<()> {
        after(self.raw);
        if self.host {
            // SAFETY: both handles are live (borrowed)
            unsafe { pc_hostrt::wait(self.raw, e.raw) };
            return Ok(());
        }
        // SAFETY: both handles are live (borrowed)
        check(unsafe { ffi::cudaStreamWaitEvent(self.raw, e.raw, 0) }, "cudaStreamWaitEvent")
    }
    /// Record `e` at the current tail of this stream.
    pub fn record(&self, e: &Event) -> Result<()> {
        e.record(self)
    }
    /// Capture everything `f` issues on this stream into one instantiated graph (replayed with `GraphExec::launch`).
    /// The capture is ended even when `f` fails, so the stream is usable afterwards.
    pub fn capture<R>(&self, f: impl FnOnce(&Self) -> Result<R>) -> Result<(GraphExec, R)> {
        if self.host {
            // SAFETY: live host stream
            unsafe { pc_hostrt::begin_capture(self.raw) }.map_err(Error::Host)?;
            let r = f(self);
            // SAFETY: as above
            let g = unsafe { pc_hostrt::end_capture(self.raw) }.map_err(Error::Host)?;
            return Ok((GraphExec { raw: std::ptr::null_mut(), host: Some(g), nodes: 0 }, r?));
        }
        // SAFETY: valid stream; global capture mode
        check(unsafe { ffi::cudaStreamBeginCapture(self.raw, ffi::CAPTURE_MODE_GLOBAL) }, "cudaStreamBeginCapture")?;
        let r = f(self);
        let mut g = std::ptr::null_mut();
        // SAFETY: ends the capture begun above
        let end = check(unsafe { ffi::cudaStreamEndCapture(self.raw, &mut g) }, "cudaStreamEndCapture");
        let r = match (r, end) {
            (Ok(r), Ok(())) => r,
            (Err(e), _) | (Ok(_), Err(e)) => {
                if !g.is_null() {
                    // SAFETY: graph returned by EndCapture, destroyed once
                    unsafe { ffi::cudaGraphDestroy(g) };
                }
                return Err(e);
            }
        };
        let mut nodes = 0usize;
        // SAFETY: g is a valid captured graph; a null node array only counts
        let counted = check(unsafe { ffi::cudaGraphGetNodes(g, std::ptr::null_mut(), &mut nodes) }, "cudaGraphGetNodes");
        if let Some(cap) = counted.is_ok().then(graph_node_cap).flatten().filter(|&c| nodes > c) {
            // SAFETY: graph returned by EndCapture, destroyed once
            unsafe { ffi::cudaGraphDestroy(g) };
            return Err(Error::GraphTooLarge { nodes, cap });
        }
        let mut e = std::ptr::null_mut();
        // SAFETY: g is a valid captured graph; destroyed right after instantiation (the exec keeps its own copy)
        let inst = check(unsafe { ffi::cudaGraphInstantiate(&mut e, g, 0) }, "cudaGraphInstantiate");
        unsafe { ffi::cudaGraphDestroy(g) };
        inst?;
        Ok((GraphExec { raw: e, host: None, nodes }, r))
    }
}

/// The most nodes a captured graph may have (`capture` refuses a larger one: `Error::GraphTooLarge`). With
/// `CUDA_SCALE_LAUNCH_QUEUES=4x` the driver (595.58, CUDA 13.2, sm_120) cannot launch a one-device graph of more than
/// 6060 kernel nodes: the launch or its upload never completes, or `cuGraphLaunch` faults on the host (2x and the
/// default depth launch 200k; two-device graphs of ~40k nodes launched, 55k ones failed). Default 6000 under a scale
/// above 2x, else none; `PC_GRAPH_MAX_NODES=<n>` sets it (0: none).
pub fn graph_node_cap() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("PC_GRAPH_MAX_NODES").ok().and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(n) => (n > 0).then_some(n),
        None => {
            let scale = std::env::var("CUDA_SCALE_LAUNCH_QUEUES").ok().and_then(|v| v.trim().trim_end_matches(['x', 'X']).parse::<f64>().ok());
            scale.filter(|&s| s > 2.0).map(|_| 6000)
        }
    })
}

impl<S: Lane> Drop for Stream<S> {
    fn drop(&mut self) {
        // SAFETY: owned handle; errors are ignored in Drop
        unsafe {
            if self.host {
                pc_hostrt::destroy_stream(self.raw);
            } else {
                ffi::cudaStreamSynchronize(self.raw);
                ffi::cudaStreamDestroy(self.raw);
            }
        }
    }
}

/// A CUDA event. Ordering events are created without timing (cheaper); `timing()` events support `elapsed_ms`.
pub struct Event {
    raw: ffi::cudaEvent_t,
    host: bool,
}

impl Event {
    /// Ordering-only event (cudaEventDisableTiming).
    pub fn new(dev: &Device) -> Result<Self> {
        Self::with_flags(dev, ffi::EVENT_DISABLE_TIMING)
    }
    /// Timing event (for benchmarks).
    pub fn timing(dev: &Device) -> Result<Self> {
        Self::with_flags(dev, 0)
    }
    fn with_flags(dev: &Device, flags: u32) -> Result<Self> {
        if dev.is_host() {
            return Ok(Event { raw: pc_hostrt::new_event(), host: true });
        }
        let mut raw = std::ptr::null_mut();
        // SAFETY: out-pointer to a local
        check(unsafe { ffi::cudaEventCreateWithFlags(&mut raw, flags) }, "cudaEventCreateWithFlags")?;
        Ok(Event { raw, host: false })
    }
    pub fn record<S: Lane>(&self, s: &Stream<S>) -> Result<()> {
        if self.host || s.host {
            if self.host != s.host {
                return Err(Error::Host("event and stream of different devices"));
            }
            // SAFETY: both handles live; the event outlives its records (pooled or owned by the recorder)
            unsafe { pc_hostrt::record(self.raw, s.raw()) };
            return Ok(());
        }
        // SAFETY: both handles are live (borrowed)
        check(unsafe { ffi::cudaEventRecord(self.raw, s.raw()) }, "cudaEventRecord")
    }
    /// `record` as an external event (cudaEventRecordExternal): inside a stream capture it becomes an event-record node
    /// of the graph (recorded at each launch: timing inside graphs), outside one a plain record.
    pub fn record_external<S: Lane>(&self, s: &Stream<S>) -> Result<()> {
        if self.host || s.host {
            return self.record(s);
        }
        // SAFETY: both handles are live (borrowed); 1 = cudaEventRecordExternal
        check(unsafe { ffi::cudaEventRecordWithFlags(self.raw, s.raw(), 1) }, "cudaEventRecordWithFlags")
    }
    /// Block the host until the recorded work completed.
    pub fn sync(&self) -> Result<()> {
        if self.host {
            pc_hostrt::drain();
            return Ok(());
        }
        // SAFETY: live handle
        check(unsafe { ffi::cudaEventSynchronize(self.raw) }, "cudaEventSynchronize")
    }
    /// Milliseconds from `self` to `later` (both timing events, both recorded and completed).
    pub fn elapsed_ms(&self, later: &Event) -> Result<f32> {
        if self.host {
            // SAFETY: live handles
            return unsafe { pc_hostrt::elapsed_ms(self.raw, later.raw) }.ok_or(Error::Host("elapsed_ms of an event never recorded"));
        }
        let mut ms = 0f32;
        // SAFETY: live handles, out-pointer to a local
        check(unsafe { ffi::cudaEventElapsedTime(&mut ms, self.raw, later.raw) }, "cudaEventElapsedTime")?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: owned handle; errors ignored in Drop
        unsafe {
            if self.host {
                pc_hostrt::destroy_event(self.raw);
            } else {
                ffi::cudaEventDestroy(self.raw);
            }
        }
    }
}

/// A fixed set of ordering events created at setup (no event creation in the hot path). `get` hands out a
/// `PoolEvent` that returns to the pool when dropped. Re-recording a returned event is safe: a stream wait enqueued
/// earlier captured the event's state at enqueue time, and a host wait already returned.
pub struct EventPool {
    events: Vec<Event>,
    free: RefCell<Vec<usize>>,
}

impl EventPool {
    pub fn new(dev: &Device, size: usize) -> Result<Self> {
        let events = (0..size).map(|_| Event::new(dev)).collect::<Result<Vec<_>>>()?;
        Ok(EventPool { events, free: RefCell::new((0..size).rev().collect()) })
    }
    /// A free event, or `EventsExhausted` (the pool size is the `MemCfg::events` knob).
    pub fn get(&self) -> Result<PoolEvent<'_>> {
        let idx = self.free.borrow_mut().pop().ok_or(Error::EventsExhausted { size: self.events.len() })?;
        Ok(PoolEvent { pool: self, idx })
    }
    pub fn size(&self) -> usize {
        self.events.len()
    }
    pub fn in_flight(&self) -> usize {
        self.events.len() - self.free.borrow().len()
    }
}

/// An event borrowed from an `EventPool`.
pub struct PoolEvent<'p> {
    pool: &'p EventPool,
    idx: usize,
}
impl Deref for PoolEvent<'_> {
    type Target = Event;
    fn deref(&self) -> &Event {
        &self.pool.events[self.idx]
    }
}
impl Drop for PoolEvent<'_> {
    fn drop(&mut self) {
        self.pool.free.borrow_mut().push(self.idx);
    }
}

/// An instantiated CUDA graph (one per (block, variant) in replay).
pub struct GraphExec {
    raw: ffi::cudaGraphExec_t,
    host: Option<pc_hostrt::HostGraph>,
    nodes: usize,
}
impl GraphExec {
    /// Nodes of the captured graph (0 on the host device).
    pub fn nodes(&self) -> usize {
        self.nodes
    }
    pub fn launch<S: Lane>(&self, s: &Stream<S>) -> Result<()> {
        if let Some(g) = &self.host {
            // SAFETY: live host stream; the graph's buffers live in the arena that outlives the replay
            unsafe { g.launch(s.raw()) };
            return Ok(());
        }
        // SAFETY: live exec and stream
        check(unsafe { ffi::cudaGraphLaunch(self.raw, s.raw()) }, "cudaGraphLaunch")
    }
}
impl Drop for GraphExec {
    fn drop(&mut self) {
        if self.host.is_none() {
            // SAFETY: owned handle; errors ignored in Drop
            unsafe {
                ffi::cudaGraphExecDestroy(self.raw);
            }
        }
    }
}

/// A value whose accesses are ordered by lane `Lane` and that can be re-typed to another lane once that lane waits
/// for an event recorded after the last access (`DBuf`, pc-gpu's `CtBuf`).
pub trait OnLane: Sized {
    type Lane: Lane;
    type On<U: Lane>;
    /// Re-type to lane `U`.
    ///
    /// # Safety
    /// Every access issued on `Self::Lane` must be ordered before any access on `U` (an event recorded on the old
    /// lane after the last access, waited for by `U`). `Ready::join` and `DBuf::handoff` are the safe callers.
    unsafe fn relane<U: Lane>(self) -> Self::On<U>;
}

/// A value produced on lane `S` (e.g. an upload on `Copy`) together with the event recorded after the producing
/// work. Consumers `join` it into their own lane (the stream waits on the event, the value changes lane), or the
/// host `wait`s for it. Dropping a `Ready` without joining is allowed (the work is simply never awaited).
pub struct Ready<'e, S: Lane, T> {
    value: T,
    ev: PoolEvent<'e>,
    _s: PhantomData<S>,
}

impl<'e, S: Lane, T> Ready<'e, S, T> {
    /// Record `ev` on `on` after the work producing `value` was issued there.
    pub fn record(value: T, on: &Stream<S>, ev: PoolEvent<'e>) -> Result<Self> {
        ev.record(on)?;
        Ok(Ready { value, ev, _s: PhantomData })
    }
    /// Host wait (event synchronize), then the value, unchanged.
    pub fn wait(self) -> Result<T> {
        self.ev.sync()?;
        Ok(self.value)
    }
    /// Make `to` wait for the producing work and return the value as is (for values that are not lane-typed, e.g.
    /// data later read through a `ConstBuf`).
    pub fn join_as_is<U: Lane>(self, to: &Stream<U>) -> Result<T> {
        to.wait(&self.ev)?;
        Ok(self.value)
    }
}

impl<'e, S: Lane, T: OnLane<Lane = S>> Ready<'e, S, T> {
    /// Make `to` wait for the producing work and move the value to lane `U`.
    pub fn join<U: Lane>(self, to: &Stream<U>) -> Result<T::On<U>> {
        to.wait(&self.ev)?;
        // SAFETY: `to` now waits for the event recorded after the last access on S
        Ok(unsafe { self.value.relane::<U>() })
    }
}

/// Told of every item but a kernel launch that goes onto a stream (event waits, copies, fills); unset: nothing.
pub static ON_OTHER: std::sync::OnceLock<fn(RawStream)> = std::sync::OnceLock::new();
pub(crate) fn after(s: RawStream) {
    if let Some(f) = ON_OTHER.get() {
        f(s);
    }
}
