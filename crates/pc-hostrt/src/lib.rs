//! The host stand-in for the CUDA stream model, behind the same raw handles (`*mut c_void`) the kernel launchers and
//! cuBLASLt take. A host stream runs its work inline, in issue order: host issue order is a valid schedule of every
//! correctly evented CUDA program, so waits and syncs have nothing to wait for. While a stream captures, its work is
//! recorded instead (by value, as a CUDA graph keeps its nodes' arguments) and replayed by `HostGraph::launch`. As
//! in CUDA, a stream that waits on an event recorded inside a capture joins that capture until it ends.
//! `PERSEUS_CPU_ORDER` (a test of the event waits) defers the work instead and runs it, at the next host sync, in
//! another order the streams and events allow: see `Order`.
//! Kernel bodies run on one thread pool sized by `PERSEUS_CPU_THREADS` (default: the visible cores, at most 36).
use std::cell::{Cell, RefCell};
use std::collections::{HashSet, VecDeque};
use std::ffi::c_void;
use std::rc::Rc;
use std::sync::atomic::{fence, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// One unit of recorded work.
pub type Op = Rc<dyn Fn()>;

/// One capture: the recorded work of its origin stream and of every stream that joined it.
struct Capture {
    ops: RefCell<Vec<Op>>,
    active: std::cell::Cell<bool>,
}

/// A host stream: inline execution, or recording into a capture (its own, or one it joined).
#[derive(Default)]
pub struct HostStream {
    rec: RefCell<Option<Rc<Capture>>>,
    /// Its queue under `PERSEUS_CPU_ORDER` (0: none yet).
    id: Cell<usize>,
}

/// PERSEUS_CPU_ORDER: how deferred work runs. A missing event wait between two streams gives the issue order's words on
/// an inline host and may give others on a GPU; run out of issue order it gives them here. A graph launch stays one unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Order {
    /// `old`: the stream first used runs until an event stops it, then the next one.
    Old,
    /// `new`: the stream used last first.
    New,
    /// A number: a random stream at every step, from this seed.
    Random(u64),
}

fn order() -> Option<Order> {
    static V: OnceLock<Option<Order>> = OnceLock::new();
    FORCED.with(|f| f.get()).or(*V.get_or_init(|| match std::env::var("PERSEUS_CPU_ORDER").ok()?.trim() {
        "" => None,
        "old" => Some(Order::Old),
        "new" => Some(Order::New),
        v => Some(Order::Random(v.parse().expect("PERSEUS_CPU_ORDER: old, new or a seed"))),
    }))
}

enum Item {
    Run(Op),
    Record(u64),
    Wait(u64),
}

/// The deferred work: a queue per stream, the records passed.
#[derive(Default)]
struct Deferred {
    q: Vec<VecDeque<Item>>,
    done: HashSet<u64>,
    records: u64,
    /// The records up to here passed at the last drain.
    passed: u64,
    rng: u64,
    /// Work run while another stream's was ready too.
    swapped: u64,
}

thread_local! {
    static DEFERRED: RefCell<Deferred> = RefCell::default();
    static FORCED: Cell<Option<Order>> = const { Cell::new(None) };
}

/// Defer this thread's work in `o` from here on, whatever PERSEUS_CPU_ORDER says (None: back to it).
pub fn set_order(o: Option<Order>) {
    drain();
    FORCED.with(|f| f.set(o));
}

unsafe fn push(raw: *mut c_void, it: Item) {
    DEFERRED.with(|d| {
        let mut d = d.borrow_mut();
        let s = stream(raw);
        if s.id.get() == 0 {
            d.q.push(VecDeque::new());
            s.id.set(d.q.len());
        }
        let i = s.id.get() - 1;
        d.q[i].push_back(it);
    })
}

/// Run all deferred work (every host sync does).
pub fn drain() {
    loop {
        let op = DEFERRED.with(|d| {
            let mut d = d.borrow_mut();
            let d = &mut *d;
            // records and satisfied waits at the queues' heads cost nothing: pass them first
            loop {
                let mut moved = false;
                for q in d.q.iter_mut() {
                    while let Some(it) = q.front() {
                        match it {
                            Item::Run(_) => break,
                            Item::Record(r) => _ = d.done.insert(*r),
                            Item::Wait(r) if d.done.contains(r) => {}
                            Item::Wait(_) => break,
                        }
                        q.pop_front();
                        moved = true;
                    }
                }
                if !moved {
                    break;
                }
            }
            let ready: Vec<usize> = (0..d.q.len()).filter(|&i| matches!(d.q[i].front(), Some(Item::Run(_)))).collect();
            if ready.is_empty() {
                assert!(d.q.iter().all(|q| q.is_empty()), "PERSEUS_CPU_ORDER: streams wait for each other");
                d.done.clear();
                d.passed = d.records;
                return None;
            }
            let i = match order().unwrap_or(Order::Old) {
                Order::Old => ready[0],
                Order::New => ready[ready.len() - 1],
                Order::Random(seed) => {
                    // splitmix64
                    d.rng = d.rng.wrapping_add(0x9e3779b97f4a7c15);
                    let mut z = d.rng ^ seed.wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
                    ready[((z ^ (z >> 31)) % ready.len() as u64) as usize]
                }
            };
            d.swapped += (ready.len() > 1) as u64;
            match d.q[i].pop_front() {
                Some(Item::Run(op)) => Some(op),
                _ => unreachable!("a ready queue starts with work"),
            }
        });
        let Some(op) = op else { return };
        op();
        fence(Ordering::SeqCst);
    }
}

/// Launches so far that ran while another stream's work was ready too (0: the order test tested nothing).
pub fn choices() -> u64 {
    DEFERRED.with(|d| d.borrow().swapped)
}

impl HostStream {
    /// The capture this stream records into (a joined capture that ended no longer counts).
    fn capture(&self) -> Option<Rc<Capture>> {
        let mut rec = self.rec.borrow_mut();
        if rec.as_ref().is_some_and(|c| !c.active.get()) {
            *rec = None;
        }
        rec.clone()
    }
}

/// A new host stream as a raw handle (freed with `destroy_stream`).
pub fn new_stream() -> *mut c_void {
    Box::into_raw(Box::<HostStream>::default()) as *mut c_void
}

/// # Safety
/// `raw` came from `new_stream` and is not used afterwards.
pub unsafe fn destroy_stream(raw: *mut c_void) {
    drain();
    drop(Box::from_raw(raw as *mut HostStream));
}

/// # Safety
/// `raw` is a live handle from `new_stream`.
unsafe fn stream<'a>(raw: *mut c_void) -> &'a HostStream {
    &*(raw as *const HostStream)
}

/// Run `op` now, or record it when the stream captures.
///
/// # Safety
/// `raw` is a live handle from `new_stream`; everything `op` dereferences stays valid until it ran (eager: the
/// call; captured: every launch of the graph), as for the CUDA work it stands for.
pub unsafe fn submit(raw: *mut c_void, op: impl Fn() + 'static) {
    match stream(raw).capture() {
        Some(c) => c.ops.borrow_mut().push(Rc::new(op)),
        None if order().is_some() => push(raw, Item::Run(Rc::new(op))),
        None => {
            op();
            fence(Ordering::SeqCst);
        }
    }
}

/// `submit` of a launch that is a dependent one on the card under some switch (`cudaLaunchAttributeProgrammaticStreamSerialization`).
/// Such a launch waits by itself for the grid before it in its own stream; CUDA documents no order between it and what an event
/// wait right in front of it stands for, once that work lets its followers start early. Deferred (`PERSEUS_CPU_ORDER`) it
/// therefore passes the event waits right in front of it.
///
/// # Safety
/// As `submit`.
pub unsafe fn submit_dependent(raw: *mut c_void, op: impl Fn() + 'static) {
    submit(raw, op);
    if order().is_some() && !capturing(raw) {
        DEFERRED.with(|d| {
            let mut d = d.borrow_mut();
            let q = &mut d.q[stream(raw).id.get() - 1];
            let mut i = q.len() - 1;
            while i > 0 && matches!(q[i - 1], Item::Wait(_)) {
                q.swap(i - 1, i);
                i -= 1;
            }
        });
    }
}

/// Whether the stream is recording.
///
/// # Safety
/// `raw` is a live handle from `new_stream`.
pub unsafe fn capturing(raw: *mut c_void) -> bool {
    stream(raw).capture().is_some()
}

/// # Safety
/// `raw` is a live handle from `new_stream`.
pub unsafe fn begin_capture(raw: *mut c_void) -> Result<(), &'static str> {
    let s = stream(raw);
    if s.capture().is_some() {
        return Err("capture already active on this stream");
    }
    *s.rec.borrow_mut() = Some(Rc::new(Capture { ops: RefCell::new(Vec::new()), active: std::cell::Cell::new(true) }));
    Ok(())
}

/// # Safety
/// `raw` is a live handle from `new_stream`.
pub unsafe fn end_capture(raw: *mut c_void) -> Result<HostGraph, &'static str> {
    let c = stream(raw).capture().ok_or("no capture active on this stream")?;
    *stream(raw).rec.borrow_mut() = None;
    c.active.set(false);
    let ops = c.ops.take();
    Ok(HostGraph { ops: Rc::new(ops) })
}

/// A recorded sequence of work, replayed in order.
pub struct HostGraph {
    ops: Rc<Vec<Op>>,
}

impl HostGraph {
    pub fn len(&self) -> usize {
        self.ops.len()
    }
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }
    /// Replay on `raw` (recorded as one unit when that stream captures).
    ///
    /// # Safety
    /// `raw` is a live handle from `new_stream`; the pointers the recorded work holds are still valid.
    pub unsafe fn launch(&self, raw: *mut c_void) {
        let ops = self.ops.clone();
        submit(raw, move || ops.iter().for_each(|op| op()));
    }
}

/// A host event: the time its stream passed the record point (timing) and, when it was last recorded inside a
/// capture, that capture (a stream waiting on it joins). Ordering is the issue order.
#[derive(Default)]
pub struct HostEvent {
    at: Mutex<Option<Instant>>,
    cap: RefCell<Option<Rc<Capture>>>,
    /// Its latest record under `PERSEUS_CPU_ORDER` (0: none).
    last: Cell<u64>,
}

pub fn new_event() -> *mut c_void {
    Box::into_raw(Box::<HostEvent>::default()) as *mut c_void
}

/// # Safety
/// `raw` came from `new_event` and is not used afterwards.
pub unsafe fn destroy_event(raw: *mut c_void) {
    drain();
    drop(Box::from_raw(raw as *mut HostEvent));
}

/// Record `ev` on `stream` (when the stream passes this point).
///
/// # Safety
/// Both handles are live; `ev` outlives every graph that recorded it.
pub unsafe fn record(ev: *mut c_void, stream: *mut c_void) {
    let e = ev as *const HostEvent;
    *(*e).cap.borrow_mut() = self::stream(stream).capture();
    submit(stream, move || *(*e).at.lock().unwrap() = Some(Instant::now()));
    if order().is_some() && !capturing(stream) {
        let r = DEFERRED.with(|d| {
            let mut d = d.borrow_mut();
            d.records += 1;
            d.records
        });
        (*e).last.set(r);
        push(stream, Item::Record(r));
    }
}

/// Make `stream` wait for `ev`: nothing to wait for on the host, but an event recorded inside a live capture pulls
/// the stream into that capture (cudaStreamWaitEvent under capture).
///
/// # Safety
/// Both handles are live.
pub unsafe fn wait(stream: *mut c_void, ev: *mut c_void) {
    let c = (*(ev as *const HostEvent)).cap.borrow().clone();
    if let Some(c) = c.filter(|c| c.active.get()) {
        let s = self::stream(stream);
        if s.capture().is_none() {
            *s.rec.borrow_mut() = Some(c);
        }
    } else if order().is_some() && !capturing(stream) {
        let r = (*(ev as *const HostEvent)).last.get();
        if r > DEFERRED.with(|d| d.borrow().passed) {
            push(stream, Item::Wait(r));
        }
    }
}

/// Milliseconds between two recorded events (`None` while either was never recorded).
///
/// # Safety
/// Both handles are live.
pub unsafe fn elapsed_ms(a: *mut c_void, b: *mut c_void) -> Option<f32> {
    drain();
    let ta = (*(a as *const HostEvent)).at.lock().unwrap().as_ref().copied()?;
    let tb = (*(b as *const HostEvent)).at.lock().unwrap().as_ref().copied()?;
    Some(if tb >= ta { (tb - ta).as_secs_f64() * 1e3 } else { -((ta - tb).as_secs_f64() * 1e3) } as f32)
}

/// The kernels' thread pool.
pub fn pool() -> &'static rayon::ThreadPool {
    static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let cpus = if std::env::var("PERSEUS_CPU_PIN").is_ok_and(|v| v == "0") { Vec::new() } else { core_cpus() };
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads())
            .thread_name(|i| format!("pc-host-{i}"))
            .start_handler(move |i| {
                if !cpus.is_empty() {
                    pin(cpus[i % cpus.len()]);
                }
            })
            .build()
            .expect("host kernel pool")
    })
}

/// One allowed CPU per physical core (the first sibling of each), in CPU order: the AVX-512 kernels are bound by
/// the multiply ports, which hyperthread siblings share.
fn core_cpus() -> Vec<usize> {
    // SAFETY: plain syscall into a zeroed cpu_set_t
    let allowed: Vec<usize> = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect()
    };
    let topo = |c: usize, f: &str| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/topology/{f}")).ok().map(|s| s.trim().to_string());
    let mut seen = std::collections::HashSet::new();
    allowed.into_iter().filter(|&c| seen.insert((topo(c, "physical_package_id"), topo(c, "core_id")))).collect()
}

fn pin(cpu: usize) {
    // SAFETY: plain syscall on the calling thread with a zeroed cpu_set_t
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_SET(cpu, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}

/// Threads of the kernel pool: `PERSEUS_CPU_THREADS`, else the available cores capped at 36.
pub fn threads() -> usize {
    std::env::var("PERSEUS_CPU_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n: &usize| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(36))
}

/// Run `f` on the kernel pool.
pub fn par<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    pool().install(f)
}

/// Back `bytes` at `p` with transparent huge pages where the kernel allows (MADV_HUGEPAGE) and fault every page
/// in now, in parallel on the kernel pool, so first launches do not pay page faults one 4 KB page at a time.
/// `PERSEUS_CPU_PREFAULT=0` leaves the memory lazy.
///
/// # Safety
/// `p .. p + bytes` is one live writable allocation whose contents the caller does not need (a byte per page is
/// overwritten with zero).
pub unsafe fn prefault(p: *mut u8, bytes: usize) {
    if std::env::var("PERSEUS_CPU_PREFAULT").is_ok_and(|v| v == "0") {
        return;
    }
    const PAGE: usize = 4096;
    let start = (p as usize).next_multiple_of(PAGE);
    if start < p as usize + bytes {
        libc::madvise(start as *mut c_void, (p as usize + bytes - start) / PAGE * PAGE, libc::MADV_HUGEPAGE);
    }
    let (base, pages) = (p as usize, bytes.div_ceil(PAGE));
    use rayon::prelude::*;
    par(|| {
        (0..pages).into_par_iter().with_min_len(512).for_each(|i| {
            // SAFETY: inside the allocation (caller contract)
            unsafe { std::ptr::write_volatile((base + (i * PAGE).min(bytes - 1)) as *mut u8, 0) };
        })
    });
}

/// (available, total) host memory in bytes (`/proc/meminfo`), the host's `cudaMemGetInfo`.
pub fn mem_info() -> (usize, usize) {
    let txt = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let field = |name: &str| {
        txt.lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(0, |kb| kb * 1024)
    };
    (field("MemAvailable:"), field("MemTotal:"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn inline_then_recorded_then_replayed() {
        let s = new_stream();
        let n = Rc::new(Cell::new(0));
        let m = n.clone();
        unsafe {
            submit(s, move || m.set(m.get() + 1));
            assert_eq!(n.get(), 1);
            begin_capture(s).unwrap();
            assert!(capturing(s));
            let m = n.clone();
            submit(s, move || m.set(m.get() + 10));
            assert_eq!(n.get(), 1);
            let g = end_capture(s).unwrap();
            assert_eq!(g.len(), 1);
            g.launch(s);
            g.launch(s);
            assert_eq!(n.get(), 21);
            destroy_stream(s);
        }
    }

    #[test]
    fn a_waiting_stream_joins_the_capture() {
        let (a, b, e) = (new_stream(), new_stream(), new_event());
        let n = Rc::new(Cell::new(0));
        unsafe {
            begin_capture(a).unwrap();
            record(e, a);
            wait(b, e);
            assert!(capturing(b));
            let m = n.clone();
            submit(b, move || m.set(m.get() + 1));
            let g = end_capture(a).unwrap();
            assert_eq!(n.get(), 0);
            assert!(!capturing(b));
            let m = n.clone();
            submit(b, move || m.set(m.get() + 100));
            assert_eq!(n.get(), 100);
            g.launch(a);
            assert_eq!(n.get(), 101);
            destroy_event(e);
            destroy_stream(a);
            destroy_stream(b);
        }
    }

    #[test]
    fn events_time_the_stream() {
        let s = new_stream();
        let (a, b) = (new_event(), new_event());
        unsafe {
            assert!(elapsed_ms(a, b).is_none());
            record(a, s);
            record(b, s);
            assert!(elapsed_ms(a, b).unwrap() >= 0.0);
            destroy_event(a);
            destroy_event(b);
            destroy_stream(s);
        }
    }

    /// Stream a writes 1 then 2 into a cell; b reads it between them, with or without the events that say so.
    fn hazard(o: Order, evented: bool) -> u32 {
        set_order(Some(o));
        let (a, b, e, f) = (new_stream(), new_stream(), new_event(), new_event());
        let (x, got) = (Rc::new(Cell::new(0)), Rc::new(Cell::new(0)));
        unsafe {
            let c = x.clone();
            submit(a, move || c.set(1));
            record(e, a);
            if evented {
                wait(b, e);
            }
            let (c, g) = (x.clone(), got.clone());
            submit(b, move || g.set(c.get()));
            record(f, b);
            if evented {
                wait(a, f);
            }
            submit(a, move || x.set(2));
            drain();
            assert!(!evented || got.get() == 1);
            destroy_event(e);
            destroy_event(f);
            destroy_stream(a);
            destroy_stream(b);
        }
        set_order(None);
        got.get()
    }

    #[test]
    fn a_dependent_launch_passes_an_event_wait() {
        set_order(Some(Order::New));
        let (a, b, e) = (new_stream(), new_stream(), new_event());
        let (x, got) = (Rc::new(Cell::new(0)), Rc::new(RefCell::new(vec![])));
        unsafe {
            for early in [false, true] {
                let c = x.clone();
                submit(a, move || c.set(c.get() + 1));
                record(e, a);
                wait(b, e);
                let (c, g) = (x.clone(), got.clone());
                let read = move || g.borrow_mut().push(c.get());
                if early { submit_dependent(b, read) } else { submit(b, read) }
                drain();
            }
            destroy_event(e);
            destroy_stream(a);
            destroy_stream(b);
        }
        set_order(None);
        assert_eq!(*got.borrow(), [1, 1]); // the second read misses the second write
    }

    #[test]
    fn a_missing_wait_shows_out_of_issue_order() {
        for o in [Order::Old, Order::New, Order::Random(1), Order::Random(2), Order::Random(3)] {
            assert_eq!(hazard(o, true), 1);
        }
        assert_eq!(hazard(Order::Old, false), 2); // b's read after a's second write
        assert_eq!(hazard(Order::New, false), 0); // before its first
    }
}
