//! Device memory: ONE `cudaMalloc` (the `Arena`), carved into lane-typed buffers at setup and frozen before the hot
//! loop, so nothing allocates or frees while kernels are in flight. This file is the only place in the workspace
//! that names `cudaMalloc*` / `cudaFree*` (grep gate in `tools/ci.sh`).
//!
//! Buffers are typed by their element, `DBuf<'a, S, T: Pod>`, lengths and offsets in elements; `'a` borrows the
//! arena, `S` is the lane whose stream orders every access, and moving a buffer to another lane consumes it
//! (`handoff`, `Ready::join`). Host reads (`download`) synchronize the owning stream only. On the host device the
//! arena is one host allocation and every copy a memcpy issued on the (inline) stream. Design notes:
//! docs/ARCHITECTURE.md "pc-cuda memory".
use crate::device::Device;
use crate::error::{check, Error, Result};
use crate::ffi::{self, MEMCPY_D2D, MEMCPY_D2H, MEMCPY_H2D};
use crate::lane::Lane;
use crate::stream::{Event, OnLane, Stream};
use std::cell::Cell;
use std::ffi::c_void;
use std::marker::PhantomData;

extern "C" {
    fn cudaMalloc(p: *mut *mut c_void, size: usize) -> i32;
    fn cudaFree(p: *mut c_void) -> i32;
    fn cudaMallocHost(p: *mut *mut c_void, size: usize) -> i32;
    fn cudaFreeHost(p: *mut c_void) -> i32;
}

/// Alignment of every arena carve (bytes): coalescing and vector loads up to 256-bit never straddle a carve.
pub const ARENA_ALIGN: usize = 256;

/// Element types that may live in device memory and travel by memcpy.
///
/// # Safety
/// `Copy`, no padding bytes, no pointers to host memory, and every bit pattern is a valid value (device memory and
/// zeroed pinned memory are read back as `T`).
pub unsafe trait Pod: Copy + 'static {}
// SAFETY: plain integers / floats / arrays of them; pc-core's DevPrimeConst is 8 x u64-sized fields without padding
// (size-asserted 64 B in pc-core).
unsafe impl Pod for u8 {}
unsafe impl Pod for u16 {}
unsafe impl Pod for u32 {}
unsafe impl Pod for u64 {}
unsafe impl Pod for i32 {}
unsafe impl Pod for i64 {}
unsafe impl Pod for f32 {}
unsafe impl Pod for f64 {}
unsafe impl Pod for pc_core::modmul::DevPrimeConst {}
unsafe impl<T: Pod, const K: usize> Pod for [T; K] {}

enum Backing {
    Device,
    /// The host device's memory (and the GPU-free unit tests').
    Host(std::alloc::Layout),
}

/// One `ARENA_ALIGN`-aligned host allocation of `bytes` (at least one alignment unit); `zeroed` for pinned buffers.
/// Allocations of `HUGE` bytes and more are huge-page aligned and faulted in up front (`pc_hostrt::prefault`).
fn host_alloc(bytes: usize, zeroed: bool) -> Result<(*mut u8, std::alloc::Layout)> {
    const HUGE: usize = 2 << 20;
    let align = if bytes >= HUGE { HUGE } else { ARENA_ALIGN };
    let layout = std::alloc::Layout::from_size_align(bytes.max(ARENA_ALIGN), align).map_err(|_| Error::Host("allocation size"))?;
    // SAFETY: non-zero size
    let p = unsafe { if zeroed { std::alloc::alloc_zeroed(layout) } else { std::alloc::alloc(layout) } };
    if p.is_null() {
        return Err(Error::Host("host allocation failed"));
    }
    if bytes >= HUGE && !zeroed {
        // SAFETY: the fresh allocation, contents unspecified
        unsafe { pc_hostrt::prefault(p, layout.size()) };
    }
    Ok((p, layout))
}

/// A copy of `bytes` from `src` to `dst` ordered on `s` (`kind`: the cudaMemcpyKind; the host device copies with
/// memcpy, inline or recorded with the stream).
///
/// # Safety
/// Both ranges valid for `bytes` until the copy ran on `s`; distinct.
unsafe fn copy<S: Lane>(s: &Stream<S>, dst: *mut c_void, src: *const c_void, bytes: usize, kind: i32, call: &'static str) -> Result<()> {
    if s.is_host() {
        let (d, x) = (dst as *mut u8, src as *const u8);
        pc_hostrt::submit(s.raw(), move || std::ptr::copy(x, d, bytes));
        return Ok(());
    }
    crate::stream::after(s.raw());
    check(ffi::cudaMemcpyAsync(dst, src, bytes, kind, s.raw()), call)
}

/// The one device allocation of a process, carved by a bump pointer. Not `Sync`: carving happens on the setup
/// thread.
pub struct Arena {
    base: *mut u8,
    cap: usize,
    used: Cell<usize>,
    frozen: Cell<bool>,
    backing: Backing,
}

impl Arena {
    /// One `cudaMalloc` of `bytes` (a host allocation on the host device).
    pub fn new(dev: &Device, bytes: usize) -> Result<Self> {
        if dev.is_host() {
            return Self::host(bytes);
        }
        let mut p = std::ptr::null_mut();
        // SAFETY: out-pointer to a local; the guard passed (`Device` exists)
        check(unsafe { cudaMalloc(&mut p, bytes.max(ARENA_ALIGN)) }, "cudaMalloc (arena)")?;
        Ok(Arena { base: p as *mut u8, cap: bytes, used: Cell::new(0), frozen: Cell::new(false), backing: Backing::Device })
    }

    fn host(bytes: usize) -> Result<Self> {
        let (base, layout) = host_alloc(bytes, false)?;
        Ok(Arena { base, cap: bytes, used: Cell::new(0), frozen: Cell::new(false), backing: Backing::Host(layout) })
    }

    #[cfg(test)]
    pub(crate) fn host_for_test(bytes: usize) -> Self {
        Self::host(bytes).unwrap()
    }

    /// Bytes `n` elements of `T` consume in an arena (one carve, alignment included). `MemPlan` sums these.
    pub const fn bytes_for<T>(n: usize) -> usize {
        (n * std::mem::size_of::<T>()).div_ceil(ARENA_ALIGN) * ARENA_ALIGN
    }

    /// Carve `n` elements of `T` for lane `S` (`ARENA_ALIGN`-aligned). Overflow is an error naming `what`.
    ///
    /// # Panics
    /// After `freeze`: an allocation in the hot loop is a programming error, not a runtime condition.
    pub fn alloc<S: Lane, T: Pod>(&self, what: &'static str, n: usize) -> Result<DBuf<'_, S, T>> {
        assert!(!self.frozen.get(), "arena is frozen: allocation of {what} in the hot loop");
        let off = self.used.get().div_ceil(ARENA_ALIGN) * ARENA_ALIGN;
        let need = n.saturating_mul(std::mem::size_of::<T>());
        if off.saturating_add(need) > self.cap {
            return Err(Error::ArenaFull { what, need, used: off, cap: self.cap });
        }
        self.used.set(off + need);
        // SAFETY: off + need <= cap, inside the allocation
        let ptr = unsafe { self.base.add(off) } as *mut T;
        Ok(DBuf { ptr, len: n, _l: PhantomData })
    }

    /// No allocation after this (enforced by `alloc`).
    pub fn freeze(&self) {
        self.frozen.set(true);
    }
    pub fn is_frozen(&self) -> bool {
        self.frozen.get()
    }
    pub fn used_bytes(&self) -> usize {
        self.used.get()
    }
    pub fn capacity(&self) -> usize {
        self.cap
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        match self.backing {
            // SAFETY: no buffer outlives the arena (borrow); wait for in-flight work, then the one free. Errors are
            // ignored in Drop.
            Backing::Device => unsafe {
                ffi::cudaDeviceSynchronize();
                cudaFree(self.base as *mut c_void);
            },
            // SAFETY: allocated by host_alloc with this layout; host work ran inline
            Backing::Host(layout) => unsafe { std::alloc::dealloc(self.base, layout) },
        }
    }
}

/// A device buffer of `len` elements of `T`, ordered by lane `S`, living in arena `'a`.
pub struct DBuf<'a, S: Lane, T: Pod> {
    ptr: *mut T,
    len: usize,
    _l: PhantomData<(&'a Arena, S, *const ())>,
}

fn bounds(what: &'static str, len: usize, cap: usize) -> Result<()> {
    if len > cap {
        return Err(Error::Bounds { what, len, cap });
    }
    Ok(())
}

impl<'a, S: Lane, T: Pod> DBuf<'a, S, T> {
    /// A second handle on `len` elements at `ptr` (e.g. several adjacent allocations of one arena seen as one
    /// buffer).
    ///
    /// # Safety
    /// `ptr..ptr + len` lies inside allocations of an arena that outlives `'a`; the caller keeps the handles that
    /// alias it from being used against each other (no concurrent writes through two of them).
    pub unsafe fn from_raw(ptr: *mut T, len: usize) -> Self {
        DBuf { ptr, len, _l: PhantomData }
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Read pointer for a launch on this buffer's lane.
    pub fn dptr(&self) -> *const T {
        self.ptr
    }
    /// Write pointer: needs exclusive access.
    pub fn dptr_mut(&mut self) -> *mut T {
        self.ptr
    }
    /// Untyped read pointer (kernel argument structs carry `*const c_void`).
    pub fn vptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }
    pub fn vptr_mut(&mut self) -> *mut c_void {
        self.ptr as *mut c_void
    }

    /// Synchronous upload at element offset `off` (setup / tests): ordered on the lane, returns after the copy
    /// completed (syncs this lane's stream; the source is pageable host memory).
    pub fn upload_at(&mut self, s: &Stream<S>, off: usize, data: &[T]) -> Result<()> {
        bounds("upload", off.saturating_add(data.len()), self.len)?;
        // SAFETY: range checked above; host slice live for the call, and the stream is synced before returning
        unsafe {
            copy(s, self.ptr.add(off) as *mut c_void, data.as_ptr() as *const c_void, std::mem::size_of_val(data), MEMCPY_H2D, "cudaMemcpyAsync H2D")?;
        }
        s.sync()
    }
    pub fn upload(&mut self, s: &Stream<S>, data: &[T]) -> Result<()> {
        self.upload_at(s, 0, data)
    }
    /// `upload_at` from the bytes of whole elements in device byte order (little endian), at any host alignment: a
    /// wire frame's words uploaded where they lie, without a copy into a `Vec<T>`.
    pub fn upload_bytes_at(&mut self, s: &Stream<S>, off: usize, bytes: &[u8]) -> Result<()> {
        let sz = std::mem::size_of::<T>();
        if bytes.len() % sz != 0 {
            return Err(Error::Bounds { what: "upload_bytes_at (bytes of a partial element)", len: bytes.len(), cap: bytes.len() / sz * sz });
        }
        bounds("upload", off.saturating_add(bytes.len() / sz), self.len)?;
        // SAFETY: range checked above (whole elements); host slice live for the call, and the stream is synced before
        // returning; the copy is bytewise, so the host alignment does not matter
        unsafe {
            copy(s, self.ptr.add(off) as *mut c_void, bytes.as_ptr() as *const c_void, bytes.len(), MEMCPY_H2D, "cudaMemcpyAsync H2D")?;
        }
        s.sync()
    }

    /// Host copy of elements `[off, off + n)`, ordered after everything issued on the lane (syncs the lane).
    pub fn download_range(&self, s: &Stream<S>, off: usize, n: usize) -> Result<Vec<T>> {
        bounds("download", off.saturating_add(n), self.len)?;
        let mut v: Vec<T> = Vec::with_capacity(n);
        // SAFETY: range checked; the copy writes n elements into the reserved capacity, completed by the sync
        // before set_len (T: Pod, any bit pattern valid)
        unsafe {
            copy(s, v.as_mut_ptr() as *mut c_void, self.ptr.add(off) as *const c_void, n * std::mem::size_of::<T>(), MEMCPY_D2H, "cudaMemcpyAsync D2H")?;
            s.sync()?;
            v.set_len(n);
        }
        Ok(v)
    }
    pub fn download(&self, s: &Stream<S>) -> Result<Vec<T>> {
        self.download_range(s, 0, self.len)
    }
    /// `download_range` of the elements starting at `off` that fill `out` (whole elements, in device byte order),
    /// written straight into `out` at any host alignment (syncs the lane).
    pub fn download_bytes_into(&self, s: &Stream<S>, off: usize, out: &mut [u8]) -> Result<()> {
        let sz = std::mem::size_of::<T>();
        if out.len() % sz != 0 {
            return Err(Error::Bounds { what: "download_bytes_into (bytes of a partial element)", len: out.len(), cap: out.len() / sz * sz });
        }
        bounds("download", off.saturating_add(out.len() / sz), self.len)?;
        // SAFETY: range checked (whole elements); `out` is exclusively borrowed for the call and the copy completes
        // at the sync before returning; the copy is bytewise, so the host alignment does not matter
        unsafe {
            copy(s, out.as_mut_ptr() as *mut c_void, self.ptr.add(off) as *const c_void, out.len(), MEMCPY_D2H, "cudaMemcpyAsync D2H")?;
        }
        s.sync()
    }

    /// Asynchronous H2D from pinned memory into `[off, off + src.len())`.
    ///
    /// # Safety
    /// `src` must stay alive and unmodified until the stream has passed this copy (join/wait the `Ready` that
    /// covers it before reusing the pinned slot).
    pub unsafe fn upload_pinned_async(&mut self, s: &Stream<S>, off: usize, src: &PinnedBuf<T>) -> Result<()> {
        bounds("upload_pinned_async", off.saturating_add(src.len()), self.len)?;
        copy(s, self.ptr.add(off) as *mut c_void, src.as_ptr() as *const c_void, src.len() * std::mem::size_of::<T>(), MEMCPY_H2D, "cudaMemcpyAsync H2D (pinned)")
    }

    /// Asynchronous H2D of the pinned words `src[src_off..src_off + n]` into `[off, off + n)`.
    ///
    /// # Safety
    /// As `upload_pinned_async`, for that range of `src`.
    pub unsafe fn upload_pinned_range_async(&mut self, s: &Stream<S>, off: usize, src: &PinnedBuf<T>, src_off: usize, n: usize) -> Result<()> {
        bounds("upload_pinned_range_async", off.saturating_add(n), self.len)?;
        bounds("upload_pinned_range_async (source)", src_off.saturating_add(n), src.len())?;
        copy(s, self.ptr.add(off) as *mut c_void, src.as_ptr().add(src_off) as *const c_void, n * std::mem::size_of::<T>(), MEMCPY_H2D, "cudaMemcpyAsync H2D (pinned range)")
    }

    /// Asynchronous D2H of `[off, off + dst.len())` into pinned memory.
    ///
    /// # Safety
    /// `dst` must not be read or dropped until the stream has passed this copy.
    pub unsafe fn download_pinned_async(&self, s: &Stream<S>, off: usize, dst: &mut PinnedBuf<T>) -> Result<()> {
        bounds("download_pinned_async", off.saturating_add(dst.len()), self.len)?;
        copy(s, dst.as_mut_ptr() as *mut c_void, self.ptr.add(off) as *const c_void, dst.len() * std::mem::size_of::<T>(), MEMCPY_D2H, "cudaMemcpyAsync D2H (pinned)")
    }

    /// Zero `n` elements from `off` (ordered on the lane).
    pub fn zero_range(&mut self, s: &Stream<S>, off: usize, n: usize) -> Result<()> {
        bounds("zero_range", off.saturating_add(n), self.len)?;
        let (p, b) = (unsafe { self.ptr.add(off) } as *mut u8, n * std::mem::size_of::<T>());
        if s.is_host() {
            let pu = p as usize;
            // SAFETY: range checked, valid while the arena lives
            unsafe { pc_hostrt::submit(s.raw(), move || std::ptr::write_bytes(pu as *mut u8, 0, b)) };
            return Ok(());
        }
        crate::stream::after(s.raw());
        // SAFETY: range checked
        check(unsafe { ffi::cudaMemsetAsync(p as *mut c_void, 0, b, s.raw()) }, "cudaMemsetAsync")
    }
    /// Zero the whole buffer (ordered on the lane).
    pub fn zero(&mut self, s: &Stream<S>) -> Result<()> {
        if s.is_host() {
            let (p, n) = (self.ptr as *mut u8, self.len * std::mem::size_of::<T>());
            // SAFETY: whole owned range, valid while the arena lives
            unsafe { pc_hostrt::submit(s.raw(), move || std::ptr::write_bytes(p, 0, n)) };
            return Ok(());
        }
        crate::stream::after(s.raw());
        // SAFETY: whole owned range
        check(
            unsafe { ffi::cudaMemsetAsync(self.ptr as *mut c_void, 0, self.len * std::mem::size_of::<T>(), s.raw()) },
            "cudaMemsetAsync",
        )
    }
    /// Device-to-device copy of `n` elements from another buffer of the same lane.
    pub fn copy_from(&mut self, s: &Stream<S>, src: &DBuf<'_, S, T>, n: usize) -> Result<()> {
        bounds("copy_from (dst)", n, self.len)?;
        bounds("copy_from (src)", n, src.len)?;
        // SAFETY: ranges checked; distinct buffers (&mut self vs &src)
        unsafe { copy(s, self.ptr as *mut c_void, src.ptr as *const c_void, n * std::mem::size_of::<T>(), MEMCPY_D2D, "cudaMemcpyAsync D2D") }
    }
    /// Device-to-device copy of `n` elements from `off` to the device address `dst`.
    ///
    /// # Safety
    /// `dst` must address `n` writable elements on this buffer's device, not overlapping it.
    pub unsafe fn copy_to_raw(&self, s: &Stream<S>, off: usize, dst: *mut c_void, n: usize) -> Result<()> {
        bounds("copy_to_raw", off.saturating_add(n), self.len)?;
        copy(s, dst, self.ptr.add(off) as *const c_void, n * std::mem::size_of::<T>(), MEMCPY_D2D, "cudaMemcpyAsync D2D")
    }
    /// Device-to-device copy of `n` elements from `src` at `src_off` to this buffer at `off`.
    pub fn copy_from_at(&mut self, s: &Stream<S>, off: usize, src: &DBuf<'_, S, T>, src_off: usize, n: usize) -> Result<()> {
        bounds("copy_from_at (dst)", off.saturating_add(n), self.len)?;
        bounds("copy_from_at (src)", src_off.saturating_add(n), src.len)?;
        // SAFETY: ranges checked; distinct buffers (&mut self vs &src)
        unsafe { copy(s, self.ptr.add(off) as *mut c_void, src.ptr.add(src_off) as *const c_void, n * std::mem::size_of::<T>(), MEMCPY_D2D, "cudaMemcpyAsync D2D") }
    }
    /// Copy `n` elements from `src` (memory of `src_dev`) at element `src_off` into this buffer (memory of
    /// `dst_dev`) at element `off`, ordered on `s` (a stream of either device). One `cudaMemcpyAsync` with
    /// `cudaMemcpyDefault` (unified addressing names the devices): direct over the bus when peer access is enabled
    /// (`Device::enable_peer`), staged by the driver otherwise, and capturable into a graph, unlike
    /// `cudaMemcpyPeerAsync`.
    ///
    /// # Safety
    /// `src` may belong to another device or lane, so nothing orders this read for the caller: `s` must wait for the
    /// event that publishes `src` (`Stream::wait` works across devices), nothing may write `src` before an event
    /// recorded on `s` after the copy, and the two ranges must not overlap.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn copy_from_peer<U: Lane>(&mut self, s: &Stream<S>, dst_dev: &Device, off: usize, src: &DBuf<'_, U, T>, src_dev: &Device, src_off: usize, n: usize) -> Result<()> {
        bounds("copy_from_peer (dst)", off + n, self.len)?;
        bounds("copy_from_peer (src)", src_off + n, src.len)?;
        let host = [s.is_host(), dst_dev.is_host(), src_dev.is_host()];
        if host.contains(&true) && host.contains(&false) {
            return Err(Error::Host("copy_from_peer: between a GPU and the host device"));
        }
        let kind = if dst_dev.ordinal() == src_dev.ordinal() { MEMCPY_D2D } else { ffi::MEMCPY_DEFAULT };
        copy(s, self.ptr.add(off) as *mut c_void, src.ptr.add(src_off) as *const c_void, n * std::mem::size_of::<T>(), kind, "cudaMemcpyAsync (peer)")
    }
    /// Device-to-device copy of `n` elements of constant data into this buffer.
    pub fn copy_from_const(&mut self, s: &Stream<S>, src: &ConstBuf<'_, T>, n: usize) -> Result<()> {
        bounds("copy_from_const (dst)", n, self.len)?;
        bounds("copy_from_const (src)", n, src.len)?;
        // SAFETY: ranges checked; constant data is never written after setup
        unsafe { copy(s, self.ptr as *mut c_void, src.ptr as *const c_void, n * std::mem::size_of::<T>(), MEMCPY_D2D, "cudaMemcpyAsync D2D (const)") }
    }

    /// Move the buffer to lane `U`: `ev` is recorded after the last access on `S` and `U` waits on it.
    pub fn handoff<U: Lane>(self, from: &Stream<S>, to: &Stream<U>, ev: &Event) -> Result<DBuf<'a, U, T>> {
        ev.record(from)?;
        to.wait(ev)?;
        // SAFETY: `to` waits for the event recorded after the last access on S
        Ok(unsafe { self.relane::<U>() })
    }

    /// Split into two disjoint buffers at element `at` (both stay on lane S; the parent is consumed).
    pub fn split(self, at: usize) -> Result<(DBuf<'a, S, T>, DBuf<'a, S, T>)> {
        bounds("split", at, self.len)?;
        // SAFETY: at <= len
        let hi = unsafe { self.ptr.add(at) };
        Ok((DBuf { ptr: self.ptr, len: at, _l: PhantomData }, DBuf { ptr: hi, len: self.len - at, _l: PhantomData }))
    }

    /// Freeze into shared read-only data: waits for the lane's work, consumes the writable handle.
    pub fn into_const(self, s: &Stream<S>) -> Result<ConstBuf<'a, T>> {
        s.sync()?;
        Ok(ConstBuf { ptr: self.ptr, len: self.len, _a: PhantomData })
    }
}

impl<'a, S: Lane, T: Pod> OnLane for DBuf<'a, S, T> {
    type Lane = S;
    type On<U: Lane> = DBuf<'a, U, T>;
    unsafe fn relane<U: Lane>(self) -> DBuf<'a, U, T> {
        DBuf { ptr: self.ptr, len: self.len, _l: PhantomData }
    }
}

/// Immutable device data written once at setup (followed by a sync of the writing lane): readable from any lane.
pub struct ConstBuf<'a, T: Pod> {
    ptr: *const T,
    len: usize,
    _a: PhantomData<&'a Arena>,
}
impl<T: Pod> Clone for ConstBuf<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: Pod> Copy for ConstBuf<'_, T> {}

impl<'a, T: Pod> ConstBuf<'a, T> {
    /// Carve, upload and sync (setup only).
    pub fn new<S: Lane>(arena: &'a Arena, what: &'static str, s: &Stream<S>, data: &[T]) -> Result<Self> {
        let mut b = arena.alloc::<S, T>(what, data.len())?;
        b.upload(s, data)?;
        b.into_const(s)
    }
    pub fn dptr(&self) -> *const T {
        self.ptr
    }
    pub fn vptr(&self) -> *const c_void {
        self.ptr as *const c_void
    }
    /// Pointer to element `i` (row/table offsets in launch arguments).
    pub fn dptr_at(&self, i: usize) -> Result<*const T> {
        bounds("ConstBuf::dptr_at", i, self.len)?;
        // SAFETY: i <= len
        Ok(unsafe { self.ptr.add(i) })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    /// Host copy (tests, checks; syncs the given stream).
    pub fn download<S: Lane>(&self, s: &Stream<S>) -> Result<Vec<T>> {
        let view: DBuf<'a, S, T> = DBuf { ptr: self.ptr as *mut T, len: self.len, _l: PhantomData };
        view.download(s)
    }
}

/// Pinned (page-locked) host memory for asynchronous copies. Zero-initialized. Setup-time allocation: the
/// pinned arena (stage ring + KV pages) is carved from one of these.
pub struct PinnedBuf<T: Pod> {
    ptr: *mut T,
    len: usize,
    /// Host device: plain host memory of this layout.
    host: Option<std::alloc::Layout>,
}

impl<T: Pod> PinnedBuf<T> {
    pub fn new(dev: &Device, len: usize) -> Result<Self> {
        let bytes = (len * std::mem::size_of::<T>()).max(1);
        if dev.is_host() {
            let (p, layout) = host_alloc(bytes, true)?;
            return Ok(PinnedBuf { ptr: p as *mut T, len, host: Some(layout) });
        }
        let mut p = std::ptr::null_mut();
        // SAFETY: out-pointer to a local
        check(unsafe { cudaMallocHost(&mut p, bytes) }, "cudaMallocHost")?;
        // SAFETY: freshly allocated `bytes` of host memory; zero is a valid T (Pod)
        unsafe { std::ptr::write_bytes(p as *mut u8, 0, bytes) };
        Ok(PinnedBuf { ptr: p as *mut T, len, host: None })
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: len initialized elements (zeroed at creation, Pod)
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as above, exclusive borrow
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T: Pod> Drop for PinnedBuf<T> {
    fn drop(&mut self) {
        // SAFETY: owned allocation (cudaFreeHost synchronizes; host work ran inline); errors ignored in Drop
        unsafe {
            match self.host {
                Some(layout) => std::alloc::dealloc(self.ptr as *mut u8, layout),
                None => {
                    cudaFreeHost(self.ptr as *mut c_void);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lane::Compute;

    #[test]
    fn carve_aligns_and_overflow_is_an_error() {
        let a = Arena::host_for_test(4096);
        let x = a.alloc::<Compute, u32>("x", 3).unwrap();
        let y = a.alloc::<Compute, u64>("y", 5).unwrap();
        assert_eq!(x.dptr() as usize % ARENA_ALIGN, 0);
        assert_eq!(y.dptr() as usize - x.dptr() as usize, ARENA_ALIGN);
        assert_eq!(a.used_bytes(), ARENA_ALIGN + 40);
        assert_eq!(Arena::bytes_for::<u32>(3), ARENA_ALIGN);
        assert_eq!(Arena::bytes_for::<u64>(64), 2 * ARENA_ALIGN);
        match a.alloc::<Compute, u8>("big", 4096) {
            Err(Error::ArenaFull { what: "big", .. }) => {}
            _ => panic!("expected ArenaFull"),
        }
        let (lo, hi) = a.alloc::<Compute, u32>("s", 10).unwrap().split(4).unwrap();
        assert_eq!((lo.len(), hi.len()), (4, 6));
        assert_eq!(hi.dptr() as usize - lo.dptr() as usize, 16);
    }

    #[test]
    #[should_panic(expected = "arena is frozen")]
    fn alloc_after_freeze_panics() {
        let a = Arena::host_for_test(4096);
        let _x = a.alloc::<Compute, u32>("before", 16).unwrap();
        a.freeze();
        let _y = a.alloc::<Compute, u32>("after", 16);
    }
}
