//! pc-kernels: the CUDA kernels of perseus as C++ templates over (Word, ModMul), one instantiation per
//! translation unit, each exporting a `KernelTable` of `extern "C"` launchers (see `kernels/args.cuh`).
//! Rust side: `args` mirrors the ABI structs with size asserts, `table` resolves an instantiation's table.
pub mod args;
pub mod ring;
pub mod table;

pub use args::*;
pub use ring::{ring_table, RingTable, RingWord};
pub use table::{table, Instance, TableError};

extern "C" {
    /// PC_TL (diagnostic): `buf[idx]` = the device's %globaltimer (ns) when the launch on `stream` runs; 0 = launched.
    pub fn pc_stamp(buf: *mut u64, idx: i32, stream: *mut std::ffi::c_void) -> i32;
    /// PC_PDL_STRICT (diagnostic): the next launch on `stream` is a plain one, whatever its launcher asked for.
    pub fn pc_launch_plain_next(stream: *mut std::ffi::c_void);
    /// u32 words of a conversion job's table for `nt` targets (kernels/bconv_table.cuh, PC_TUNE_BCONV_TAB).
    pub fn pc_bconv_table_words(nt: i32) -> i64;
    /// That table of the job whose pool words (u32) start at `job_pool`, `primes` by prime id, into `out`.
    pub fn pc_bconv_table(job_pool: *const u32, ns: i32, nt: i32, exact: i32, prescaled: i32, primes: *const u64, out: *mut u32);
    /// PC_FORK_SOLID: an empty plain launch, which starts when all before it on `stream` is complete.
    pub fn pc_solid(stream: *mut std::ffi::c_void) -> i32;
    /// PC_FORK_DELAY (a test): holds `stream` for `us` microseconds.
    pub fn pc_spin(us: u32, stream: *mut std::ffi::c_void) -> i32;
    /// `n` u64 of mapped, portable pinned host memory (null on failure); never freed (a diagnostic's lifetime).
    pub fn pc_stamp_alloc(n: usize) -> *mut u64;
}

/// The value of `#define <name> <digits>` in `src` (a C header), evaluated at compile time; 0 when absent.
pub(crate) const fn cuh_define(src: &str, name: &str) -> u32 {
    let (s, n) = (src.as_bytes(), name.as_bytes());
    let key = b"#define ";
    let mut i = 0;
    while i + key.len() + n.len() < s.len() {
        let mut j = 0;
        while j < key.len() && s[i + j] == key[j] {
            j += 1;
        }
        let mut k = 0;
        while j == key.len() && k < n.len() && s[i + j + k] == n[k] {
            k += 1;
        }
        if k == n.len() && s[i + j + k] == b' ' {
            let (mut p, mut v) = (i + j + k + 1, 0u32);
            while p < s.len() && s[p].is_ascii_digit() {
                v = v * 10 + (s[p] - b'0') as u32;
                p += 1;
            }
            return v;
        }
        i += 1;
    }
    0
}

/// The kernels' header, for the ABI asserts of `args` and `ring`.
pub(crate) const ARGS_CUH: &str = include_str!("../kernels/args.cuh");
