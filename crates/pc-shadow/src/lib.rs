//! pc-shadow: the single level / degree / scale / pack-tag engine of perseus (CUDA-free).
//!
//! The planner simulation, the numpy fake, the bootstrap setup and the GPU runtime all ask the same `Shadow` what
//! an op does to a ciphertext's bookkeeping (`rules`), where a refresh lands (`route`), how the pack tag propagates
//! (`tag`) and what the EvalMod program is (`evalmod`). Deviations of the Python planner/fakes from the C++ truth are
//! named `quirks`, switched per configuration.
pub mod error;
pub mod evalmod;
pub mod fides;
pub mod graph;
pub mod group;
pub mod meta;
pub mod quirks;
pub mod route;
pub mod rules;
pub mod sim;
pub mod tag;

pub use error::{Error, Result};
pub use meta::{ChainShape, CtMeta};
pub use quirks::{Quirk, Quirks};
pub use route::{BtsConfig, Finish, Landing, Route};
pub use rules::{Consts, Operand, Prelude, PtMeta, Recipe, Shadow, ShadowConfig};

fn sums(name: &str) -> Option<usize> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// PC_COEFF_MANY=<k>: up to `k` streamed-weight sums over one set of term ciphertexts run together through pc-gpu
/// `CoeffRowsDevice::sum_many` (one launch for several sums, lazy butterflies); unset, 0 or 1: PC_COEFF_GROUP decides.
pub fn coeff_many() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| sums("PC_COEFF_MANY").is_some_and(|k| k > 1))
}

/// The most sums over one set of term ciphertexts batched together: PC_COEFF_MANY's, else PC_COEFF_GROUP's (default 8,
/// pc-gpu `CoeffRowsDevice::sum_group`: one launch a sum, stored NTT rows; 0 or 1: each sum alone). The words are the same.
pub fn coeff_group() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| sums(if coeff_many() { "PC_COEFF_MANY" } else { "PC_COEFF_GROUP" }).unwrap_or(8))
}
