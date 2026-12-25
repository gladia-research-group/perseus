//! PC_STREAM_HELD: the streamed weight rows each device keeps, its room for them, and which device keeps a row.
use super::MAX_DEVS;
use crate::bind::{Bound, StepOp};
use pc_gpu::DevWord;
use std::collections::HashMap;

/// A weight sum whose rows no device keeps yet (`Groups::home`).
pub(super) const NO_HOME: u8 = u8::MAX;

/// What a weight row beyond a device's room costs a placement (ms): more than computing its term elsewhere saves.
pub(super) const ROW_OVER_MS: f64 = 0.05;

/// PC_STREAM_HELD=auto: each device keeps the streamed weight rows its own sums read after their first upload, every row
/// on one device: this device's share of them, what its memory has room for beside the rest of the session
/// (`set_auto_share`), the devices alike at most; None = off (weight frames). One device keeps every row or none.
pub fn held_share(devs: usize) -> Option<f64> {
    let s = f64::from_bits(AUTO_SHARE.load(std::sync::atomic::Ordering::Relaxed));
    (held_auto() && (devs > 1 || s >= 1.0)).then(|| s.min(1.0 / devs as f64))
}

static AUTO_SHARE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x3FF0_0000_0000_0000); // 1.0

/// PC_STREAM_HELD=auto: the weight rows kept on the devices (else streamed through weight frames).
pub fn held_auto() -> bool {
    std::env::var("PC_STREAM_HELD").is_ok_and(|v| v.trim() == "auto")
}

/// This device's share (`held_share`), found when the session's memory is laid out.
pub fn set_auto_share(s: f64) {
    AUTO_SHARE.store(s.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// The rows of a block of `rows` each device has room for.
pub fn held_room(rows: u32, devs: usize) -> [u32; MAX_DEVS] {
    let mut room = [u32::MAX; MAX_DEVS];
    if let Some(s) = held_share(devs) {
        let part = |x: f64| ((f64::from(rows) * x / 32.0).ceil() * 32.0) as u32;
        room[0] = part(s);
        room[1..devs].iter_mut().for_each(|r| *r = part((1.0 - s) / (devs - 1) as f64));
    }
    room
}

/// PC_STREAM_HELD: the device keeping each streamed weight row (block tag, frame row), where the first plan of a block
/// that sums it put the sum.
#[derive(Default)]
pub struct WeightHomes(HashMap<(usize, u32), u8>);

impl WeightHomes {
    /// The device keeping the rows of step `i` of `b`, a streamed sum (an earlier plan's choice).
    pub fn of<W: DevWord>(&self, b: &Bound<'_, W>, i: usize) -> Option<u8> {
        match b.steps[i].op {
            StepOp::CoeffSum { c } => b.coeff_sums[c as usize].rows.first().and_then(|&r| self.0.get(&(b.stream_src.tag, r)).copied()),
            _ => None,
        }
    }
    /// The rows of `b`'s streamed sums without a home yet kept where the plan's `dev` (per step) runs their sums.
    pub fn record<W: DevWord>(&mut self, b: &Bound<'_, W>, dev: &[u8]) {
        if b.stream_src.linears.is_empty() {
            return;
        }
        for (i, st) in b.steps.iter().enumerate() {
            if let StepOp::CoeffSum { c } = st.op {
                for &r in &b.coeff_sums[c as usize].rows {
                    self.0.entry((b.stream_src.tag, r)).or_insert(dev[i]);
                }
            }
        }
    }
}
