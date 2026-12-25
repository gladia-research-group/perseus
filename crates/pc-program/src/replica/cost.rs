//! The cost model: a step's device time (ms, n32).
use crate::bind::{Bound, StepOp, UnitKind, NONE};
use pc_gpu::bts::RouteKind;
use pc_gpu::DevWord;

/// Device time of a step (ms, n32): the Llama prefill profile's averages per kind (a finish ~11.7 ms per output
/// refreshed; refreshes ~11.9 ms; products 0.09, key switches 0.06, rescales 0.03, element-wise ~0.01).
/// With the placement search (`crate::switch::fine_cost`): the times measured on decode blocks where there are some.
pub(crate) fn cost<W: DevWord>(b: &Bound<'_, W>, i: usize) -> f64 {
    if crate::switch::fine_cost() {
        if let Some(ms) = measured_cost(b, i) {
            return ms;
        }
    }
    match &b.steps[i].op {
        StepOp::Finish { f } => b.finishes.get(*f as usize).map_or(11.7, |fs| finish_ms(Some(&fs.desc), fs.ins.len(), fs.outs.len())),
        // a refresh: ~11.9 ms on the dense route (Llama's complex payloads), ~7.5 ms a single on the others, a complex
        // pair ~10 ms (5 per step)
        StepOp::Bootstrap { kind, .. } => match b.unit_of.get(i).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize].kind) {
            Some(UnitKind::Pair { .. }) => 5.0,
            // a dense batch placed whole: 7 % less a refresh than one by one (measured in pairs)
            Some(UnitKind::Refresh { route, .. }) if prefill_cost() && super::batch_whole() => 0.93 * refresh_ms(route),
            _ if matches!(kind, RouteKind::Dense) => 11.9,
            _ => 7.5,
        },
        StepOp::CoeffSum { .. } => 0.5,
        StepOp::Rotate { g, .. } if *g == NONE => 0.005,
        StepOp::Rotate { .. } | StepOp::Conjugate { .. } => 0.058,
        StepOp::Mult | StepOp::Square | StepOp::MultRescale { .. } => 0.09,
        // a sum of products relinearized once: 0.2 ms for two products, 0.84 for sixteen (medians of a traced Llama step)
        StepOp::MultSum { s } => 0.11 + 0.046 * b.mult_sums.get(*s as usize).map_or(2, |x| x.len() / 2) as f64,
        StepOp::RotateSum { l, .. } => 0.06 * (b.step_lists.get(*l as usize).map_or(1, |v| v.len()) as f64 + 1.0),
        StepOp::Rescale => 0.029,
        StepOp::MultPt(_) | StepOp::AddPt(_) => 0.011,
        _ => 0.008,
    }
}

/// Device times (ms, n32, one GPU's compute stream, decode): a StC-first refresh of a real payload 10.75, 9.77 with one
/// raise prime dropped and 0.49 less per further one, of a complex payload 15.1 less 0.86 per dropped prime; the
/// shipped order 13.5; SPRU 5.43 less 0.27; SparseB 8.8 (256 slots) or 9.36 (512) less 0.47, 15.2 at 16384; a weight sum linear in the levels left (32 terms: 0.86 at level 24,
/// 0.18 at 48). A key switch by its level (0.13 at level 24, 0.055 at 48), half in a batch (a rotation grid, a pair);
/// a hoisted rotation sum 1 + 0.18 per term of one; a relinearized product about one and a half.
fn measured_cost<W: DevWord>(b: &Bound<'_, W>, i: usize) -> Option<f64> {
    let st = &b.steps[i];
    match &st.op {
        StepOp::Bootstrap { route, .. } if b.unit_of.get(i).is_none_or(|&u| u == NONE) => Some(refresh_ms(route)),
        StepOp::CoeffSum { c } => {
            let n = b.coeff_sums.get(*c as usize).map_or(32, |c| c.ins.len()) as f64 / 32.0;
            Some(n * (0.03 + 0.0279 * (54.0 - f64::from(st.meta.level)).max(1.0)))
        }
        StepOp::Rotate { g, .. } if *g == NONE => None,
        StepOp::Rotate { .. } | StepOp::Conjugate { .. } => {
            let batch = b.unit_of.get(i).filter(|&&u| u != NONE).is_some_and(|&u| !b.units[u as usize].off && b.units[u as usize].hi - b.units[u as usize].lo > 1);
            Some(key_switch_ms(st.meta.level) * if batch { 0.5 } else { 1.0 })
        }
        StepOp::RotateSum { l, .. } => Some(key_switch_ms(st.meta.level) * (1.0 + 0.18 * b.step_lists.get(*l as usize).map_or(1, |v| v.len()) as f64)),
        StepOp::Mult | StepOp::Square | StepOp::MultRescale { .. } => Some(0.085 + 0.0035 * (42.0 - f64::from(st.meta.level)).max(0.0)),
        _ => None,
    }
}

/// PC_REPLICA_COST=prefill (default off): finishes and shipped-order refreshes at a step profile of the Llama prefill
/// (one RTX PRO 6000, the 23 December kernels) instead of the decode's averages.
pub(crate) fn prefill_cost() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_REPLICA_COST").is_ok_and(|v| v.trim() == "prefill"))
}

/// A finish by its inputs and outputs (ms, n32, `prefill_cost`): a plaintext matmul's 56 outputs 478, 12 118, 8 of 28
/// inputs 100; a ciphertext product's 8 outputs 111 to 135.
pub(crate) fn finish_ms(desc: Option<&str>, ins: usize, outs: usize) -> f64 {
    if !prefill_cost() {
        return 11.7 * outs.max(1) as f64;
    }
    match desc.is_some_and(|d| d.contains("\"op\":\"ccmm\"") || d.contains("\"op\": \"ccmm\"")) {
        true => 15.4 * outs as f64,
        false => 1.2 * ins as f64 + 8.37 * outs.max(1) as f64,
    }
}

/// One refresh by its route (ms, n32; `measured_cost`'s figures; the shipped order: a profile of the Llama prefill).
pub(crate) fn refresh_ms(r: &pc_shadow::Route) -> f64 {
    let d = f64::from(r.raise_drop);
    match r.slots % 32768 {
        _ if r.spru_h > 0 => 5.43 - 0.27 * d,
        0 if !r.stc_first && !prefill_cost() => 13.5,
        0 if !r.stc_first && r.real => 10.5,
        0 if !r.stc_first => 12.08,
        0 if !r.real => 15.1 - 0.86 * d,
        0 if r.raise_drop == 0 => 10.75,
        0 => 10.26 - 0.487 * d,
        1..=256 => 8.8 - 0.467 * d,
        257..=1024 => 9.36 - 0.467 * d,
        1025..=4096 if prefill_cost() => 10.95,
        1025..=4096 => 15.2 - 0.467 * d,
        _ => 15.2 - 0.467 * d,
    }
}

/// One key switch at a level (ms, n32).
fn key_switch_ms(level: u32) -> f64 {
    0.052 + 0.0029 * (48.0 - f64::from(level)).max(0.0)
}
