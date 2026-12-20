//! The replica plan's pure helpers (no device): the copy link's busy intervals (`sim::link`), the placement simulator
//! on two in-order devices (`sim::simulate`), the ids of steps a helper runs beside its device (`dup_id`), and the
//! streamed weight rows (`residency::ranges` / `join_rows` / `covers`, the frames staged `ahead`).
#![cfg(feature = "gpu")]
use pc_program::bind::NONE;
use pc_program::replica::sim::{link, simulate, Groups};
use pc_program::replica::{dup_id, dup_of, MAX_DEVS};
use pc_program::residency::{ahead, covers, join_rows, ranges};

/// The simulated block of issue groups `(reads, writes, ms)` on two devices under placement `on`: every slot's value
/// on this device at the start, a copy 0.5 ms for an input and 0.25 ms for a written value.
fn sim(gs: &[(Vec<u32>, Vec<u32>, f64)], on: &[u8]) -> f64 {
    let ns = 1 + gs.iter().flat_map(|g| g.0.iter().chain(&g.1)).copied().max().unwrap_or(0) as usize;
    let spans: Vec<(usize, usize)> = (0..gs.len()).map(|k| (k, k + 1)).collect();
    let grw: Vec<(Vec<u32>, Vec<u32>)> = gs.iter().map(|g| (g.0.clone(), g.1.clone())).collect();
    let gc: Vec<f64> = gs.iter().map(|g| g.2).collect();
    let gwc: Vec<Vec<f64>> = gs.iter().map(|g| vec![0.25; g.1.len()]).collect();
    let none = vec![vec![]; gs.len()];
    let g = Groups { gs: &spans, grw: &grw, gc: &gc, gown: &none, share: &vec![vec![]; gs.len()], icp: &vec![0.5; ns], gwc: &gwc, gdyn: &vec![false; gs.len()], fan: &[], readers: &[], srows: &[], home: &[], room: [u32::MAX; MAX_DEVS], outs: &[], v0: &[], ns, devs: 2 };
    simulate(&g, on)
}

#[test]
fn link_takes_the_first_free_span() {
    let mut busy = vec![];
    assert_eq!(link(&mut busy, 0.0, 1.0), 0.0);
    // behind the copy in flight, merged with it
    assert_eq!(link(&mut busy, 0.5, 1.0), 1.0);
    assert_eq!(busy, [(0.0, 2.0)]);
    assert_eq!(link(&mut busy, 5.0, 1.0), 5.0);
    // a gap that fits, then one that does not (it waits for the interval after it, the three merged)
    assert_eq!(link(&mut busy, 2.0, 2.0), 2.0);
    assert_eq!(busy, [(0.0, 4.0), (5.0, 6.0)]);
    assert_eq!(link(&mut busy, 3.5, 1.0), 4.0);
    assert_eq!(busy, [(0.0, 6.0)]);
}

#[test]
fn simulate_counts_copies_and_overlap() {
    let apart = [(vec![0], vec![2], 1.0), (vec![1], vec![3], 1.0)];
    // one device: in order
    assert_eq!(sim(&apart, &[0, 0]), 2.0);
    // the second on the helper after its input's copy, beside the first
    assert_eq!(sim(&apart, &[0, 1]), 1.5);
    // a chain across the devices: the input over, the written value back
    let chain = [(vec![0], vec![1], 1.0), (vec![1], vec![2], 1.0)];
    assert_eq!(sim(&chain, &[1, 0]), 2.75);
    assert_eq!(sim(&chain, &[0, 0]), 2.0);
}

#[test]
fn dup_ids_round_trip() {
    for (i, d) in [(0u32, 1u8), (5, 3), (0xff_fffe, 7)] {
        assert_eq!(dup_of(dup_id(i, d)), Some((i, d)));
    }
    assert_eq!(dup_of(5), None);
    assert_eq!(dup_of(NONE), None);
}

#[test]
fn weight_rows() {
    assert_eq!(ranges(vec![5, 3, 4, 9, 4]), [(3, 6), (9, 10)]);
    assert_eq!(join_rows(&vec![(0, 2)], &vec![(1, 4), (6, 7)]), [(0, 4), (6, 7)]);
    // None = every row
    assert!(covers(&None, Some(&vec![(0, 9)])));
    assert!(!covers(&Some(vec![(0, 4)]), None));
    assert!(covers(&Some(vec![(0, 4), (6, 8)]), Some(&vec![(1, 3), (6, 7)])));
    assert!(!covers(&Some(vec![(0, 4)]), Some(&vec![(3, 5)])));
    // the frames free while block `pos` runs: up to the first one a block before takes
    assert_eq!(ahead(2, 0, 4), [1]);
    assert_eq!(ahead(3, 2, 4), [3]);
    assert_eq!(ahead(3, 2, 6), [3, 4]);
}
