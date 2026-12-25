//! `PC_DENSE_BATCH=2`: dense refresh batches launch in pairs, every member once and in order (its own process: the switch
//! is read once).
use pc_program::program::{batch_chunks, batch_chunks_of, dense_batch, dense_cap, dense_cf, plain_dense, GRID_INPUTS};
use pc_shadow::Route;

#[test]
fn pairs() {
    std::env::set_var("PC_DENSE_BATCH", "2");
    std::env::set_var("PC_DENSE_CF", "1");
    std::env::remove_var("PC_REMOTE_DEVICE");
    assert_eq!((dense_batch(), dense_cap(), dense_cf()), (Some(2), 2, true));
    for cap in 1..=GRID_INPUTS {
        for n in 0..=16 {
            let c = batch_chunks_of(n, true, cap);
            assert_eq!(c.iter().flat_map(|&(a, b)| a..b).collect::<Vec<_>>(), (0..n).collect::<Vec<_>>());
            assert!(c.len() == n.div_ceil(cap) && c.iter().all(|&(a, b)| (1..=cap).contains(&(b - a))));
        }
    }
    assert_eq!(batch_chunks_of(7, true, 2), vec![(0, 1), (1, 3), (3, 5), (5, 7)]);
    assert_eq!(batch_chunks(8, true), vec![(0, 4), (4, 8)]);
    let d = Route::dense();
    assert!(plain_dense(&d) && !plain_dense(&Route { stc_first: true, ..d }) && !plain_dense(&Route { slots: 256, sparse_b: true, ..d }));
}
