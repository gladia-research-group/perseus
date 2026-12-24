//! `bind::term_order`: a streamed-weight sum reads first the terms the previous sum read last (latest first), then
//! its other terms in their recorded order; a permutation of the terms.
#![cfg(feature = "gpu")]
use pc_program::bind::term_order;

#[test]
fn shared_terms_latest_first_then_the_rest() {
    // previous read order 1 2 3 4; this sum's terms 5 1 3 6 4: 4 (prev's last), 3, 1, then 5 and 6 as recorded
    let terms = [5, 1, 3, 6, 4];
    let o = term_order(&[1, 2, 3, 4], &terms);
    assert_eq!(o.iter().map(|&i| terms[i]).collect::<Vec<_>>(), vec![4, 3, 1, 5, 6]);
    // nothing shared (or no previous sum): the recorded order
    assert_eq!(term_order(&[], &terms), vec![0, 1, 2, 3, 4]);
    assert_eq!(term_order(&[7, 8], &terms), vec![0, 1, 2, 3, 4]);
    // the same terms: the previous order reversed
    assert_eq!(term_order(&[3, 1, 2], &[1, 2, 3]), vec![1, 0, 2]);
}
