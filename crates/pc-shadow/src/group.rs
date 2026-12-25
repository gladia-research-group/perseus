//! How many ciphertexts a launch of grouped rescales takes (`PC_RS_GROUP`, `PC_MSUM_GROUP`): by its rows, not their number alone.

/// How many ciphertexts one launch of grouped rescales takes: up to `k`, while their kept rows (both parts) are at most `rows`.
#[derive(Clone, Copy, Debug)]
pub struct GroupBy {
    pub k: usize,
    pub rows: usize,
}
impl GroupBy {
    /// Up to `k`, whatever their rows.
    pub fn count(k: usize) -> Self {
        GroupBy { k, rows: usize::MAX }
    }
    /// Ciphertexts of `rows` kept rows each in one launch (at least 1).
    pub fn of(&self, rows: usize) -> usize {
        self.k.min(self.rows / rows.max(1)).max(1)
    }
}

/// The most kept rows of a grouped launch that gains on the RTX PRO 6000 (job 6898: 3 x 42 = 126 rows x1.35, 2 x 66 = 132 and
/// 4 x 42 = 168 no better than fewer at a time, 2 x 90 = 180 slower than one by one).
pub const GROUP_ROWS: usize = 128;
fn group_rows(var: &str) -> usize {
    std::env::var(var).ok().and_then(|v| v.trim().parse().ok()).filter(|&r| r > 0).unwrap_or(GROUP_ROWS)
}
/// `PC_RS_GROUP`'s launches hold at most `PC_RS_ROWS` kept rows (default `GROUP_ROWS`; each card has its own best).
pub fn rs_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| group_rows("PC_RS_ROWS"))
}
/// The same for the rescales of `PC_MSUM_GROUP`: `PC_MSUM_ROWS`. Sums whose operands do not fit two a launch run pair by pair.
pub fn msum_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| group_rows("PC_MSUM_ROWS"))
}
