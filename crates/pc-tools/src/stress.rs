//! The stress mode of `pc-bench ops` and `pc-bench grid`: an operation run hundreds of times, every output compared on the
//! device with a reference whose hash a run with plain settings gave.
use pc_cuda::{Compute, Stream};
use pc_gpu::ops::{DiffCount, DiffRows};
use std::collections::HashMap;

type Res<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Outputs compared between two reads of the counters.
pub const SLOTS: usize = 64;

/// `--ref FILE`: the hashes of a run with plain settings, lines `ref <key> <hash>`.
pub fn read_ref(path: &str) -> Res<HashMap<String, u64>> {
    let mut m = HashMap::new();
    for l in std::fs::read_to_string(path)?.lines() {
        if let [Some("ref"), Some(k), Some(h)] = { let mut w = l.split_whitespace(); [w.next(), w.next(), w.next()] } {
            m.insert(k.to_string(), u64::from_str_radix(h, 16)?);
        }
    }
    if m.is_empty() {
        return Err(format!("{path}: no reference hashes").into());
    }
    Ok(m)
}

/// Wrong outputs of one operation at one level.
#[derive(Default)]
pub struct Tally {
    pub runs: usize,
    pub wrong: usize,
    /// Of those, the ones issued on an idle card, and the ones whose second comparison, issued right after the first, differs from it.
    pub idle: usize,
    pub moved: usize,
    shown: usize,
}
impl Tally {
    /// The counters of runs `runs ..` (two slots per run; even runs started on an idle card).
    pub fn take(&mut self, what: &str, d: &DiffCount<'_>, s: &Stream<Compute>, top: usize, n: usize) -> Res<()> {
        for (i, two) in d.read(s, top)?.chunks(2).take(n).enumerate() {
            let r = self.runs + i;
            if two[0].is_empty() && two[1].is_empty() {
                continue;
            }
            self.wrong += 1;
            self.idle += (r % 2 == 0) as usize;
            self.moved += (two[0] != two[1]) as usize;
            if self.shown < 6 {
                self.shown += 1;
                println!("[stress]   {what} run {r}{}: {}", if two[0] != two[1] { " (changed until the second look)" } else { "" }, show(&two[0]));
            }
        }
        self.runs += n;
        Ok(())
    }
}
fn show(d: &DiffRows) -> String {
    let words: u64 = d.iter().map(|r| r.2 as u64).sum();
    let mut s = format!("{words} words in {} rows:", d.len());
    for r in d.iter().take(8) {
        s += &format!(" c{} row {} {} words in slots {}..{};", r.0, r.1, r.2, r.3, r.4);
    }
    s
}
