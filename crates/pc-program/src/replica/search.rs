//! The placement policies: the greedy over components (`place`), owner-computes (`owner_place`), and the search over
//! every device (`search`: components, strands and their halves refined in turn, fixed-seed restarts, a walk).
use super::cache;
use super::held::NO_HOME;
use super::sim::{simulate, Groups};
use super::{ctown, input_split, local_first, tie_alt, tie_alt_all, tie_load, MAX_DEVS, MIN_GAIN_MS};
use crate::bind::{Bound, StepOp, UnitKind, NONE};
use crate::schedule::rw;
use pc_gpu::DevWord;

/// Components tried per block (the largest first), and the smallest worth a try (ms).
const MAX_TRIES: usize = 160;
const MIN_COMP_MS: f64 = 2.0;

/// The weakly connected components of the movable groups (each with its cost, ms, at least `min_ms`), the order they
/// are tried in.
fn components<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool], min_ms: f64) -> Vec<(f64, Vec<usize>)> {
    let Groups { gs, grw, gc, gown, ns, .. } = *g;
    let mut par: Vec<usize> = (0..gs.len()).collect();
    // a refresh (single or pair: PC_REPLICA_BTS) is a candidate of its own, never a link between components (the
    // element-wise work on both sides of it would glue into one)
    let boot: Vec<bool> = gs.iter().map(|&(lo, _)| matches!(b.steps[lo].op, StepOp::Bootstrap { .. })).collect();
    let mut writer: Vec<Option<usize>> = vec![None; ns];
    for (k, &(lo, _)) in gs.iter().enumerate() {
        if b.cuts(lo) {
            writer.iter_mut().for_each(|w| *w = None);
        }
        let (reads, writes) = &grw[k];
        if mv[k] && !boot[k] {
            for &s in reads {
                if let Some(p) = writer[s as usize].filter(|&p| mv[p] && !boot[p]) {
                    let (a, c) = (root(&mut par, k), root(&mut par, p));
                    par[a] = c;
                }
            }
        }
        for &s in writes {
            writer[s as usize] = Some(k);
        }
    }
    let mut comps: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    for k in 0..gs.len() {
        if mv[k] {
            let r = root(&mut par, k);
            comps.entry(r).or_default().push(k);
        }
    }
    let mut cl: Vec<(f64, Vec<usize>)> = comps.into_values().map(|ks| (ks.iter().map(|&k| gc[k]).sum(), ks)).filter(|(c, _)| *c >= min_ms).collect();
    if local_first() {
        // PC_REPLICA_LOCAL=1: among components of the same cost (to 0.1 ms: the per-head / per-chain copies of one
        // computation), those whose inputs the replica already holds (owned outputs, or nothing read from outside)
        // first: the greedy then fills the remote device with work that needs no copy before work that does
        let mut writer: Vec<Option<usize>> = vec![None; ns];
        let mut ext_copy: Vec<u32> = vec![0; gs.len()];
        let mut comp_of: Vec<usize> = vec![usize::MAX; gs.len()];
        for (c, (_, ks)) in cl.iter().enumerate() {
            for &k in ks {
                comp_of[k] = c;
            }
        }
        for (k, &(lo, _)) in gs.iter().enumerate() {
            if b.cuts(lo) {
                writer.iter_mut().for_each(|w| *w = None);
            }
            for &s in &grw[k].0 {
                let w = writer[s as usize];
                let outside = w.is_none_or(|p| comp_of[p] != comp_of[k] || comp_of[k] == usize::MAX);
                let both = w.is_some_and(|p| gown[p].iter().any(|o| o.0 == s));
                if outside && !both {
                    ext_copy[k] += 1;
                }
            }
            for &s in &grw[k].1 {
                writer[s as usize] = Some(k);
            }
        }
        let key = |c: &(f64, Vec<usize>)| -> (i64, u32) { ((c.0 * 10.0).round() as i64, c.1.iter().map(|&k| ext_copy[k]).sum()) };
        cl.sort_by(|a, b| {
            let (ka, kb) = (key(a), key(b));
            kb.0.cmp(&ka.0).then(ka.1.cmp(&kb.1))
        });
    } else {
        cl.sort_by(|a, b| b.0.total_cmp(&a.0));
    }
    cl
}

/// Group placement without the search (`search_on`): whole components of movable groups, the largest first, each moved to
/// helper 1 when the simulated block finishes `MIN_GAIN_MS` earlier.
pub(super) fn place<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool], owner: Option<&[u8]>) -> (Vec<u8>, f64, f64) {
    let mut cl = components(b, g, mv, MIN_COMP_MS);
    cl.truncate(MAX_TRIES);
    let mut on = vec![0u8; g.gs.len()];
    let base = simulate(g, &on);
    let mut best = base;
    let mut kept = vec![false; cl.len()];
    for (c, (_, ks)) in cl.iter().enumerate() {
        for &k in ks {
            on[k] = 1;
        }
        let v = simulate(g, &on);
        if v + MIN_GAIN_MS <= best {
            best = v;
            kept[c] = true;
        } else {
            for &k in ks {
                on[k] = 0;
            }
        }
    }
    // PC_REPLICA_PLACE=split: a component that stays whole here is split by the owner-computes placement (each part
    // where its inputs live: a norm's blocks on their devices, its statistic summed across), kept when faster
    if let Some(ow) = owner {
        for (c, (_, ks)) in cl.iter().enumerate() {
            if kept[c] || !ks.iter().any(|&k| ow[k] == 1) {
                continue;
            }
            for &k in ks {
                on[k] = ow[k];
            }
            let v = simulate(g, &on);
            if v + MIN_GAIN_MS <= best {
                best = v;
            } else {
                for &k in ks {
                    on[k] = 0;
                }
            }
        }
    }
    (on, base, best)
}

/// Search rounds, candidates tried per round (components; strands; their halves), the smallest worth a try and the least gain kept
/// (ms) of `search`.
const SEARCH_ROUNDS: usize = 4;
const SEARCH_PASSES: usize = 3;
const SEARCH_TRIES: [usize; 3] = [400, 800, 2000];
const SEARCH_HALF_MS: f64 = 0.25;
const HALVES: usize = 6;
const SEARCH_COMP_MS: f64 = 0.05;
const SEARCH_GAIN_MS: f64 = 0.02;

/// The strands of the movable groups: connected groups with the same refreshes before them and the same after them (a
/// component reaches through every sum of a block; a strand is one chain of work between two refreshes), and each
/// movable refresh with the strands only it reads or only it feeds. Each with its cost (ms), the largest first.
fn strands<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool], min_ms: f64) -> Vec<(f64, Vec<usize>)> {
    use std::collections::{BTreeMap, HashMap};
    let Groups { gs, grw, gc, share, gdyn, ns, .. } = *g;
    let n = gs.len();
    let re: Vec<bool> = gs.iter().zip(share).map(|(&(lo, _), s)| !s.is_empty() || matches!(b.steps[lo].op, StepOp::Bootstrap { .. })).collect();
    let mut pred: Vec<Vec<usize>> = vec![vec![]; n];
    let mut succ: Vec<Vec<usize>> = vec![vec![]; n];
    let mut writer: Vec<usize> = vec![usize::MAX; ns];
    for (k, (reads, writes)) in grw.iter().enumerate() {
        for &s in reads {
            let p = writer[s as usize];
            if p != usize::MAX && !pred[k].contains(&p) {
                pred[k].push(p);
                succ[p].push(k);
            }
        }
        writes.iter().for_each(|&s| writer[s as usize] = k);
    }
    // the nearest refreshes before / after each group, as interned sorted lists
    fn near(order: &mut dyn Iterator<Item = usize>, from: &[Vec<usize>], re: &[bool]) -> (Vec<u32>, Vec<Vec<u32>>) {
        let mut id: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut sets: Vec<Vec<u32>> = vec![];
        let mut of: Vec<u32> = vec![0; from.len()];
        for k in order {
            let mut v: Vec<u32> = vec![];
            for &p in &from[k] {
                if re[p] {
                    v.push(p as u32);
                } else {
                    v.extend(&sets[of[p] as usize]);
                }
            }
            v.sort_unstable();
            v.dedup();
            of[k] = *id.entry(v).or_insert_with_key(|v| {
                sets.push(v.clone());
                sets.len() as u32 - 1
            });
        }
        (of, sets)
    }
    let (up, ups) = near(&mut (0..n), &pred, &re);
    let (dn, dns) = near(&mut (0..n).rev(), &succ, &re);
    let mut region = 0u32;
    let reg: Vec<u32> = gdyn
        .iter()
        .map(|&d| {
            region += d as u32;
            region
        })
        .collect();
    let mut par: Vec<usize> = (0..n).collect();
    for k in (0..n).filter(|&k| mv[k] && !re[k]) {
        for &p in &pred[k] {
            if mv[p] && !re[p] && (reg[p], up[p], dn[p]) == (reg[k], up[k], dn[k]) {
                let (a, c) = (root(&mut par, k), root(&mut par, p));
                par[a] = c;
            }
        }
    }
    let mut by: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for k in (0..n).filter(|&k| mv[k]) {
        by.entry(root(&mut par, k)).or_default().push(k);
    }
    let mut with: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for ks in by.values().filter(|ks| !re[ks[0]]) {
        for v in [&dns[dn[ks[0]] as usize], &ups[up[ks[0]] as usize]] {
            if let [r] = v[..] {
                if mv[r as usize] {
                    with.entry(r as usize).or_insert_with(|| vec![r as usize]).extend(ks);
                }
            }
        }
    }
    let with = with.into_values().map(|mut ks| {
        ks.sort_unstable();
        ks.dedup();
        ks
    });
    let ms = |ks: &[usize]| ks.iter().map(|&k| gc[k]).sum::<f64>();
    let mut cl: Vec<(f64, Vec<usize>)> = by.into_values().chain(with).map(|ks| (ms(&ks), ks)).filter(|(c, _)| *c >= min_ms).collect();
    cl.sort_by(|a, b| b.0.total_cmp(&a.0));
    cl
}

/// The halves, quarters, .. (`HALVES` deep) of the candidates of at least 2 `SEARCH_HALF_MS`, in program order (a linear's output sums: some
/// of its giant steps here, some there), the largest first.
fn halves(cl: &[(f64, Vec<usize>)], gc: &[f64]) -> Vec<(f64, Vec<usize>)> {
    fn rec(ks: &[usize], gc: &[f64], depth: usize, out: &mut Vec<(f64, Vec<usize>)>) {
        if depth == 0 || ks.len() < 2 {
            return;
        }
        for p in [&ks[..ks.len() / 2], &ks[ks.len() / 2..]] {
            out.push((p.iter().map(|&k| gc[k]).sum(), p.to_vec()));
            rec(p, gc, depth - 1, out);
        }
    }
    let mut out = vec![];
    cl.iter().filter(|(c, _)| *c >= 2.0 * SEARCH_HALF_MS).for_each(|(_, ks)| rec(ks, gc, HALVES, &mut out));
    out.retain(|c| c.0 >= SEARCH_HALF_MS);
    out.sort_by(|a, b| b.0.total_cmp(&a.0));
    out
}

/// The walk's moves per walker and round, walkers, and rounds.
const WALK_MOVES: usize = 2000;
const WALKERS: u64 = 16;
const WALK_ROUNDS: u64 = 8;

/// A fixed xorshift stream (the same plan every run) for round `round`'s walker or restart `seed`: each call a number
/// below `n` (0 for n = 0).
fn rng(round: u64, seed: u64) -> impl FnMut(usize) -> usize {
    let mut x = (round + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (seed + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
    move |n| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as usize % n.max(1)
    }
}

/// The root of `x` in union-find forest `p` (paths halved on the way).
fn root(p: &mut [usize], mut x: usize) -> usize {
    while p[x] != x {
        p[x] = p[p[x]];
        x = p[x];
    }
    x
}

/// Local search from placement `on` (its simulated time `cur`): a costly group and up to forty groups around it in the
/// block's graph moved to one device, kept when the block gets no longer. Rounds of walkers from the best so far, the
/// seeds fixed: the same plan every run.
fn walk(g: &Groups<'_>, mv: &[bool], on: Vec<u8>, cur: f64) -> (f64, Vec<u8>) {
    use rayon::prelude::*;
    let mut near: Vec<Vec<u32>> = vec![vec![]; on.len()];
    let mut writer = vec![usize::MAX; g.ns];
    for (k, (r, w)) in g.grw.iter().enumerate() {
        for p in r.iter().map(|&s| writer[s as usize]).filter(|&p| p != usize::MAX) {
            if !near[k].contains(&(p as u32)) {
                near[k].push(p as u32);
                near[p].push(k as u32);
            }
        }
        w.iter().for_each(|&s| writer[s as usize] = k);
    }
    let free = |k: usize| mv[k] && g.home.get(k).is_none_or(|&h| h == NO_HOME);
    let costly: Vec<usize> = (0..on.len()).filter(|&k| free(k) && g.gc[k] > 0.15).collect();
    let mut best = (cur, on);
    if costly.is_empty() {
        return best;
    }
    for round in 0..WALK_ROUNDS {
        let found = (0..WALKERS)
            .into_par_iter()
            .map(|seed| {
                let mut rnd = rng(round, seed);
                let (mut v, mut on) = best.clone();
                let (mut set, mut edge): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
                for _ in 0..WALK_MOVES {
                    let d = rnd(g.devs) as u8;
                    let size = [1, 1, 2, 4, 8, 16, 40][rnd(7)];
                    // a costly group and up to `size` groups around it
                    set.clear();
                    set.push(costly[rnd(costly.len())]);
                    edge.clear();
                    edge.extend(set.last());
                    while set.len() < size && !edge.is_empty() {
                        let e = edge.swap_remove(rnd(edge.len()));
                        for &q in &near[e] {
                            let q = q as usize;
                            if set.len() < size && free(q) && !set.contains(&q) {
                                set.push(q);
                                edge.push(q);
                            }
                        }
                    }
                    let old: Vec<u8> = set.iter().map(|&k| on[k]).collect();
                    if old.iter().all(|&o| o == d) {
                        continue;
                    }
                    set.iter().for_each(|&k| on[k] = d);
                    let w = simulate(g, &on);
                    if w <= v + 1e-9 {
                        v = w;
                    } else {
                        set.iter().zip(&old).rev().for_each(|(&k, &o)| on[k] = o);
                    }
                }
                (v, on)
            })
            .collect::<Vec<_>>();
        let Some(b) = found.into_iter().min_by(|a, b| a.0.total_cmp(&b.0)) else { break };
        let gain = best.0 - b.0;
        best = b;
        if gain < SEARCH_GAIN_MS {
            break;
        }
    }
    best
}

/// Each of `cl`'s sets of groups moved as a whole between `devs` (or to its `owner` placement) while the simulated block
/// finishes earlier.
fn refine_on(g: &Groups<'_>, devs: &[u8], owner: Option<&[u8]>, on: &mut [u8], cur: &mut f64, cl: &[(f64, Vec<usize>)]) {
    for _ in 0..SEARCH_ROUNDS {
        let mut moved = false;
        for (_, ks) in cl {
            let old: Vec<u8> = ks.iter().map(|&k| on[k]).collect();
            let own = owner.filter(|_| ks.len() > 1).map(|w| ks.iter().map(|&k| w[k]).collect::<Vec<u8>>());
            let mut pick: Option<(f64, Vec<u8>)> = None;
            for o in devs.iter().map(|&d| vec![d; ks.len()]).chain(own) {
                if o == old {
                    continue;
                }
                ks.iter().zip(&o).for_each(|(&k, &d)| on[k] = d);
                let v = simulate(g, on);
                if v + SEARCH_GAIN_MS <= pick.as_ref().map_or(*cur, |p| p.0) {
                    pick = Some((v, o));
                }
            }
            let keep = pick.as_ref().map_or(&old, |p| &p.1);
            ks.iter().zip(keep).for_each(|(&k, &d)| on[k] = d);
            if let Some((v, _)) = pick {
                *cur = v;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
}

/// Group placement on any number of devices: from each of `starts` (placements), the components and then the strands
/// in turn, each moved whole to the device, or split as `owner` has it, where the simulated block finishes first; the
/// best result of all starts. Returns the placement, the simulated block with nothing moved, and with the placement.
pub(super) fn search<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool], owner: &[u8], starts: &[Vec<u8>]) -> (Vec<u8>, f64, f64) {
    use rayon::prelude::*;
    let st = strands(b, g, mv, SEARCH_COMP_MS);
    let hv = halves(&st, g.gc);
    let mut lists = [components(b, g, mv, SEARCH_COMP_MS), st, hv];
    lists.iter_mut().zip(SEARCH_TRIES).for_each(|(l, n)| l.truncate(n));
    // seconds a block, and the same every time: what it found is kept on disk, under a digest of all it read
    let kept = cache::file(g, mv, owner, starts, &lists);
    if let Some(x) = kept.as_deref().and_then(|f| cache::load(f, g)) {
        return x;
    }
    let none = vec![0u8; g.gs.len()];
    let base = simulate(g, &none);
    let every: Vec<u8> = (0..g.devs as u8).collect();
    let refine = |on: &mut Vec<u8>, cur: &mut f64, cl: &[(f64, Vec<usize>)], split: bool| refine_on(g, &every, split.then_some(owner), on, cur, cl);
    // each start with the components first, and with the strands alone (a component moved early may close better splits)
    let runs: Vec<(&Vec<u8>, bool)> = starts.iter().flat_map(|s| [(s, true), (s, false)]).filter(|r| r.1 || !lists[1].is_empty()).collect();
    let log = std::env::var("PC_REPLICA_LOG").is_ok_and(|v| v.trim() == "2");
    let t0 = std::time::Instant::now();
    let mut found: Vec<(f64, Vec<u8>)> = runs
        .par_iter()
        .map(|&(start, comps)| {
            let mut on = start.clone();
            let mut cur = simulate(g, &on);
            if comps {
                refine(&mut on, &mut cur, &lists[0], true);
            }
            for _ in 0..SEARCH_PASSES {
                let before = cur;
                refine(&mut on, &mut cur, &lists[1], false);
                refine(&mut on, &mut cur, &lists[2], false);
                if cur + SEARCH_GAIN_MS > before {
                    break;
                }
            }
            (cur, on)
        })
        .collect();
    // restarts: the best so far with a few candidates thrown onto other devices, refined again (fixed seeds: the same
    // plan every run), until a round finds nothing better
    let first = found.iter().map(|f| f.0).fold(f64::INFINITY, f64::min);
    let all: Vec<&(f64, Vec<usize>)> = lists[1].iter().chain(&lists[2]).collect();
    let rounds = std::env::var("PC_REPLICA_ROUNDS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(KICK_ROUNDS);
    for round in 0..if all.is_empty() { 0 } else { rounds } {
        let Some((cur, from)) = found.iter().min_by(|a, b| a.0.total_cmp(&b.0)).cloned() else { break };
        let kicked: Vec<(f64, Vec<u8>)> = (0..KICKS)
            .into_par_iter()
            .map(|seed| {
                let mut rnd = rng(round as u64, seed as u64);
                let mut on = from.clone();
                for _ in 0..2 + seed % 7 {
                    let d = rnd(g.devs) as u8;
                    all[rnd(all.len())].1.iter().for_each(|&k| on[k] = d);
                }
                let mut v = simulate(g, &on);
                refine(&mut on, &mut v, &lists[1], false);
                refine(&mut on, &mut v, &lists[2], false);
                (v, on)
            })
            .collect();
        let best = kicked.into_iter().min_by(|a, b| a.0.total_cmp(&b.0));
        let better = best.as_ref().is_some_and(|b| b.0 + SEARCH_GAIN_MS <= cur);
        found.extend(best.filter(|_| better));
        if !better {
            break;
        }
    }
    let walked = found.iter().map(|f| f.0).fold(f64::INFINITY, f64::min);
    if let Some((v, on)) = found.iter().min_by(|a, b| a.0.total_cmp(&b.0)).cloned() {
        if rounds > 0 {
            found.push(walk(g, mv, on, v));
        }
    }
    if log {
        eprintln!("[replica] {}: starts {:.1?}", b.label, starts.iter().map(|s| simulate(g, s)).collect::<Vec<_>>());
        eprintln!("[replica] {}: walk {walked:.1} -> {:.1} ms", b.label, found.last().map_or(0.0, |f| f.0));
        let (c, m): (Vec<usize>, Vec<f64>) = lists.iter().map(|l| (l.len(), l.first().map_or(0.0, |x| x.0))).unzip();
        let (nm, tot): (usize, f64) = mv.iter().zip(g.gc).filter(|(m, _)| **m).fold((0, 0.0), |a, (_, c)| (a.0 + 1, a.1 + c));
        eprintln!("[replica] {}: search over {nm} movable groups ({tot:.1} ms of {base:.1}), candidates {c:?} (largest {m:.1?} ms), best start {first:.1}, results {:.1?}, {:.2} s", b.label, found.iter().map(|f| f.0).collect::<Vec<_>>(), t0.elapsed().as_secs_f64());
    }
    let best = found.into_iter().fold((none, base, base), |(on, base, best), (v, o)| if v < best { (o, base, v) } else { (on, base, best) });
    if let Some(f) = kept {
        cache::store(&f, &best);
    }
    best
}

/// Restarts per round, and rounds of them (PC_REPLICA_ROUNDS; 0: no walk either, 1 % off on the Llama prefill in a
/// tenth of the time).
const KICKS: usize = 48;
const KICK_ROUNDS: usize = 12;

/// PC_REPLICA_CTOWN's broadcast: an input read by at least this many groups counts as shared by both devices.
const CTOWN_BCAST: u32 = 4;

/// Owner-computes placement: in program order, each movable group on the device where its inputs live (a slot's
/// home: where its version was written; an owned output's, the remote device), each input weighted by 1 / its
/// version's readers (a broadcast value counts little against a block's own); ties stay here. Lane-0 groups (finishes,
/// split refresh batches, unmovable steps) run here, their owned outputs homed there.
pub(super) fn owner_place<W: DevWord>(b: &Bound<'_, W>, g: &Groups<'_>, mv: &[bool]) -> Vec<u8> {
    let Groups { gs, grw, gc, gown, ns, devs, .. } = *g;
    // readers per slot version (a version = the group that wrote it, or the block's input: usize::MAX)
    let mut writer: Vec<usize> = vec![usize::MAX; ns];
    let mut readers: std::collections::HashMap<(u32, usize), u32> = std::collections::HashMap::new();
    let mut ver: Vec<Vec<usize>> = Vec::with_capacity(gs.len());
    for (k, (reads, writes)) in grw.iter().enumerate() {
        let v: Vec<usize> = reads.iter().map(|&s| writer[s as usize]).collect();
        for (&s, &w) in reads.iter().zip(&v) {
            *readers.entry((s, w)).or_insert(0) += 1;
        }
        ver.push(v);
        for &s in writes {
            writer[s as usize] = k;
        }
    }
    // ciphertext ownership (PC_REPLICA_CTOWN=1, default off): the two members of a refresh pair are two
    // ciphertexts of one activation (a CNN layer packed in two ciphertexts). The second member's output is homed on the
    // remote device (the plan copies it there, 14 MiB at the landing), so that ciphertext's activation follows it; a
    // group whose every input is broadcast (read by >= CTOWN_BCAST groups: a convolution's rotation grid) goes with the
    // pair member it feeds, when it feeds members of one device only (its chains of plaintext products and their
    // rotation accumulation). Same ops, same order: word-exact.
    let ctown = ctown();
    let member1: Vec<Vec<u32>> = gs
        .iter()
        .map(|&(lo, _)| match b.unit_of.get(lo).filter(|&&u| u != NONE).map(|&u| &b.units[u as usize]) {
            Some(u) if ctown && matches!(u.kind, UnitKind::Pair { .. }) && u.lo as usize == lo && u.hi - u.lo == 2 => rw(b, &b.steps[lo + 1]).1,
            _ => vec![],
        })
        .collect();
    // sink[k]: bit d set when group k feeds (before any refresh) a pair member that runs on device d (member c on c);
    // a single refresh, a finish or the block's end feed device 0
    let mut sink: Vec<u8> = vec![0; gs.len()];
    if ctown {
        let mut cons: Vec<Vec<(usize, u32)>> = vec![vec![]; gs.len()];
        let mut wr: Vec<usize> = vec![usize::MAX; ns];
        for (k, (reads, writes)) in grw.iter().enumerate() {
            for &s in reads {
                if let Some(p) = Some(wr[s as usize]).filter(|&p| p != usize::MAX) {
                    cons[p].push((k, s));
                }
            }
            for &s in writes {
                wr[s as usize] = k;
            }
        }
        for k in (0..gs.len()).rev() {
            let mut m = 0u8;
            for &(c, s) in &cons[k] {
                let lo = gs[c].0;
                m |= if !member1[c].is_empty() {
                    // which member of the pair reads slot s
                    if rw(b, &b.steps[lo + 1]).0.contains(&s) { 2 } else { 1 }
                } else if matches!(b.steps[lo].op, StepOp::Bootstrap { .. } | StepOp::Finish { .. }) {
                    1
                } else {
                    sink[c]
                };
            }
            sink[k] = if cons[k].is_empty() { 1 } else { m };
        }
    }
    let mut home: Vec<u8> = vec![0; ns];
    // PC_REPLICA_INPUT_SPLIT=1 (default off until an A/B wins): the block's inputs (slots read before any write, in
    // first-read order) homed half here, half there: a norm on the block's inputs is split like the one on the
    // residual adds (each device normalizes its half, the statistic summed across), the placement copying the second
    // half over where it pays
    if input_split() {
        let mut seen: Vec<bool> = vec![false; ns];
        let mut ins: Vec<u32> = vec![];
        for (reads, writes) in grw {
            for &s in reads {
                if !seen[s as usize] {
                    seen[s as usize] = true;
                    ins.push(s);
                }
            }
            for &s in writes {
                seen[s as usize] = true;
            }
        }
        let n = ins.len();
        for &s in &ins[n - n / 2..] {
            home[s as usize] = 1;
        }
    }
    let mut on = vec![0u8; gs.len()];
    // PC_REPLICA_TIE=load: the owner-computes work placed per device since the region's start (a tie goes to the
    // lighter device)
    let tie_load = tie_load();
    let tie_alt = tie_alt();
    let mut toggle = 0u8;
    // group k: one add of two product-sum chains' outputs (PF_SINC_BI_SPLIT's halves)
    let chain_of = |g: usize| gs.get(g).and_then(|&(lo, _)| b.unit_of.get(lo).filter(|&&u| u != NONE)).is_some_and(|&u| matches!(b.units[u as usize].kind, UnitKind::MultPtAddChain { .. }));
    let halves_sum = |k: usize| {
        let (lo, hi) = gs[k];
        hi - lo == 1 && matches!(b.steps[lo].op, StepOp::Add) && ver[k].len() == 2 && ver[k].iter().all(|&w| w != usize::MAX && chain_of(w))
    };
    let mut load = [0.0f64; MAX_DEVS];
    for (k, &(lo, _)) in gs.iter().enumerate() {
        let (reads, writes) = &grw[k];
        if b.cuts(lo) {
            load = [0.0; MAX_DEVS];
        }
        let d = if mv[k] && !b.cuts(lo) && gown[k].is_empty() {
            let mut score = [0.0f64; MAX_DEVS];
            let mut bcast = !reads.is_empty();
            for (&s, &w) in reads.iter().zip(&ver[k]) {
                let r = readers.get(&(s, w)).copied().unwrap_or(1).max(1);
                bcast &= r >= CTOWN_BCAST;
                score[home[s as usize] as usize] += 1.0 / r as f64;
            }
            if devs > 2 {
                // a tie (inputs in equal parts from several devices): the lightest of them so far
                let m = score.iter().fold(0.0f64, |a, &x| a.max(x));
                (0..devs).filter(|&d| score[d] + 1e-9 * m >= m && (m > 0.0 || d == 0)).min_by(|&a, &c| load[a].total_cmp(&load[c])).unwrap_or(0) as u8
            } else if score[1] > score[0] {
                1
            } else if tie_load && score[0] > 0.0 && score[1] > 0.0 && (score[1] - score[0]).abs() <= 1e-9 * score[0] {
                // inputs from both devices in equal parts: the lighter device so far
                (load[1] < load[0]) as u8
            } else if tie_alt && score[0] > 0.0 && score[1] > 0.0 && (score[1] - score[0]).abs() <= 1e-9 * score[0] && (tie_alt_all() || halves_sum(k)) {
                // the sum of two masked half sums, one from each device (a split stage's outputs): the devices in turn
                toggle ^= 1;
                1 - toggle
            } else {
                (ctown && bcast && sink[k] == 2 && !matches!(b.steps[lo].op, StepOp::Bootstrap { .. })) as u8
            }
        } else {
            0
        };
        if mv[k] {
            load[d as usize] += gc[k];
        }
        on[k] = d;
        for &s in writes {
            home[s as usize] = match gown[k].iter().find(|o| o.0 == s) {
                Some(&(_, od)) => od,
                None if member1[k].contains(&s) => 1,
                None => d,
            };
        }
    }
    on
}
