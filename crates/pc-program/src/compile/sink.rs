//! Linear maps on fewer limbs (PC_SINK, off with 0). A plan's refresh takes an input down to its route's entry level,
//! and a linear map whose result goes only to refreshes often runs levels above it: its rotations and weight sums then
//! work on limbs nobody reads. This pass, after the lowering, finds every such map (the rotations of one value, the
//! products with plaintexts, their sums, up to the refreshes) and the levels its input can be dropped by with every
//! refresh on its planned route and landing; `apply_plan::lower` then runs again with the input at that level, on the
//! level's own scale (`Shadow::level_to`). A part of the products with more levels to spare than the rest drops its
//! rotated inputs further without a rescale; they keep their scale, which its refresh reads, so no constant may join.
use super::apply_plan::Lowered;
use crate::program::{Kind, Origin, VarId};
use pc_shadow::{CtMeta, Shadow};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Products with plaintexts one value feeds before it counts as a linear map's input (a mask or an affine step is not).
const MIN_TERMS: usize = 8;

#[derive(Default, Debug)]
pub struct Sinks {
    /// graph node -> the level its inputs are dropped to, and whether to that level's own scale
    pub drops: HashMap<u32, (u32, bool)>,
    /// graph names inside the maps: their plan pins move down with them
    pub moved: HashSet<String>,
}

fn rotation(k: &Kind) -> bool {
    matches!(k, Kind::Rotate(_) | Kind::RotateSum(_))
}

/// Ops a dropped input passes through without a second look at its scale.
fn linear(k: &Kind) -> bool {
    rotation(k)
        || matches!(k, Kind::MultPt(_) | Kind::AddPt(_) | Kind::Add | Kind::Sub | Kind::AddConst(_) | Kind::MultConst(_) | Kind::Negate | Kind::MultI | Kind::Conjugate | Kind::Rescale)
}

fn root(p: &mut [usize], mut i: usize) -> usize {
    while p[i] != i {
        p[i] = p[p[i]];
        i = p[i];
    }
    i
}

/// The level a value is dropped from: its own, the pending rescale paid.
fn paid(m: &CtMeta, unit: u32) -> u32 {
    if m.deg == 2 { m.level + unit } else { m.level }
}

pub fn find(lw: &Lowered, sh: &Shadow, keep: &[VarId], stc_entry: Option<u32>) -> Sinks {
    let unit = sh.unit();
    let nv = lw.vars.len();
    let name = |v: VarId| lw.vars[v as usize].name.clone();
    let mut producer: Vec<Option<usize>> = vec![None; nv];
    let mut readers: Vec<Vec<usize>> = vec![vec![]; nv];
    for (i, op) in lw.ops.iter().enumerate() {
        for &o in &op.outs {
            producer[o as usize] = Some(i);
        }
        for &v in &op.ins {
            readers[v as usize].push(i);
        }
    }
    let live: HashSet<VarId> = keep.iter().copied().collect();
    // the maps: per product with a plaintext, the value its rotations start from, and those rotations
    let mut maps: BTreeMap<VarId, (Vec<usize>, HashSet<usize>)> = BTreeMap::new();
    for (i, op) in lw.ops.iter().enumerate() {
        if !matches!(op.kind, Kind::MultPt(_)) {
            continue;
        }
        let (mut x, mut via) = (op.ins[0], vec![]);
        while let Some(p) = producer[x as usize].filter(|&p| rotation(&lw.ops[p].kind)) {
            via.push(p);
            x = lw.ops[p].ins[0];
        }
        let m = maps.entry(x).or_default();
        m.0.push(i);
        m.1.extend(via);
    }
    // PC_SINK_ONLY=<text> (diagnostic): only the maps whose input's name contains it
    let only = std::env::var("PC_SINK_ONLY").ok();
    maps.retain(|&x, (t, _)| t.len() >= MIN_TERMS && only.as_ref().is_none_or(|o| name(x).contains(o.as_str())));
    // a map's outputs may have different room (one half feeds a refresh, the other a product): the products joined by
    // the ops below them drop together
    let n = lw.ops.len();
    let mut group: Vec<usize> = (0..n).collect();
    let mut of_var: HashMap<VarId, usize> = HashMap::new();
    let mut members: Vec<usize> = vec![];
    let seeds: HashMap<usize, VarId> = maps.iter().flat_map(|(x, (t, _))| t.iter().map(move |&i| (i, *x))).collect();
    let mut room: HashMap<usize, u32> = HashMap::new(); // by op read: levels left before that refresh
    let mut stop: Vec<(usize, String)> = vec![];
    for (i, op) in lw.ops.iter().enumerate() {
        if seeds.contains_key(&i) {
            of_var.insert(op.outs[0], i);
            members.push(i);
            continue;
        }
        let inside: Vec<usize> = op.ins.iter().filter_map(|v| of_var.get(v).copied()).collect();
        let Some(&g) = inside.first() else { continue };
        for &h in &inside[1..] {
            let (a, b) = (root(&mut group, g), root(&mut group, h));
            group[a] = b;
        }
        if let Kind::Bootstrap(s) = &op.kind {
            let site = &lw.sites[*s as usize];
            let m = lw.vars[op.ins[0] as usize].meta;
            let lands = |m: &CtMeta| sh.bootstrap(m, &site.route).ok().map(|r| (r.out.level, r.out.deg));
            let base = lands(&m);
            let top = sh.cfg.bts.input_room.unwrap_or(sh.cfg.chain.n_q.saturating_sub(2 * unit));
            let top = if site.route.stc_first { stc_entry.map_or(top, |e| top.min(e)) } else { top };
            let mut d = 0;
            while m.effective_level(unit) + d + unit <= top && base.is_some() && lands(&CtMeta { level: m.level + d + unit, ..m }) == base {
                d += unit;
            }
            room.entry(g).and_modify(|r| *r = d.min(*r)).or_insert(d);
        } else if !linear(&op.kind) || inside.len() != op.ins.len() {
            stop.push((g, format!("{} -> {}", op.kind.name(), op.outs.first().map(|&o| name(o)).unwrap_or_default())));
        } else {
            group[i] = g;
            of_var.insert(op.outs[0], g);
            members.push(i);
        }
    }
    for (&v, &g) in &of_var {
        if readers[v as usize].is_empty() || live.contains(&v) {
            stop.push((g, format!("{} leaves the block", name(v))));
        }
    }
    // per joined group: the levels to spare (none when something reads it before a refresh, or two maps at different
    // levels meet in it)
    let mut spare: HashMap<usize, u32> = HashMap::new();
    for (g, d) in room {
        let r = root(&mut group, g);
        spare.entry(r).and_modify(|x| *x = d.min(*x)).or_insert(d);
    }
    let mut why: HashMap<usize, String> = HashMap::new();
    // a constant or plaintext added below a part's own drop would stand on another scale
    let constant: HashSet<usize> = members.iter().filter(|&&i| matches!(lw.ops[i].kind, Kind::AddConst(_) | Kind::AddPt(_))).map(|&i| root(&mut group, i)).collect();
    for (g, w) in stop {
        why.entry(root(&mut group, g)).or_insert(w);
    }
    let from = |x: VarId| paid(&lw.vars[x as usize].meta, unit);
    let mut level: HashMap<usize, u32> = HashMap::new();
    for (&i, &x) in &seeds {
        if *level.entry(root(&mut group, i)).or_insert(from(x)) != from(x) {
            why.entry(root(&mut group, i)).or_insert("two input levels".into());
        }
    }
    for g in why.keys() {
        spare.insert(*g, 0);
    }
    // per map its parts (group, products); the rotations serve every part, so they drop by the least, unless something
    // else reads them; a part's further drop costs a copy per rotation it reads, so a small part stays with them
    let mut parts: BTreeMap<VarId, BTreeMap<usize, usize>> = BTreeMap::new();
    for (&i, &x) in &seeds {
        *parts.entry(x).or_default().entry(root(&mut group, i)).or_default() += 1;
    }
    let shared = |via: &HashSet<usize>| via.iter().flat_map(|&p| &lw.ops[p].outs).all(|o| !live.contains(o) && readers[*o as usize].iter().all(|r| via.contains(r) || seeds.contains_key(r)));
    let mut all: BTreeMap<VarId, u32> = BTreeMap::new();
    loop {
        let mut same = true;
        for (&x, (_, via)) in &maps {
            let least = if shared(via) { parts[&x].keys().map(|g| spare.get(g).copied().unwrap_or(0)).min().unwrap_or(0) } else { 0 };
            all.insert(x, least);
            for (&g, &k) in &parts[&x] {
                if (least >= unit || k < 4 * via.len() || constant.contains(&g)) && spare.get(&g).is_some_and(|&d| d > least) {
                    spare.insert(g, least);
                    same = false;
                }
            }
        }
        if same {
            break;
        }
    }
    let log = std::env::var_os("PC_SINK_LOG").is_some();
    let node = |i: usize| if let Origin::Node(k) = lw.ops[i].origin { Some(k) } else { None };
    let of = |g: usize| spare.get(&g).copied().unwrap_or(0);
    let mut out = Sinks::default();
    for (&x, (terms, via)) in &maps {
        let (l, least) = (from(x), all[&x]);
        if log {
            let p: Vec<String> = parts[&x].iter().map(|(&g, k)| format!("{k} products {}{}", of(g), why.get(&g).map(|w| format!(" ({w})")).unwrap_or_default())).collect();
            eprintln!("[sink] {} level {l}, levels dropped: {} rotations {least}; {}", name(x), via.len(), p.join("; "));
        }
        if least >= unit {
            for &p in via {
                out.moved.extend(lw.ops[p].outs.iter().map(|&o| plain(&name(o))));
                if lw.ops[p].ins[0] == x {
                    out.drops.extend(node(p).map(|k| (k, (l + least, true))));
                }
            }
        }
        for &i in terms {
            let d = of(root(&mut group, i));
            if d >= unit {
                // a product of the input itself reads the rotations' copy; a further drop keeps the rotated value's scale
                out.drops.extend(node(i).map(|k| (k, (l + d, d == least))));
            }
        }
    }
    for i in members {
        if spare.get(&root(&mut group, i)).is_some_and(|&d| d >= unit) {
            out.moved.extend(lw.ops[i].outs.iter().map(|&o| plain(&name(o))));
        }
    }
    out
}

/// The graph names below a graph's own move onto a deeper level's scale (`level_reduce` with `own_scale`), up to the
/// first product of ciphertexts: the plan was made without the move, its pins go down with it.
pub fn below_moves(lw: &Lowered) -> HashSet<String> {
    let mut low: HashSet<VarId> = HashSet::new();
    let mut out = HashSet::new();
    for op in &lw.ops {
        let start = matches!(op.kind, Kind::LevelTo(_)) && matches!(op.origin, Origin::Node(_)) && !op.outs.iter().any(|&o| lw.vars[o as usize].name.ends_with("~snk"));
        if start || (linear(&op.kind) && op.ins.iter().any(|v| low.contains(v))) {
            low.extend(&op.outs);
            out.extend(op.outs.iter().map(|&o| lw.vars[o as usize].name.clone()));
        }
    }
    out
}

/// The graph name of a lowered var.
fn plain(name: &str) -> String {
    name.split('~').next().unwrap_or_default().to_string()
}

/// The second lowering stands only if every refresh kept its route and landing and the check found nothing new.
pub fn same_refreshes(a: &Lowered, b: &Lowered) -> bool {
    b.check.errors.len() <= a.check.errors.len()
        && a.sites.len() == b.sites.len()
        && a.sites.iter().zip(&b.sites).all(|(x, y)| x.var == y.var && x.kind == y.kind && x.route == y.route && x.landing == y.landing)
}
