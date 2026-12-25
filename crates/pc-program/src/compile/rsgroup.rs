//! PC_RS_GROUP: independent rescales in one launch sequence. A rescale the ops pay as a prelude on an operand (alone, or
//! behind the scalar that brings a value to another's scale) becomes an op of its own (`Kind::Rescale`, `Kind::LevelTo`, `Kind::LevelLike`: the
//! same recipe, `check::rule`), waits from its input's producer to its reader, and joins the others of its level and scalar that
//! wait at the same time; siblings further on come forward with the element-wise ops and products they need. Refreshes,
//! rotations and streamed-weight sums keep their order. A rescale that finds no partner goes back to its reader. The values are
//! the same, only order and slots change; the replay runs a batch as one unit (`UnitKind::Rescales`).
use super::check::rule;
use crate::program::{Kind, Op, Origin, Program, Var, VarId};
use pc_shadow::group::GroupBy;
use pc_shadow::meta::top_limb;
use pc_shadow::{ChainShape, CtMeta, Operand, Prelude, Shadow};
use std::collections::{BTreeSet, HashMap};

/// Rescales a batch holds at most: `PC_RS_GROUP=<k>` (default 0 = off; the kernels take 4 at a time), fewer where their rows
/// pass `PC_RS_ROWS` (`pc_shadow::group::rs_rows`); a rescale of which two do not fit stays with its reader.
pub fn size() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("PC_RS_GROUP").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// How far ahead siblings are looked for, and the ops one may bring forward.
const WINDOW: usize = 128;
const OPS: usize = 48;
/// Rescales the ops brought forward wait for look for siblings too, this many levels down.
const DEPTH: usize = 3;

struct Item {
    /// The rescale as an op; its output var is made when it joins a batch (a native op has it already).
    op: Op,
    out: CtMeta,
    /// The op it was taken from: (index, operand), or None when it is op `at` itself.
    reader: Option<(usize, usize)>,
    at: usize,
    key: usize,
    ready: bool,
    issued: bool,
    /// Inputs still to be made.
    wait: usize,
    /// In a batch still looking for siblings.
    held: bool,
}

struct Pass<'p> {
    p: &'p mut Program,
    sh: &'p Shadow,
    /// By key: how many a batch holds.
    cap: Vec<usize>,
    ops: Vec<Option<Op>>,
    preds: Vec<Vec<usize>>,
    /// Ops a sibling may bring forward.
    moves: Vec<bool>,
    native: HashMap<usize, usize>,
    needs: Vec<Vec<usize>>,
    items: Vec<Item>,
    by_src: HashMap<VarId, Vec<usize>>,
    by_key: Vec<Vec<usize>>,
    pool: Vec<Vec<usize>>,
    done: Vec<bool>,
    /// Ops that make a rescale's operand.
    closes: Vec<bool>,
    out: Vec<Op>,
    joined: usize,
    batches: usize,
    depth: usize,
}

fn of(x: &Prelude) -> Operand {
    match *x {
        Prelude::Rescale(o) | Prelude::DropTo(o, _) | Prelude::ScalarAdjust(o, _) => o,
    }
}

fn on_a(x: &Prelude) -> Prelude {
    match *x {
        Prelude::Rescale(_) => Prelude::Rescale(Operand::A),
        Prelude::DropTo(_, l) => Prelude::DropTo(Operand::A, l),
        Prelude::ScalarAdjust(_, c) => Prelude::ScalarAdjust(Operand::A, c),
    }
}

fn same(a: &CtMeta, b: &CtMeta) -> bool {
    a.level == b.level && a.deg == b.deg && a.nf.to_bits() == b.nf.to_bits()
}

/// What the kernels share across a batch: the input's level and degree, the preludes up to the rescale.
fn key_of(m: &CtMeta, pre: &[Prelude], like: bool) -> String {
    let n = pre.iter().position(|x| matches!(x, Prelude::Rescale(_))).map_or(pre.len(), |i| i + 1);
    format!("{} {} {:?} {}", m.level, m.deg, &pre[..n], like)
}

/// The recipe of `op` with operand `k`'s preludes done by the rescale before it (`meta`), when it is the op's own minus those.
fn without(p: &Program, sh: &Shadow, op: &Op, k: usize, meta: &CtMeta) -> Option<Vec<Prelude>> {
    let ins: Vec<CtMeta> = op.ins.iter().enumerate().map(|(j, &v)| if j == k { *meta } else { p.vars[v as usize].meta }).collect();
    let (pre, outs) = rule(sh, &op.kind, &ins, &p.pt_refs, &p.bts_sites).ok()?;
    let who = if k == 0 { Operand::A } else { Operand::B };
    // a drop left on the operand after a bare rescale stays the op's
    let rest: Vec<Prelude> = op.pre.iter().copied().filter(|x| of(x) != who).collect();
    let mine: Vec<Prelude> = pre.iter().copied().filter(|x| of(x) == who).collect();
    let others: Vec<Prelude> = pre.iter().copied().filter(|x| of(x) != who).collect();
    let ok = outs.len() == 1 && op.outs.len() == 1 && same(&outs[0], &p.vars[op.outs[0] as usize].meta) && others == rest && mine.iter().all(|x| matches!(x, Prelude::DropTo(..)));
    ok.then_some(pre)
}

/// The rescale of operand `k` of `op` as an op, its output's metadata, None when its preludes are not one such op's.
fn taken(p: &Program, sh: &Shadow, op: &Op, k: usize, root: impl Fn(VarId) -> (VarId, u32)) -> Option<(Op, CtMeta)> {
    use Kind::*;
    if op.outs.len() != 1 || op.ins.len() == 2 && op.ins[0] == op.ins[1] || !matches!(op.kind, Add | Sub | AddPt(_) | MultPt(_) | AddConst(_) | MultConst(_) | Mult | Square | MultRescale { .. } | Negate | MultI) {
        return None;
    }
    let who = if k == 0 { Operand::A } else { Operand::B };
    let mine: Vec<Prelude> = op.pre.iter().filter(|x| of(x) == who).map(on_a).collect();
    if mine.iter().filter(|x| matches!(x, Prelude::Rescale(_))).count() != 1 {
        return None;
    }
    let m = p.vars[op.ins[k] as usize].meta;
    let mut level = m.level;
    for x in &mine {
        match *x {
            Prelude::DropTo(_, l) => level = l,
            Prelude::Rescale(_) => level += sh.unit(),
            Prelude::ScalarAdjust(..) => {}
        }
    }
    let bare = matches!(mine[0], Prelude::Rescale(_));
    // two pending products: the scalar takes both scales
    let like = matches!(op.kind, Add | Sub) && m.deg == 2 && matches!(mine[..], [Prelude::ScalarAdjust(..), Prelude::Rescale(_)]);
    let (kind, ins) = if like { {
        let (v, n) = root(op.ins[1 - k]);
        (Kind::LevelLike(n), vec![op.ins[k], v])
    } } else { (if bare { Kind::Rescale } else { Kind::LevelTo(level) }, vec![op.ins[k]]) };
    let ms: Vec<CtMeta> = ins.iter().map(|&v| p.vars[v as usize].meta).collect();
    let (pre, outs) = rule(sh, &kind, &ms, &p.pt_refs, &p.bts_sites).ok()?;
    if if bare { pre[..] != mine[..1] } else { pre != mine } {
        return None;
    }
    without(p, sh, op, k, &outs[0])?;
    Some((Op { kind, ins, outs: vec![], pre, origin: Origin::Realize(format!("{}~rg", p.vars[op.ins[k] as usize].name)), inplace: false }, outs[0]))
}

impl Pass<'_> {
    /// Issue op `i` with the waiting rescales it reads.
    fn emit(&mut self, i: usize) {
        if self.done[i] {
            return;
        }
        if let Some(&x) = self.native.get(&i) {
            self.settle(x, self.depth < DEPTH);
            return;
        }
        for x in self.needs[i].clone() {
            self.settle(x, self.depth < DEPTH);
        }
        self.done[i] = true;
        let Some(op) = self.ops[i].take() else { return };
        let outs = op.all_outs();
        self.out.push(op);
        self.made(&outs);
    }

    /// The rescales of these new values start to wait; a full batch goes.
    fn made(&mut self, outs: &[VarId]) {
        for v in outs {
            for x in self.by_src.get(v).cloned().unwrap_or_default() {
                self.items[x].wait -= 1;
                if self.items[x].wait > 0 {
                    continue;
                }
                let k = self.items[x].key;
                self.items[x].ready = true;
                self.pool[k].push(x);
                if self.pool[k].len() >= self.cap[k] {
                    let g = std::mem::take(&mut self.pool[k]);
                    self.issue(g);
                }
            }
        }
    }

    /// Rescale `x` is needed now: its batch goes, with siblings from further on when `pull`.
    fn settle(&mut self, x: usize, pull: bool) {
        if self.items[x].issued {
            return;
        }
        let key = self.items[x].key;
        let mut g = std::mem::take(&mut self.pool[key]);
        for &y in &g {
            self.items[y].held = true;
        }
        if pull {
            self.depth += 1;
            let at = self.items[x].at;
            for y in self.by_key[key].clone() {
                if g.len() >= self.cap[key] {
                    break;
                }
                let it = &self.items[y];
                if it.ready || it.issued || it.at < at || it.at > at + WINDOW {
                    continue;
                }
                let Some(anc) = self.ancestors(y) else { continue };
                for a in anc {
                    self.emit(a);
                }
                while g.len() < self.cap[key] && !self.pool[key].is_empty() {
                    let y = self.pool[key].remove(0);
                    self.items[y].held = true;
                    g.push(y);
                }
            }
            self.depth -= 1;
        }
        self.issue(g);
    }

    /// The unissued ops before rescale `y`, in order; None when one of them may not move, reads a rescale of a batch in the
    /// making, or they are too many.
    fn ancestors(&self, y: usize) -> Option<BTreeSet<usize>> {
        let mut anc = BTreeSet::new();
        let start = self.items[y].reader.map_or(self.items[y].at, |r| r.0);
        let src = &self.items[y].op.ins;
        // its operands' producers: predecessors of the op the rescale was taken from
        let mut stack: Vec<usize> = self.preds[start].iter().copied().filter(|&a| !self.done[a] && src.iter().any(|&v| self.makes(a, v))).collect();
        while let Some(a) = stack.pop() {
            if self.done[a] || anc.contains(&a) {
                continue;
            }
            if let Some(&x) = self.native.get(&a) {
                if self.items[x].held {
                    return None;
                }
                if self.items[x].issued {
                    continue;
                }
            } else if !self.moves[a] || self.needs[a].iter().any(|&x| self.items[x].held && !self.items[x].issued) {
                return None;
            }
            if anc.len() >= OPS {
                return None;
            }
            anc.insert(a);
            stack.extend(self.preds[a].iter().copied());
        }
        Some(anc)
    }

    fn makes(&self, a: usize, v: VarId) -> bool {
        match self.native.get(&a) {
            Some(&x) => self.items[x].op.outs.contains(&v),
            None => self.ops[a].as_ref().is_some_and(|o| o.all_outs().contains(&v)),
        }
    }

    fn issue(&mut self, g: Vec<usize>) {
        let alone = g.len() == 1;
        let mut m = Vec::with_capacity(g.len());
        for &x in &g {
            self.items[x].issued = true;
            let mut op = self.items[x].op.clone();
            if let Some((r, k)) = self.items[x].reader {
                if alone {
                    continue;
                }
                let meta = self.items[x].out;
                let Some(ro) = self.ops[r].clone() else { continue };
                // (the other operand may have been taken too: checked again on what the reader reads now)
                let Some(pre) = without(self.p, self.sh, &ro, k, &meta) else { continue };
                let w = self.p.vars.len() as VarId;
                let name = format!("{}~rg{w}", self.p.vars[op.ins[0] as usize].name);
                self.p.vars.push(Var { name, meta, slot: None });
                op.outs = vec![w];
                if let Some(ro) = self.ops[r].as_mut() {
                    ro.ins[k] = w;
                    ro.pre = pre;
                }
            } else {
                self.done[self.items[x].at] = true;
            }
            m.push(op);
        }
        let outs: Vec<VarId> = m.iter().flat_map(|o| o.outs.iter().copied()).collect();
        if m.len() > 1 {
            self.joined += m.len();
            self.batches += 1;
            let origin = m[0].origin.clone();
            self.out.push(Op { kind: Kind::Batched(m), ins: vec![], outs: vec![], pre: vec![], origin, inplace: false });
        } else {
            self.out.append(&mut m);
        }
        self.made(&outs);
    }
}

/// How many rescales of an operand at level `level` with these preludes one launch takes. (`chain`: the real one, the
/// shadow's may be its virtual grid, with more limbs.)
fn cap_of(chain: ChainShape, mut level: u32, pre: &[Prelude], by: GroupBy) -> usize {
    for x in pre {
        match *x {
            Prelude::DropTo(_, l) => level = l,
            Prelude::Rescale(_) => break,
            Prelude::ScalarAdjust(..) => {}
        }
    }
    top_limb(chain, level + chain.unit).map_or(1, |t| by.of(2 * (t as usize + 1)))
}

/// Batches of rescales in `p`, as many each as `by` says for their rows; returns (rescales in batches, batches).
pub fn group(p: &mut Program, sh: &Shadow, chain: ChainShape, by: GroupBy) -> (usize, usize) {
    use Kind::*;
    let n = p.ops.len();
    let mut acc = vec![false; n];
    for ((a, b), ..) in p.rot_acc_chains() {
        acc[a..b].fill(true);
    }
    // a product stays next to the add that reads it
    for i in p.mult_pt_adds() {
        acc[i..i + 2].fill(true);
    }
    let ew = |o: &Op| matches!(o.kind, Add | Sub | AddConst(_) | MultConst(_) | Negate);
    let moves: Vec<bool> = p.ops.iter().zip(&acc).map(|(o, a)| !a && o.members().iter().all(|m| matches!(m.kind, Add | Sub | AddConst(_) | MultConst(_) | Negate | MultI | Mult | Square | MultRescale { .. } | Rescale | LevelTo(_) | LevelLike(_) | DropTo(_)))).collect();
    let mut prod: HashMap<VarId, usize> = HashMap::new();
    for (i, op) in p.ops.iter().enumerate() {
        for v in op.all_outs() {
            prod.insert(v, i);
        }
    }
    let preds: Vec<Vec<usize>> = p.ops.iter().map(|o| o.all_ins().iter().filter_map(|v| prod.get(v).copied()).collect::<BTreeSet<_>>().into_iter().collect()).collect();
    // runs the replay fuses: what they wait for goes before them, not between their ops
    let mut run_end = vec![0usize; n];
    for i in (0..n).rev() {
        let on = |j: usize| acc[j] || ew(&p.ops[j]);
        run_end[i] = if i + 1 < n && on(i) && on(i + 1) { run_end[i + 1] } else { i + 1 };
    }
    let mut items: Vec<Item> = vec![];
    let mut native = HashMap::new();
    let mut needs = vec![vec![]; n];
    let mut keys: HashMap<String, usize> = HashMap::new();
    let mut cap: Vec<usize> = vec![];
    let mut intern = |s: String| {
        let n = keys.len();
        *keys.entry(s).or_insert(n)
    };
    for (i, op) in p.ops.iter().enumerate() {
        if matches!(op.kind, Batched(_)) {
            continue;
        }
        let produced = |v: VarId| prod.contains_key(&v);
        if matches!(op.kind, Rescale | LevelTo(_)) && op.outs.len() == 1 && produced(op.ins[0]) && op.pre.iter().filter(|x| matches!(x, Prelude::Rescale(_))).count() == 1 {
            let m = p.vars[op.ins[0] as usize].meta;
            let c = cap_of(chain, m.level, &op.pre, by);
            if c < 2 {
                continue;
            }
            native.insert(i, items.len());
            let key = intern(key_of(&m, &op.pre, false));
            cap.resize(cap.len().max(key + 1), c);
            items.push(Item { op: op.clone(), out: p.vars[op.outs[0] as usize].meta, reader: None, at: i, key, ready: false, issued: false, wait: 0, held: false });
            continue;
        }
        for k in 0..op.ins.len().min(2) {
            if !produced(op.ins[k]) {
                continue;
            }
            // where a value made in the reader's fused run gets its scale from: a `LevelLike` that read the value itself
            // would have it written. (value outside the run, scalar products since)
            let root = |mut v: VarId| {
                let mut n = 0;
                while let Some(&j) = prod.get(&v).filter(|&&j| j < i && i < run_end[j] && ew(&p.ops[j])) {
                    let o = &p.ops[j];
                    n += matches!(o.kind, MultConst(_) | Negate) as u32;
                    // (of a sum: the operand it leaves as it is)
                    v = o.ins[(o.ins.len() > 1 && o.pre.iter().any(|x| of(x) == Operand::A)) as usize];
                }
                (v, n)
            };
            let Some((o, out)) = taken(p, sh, op, k, root) else { continue };
            let m = p.vars[op.ins[k] as usize].meta;
            let c = cap_of(chain, m.level, &o.pre, by);
            if c < 2 {
                continue;
            }
            needs[i].push(items.len());
            let key = intern(key_of(&m, &o.pre, matches!(o.kind, LevelLike(_))));
            cap.resize(cap.len().max(key + 1), c);
            items.push(Item { op: o, out, reader: Some((i, k)), at: i, key, ready: false, issued: false, wait: 0, held: false });
        }
    }
    for i in 0..n {
        for &a in &preds[i] {
            if let Some(&x) = native.get(&a) {
                needs[i].push(x);
            }
        }
    }
    let (mut by_src, mut by_key): (HashMap<VarId, Vec<usize>>, _) = (HashMap::new(), vec![vec![]; keys.len()]);
    for (x, it) in items.iter_mut().enumerate() {
        for &v in it.op.ins.iter().filter(|v| prod.contains_key(v)) {
            by_src.entry(v).or_default().push(x);
            it.wait += 1;
        }
        by_key[it.key].push(x);
    }
    let ops: Vec<Option<Op>> = std::mem::take(&mut p.ops).into_iter().map(Some).collect();
    let npool = by_key.len();
    let closes = ops.iter().map(|o: &Option<Op>| o.as_ref().is_some_and(|o| o.all_outs().iter().any(|v| by_src.contains_key(v)))).collect();
    let mut s = Pass { p, sh, cap, ops, preds, moves, native, needs, items, by_src, by_key, pool: vec![vec![]; npool], done: vec![false; n], closes, out: Vec::with_capacity(n), joined: 0, batches: 0, depth: 0 };
    for i in 0..n {
        if s.done[i] || s.native.contains_key(&i) {
            continue;
        }
        // the start of a run, or of the rest of one behind the value a rescale waits for (a fused group ends there)
        if i == 0 || run_end[i - 1] == i || s.closes[i - 1] {
            for j in i..run_end[i] {
                for x in s.needs[j].clone() {
                    if s.items[x].ready {
                        s.settle(x, true);
                    }
                }
            }
        }
        for x in s.needs[i].clone() {
            // (a native whose own input waits: the input's batch first)
            s.wait_in(x);
            s.settle(x, true);
        }
        s.emit(i);
    }
    for x in 0..s.items.len() {
        s.wait_in(x);
        s.settle(x, false);
    }
    let (out, r) = (std::mem::take(&mut s.out), (s.joined, s.batches));
    p.ops = out;
    r
}

impl Pass<'_> {
    /// A rescale of a value another waiting rescale makes: that one first.
    fn wait_in(&mut self, x: usize) {
        if self.items[x].ready || self.items[x].issued {
            return;
        }
        for v in self.items[x].op.ins.clone() {
            if let Some(y) = self.native.values().copied().find(|&y| y != x && self.items[y].op.outs.contains(&v)) {
                self.wait_in(y);
                self.settle(y, false);
            }
        }
    }
}
