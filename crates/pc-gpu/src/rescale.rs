//! Rescaling (seam `Rescaler`): drop the top `level_unit` primes of a batch of ciphertexts and divide by their
//! product, in the NTT domain, with the centered lift of FIDESlib `Ciphertext::rescale`.
//!
//! Two implementations, bit-identical to each other and to FIDESlib (`pc-check leaf --ops rescale` runs both):
//! * `CompositeOnePass`: INTT the dropped tops, the combined correction of every target row (`rescale_coef`), its
//!   NTT, `x_i = alpha_i x_i + tmp_i`; at 2 primes one `rescale_fwd` pipeline generates the correction inside the NTT's
//!   column pass (never stored) and combines in its epilogue. Optional scalar fold: a `ScalarAdjust` row vector `c`
//!   rides the rescale (`ca`, `cb` scale the tops, `alpha_i c_i` the targets); exact, so it equals scale-then-rescale.
//! * `Sequential`: OpenFHE order, one prime at a time (`d` passes of the same kernels with `ndrop = 1`).
//!
//! Level drops (`drop_to_level`) move no data: rows above the live top are dead in the full-row layout, so a drop
//! is a metadata change and exact by construction.
use crate::context::{Context, DevStrategy, DevWord};
use crate::error::{shape, Result};
use crate::mem::MemPlan;
use crate::ntt::{self, Dir, RowList};
use crate::poly::{CtBuf, Layout};
use pc_core::modmul::{mulmod, shoup};
use pc_cuda::{launch_result, Arena, Compute, ConstBuf, Lane, Stream};
use pc_kernels::{NTT_EOUTS, EwArgs, PolyRef, RescaleArgs, RescaleCombineArgs, RescaleCombineToArgs, RescaleNttArgs, RowSet};
use std::ffi::c_void;

/// Which rescale algorithm (a config choice; both produce identical words).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RescaleKind {
    CompositeOnePass,
    Sequential,
}

/// Per-top constant table `[top][prime id]` with Shoup companions.
struct TopTable<'a, W: DevWord> {
    v: ConstBuf<'a, W>,
    s: ConstBuf<'a, W>,
    rows: usize,
}

impl<'a, W: DevWord> TopTable<'a, W> {
    fn new<S: Lane>(arena: &'a Arena, what: &'static str, s: &Stream<S>, primes: &[u64], vals: &[Vec<u64>]) -> Result<Self> {
        let rows = primes.len();
        let (mut v, mut sh) = (Vec::with_capacity(vals.len() * rows), Vec::with_capacity(vals.len() * rows));
        for t in vals {
            for (i, &p) in primes.iter().enumerate() {
                let c = shoup(W::from_u64(t.get(i).copied().unwrap_or(0) % p), W::from_u64(p));
                v.push(c.w);
                sh.push(c.w_prime);
            }
        }
        Ok(TopTable { v: ConstBuf::new(arena, what, s, &v)?, s: ConstBuf::new(arena, what, s, &sh)?, rows })
    }
    fn at(&self, top: usize) -> Result<(*const c_void, *const c_void)> {
        Ok((self.v.dptr_at(top * self.rows)? as *const c_void, self.s.dptr_at(top * self.rows)? as *const c_void))
    }
}

/// Host copy of a composite drop's scalars (the fold multiplies `alpha` on the host).
#[derive(Clone, Debug)]
struct DropConsts {
    /// `alpha_i` by prime id, rows `0..top - 1`.
    alpha: Vec<u64>,
    qinv_ab: u64,
    c_ab: u64,
}

struct CompTables<'a, W: DevWord> {
    a: TopTable<'a, W>,
    b: TopTable<'a, W>,
    alpha: TopTable<'a, W>,
    qam: ConstBuf<'a, W>,
    qbm: ConstBuf<'a, W>,
}

/// Rescale tables and workspace, built at setup (`Rescaler::bytes` sizes the `MemPlan` section "rescale").
pub struct Rescaler<'a, W: DevWord> {
    pub kind: RescaleKind,
    lay: Layout,
    d: usize,
    k_max: usize,
    comp: Option<CompTables<'a, W>>,
    s_a: TopTable<'a, W>,
    s_alpha: TopTable<'a, W>,
    s_qam: ConstBuf<'a, W>,
    /// INTT row lists of the dropped tops for the first k ciphertexts: `intt2[top][k-1]` (rows top-1, top) and
    /// `intt1[top][k-1]` (row top).
    intt2: Vec<Vec<RowList<'a>>>,
    intt1: Vec<Vec<RowList<'a>>>,
    /// NTT row lists of the correction rows `0..=t` of the first k ciphertexts of `tmp`, both parts in one list
    /// (one launch instead of the context tables' one per part when k < k_max): `fwd_tmp[t][k-1]`.
    fwd_tmp: Vec<Vec<RowList<'a>>>,
    host: Vec<Option<DropConsts>>,
    /// `k_max` ciphertexts of the context layout: the correction rows (coefficient form, then NTT'd).
    tmp: CtBuf<'a, Compute, W>,
}

fn rowlists_for<'a, S: Lane>(arena: &'a Arena, s: &Stream<S>, lay: &Layout, k_max: usize, rows: &[usize]) -> Result<Vec<RowList<'a>>> {
    (1..=k_max)
        .map(|k| {
            let mut e = Vec::with_capacity(k * 2 * rows.len());
            for c in 0..k {
                for part in 0..2 {
                    for &r in rows {
                        e.push((((c * 2 + part) * lay.rows() + r) as u32, r as i32));
                    }
                }
            }
            RowList::new(arena, s, &e)
        })
        .collect()
}

impl<'a, W: DevWord> Rescaler<'a, W> {
    /// Device bytes of the tables, row lists and workspace (the `MemPlan` section "rescale").
    pub fn bytes(plan: &MemPlan) -> usize {
        let lay = plan.lay;
        let (nq, np, k) = (lay.nq, lay.rows(), plan.cfg.k_max);
        let w = |n: usize| Arena::bytes_for::<W>(n);
        // 5 top tables (value + Shoup) and 3 plain [top][prime] tables
        let tables = 5 * 2 * w(nq * np) + 3 * w(nq * np);
        let mut lists = 0;
        for top in 0..nq {
            for kk in 1..=k {
                for rows in [if top >= 1 { 2usize } else { 1 }, 1, top + 1] {
                    lists += Arena::bytes_for::<u32>(kk * 2 * rows) + Arena::bytes_for::<i32>(kk * 2 * rows);
                }
            }
        }
        tables + lists + w(CtBuf::<Compute, W>::words(&lay, k))
    }

    pub fn new<S: Lane, M: DevStrategy<W>>(arena: &'a Arena, s: &Stream<S>, ctx: &Context<'_, W, M>, kind: RescaleKind) -> Result<Self> {
        let lay = ctx.lay;
        let (nq, k_max) = (lay.nq, ctx.k_max);
        let d = ctx.chain.level_unit;
        let st = &ctx.scale;
        let primes = ctx.chain.primes();
        let np = primes.len();
        let q = &ctx.chain.q;
        if d > 2 && kind == RescaleKind::CompositeOnePass {
            return Err(shape("rescale.kind", format!("CompositeOnePass drops at most 2 primes, the chain's level unit is {d}")));
        }
        let cv = |v: &[u64]| v.iter().map(|&x| W::from_u64(x)).collect::<Vec<W>>();
        // single-prime drop from top t: x_i' = qinv_t(i) x_i + qlql_t(i) lift(x_t)
        let (mut a1, mut al1, mut qam1) = (vec![vec![0u64; np]; nq], vec![vec![0u64; np]; nq], vec![0u64; nq * np]);
        for t in 0..nq {
            for i in 0..t {
                a1[t][i] = st.qlql[t][i];
                al1[t][i] = st.q_inv[t][i];
            }
            for (i, &p) in primes.iter().enumerate() {
                qam1[t * np + i] = q[t] % p;
            }
        }
        let s_a = TopTable::new(arena, "rescale.s_a", s, &primes, &a1)?;
        let s_alpha = TopTable::new(arena, "rescale.s_alpha", s, &primes, &al1)?;
        let s_qam = ConstBuf::new(arena, "rescale.s_qam", s, &cv(&qam1))?;

        // composite drop of a = t, b = t - 1 (args.cuh RescaleArgs)
        let mut host = vec![None; nq];
        let comp = if d == 2 {
            let (mut av, mut bv, mut alv) = (vec![vec![0u64; np]; nq], vec![vec![0u64; np]; nq], vec![vec![0u64; np]; nq]);
            let (mut qam, mut qbm) = (vec![0u64; nq * np], vec![0u64; nq * np]);
            for t in 2..nq {
                let (ta, tb) = (t, t - 1);
                for i in 0..tb {
                    let qi = q[i];
                    av[t][i] = mulmod(st.q_inv[tb][i], st.qlql[ta][i], qi);
                    bv[t][i] = st.qlql[tb][i];
                    alv[t][i] = mulmod(st.q_inv[tb][i], st.q_inv[ta][i], qi);
                }
                for (i, &p) in primes.iter().enumerate() {
                    qam[t * np + i] = q[ta] % p;
                    qbm[t * np + i] = q[tb] % p;
                }
                host[t] = Some(DropConsts { alpha: alv[t][..tb].to_vec(), qinv_ab: st.q_inv[ta][tb], c_ab: st.qlql[ta][tb] });
            }
            Some(CompTables {
                a: TopTable::new(arena, "rescale.a", s, &primes, &av)?,
                b: TopTable::new(arena, "rescale.b", s, &primes, &bv)?,
                alpha: TopTable::new(arena, "rescale.alpha", s, &primes, &alv)?,
                qam: ConstBuf::new(arena, "rescale.qam", s, &cv(&qam))?,
                qbm: ConstBuf::new(arena, "rescale.qbm", s, &cv(&qbm))?,
            })
        } else {
            None
        };
        let mut intt2 = Vec::with_capacity(nq);
        let mut intt1 = Vec::with_capacity(nq);
        for t in 0..nq {
            let two: Vec<usize> = if t >= 1 { vec![t - 1, t] } else { vec![t] };
            intt2.push(rowlists_for(arena, s, &lay, k_max, &two)?);
            intt1.push(rowlists_for(arena, s, &lay, k_max, &[t])?);
        }
        let fwd_tmp = (0..nq).map(|t| rowlists_for(arena, s, &lay, k_max, &(0..=t).collect::<Vec<_>>())).collect::<Result<Vec<_>>>()?;
        let tmp = CtBuf::new(arena, "rescale.tmp", lay, k_max)?;
        s.sync()?;
        Ok(Rescaler { kind, lay, d, k_max, comp, s_a, s_alpha, s_qam, intt2, intt1, fwd_tmp, host, tmp })
    }

    /// Whether `rescale` accepts a scalar fold (composite one-pass on a 2-prime level unit).
    pub fn can_fold(&self) -> bool {
        self.kind == RescaleKind::CompositeOnePass && self.d == 2
    }

    /// The fold's target scalars `alpha_i c_i` (host side, rows `0..top - 1`; the caller uploads them with Shoup
    /// companions and passes the device pointers to `rescale`).
    pub fn folded_alpha(&self, top: usize, c: &[u64], q: &[u64]) -> Result<Vec<u64>> {
        let h = self.host.get(top).and_then(|h| h.as_ref()).ok_or_else(|| shape("rescale fold", format!("no composite drop from top {top}")))?;
        Ok(h.alpha.iter().zip(c).zip(q).map(|((&a, &ci), &qi)| mulmod(a, ci % qi, qi)).collect())
    }

    /// `folded_alpha` of a one-prime drop from `top` (an alternating user region's single-prime level): `q_top^-1 c_i`
    /// on rows `0..top`.
    pub fn folded_alpha_one<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, top: usize, c: &[u64]) -> Vec<u64> {
        let q = &ctx.chain.q;
        (0..top).map(|i| mulmod(ctx.scale.q_inv[top][i], c[i] % q[i], q[i])).collect()
    }

    /// Whether `rescale_to` and a scalar fold serve a rescale from `top`: a composite drop (`can_fold`), or a one-prime
    /// drop of a chain with an alternating user region (`one_from`).
    pub fn one_pass_at<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, top: usize) -> bool {
        match ctx.chain.drop_at(top) {
            Some(2) => self.can_fold(),
            Some(1) => ctx.chain.spec.sp.is_some() && top >= 1,
            _ => false,
        }
    }

    /// Rescale the `x.k` ciphertexts of `x` (live top limb `top`) by the chain's level unit. `fold` = (`c` rows by
    /// prime id over `0..=top`, device `alpha c` values, their Shoup companions): rescale `c * x` in the same pass
    /// (composite only; the kernel scales the tops only when `c[top] != 1`, so callers fold only then).
    pub fn rescale<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        x: &mut CtBuf<'_, Compute, W>,
        top: usize,
        fold: Option<(&[u64], *const c_void, *const c_void)>,
    ) -> Result<()> {
        if x.lay != self.lay {
            return Err(shape("rescale", format!("buffer layout {:?} is not the context's {:?}", x.lay, self.lay)));
        }
        if x.k == 0 || x.k > self.k_max {
            return Err(shape("rescale", format!("{} ciphertexts, the rescaler covers 1..={} (MemCfg::k_max)", x.k, self.k_max)));
        }
        // a lean chain's single-prime level drops one prime
        let g = ctx.chain.drop_at(top).unwrap_or(self.d);
        if top < g || top >= self.lay.nq {
            return Err(shape("rescale", format!("top limb {top} has no {g} primes to drop")));
        }
        if self.kind == RescaleKind::CompositeOnePass && self.d == 2 && g == 2 {
            return self.composite_from(ctx, s, x, None, top, fold);
        }
        if g == 1 && fold.is_some() && self.one_pass_at(ctx, top) {
            return self.one_from(ctx, s, x, None, top, fold);
        }
        if fold.is_some() {
            return Err(shape("rescale fold", "the scalar fold is a composite one-pass option"));
        }
        for j in 0..g {
            self.single(ctx, s, x, top - j)?;
        }
        Ok(())
    }

    /// Drop exactly one prime (`top`) and divide by it, whatever the chain's level there: the single-prime stages of a
    /// lean chain's StC-first input walk the bottom one prime at a time.
    pub fn rescale_one<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, x: &mut CtBuf<'_, Compute, W>, top: usize) -> Result<()> {
        if x.lay != self.lay || x.k == 0 || x.k > self.k_max || top == 0 || top >= self.lay.nq {
            return Err(shape("rescale_one", format!("{} cts at top {top}", x.k)));
        }
        self.single(ctx, s, x, top)
    }

    /// Out-of-place `rescale`: `dst` (k cts) = the rescale of `src` (live top limb `top`), `src` untouched (no
    /// full copy before an operand's Rescale prelude). The two dropped tops' INTT reads them from `src` into `dst`
    /// (copied there first when `src` lacks the ciphertext layout), then `dst = alpha src + tmp`: the same words as
    /// copy + `rescale`. Composite one-pass on a 2-prime unit only (callers fall back to copy + `rescale`).
    pub fn rescale_to<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        src: PolyRef,
        dst: &mut CtBuf<'_, Compute, W>,
        top: usize,
        fold: Option<(&[u64], *const c_void, *const c_void)>,
    ) -> Result<()> {
        if ctx.chain.drop_at(top) == Some(1) && self.one_pass_at(ctx, top) {
            if dst.lay != self.lay || dst.k == 0 || dst.k > self.k_max || top >= self.lay.nq {
                return Err(shape("rescale_to", format!("{} cts at top {top}", dst.k)));
            }
            if self.ct_layout(src) {
                return self.one_from(ctx, s, dst, Some(src), top, fold);
            }
            // a source without the ciphertext layout: copied whole, then in place (copy + `rescale`)
            let rs = RowSet { nq: (top + 1) as i32, np: 0, qmax: self.lay.nq as i32, pad: 0 };
            let cp = EwArgs { out: dst.w(), a: src, b: src, rs, sc: std::ptr::null(), scs: std::ptr::null(), pr: ctx.pr(), k: dst.k as i32, nparts: 2, sub: 0, zero_p: 0 };
            // SAFETY: rows 0..=top of k cts of two buffers (the caller's src holds >= k cts at top)
            launch_result("ew_copy", unsafe { (ctx.table.ew_copy)(&cp, s.raw()) })?;
            return self.one_from(ctx, s, dst, None, top, fold);
        }
        if !self.can_fold() {
            return Err(shape("rescale_to", "out-of-place rescale is a composite one-pass option"));
        }
        if dst.lay != self.lay || dst.k == 0 || dst.k > self.k_max || top < self.d || top >= self.lay.nq || ctx.chain.drop_at(top) != Some(2) {
            return Err(shape("rescale_to", format!("{} cts at top {top} (a composite level)", dst.k)));
        }
        let k = dst.k;
        if self.ct_layout(src) {
            // the tops' INTT reads them from src (out of place), so nothing is copied
            return self.composite_from(ctx, s, dst, Some(src), top, fold);
        }
        let n = self.lay.n;
        let off = |r: PolyRef| PolyRef { base: (r.base as *mut W).wrapping_add((top - 1) * n) as *mut c_void, ..r };
        let rs = RowSet { nq: 2, np: 0, qmax: self.lay.nq as i32, pad: 0 };
        let cp = EwArgs { out: off(dst.w()), a: off(src), b: off(src), rs, sc: std::ptr::null(), scs: std::ptr::null(), pr: ctx.pr(), k: k as i32, nparts: 2, sub: 0, zero_p: 0 };
        // SAFETY: rows top-1, top of k cts of two context-layout buffers (the caller's src holds >= k cts at top)
        launch_result("ew_copy", unsafe { (ctx.table.ew_copy)(&cp, s.raw()) })?;
        self.composite_from(ctx, s, dst, Some(src), top, fold)
    }

    /// `src` has the context's ciphertext layout (it shares tmp's and x's row offsets).
    fn ct_layout(&self, src: PolyRef) -> bool {
        src.ct_stride == self.lay.ct_words() as u64 && src.part_stride == self.lay.poly_words() as u64
    }

    /// `src` = Some: x holds only the tops (rows top-1, top; read from src by the INTT when src has the ciphertext
    /// layout, else copied there); the targets come from `src`.
    fn composite_from<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        x: &mut CtBuf<'_, Compute, W>,
        src: Option<PolyRef>,
        top: usize,
        fold: Option<(&[u64], *const c_void, *const c_void)>,
    ) -> Result<()> {
        let k = x.k;
        let np = self.lay.rows();
        let ct = self.comp.as_ref().ok_or_else(|| shape("rescale", "no composite tables (level unit != 2)"))?;
        let h = self.host[top].as_ref().ok_or_else(|| shape("rescale", format!("no composite drop from top {top}")))?;
        let tops = &self.intt2[top][k - 1];
        let (a, a_s) = ct.a.at(top)?;
        let (b, b_s) = ct.b.at(top)?;
        let (ca, cb, al, als) = match fold {
            Some((c, alv, als)) => {
                let (ca, cb) = (c[top] % ctx.chain.q[top], c[top - 1] % ctx.chain.q[top - 1]);
                if ca == 1 && cb != 1 {
                    return Err(shape("rescale fold", "c[top] == 1 with c[top-1] != 1: the kernel would skip the top scaling"));
                }
                (ca, cb, alv, als)
            }
            None => {
                let (al, als) = ct.alpha.at(top)?;
                (1, 1, al, als)
            }
        };
        let args = RescaleArgs {
            x: x.w(),
            tmp: self.tmp.w(),
            a,
            b,
            a_s,
            b_s,
            qam: ct.qam.dptr_at(top * np)? as *const c_void,
            qbm: ct.qbm.dptr_at(top * np)? as *const c_void,
            pr: ctx.pr(),
            qinv_ab: h.qinv_ab,
            c_ab: h.c_ab,
            ca,
            cb,
            top: top as i32,
            nrows: (top - 1) as i32,
            k: k as i32,
            ndrop: 2,
        };
        let new_top = top - 2;
        if src.map_or(true, |v| self.ct_layout(v)) && self.one_launch(ctx, s, x, src, tops, args, &self.fwd_tmp[new_top][k - 1], al, als)? {
            return Ok(());
        }
        match src {
            Some(src) if self.ct_layout(src) => {
                let from = ntt::Src { base: src.base, soff: tops.roff.dptr(), n: 1, stride: 0 };
                ntt::transform_rows_prefix_ex(ctx, s, Dir::Inverse, &mut x.buf, tops, tops.len(), Some(from), None)?
            }
            _ => ntt::transform_rows(ctx, s, Dir::Inverse, &mut x.buf, tops)?,
        }
        match src {
            Some(src) if !self.ct_layout(src) => {
                // SAFETY: x (k cts) and tmp (k_max >= k cts) are distinct context-layout buffers, exclusively borrowed;
                // the tables are context constants of this chain
                launch_result("rescale_coef", unsafe { (ctx.table.rescale_coef)(&args, s.raw()) })?;
                ntt::transform_rows(ctx, s, Dir::Forward, &mut self.tmp.buf, &self.fwd_tmp[new_top][k - 1])?;
                let a = RescaleCombineArgs { x: src, tmp: self.tmp.r(), alpha: al, alphas: als, pr: ctx.pr(), n: (new_top + 1) as i32, k: k as i32 };
                let args = RescaleCombineToArgs { a, out: x.w() };
                // SAFETY: rows 0..=new_top of k cts in src, tmp and x (x distinct from src: the caller's out-of-place
                // destination); alpha as in `ntt_tmp_and_combine`
                launch_result("rescale_combine_to", unsafe { (ctx.table.rescale_combine_to)(&args, s.raw()) })?;
                Ok(())
            }
            _ => {
                // x = alpha x (or alpha src, at tmp's row offsets) + NTT(tmp): the correction generated inside the
                // transform, the combine in its epilogue
                let from = src.map(|r| r.base as *const c_void).unwrap_or(x.buf.vptr());
                let epi = ntt::Epi::MulAdd { out: x.buf.vptr_mut(), x: from, s: al, ss: als };
                let list = &self.fwd_tmp[new_top][k - 1];
                let ntt = ntt::forward_args(ctx, &mut self.tmp.buf, list, list.len(), Some(epi))?;
                // SAFETY: x (k cts, its tops in coefficient form) and tmp (k_max >= k cts) are distinct context-layout
                // buffers, exclusively borrowed; the prep writes tmp rows top-1, top, the transform rows 0..=new_top of
                // k cts, the epilogue x rows 0..=new_top (from x itself or from src, read at the same offsets)
                launch_result("rescale_fwd", unsafe { (ctx.table.rescale_fwd)(&RescaleNttArgs { rs: args, ntt }, s.raw()) })?;
                Ok(())
            }
        }
    }

    /// The most ciphertexts of a `rescale_each` launch sequence.
    pub fn each_max(&self) -> usize {
        self.k_max.min(NTT_EOUTS / 2)
    }

    /// `rescale_to` of several ciphertexts lying anywhere, one launch sequence for all of them and nothing gathered:
    /// `outs[c]` = the rescale of `srcs[c]`, both one ciphertext of the context's layout, live top limb `top`; an output is its
    /// own source or no source at all. `soff`: the first pass's source rows in units of N words from `from`, one entry per
    /// dropped row (`each_rows`). The words of `rescale_to` one by one.
    #[allow(clippy::too_many_arguments)]
    pub fn rescale_each<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        srcs: &[PolyRef],
        outs: &[PolyRef],
        (from, soff): (*const c_void, *const u32),
        top: usize,
        fold: Option<(&[u64], *const c_void, *const c_void)>,
    ) -> Result<()> {
        let (k, np) = (srcs.len(), self.lay.rows());
        let two = ctx.chain.drop_at(top) == Some(2);
        if k == 0 || k > self.each_max() || outs.len() != k || !self.one_pass_at(ctx, top) || srcs.iter().chain(outs).any(|r| !self.ct_layout(*r)) {
            return Err(shape("rescale_each", format!("{k} sources, {} outputs at top {top}, at most {}", outs.len(), self.each_max())));
        }
        if outs.iter().enumerate().any(|(c, o)| srcs.iter().enumerate().any(|(d, x)| d != c && x.base == o.base) || outs[..c].iter().any(|x| x.base == o.base)) {
            return Err(shape("rescale_each", "an output on another's source or output"));
        }
        let g = if two { 2 } else { 1 };
        let new_top = top - g;
        let tops = if two { &self.intt2[top][k - 1] } else { &self.intt1[top][k - 1] };
        // the tops go to tmp's own top rows; nothing else of tmp is read before it is written
        ntt::transform_rows_prefix_ex(ctx, s, Dir::Inverse, &mut self.tmp.buf, tops, tops.len(), Some(ntt::Src { base: from, soff, n: 1, stride: 0 }), None)?;
        let ((a, a_s), (b, b_s), (al0, als0), qam, qbm, qinv_ab, c_ab) = if two {
            let ct = self.comp.as_ref().ok_or_else(|| shape("rescale_each", "no composite tables (level unit != 2)"))?;
            let h = self.host[top].as_ref().ok_or_else(|| shape("rescale_each", format!("no composite drop from top {top}")))?;
            (ct.a.at(top)?, ct.b.at(top)?, ct.alpha.at(top)?, ct.qam.dptr_at(top * np)?, ct.qbm.dptr_at(top * np)?, h.qinv_ab, h.c_ab)
        } else {
            let nul = std::ptr::null();
            (self.s_a.at(top)?, (nul, nul), self.s_alpha.at(top)?, self.s_qam.dptr_at(top * np)?, std::ptr::null(), 0, 0)
        };
        let q = &ctx.chain.q;
        let (ca, cb, al, als) = match fold {
            Some((c, v, vs)) => (c[top] % q[top], if two { c[top - 1] % q[top - 1] } else { 1 }, v, vs),
            None => (1, 1, al0, als0),
        };
        if ca == 1 && cb != 1 {
            return Err(shape("rescale_each", "c[top] == 1 with c[top-1] != 1: the kernel would skip the top scaling"));
        }
        let (tmp, qam, qbm) = (self.tmp.w(), qam as *const c_void, qbm as *const c_void);
        let args = RescaleArgs { x: tmp, tmp, a, b, a_s, b_s, qam, qbm, pr: ctx.pr(), qinv_ab, c_ab, ca, cb, top: top as i32, nrows: (new_top + 1) as i32, k: k as i32, ndrop: g as i32 };
        let mut at = [std::ptr::null_mut(); NTT_EOUTS];
        for c in 0..k {
            let biased = |r: &PolyRef| (r.base as *mut W).wrapping_sub(c * self.lay.ct_words()) as *mut c_void;
            at[c] = biased(&outs[c]);
            at[NTT_EOUTS / 2 + c] = biased(&srcs[c]);
        }
        let list = &self.fwd_tmp[new_top][k - 1];
        let epi = ntt::Epi::MulAddEach { at, rows: list.len() / k, s: al, ss: als };
        // SAFETY: tmp (k_max >= k cts) holds the tops in coefficient form and is exclusively borrowed; the kernels read a
        // coefficient's two tops before they write its rows (x and tmp are the same rows there); the outputs are the caller's,
        // each written where no other ciphertext of the launch is read
        unsafe {
            if two {
                let ntt = ntt::forward_args(ctx, &mut self.tmp.buf, list, list.len(), Some(epi))?;
                launch_result("rescale_fwd", (ctx.table.rescale_fwd)(&RescaleNttArgs { rs: args, ntt }, s.raw()))?;
                return Ok(());
            }
            launch_result("rescale_coef", (ctx.table.rescale_coef)(&args, s.raw()))?;
        }
        ntt::transform_rows_prefix_ex(ctx, s, Dir::Forward, &mut self.tmp.buf, list, list.len(), None, Some(epi))
    }

    /// The source rows of `rescale_each`: (the lowest source's base, per dropped row its offset from there in units of N words).
    /// None when a source is not a whole number of rows away.
    pub fn each_rows<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, srcs: &[PolyRef], top: usize) -> Option<(*const c_void, Vec<u32>)> {
        let (row, np) = (self.lay.n * std::mem::size_of::<W>(), self.lay.rows());
        let g = ctx.chain.drop_at(top)?;
        let lo = srcs.iter().map(|r| r.base as usize).min()?;
        let mut v = Vec::with_capacity(2 * g * srcs.len());
        for r in srcs {
            let d = r.base as usize - lo;
            if d % row != 0 {
                return None;
            }
            for part in 0..2 {
                for t in top + 1 - g..=top {
                    v.push(u32::try_from(d / row + part * np + t).ok()?);
                }
            }
        }
        Some((lo as *const c_void, v))
    }

    /// The whole rescale of x (or of `src`, of the ciphertext layout) in one launch (`ntt::conv_ntt`, PC_TUNE_RS1): the
    /// words of the separate launches in x's kept rows, its tops left as they were. `tops`, `kept`: the dropped rows and tmp's
    /// kept rows, both by ciphertext and part. False: not launched.
    #[allow(clippy::too_many_arguments)]
    fn one_launch<M: DevStrategy<W>>(&self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, x: &mut CtBuf<'_, Compute, W>, src: Option<PolyRef>, tops: &RowList<'_>, rs: RescaleArgs, kept: &RowList<'_>, al: *const c_void, als: *const c_void) -> Result<bool> {
        let (jobs, n) = (2 * x.k, self.lay.n);
        if !ntt::one_launch(ctx, true, jobs, tops.len() / jobs, kept.len() / jobs) || tops.span_limbs * n > x.buf.len() || kept.span_limbs * n > self.tmp.buf.len() {
            return Ok(false);
        }
        let base = src.map(|r| r.base as *const c_void).unwrap_or(x.buf.vptr());
        let from = ntt::Src { base, soff: tops.roff.dptr(), n: 1, stride: 0 };
        let epi = ntt::Epi::MulAdd { out: x.buf.vptr_mut(), x: base, s: al, ss: als };
        let inv = (x.buf.vptr_mut(), tops.first(tops.len()));
        let fwd = (rs.tmp.base, kept.first(kept.len()));
        ntt::conv_ntt(ctx, s, inv, Some(from), None, ntt::Mid::Rescale(rs), fwd, Some(epi), jobs)
    }

    fn single<M: DevStrategy<W>>(&mut self, ctx: &Context<'_, W, M>, s: &Stream<Compute>, x: &mut CtBuf<'_, Compute, W>, top: usize) -> Result<()> {
        let k = x.k;
        let np = self.lay.rows();
        ntt::transform_rows(ctx, s, Dir::Inverse, &mut x.buf, &self.intt1[top][k - 1])?;
        let (a, a_s) = self.s_a.at(top)?;
        let args = RescaleArgs {
            x: x.w(),
            tmp: self.tmp.w(),
            a,
            b: std::ptr::null(),
            a_s,
            b_s: std::ptr::null(),
            qam: self.s_qam.dptr_at(top * np)? as *const c_void,
            qbm: std::ptr::null(),
            pr: ctx.pr(),
            qinv_ab: 0,
            c_ab: 0,
            ca: 1,
            cb: 1,
            top: top as i32,
            nrows: top as i32,
            k: k as i32,
            ndrop: 1,
        };
        // SAFETY: as in `composite`
        launch_result("rescale_coef", unsafe { (ctx.table.rescale_coef)(&args, s.raw()) })?;
        let (al, als) = self.s_alpha.at(top)?;
        self.ntt_tmp_and_combine(ctx, s, x, top - 1, al, als)
    }

    /// `single` out of place and / or with a scalar fold: `src` = Some (the ciphertext layout): the top's INTT reads it
    /// from src into x, the combine reads the other rows from src (the same words as copy + `single`); `fold` = (`c`
    /// by prime id, device `q_top^-1 c_i` values, Shoup companions): the rescale of `c * x` (the top scaled by c_top
    /// in coefficient form, the rows by the folded alpha: the same residues as the scaling pass + `single`).
    fn one_from<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        x: &mut CtBuf<'_, Compute, W>,
        src: Option<PolyRef>,
        top: usize,
        fold: Option<(&[u64], *const c_void, *const c_void)>,
    ) -> Result<()> {
        let k = x.k;
        let np = self.lay.rows();
        let list = &self.intt1[top][k - 1];
        let (a, a_s) = self.s_a.at(top)?;
        let (ca, al, als) = match fold {
            Some((c, av, avs)) => (c[top] % ctx.chain.q[top], av, avs),
            None => {
                let (al, als) = self.s_alpha.at(top)?;
                (1, al, als)
            }
        };
        let args = RescaleArgs {
            x: x.w(),
            tmp: self.tmp.w(),
            a,
            b: std::ptr::null(),
            a_s,
            b_s: std::ptr::null(),
            qam: self.s_qam.dptr_at(top * np)? as *const c_void,
            qbm: std::ptr::null(),
            pr: ctx.pr(),
            qinv_ab: 0,
            c_ab: 0,
            ca,
            cb: 1,
            top: top as i32,
            nrows: top as i32,
            k: k as i32,
            ndrop: 1,
        };
        if self.one_launch(ctx, s, x, src, list, args, &self.fwd_tmp[top - 1][k - 1], al, als)? {
            return Ok(());
        }
        match src {
            Some(sv) => {
                let from = ntt::Src { base: sv.base, soff: list.roff.dptr(), n: 1, stride: 0 };
                ntt::transform_rows_prefix_ex(ctx, s, Dir::Inverse, &mut x.buf, list, list.len(), Some(from), None)?
            }
            None => ntt::transform_rows(ctx, s, Dir::Inverse, &mut x.buf, list)?,
        }
        // SAFETY: as in `composite` (x's top row in coefficient form, written by the INTT above)
        launch_result("rescale_coef", unsafe { (ctx.table.rescale_coef)(&args, s.raw()) })?;
        let from = src.map(|r| r.base as *const c_void).unwrap_or(x.buf.vptr());
        let epi = ntt::Epi::MulAdd { out: x.buf.vptr_mut(), x: from, s: al, ss: als };
        let list = &self.fwd_tmp[top - 1][k - 1];
        ntt::transform_rows_prefix_ex(ctx, s, Dir::Forward, &mut self.tmp.buf, list, list.len(), None, Some(epi))
    }

    fn ntt_tmp_and_combine<M: DevStrategy<W>>(
        &mut self,
        ctx: &Context<'_, W, M>,
        s: &Stream<Compute>,
        x: &mut CtBuf<'_, Compute, W>,
        new_top: usize,
        al: *const c_void,
        als: *const c_void,
    ) -> Result<()> {
        let k = x.k;
        // x = alpha x + NTT(tmp): the combine rides the transform's epilogue (x shares tmp's row offsets); alpha is a
        // context table or a constant-ring slot written earlier on this stream
        let epi = ntt::Epi::MulAdd { out: x.buf.vptr_mut(), x: x.buf.vptr(), s: al, ss: als };
        let list = &self.fwd_tmp[new_top][k - 1];
        ntt::transform_rows_prefix_ex(ctx, s, Dir::Forward, &mut self.tmp.buf, list, list.len(), None, Some(epi))
    }
}
