//! PC_EM_EVEN=30 or 28 replaces the exact plain K16 47:2 table only. Both use three double angles.
//! y = x - 1/64, t = 2y² - 1. The stored series approximates (2π)^(-1/8) cos(4πy) in T_j(t),
//! with the true constant first. Carry 2T_j throughout so squares produce 2T_2j by subtracting 2.
//! This halves the sensitivity to rounding at the fold without a separate y² product at the end.
use super::{accumulate, lin, sine_base, Builder, PsPlan, Result};

// Minimax correction after linearizing the three double angles on (I+e)/16,
// I = -15..15, e = -1/32..1/32 in steps of 1/320. Test on a finer grid.
pub const E30: [f64; 16] = [
    0.12517811515202318, 0.2894486673627108, 0.36273505178633086, 0.3011152879248698,
    -0.10550066100092882, -0.4358825033520458, 0.37483101989086054, -0.14820764363282907,
    0.03665626570600999, -0.006387195909764245, 0.0008373729599370593, -8.621129365903568e-5,
    7.182718038349791e-6, -4.971194127128106e-7, 2.8348708376612736e-8, -1.6543350507375258e-9,
];
// More error at the outer integers. Zero padding makes the cubic term in the upper block vanish.
pub const E28: [f64; 16] = [
    0.1251786706160501, 0.2894497586339017, 0.3627360860117125, 0.3011162330204603,
    -0.10549982923866964, -0.4358817996666783, 0.3748315907016501, -0.1482072013250439,
    0.03665659182024203, -0.0063869683606656655, 0.0008375218215030853, -8.612138030340893e-5,
    7.231571933358872e-6, -4.744228257836518e-7, 3.641913313351914e-8, 0.0,
];

pub fn table(ps: &PsPlan, da: i32) -> Option<&'static [f64; 16]> {
    if da != 2 || ps.coeffs.len() != 48 || ps.paired || ps.trig.is_some() || ps.amp != 0.0 || !ps.post.is_empty() {
        return None;
    }
    let c = match std::env::var("PC_EM_EVEN").as_deref() {
        Ok("30") => &E30,
        Ok("28") => &E28,
        _ => return None,
    };
    (ps.coeffs == sine_base(16.0, 2, 47)).then_some(c)
}

// Divide by 2T_n - shift in place, leaving the remainder first and quotient second.
// 2T_n T_j = T_(n+j) + T_(n-j) for 0 < j < n.
fn split(c: &mut [f64], shift: f64) {
    let (lo, hi) = c.split_at_mut(c.len() / 2);
    hi[0] *= 0.5;
    for j in 1..hi.len() {
        lo[hi.len() - j] -= hi[j];
    }
    for (r, q) in lo.iter_mut().zip(hi) {
        *r += shift * *q;
    }
}

fn square(b: &mut Builder, src: usize, sub: f64) -> Result<usize> {
    let v = b.fresh();
    b.square2(v, src)?;
    b.add_scalar(v, -sub)?;
    b.rescale(v)?;
    Ok(v)
}

pub fn build(b: &mut Builder, x: usize, mut c: [f64; 16]) -> Result<()> {
    // P = (2T8 - 1.5) (2T4 H + L) + 2T4 R + S. Center 2T8 near its value at y=0
    // to attenuate rounding of H and L. Convert each block to the doubled basis.
    split(&mut c, 1.5);
    for half in c.chunks_exact_mut(8) {
        split(half, 0.0);
    }
    for block in c.chunks_exact_mut(4) {
        for w in &mut block[1..] {
            *w *= 0.5;
        }
    }
    let [s, r, l, h] = c.as_chunks::<4>().0 else { unreachable!() };
    if b.metas[x].nl == 2 {
        b.rescale(x)?;
    }
    b.add(x, x)?;
    b.add_scalar(x, -1.0 / 32.0)?;
    let t = square(b, x, 2.0)?;
    let u = square(b, t, 2.0)?;
    let z = lin(b, t, &[t], &[1.0], 0.0)?;
    b.rescale(z)?;
    let w = if h[3] != 0.0 {
        let w = lin(b, t, &[t], &[h[3]], h[2])?;
        b.rescale(w)?;
        Some(w)
    } else {
        None
    };
    // 2T3 = (2T2)(2T1) - 2T1. Build H beside T3 and T4 at the same depth.
    let j = lin(b, u, &[t], &[-1.0], 0.0)?;
    accumulate(b, j, &[u], &[z])?;
    b.rescale(j)?;
    let v = square(b, u, 2.0)?;
    let high = if let Some(w) = w {
        let a = lin(b, u, &[t], &[h[1] - h[3]], h[0])?;
        accumulate(b, a, &[u], &[w])?;
        a
    } else {
        lin(b, u, &[t, u], &h[1..3], h[0])?
    };
    b.rescale(high)?;

    let basis = [t, u, j];
    let m = square(b, v, 3.5)?;
    let q = lin(b, v, &basis, &l[1..], l[0])?;
    accumulate(b, q, &[v], &[high])?;
    b.rescale(q)?;
    let rem = lin(b, v, &basis, &r[1..], r[0])?;
    b.rescale(rem)?;
    let next = lin(b, v, &[v], &[1.0], 0.0)?;
    b.rescale(next)?;
    let out = lin(b, m, &basis, &s[1..], s[0])?;
    accumulate(b, out, &[m, next], &[q, rem])?;
    b.copy(x, out);
    Ok(())
}
