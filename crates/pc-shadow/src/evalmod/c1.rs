//! PC_EM_C1: the fixed SPARSE_B_K16_W14 polynomial. In y = x - shift, t = y², u = t² + b t + d y,
//! match powers 5..14 and 3 of P(y + shift) by M Q, with M = u² + linear(u,t,y), Q = u H + linear(t,y).
//! The remainder's quartic and quadratic terms have opposite signs. Factor them as A B to keep the large
//! quadratic coefficient off the rounded t near y = 0. Five relinearizations, four levels, no adjusted copies.
use super::{accumulate, lin, Builder, Result};

// Linear forms in the order used below, constant last for H, M, Q and R.
pub const SHIFT: f64 = 0.015426147031392546;
pub const U: [f64; 2] = [-8.876525997321071, 0.005991967900498108];
pub const H: [f64; 3] = [-8.753648362136814e-5, 9.270012844580743e-8, -0.0005212562737333372];
pub const M: [f64; 4] = [28.49995558733437, 230.64616723328083, 0.03890157819418144, 0.04815067079660495];
pub const Q: [f64; 3] = [-0.015054814307292273, 5.167088020239856e-6, 0.007671008598931504];
pub const AB: [f64; 2] = [1.6661985186089228, 2.1183800337362753];
pub const R: [f64; 2] = [0.00024455938929794684, 0.9438149786386527];

/// In place, with the last rescale pending. The caller checks the exact coefficient table.
pub fn build(b: &mut Builder, x: usize) -> Result<()> {
    if b.metas[x].nl == 2 {
        b.rescale(x)?;
    }
    let y = x;
    b.add_scalar(y, -SHIFT)?;
    let t = b.fresh();
    b.square2(t, y)?;
    b.rescale(t)?;

    let ty = &[t, y];
    let u = lin(b, t, ty, &U, 0.0)?;
    accumulate(b, u, &[t], &[t])?;
    b.rescale(u)?;
    let h = lin(b, t, ty, &H[..2], H[2])?;
    b.rescale(h)?;

    let m = lin(b, u, &[u, t, y], &M[..3], M[3])?;
    accumulate(b, m, &[u], &[u])?;
    b.rescale(m)?;
    let q = lin(b, u, ty, &Q[..2], Q[2])?;
    accumulate(b, q, &[u], &[h])?;
    b.rescale(q)?;

    let a = lin(b, u, ty, &AB, 0.0)?;
    let z = lin(b, u, ty, &[AB[0], -AB[1]], 0.0)?;
    b.rescale(a)?;
    b.rescale(z)?;
    let out = lin(b, m, &[y], &R[..1], R[1])?;
    accumulate(b, out, &[m, a], &[q, z])?;
    b.copy(x, out);
    Ok(())
}
