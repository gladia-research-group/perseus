//! `Shadow::level_to`: a value moved down to a level lands on that level's own scale, as the add of a fresh value standing
//! there would move it; a level above the value's own is refused.
use pc_core::params::{Chain, ChainSpec};
use pc_core::scale::ScaleTables;
use pc_shadow::meta::{ChainShape, CtMeta};
use pc_shadow::route::BtsConfig;
use pc_shadow::rules::{Shadow, ShadowConfig};
use pc_shadow::Quirks;
use std::sync::Arc;

/// The N32 chain's shadow with its scale tables, and a fresh value's metadata at a level (deg 1, the level's own scale).
fn shadow() -> (Shadow, impl Fn(u32) -> CtMeta) {
    let st = Arc::new(ScaleTables::precompute(&Chain::generate(&ChainSpec::n32()).unwrap()).unwrap());
    let s = Shadow::new(ShadowConfig { chain: ChainShape::N32, bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(st.clone()));
    let fresh = move |level: u32| CtMeta { level, deg: 1, nf: st.sf((53 - level) as i32).unwrap(), slots: 32768, tag: Default::default() };
    (s, fresh)
}

#[test]
fn lands_on_the_level_scale() {
    let (s, fresh) = shadow();
    let mut n = 0;
    for from in [20u32, 26, 30] {
        for deg in [1u8, 2] {
            let a = if deg == 1 { fresh(from) } else { s.square(&fresh(from - 2)).unwrap().out };
            for to in (from + 2..=from + 8).step_by(2) {
                let r = s.level_to(&a, to).unwrap();
                assert_eq!((r.out.level, r.out.deg), (to, 1), "({from}, {deg}) to {to}");
                assert_eq!(r.out.nf.to_bits(), fresh(to).nf.to_bits(), "({from}, {deg}) to {to}");
                // the adjustment an add of a fresh value at `to` makes of `a`
                let add = s.add(&a, &fresh(to)).unwrap();
                assert_eq!((add.out.level, add.out.deg, add.out.nf.to_bits()), (r.out.level, r.out.deg, r.out.nf.to_bits()), "({from}, {deg}) to {to}");
                n += 1;
            }
        }
    }
    println!("[level_to] {n} moves");
}

#[test]
fn refuses_what_it_cannot_reach() {
    let (s, fresh) = shadow();
    // a level above the value's own
    assert!(s.level_to(&fresh(30), 26).is_err());
    assert!(s.level_to(&s.square(&fresh(28)).unwrap().out, 26).is_err());
}
