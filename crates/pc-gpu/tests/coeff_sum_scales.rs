//! The scales of a weight sum's terms (`CoeffRowsDevice::sum_meta`; host only): two values at one level whose recorded
//! scales differ by the rounding of the way there make one sum, any real difference of scale is refused.
use pc_core::params::{Chain, ChainSpec};
use pc_core::scale::ScaleTables;
use pc_gpu::bts::dense::DensePlan;
use pc_gpu::bts::BtsSetup;
use pc_gpu::encode_dev::CoeffRowsDevice;
use pc_shadow::meta::level_from_top_limb;
use pc_shadow::{BtsConfig, ChainShape, CtMeta, Quirks, Shadow, ShadowConfig};
use std::sync::Arc;

fn shadow(preset: &str) -> (Chain, Shadow) {
    let chain = Chain::generate(&ChainSpec::preset(preset).unwrap()).unwrap();
    let st = Arc::new(ScaleTables::precompute(&chain).unwrap());
    let sh = Shadow::new(ShadowConfig { chain: ChainShape::of(&chain), bts: BtsConfig::n32_shipped(), quirks: Quirks::none() }, Some(st));
    (chain, sh)
}

/// A refresh lands on its level's scale up to rounding. An add that brings a value down to another one gives it that
/// one's scale, a rescale in a batch of its own (PC_RS_GROUP) the level's.
#[test]
fn rounding_apart_is_one_scale() {
    let mut most = 0f64;
    for preset in ["n32a4", "n32sph"] {
        let (chain, sh) = shadow(preset);
        let st = sh.tables.clone().unwrap();
        let mut differ = 0;
        for v in &DensePlan::new(&chain, &BtsSetup { raise_drops: vec![0, 1, 2, 3, 4], ..BtsSetup::n32_shipped() }).unwrap().variants {
            let level = level_from_top_limb(sh.cfg.chain, v.em_out.top as u32).unwrap();
            let landed = sh.realize(&CtMeta { nf: v.em_out.nf, ..CtMeta::new(level, v.em_out.nl as u8) }).unwrap().out;
            // a value two levels below, reached from the refresh by products
            let low = (0..2).fold(landed, |x, _| sh.realize(&sh.square(&x).unwrap().out).unwrap().out);
            let (by_add, alone) = (sh.add(&landed, &low).unwrap().out, sh.level_to(&landed, low.level).unwrap().out);
            assert_eq!((by_add.level, by_add.deg), (alone.level, alone.deg));
            differ += (by_add.nf.to_bits() != alone.nf.to_bits()) as usize;
            let r = (by_add.nf / alone.nf - 1.0).abs();
            println!("{preset} drop {}: landing / level scale - 1 = {:.1e}, the two ways {r:.1e}", v.drop, landed.nf / st.sf(pc_shadow::meta::top_limb(sh.cfg.chain, landed.level).unwrap() as i32).unwrap() - 1.0);
            most = most.max(r);
            let (m, scale) = CoeffRowsDevice::<u32>::sum_meta(&sh, &[by_add, alone, by_add]).unwrap();
            // the rows' scale is the level's, whichever term comes first
            let (m2, s2) = CoeffRowsDevice::<u32>::sum_meta(&sh, &[alone, by_add]).unwrap();
            assert_eq!(scale.to_bits(), s2.to_bits());
            assert_eq!((m.level, m.deg), (m2.level, m2.deg));
        }
        println!("{preset}: {differ} of 5 with other bits");
    }
    assert!(most < 1e-13, "{most:e}");
}

#[test]
fn a_real_mismatch_is_refused() {
    let (_, sh) = shadow("n32sph");
    let st = sh.tables.clone().unwrap();
    let sf = |level: u32| st.sf(pc_shadow::meta::top_limb(sh.cfg.chain, level).unwrap() as i32).unwrap();
    let a = CtMeta { nf: sf(48), ..CtMeta::new(48, 1) };
    let refused = |b: CtMeta| CoeffRowsDevice::<u32>::sum_meta(&sh, &[a, a, b]).is_err();
    assert!(!refused(a));
    for r in [1.0 + 1e-11, 1.0 - 1e-9, 1.0 + 1e-4, 2.0, f64::NAN] {
        assert!(refused(CtMeta { nf: a.nf * r, ..a }), "ratio {r}");
    }
    // the scale of another level, a missed rescale, another level, a pending product
    for l in (28..=50).step_by(2).filter(|&l| l != 48) {
        assert!(refused(CtMeta { nf: sf(l), ..a }), "level {l}'s scale: ratio {}", sf(l) / a.nf);
        assert!(refused(CtMeta { nf: sf(l), ..CtMeta::new(l, 1) }));
    }
    assert!(refused(CtMeta { nf: a.nf * a.nf, ..a }));
    assert!(refused(CtMeta { nf: a.nf * a.nf, ..CtMeta::new(48, 2) }));
}
