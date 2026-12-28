//! The frozen reference used by dense_em_shift must be independent of PC_EM_C1.
use pc_config::{Config, PlanConfig};
use pc_program::compile::{dense_em_shift, runtime_shadow, sb_em_shift};
use pc_shadow::route::{Landing, Route};

#[test]
fn compiler_landings() {
    // Separate processes so no other thread can see the switch changing.
    if std::env::var_os("EM_LANDING_CHILD").is_none() {
        for (on, even) in [("0", "0"), ("1", "0"), ("0", "30"), ("1", "30"), ("1", "28")] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "compiler_landings"])
                .env("EM_LANDING_CHILD", "1")
                .env("PC_EM_C1", on)
                .env("PC_EM_EVEN", even)
                .status().unwrap();
            assert!(status.success(), "PC_EM_C1={on} PC_EM_EVEN={even}");
        }
        return;
    }
    let env = [
        ("CHAIN_PRESET", "n32sph"),
        ("FIDESLIB_BTS_STC_FIRST", "2"),
        ("FIDESLIB_BTS_SPARSE_B", "1"),
        ("FIDESLIB_BTS_RAISE_DROPS", "1,2,3,4,5"),
        ("PC_BTS_EM_TABLE", "47:2"),
        ("PC_BTS_SB_EM_TABLE", "w14"),
    ];
    let (cfg, _) = Config::from_legacy_env(env.into_iter().map(|(k, v)| (k, Some(v)))).unwrap();
    assert_eq!(dense_em_shift(&cfg).unwrap(), 4);
    assert_eq!(sb_em_shift(&cfg).unwrap(), 0);
    let plan = PlanConfig { stc_first_entry: Some("50".into()), stc_first_fallback: Some("30:1".into()), ..Default::default() };
    let sh = runtime_shadow(&cfg, &plan, Some(24)).unwrap();
    for raise_drop in 0..=5 {
        let dense = Route { raise_drop, stc_first: true, ..Route::dense() };
        let sparse = Route { raise_drop, sparse_b: true, slots: 256, ..Route::dense() };
        for (route, base) in [(dense, 24), (sparse, 24), (Route { stc_first: false, ..dense }, 30)] {
            let land = sh.cfg.bts.landing(sh.cfg.chain, &sh.cfg.quirks, &route, 40, 1).unwrap();
            assert_eq!(land, Landing { level: base + 2 * raise_drop, deg: 1 });
        }
    }
}
