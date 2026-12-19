//! The switches of the remote-device lanes the compile reads too (no device needed).

/// A remote-device switch that is on unless set to `0` / `off` (unset, empty, `1`, `on` = on; anything else is
/// reported and means off).
pub fn default_on(var: &str) -> bool {
    match std::env::var(var).as_deref().map(str::trim) {
        Err(_) | Ok("") | Ok("1") | Ok("on") => true,
        Ok("0") | Ok("off") => false,
        Ok(v) => {
            eprintln!("[remote] {var}={v}: not 1 / on or 0 / off; off");
            false
        }
    }
}

/// PC_REPLICA_COST (with the placement search; `0` / `off` off): single refreshes and streamed-weight sums at the times
/// measured per route and level on decode blocks, instead of the prefill's averages.
pub fn fine_cost() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let search = std::env::var("PC_REPLICA_SEARCH").is_ok_and(|v| matches!(v.trim(), "1" | "on")) || std::env::var("PC_REMOTE_DEVICE").is_ok_and(|v| v.contains(','));
        search && default_on("PC_REPLICA_COST")
    })
}

/// PC_REPLICA (with a remote device): unset, `1` or `on` = the replica lane (default: faster on every model measured),
/// `all` = every movable step on it (a correctness drill), `0` / `off` = off.
pub fn mode() -> u8 {
    static V: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *V.get_or_init(|| match std::env::var("PC_REPLICA").as_deref().map(str::trim) {
        Err(_) | Ok("") | Ok("1") | Ok("on") => 1,
        Ok("all") => 2,
        Ok("0") | Ok("off") => 0,
        Ok(v) => {
            eprintln!("[replica] PC_REPLICA={v}: not 1 / on / all or 0 / off; off");
            0
        }
    })
}
