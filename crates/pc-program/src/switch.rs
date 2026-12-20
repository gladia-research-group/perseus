//! The `PC_*` switches parsed one way (`on`), and the remote-device lane switches the compile reads too (no device
//! needed).

/// `var` as an on/off switch: `1` / `on` = on, `0` / `off` = off, unset or empty = `default`; any other value is
/// reported and means off.
pub fn on(var: &str, default: bool) -> bool {
    match std::env::var(var).as_deref().map(str::trim) {
        Err(_) | Ok("") => default,
        Ok("1") | Ok("on") => true,
        Ok("0") | Ok("off") => false,
        Ok(v) => {
            eprintln!("[switch] {var}={v}: not 1 / on or 0 / off; off");
            false
        }
    }
}

/// A switch on unless set to `0` / `off`.
pub fn default_on(var: &str) -> bool {
    on(var, true)
}

/// PC_REPLICA_SEARCH (`1` / `on`): the replica's placement search over every device on two devices too (with more it
/// always runs).
pub fn search() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| on("PC_REPLICA_SEARCH", false))
}

/// With the placement search (PC_REPLICA_SEARCH, or more than one helper in PC_REMOTE_DEVICE): single refreshes and
/// streamed-weight sums at the times measured per route and level on decode blocks, instead of the prefill's averages.
pub fn fine_cost() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| search() || std::env::var("PC_REMOTE_DEVICE").is_ok_and(|v| v.contains(',')))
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
