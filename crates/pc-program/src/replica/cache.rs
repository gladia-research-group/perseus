//! The placement cache: what `search` found, kept on disk under a digest of all it read.
use super::sim::Groups;
use std::path::{Path, PathBuf};

impl Groups<'_> {
    /// A digest of everything `search` reads.
    fn digest(&self, mv: &[bool], owner: &[u8], starts: &[Vec<u8>], lists: &[Vec<(f64, Vec<usize>)>]) -> u128 {
        use std::hash::{Hash, Hasher};
        let Groups { gs, grw, gc, gown, share, icp, gwc, gdyn, fan, readers, srows, home, room, outs, v0, ns, devs } = *self;
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // the runtime's switches: the cost model reads some
        let skip = ["_DIR", "_LOG", "_DUMP", "_CHECK"];
        // what is traced
        let apart = ["PC_TL"];
        let mut switches: Vec<(String, String)> = std::env::vars().filter(|(k, _)| k.starts_with("PC_") && !skip.iter().any(|x| k.ends_with(x)) && !apart.iter().any(|x| k.starts_with(x))).collect();
        switches.sort();
        // SEARCH_VERSION: raised with any change to the search or its cost model
        const SEARCH_VERSION: u64 = 3;
        let half = |seed: u64| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (seed, SEARCH_VERSION, &switches).hash(&mut h);
            (gs, grw, bits(gc), gown, gdyn, fan, readers, srows, home, room).hash(&mut h);
            (bits(icp), outs, ns, devs, mv, owner, starts, share.len()).hash(&mut h);
            share.iter().chain(gwc).for_each(|v| bits(v).hash(&mut h));
            lists.iter().flatten().for_each(|(v, ks)| (v.to_bits(), ks).hash(&mut h));
            if !v0.is_empty() {
                v0.hash(&mut h);
            }
            u128::from(h.finish())
        };
        half(1) << 64 | half(2)
    }
}

/// Where `search` keeps what it found: PC_PLACEMENT_DIR (`0` / `off`: nowhere), else `placements` under PERSEUS_DATA.
fn kept_dir() -> Option<PathBuf> {
    match std::env::var("PC_PLACEMENT_DIR").as_deref().map(str::trim) {
        Ok("0") | Ok("off") => None,
        Ok(d) if !d.is_empty() => Some(d.into()),
        _ => std::env::var_os("PERSEUS_DATA").filter(|d| !d.is_empty()).map(|d| std::path::Path::new(&d).join("placements")),
    }
}

/// `<before ms> <after ms> <device of each group>`, if it is one for this block.
fn read_kept(t: &str, g: &Groups<'_>) -> Option<(Vec<u8>, f64, f64)> {
    let mut w = t.split_whitespace();
    let (base, best) = (w.next()?.parse().ok()?, w.next()?.parse().ok()?);
    let on: Vec<u8> = w.next()?.bytes().map(|c| c.wrapping_sub(b'0')).collect();
    (on.len() == g.gs.len() && on.iter().all(|&d| (d as usize) < g.devs)).then_some((on, base, best))
}

/// The file `search` keeps its placement of the groups `g` in, under a digest of all it reads (None: nowhere).
pub(super) fn file(g: &Groups<'_>, mv: &[bool], owner: &[u8], starts: &[Vec<u8>], lists: &[Vec<(f64, Vec<usize>)>]) -> Option<PathBuf> {
    kept_dir().map(|d| d.join(format!("{:032x}", g.digest(mv, owner, starts, lists))))
}

/// The placement kept at `f`, if it is one for these groups.
pub(super) fn load(f: &Path, g: &Groups<'_>) -> Option<(Vec<u8>, f64, f64)> {
    std::fs::read_to_string(f).ok().and_then(|t| read_kept(&t, g))
}

/// Keep placement `best` (the placement, the block before and after it, ms) at `f`: a cache, a run that cannot write it
/// searches again next time.
pub(super) fn store(f: &Path, best: &(Vec<u8>, f64, f64)) {
    let on: String = best.0.iter().map(|&d| char::from(b'0' + d)).collect();
    let tmp = f.with_extension(std::process::id().to_string());
    let _ = f.parent().map(std::fs::create_dir_all);
    let _ = std::fs::write(&tmp, format!("{} {} {on}", best.1, best.2)).and_then(|_| std::fs::rename(&tmp, f));
}
