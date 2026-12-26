"""The command line's plans: the plan dirs of the text-to-image pipeline, their run settings and measurements."""
from __future__ import annotations

import json
import re
from pathlib import Path

from perseus.settings import switch

REGISTRY = "t2i_plans.json"         # in the plans dir: {"default": name, "plans": {name: {s_per_image, psnr_db, ...}}}


def plans_dir() -> Path:
    from perseus._paths import ASSETS
    return Path(switch("PERSEUS_T2I_PLANS") or ASSETS / "bootstrap_placements")


def registry() -> dict:
    p = plans_dir() / REGISTRY
    return json.loads(p.read_text()) if p.exists() else {}


def plan_info(d: Path, reg: dict) -> dict | None:
    """A plan dir's run settings: the SANA_* switches its NOTE.txt names (read at import: exported before any sana
    module loads), the dumps its capture ran on (prompt 0: the recorded prompt), steps and resolution; the registry's
    measurements and prompt length on top."""
    note = d / "NOTE.txt"
    if not note.exists() or not (d / "sana_runtime.json").exists():
        return None
    txt = note.read_text()
    env = dict(re.findall(r"\b(SANA_[A-Z0-9_]+)=([^\s()]+)", txt))
    m = re.search(r"dumps (\w+)", txt)
    info = dict(name=d.name, path=str(d), env=env, dumps=m.group(1) if m else "ref768", prompt=0,
                steps=int(env.get("SANA_STEPS", "2")), res=int(env.get("SANA_RES", "768")),
                programs=(d / "programs").is_dir())
    info.update(reg.get("plans", {}).get(d.name, {}))
    return info


def all_plans() -> list[dict]:
    reg = registry()
    out = [plan_info(d, reg) for d in sorted(plans_dir().glob("sana_t2i*")) if d.is_dir()]
    return [p for p in out if p is not None]


def pick_plan(name, steps, res) -> dict:
    plans = all_plans()
    if name:
        for p in plans:
            if p["name"] == name or p["path"] == name or Path(name).name == p["name"]:
                return p
        raise SystemExit(f"perseus-t2i: no plan {name!r} (--list shows them)")
    ok = [p for p in plans if p.get("validated") and p["steps"] == steps and p["res"] == res]
    if not ok:
        have = sorted({(p["steps"], p["res"]) for p in plans if p.get("validated")})
        raise SystemExit(f"perseus-t2i: no validated plan for {steps} step(s) at {res} px (have: "
                         f"{', '.join(f'{s} step(s) at {r} px' for s, r in have) or 'none'}). The model runs 1 or 2 "
                         f"steps encrypted; a new plan takes ~2 h of CPU once. --float previews any step count.")
    default = registry().get("default")
    for p in ok:
        if p["name"] == default:
            return p
    return ok[-1]


def list_plans():
    reg = registry()
    default = reg.get("default")
    plans = [p for p in all_plans() if p["name"] in reg.get("plans", {})]
    rows = [("", "plan", "steps", "px", "prompt tok", "s/image", "PSNR dB", "programs", "note")]
    for p in plans:
        rows.append(("*" if p["name"] == default else ("" if p.get("validated") else "?"), p["name"], str(p["steps"]),
                     str(p["res"]), str(p.get("n_tok", "?")),
                     f"{p['s_per_image']:.1f}" if "s_per_image" in p else "-",
                     f"{p['psnr_db']:.1f}" if "psnr_db" in p else "-",
                     "saved" if p["programs"] else "compile", p.get("note", "")))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for r in rows:
        print("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip())
    print("\n* the default   ? not validated on the device (--plan NAME runs it anyway)\n"
          "s/image and PSNR: the plan's timed run on its own prompt (PSNR of the image against the float64 pipeline's)")
