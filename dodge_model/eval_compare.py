"""eval_compare.py -- one consolidated survival + graze comparison of several policies.

Runs the same deterministic episodes for every named policy, the planner (expert) and
random, then writes a Markdown/JSON report with:
  * overall survival / frames / graze TP / graze events / graze rate / TP per frame,
  * per-pattern survival and graze TP,
  * group summaries (all / train-family / holdout / seen-fight families).

Example:
    python dodge_model/eval_compare.py \
        --policies old=dodge_model/out/policy.pt,new=dodge_model/out/policy_graze.pt \
        --seeds 10 --seed-start 100 \
        --out dodge_model/out/eval_compare.md --json dodge_model/out/eval_compare.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Sequence

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dodge_model.env import DodgeEnv  # noqa: E402
from dodge_model.eval import ExpertAgent, RandomAgent, PolicyAgent, aggregate, run_eval  # noqa: E402

ALL_PATTERNS = list(DodgeEnv(pattern=None, seed=0).pattern_names)
GROUPS = {
    "all": ALL_PATTERNS,
    "train_families": [p for p in ALL_PATTERNS if p not in ("spiral", "scythe")],
    "holdout": ["spiral", "scythe"],
    "seen_fights": ["rabbick", "bloxer", "clubs"],
    "gml_new": ["rabbick", "clubs", "bloxer", "susie", "hathy"],
    "original_10": ALL_PATTERNS[:10],
}


def _group_agg(agg: Dict[str, Any], pats: Sequence[str]) -> Dict[str, float]:
    rows = [agg["per_pattern"][p] for p in pats if p in agg["per_pattern"]]
    n = sum(r["n"] for r in rows)
    if not n:
        return {}
    surv = sum(r["survives"] for r in rows)
    frames = sum(r["mean_frames"] * r["n"] for r in rows) / n
    gtp = sum(r["mean_graze_tp"] * r["n"] for r in rows) / n
    gev = sum(r["mean_graze_events"] * r["n"] for r in rows) / n
    # graze rate over the group = sum(graze frames) / sum(alive frames)
    gfr = sum(r["graze_rate"] * r["mean_frames"] * r["n"] for r in rows)
    alive = sum(r["mean_frames"] * r["n"] for r in rows)
    rate = gfr / alive if alive else 0.0
    tpf = sum(r["graze_tp_per_frame"] * r["n"] * r["mean_frames"] for r in rows) / alive if alive else 0.0
    return {"n": n, "survival_rate": surv / n, "mean_frames": frames, "mean_graze_tp": gtp,
            "mean_graze_events": gev, "graze_rate": rate, "graze_tp_per_frame": tpf,
            "survives": surv, "collisions": sum(r["collisions"] for r in rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Compare policies on survival + graze")
    ap.add_argument("--policies", required=True, help="name=path,...")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed-start", type=int, default=100)
    ap.add_argument("--patterns", default="all")
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--box", default="86x87")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--github-md", default="", help="write a compact GitHub-markdown table here")
    ap.add_argument("--out", default=os.path.join(_HERE, "out", "eval_compare.md"))
    ap.add_argument("--json", default=os.path.join(_HERE, "out", "eval_compare.json"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    pats = ALL_PATTERNS if a.patterns == "all" else [x.strip() for x in a.patterns.split(",") if x.strip()]
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    box = tuple(float(v) for v in a.box.split("x"))
    policies = []
    for part in a.policies.split(","):
        if not part.strip():
            continue
        name, path = part.split("=", 1)
        policies.append((name.strip(), path.strip()))

    agents: Dict[str, Dict[str, Any]] = {}
    meta: Dict[str, Any] = {"seeds": seeds, "patterns": pats, "max_frames": a.max_frames,
                            "box": box, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": a.tag,
                            "policies": {n: os.path.abspath(p) for n, p in policies}}
    records: Dict[str, Any] = {}
    t_all = time.time()
    for name, path in policies:
        t0 = time.time()
        ag = PolicyAgent(path, device=a.device)
        res = run_eval(ag, patterns=pats, seeds=seeds, max_frames=a.max_frames, box_size=box)
        agg = aggregate(res)
        agents[name] = agg
        records[name + "_raw"] = res
        meta.setdefault("policy_meta", {})[name] = {
            "path": os.path.abspath(path), "params": ag.params, "arch": ag.arch,
            "ckpt_meta": {k: v for k, v in (ag.meta or {}).items() if k not in ("obs_mean", "obs_std")},
            "eval_seconds": round(time.time() - t0, 1)}
        print("[%s] eval %.1fs: %s" % (name, time.time() - t0, {k: round(v, 3) if isinstance(v, float) else v
                                                               for k, v in agg["overall"].items() if k in ("survival_rate", "mean_graze_tp", "mean_graze_events", "graze_rate")}), flush=True)
    for name, agent in (("expert", ExpertAgent()), ("random", RandomAgent(seed=12345))):
        t0 = time.time()
        res = run_eval(agent, patterns=pats, seeds=seeds, max_frames=a.max_frames, box_size=box)
        agents[name] = aggregate(res)
        records[name + "_raw"] = res
        print("[%s] eval %.1fs" % (name, time.time() - t0), flush=True)

    order = [n for n, _ in policies] + ["expert", "random"]
    # group summaries
    groups = {}
    for g, gp in GROUPS.items():
        if not all(p in pats for p in gp):
            continue
        groups[g] = {n: _group_agg(agents[n], gp) for n in order}

    # ---- markdown
    L: List[str] = []
    L.append("# dodge_model survival + graze comparison")
    L.append("")
    L.append("- Generated: %s  (tag: %s)" % (meta["timestamp"], a.tag or "-"))
    L.append("- Env: DodgeEnv box=%s, 30 fps, 1 step = 1 frame, max_frames=%d; episodes = %d patterns x %d seeds = **%d per agent**"
             % (list(box), a.max_frames, len(pats), len(seeds), len(pats) * len(seeds)))
    L.append("- Seeds: %s (training / validation never use these)" % seeds)
    L.append("- Graze/擦弹: 50x50 heart mask around the soul; first contact = grazepoints, later overlapping frames = grazepoints/20 (obj_grazebox + scr_tensionheal; see BULLET_TYPES.md).")
    for name, _ in policies:
        pm = meta["policy_meta"][name]
        cm = pm["ckpt_meta"]
        L.append("- **%s** = `%s` (params=%s, arch=%s%s)" % (
            name, pm["path"], pm["params"], pm["arch"].get("channels"),
            (", stage=%s" % cm.get("stage")) if cm.get("stage") else ""))
    L.append("")
    L.append("## Overall")
    L.append("")
    L.append("| agent | survival | survives | mean frames | graze TP / ep | graze events / ep | graze rate | TP / frame |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n in order:
        o = agents[n]["overall"]
        L.append("| %s | **%.1f%%** | %d/%d | %.1f | %.1f | %.1f | %.3f | %.4f |" % (
            n, 100.0 * o["survival_rate"], o["survives"], o["n"], o["mean_frames"], o["mean_graze_tp"],
            o["mean_graze_events"], o["graze_rate"], o["graze_tp_per_frame"]))
    L.append("")
    L.append("## Group summaries")
    L.append("")
    L.append("| group | agent | survival | mean frames | graze TP / ep | graze events / ep | graze rate | TP / frame |")
    L.append("|---|---|---|---|---|---|---|---|")
    for g, rows in groups.items():
        for n in order:
            r = rows.get(n)
            if not r:
                continue
            L.append("| %s | %s | %.1f%% (%d/%d) | %.1f | %.1f | %.1f | %.3f | %.4f |" % (
                g, n, 100.0 * r["survival_rate"], r["survives"], r["n"], r["mean_frames"], r["mean_graze_tp"],
                r["mean_graze_events"], r["graze_rate"], r["graze_tp_per_frame"]))
    L.append("")
    L.append("## Per pattern: survival")
    L.append("")
    L.append("| pattern | " + " | ".join(order) + " |")
    L.append("|---|" + "---|" * len(order))
    for p in pats:
        L.append("| %s | %s |" % (p, " | ".join("%.0f%% (%d/%d)" % (100.0 * agents[n]["per_pattern"][p]["survival_rate"],
                                                                      agents[n]["per_pattern"][p]["survives"],
                                                                      agents[n]["per_pattern"][p]["n"]) for n in order)))
    L.append("")
    L.append("## Per pattern: graze TP / episode")
    L.append("")
    L.append("| pattern | " + " | ".join(order) + " |")
    L.append("|---|" + "---|" * len(order))
    for p in pats:
        L.append("| %s | %s |" % (p, " | ".join("%.1f" % agents[n]["per_pattern"][p]["mean_graze_tp"] for n in order)))
    L.append("")
    L.append("## Per pattern: graze events / episode (first grazes)")
    L.append("")
    L.append("| pattern | " + " | ".join(order) + " |")
    L.append("|---|" + "---|" * len(order))
    for p in pats:
        L.append("| %s | %s |" % (p, " | ".join("%.1f" % agents[n]["per_pattern"][p]["mean_graze_events"] for n in order)))
    L.append("")
    L.append("## Notes")
    L.append("")
    L.append("- `expert` = game_harness.battle.compute_dodge_keys_bridge (the BC teacher / planner fallback); `random` = uniform over 9 actions.")
    L.append("- Graze TP and survival are measured on the same episodes; TP is the env's per-episode graze sum with no cap (the game caps global.tension at maxtension).")
    L.append("- Simulator-only numbers; see TRAIN_REPORT.md for the sim2real caveats.")
    L.append("")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    with open(a.json, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "agents": agents, "groups": groups, "records": records}, f, indent=1)
    print("wrote", a.out, "and", a.json, "(%.1fs)" % (time.time() - t_all))
    # compact console table
    print("\n%-12s %-10s %-8s %-8s %-9s %-8s" % ("agent", "survival", "frames", "grazeTP", "grazeEv", "grazeRt"))
    for n in order:
        o = agents[n]["overall"]
        print("%-12s %-10s %-8.1f %-8.1f %-9.1f %-8.3f" % (
            n, "%.1f%%" % (100 * o["survival_rate"]), o["mean_frames"], o["mean_graze_tp"],
            o["mean_graze_events"], o["graze_rate"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
