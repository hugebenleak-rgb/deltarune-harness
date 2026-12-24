"""pick_final.py -- choose the final graze policy among trained candidates.

Candidates (whichever exist under dodge_model/out/):
    bc        policy_graze_bc.pt
    dagger    policy_graze_dagger.pt
    rl1_best  policy_graze_rl_best.pt        (stage 1 PPO, uniform pattern cycle)
    rl1_last  policy_graze_rl_last.pt
    rl2_best  rl2/policy_graze_rl_best.pt    (stage 2 PPO, hard-pattern oversampling)
    rl2_last  rl2/policy_graze_rl_last.pt

Selection (never uses the holdout):
    * evaluate every candidate greedily on the 13 training families x --select-seeds
      (default 3 seeds starting at 200),
    * best_surv = max survival; eligible = candidates within --surv-margin of best_surv,
    * chosen = eligible candidate with the highest mean graze TP / episode,
    * write out/policy_graze.pt (+ out/graze_norm.json, out/policy_graze_npz.npz,
      out/final_selection.json, out/final_selection.md).
Holdout (spiral, scythe) numbers are computed for every candidate and reported, but are
not used in the choice.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from typing import Any, Dict, List

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dodge_model import model as M  # noqa: E402
from dodge_model import train_v2 as TV  # noqa: E402
from dodge_model.env import ACTION_NAMES  # noqa: E402

CANDIDATES = [
    ("bc", "policy_graze_bc.pt"),
    ("dagger", "policy_graze_dagger.pt"),
    ("rl1_best", "policy_graze_rl_best.pt"),
    ("rl1_last", "policy_graze_rl_last.pt"),
    ("rl2_best", "rl2/policy_graze_rl_best.pt"),
    ("rl2_last", "rl2/policy_graze_rl_last.pt"),
]
TRAIN_PATTERNS = TV.TRAIN_PATTERNS
HOLDOUT = list(TV.HOLDOUT)


def _eval(path: str, device: str, patterns, seeds, max_frames: int = 600):
    model, meta = M.load_policy(path, device=device)
    model.eval()
    return TV.eval_model(model, device, patterns, seeds, max_frames=max_frames), model, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pick the final graze policy among candidates")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "out"))
    ap.add_argument("--select-seeds", type=int, default=3)
    ap.add_argument("--select-seed-start", type=int, default=200)
    ap.add_argument("--surv-margin", type=float, default=0.02)
    ap.add_argument("--holdout-seeds", type=int, default=10)
    ap.add_argument("--holdout-seed-start", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--include-old", action="store_true", default=True,
                    help="also evaluate out/policy.pt (old BC+DAgger policy) for reference")
    a = ap.parse_args(argv)
    import torch
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    sel_seeds = list(range(a.select_seed_start, a.select_seed_start + a.select_seeds))
    ho_seeds = list(range(a.holdout_seed_start, a.holdout_seed_start + a.holdout_seeds))

    rows: Dict[str, Any] = {}
    models_meta: Dict[str, Any] = {}
    t0 = time.time()
    cands = [(n, os.path.join(a.out_dir, rel)) for n, rel in CANDIDATES]
    if a.include_old:
        cands.append(("old_policy", os.path.join(a.out_dir, "policy.pt")))
    for name, path in cands:
        if not os.path.exists(path):
            continue
        agg, model, meta = _eval(path, device, TRAIN_PATTERNS, sel_seeds)
        ho, _, _ = _eval(path, device, HOLDOUT, ho_seeds)
        o = agg["overall"]
        h = ho["overall"]
        rows[name] = {"path": path, "train_select": {k: o[k] for k in
                                                     ("n", "survives", "survival_rate", "mean_frames", "collisions",
                                                      "mean_graze_tp", "mean_graze_events", "graze_rate",
                                                      "graze_tp_per_frame")},
                      "holdout": {k: h[k] for k in
                                  ("n", "survives", "survival_rate", "mean_frames", "collisions",
                                   "mean_graze_tp", "mean_graze_events", "graze_rate", "graze_tp_per_frame")},
                      "per_pattern_train": {p: {"survival_rate": agg["per_pattern"][p]["survival_rate"],
                                               "mean_graze_tp": agg["per_pattern"][p]["mean_graze_tp"]}
                                            for p in TRAIN_PATTERNS}}
        models_meta[name] = {k: v for k, v in (meta or {}).items() if k not in ("obs_mean", "obs_std")}
        print("[cand] %-11s train-select surv=%.3f graze=%.1f | holdout surv=%.3f graze=%.1f  (%s)" % (
            name, o["survival_rate"], o["mean_graze_tp"], h["survival_rate"], h["mean_graze_tp"], path), flush=True)

    # only trainable candidates (not the reference old policy) are eligible
    pool = [n for n in rows if n != "old_policy"]
    if not pool:
        print("no candidates found")
        return 1
    best_surv = max(rows[n]["train_select"]["survival_rate"] for n in pool)
    eligible = [n for n in pool if rows[n]["train_select"]["survival_rate"] >= best_surv - a.surv_margin]
    chosen = max(eligible, key=lambda n: (rows[n]["train_select"]["mean_graze_tp"],
                                          rows[n]["train_select"]["survival_rate"]))
    print("selected: %s (best_surv=%.3f, eligible=%s)" % (chosen, best_surv, eligible), flush=True)

    # ---- write final checkpoint (same format, enriched meta)
    src = rows[chosen]["path"]
    model, meta = M.load_policy(src, device="cpu")
    meta = dict(meta or {})
    meta.update({"stage": "final:" + chosen, "chosen": chosen,
                 "candidate_sources": {n: os.path.abspath(r["path"]) for n, r in rows.items()},
                 "train_select_seeds": sel_seeds, "train_select_survival": rows[chosen]["train_select"]["survival_rate"],
                 "train_select_graze_tp": rows[chosen]["train_select"]["mean_graze_tp"],
                 "holdout_patterns": HOLDOUT, "holdout_seeds": ho_seeds,
                 "holdout_survival": rows[chosen]["holdout"]["survival_rate"],
                 "holdout_graze_tp": rows[chosen]["holdout"]["mean_graze_tp"],
                 "train_patterns": list(TRAIN_PATTERNS), "action_names": list(ACTION_NAMES),
                 "obs_shape": [6, 43, 43], "params": model.count_params()})
    out_ckpt = os.path.join(a.out_dir, "policy_graze.pt")
    M.save_checkpoint(model, out_ckpt, meta)
    M.save_norm_json(model, os.path.join(a.out_dir, "graze_norm.json"),
                     {"meta": meta, "obs_mean": meta.get("obs_mean"), "obs_std": meta.get("obs_std")})
    M.export_numpy(model, os.path.join(a.out_dir, "policy_graze_npz.npz"), meta)

    # ---- reports
    L: List[str] = []
    L.append("# Final graze policy selection")
    L.append("")
    L.append("- Generated: %s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    L.append("- Selection: 13 **training** families x seeds %s (never the holdout). `best_surv`=%.3f, eligible within %.2f pp: %s." % (sel_seeds, best_surv, 100 * a.surv_margin, eligible))
    L.append("- Chosen: **%s** (train-select survival %.1f%%, graze TP %.1f/ep). Holdout (spiral, scythe) is only reported, never used for selection." % (chosen, 100 * rows[chosen]["train_select"]["survival_rate"], rows[chosen]["train_select"]["mean_graze_tp"]))
    L.append("")
    L.append("| candidate | train-select survival | train-select mean frames | train-select graze TP/ep | train-select graze events/ep | holdout survival | holdout graze TP/ep | holdout graze events/ep |")
    L.append("|---|---|---|---|---|---|---|---|")
    for n, r in rows.items():
        t, h = r["train_select"], r["holdout"]
        L.append("| %s%s | %.1f%% (%d/%d) | %.1f | %.1f | %.1f | %.1f%% (%d/%d) | %.1f | %.1f |" % (
            n, " **(chosen)**" if n == chosen else "", 100 * t["survival_rate"], t["survives"], t["n"], t["mean_frames"],
            t["mean_graze_tp"], t["mean_graze_events"], 100 * h["survival_rate"], h["survives"], h["n"],
            h["mean_graze_tp"], h["mean_graze_events"]))
    L.append("")
    L.append("## Per training family (train-select, %s)" % sel_seeds)
    L.append("")
    L.append("| pattern | " + " | ".join(rows.keys()) + " |")
    L.append("|---|" + "---|" * len(rows))
    for p in TRAIN_PATTERNS:
        L.append("| %s | %s |" % (p, " | ".join("%.0f%% / tp %.1f" % (100 * rows[n]["per_pattern_train"][p]["survival_rate"],
                                                                        rows[n]["per_pattern_train"][p]["mean_graze_tp"])
                                                    if n in rows else "-" for n in rows)))
    L.append("")
    with open(os.path.join(a.out_dir, "final_selection.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(a.out_dir, "final_selection.json"), "w", encoding="utf-8") as f:
        json.dump({"chosen": chosen, "best_surv": best_surv, "eligible": eligible,
                   "select_seeds": sel_seeds, "holdout_seeds": ho_seeds, "surv_margin": a.surv_margin,
                   "rows": rows, "candidate_meta": models_meta, "final_meta": meta}, f, indent=1)
    print("wrote %s (+ graze_norm.json, policy_graze_npz.npz, final_selection.md/json) in %.1fs" % (out_ckpt, time.time() - t0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
