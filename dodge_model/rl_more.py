"""rl_more.py -- extra graze-aware PPO stage warm-started from a checkpoint, with
hard-pattern oversampling.

Stage 1 (train_v2.py) samples the 13 training families uniformly; the first RL stage
mostly polishes the families BC already handles.  This stage:
  * warm-starts from an existing checkpoint (e.g. out/policy_graze_rl_best.pt),
  * oversamples the families the policy is still weak on (rabbick, susie, hathy,
    bouncers, vertical_columns, clubs) by replicating them in the env pattern cycle,
  * uses a larger graze reward (0.35/TP) and a KL anchor to the warm-start policy,
  * selects on the *uniform* 13 training families (selection seeds 200-202, never the
    holdout), and only writes checkpoints under --out-dir/rl2.

Usage:
    python dodge_model/rl_more.py --init dodge_model/out/policy_graze_rl_best.pt \
        --seconds 480 --envs 64 --graze-reward 0.35 --kl 0.1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dodge_model.env import ACTION_NAMES  # noqa: E402
from dodge_model import model as M  # noqa: E402
from dodge_model import train_v2 as TV  # noqa: E402
from dodge_model.eval import run_eval, aggregate  # noqa: E402

ARCH = TV.ARCH
TRAIN_PATTERNS = TV.TRAIN_PATTERNS
HOLDOUT = TV.HOLDOUT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Extra hard-pattern-oversampled graze PPO stage")
    ap.add_argument("--init", required=True)
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "out", "rl2"))
    ap.add_argument("--seconds", type=float, default=480.0)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--rollout", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--kl", type=float, default=0.1)
    ap.add_argument("--ent", type=float, default=0.01)
    ap.add_argument("--graze-reward", type=float, default=0.35)
    ap.add_argument("--weights", default="rabbick:4,susie:4,hathy:3,bouncers:3,vertical_columns:2,clubs:2,mixed:1",
                    help="extra copies of a family in the env cycle (hard-pattern oversampling)")
    ap.add_argument("--select-every", type=int, default=8)
    ap.add_argument("--select-seeds", type=int, default=3)
    ap.add_argument("--select-seed-start", type=int, default=200)
    ap.add_argument("--select-graze-weight", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)

    import torch
    if a.threads:
        torch.set_num_threads(a.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    os.makedirs(a.out_dir, exist_ok=True)
    log_f = open(os.path.join(a.out_dir, "rl2.log"), "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = "[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg)
        log_f.write(line + "\n")
        log_f.flush()

    # weighted pattern list for the training envs; selection stays uniform.
    extras = []
    for part in a.weights.split(","):
        if not part.strip():
            continue
        name, n = part.split(":")
        assert name in TRAIN_PATTERNS, name
        extras += [name] * int(n)
    weighted = list(TRAIN_PATTERNS) + extras

    model = M.build_model(ARCH, device=device)
    ck = torch.load(a.init, map_location=device, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    ref = M.build_model(ARCH, device=device)
    ref.load_state_dict(ck["state_dict"])
    ref.eval()
    base_meta = dict(ck.get("meta", {}))
    mean = base_meta.get("obs_mean")
    std = base_meta.get("obs_std")
    params = model.count_params()
    head = ("=== rl_more start %s | init=%s | seconds=%.0f envs=%d weighted=%d train=%s holdout=%s | "
            "graze_reward=%.2f kl=%.2f ent=%.3f lr=%g ==="
            % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), a.init, a.seconds, a.envs, len(weighted),
               list(TRAIN_PATTERNS), list(HOLDOUT), a.graze_reward, a.kl, a.ent, a.lr))
    print(head, flush=True)
    log(head)

    def save_cb(path: str, meta_extra=None) -> None:
        meta = {"obs_shape": [6, 43, 43], "action_names": list(ACTION_NAMES), "params": params,
                "arch": dict(model.arch), "seed": a.seed, "obs_mean": mean, "obs_std": std,
                "torch": torch.__version__, "device": str(device), "train_patterns": list(TRAIN_PATTERNS),
                "holdout": list(HOLDOUT), "stage": "rl2", "warm_start": os.path.abspath(a.init),
                "graze": "obj_grazebox/scr_tensionheal, 50x50 heart mask", "obs_format": "dodge_model.env (6,43,43)"}
        if meta_extra:
            meta.update(meta_extra)
        M.save_checkpoint(model, path, meta)

    rl_args = SimpleNamespace(
        rl_envs=a.envs, rl_rollout=a.rollout, rl_epochs=a.epochs, rl_minibatch=a.minibatch, rl_lr=a.lr,
        rl_ent=a.ent, rl_kl=a.kl, rl_clip=0.2, rl_gamma=0.99, rl_lam=0.95, rl_graze_reward=a.graze_reward,
        rl_select_every=a.select_every, rl_select_graze_weight=a.select_graze_weight,
        rl_seed_start=40000 + 10000 * a.seed, select_seed_start=a.select_seed_start,
        select_seeds=a.select_seeds, max_frames=600, rl_seconds=a.seconds, seed=a.seed,
    )
    # RL itself evaluates/selects on the weighted training patterns; the uniform
    # train-family and holdout numbers are computed afterwards by pick_final.py.
    res = TV.rl_finetune(model, ref, device, rl_args, log, weighted, a.out_dir, a.seed, save_cb)
    best = os.path.join(a.out_dir, "policy_graze_rl_best.pt")
    last = os.path.join(a.out_dir, "policy_graze_rl_last.pt")
    with open(os.path.join(a.out_dir, "rl2_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(a), "result": {k: v for k, v in res.items() if k not in ("history", "best")},
                   "best": {k: v for k, v in (res.get("best") or {}).items() if k != "state"},
                   "history": res.get("history", []), "checkpoints": {"best": best, "last": last}}, f, indent=1)
    msg = "rl_more done: %d iters, %d steps, best weighted-select score %.3f @it%d; checkpoints: %s / %s" % (
        res["iterations"], res["steps"], res["best"]["score"], res["best"]["iter"], best, last)
    print(msg, flush=True)
    log(msg)
    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
