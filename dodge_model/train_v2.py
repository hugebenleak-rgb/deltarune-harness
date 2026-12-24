"""train_v2.py -- graze-aware dodge policy: BC -> DAgger -> RL (PPO + KL anchor).

What is new vs ``train.py``:
  * Trains on the GML-derived pattern families added on 2026-12-23 (rabbick, clubs,
    bloxer, susie, hathy) plus the original families, with a holdout
    (``HOLDOUT`` = spiral, scythe) that is never used for BC, DAgger or RL.
  * The env now exposes graze (擦弹) TP (DodgeEnv ``graze_reward``), so the RL stage
    optimises survival + ``graze_reward * TP`` while staying anchored to the BC policy
    (PPO with a KL penalty to a frozen reference = the BC/DAgger checkpoint).
  * Selection uses held-out training-pattern seeds (200-202) and a candidate set of
    {BC, DAgger, best RL, final RL}; the final checkpoint is chosen among candidates
    whose survival is within 2 pp of the best, preferring higher graze TP.
  * Saves out/policy_graze.pt (+ out/graze_norm.json, out/policy_graze_npz.npz) and
    out/train_v2_metrics.json / out/train_v2.log.  The checkpoint format is the same
    ``dodge_policy_v1`` as train.py, so infer_local.PolicyRunner / eval.PolicyAgent load
    it unchanged.

Usage:
    python dodge_model/train_v2.py --steps 450000 --rl-seconds 600
    python dodge_model/train_v2.py --quick     # smoke (~1 min)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import deque
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dodge_model.env import DodgeEnv, ACTION_NAMES, SURVIVE_REWARD, HIT_PENALTY  # noqa: E402
from dodge_model.expert import expert_action  # noqa: E402
from dodge_model import model as M  # noqa: E402
from dodge_model import train as T  # noqa: E402  (reuse BC collection / training helpers)
from dodge_model.eval import run_eval, aggregate, PolicyAgent  # noqa: E402

G = 43
ALL_PATTERNS = list(DodgeEnv(pattern=None, seed=0).pattern_names)
# Holdout: two original families, never used for BC / DAgger / RL or for selection.
HOLDOUT = ("spiral", "scythe")
TRAIN_PATTERNS = [p for p in ALL_PATTERNS if p not in HOLDOUT]
# 10 original + 5 GML-derived families (rabbick, clubs, bloxer, susie, hathy)
NEW_PATTERNS = ["rabbick", "clubs", "bloxer", "susie", "hathy"]
SEEN_PATTERNS = ["rabbick", "bloxer", "clubs"]          # recorded fights (area0/maze1, beforeclover/area4/maze2, area3)
ARCH = {"channels": [32, 48, 64, 64], "hidden": 160, "hidden2": 80}


# --------------------------------------------------------------------------- helpers
def _parse_boxes(spec: str):
    return T._parse_boxes(spec)


class ModelAgent:
    """In-memory greedy policy agent for eval.run_eval (no temp checkpoint)."""

    name = "policy"

    def __init__(self, model, device: str):
        self.model = model
        self.device = device
        self.params = model.count_params()
        self.arch = dict(model.arch)

    def act(self, obs_batch: np.ndarray, envs=None) -> List[int]:
        import torch
        with torch.no_grad():
            x = M.preprocess_obs(obs_batch, self.device)
            return [int(a) for a in self.model(x).argmax(dim=1).cpu().numpy().tolist()]


def eval_model(model, device: str, patterns: Sequence[str], seeds: Sequence[int],
               max_frames: int = 600, box_size=(86.0, 87.0)) -> Dict[str, Any]:
    model.eval()
    agent = ModelAgent(model, device)
    res = run_eval(agent, patterns=list(patterns), seeds=list(seeds), max_frames=max_frames, box_size=box_size)
    return aggregate(res)


def _fmt_agg(agg: Dict[str, Any]) -> str:
    o = agg["overall"]
    return ("surv=%.3f (%d/%d) frames=%.0f graze_tp=%.1f events=%.1f rate=%.3f"
            % (o["survival_rate"], o["survives"], o["n"], o["mean_frames"], o["mean_graze_tp"],
               o["mean_graze_events"], o["graze_rate"]))


# --------------------------------------------------------------------------- PPO + graze
def rl_finetune(model, ref_model, device: str, args, log, patterns: Sequence[str],
                out_dir: str, seed: int, save_cb) -> Dict[str, Any]:
    """PPO with a KL penalty to ``ref_model`` (BC/DAgger) and graze reward from the env.

    Envs cycle through ``patterns`` (balanced coverage); episodes auto-reset with fresh
    seeds.  Reward = env reward (survive +1/frame, hit -10, + graze_reward*TP).  The
    critic predicts return/100; advantages are normalised per iteration.
    """
    import torch
    import torch.distributions as D
    import torch.nn.functional as F

    torch.manual_seed(seed + 1234)
    torch.cuda.manual_seed_all(seed + 1234)
    rng = np.random.default_rng(seed + 4321)
    n_envs = int(args.rl_envs)
    Tlen = int(args.rl_rollout)
    pats = list(patterns)

    # envs are created lazily by _reset_env (pattern cycles through pats)
    envs: List[DodgeEnv] = []
    state = {"i": 0, "seed": int(args.rl_seed_start)}

    def _make_env(env_idx: int) -> DodgeEnv:
        p = pats[state["i"] % len(pats)]
        state["i"] += 1
        s = state["seed"]
        state["seed"] += 1
        env = DodgeEnv(pattern=p, seed=s, box_size=(86.0, 87.0), max_frames=args.max_frames,
                       graze_reward=args.rl_graze_reward)
        env.reset(seed=s, pattern=p)
        return env

    for i in range(n_envs):
        envs.append(_make_env(i))
    obs = np.stack([e._obs() for e in envs]).astype(np.float32)

    opt = torch.optim.Adam(model.parameters(), lr=args.rl_lr)
    ref_model.eval()
    best = {"score": -1e9, "state": None, "iter": 0, "metrics": None}
    ep_hist: deque = deque(maxlen=300)
    hist: List[Dict[str, Any]] = []
    t0 = time.time()
    it = 0
    total_steps = 0
    last_select_t = time.time()

    while (time.time() - t0) < args.rl_seconds:
        it += 1
        obs_buf = np.empty((Tlen, n_envs, 6, G, G), dtype=np.float32)
        act_buf = np.empty((Tlen, n_envs), dtype=np.int64)
        logp_buf = np.empty((Tlen, n_envs), dtype=np.float32)
        rew_buf = np.empty((Tlen, n_envs), dtype=np.float32)
        done_buf = np.empty((Tlen, n_envs), dtype=np.float32)
        val_buf = np.empty((Tlen, n_envs), dtype=np.float32)
        model.eval()
        with torch.no_grad():
            for t in range(Tlen):
                logits, value = model.forward_heads(torch.from_numpy(obs).to(device))
                dist = D.Categorical(logits=logits)
                act = dist.sample()
                obs_buf[t] = obs
                act_buf[t] = act.cpu().numpy()
                logp_buf[t] = dist.log_prob(act).cpu().numpy()
                val_buf[t] = value.cpu().numpy()
                acts = act.cpu().numpy()
                new_obs = []
                for i, e in enumerate(envs):
                    o, r, d, info = e.step(int(acts[i]))
                    rew_buf[t, i] = r
                    done_buf[t, i] = 1.0 if d else 0.0
                    if d:
                        g = info.get("graze") or e._graze_summary()
                        fin = info.get("final", info)
                        ep_hist.append({"timeout": bool(fin.get("timeout")), "hit": bool(fin.get("hit")),
                                        "frame": int(fin.get("frame", 0)), "reward": float(fin.get("episode_reward", 0.0)),
                                        "graze_tp": float(g["tp"]), "graze_events": int(g["events"]), "pattern": e.pattern_name})
                        envs[i] = _make_env(i)
                        o = envs[i]._obs()
                    new_obs.append(o)
                obs = np.stack(new_obs).astype(np.float32)
            _, last_val = model.forward_heads(torch.from_numpy(obs).to(device))
            last_val = last_val.cpu().numpy()

        # GAE
        adv = np.zeros((Tlen, n_envs), dtype=np.float32)
        lastgaelam = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(Tlen)):
            nonterm = 1.0 - done_buf[t]
            nextval = last_val if t == Tlen - 1 else val_buf[t + 1]
            delta = rew_buf[t] + args.rl_gamma * nextval * nonterm - val_buf[t]
            lastgaelam = delta + args.rl_gamma * args.rl_lam * nonterm * lastgaelam
            adv[t] = lastgaelam
        ret = adv + val_buf

        b_obs = torch.from_numpy(obs_buf.reshape(-1, 6, G, G))
        b_act = torch.from_numpy(act_buf.reshape(-1))
        b_logp = torch.from_numpy(logp_buf.reshape(-1))
        b_adv = torch.from_numpy(adv.reshape(-1))
        b_ret = torch.from_numpy(ret.reshape(-1)) / 100.0
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        N = b_obs.shape[0]
        model.train()
        pg_sum = vl_sum = ent_sum = kl_sum = refkl_sum = 0.0
        nb = 0
        for _ in range(int(args.rl_epochs)):
            perm = torch.randperm(N)
            for s in range(0, N, int(args.rl_minibatch)):
                idx = perm[s:s + int(args.rl_minibatch)]
                ob = b_obs[idx].to(device)
                logits, value = model.forward_heads(ob, detach_value=True)
                dist = D.Categorical(logits=logits)
                newlogp = dist.log_prob(b_act[idx].to(device))
                entropy = dist.entropy().mean()
                ratio = (newlogp - b_logp[idx].to(device)).exp()
                a = b_adv[idx].to(device)
                r_t = b_ret[idx].to(device)
                pg_loss = torch.max(-a * ratio, -a * ratio.clamp(1.0 - args.rl_clip, 1.0 + args.rl_clip)).mean()
                v_loss = 0.5 * ((value - r_t) ** 2).mean()
                with torch.no_grad():
                    ref_logits, _ = ref_model.forward_heads(ob)
                logp_all = F.log_softmax(logits, dim=-1)
                ref_logp = F.log_softmax(ref_logits, dim=-1)
                kl_ref = (logp_all.exp() * (logp_all - ref_logp)).sum(dim=-1).mean()
                loss = pg_loss - args.rl_ent * entropy + 0.5 * v_loss + args.rl_kl * kl_ref
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    kl = (b_logp[idx].to(device) - newlogp).mean().item()
                pg_sum += float(pg_loss.item())
                vl_sum += float(v_loss.item())
                ent_sum += float(entropy.item())
                kl_sum += kl
                refkl_sum += float(kl_ref.item())
                nb += 1
        total_steps += Tlen * n_envs

        # ---- recent episode stats (window includes the new episodes from this iteration)
        recent = list(ep_hist)
        if recent:
            surv = float(np.mean([e["timeout"] for e in recent]))
            mf = float(np.mean([e["frame"] for e in recent]))
            mret = float(np.mean([e["reward"] for e in recent]))
            mgtp = float(np.mean([e["graze_tp"] for e in recent]))
            mgf = float(np.mean([e["frame"] for e in recent if e["hit"]])) if any(e["hit"] for e in recent) else 0.0
            # per-pattern survival in the recent window (only patterns with >=3 episodes)
            byp: Dict[str, List[int]] = {}
            for e in recent:
                byp.setdefault(e["pattern"], []).append(int(e["timeout"]))
            pstr = " ".join("%s=%.2f" % (p[:5], np.mean(v)) for p, v in sorted(byp.items()) if len(v) >= 3)
            pat = ""
        else:
            surv = mret = mgtp = mf = mgf = 0.0
            pstr = ""
        rec = {"iteration": it, "steps": total_steps, "recent_episodes": len(recent), "recent_survival": round(surv, 3),
               "recent_mean_frames": round(mf, 1), "recent_mean_return": round(mret, 1), "recent_mean_graze_tp": round(mgtp, 1),
               "recent_mean_death_frame": round(mgf, 1), "pg_loss": round(pg_sum / max(nb, 1), 4),
               "v_loss": round(vl_sum / max(nb, 1), 4), "entropy": round(ent_sum / max(nb, 1), 4),
               "kl": round(kl_sum / max(nb, 1), 5), "ref_kl": round(refkl_sum / max(nb, 1), 5),
               "elapsed": round(time.time() - t0, 1)}
        hist.append(rec)
        msg = ("[rl] it=%d steps=%d eps=%d surv=%.2f frames=%.0f ret=%.1f graze_tp=%.1f death_f=%.0f  kl=%.4f ref_kl=%.4f ent=%.3f (%.0fs) %s"
               % (it, total_steps, len(recent), surv, mf, mret, mgtp, mgf, rec["kl"], rec["ref_kl"], rec["entropy"],
                  rec["elapsed"], pstr))
        print(msg, flush=True)
        log(msg)

        # ---- periodic selection on train-pattern validation seeds (no holdout!)
        if (it % max(1, int(args.rl_select_every)) == 0) or (time.time() - t0) >= args.rl_seconds:
            model.eval()
            agg = eval_model(model, device, pats, list(range(args.select_seed_start, args.select_seed_start + args.select_seeds)),
                             max_frames=args.max_frames)
            o = agg["overall"]
            save_cb(os.path.join(out_dir, "policy_graze_rl_last.pt"), {"stage": "rl", "iteration": it,
                                                                       "select_survival": o["survival_rate"],
                                                                       "select_graze_tp": o["mean_graze_tp"]})
            # candidate score: survival first, graze as a tie-breaker / bonus
            score = o["survival_rate"] + args.rl_select_graze_weight * (o["mean_graze_tp"] / 100.0)
            msg = ("[rl-select] it=%d %s score=%.3f (best %.3f @it%d)"
                   % (it, _fmt_agg(agg), score, best["score"], best["iter"]))
            print(msg, flush=True)
            log(msg)
            hist[-1]["select"] = {"survival": o["survival_rate"], "mean_frames": o["mean_frames"],
                                  "graze_tp": o["mean_graze_tp"], "graze_events": o["mean_graze_events"],
                                  "graze_rate": o["graze_rate"], "score": score}
            if score > best["score"]:
                best = {"score": score, "state": T._snapshot(model), "iter": it,
                        "metrics": {"survival": o["survival_rate"], "mean_frames": o["mean_frames"],
                                    "graze_tp": o["mean_graze_tp"], "graze_events": o["mean_graze_events"],
                                    "graze_rate": o["graze_rate"]}}
                save_cb(os.path.join(out_dir, "policy_graze_rl_best.pt"),
                        {"stage": "rl_best", "iteration": it, "select_survival": o["survival_rate"],
                         "select_graze_tp": o["mean_graze_tp"], "score": score})
                print("[rl-select] saved new best (it=%d)" % it, flush=True)

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return {"iterations": it, "steps": total_steps, "history": hist, "best": best,
            "elapsed": time.time() - t0, "final_recent_survival": hist[-1]["recent_survival"] if hist else 0.0}


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train graze-aware dodge policy: BC -> DAgger -> PPO(KL)+graze")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "out"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=450000, help="BC transitions to collect")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--explore", type=float, default=0.06)
    ap.add_argument("--boxes", default="86x87:0.75,149x149:0.25")
    ap.add_argument("--val-seeds", type=int, default=2)
    ap.add_argument("--val-seed-start", type=int, default=5000)
    ap.add_argument("--hflip", type=float, default=0.5)
    ap.add_argument("--vflip", type=float, default=0.5)
    ap.add_argument("--label-smoothing", type=float, default=0.01)
    ap.add_argument("--early-stop", type=int, default=3)
    ap.add_argument("--min-epochs", type=int, default=2)
    ap.add_argument("--time-budget", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--keep-all", action="store_true", default=True, help="keep expert-death episodes in BC data")
    ap.add_argument("--dagger-episodes", type=int, default=91, help="DAgger episodes (0=off); rounded down to full pattern sweeps")
    ap.add_argument("--dagger-epochs", type=int, default=2)
    ap.add_argument("--dagger-lr", type=float, default=3e-4)
    ap.add_argument("--dagger-seed-start", type=int, default=7000)
    ap.add_argument("--rl-seconds", type=float, default=600.0)
    ap.add_argument("--rl-envs", type=int, default=48)
    ap.add_argument("--rl-rollout", type=int, default=128)
    ap.add_argument("--rl-epochs", type=int, default=4)
    ap.add_argument("--rl-minibatch", type=int, default=1024)
    ap.add_argument("--rl-lr", type=float, default=1e-4)
    ap.add_argument("--rl-ent", type=float, default=0.005)
    ap.add_argument("--rl-kl", type=float, default=0.15, help="KL(pi||BC) penalty coefficient")
    ap.add_argument("--rl-clip", type=float, default=0.2)
    ap.add_argument("--rl-gamma", type=float, default=0.99)
    ap.add_argument("--rl-lam", type=float, default=0.95)
    ap.add_argument("--rl-graze-reward", type=float, default=0.15, help="reward per TP point (env graze_reward)")
    ap.add_argument("--rl-select-every", type=int, default=8)
    ap.add_argument("--rl-select-graze-weight", type=float, default=0.04)
    ap.add_argument("--rl-seed-start", type=int, default=20000)
    ap.add_argument("--select-seeds", type=int, default=3)
    ap.add_argument("--select-seed-start", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args(argv)

    if args.quick:
        args.steps = 12000
        args.epochs = 2
        args.min_epochs = 1
        args.early_stop = 2
        args.boxes = "86x87:1.0"
        args.val_seeds = 1
        args.dagger_episodes = 0
        args.rl_seconds = 20.0
        args.rl_envs = 16
        args.rl_rollout = 64
        args.rl_epochs = 2
        args.rl_minibatch = 256
        args.rl_select_every = 2
        args.select_seeds = 1
        args.batch_size = 256

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_v2.log")
    log_f = open(log_path, "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = "[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg)
        log_f.write(line + "\n")
        log_f.flush()

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(args.seed + 17)
    t_start = time.time()
    head = ("=== dodge train_v2 start %s | quick=%s device=%s torch=%s | steps=%d epochs=%d boxes=%s | "
            "TRAIN=%s | HOLDOUT=%s ===" % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), args.quick, device,
                                           torch.__version__, args.steps, args.epochs, args.boxes, TRAIN_PATTERNS, list(HOLDOUT)))
    print(head, flush=True)
    log(head)
    if str(device).startswith("cuda"):
        msg = "GPU: %s (%.1f GB)" % (torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2 ** 30)
        print(msg, flush=True)
        log(msg)
    metrics: Dict[str, Any] = {"args": {k: v for k, v in vars(args).items()}, "torch": torch.__version__, "device": str(device),
                               "gpu": torch.cuda.get_device_name(0) if str(device).startswith("cuda") else None,
                               "format": "dodge_train_v2", "start": head, "train_patterns": TRAIN_PATTERNS,
                               "holdout": list(HOLDOUT)}
    patterns = TRAIN_PATTERNS

    # ---------------------------------------------------------------- BC data
    t0 = time.time()
    boxes = _parse_boxes(args.boxes)
    msg = "collecting BC data: expert rollouts on %d patterns, target %d frames, explore=%.2f, boxes=%s, keep_all=%s" % (
        len(patterns), args.steps, args.explore, args.boxes, args.keep_all)
    print(msg, flush=True)
    log(msg)
    bc = T.collect_expert_data(patterns, args.steps, args.seed * 1000, args.explore, boxes, rng,
                               max_frames=args.max_frames, keep_all=args.keep_all,
                               cap=int(args.steps * 1.15) + 10, label="bc")
    data = {"obs": bc["obs"], "labels": bc["labels"]}
    metrics["bc_collection"] = bc["stats"]
    vcap = len(patterns) * args.val_seeds * args.max_frames
    val_raw = T.collect_expert_data(patterns, vcap, args.val_seed_start, 0.0, [((86.0, 87.0), 1.0)], rng,
                                    max_frames=args.max_frames, cap=vcap, label="val")
    val = {"obs": val_raw["obs"], "labels": val_raw["labels"]}
    metrics["val_collection"] = val_raw["stats"]
    msg = "data collection done in %.1fs: BC %d frames, val %d frames" % (time.time() - t0, len(data["labels"]), len(val["labels"]))
    print(msg, flush=True)
    log(msg)
    cnt = np.bincount(np.asarray(data["labels"]), minlength=9)
    log("label distribution: " + " ".join("%s=%d" % (ACTION_NAMES[i], int(cnt[i])) for i in range(9)))
    metrics["label_counts"] = {ACTION_NAMES[i]: int(cnt[i]) for i in range(9)}

    # ---------------------------------------------------------------- model
    model = M.build_model(ARCH, device=device)
    sub = np.asarray(data["obs"][:: max(1, len(data["labels"]) // 20000)])
    dec = T.decode_batch(sub)
    mean = dec.mean(axis=(0, 2, 3))
    std = dec.std(axis=(0, 2, 3))
    model.set_norm(mean, std)
    msg = "obs norm mean=%s std=%s" % (np.round(mean, 4).tolist(), np.round(std, 4).tolist())
    print(msg, flush=True)
    log(msg)
    params = model.count_params()
    msg = "model params=%d arch=%s" % (params, model.arch)
    print(msg, flush=True)
    log(msg)

    def save_ckpt(path: str, meta_extra: Optional[Dict[str, Any]] = None) -> None:
        meta = {"obs_shape": [6, G, G], "action_names": list(ACTION_NAMES), "params": params,
                "arch": dict(model.arch), "quick": args.quick, "seed": args.seed,
                "obs_mean": [float(v) for v in mean], "obs_std": [float(v) for v in std],
                "torch": torch.__version__, "device": str(device), "train_patterns": list(TRAIN_PATTERNS),
                "holdout": list(HOLDOUT), "graze": "obj_grazebox/scr_tensionheal, 50x50 heart mask", "obs_format": "dodge_model.env (6,43,43)"}
        if meta_extra:
            meta.update(meta_extra)
        M.save_checkpoint(model, path, meta)
        M.save_norm_json(model, os.path.join(args.out_dir, "graze_norm.json"),
                         {"meta": meta_extra or {}, "obs_mean": meta["obs_mean"], "obs_std": meta["obs_std"],
                          "arch": dict(model.arch), "action_names": list(ACTION_NAMES), "obs_shape": [6, G, G]})
        M.export_numpy(model, os.path.join(args.out_dir, "policy_graze_npz.npz"), meta)

    # ---------------------------------------------------------------- BC
    t_bc = time.time()
    bc_metrics = T.train_bc(model, data, val, args, device, log)
    metrics["bc"] = bc_metrics
    save_ckpt(os.path.join(args.out_dir, "policy_graze_bc.pt"),
              {"stage": "bc", "val_acc": bc_metrics["best_val_acc"], "steps": len(data["labels"]),
               "epochs": bc_metrics["trained_epochs"]})
    msg = "BC done in %.1fs: best val_acc=%.4f (epoch %d)" % (time.time() - t_bc, bc_metrics["best_val_acc"], bc_metrics["best_epoch"])
    print(msg, flush=True)
    log(msg)

    # ---------------------------------------------------------------- DAgger
    bc_best_path = os.path.join(args.out_dir, "policy_graze_bc.pt")
    best_is_dagger = False
    if args.dagger_episodes > 0:
        try:
            t_d = time.time()
            n_seeds = max(1, int(args.dagger_episodes) // len(patterns))
            dag = T.collect_dagger(model, device, patterns, n_seeds, args.dagger_seed_start, box=(86.0, 87.0), max_frames=args.max_frames)
            metrics["dagger_collection"] = dag["stats"]
            all_obs = np.concatenate([np.asarray(data["obs"]), dag["obs"]], axis=0)
            all_lab = np.concatenate([np.asarray(data["labels"]), dag["labels"]], axis=0)
            dag_metrics = T.train_bc(model, {"obs": all_obs, "labels": all_lab}, val, args, device, log,
                                     epochs=args.dagger_epochs, lr=args.dagger_lr, tag="dagger", start_epoch=bc_metrics["trained_epochs"])
            metrics["dagger"] = dag_metrics
            save_ckpt(os.path.join(args.out_dir, "policy_graze_dagger.pt"),
                      {"stage": "dagger", "val_acc": dag_metrics["best_val_acc"], "steps": len(all_lab),
                       "epochs": dag_metrics["trained_epochs"] + bc_metrics["trained_epochs"]})
            msg = "DAgger done in %.1fs: best val_acc=%.4f" % (time.time() - t_d, dag_metrics["best_val_acc"])
            print(msg, flush=True)
            log(msg)
            if dag_metrics["best_val_acc"] >= bc_metrics["best_val_acc"]:
                bc_best_path = os.path.join(args.out_dir, "policy_graze_dagger.pt")
                best_is_dagger = True
        except Exception as e:
            msg = "DAgger failed (%r); keeping BC model" % (e,)
            print(msg, flush=True)
            log(msg + "\n" + traceback.format_exc())
    metrics["bc_best_path"] = bc_best_path

    # ---------------------------------------------------------------- evaluate BC/DAgger on selection seeds
    sel_seeds = list(range(args.select_seed_start, args.select_seed_start + args.select_seeds))
    model.load_state_dict(torch.load(bc_best_path, map_location=device, weights_only=False)["state_dict"])
    model.eval()
    pre_agg = eval_model(model, device, patterns, sel_seeds, max_frames=args.max_frames)
    msg = "[select] pre-RL (%s) %s" % (os.path.basename(bc_best_path), _fmt_agg(pre_agg))
    print(msg, flush=True)
    log(msg)
    metrics["pre_rl"] = {"path": bc_best_path, "aggregate": pre_agg}

    # ---------------------------------------------------------------- RL
    rl_metrics: Dict[str, Any] = {"iterations": 0, "steps": 0, "history": []}
    rl_best_path = None
    if args.rl_seconds > 0:
        try:
            t_p = time.time()
            ref_model = M.build_model(ARCH, device=device)
            ref_model.load_state_dict(model.state_dict())
            ref_model.eval()
            # save_cb writes the *current* model weights (RL best / last)
            rl_metrics = rl_finetune(model, ref_model, device, args, log, patterns, args.out_dir, args.seed, save_ckpt)
            rl_best_path = os.path.join(args.out_dir, "policy_graze_rl_best.pt")
            msg = ("RL done in %.1fs: %d iterations, %d steps, best select %.3f @it%d, last recent survival=%.2f"
                   % (time.time() - t_p, rl_metrics["iterations"], rl_metrics["steps"], rl_metrics["best"]["score"],
                      rl_metrics["best"]["iter"], rl_metrics["final_recent_survival"]))
            print(msg, flush=True)
            log(msg)
        except Exception as e:
            msg = "RL failed (%r); keeping BC/DAgger model" % (e,)
            print(msg, flush=True)
            log(msg + "\n" + traceback.format_exc())
    metrics["rl"] = {k: v for k, v in rl_metrics.items() if k not in ("history", "best")}
    metrics["rl"]["best"] = {k: v for k, v in (rl_metrics.get("best") or {}).items() if k != "state"}
    metrics["rl"]["history"] = rl_metrics.get("history", [])

    # ---------------------------------------------------------------- pick final model
    candidates: List[tuple] = [("bc_dagger", bc_best_path)]
    if rl_best_path and os.path.exists(rl_best_path):
        candidates.append(("rl_best", rl_best_path))
    rl_last_path = os.path.join(args.out_dir, "policy_graze_rl_last.pt")
    if os.path.exists(rl_last_path):
        candidates.append(("rl_last", rl_last_path))
    cand_eval: Dict[str, Dict[str, Any]] = {}
    for name, path in candidates:
        model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["state_dict"])
        model.eval()
        agg = eval_model(model, device, patterns, sel_seeds, max_frames=args.max_frames)
        cand_eval[name] = {"path": path, "aggregate": agg}
        msg = "[select] candidate %-8s %s" % (name, _fmt_agg(agg))
        print(msg, flush=True)
        log(msg)
    best_surv = max(c["aggregate"]["overall"]["survival_rate"] for c in cand_eval.values())
    eligible = [n for n, c in cand_eval.items()
                if c["aggregate"]["overall"]["survival_rate"] >= best_surv - 0.02]
    chosen = max(eligible, key=lambda n: (cand_eval[n]["aggregate"]["overall"]["mean_graze_tp"],
                                          cand_eval[n]["aggregate"]["overall"]["survival_rate"]))
    metrics["selection"] = {"seeds": sel_seeds, "candidates": {n: {"path": c["path"], "overall": c["aggregate"]["overall"]}
                                                               for n, c in cand_eval.items()},
                            "best_survival": best_surv, "eligible": eligible, "chosen": chosen}
    chosen_path = cand_eval[chosen]["path"]
    model.load_state_dict(torch.load(chosen_path, map_location=device, weights_only=False)["state_dict"])
    model.eval()
    final_meta = {"stage": "final:" + chosen, "chosen": chosen, "candidate_paths": {n: c["path"] for n, c in cand_eval.items()},
                  "val_acc": bc_metrics["best_val_acc"], "bc_val_acc": bc_metrics["best_val_acc"],
                  "bc_steps": len(data["labels"]), "steps": len(data["labels"]),
                  "epochs": bc_metrics["trained_epochs"] + (metrics.get("dagger", {}) or {}).get("trained_epochs", 0),
                  "dagger_frames": metrics.get("dagger_collection", {}).get("frames", 0),
                  "rl_iterations": rl_metrics.get("iterations", 0), "rl_steps": rl_metrics.get("steps", 0),
                  "rl_graze_reward": args.rl_graze_reward,
                  "select_survival": cand_eval[chosen]["aggregate"]["overall"]["survival_rate"],
                  "select_mean_frames": cand_eval[chosen]["aggregate"]["overall"]["mean_frames"],
                  "select_graze_tp": cand_eval[chosen]["aggregate"]["overall"]["mean_graze_tp"],
                  "select_seeds": sel_seeds, "params": params, "arch": dict(model.arch),
                  "action_names": list(ACTION_NAMES), "obs_shape": [6, G, G],
                  "obs_mean": [float(v) for v in mean], "obs_std": [float(v) for v in std],
                  "torch": torch.__version__, "device": str(device),
                  "train_patterns": list(TRAIN_PATTERNS), "holdout": list(HOLDOUT)}
    M.save_checkpoint(model, os.path.join(args.out_dir, "policy_graze.pt"), final_meta)
    M.save_norm_json(model, os.path.join(args.out_dir, "graze_norm.json"),
                     {"meta": final_meta, "obs_mean": final_meta["obs_mean"], "obs_std": final_meta["obs_std"],
                      "arch": dict(model.arch), "action_names": list(ACTION_NAMES), "obs_shape": [6, G, G]})
    M.export_numpy(model, os.path.join(args.out_dir, "policy_graze_npz.npz"), final_meta)
    metrics["final"] = final_meta
    metrics["wall_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(args.out_dir, "train_v2_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    final_msg = ("=== dodge train_v2 done in %.1fs | chosen=%s | final -> %s | select survival=%.3f mean_frames=%.1f graze_tp=%.1f ==="
                 % (metrics["wall_seconds"], chosen, os.path.join(args.out_dir, "policy_graze.pt"),
                    cand_eval[chosen]["aggregate"]["overall"]["survival_rate"],
                    cand_eval[chosen]["aggregate"]["overall"]["mean_frames"],
                    cand_eval[chosen]["aggregate"]["overall"]["mean_graze_tp"]))
    print(final_msg, flush=True)
    log(final_msg)
    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
