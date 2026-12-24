"""train.py -- behavior cloning (+ optional DAgger / PPO) for the dodge policy.

Pipeline
--------
1. BC data: roll the expert planner (`expert.expert_action`) through `DodgeEnv`
   on every pattern x many seeds, with a little random-action exploration for
   state coverage.  Episodes in which the expert dies are dropped (label noise),
   except in --keep-all mode.  Obs are stored as 4-channel uint8 (ch0,1,2,3);
   the constant x/y ramps ch4/ch5 are rebuilt when decoding.
2. Trainer: conv policy (model.DodgePolicy) + cross-entropy, horizontal/vertical
   flip augmentation (with the matching action mirror), cosine LR, validation
   accuracy on held-out seeds, early stop, best-checkpoint saving.
3. Optional DAgger round: roll the trained policy, label visited states with the
   expert, fine-tune on the combined data.
4. Optional short PPO fine-tune in the env (reward +1/frame, -10 on hit).
5. Pick the best of {BC(+DAgger), PPO} on a small validation eval; write
   out/policy.pt (checkpoint: arch + state_dict + meta), out/norm.json,
   out/policy_npz.npz (numpy export), out/policy_bc.pt, out/policy_ppo.pt,
   out/metrics.json / out/train.log.

Usage
-----
    python dodge_model/train.py --quick          # ~seconds, CPU-friendly smoke
    python dodge_model/train.py                  # real run (V100): 300k transitions, 10 epochs
    python dodge_model/train.py --resume         # warm-start from out/policy.pt

The script is deterministic given --seed (CUDA atomics may introduce tiny
non-determinism); it prints progress and can be stopped cleanly with Ctrl+C
after any epoch (best checkpoint is already on disk).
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

from dodge_model.env import DodgeEnv, ACTION_NAMES  # noqa: E402
from dodge_model.expert import expert_action  # noqa: E402
from dodge_model import model as M  # noqa: E402

G = 43
ALL_PATTERNS = list(DodgeEnv(pattern=None, seed=0).pattern_names)

# action mirrors for data augmentation (indices == env.ACTION_NAMES)
HFLIP = np.array([0, 2, 1, 3, 4, 6, 5, 8, 7], dtype=np.int64)   # left<->right
VFLIP = np.array([0, 1, 2, 4, 3, 7, 8, 5, 6], dtype=np.int64)   # up<->down


def _ramps(grid: int = G):
    r = (2.0 * (np.arange(grid, dtype=np.float32) + 0.5) / grid - 1.0).astype(np.float32)
    rx = np.broadcast_to(r[None, :], (grid, grid)).copy()
    ry = np.broadcast_to(r[:, None], (grid, grid)).copy()
    return rx, ry


_RAMP_X, _RAMP_Y = _ramps()


# --------------------------------------------------------------------------- #
# obs (de)serialization
# --------------------------------------------------------------------------- #
def encode_obs(obs: np.ndarray) -> np.ndarray:
    """float32 (6,43,43) raw obs -> uint8 (4,43,43): ch0..ch3 quantized."""
    o = np.empty((4, G, G), dtype=np.uint8)
    o[0] = obs[0] > 0.5
    o[1] = np.rint((np.clip(obs[1], -1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)
    o[2] = np.rint((np.clip(obs[2], -1.0, 1.0) + 1.0) * 127.5).astype(np.uint8)
    o[3] = np.rint(np.clip(obs[3], 0.0, 1.0) * 255.0).astype(np.uint8)
    return o


def decode_batch(u8: np.ndarray, hflip: Optional[np.ndarray] = None,
                 vflip: Optional[np.ndarray] = None) -> np.ndarray:
    """uint8 (B,4,43,43) -> float32 (B,6,43,43) raw obs, with optional flips."""
    b = u8.shape[0]
    x = np.empty((b, 6, G, G), dtype=np.float32)
    x[:, 0] = (u8[:, 0] > 0).astype(np.float32)
    x[:, 1] = u8[:, 1].astype(np.float32) * (2.0 / 255.0) - 1.0
    x[:, 2] = u8[:, 2].astype(np.float32) * (2.0 / 255.0) - 1.0
    x[:, 3] = u8[:, 3].astype(np.float32) * (1.0 / 255.0)
    if hflip is not None:
        idx = np.nonzero(hflip)[0]
        if len(idx):
            x[idx, 0] = x[idx, 0][:, :, ::-1]
            x[idx, 3] = x[idx, 3][:, :, ::-1]
            x[idx, 1] = -x[idx, 1]
    if vflip is not None:
        idx = np.nonzero(vflip)[0]
        if len(idx):
            x[idx, 0] = x[idx, 0][:, ::-1, :]
            x[idx, 3] = x[idx, 3][:, ::-1, :]
            x[idx, 2] = -x[idx, 2]
    x[:, 4] = _RAMP_X
    x[:, 5] = _RAMP_Y
    return x


def _parse_boxes(spec: str) -> List[tuple]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        size, prob = part.split(":")
        w, h = size.lower().split("x")
        out.append(((float(w), float(h)), float(prob)))
    tot = sum(p for _, p in out)
    return [(box, p / tot) for box, p in out]


def _episode_stats():
    return {"episodes": 0, "kept": 0, "dropped_expert_death": 0, "frames": 0,
            "by_pattern": {p: 0 for p in ALL_PATTERNS}, "by_box": {}}


# --------------------------------------------------------------------------- #
# expert data collection
# --------------------------------------------------------------------------- #
def collect_expert_data(patterns: Sequence[str], target_steps: int, seed_start: int,
                        explore: float, boxes: Sequence, rng: np.random.Generator,
                        max_frames: int = 600, keep_all: bool = False,
                        cap: Optional[int] = None, label: str = "bc",
                        verbose: bool = True) -> Dict[str, Any]:
    """Roll the expert; returns dict with uint8 obs array, labels, stats."""
    cap = int(cap or target_steps)
    data = np.empty((cap, 4, G, G), dtype=np.uint8)
    labels = np.empty((cap,), dtype=np.int64)
    n = 0
    stats = _episode_stats()
    t0 = time.time()
    seed = seed_start
    box_vals = [b for b, _ in boxes]
    box_probs = np.array([p for _, p in boxes], dtype=np.float64)
    while n < target_steps:
        for p in patterns:
            if n >= target_steps:
                break
            box = box_vals[int(rng.choice(len(box_vals), p=box_probs))] if len(box_vals) > 1 else box_vals[0]
            env = DodgeEnv(pattern=p, seed=0, box_size=box, max_frames=max_frames)
            obs = env.reset(seed=seed, pattern=p)
            ep_obs: List[np.ndarray] = []
            ep_lab: List[int] = []
            while True:
                lab = int(expert_action(env.get_state()))
                ep_obs.append(encode_obs(obs))
                ep_lab.append(lab)
                # exploration: occasional random action for state coverage (label stays expert)
                a = lab if (explore <= 0.0 or rng.random() >= explore) else int(rng.integers(0, 9))
                obs, r, d, info = env.step(a)
                if d:
                    hit = bool(info.get("hit"))
                    break
            stats["episodes"] += 1
            if hit and not keep_all:
                stats["dropped_expert_death"] += 1
                continue
            k = len(ep_obs)
            if n + k > cap:  # never overflow the preallocated buffer
                k = cap - n
                ep_obs = ep_obs[:k]
                ep_lab = ep_lab[:k]
            if k <= 0:
                break
            data[n:n + k] = np.stack(ep_obs)
            labels[n:n + k] = np.asarray(ep_lab, dtype=np.int64)
            n += k
            stats["kept"] += 1
            stats["frames"] += k
            stats["by_pattern"][p] = stats["by_pattern"].get(p, 0) + k
            bk = "%gx%g" % (box[0], box[1])
            stats["by_box"][bk] = stats["by_box"].get(bk, 0) + k
        seed += 1
        if verbose and stats["episodes"] % 20 == 0:
            print("  [%s] episodes=%d kept=%d frames=%d dropped(expert died)=%d (%.0fs)"
                  % (label, stats["episodes"], stats["kept"], stats["frames"], stats["dropped_expert_death"], time.time() - t0), flush=True)
        if seed - seed_start > 5000:  # safety valve
            break
    stats["elapsed"] = time.time() - t0
    stats["seed_range"] = [seed_start, seed - 1]
    if verbose:
        print("  [%s] collected %d frames from %d episodes (%d dropped, expert death), %.1fs"
              % (label, n, stats["episodes"], stats["dropped_expert_death"], stats["elapsed"]), flush=True)
    return {"obs": data[:n], "labels": labels[:n], "stats": stats}


# --------------------------------------------------------------------------- #
# training helpers
# --------------------------------------------------------------------------- #
def _val_accuracy(model, val_obs: np.ndarray, val_lab: np.ndarray, device, batch: int = 1024) -> tuple:
    import torch
    import torch.nn.functional as F

    model.eval()
    tot = 0
    corr = 0
    loss_sum = 0.0
    with torch.no_grad():
        for s in range(0, len(val_lab), batch):
            x = torch.from_numpy(decode_batch(val_obs[s:s + batch])).to(device)
            y = torch.from_numpy(val_lab[s:s + batch]).to(device)
            logits = model(x)
            loss_sum += float(F.cross_entropy(logits, y, reduction="sum").item())
            corr += int((logits.argmax(1) == y).sum().item())
            tot += len(y)
    return corr / max(tot, 1), loss_sum / max(tot, 1)


def _snapshot(model) -> Dict[str, "torch.Tensor"]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_bc(model, data: Dict[str, Any], val: Dict[str, Any], args, device, log,
             epochs: Optional[int] = None, lr: Optional[float] = None,
             tag: str = "bc", start_epoch: int = 0) -> Dict[str, Any]:
    """Cross-entropy training with flip augmentation; returns best metrics/state."""
    import torch
    import torch.nn.functional as F

    epochs = int(epochs if epochs is not None else args.epochs)
    lr = float(lr if lr is not None else args.lr)
    obs, lab = data["obs"], data["labels"]
    vobs, vlab = val["obs"], val["labels"]
    n = len(lab)
    rng = np.random.default_rng(args.seed + 7919 + start_epoch * 131)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    bs = int(args.batch_size)
    best_acc = -1.0
    best_state = None
    best_epoch = -1
    best_loss = float("inf")
    history = []
    patience = 0
    t_train0 = time.time()
    epoch = 0
    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        perm = rng.permutation(n)
        loss_sum = 0.0
        corr = 0
        seen = 0
        t0 = time.time()
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            b = len(idx)
            hf = rng.random(b) < args.hflip
            vf = rng.random(b) < args.vflip
            x = torch.from_numpy(decode_batch(obs[idx], hf, vf)).to(device)
            y = lab[idx].copy()
            y[hf] = HFLIP[y[hf]]
            y[vf] = VFLIP[y[vf]]
            yt = torch.from_numpy(y).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, yt, label_smoothing=args.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.item()) * b
            corr += int((logits.argmax(1) == yt).sum().item())
            seen += b
        sched.step()
        train_loss = loss_sum / max(seen, 1)
        train_acc = corr / max(seen, 1)
        val_acc, val_loss = _val_accuracy(model, vobs, vlab, device)
        dt = time.time() - t0
        rec = {"tag": tag, "epoch": epoch + 1, "train_loss": round(train_loss, 4), "train_acc": round(train_acc, 4),
               "val_acc": round(val_acc, 4), "val_loss": round(val_loss, 4), "lr": round(sched.get_last_lr()[0], 6),
               "sec": round(dt, 1), "elapsed": round(time.time() - t_train0, 1)}
        history.append(rec)
        improved = val_acc > best_acc + 1e-5
        if improved:
            best_acc, best_loss = val_acc, val_loss
            best_state = _snapshot(model)
            best_epoch = epoch + 1
            patience = 0
        else:
            patience += 1
        msg = ("[%s] epoch %d/%d train_loss=%.4f train_acc=%.3f val_acc=%.3f val_loss=%.4f lr=%.2e (%.1fs)%s"
               % (tag, epoch + 1, start_epoch + epochs, train_loss, train_acc, val_acc, val_loss,
                  sched.get_last_lr()[0], dt, " *best*" if improved else ""))
        print(msg, flush=True)
        log(msg)
        if args.time_budget and (time.time() - t_train0) > args.time_budget:
            msg = "[%s] time budget (%ds) reached, stopping BC at epoch %d" % (tag, args.time_budget, epoch + 1)
            print(msg, flush=True)
            log(msg)
            break
        if patience >= args.early_stop and (epoch + 1 - start_epoch) >= args.min_epochs:
            msg = "[%s] early stop: no val improvement for %d epochs" % (tag, args.early_stop)
            print(msg, flush=True)
            log(msg)
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return {"best_val_acc": float(best_acc), "best_val_loss": float(best_loss), "best_epoch": int(best_epoch),
            "history": history, "trained_epochs": epoch - start_epoch + 1, "params": int(model.count_params())}


# --------------------------------------------------------------------------- #
# DAgger round
# --------------------------------------------------------------------------- #
def collect_dagger(model, device, patterns: Sequence[str], n_seeds: int, seed_start: int,
                   box, max_frames: int = 600, verbose: bool = True) -> Dict[str, Any]:
    """Roll the current policy; label every visited state with the expert."""
    import torch

    obs_list: List[np.ndarray] = []
    lab_list: List[int] = []
    returned: List[float] = []
    hits = 0
    t0 = time.time()
    for s in range(n_seeds):
        seed = seed_start + s
        envs = [DodgeEnv(pattern=p, seed=seed, box_size=box, max_frames=max_frames) for p in patterns]
        obs = [envs[i].reset(seed=seed, pattern=p) for i, p in enumerate(patterns)]
        active = list(range(len(envs)))
        frames = [0] * len(envs)
        ret = [0.0] * len(envs)
        model.eval()
        while active:
            obs_b = np.stack([obs[i] for i in active]).astype(np.float32)
            for k, i in enumerate(active):
                obs_list.append(encode_obs(obs_b[k]))
                lab_list.append(int(expert_action(envs[i].get_state())))
            with torch.no_grad():
                acts = model(torch.from_numpy(obs_b).to(device)).argmax(1).cpu().numpy()
            nxt = []
            for k, i in enumerate(active):
                o, r, d, info = envs[i].step(int(acts[k]))
                obs[i] = o
                frames[i] += 1
                ret[i] += r
                if d:
                    returned.append(ret[i])
                    if info.get("hit"):
                        hits += 1
                else:
                    nxt.append(i)
            active = nxt
    obs_arr = np.stack(obs_list, axis=0)
    lab_arr = np.asarray(lab_list, dtype=np.int64)
    stats = {"frames": int(len(lab_arr)), "episodes": len(returned), "policy_survives": len(returned) - hits,
             "policy_hits": hits, "mean_return": float(np.mean(returned)) if returned else 0.0,
             "elapsed": time.time() - t0, "seed_range": [seed_start, seed_start + n_seeds - 1]}
    if verbose:
        print("  [dagger] %d frames from %d episodes, policy survived %d/%d, mean return %.1f (%.1fs)"
              % (stats["frames"], stats["episodes"], stats["policy_survives"], stats["episodes"], stats["mean_return"], stats["elapsed"]), flush=True)
    return {"obs": obs_arr, "labels": lab_arr, "stats": stats}


# --------------------------------------------------------------------------- #
# PPO fine-tune
# --------------------------------------------------------------------------- #
def ppo_finetune(model, device, args, log, seed: Optional[int] = None) -> Dict[str, Any]:
    import torch
    import torch.distributions as D
    from dodge_model.env import VecDodgeEnv

    torch.manual_seed(int(args.seed if seed is None else seed) + 1234)
    rng = np.random.default_rng(int(args.seed if seed is None else seed) + 4321)
    n_envs = int(args.ppo_envs)
    T = int(args.ppo_rollout)
    vec = VecDodgeEnv(n_envs=n_envs, pattern=None, seed=int(args.seed) + 100, box_size=(86.0, 87.0),
                      max_frames=args.max_frames)
    obs = vec.reset(seed=int(args.seed) + 100).astype(np.float32)
    opt = torch.optim.Adam(model.parameters(), lr=args.ppo_lr)
    gamma, lam, clip = 0.99, 0.95, 0.2
    ent_coef, vf_coef = args.ppo_ent, 0.5
    ppo_epochs, minibatch = int(args.ppo_epochs), int(args.ppo_minibatch)
    t0 = time.time()
    it = 0
    total_steps = 0
    ep_hist = deque(maxlen=200)
    hist = []
    best_state = _snapshot(model)
    best_score = -1.0
    while (time.time() - t0) < args.ppo_seconds:
        it += 1
        obs_buf = np.empty((T, n_envs, 6, G, G), dtype=np.float32)
        act_buf = np.empty((T, n_envs), dtype=np.int64)
        logp_buf = np.empty((T, n_envs), dtype=np.float32)
        rew_buf = np.empty((T, n_envs), dtype=np.float32)
        done_buf = np.empty((T, n_envs), dtype=np.float32)
        val_buf = np.empty((T, n_envs), dtype=np.float32)
        model.eval()
        with torch.no_grad():
            for t in range(T):
                logits, value = model.forward_heads(torch.from_numpy(obs).to(device))
                dist = D.Categorical(logits=logits)
                act = dist.sample()
                obs_buf[t] = obs
                act_buf[t] = act.cpu().numpy()
                logp_buf[t] = dist.log_prob(act).cpu().numpy()
                val_buf[t] = value.cpu().numpy()
                obs, rew, dones, infos = vec.step(act.cpu().numpy())
                rew_buf[t] = rew
                done_buf[t] = dones.astype(np.float32)
                for i, info in enumerate(infos):
                    if dones[i]:
                        fin = info.get("final", info)
                        ep_hist.append({"hit": bool(fin.get("hit")), "timeout": bool(fin.get("timeout")),
                                        "frame": int(fin.get("frame", 0)),
                                        "reward": float(fin.get("episode_reward", 0.0))})
            _, last_val = model.forward_heads(torch.from_numpy(obs).to(device))
            last_val = last_val.cpu().numpy()
        # GAE
        adv = np.zeros((T, n_envs), dtype=np.float32)
        lastgaelam = np.zeros(n_envs, dtype=np.float32)
        for t in reversed(range(T)):
            nonterm = 1.0 - done_buf[t]
            nextval = last_val if t == T - 1 else val_buf[t + 1]
            delta = rew_buf[t] + gamma * nextval * nonterm - val_buf[t]
            lastgaelam = delta + gamma * lam * nonterm * lastgaelam
            adv[t] = lastgaelam
        ret = adv + val_buf

        b_obs = torch.from_numpy(obs_buf.reshape(-1, 6, G, G)).to(device)
        b_act = torch.from_numpy(act_buf.reshape(-1)).to(device)
        b_logp = torch.from_numpy(logp_buf.reshape(-1)).to(device)
        b_adv = torch.from_numpy(adv.reshape(-1))
        b_ret = torch.from_numpy(ret.reshape(-1))
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        # value targets are normalized returns (scale-free critic); critic sees detached h
        b_ret = (b_ret - b_ret.mean()) / (b_ret.std() + 1e-8)
        N = b_obs.shape[0]
        model.train()
        pg_sum = vl_sum = ent_sum = kl_sum = 0.0
        nb = 0
        for _ in range(ppo_epochs):
            perm = torch.randperm(N)
            for s in range(0, N, minibatch):
                idx = perm[s:s + minibatch]
                logits, value = model.forward_heads(b_obs[idx], detach_value=True)
                dist = D.Categorical(logits=logits)
                newlogp = dist.log_prob(b_act[idx])
                entropy = dist.entropy().mean()
                ratio = (newlogp - b_logp[idx]).exp()
                a = b_adv[idx].to(device)
                r = b_ret[idx].to(device)
                pg_loss = torch.max(-a * ratio, -a * ratio.clamp(1.0 - clip, 1.0 + clip)).mean()
                v_loss = 0.5 * ((value - r) ** 2).mean()
                loss = pg_loss - ent_coef * entropy + vf_coef * v_loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                opt.step()
                with torch.no_grad():
                    kl = (b_logp[idx] - newlogp).mean().item()
                pg_sum += float(pg_loss.item())
                vl_sum += float(v_loss.item())
                ent_sum += float(entropy.item())
                kl_sum += kl
                nb += 1
        total_steps += T * n_envs
        model.eval()
        if len(ep_hist) > 0:
            frames = np.array([e["frame"] for e in ep_hist], dtype=np.float32)
            surv = float(np.mean([e["timeout"] for e in ep_hist]))
            mret = float(np.mean([e["reward"] for e in ep_hist]))
            mframe = float(frames.mean())
        else:
            surv = mret = mframe = 0.0
        rec = {"iteration": it, "steps": total_steps, "recent_episodes": len(ep_hist), "recent_survival": round(surv, 3),
               "recent_mean_frames": round(mframe, 1), "recent_mean_return": round(mret, 1),
               "pg_loss": round(pg_sum / max(nb, 1), 4), "v_loss": round(vl_sum / max(nb, 1), 4),
               "entropy": round(ent_sum / max(nb, 1), 4), "kl": round(kl_sum / max(nb, 1), 5),
               "elapsed": round(time.time() - t0, 1)}
        hist.append(rec)
        msg = ("[ppo] it=%d steps=%d eps=%d survival(episodes)=%.2f mean_frames=%.0f mean_return=%.1f "
               "pg=%.4f v=%.3f ent=%.3f kl=%.4f (%.0fs)"
               % (it, total_steps, len(ep_hist), surv, mframe, mret, rec["pg_loss"], rec["v_loss"], rec["entropy"], rec["kl"], rec["elapsed"]))
        print(msg, flush=True)
        log(msg)
        if surv > best_score:
            best_score = surv
            best_state = _snapshot(model)
    if args.ppo_seconds <= 0:
        return {"iterations": 0, "steps": 0, "history": []}
    # keep the state with the best recent-episode survival (fallback: final state)
    model.load_state_dict(best_state)
    model.eval()
    return {"iterations": it, "steps": total_steps, "iterations_planned": None, "history": hist,
            "final_recent_survival": hist[-1]["recent_survival"] if hist else 0.0,
            "best_recent_survival": best_score, "elapsed": time.time() - t0}


# --------------------------------------------------------------------------- #
# script driver
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Train dodge policy: BC (+DAgger, +short PPO)")
    ap.add_argument("--out-dir", default=os.path.join(_HERE, "out"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300000, help="BC transitions to collect")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--explore", type=float, default=0.08)
    ap.add_argument("--boxes", default="86x87:0.8,149x149:0.2", help="box_size:prob,... for BC rollouts")
    ap.add_argument("--val-seeds", type=int, default=3, help="seeds per pattern for BC validation")
    ap.add_argument("--val-seed-start", type=int, default=5000)
    ap.add_argument("--hflip", type=float, default=0.5)
    ap.add_argument("--vflip", type=float, default=0.5)
    ap.add_argument("--label-smoothing", type=float, default=0.01)
    ap.add_argument("--early-stop", type=int, default=3)
    ap.add_argument("--min-epochs", type=int, default=2)
    ap.add_argument("--time-budget", type=int, default=0, help="seconds for the BC training loop (0=off)")
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--keep-all", action="store_true", help="keep episodes where the expert died")
    ap.add_argument("--cache-data", default="", help="prefix for .npy BC data cache (optional)")
    ap.add_argument("--resume", action="store_true", help="warm-start weights from out/policy.pt")
    ap.add_argument("--init-from", default="")
    ap.add_argument("--dagger-episodes", type=int, default=60, help="DAgger episodes (0=off)")
    ap.add_argument("--dagger-epochs", type=int, default=2)
    ap.add_argument("--dagger-lr", type=float, default=3e-4)
    ap.add_argument("--dagger-seed-start", type=int, default=7000)
    ap.add_argument("--ppo-seconds", type=float, default=150.0, help="wall-clock budget of the PPO fine-tune (0=off)")
    ap.add_argument("--ppo-envs", type=int, default=32)
    ap.add_argument("--ppo-rollout", type=int, default=128)
    ap.add_argument("--ppo-epochs", type=int, default=4)
    ap.add_argument("--ppo-minibatch", type=int, default=512)
    ap.add_argument("--ppo-lr", type=float, default=1e-4)
    ap.add_argument("--ppo-ent", type=float, default=0.005)
    ap.add_argument("--ppo-seed", type=int, default=0)
    ap.add_argument("--select-seeds", type=int, default=4)
    ap.add_argument("--select-seed-start", type=int, default=100)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0=default)")
    ap.add_argument("--quick", action="store_true", help="tiny smoke run")
    args = ap.parse_args(argv)

    if args.quick:
        args.steps = min(args.steps, 6000)
        args.epochs = 3
        args.min_epochs = 1
        args.early_stop = 2
        args.boxes = "86x87:1.0"
        args.val_seeds = 1
        args.dagger_episodes = 0
        args.ppo_seconds = 0.0
        args.select_seeds = 1
        args.batch_size = 256

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train.log")
    log_f = open(log_path, "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = "[%s] %s" % (datetime.now().strftime("%H:%M:%S"), msg)
        log_f.write(line + "\n")
        log_f.flush()

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    rng = np.random.default_rng(args.seed + 17)
    t_start = time.time()
    head = ("=== dodge train start %s | quick=%s device=%s torch=%s | steps=%d epochs=%d lr=%g batch=%d boxes=%s explore=%g ==="
            % (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), args.quick, device,
               torch.__version__, args.steps, args.epochs, args.lr, args.batch_size, args.boxes, args.explore))
    print(head, flush=True)
    log(head)
    if device.type == "cuda":
        msg = "GPU: %s (%.1f GB)" % (torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory / 2 ** 30)
        print(msg, flush=True)
        log(msg)

    metrics: Dict[str, Any] = {"args": {k: v for k, v in vars(args).items()}, "torch": torch.__version__,
                               "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
                               "format": "dodge_train_v1", "start": head}

    # ---------------------------------------------------------------- data
    boxes = _parse_boxes(args.boxes)
    patterns = list(ALL_PATTERNS)
    t0 = time.time()
    cache_prefix = args.cache_data
    data = val = None
    if cache_prefix and os.path.exists(cache_prefix + "_obs.npy") and os.path.exists(cache_prefix + "_val_obs.npy"):
        data = {"obs": np.load(cache_prefix + "_obs.npy", mmap_mode="r"),
                "labels": np.load(cache_prefix + "_lab.npy")}
        val = {"obs": np.load(cache_prefix + "_val_obs.npy"), "labels": np.load(cache_prefix + "_val_lab.npy")}
        msg = "loaded BC data cache from %s (%d frames, val %d)" % (cache_prefix, len(data["labels"]), len(val["labels"]))
        print(msg, flush=True)
        log(msg)
    if data is None:
        msg = "collecting BC data: expert rollouts on %d patterns, target %d frames, explore=%.2f, boxes=%s" % (
            len(patterns), args.steps, args.explore, args.boxes)
        print(msg, flush=True)
        log(msg)
        bc = collect_expert_data(patterns, args.steps, args.seed * 1000, args.explore, boxes, rng,
                                 max_frames=args.max_frames, keep_all=args.keep_all,
                                 cap=int(args.steps * 1.15) + 10, label="bc")
        data = {"obs": bc["obs"], "labels": bc["labels"]}
        metrics["bc_collection"] = bc["stats"]
        vcap = len(patterns) * args.val_seeds * args.max_frames
        val_raw = collect_expert_data(patterns, vcap, args.val_seed_start, 0.0, [((86.0, 87.0), 1.0)], rng,
                                      max_frames=args.max_frames, cap=vcap, label="val")
        val = {"obs": val_raw["obs"], "labels": val_raw["labels"]}
        metrics["val_collection"] = val_raw["stats"]
        msg = "data collection done in %.1fs: BC %d frames, val %d frames" % (
            time.time() - t0, len(data["labels"]), len(val["labels"]))
        print(msg, flush=True)
        log(msg)
        if cache_prefix:
            np.save(cache_prefix + "_obs.npy", np.asarray(data["obs"]))
            np.save(cache_prefix + "_lab.npy", data["labels"])
            np.save(cache_prefix + "_val_obs.npy", np.asarray(val["obs"]))
            np.save(cache_prefix + "_val_lab.npy", val["labels"])
            msg = "saved BC data cache to %s" % cache_prefix
            print(msg, flush=True)
            log(msg)

    # label distribution
    cnt = np.bincount(np.asarray(data["labels"]), minlength=9)
    msg = "label distribution: " + " ".join("%s=%d" % (ACTION_NAMES[i], int(cnt[i])) for i in range(9))
    print(msg, flush=True)
    log(msg)
    metrics["label_counts"] = {ACTION_NAMES[i]: int(cnt[i]) for i in range(9)}

    # ---------------------------------------------------------------- model
    init_from = args.init_from
    if args.resume and not init_from:
        init_from = os.path.join(args.out_dir, "policy.pt")
    model = M.build_model(None, device=device)
    if init_from and os.path.exists(init_from):
        m2, _meta2 = M.load_policy(init_from, device=device)
        model.load_state_dict(m2.state_dict())
        msg = "warm-started weights from %s" % init_from
        print(msg, flush=True)
        log(msg)
    # channel normalization from the BC data (mean/std over all cells)
    sub = np.asarray(data["obs"][:: max(1, len(data["labels"]) // 20000)])
    dec = decode_batch(sub)
    mean = dec.mean(axis=(0, 2, 3))
    std = dec.std(axis=(0, 2, 3))
    # keep ramps un-normalized (mean 0, std ~0.577 -> leave as is is fine; clamp std)
    model.set_norm(mean, std)
    msg = "obs norm mean=%s std=%s" % (np.round(mean, 3).tolist(), np.round(std, 3).tolist())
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
                "torch": torch.__version__, "device": str(device)}
        if meta_extra:
            meta.update(meta_extra)
        M.save_checkpoint(model, path, meta)
        M.save_norm_json(model, os.path.join(args.out_dir, "norm.json"),
                         {"meta": meta_extra or {}})
        M.export_numpy(model, os.path.join(args.out_dir, "policy_npz.npz"), meta)

    # ---------------------------------------------------------------- BC
    t_bc = time.time()
    bc_metrics = train_bc(model, data, val, args, device, log)
    metrics["bc"] = bc_metrics
    save_ckpt(os.path.join(args.out_dir, "policy_bc.pt"), {"stage": "bc", "val_acc": bc_metrics["best_val_acc"],
                                                           "steps": len(data["labels"]), "epochs": bc_metrics["trained_epochs"]})
    msg = "BC done in %.1fs: best val_acc=%.4f (epoch %d)" % (time.time() - t_bc, bc_metrics["best_val_acc"], bc_metrics["best_epoch"])
    print(msg, flush=True)
    log(msg)

    # ---------------------------------------------------------------- DAgger
    if args.dagger_episodes > 0:
        try:
            t_d = time.time()
            n_seeds = max(1, int(args.dagger_episodes) // len(patterns))
            dag = collect_dagger(model, device, patterns, n_seeds, args.dagger_seed_start,
                                 box=(86.0, 87.0), max_frames=args.max_frames)
            metrics["dagger_collection"] = dag["stats"]
            all_obs = np.concatenate([np.asarray(data["obs"]), dag["obs"]], axis=0)
            all_lab = np.concatenate([np.asarray(data["labels"]), dag["labels"]], axis=0)
            dag_data = {"obs": all_obs, "labels": all_lab}
            dag_metrics = train_bc(model, dag_data, val, args, device, log,
                                   epochs=args.dagger_epochs, lr=args.dagger_lr, tag="dagger",
                                   start_epoch=bc_metrics["trained_epochs"])
            metrics["dagger"] = dag_metrics
            save_ckpt(os.path.join(args.out_dir, "policy_dagger.pt"),
                      {"stage": "dagger", "val_acc": dag_metrics["best_val_acc"], "steps": len(all_lab),
                       "epochs": dag_metrics["trained_epochs"] + bc_metrics["trained_epochs"]})
            msg = "DAgger done in %.1fs: best val_acc=%.4f" % (time.time() - t_d, dag_metrics["best_val_acc"])
            print(msg, flush=True)
            log(msg)
            if dag_metrics["best_val_acc"] >= bc_metrics["best_val_acc"]:
                bc_best_path = os.path.join(args.out_dir, "policy_dagger.pt")
                bc_best_acc = dag_metrics["best_val_acc"]
                bc_best_steps = len(all_lab)
            else:
                bc_best_path = os.path.join(args.out_dir, "policy_bc.pt")
                bc_best_acc = bc_metrics["best_val_acc"]
                bc_best_steps = len(data["labels"])
        except Exception as e:  # never let the optional stage break BC
            msg = "DAgger failed (%r); keeping BC model" % (e,)
            print(msg, flush=True)
            log(msg + "\n" + traceback.format_exc())
            bc_best_path = os.path.join(args.out_dir, "policy_bc.pt")
            bc_best_acc = bc_metrics["best_val_acc"]
            bc_best_steps = len(data["labels"])
    else:
        bc_best_path = os.path.join(args.out_dir, "policy_bc.pt")
        bc_best_acc = bc_metrics["best_val_acc"]
        bc_best_steps = len(data["labels"])

    # ---------------------------------------------------------------- PPO
    ppo_path = None
    ppo_metrics = {"iterations": 0, "steps": 0, "history": []}
    if args.ppo_seconds > 0:
        try:
            t_p = time.time()
            model.load_state_dict(torch.load(bc_best_path, map_location=device, weights_only=False)["state_dict"])
            ppo_metrics = ppo_finetune(model, device, args, log)
            ppo_path = os.path.join(args.out_dir, "policy_ppo.pt")
            save_ckpt(ppo_path, {"stage": "ppo", "ppo_iterations": ppo_metrics["iterations"],
                                 "ppo_steps": ppo_metrics["steps"]})
            msg = "PPO done in %.1fs: %d iterations, %d steps, best recent survival=%.2f" % (
                time.time() - t_p, ppo_metrics["iterations"], ppo_metrics["steps"], ppo_metrics.get("best_recent_survival", 0.0))
            print(msg, flush=True)
            log(msg)
        except Exception as e:
            msg = "PPO failed (%r); keeping BC model" % (e,)
            print(msg, flush=True)
            log(msg + "\n" + traceback.format_exc())
            ppo_path = None
    metrics["ppo"] = {k: v for k, v in ppo_metrics.items() if k != "history"}
    metrics["ppo"]["history"] = ppo_metrics.get("history", [])

    # ---------------------------------------------------------------- select best
    from dodge_model.eval import PolicyAgent, run_eval, aggregate
    sel_seeds = list(range(args.select_seed_start, args.select_seed_start + args.select_seeds))
    candidates = [("bc", bc_best_path)] + ([("ppo", ppo_path)] if ppo_path and os.path.exists(ppo_path) else [])
    sel = {}
    for name, path in candidates:
        agent = PolicyAgent(path, device=str(device))
        agg = aggregate(run_eval(agent, patterns=patterns, seeds=sel_seeds, max_frames=args.max_frames))
        o = agg["overall"]
        sel[name] = {"path": path, "survival_rate": o["survival_rate"], "mean_frames": o["mean_frames"], "collisions": o["collisions"]}
        msg = "[select] %-5s survival=%.3f mean_frames=%.1f collisions=%d (%s)" % (name, o["survival_rate"], o["mean_frames"], o["collisions"], path)
        print(msg, flush=True)
        log(msg)
    best_name = max(sel.keys(), key=lambda k: (sel[k]["survival_rate"], sel[k]["mean_frames"]))
    metrics["selection"] = {"seeds": sel_seeds, "candidates": sel, "chosen": best_name}
    chosen = sel[best_name]
    model.load_state_dict(torch.load(chosen["path"], map_location=device, weights_only=False)["state_dict"])
    model.eval()
    final_meta = {"stage": "final:" + best_name, "chosen": best_name,
                  "val_acc": bc_best_acc,
                  "bc_val_acc": bc_best_acc, "bc_steps": bc_best_steps,
                  "steps": bc_best_steps,
                  "epochs": bc_metrics["trained_epochs"] + (metrics.get("dagger", {}) or {}).get("trained_epochs", 0),
                  "bc_loss": bc_metrics["history"][-1]["train_loss"] if bc_metrics["history"] else None,
                  "ppo_iterations": ppo_metrics["iterations"], "ppo_steps": ppo_metrics["steps"],
                  "dagger_frames": metrics.get("dagger_collection", {}).get("frames", 0),
                  "select_survival": chosen["survival_rate"], "select_mean_frames": chosen["mean_frames"],
                  "select_seeds": sel_seeds, "params": params, "arch": dict(model.arch),
                  "action_names": list(ACTION_NAMES), "obs_shape": [6, G, G],
                  "obs_mean": [float(v) for v in mean], "obs_std": [float(v) for v in std],
                  "torch": torch.__version__, "device": str(device)}
    M.save_checkpoint(model, os.path.join(args.out_dir, "policy.pt"), final_meta)
    M.save_norm_json(model, os.path.join(args.out_dir, "norm.json"), {"meta": final_meta})
    M.export_numpy(model, os.path.join(args.out_dir, "policy_npz.npz"), final_meta)
    metrics["final"] = final_meta
    metrics["wall_seconds"] = round(time.time() - t_start, 1)
    with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    final_msg = ("=== dodge train done in %.1fs | chosen=%s | final policy -> %s | select survival=%.3f mean_frames=%.1f | val_acc(bc)=%.4f ==="
                 % (metrics["wall_seconds"], best_name, os.path.join(args.out_dir, "policy.pt"),
                    chosen["survival_rate"], chosen["mean_frames"], bc_best_acc))
    print(final_msg, flush=True)
    log(final_msg)
    log_f.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
