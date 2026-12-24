"""infer_local.py -- local inference check for the trained dodge policy.

Loads dodge_model/out/policy.pt with the *local* torch (2.7), runs it on env
observations and reports latency.  Works with a CUDA GPU (RTX 5070 Laptop) or
falls back to CPU / the pure-numpy export if torch is unavailable.

    python dodge_model/infer_local.py                  # latency + short rollout (10 episodes)
    python dodge_model/infer_local.py --rollout 30 --torch-threads 1
    python dodge_model/infer_local.py --numpy          # only the numpy fallback

It also exposes the production helpers for the harness integration:
    PolicyRunner(path, device="auto")  ->  .act(obs) / .act_batch(obs_batch) / .reset()

Checkpoints (same dodge_policy_v1 format, same (6,43,43) obs, action order = env.ACTION_NAMES):
    out/policy.pt        old BC+DAgger policy (trained on the original 10 families only)
    out/policy_graze.pt  new graze-aware policy (train_v2.py: BC+DAgger+PPO(KL)+graze reward,
                         trained on 13 families; holdout = spiral, scythe)
Both load with ``PolicyRunner(path)``; for the new model use e.g.
    python dodge_model/infer_local.py --policy dodge_model/out/policy_graze.pt --rollout 5
The policy does NOT need graze/TP in the observation; its output is still a 9-way action
index (0..8 == game_harness.battle._CANDIDATES order).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, List, Optional

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dodge_model.env import DodgeEnv, ACTION_NAMES, ACTION_KEYS  # noqa: E402


class PolicyRunner:
    """Thin deployment wrapper: numpy obs (6,43,43) -> action int (+ logits)."""

    def __init__(self, path: Optional[str] = None, device: str = "auto", numpy_only: bool = False):
        if path is None:
            path = os.path.join(_HERE, "out", "policy.pt")
        self.path = path
        self.mode = None
        self.device = device
        try:
            if numpy_only:
                raise ImportError("numpy_only requested")
            import torch
            from dodge_model import model as M
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            self.torch = torch
            self.device = device
            self.model, self.meta = M.load_policy(path, device=device)
            self.model.eval()
            self.preprocess = M.preprocess_obs
            self.params = self.model.count_params()
            self.mode = "torch:" + str(device)
        except Exception as e:  # numpy fallback: out/policy_npz.npz next to the .pt
            npz = os.path.join(os.path.dirname(os.path.abspath(path)), "policy_npz.npz")
            if not os.path.exists(npz):
                raise RuntimeError("torch inference failed (%r) and no numpy export at %s" % (e, npz))
            from dodge_model.model import NumpyPolicy
            self.np = NumpyPolicy(npz)
            self.meta = self.np.meta
            self.params = None
            self.mode = "numpy"

    def logits(self, obs_batch: np.ndarray) -> np.ndarray:
        obs_batch = np.asarray(obs_batch, dtype=np.float32)
        if obs_batch.ndim == 3:
            obs_batch = obs_batch[None]
        if self.mode == "numpy":
            return self.np.logits(obs_batch)
        with self.torch.no_grad():
            x = self.preprocess(obs_batch, self.device)
            return self.model(x).detach().cpu().numpy()

    def act(self, obs: np.ndarray) -> int:
        return int(self.logits(obs)[0].argmax())

    def act_batch(self, obs_batch: np.ndarray) -> List[int]:
        return [int(a) for a in self.logits(obs_batch).argmax(axis=1)]

    def act_keys(self, obs: np.ndarray):
        """Action index + key tuple (for the harness set_held layer)."""
        a = self.act(obs)
        return a, ACTION_KEYS[a]

    def reset(self) -> None:
        """Stateless policy; kept for interface symmetry with the harness."""
        return None


def bench_latency(runner: PolicyRunner, obs: np.ndarray, n: int = 200) -> float:
    """Mean ms of single-observation act() (includes numpy->tensor copy, model fwd, argmax)."""
    # warm-up
    for _ in range(30):
        runner.act(obs)
    if runner.mode.startswith("torch:cuda"):
        runner.torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        runner.act(obs)
    if runner.mode.startswith("torch:cuda"):
        runner.torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1000.0


def _rollout(runner: PolicyRunner, patterns, seeds, max_frames=600) -> dict:
    per = {p: {"n": 0, "survives": 0, "frames": []} for p in patterns}
    for seed in seeds:
        for p in patterns:
            env = DodgeEnv(pattern=p, seed=seed, max_frames=max_frames)
            obs = env.reset(seed=seed, pattern=p)
            frames = 0
            while True:
                a = runner.act(obs)
                obs, r, d, info = env.step(a)
                frames += 1
                if d:
                    per[p]["n"] += 1
                    per[p]["survives"] += int(bool(info.get("timeout")))
                    per[p]["frames"].append(frames)
                    break
    return per


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Local inference check for the dodge policy")
    ap.add_argument("--policy", default=os.path.join(_HERE, "out", "policy.pt"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--numpy", action="store_true", help="force the numpy export")
    ap.add_argument("--rollout", type=int, default=3, help="seeds per pattern for a quick local rollout (0=skip)")
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--torch-threads", type=int, default=0)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--json", default="")
    a = ap.parse_args(argv)

    if a.torch_threads:
        try:
            import torch
            torch.set_num_threads(a.torch_threads)
        except Exception:
            pass

    runner = PolicyRunner(a.policy, device=a.device, numpy_only=a.numpy)
    print("mode=%s params=%s policy=%s" % (runner.mode, runner.params, runner.path))
    if runner.mode.startswith("torch"):
        import torch
        print("torch=%s cuda_available=%s device=%s" % (torch.__version__, torch.cuda.is_available(),
              torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"))
        if runner.mode.endswith("cuda"):
            print("gpu=%s" % torch.cuda.get_device_name(0))

    env = DodgeEnv(pattern="mixed", seed=0)
    obs = env.reset(seed=0, pattern="mixed")
    ms = bench_latency(runner, obs, a.iters)
    print("single-obs act() latency: %.3f ms (%d iters, includes preprocessing+argmax)" % (ms, a.iters))
    batch = np.stack([obs] * 10)
    for _ in range(10):
        acts = runner.act_batch(batch)
    t0 = time.perf_counter()
    for _ in range(100):
        acts = runner.act_batch(batch)
    if runner.mode.startswith("torch:cuda"):
        runner.torch.cuda.synchronize()
    bms = (time.perf_counter() - t0) / 100 * 1000.0
    print("batch-10 act_batch() latency: %.3f ms  actions=%s" % (bms, acts))
    a0, keys = runner.act_keys(obs)
    print("sample action: %d (%s) -> keys=%s" % (a0, ACTION_NAMES[a0], keys))

    out: dict = {"mode": runner.mode, "params": runner.params, "latency_single_ms": round(ms, 3),
                 "latency_batch10_ms": round(bms, 3), "sample_action": a0,
                 "weights": os.path.abspath(a.policy),
                 "weights_bytes": os.path.getsize(a.policy) if os.path.exists(a.policy) else None}
    if runner.mode == "numpy":
        # compare with a torch load of the same checkpoint if torch is importable and a GPU/CPU is present
        try:
            import torch
            from dodge_model import model as M
            m, _ = M.load_policy(a.policy, device="cpu")
            with torch.no_grad():
                lt = m(M.preprocess_obs(obs, "cpu")).numpy()
            ln = runner.logits(obs)
            out["numpy_vs_torch_max_abs_diff"] = float(np.abs(lt - ln).max())
            print("numpy vs torch max |logit diff| = %.2e" % out["numpy_vs_torch_max_abs_diff"])
        except Exception as e:
            print("torch comparison skipped:", repr(e))
    if a.rollout > 0:
        seeds = list(range(100, 100 + a.rollout))
        t0 = time.time()
        per = _rollout(runner, list(DodgeEnv(pattern=None, seed=0).pattern_names), seeds, a.max_frames)
        tot_n = sum(v["n"] for v in per.values())
        tot_s = sum(v["survives"] for v in per.values())
        print("local rollout: %d/%d episodes survived (%.1fs)" % (tot_s, tot_n, time.time() - t0))
        for p, v in per.items():
            print("  %-18s %d/%d  mean_frames=%.1f" % (p, v["survives"], v["n"], np.mean(v["frames"]) if v["frames"] else 0.0))
        out["rollout"] = {"seeds": seeds, "survives": tot_s, "episodes": tot_n,
                          "per_pattern": {p: {"n": v["n"], "survives": v["survives"],
                                              "mean_frames": float(np.mean(v["frames"])) if v["frames"] else 0.0}
                                          for p, v in per.items()}}
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        print("wrote", a.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
