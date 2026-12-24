"""eval.py -- evaluate a trained dodge policy vs the expert planner vs random.

All three agents are run on the same deterministic episodes: every pattern in
``DodgeEnv.pattern_names`` x the same seed list, ``max_frames`` (default 600)
each.  Episodes are stepped in lockstep (one env per pattern) so that the neural
policy can batch its forward pass.

Usage:
    python dodge_model/eval.py                          # policy.pt vs expert vs random -> out/eval_report.md
    python dodge_model/eval.py --seeds 10 --device cpu
    python dodge_model/eval.py --agents policy,expert --json out/eval.json

Public helpers used by train.py:
    PolicyAgent, ExpertAgent, RandomAgent, run_eval, aggregate, quick_eval
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dodge_model.env import DodgeEnv, ACTION_NAMES  # noqa: E402
from dodge_model.expert import expert_action  # noqa: E402

DEFAULT_PATTERNS = list(DodgeEnv(pattern=None, seed=0).pattern_names)


# --------------------------------------------------------------------------- #
# agents
# --------------------------------------------------------------------------- #
class PolicyAgent:
    """Neural policy (argmax); batches the forward pass across envs."""

    name = "policy"

    def __init__(self, model_path: str, device: str = "auto"):
        from dodge_model import model as M  # local import: eval of expert/random needs no torch
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model, self.meta = M.load_policy(model_path, device=device)
        self.model.eval()
        self.preprocess = M.preprocess_obs
        self.params = self.model.count_params()
        self.arch = dict(self.model.arch)

    def logits(self, obs_batch: np.ndarray):
        import torch
        with torch.no_grad():
            x = self.preprocess(obs_batch, self.device)
            return self.model(x)

    def act(self, obs_batch: np.ndarray, envs=None) -> List[int]:
        return [int(a) for a in self.logits(obs_batch).argmax(dim=1).cpu().numpy().tolist()]


class ExpertAgent:
    name = "expert"

    def act(self, obs_batch: np.ndarray, envs) -> List[int]:
        return [int(expert_action(e.get_state())) for e in envs]


class RandomAgent:
    name = "random"

    def __init__(self, seed: int = 12345):
        self.rng = np.random.default_rng(seed)

    def act(self, obs_batch: np.ndarray, envs) -> List[int]:
        return [int(a) for a in self.rng.integers(0, 9, size=len(obs_batch))]


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def run_eval(agent, patterns: Sequence[str] = DEFAULT_PATTERNS,
             seeds: Sequence[int] = (100, 101, 102),
             max_frames: int = 600, box_size=(86.0, 87.0),
             verbose: bool = False) -> Dict[str, Any]:
    """Run one agent on patterns x seeds; returns per-pattern raw + summary stats."""
    patterns = list(patterns)
    out_envs = int(os.environ.get("DODGE_EVAL_VERBOSE", "0"))
    per: Dict[str, Dict[str, Any]] = {
        p: {"n": 0, "survives": 0, "collisions": 0, "frames": [], "rewards": [],
            "graze_tp": [], "graze_events": [], "graze_contacts": [], "graze_frames": [],
            "graze_alive": []} for p in patterns
    }
    t0 = time.time()
    for si, seed in enumerate(seeds):
        envs = [DodgeEnv(pattern=p, seed=seed, box_size=box_size, max_frames=max_frames) for p in patterns]
        obs = [envs[i].reset(seed=seed, pattern=p) for i, p in enumerate(patterns)]
        active = list(range(len(envs)))
        frames = [0] * len(envs)
        rew = [0.0] * len(envs)
        while active:
            obs_b = np.stack([obs[i] for i in active]).astype(np.float32)
            acts = agent.act(obs_b, [envs[i] for i in active])
            nxt = []
            for j, i in enumerate(active):
                o, r, d, info = envs[i].step(int(acts[j]))
                obs[i] = o
                frames[i] += 1
                rew[i] += r
                if d:
                    st = per[patterns[i]]
                    st["n"] += 1
                    st["survives"] += int(bool(info.get("timeout")))
                    st["collisions"] += int(bool(info.get("hit")))
                    st["frames"].append(frames[i])
                    st["rewards"].append(rew[i])
                    # graze metrics of this episode (see env.DodgeEnv._graze_summary)
                    g = info.get("graze") or envs[i]._graze_summary()
                    st["graze_tp"].append(float(g["tp"]))
                    st["graze_events"].append(int(g["events"]))
                    st["graze_contacts"].append(int(g["contacts"]))
                    st["graze_frames"].append(int(g["frames"]))
                    st["graze_alive"].append(int(g["frames_alive"]))
                else:
                    nxt.append(i)
            active = nxt
        if verbose or out_envs:
            print("  [%s] seed %d done (%.1fs)" % (getattr(agent, "name", "agent"), seed, time.time() - t0), flush=True)
    return {"per_pattern": per, "elapsed": time.time() - t0,
            "patterns": patterns, "seeds": list(seeds), "max_frames": int(max_frames),
            "box_size": list(box_size), "agent": getattr(agent, "name", "agent")}


def aggregate(res: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten run_eval() output into per-pattern and overall summary rows."""
    per = res["per_pattern"]
    rows: Dict[str, Dict[str, float]] = {}
    tot = {"n": 0, "survives": 0, "collisions": 0, "frames": [], "rewards": [],
           "graze_tp": [], "graze_events": [], "graze_contacts": [], "graze_frames": [],
           "graze_alive": []}

    def _row(st: Dict[str, Any]) -> Dict[str, float]:
        n = st["n"]
        alive = float(sum(st.get("graze_alive", []))) or 1.0
        return {
            "n": n,
            "survival_rate": (st["survives"] / n) if n else 0.0,
            "survives": st["survives"],
            "collisions": st["collisions"],
            "mean_frames": float(np.mean(st["frames"])) if st["frames"] else 0.0,
            "mean_reward": float(np.mean(st["rewards"])) if st["rewards"] else 0.0,
            "collision_rate": (st["collisions"] / n) if n else 0.0,
            # graze (擦弹): TP is the sum of grazepoints (+ grazepoints/20 per extra frame)
            "mean_graze_tp": float(np.mean(st["graze_tp"])) if st.get("graze_tp") else 0.0,
            "mean_graze_events": float(np.mean(st["graze_events"])) if st.get("graze_events") else 0.0,
            "mean_graze_contacts": float(np.mean(st["graze_contacts"])) if st.get("graze_contacts") else 0.0,
            "mean_graze_frames": float(np.mean(st["graze_frames"])) if st.get("graze_frames") else 0.0,
            "graze_rate": float(sum(st.get("graze_frames", []))) / alive,
            "graze_tp_per_frame": float(sum(st.get("graze_tp", []))) / alive,
            "graze_tp_per_episode": float(np.mean(st["graze_tp"])) if st.get("graze_tp") else 0.0,
        }

    for p, st in per.items():
        rows[p] = _row(st)
        for k in ("n", "survives", "collisions"):
            tot[k] += st[k]
        for k in ("frames", "rewards", "graze_tp", "graze_events", "graze_contacts", "graze_frames", "graze_alive"):
            tot[k].extend(st.get(k, []))
    overall = _row(tot)
    return {"per_pattern": rows, "overall": overall}


def quick_eval(agent, patterns: Sequence[str], seeds: Sequence[int], max_frames: int = 600,
               box_size=(86.0, 87.0)) -> Dict[str, Any]:
    return aggregate(run_eval(agent, patterns=patterns, seeds=seeds, max_frames=max_frames, box_size=box_size))


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _fmt_pct(x: float) -> str:
    return "%.1f%%" % (100.0 * x)


def write_report(path: str, agents: Dict[str, Dict[str, Any]], seeds: Sequence[int],
                 max_frames: int, box_size, meta: Dict[str, Any], latency: Optional[Dict[str, Any]] = None,
                 agent_order: Sequence[str] = ("policy", "expert", "random"),
                 patterns: Optional[Sequence[str]] = None) -> None:
    """agents: {agent_name: aggregate(...) dict}. Writes the markdown report."""
    order = [a for a in agent_order if a in agents]
    pats = list(patterns or (agents[order[0]]["per_pattern"].keys()))
    L: List[str] = []
    L.append("# dodge_model evaluation report")
    L.append("")
    L.append("Generated: %s" % meta.get("timestamp", ""))
    L.append("")
    L.append("## Setup")
    L.append("")
    L.append("- Environment: `dodge_model.env.DodgeEnv` box=%s, grid=43x43 (2 px cells), 30 fps, 1 step = 1 frame." % (list(box_size),))
    L.append("- Episodes: all %d patterns x %d seeds = **%d episodes per agent**, max_frames=%d, no i-frames."
             % (len(pats), len(seeds), len(pats) * len(seeds), max_frames))
    L.append("- Seeds: `%s` (not used for training / validation)." % (list(seeds),))
    L.append("- Reward: +1 / surviving frame, -10 on hit; episode ends on hit. Survival rate = fraction of episodes reaching max_frames, mean frames = frames survived.")
    L.append("- Policy: greedy argmax of the 9 logits; Expert: `expert.expert_action(env.get_state())` per frame (no hysteresis); Random: uniform over 9 actions (fixed RNG).")
    L.append("- Graze (擦弹): 50x50 heart mask (spr_grazemask) around the soul; a bullet overlapping it pays grazepoints on first contact and grazepoints/20 on every later overlapping frame (obj_grazebox collision + scr_tensionheal). TP/episode = TP earned in the episode; events/episode = number of first grazes; graze rate = fraction of alive frames with at least one graze contact; TP/frame = TP per alive frame (see dodge_model/test_graze.py and BULLET_TYPES.md).")
    if meta:
        L.append("- Policy checkpoint: `%s`" % meta.get("policy_path", "?"))
        if "meta" in meta and meta["meta"]:
            m = meta["meta"]
            L.append("- Training: BC+DAgger steps=%s, epochs=%s, held-out BC val_acc=%s, train loss=%s, DAgger frames=%s, PPO iterations=%s, PPO steps=%s, chosen stage=%s (select seeds %s, survival %s)."
                     % (m.get("steps"), m.get("epochs"), m.get("bc_val_acc", m.get("val_acc")), m.get("bc_loss"),
                        m.get("dagger_frames", 0), m.get("ppo_iterations", 0), m.get("ppo_steps", 0),
                        m.get("chosen", m.get("stage")), m.get("select_seeds"), m.get("select_survival")))
        L.append("- Model: arch channels=%s, params=%s, device=%s, torch=%s."
                 % (meta.get("arch", {}).get("channels"), meta.get("params"), meta.get("device"), meta.get("torch")))
    L.append("")
    L.append("## Overall")
    L.append("")
    hdr = "| agent | survival rate | survives | collisions | mean survived frames | mean return |"
    L.append(hdr)
    L.append("|---|---|---|---|---|---|")
    for a in order:
        o = agents[a]["overall"]
        L.append("| %s | **%s** | %d/%d | %d | %.1f | %.1f |" % (a, _fmt_pct(o["survival_rate"]), o["survives"], o["n"], o["collisions"], o["mean_frames"], o["mean_reward"]))
    L.append("")
    L.append("## Per pattern")
    L.append("")
    L.append("Survival rate (survives/n) and mean survived frames:")
    L.append("")
    L.append("| pattern | " + " | ".join("%s survival" % a for a in order) + " | " + " | ".join("%s mean frames" % a for a in order) + " |")
    L.append("|---|" + "---|" * (2 * len(order)))
    for p in pats:
        cells = []
        for a in order:
            r = agents[a]["per_pattern"].get(p)
            cells.append("%s (%d/%d)" % (_fmt_pct(r["survival_rate"]), r["survives"], r["n"]) if r else "-")
        for a in order:
            r = agents[a]["per_pattern"].get(p)
            cells.append("%.1f" % r["mean_frames"] if r else "-")
        L.append("| %s | %s |" % (p, " | ".join(cells)))
    L.append("")
    L.append("Collisions (hit count per pattern):")
    L.append("")
    L.append("| pattern | " + " | ".join("%s collisions" % a for a in order) + " |")
    L.append("|---|" + "---|" * len(order))
    for p in pats:
        cells = []
        for a in order:
            r = agents[a]["per_pattern"].get(p)
            cells.append("%d" % r["collisions"] if r else "-")
        L.append("| %s | %s |" % (p, " | ".join(cells)))
    L.append("")
    L.append("## Graze / 擦弹")
    L.append("")
    L.append("| agent | mean graze TP / episode | mean graze events / episode | mean graze contacts / episode | graze rate (frames) | TP / alive frame |")
    L.append("|---|---|---|---|---|---|")
    for a in order:
        o = agents[a]["overall"]
        L.append("| %s | %.2f | %.2f | %.2f | %.3f | %.4f |" % (
            a, o.get("mean_graze_tp", 0.0), o.get("mean_graze_events", 0.0),
            o.get("mean_graze_contacts", 0.0), o.get("graze_rate", 0.0), o.get("graze_tp_per_frame", 0.0)))
    L.append("")
    L.append("Per pattern: mean graze TP / episode, graze events / episode, graze rate (fraction of alive frames with a contact).")
    L.append("")
    L.append("| pattern | " + " | ".join("%s graze TP / events / rate" % a for a in order) + " |")
    L.append("|---|" + "---|" * len(order))
    for p in pats:
        cells = []
        for a in order:
            r = agents[a]["per_pattern"].get(p)
            cells.append("%.1f / %.1f / %.2f" % (r.get("mean_graze_tp", 0.0), r.get("mean_graze_events", 0.0), r.get("graze_rate", 0.0)) if r else "-")
        L.append("| %s | %s |" % (p, " | ".join(cells)))
    L.append("")
    if latency:
        L.append("## Inference latency (single observation, batch=1)")
        L.append("")
        for k, v in latency.items():
            if isinstance(v, dict):
                L.append("- %s: %s" % (k, ", ".join("%s=%s" % (kk, vv) for kk, vv in v.items())))
            else:
                L.append("- %s: %s" % (k, v))
        L.append("")
    if meta.get("notes"):
        L.append("## Notes / caveats")
        L.append("")
        for nline in meta["notes"]:
            L.append("- %s" % nline)
        L.append("")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate dodge policy vs expert vs random")
    ap.add_argument("--policy", default=os.path.join(_HERE, "out", "policy.pt"))
    ap.add_argument("--out", default=os.path.join(_HERE, "out", "eval_report.md"))
    ap.add_argument("--json", default=os.path.join(_HERE, "out", "eval.json"))
    ap.add_argument("--agents", default="policy,expert,random")
    ap.add_argument("--patterns", default="all")
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--seed-start", type=int, default=100)
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--box", default="86x87")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--latency", action="store_true", default=True)
    ap.add_argument("--no-latency", dest="latency", action="store_false")
    ap.add_argument("--tag", default="")
    a = ap.parse_args(argv)

    patterns = DEFAULT_PATTERNS if a.patterns == "all" else [x.strip() for x in a.patterns.split(",") if x.strip()]
    seeds = list(range(a.seed_start, a.seed_start + a.seeds))
    box = tuple(float(v) for v in a.box.split("x"))

    agent_names = [x.strip() for x in a.agents.split(",") if x.strip()]
    agents: Dict[str, Dict[str, Any]] = {}
    latency: Dict[str, Any] = {}
    meta: Dict[str, Any] = {}
    from datetime import datetime
    meta["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta["policy_path"] = a.policy
    records: Dict[str, Any] = {}

    if "policy" in agent_names:
        import torch
        from dodge_model import model as M
        from dodge_model.model import NumpyPolicy  # noqa: F401
        pol = PolicyAgent(a.policy, device=a.device)
        t0 = time.time()
        res = run_eval(pol, patterns=patterns, seeds=seeds, max_frames=a.max_frames, box_size=box, verbose=True)
        agents["policy"] = aggregate(res)
        print("[policy] eval %.1fs" % (time.time() - t0), flush=True)
        meta["device"] = str(pol.device)
        meta["torch"] = torch.__version__
        meta["params"] = pol.params
        meta["arch"] = pol.arch
        ck = torch.load(a.policy, map_location="cpu", weights_only=False) if os.path.exists(a.policy) else {}
        meta["meta"] = ck.get("meta", {}) if isinstance(ck, dict) else {}
        records["policy_raw"] = res
        if a.latency:
            # single-obs forward latency: model + full preprocessing path
            x = M.preprocess_obs(np.zeros((6, 43, 43), np.float32), pol.device)
            with torch.no_grad():
                for _ in range(30):
                    pol.model(x)
                if str(pol.device).startswith("cuda"):
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                for _ in range(200):
                    pol.model(x)
                if str(pol.device).startswith("cuda"):
                    torch.cuda.synchronize()
                ms = (time.perf_counter() - t1) / 200 * 1000.0
            latency["policy_forward_torch"] = {"device": str(pol.device), "mean_ms": round(ms, 3), "batch": 1}
            try:
                from dodge_model import model as M2
                npz = os.path.join(os.path.dirname(os.path.abspath(a.policy)), "policy_npz.npz")
                if os.path.exists(npz):
                    npol = M2.NumpyPolicy(npz)
                    obs = DodgeEnv(pattern="mixed", seed=0).reset(seed=0, pattern="mixed")
                    for _ in range(5):
                        npol.logits(obs)
                    t2 = time.perf_counter()
                    for _ in range(30):
                        npol.logits(obs)
                    nms = (time.perf_counter() - t2) / 30 * 1000.0
                    latency["policy_forward_numpy_cpu"] = {"mean_ms": round(nms, 3), "batch": 1}
            except Exception as e:  # pragma: no cover
                latency["policy_forward_numpy_cpu"] = {"error": str(e)}

    if "expert" in agent_names:
        t0 = time.time()
        res = run_eval(ExpertAgent(), patterns=patterns, seeds=seeds, max_frames=a.max_frames, box_size=box, verbose=True)
        agents["expert"] = aggregate(res)
        print("[expert] eval %.1fs" % (time.time() - t0), flush=True)
        records["expert_raw"] = res

    if "random" in agent_names:
        t0 = time.time()
        res = run_eval(RandomAgent(seed=12345), patterns=patterns, seeds=seeds, max_frames=a.max_frames, box_size=box, verbose=True)
        agents["random"] = aggregate(res)
        print("[random] eval %.1fs" % (time.time() - t0), flush=True)
        records["random_raw"] = res

    order = [x for x in ("policy", "expert", "random") if x in agents]
    meta["notes"] = [
        "Simulator-only numbers: the pattern library is a parametric approximation of DELTARUNE ch1 attacks and was tuned so the hand-written max-min planner (expert) can survive; the real game has faster bullets (e.g. 7 px/f drops), bullets that do not expire, and a 149x149 box in the Rabbick fight. Treat this as a BC benchmark, not a sim2real guarantee.",
        "ring_burst is degenerate in the simulator: the expert always stays at the centre (a lane is kept open near the heart), so any policy that learns 'stay' survives it. A high survival rate there does not mean the policy learned to dodge rings.",
        "Random-policy survival is non-trivial (especially ring_burst), so 'survival rate' alone overstates skill; compare against the random column.",
        "Caveat from the env author: the expert itself dies ~10% on bouncers (no bounce prediction) and ~2-3% on mixed/horizontal_wall; those episodes were dropped from BC data.",
    ]
    if a.tag:
        meta["tag"] = a.tag
    meta["eval"] = {k: {"overall": v["overall"]} for k, v in agents.items()}
    write_report(a.out, agents, seeds=seeds, max_frames=a.max_frames, box_size=box, meta=meta,
                 latency=latency, agent_order=order, patterns=patterns)
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    with open(a.json, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "agents": agents, "latency": latency, "records": records}, f, indent=1)
    print("wrote", a.out, "and", a.json)
    # compact console summary
    print("\n%-10s %-18s %-12s %-10s %-10s %-10s %-10s" % ("agent", "survival", "mean_frames", "collisions", "graze_tp", "graze_ev", "graze_rate"))
    for k in order:
        o = agents[k]["overall"]
        print("%-10s %-18s %-12.1f %-10d %-10.1f %-10.1f %-10.3f" % (
            k, "%s (%d/%d)" % (_fmt_pct(o["survival_rate"]), o["survives"], o["n"]), o["mean_frames"], o["collisions"],
            o.get("mean_graze_tp", 0.0), o.get("mean_graze_events", 0.0), o.get("graze_rate", 0.0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
