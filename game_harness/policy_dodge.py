"""Trained dodge policy wired into the battle reflex (live-test path).

Bridge battle state (runtime/bullets.txt) -> the exact obs raster the policy was
trained on (dodge_model/env.py DodgeEnv._obs, (6,43,43) float32) -> policy ->
action index -> battle._CANDIDATES key tuple.

Policy: dodge_model/out/policy.pt (BC+DAgger, see dodge_model/out/eval_report.md),
loaded by dodge_model.infer_local.PolicyRunner (torch on the local GPU, numpy
fallback).  Set HARNESS_DODGE_POLICY=0/off to force the max-min planner instead;
default "auto" uses the policy whenever the checkpoint exists.  Any failure
(missing checkpoint, bad state, inference error) makes compute_dodge_keys_policy
return None so the caller falls back to compute_dodge_keys_bridge / CV.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional, Sequence

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
# 2026-12-23: retrained graze-aware policy (train_v2.py BC+DAgger+PPO+graze; 115k params).
# Same (6,43,43) obs interface as the old policy.pt (kept on disk as fallback reference).
_POLICY = os.path.join(_ROOT, "dodge_model", "out", "policy_graze.pt")

_runner = None
_runner_tried = False


def policy_enabled() -> bool:
    v = os.environ.get("HARNESS_DODGE_POLICY", "auto").strip().lower()
    if v in ("0", "off", "false", "no", "planner"):
        return False
    return os.path.exists(_POLICY)


def get_runner():
    global _runner, _runner_tried
    if _runner is not None or _runner_tried:
        return _runner
    _runner_tried = True
    try:
        if _ROOT not in sys.path:
            sys.path.insert(0, _ROOT)
        from dodge_model.infer_local import PolicyRunner
        # HARNESS_DODGE_DEVICE=cpu lets the server run the (small, 115k-param) dodge
        # policy on CPU — no CUDA needed (the V100 is busy with the LLM there).
        _runner = PolicyRunner(_POLICY, device=os.environ.get("HARNESS_DODGE_DEVICE", "auto"))
    except Exception:
        _runner = None
    return _runner


def build_obs(state: Dict[str, Any], box: Optional[Sequence[float]] = None, grid_size: int = 43) -> Optional[np.ndarray]:
    """Mirror DodgeEnv._obs for a bridge battle state (game px, px/frame)."""
    from dodge_model.env import OBS_CHANNELS, SPEED_NORM, SOUL_SIGMA_CELLS
    from .battle import inner_box_from_walls, NON_DAMAGING_OBJECTS

    soul = state.get("soul") or {}
    sb = soul.get("bbox")
    if not sb or len(sb) < 4:
        return None
    walls = state.get("walls") or []
    inner = (inner_box_from_walls(walls, box) if walls else None) or box or state.get("box")
    if inner is None:
        return None
    x0, y0, x1, y1 = [float(v) for v in inner]
    W, H = x1 - x0, y1 - y0
    if W < 20 or H < 20:
        return None
    G = int(grid_size)
    sx, sy = W / G, H / G
    scx = (float(sb[0]) + float(sb[2])) * 0.5 - x0
    scy = (float(sb[1]) + float(sb[3])) * 0.5 - y0

    occ = np.zeros((G, G), dtype=np.float32)
    hsum = np.zeros((G, G), dtype=np.float32)
    vsum = np.zeros((G, G), dtype=np.float32)
    cnt = np.zeros((G, G), dtype=np.float32)
    for b in state.get("bullets") or []:
        bb = b.get("bbox") or []
        if len(bb) < 4:
            continue
        # only damaging bullets (obj_collidebullet children); chain visuals (chainpiece /
        # wavechain / finalchain / chainking) are harmless — v18
        if b.get("dmg") is not None:
            if not b.get("dmg"):
                continue
        elif str(b.get("object") or "") in NON_DAMAGING_OBJECTS:
            continue
        ax = max(float(bb[0]) - x0, 0.0)
        bx = min(float(bb[2]) - x0, W)
        ay = max(float(bb[1]) - y0, 0.0)
        by = min(float(bb[3]) - y0, H)
        if bx <= ax or by <= ay:
            continue
        i0 = min(max(int(ax / sx), 0), G - 1)
        i1 = min(max(int((bx - 1e-7) / sx), 0), G - 1)
        j0 = min(max(int(ay / sy), 0), G - 1)
        j1 = min(max(int((by - 1e-7) / sy), 0), G - 1)
        occ[j0:j1 + 1, i0:i1 + 1] = 1.0
        bh = float(b.get("hs") or 0.0)
        bv = float(b.get("vs") or 0.0)
        if abs(bh) < 1e-6 and abs(bv) < 1e-6:
            # controller-moved bullets (King's chain pieces) have hspeed=vspeed=0; the
            # bridge exports their real per-frame displacement as mdx/mdy
            bh = float(b.get("mdx") or 0.0)
            bv = float(b.get("mdy") or 0.0)
        hsum[j0:j1 + 1, i0:i1 + 1] += bh
        vsum[j0:j1 + 1, i0:i1 + 1] += bv
        cnt[j0:j1 + 1, i0:i1 + 1] += 1.0

    obs = np.zeros((OBS_CHANNELS, G, G), dtype=np.float32)
    obs[0] = occ
    inv = 1.0 / np.maximum(cnt, 1.0)
    obs[1] = np.clip(hsum * inv / SPEED_NORM, -1.0, 1.0)
    obs[2] = np.clip(vsum * inv / SPEED_NORM, -1.0, 1.0)
    cell_x = (np.arange(G, dtype=np.float32) + 0.5) * sx
    cell_y = (np.arange(G, dtype=np.float32) + 0.5) * sy
    gx = np.exp(-0.5 * ((cell_x - scx) / (sx * SOUL_SIGMA_CELLS)) ** 2)
    gy = np.exp(-0.5 * ((cell_y - scy) / (sy * SOUL_SIGMA_CELLS)) ** 2)
    obs[3] = np.outer(gy, gx).astype(np.float32)
    ramp = (2.0 * (np.arange(G, dtype=np.float32) + 0.5) / G - 1.0).astype(np.float32)
    obs[4] = ramp[None, :]
    obs[5] = ramp[:, None]
    return obs


def compute_dodge_keys_policy(state: Dict[str, Any], box: Optional[Sequence[float]] = None,
                              prev_keys: Optional[Sequence[str]] = None):
    """Policy dodge: keys list, or None when unavailable (caller falls back)."""
    if not policy_enabled():
        return None
    try:
        obs = build_obs(state, box)
        if obs is None:
            return None
        r = get_runner()
        if r is None:
            return None
        a = int(r.act(obs))
        from .battle import _CANDIDATES
        return list(_CANDIDATES[a % len(_CANDIDATES)])
    except Exception:
        return None


# Bullet objects of the three enemies the forest actually uses (Rabbick / Bloxer / Clover).
# On exactly these the retrained graze-aware policy beats the expert planner in the offline
# comparison (dodge_model/out/eval_compare_all15.md, group "seen_fights": survival 60.0% vs
# 56.7%, graze TP/episode 45.1 vs 18.9); on every other family (and on the holdout
# spiral/scythe) the planner is clearly better (84.7% vs 70.7% overall, 100% vs 80%
# holdout).  So the default order is a HYBRID: use the new neural policy for these
# families, the planner for everything else.
_SEEN_FIGHT_OBJECTS = {
    "obj_rabbitbullet", "obj_carrotthrower", "obj_collidebullet",
    "obj_regularbullet", "obj_blockbullet_fall",
    "obj_clubsbullet", "obj_clubsbullet_dark",
}


# Rooms in which the policy was actually evaluated (Rabbick / Bloxer / Clover fights).
# The object names alone are NOT enough: `obj_regularbullet` is used by many enemies
# (King's horizontal spade rows, Head Hathy, prison Lancer, ...) and the policy has
# never seen those patterns — sending King's fight to the policy made the soul stay put
# and die (2026-12-24: King battle, regular-bullet phase, 90 -> 56 -> ... -> dead).
_SEEN_FIGHT_ROOMS = {
    "room_forest_area0", "room_forest_maze1",
    "room_forest_area3", "room_forest_area4", "room_forest_beforeclover", "room_forest_maze2",
}


def _policy_preferred(state: Dict[str, Any]) -> bool:
    try:
        room = str(state.get("room") or "")
        if room not in _SEEN_FIGHT_ROOMS or not room.startswith("room_forest_"):
            return False
        bl = state.get("bullets") or []
        names = {str(b.get("object") or "") for b in bl}
        return bool(names) and names <= _SEEN_FIGHT_OBJECTS
    except Exception:
        return False


def compute_dodge_keys(state: Dict[str, Any], box: Optional[Sequence[float]] = None,
                       prev_keys: Optional[Sequence[str]] = None):
    """Order-selectable dodge keys -> (keys, used_policy, used_bridge).

    HARNESS_DODGE_ORDER:
      "auto" (default) = hybrid: the graze-aware neural policy first when the current
             bullets are from the forest's three seen families (rabbick/bloxer/clubs),
             the expert planner first otherwise; the other one is the fallback.
      "planner" = expert planner first, policy fallback.
      "policy"  = neural policy first, planner fallback (force policy everywhere).
    """
    from .battle import compute_dodge_keys_bridge

    # v17: chain attacks have `wall=` empty and carry the movement box in `box=`
    if box is None:
        box = state.get("box")
    order = os.environ.get("HARNESS_DODGE_ORDER", "auto").strip().lower()
    if order in ("", "auto", "hybrid"):
        order = "policy" if _policy_preferred(state) else "planner"
    if order == "policy":
        k = compute_dodge_keys_policy(state, box, prev_keys=prev_keys)
        if k is not None:
            return k, True, True
        k = compute_dodge_keys_bridge(state, None, prev_keys=prev_keys)
        if k is not None:
            return k, False, True
        return None, False, False
    k = compute_dodge_keys_bridge(state, None, prev_keys=prev_keys)
    if k is not None:
        return k, False, True
    k = compute_dodge_keys_policy(state, box, prev_keys=prev_keys)
    if k is not None:
        return k, True, True
    return None, False, False
