"""expert.py -- imitation-learning oracle for the dodge simulator.

The expert is the *real* hand-written max-min dodge planner used by the game harness,
``game_harness.battle.compute_dodge_keys_bridge`` (same candidate set, same scoring).
This module only adapts between the simulator state and the planner:

    state  = env.get_state()          # {"soul": {"bbox", "speed"}, "walls": [[box]], "bullets": [...]}
    keys   = compute_dodge_keys_bridge(planner_state)   # ["left", "up"] or [] / None
    action = keys_to_action(keys)     # 0..8, same order as env.ACTION_KEYS
                                       #   (== game_harness.battle._CANDIDATES)

Usage (behaviour cloning labels):
    from dodge_model.env import DodgeEnv
    from dodge_model.expert import expert_action
    env = DodgeEnv(seed=0)
    obs = env.reset()
    a = expert_action(env.get_state())        # int 0..8
    obs, reward, done, info = env.step(a)

If the planner returns None / [] (no soul, no box, ...) the label is 0 ("stay").
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from game_harness.battle import _CANDIDATES, compute_dodge_keys_bridge  # noqa: E402

# Same order as game_harness.battle._CANDIDATES and dodge_model.env.ACTION_KEYS:
#   0 stay, 1 left, 2 right, 3 up, 4 down, 5 left+up, 6 right+up, 7 left+down, 8 right+down
ACTION_KEYS: Tuple[Tuple[str, ...], ...] = tuple(tuple(k) for k in _CANDIDATES)
ACTION_NAMES: Tuple[str, ...] = (
    "stay", "left", "right", "up", "down",
    "left+up", "right+up", "left+down", "right+down",
)
_KEY_TO_ACTION: Dict[Tuple[str, ...], int] = {tuple(sorted(k)): i for i, k in enumerate(ACTION_KEYS)}
ACTION_TO_KEYS: Dict[int, Tuple[str, ...]] = {i: k for i, k in enumerate(ACTION_KEYS)}


def keys_to_action(keys: Optional[Sequence[str]]) -> int:
    """Map planner keys (any order) to the 9-action index; unknown/empty -> 0 (stay)."""
    if not keys:
        return 0
    try:
        norm = tuple(sorted(str(k).strip().lower() for k in keys))
    except Exception:
        return 0
    return _KEY_TO_ACTION.get(norm, 0)


def action_to_keys(action: int) -> Tuple[str, ...]:
    """Inverse of keys_to_action (0..8 -> key tuple, e.g. 7 -> ('left', 'down'))."""
    return ACTION_TO_KEYS[int(action)]


def _planner_state(state_dict: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalise a simulator/bridge state dict into what the planner reads."""
    if state_dict is None:
        return None
    if not isinstance(state_dict, dict):
        raise TypeError("state_dict must be a dict, got %r" % (type(state_dict),))
    soul = state_dict.get("soul") or {}
    sb = soul.get("bbox")
    if sb is None or len(sb) < 4:
        return None
    try:
        speed = float(soul.get("speed", 4.0) or 4.0)
    except (TypeError, ValueError):
        speed = 4.0
    bullets: List[Dict[str, Any]] = []
    for b in (state_dict.get("bullets") or []):
        bb = b.get("bbox") if hasattr(b, "get") else None
        if bb is None or len(bb) < 4:
            continue
        try:
            bullets.append({"bbox": [float(v) for v in bb[:4]],
                            "hs": float(b.get("hs", 0.0) or 0.0),
                            "vs": float(b.get("vs", 0.0) or 0.0)})
        except (TypeError, ValueError):
            continue
    walls: List[List[float]] = []
    for w in (state_dict.get("walls") or []):
        try:
            ww = [float(v) for v in w[:4]]
        except (TypeError, ValueError):
            continue
        if len(ww) == 4:
            walls.append(ww)
    return {"soul": {"bbox": [float(v) for v in sb[:4]], "speed": speed},
            "walls": walls, "bullets": bullets}


def planner_keys(state_dict: Dict[str, Any],
                 prev_keys: Optional[Sequence[str]] = None) -> List[str]:
    """Raw planner output (list of key names, [] for stay, or [] on failure)."""
    ps = _planner_state(state_dict)
    if ps is None:
        return []
    try:
        keys = compute_dodge_keys_bridge(ps, prev_keys=list(prev_keys) if prev_keys else None)
    except Exception:
        return []
    return list(keys) if keys else []


def expert_action(state_dict: Dict[str, Any],
                  prev_keys: Optional[Sequence[str]] = None) -> int:
    """Action index 0..8 chosen by game_harness.battle.compute_dodge_keys_bridge.

    ``prev_keys`` is optional hysteresis for the planner (the real bridge uses it when
    available); pass ``action_to_keys(last_action)`` for that.  Falls back to 0 (stay)
    when the planner returns None/[] or cannot run on the given state.
    """
    return keys_to_action(planner_keys(state_dict, prev_keys=prev_keys))


__all__ = ["ACTION_KEYS", "ACTION_NAMES", "ACTION_TO_KEYS", "keys_to_action",
           "action_to_keys", "planner_keys", "expert_action"]
