"""Goal-directed overworld dodging (bridge data v5).

The LLM only decides *where* to go (a `go_to` target / final goal point); this module
balances *walking toward the goal* against *avoiding the overworld bullets*
(obj_overworldbulletparent: dark-Ponman rings, scissor dancers, ...) — the same idea
as the battle max-min planner, plus a goal-progress term and room-wall checks.

Data (runtime/overworld.txt, written every game frame by the injected GML while
overworld bullets exist; world coordinates, game px / px per frame):
    player=bbox_l,bbox_t,bbox_r,bbox_b,...   + bullets wb=object,x,y,bbox...,active,damage

`OverworldTracker` adds per-frame velocities by differencing successive snapshots.
`plan_step` picks one of 9 directions (stay + 8) for the player.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .battle import _CANDIDATES

RUN_SPEED = 4.0  # px/frame while holding x (this game's overworld run); walk = 3.0


class OverworldTracker:
    """Difference successive overworld snapshots to get per-bullet velocities."""

    def __init__(self) -> None:
        self.prev: Optional[List[Dict[str, Any]]] = None
        self.t = 0.0

    def reset(self) -> None:
        self.prev = None
        self.t = 0.0

    def update(self, ow: Dict[str, Any], now: Optional[float] = None) -> Dict[str, Any]:
        """Return a copy of `ow` whose bullets carry vx/vy (px per 30fps frame)."""
        now = time.time() if now is None else now
        bullets = list(ow.get("bullets") or [])
        dt = now - self.t if self.t else 0.0
        prev = self.prev
        for i, b in enumerate(bullets):
            vx = vy = 0.0
            if prev is not None and 0.012 < dt < 0.4 and i < len(prev):
                p = prev[i]
                if p.get("object") == b.get("object"):
                    frames = dt * 30.0
                    if frames > 0.2:
                        vx = (float(b["x"]) - float(p["x"])) / frames
                        vy = (float(b["y"]) - float(p["y"])) / frames
            b["vx"] = vx
            b["vy"] = vy
        self.prev = [dict(b) for b in bullets]
        self.t = now
        return ow


def _blocked(grid: Optional[Sequence[str]], cell: int, x: float, y: float) -> bool:
    if not grid:
        return False
    cx, cy = int(x // cell), int(y // cell)
    if cy < 0 or cy >= len(grid) or cx < 0 or cx >= len(grid[cy]):
        return True
    return grid[cy][cx] == "#"


def plan_step(
    ow: Dict[str, Any],
    goal_xy: Tuple[float, float],
    grid: Optional[Sequence[str]] = None,
    cell: int = 20,
    prev_keys: Optional[Sequence[str]] = None,
    horizon: float = 4.0,
    cap: float = 36.0,
    goal_weight: float = 0.6,
    safe_band: float = 70.0,
    hit_penalty: float = 60.0,
    hit_margin: float = 8.0,
    speed: float = RUN_SPEED,
    danger_radius: float = 280.0,
) -> Tuple[List[str], Dict[str, Any]]:
    """One goal-directed dodge decision.

    Score(candidate) = min(clearance_at_horizon, cap) + goal_weight * progress_along_goal
      - clearance: min bbox-to-bbox distance from the moved player bbox to the predicted
        (velocity-extrapolated) bullet bboxes at the horizon;
      - progress: how many px the candidate advances toward `goal_xy` (world);
      - wall: candidates whose path would enter a blocked room cell are dropped;
      - small hysteresis bonus for keeping the previous direction.
    Returns (keys, info).  `keys` is a subset of battle._CANDIDATES (stay = []).
    """
    info: Dict[str, Any] = {"near": 0.0, "clear": 0.0, "prog": 0.0, "goal_dist": 0.0}
    pl = ow.get("player")
    if not pl or not pl.get("bbox"):
        return [], info
    pb = [float(v) for v in pl["bbox"][0:4]]
    pcx, pcy = (pb[0] + pb[2]) * 0.5, (pb[1] + pb[3]) * 0.5
    # nav frame = the feet centre (the bbox centre): the WalkMap waypoints and the
    # wall cells are both in that frame now; the clearance is the same bbox.
    ppx, ppy = pcx, pcy
    gx, gy = float(goal_xy[0]), float(goal_xy[1])
    gdx, gdy = gx - ppx, gy - ppy
    gdist = math.hypot(gdx, gdy) or 1.0
    ux, uy = gdx / gdist, gdy / gdist
    info["goal_dist"] = round(gdist, 1)

    bullets = []
    for b in ow.get("bullets") or []:
        if int(b.get("active", 1)) == 0:
            continue
        bb = b.get("bbox") or []
        if len(bb) < 4:
            continue
        bbx = (float(bb[0]) + float(bb[2])) * 0.5
        bby = (float(bb[1]) + float(bb[3])) * 0.5
        bullets.append((float(bb[0]) + float(b.get("vx", 0.0)) * horizon,
                        float(bb[1]) + float(b.get("vy", 0.0)) * horizon,
                        float(bb[2]) + float(b.get("vx", 0.0)) * horizon,
                        float(bb[3]) + float(b.get("vy", 0.0)) * horizon))
        info["near"] = min(info["near"] or 1e9, math.hypot(bbx - pcx, bby - pcy))
    if not bullets:
        info["near"] = 0.0

    # danger-adaptive balance: the go_to's goal pull and the dodge used to fight each other
    # (the character hovered in place while bullets closed in).  When the nearest bullet is
    # within `safe_band` the goal weight fades to 0 (pure dodge); far away it is the normal
    # goal_weight (walk toward the goal).
    nearest_now = 1e9
    pl_now = ow.get("player")
    if pl_now and pl_now.get("bbox"):
        pbn = [float(v) for v in pl_now["bbox"][0:4]]
        for b in ow.get("bullets") or []:
            if int(b.get("active", 1)) == 0:
                continue
            bb = b.get("bbox") or []
            if len(bb) < 4:
                continue
            dd = math.hypot(max(float(bb[0]) - pbn[2], pbn[0] - float(bb[2]), 0.0),
                            max(float(bb[1]) - pbn[3], pbn[1] - float(bb[3]), 0.0))
            if dd < nearest_now:
                nearest_now = dd
    danger = 0.0 if nearest_now >= safe_band else (1.0 if nearest_now <= 0.0 else 1.0 - nearest_now / safe_band)
    w_goal = goal_weight * (1.0 - danger)
    info["danger"] = round(danger, 2)

    step = speed * horizon
    prev = set(prev_keys or ())
    best = None  # (score, keys, clearance, progress)
    for keys in _CANDIDATES:
        if keys:
            dx = ("right" in keys) - ("left" in keys)
            dy = ("down" in keys) - ("up" in keys)
            k = 0.7071 if (dx and dy) else 1.0
            ox, oy = dx * k * step, dy * k * step
        else:
            ox = oy = 0.0
        # room walls: the mid and the end of the move must be walkable
        if grid is not None:
            if _blocked(grid, cell, ppx + ox * 0.5, ppy + oy * 0.5) or _blocked(grid, cell, ppx + ox, ppy + oy):
                continue
        sx0, sx1 = pb[0] + ox, pb[2] + ox
        sy0, sy1 = pb[1] + oy, pb[3] + oy
        bestd = cap
        for (bx0, by0, bx1, by1) in bullets:
            ddx = max(bx0 - sx1, sx0 - bx1, 0.0)
            ddy = max(by0 - sy1, sy0 - by1, 0.0)
            d = math.hypot(ddx, ddy)
            if d < bestd:
                bestd = d
        prog = ox * ux + oy * uy
        score = min(bestd, cap) + w_goal * prog
        if bestd < hit_margin:
            score -= hit_penalty  # never trade a predicted hit for goal progress
        if keys and set(keys) == prev:
            score += 0.5
        if best is None or score > best[0]:
            best = (score, keys, bestd, prog)
    if best is None:
        return [], info
    info["clear"] = round(best[2], 1)
    info["prog"] = round(best[3], 1)
    return list(best[1]), info


def bullets_near(ow: Dict[str, Any], radius: float = 280.0) -> bool:
    """True when an active overworld bullet is within `radius` px of the player center."""
    pl = ow.get("player")
    if not pl or not pl.get("bbox"):
        return False
    pb = [float(v) for v in pl["bbox"][0:4]]
    pcx, pcy = (pb[0] + pb[2]) * 0.5, (pb[1] + pb[3]) * 0.5
    for b in ow.get("bullets") or []:
        if int(b.get("active", 1)) == 0:
            continue
        bb = b.get("bbox") or []
        if len(bb) < 4:
            continue
        bx = (float(bb[0]) + float(bb[2])) * 0.5
        by = (float(bb[1]) + float(bb[3])) * 0.5
        if (bx - pcx) ** 2 + (by - pcy) ** 2 <= radius * radius:
            return True
    return False
