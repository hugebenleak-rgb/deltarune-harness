"""Equivalent GoTo simulation: replay the go_to control loop on a real room snapshot.

Purpose: observe *why* `go_to` times out / gets stuck in the big forest rooms, and
test candidate fixes offline (no game, no keys).  It combines:

  * the room's bridge snapshot (20-px walkability grid, object bboxes) — fixture,
  * the REAL `navigate.WalkMap` (4-px map, inflation, A*, reachable, snapping),
  * a replica of `GoToSolver.run`'s bridge branch (waypoint advance `d0<=8² or d1<=d0`,
    4-px direction dead-zone, 1 s re-plan, 0.9 s-stuck -> 3 re-plans, 7 px arrival,
    timeout),
  * a player movement model copied from `obj_mainchara_Step`: dark-world walk 4 px/frame
    (run = 6/8/9 px/frame), 8-way independent px/py, collision of the FEET bbox
    [x, y+50, x+37, y+77] against the solid cells, wall clamp + corner nudge.

Modes:
  frame="xy"    : current nav convention — player position = its (x,y) origin
  frame="feet"  : candidate — the player's feet centre (x+18.5, y+63.5) is the nav
                  position and the A* keeps the feet box clear of solids
  speed="walk" | "run"
  timeout_s, tol, inflate as in GoToSolver.run / WalkMap.plan

Run `python game_harness/tools/goto_sim.py` for the diagnostic table on the
forest_area1 fixture; `--trace` prints one replay's trajectory.
"""

from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness.navigate import CELL, MAP_H, MAP_W, WalkMap  # noqa: E402

FEET_L, FEET_T, FEET_R, FEET_B = 0.0, 50.0, 37.0, 77.0  # relative to the (x,y) origin
FEET_CX = (FEET_L + FEET_R) / 2.0      # 18.5
FEET_CY = (FEET_T + FEET_B) / 2.0      # 63.5
FEET_HW = (FEET_R - FEET_L) / 2.0      # 18.5
FEET_HH = (FEET_B - FEET_T) / 2.0      # 13.5


def load_state(path: str) -> Dict[str, Any]:
    st: Dict[str, Any] = {"room": "", "size": (0, 0), "player": None, "grid": [], "grid_cell": 20, "objects": []}
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    grid: List[str] = []
    for line in lines:
        if line.startswith("room="):
            st["room"] = line[5:].strip()
        elif line.startswith("size="):
            a = line[5:].split(",")
            st["size"] = (int(a[0]), int(a[1]))
        elif line.startswith("player="):
            a = line[7:].split(",")
            st["player"] = (float(a[0]), float(a[1]))
        elif line.startswith("grid="):
            a = line[5:].split(",")
            st["grid_cell"] = int(a[0])
            # a,b,c then rows
            rest = lines[lines.index(line) + 1:]
            for r in rest:
                if r.startswith("obj=") or r.startswith("save=") or r.startswith("end") or not r:
                    break
                grid.append(r)
        elif line.startswith("obj="):
            a = line[4:].split(",")
            if len(a) >= 7:
                st["objects"].append({"object": a[0], "x": float(a[1]), "y": float(a[2]),
                                      "bbox": [float(v) for v in a[3:7]]})
    st["grid"] = grid
    return st


def find_object(st: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    for o in st["objects"]:
        if str(o["object"]) == name:
            return o
    return None


def obj_center(st: Dict[str, Any], name: str) -> Optional[Tuple[float, float]]:
    o = find_object(st, name)
    if o is None:
        return None
    bb = o["bbox"]
    return ((bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0)


def _dilate(blocked: np.ndarray, rx: int, ry: int) -> np.ndarray:
    out = blocked.copy()
    h, w = blocked.shape
    for dy in range(-ry, ry + 1):
        for dx in range(-rx, rx + 1):
            if dx == 0 and dy == 0:
                continue
            ys0, ys1 = max(0, dy), min(h, h + dy)
            xs0, xs1 = max(0, dx), min(w, w + dx)
            out[ys0:ys1, xs0:xs1] |= blocked[ys0 - dy: ys1 - dy, xs0 - dx: xs1 - dx]
    return out


class GotoSim:
    """One room + the go_to controller replica."""

    def __init__(self, state: Dict[str, Any], frame: str = "xy", inflate: int = 3,
                 speed: str = "walk", timeout_s: float = 12.0, tol: float = 7.0,
                 replan_s: float = 1.0, stuck_s: float = 0.9):
        self.state = state
        self.frame = frame
        self.inflate = inflate
        self.speed_mode = speed
        self.timeout_s = timeout_s
        self.tol = tol
        self.replan_s = replan_s
        self.stuck_s = stuck_s
        W, H = state["size"]
        self.W, self.H = int(W), int(H)
        self.wmap = WalkMap(w=max(MAP_W, int(W / CELL) + 8), h=max(MAP_H, int(H / CELL) + 8))
        self.wmap.load_bridge(state)
        self.solids = []
        for j, row in enumerate(state["grid"]):
            for i, ch in enumerate(row):
                if ch == "#":
                    self.solids.append((i * 20.0, j * 20.0, i * 20.0 + 20.0, j * 20.0 + 20.0))
        self._blocked_cache: Dict[Tuple[int, int], np.ndarray] = {}

    # ---------------------------------------------------------------- geometry
    def feet(self, x: float, y: float) -> Tuple[float, float, float, float]:
        return (x + FEET_L, y + FEET_T, x + FEET_R, y + FEET_B)

    def collides(self, x: float, y: float) -> bool:
        """Feet bbox vs the solid cells (20-px blocks from the bridge grid)."""
        l, t, r, b = self.feet(x, y)
        for (sx0, sy0, sx1, sy1) in self.solids:
            if l < sx1 and r > sx0 and t < sy1 and b > sy0:
                return True
        return False

    def nav_pos(self, x: float, y: float) -> Tuple[float, float]:
        if self.frame == "feet":
            return (x + FEET_CX, y + FEET_CY)
        return (x, y)

    # ---------------------------------------------------------------- planning
    def _plan(self, x: float, y: float, goal: Tuple[float, float]) -> Optional[List[Tuple[float, float]]]:
        px, py = self.nav_pos(x, y)
        if self.frame == "xy":
            return self.wmap.plan((px, py), goal, inflate=self.inflate)
        # feet frame: use the REAL navigate.WalkMap.plan_feet (the shipped fix)
        if self.inflate == 3:
            path = self.wmap.plan_feet((x, y), goal)
            if path:
                return path
            return None
        # varied-clearance variant (diagnostics only): anisotropic dilation
        g = self.wmap.grid
        key = (self.inflate, self.inflate)
        blocked = self._blocked_cache.get(key)
        if blocked is None:
            rx = max(1, int(math.ceil(FEET_HW / CELL)))
            ry = max(1, int(math.ceil(FEET_HH / CELL)))
            blocked = _dilate(g != 1, rx + max(0, self.inflate - 3), ry + max(0, self.inflate - 3))
            self._blocked_cache[key] = blocked
        sc = self.wmap.world_to_cell(px, py)
        # nearest cell that is free in the dilated map
        sc = self._nearest_free(blocked, sc[0], sc[1], radius=12)
        if sc is None:
            return None
        h, w = blocked.shape
        sx, sy = sc
        gc0 = self.wmap.world_to_cell(*goal)
        reach = self.wmap.reachable(~blocked, (sx, sy))
        gc = self.wmap._nearest_in(reach, gc0[0], gc0[1], 24)
        if gc is None:
            return None
        path = self.wmap._astar(blocked, (sx, sy), gc)
        if not path:
            return None
        return [self.wmap.cell_to_world(cx, cy) for cx, cy in path]

    @staticmethod
    def _nearest_free(blocked: np.ndarray, cx: int, cy: int, radius: int = 12) -> Optional[Tuple[int, int]]:
        h, w = blocked.shape
        best = None
        best_d = 1e18
        for y in range(max(0, cy - radius), min(h, cy + radius + 1)):
            for x in range(max(0, cx - radius), min(w, cx + radius + 1)):
                if not blocked[y, x]:
                    d = (x - cx) ** 2 + (y - cy) ** 2
                    if d < best_d:
                        best_d = d
                        best = (x, y)
        return best

    # ---------------------------------------------------------------- movement
    def _speed(self, run_frames: int) -> float:
        if self.speed_mode == "walk":
            return 4.0
        # dark-world run: bwspeed+2 -> +4 after 10 frames -> +5 after 60
        if run_frames > 60:
            return 9.0
        if run_frames > 10:
            return 8.0
        return 6.0

    def _move(self, x: float, y: float, dirs: Sequence[str], speed: float) -> Tuple[float, float]:
        """A compact copy of obj_mainchara_Step's x/y movement with the wall clamp."""
        px = (("right" in dirs) - ("left" in dirs)) * speed
        py = (("down" in dirs) - ("up" in dirs)) * speed
        if px:
            if self.collides(x + px, y):
                # corner nudge like the game: try to slide in y (unless that key is pressed)
                for g in range(int(speed), 0, -1):
                    if "down" not in dirs and not self.collides(x + px, y - g):
                        y -= g
                        py = 0
                        break
                    if "up" not in dirs and not self.collides(x + px, y + g):
                        y += g
                        py = 0
                        break
                step = 1 if px > 0 else -1
                i = px
                while i != 0 and self.collides(x + i, y):
                    i -= step
                px = i if i != 0 else 0.0
                if self.collides(x + px, y):
                    px = 0.0
        if py:
            if self.collides(x + px, y + py):
                for g in range(int(speed), 0, -1):
                    if "right" not in dirs and not self.collides(x + px - g, y + py):
                        x -= g
                        px = 0
                        break
                    if "left" not in dirs and not self.collides(x + px + g, y + py):
                        x += g
                        px = 0
                        break
                step = 1 if py > 0 else -1
                i = py
                while i != 0 and self.collides(x + px, y + i):
                    i -= step
                py = i if i != 0 else 0.0
                if self.collides(x + px, y + py):
                    py = 0.0
        return x + px, y + py

    # ---------------------------------------------------------------- controller
    def run(self, start: Tuple[float, float], goal: Tuple[float, float], record: bool = False) -> Dict[str, Any]:
        x, y = float(start[0]), float(start[1])
        dt = 1.0 / 30.0
        path: Optional[List[Tuple[float, float]]] = None
        wp = 1
        last_plan = -1e9
        last_move_t = 0.0
        stuck_replans = 0
        frames = 0
        run_frames = 0
        trace: List[Dict[str, Any]] = []
        res: Dict[str, Any] = {"reached": False, "reason": "", "frames": 0, "time_s": 0.0,
                               "final": (x, y), "path_points": 0, "stuck_at": None,
                               "blocked_frames": 0, "replans": 0, "trace": trace}
        max_frames = int(self.timeout_s / dt)
        while frames < max_frames:
            t = frames * dt
            pos = self.nav_pos(x, y)
            need = path is None or (t - last_plan) > self.replan_s
            if need:
                new = self._plan(x, y, goal)
                last_plan = t
                res["replans"] += 1
                if new is None:
                    res["reason"] = "no_path"
                    break
                if path is None or len(new) != len(path):
                    wp = min(1, len(new) - 1)
                path = new
                res["path_points"] = len(path)
            assert path is not None
            while wp < len(path) - 1:
                wx0, wy0 = path[wp]
                wx1, wy1 = path[wp + 1]
                d0 = (wx0 - pos[0]) ** 2 + (wy0 - pos[1]) ** 2
                d1 = (wx1 - pos[0]) ** 2 + (wy1 - pos[1]) ** 2
                if d0 <= 8.0 ** 2 or d1 <= d0:
                    wp += 1
                else:
                    break
            wx, wy = path[wp]
            dx, dy = wx - pos[0], wy - pos[1]
            if wp == len(path) - 1 and dx * dx + dy * dy <= self.tol * self.tol:
                res["reached"] = True
                res["reason"] = "arrived"
                break
            dirs: List[str] = []
            if dx > 4.0:
                dirs.append("right")
            elif dx < -4.0:
                dirs.append("left")
            if dy > 4.0:
                dirs.append("down")
            elif dy < -4.0:
                dirs.append("up")
            if dirs:
                run_frames += 1
            else:
                run_frames = 0
            speed = self._speed(run_frames)
            nx, ny = self._move(x, y, dirs, speed)
            moved = (nx - x) ** 2 + (ny - y) ** 2
            if moved <= 1e-9:
                res["blocked_frames"] += 1
            x, y = nx, ny
            frames += 1
            if record and frames % 6 == 0:
                trace.append({"t": round(frames * dt, 2), "x": round(x, 1), "y": round(y, 1),
                              "wp": wp, "dirs": "".join(d[0] for d in dirs)})
            # the stuck logic (exact replica)
            if moved > 4.0:
                last_move_t = t
                stuck_replans = 0
            if t - last_move_t > self.stuck_s:
                stuck_replans += 1
                path = None
                last_plan = -1e9
                last_move_t = t
                if stuck_replans >= 3:
                    res["reason"] = "stuck"
                    res["stuck_at"] = (round(x, 1), round(y, 1))
                    break
        else:
            res["reason"] = "timeout"
        res["frames"] = frames
        res["time_s"] = round(frames * dt, 2)
        res["final"] = (round(x, 1), round(y, 1))
        res["wp"] = wp
        return res


def variants(state: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    return [
        ("current", dict(frame="xy", inflate=3, speed="walk", timeout_s=12.0)),
        ("current+30s", dict(frame="xy", inflate=3, speed="walk", timeout_s=30.0)),
        ("feet", dict(frame="feet", inflate=3, speed="walk", timeout_s=12.0)),
        ("feet+30s", dict(frame="feet", inflate=3, speed="walk", timeout_s=30.0)),
        ("current+run", dict(frame="xy", inflate=3, speed="run", timeout_s=12.0)),
        ("feet+run", dict(frame="feet", inflate=3, speed="run", timeout_s=12.0)),
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    fx = os.path.join(HERE, "fixtures", "room_forest_area1_state.txt")
    st = load_state(fx)
    door_a = obj_center(st, "obj_doorA")
    print("fixture:", st["room"], st["size"], "player", st["player"], "doorA", door_a)
    starts = [(320, 162), (510, 602), (765, 602), (943, 602), (64, 162), (759, 550), (670, 550)]
    for name, kw in variants(st):
        sim = GotoSim(st, **kw)
        row = []
        for s in starts:
            r = sim.run(s, door_a)
            row.append("%s/%.0fs%s" % (r["reason"][:4], r["time_s"], ("@%s" % (r["stuck_at"],)) if r.get("stuck_at") else ""))
        print("%-12s %s" % (name, " | ".join(row)))
    if "--trace" in argv:
        for name, kw in variants(st):
            if name in ("current", "feet+run"):
                sim = GotoSim(st, **kw)
                r = sim.run((320, 162), door_a, record=True)
                print("\n== trace", name, r["reason"], r["time_s"], r["final"])
                for t in r["trace"][:60]:
                    print("  ", t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
