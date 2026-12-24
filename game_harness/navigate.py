"""`go_to` skill: floor-colour walkability map + A* + closed-loop steering.

Walkable space is the connected area of **floor-coloured** pixels starting from the
player's feet — not "anything that is not black".  Walls (navy brick), the black void and
decorations / NPCs / trees standing off the road are therefore never walked through, even
when they are drawn right next to the path.

The target the model gives is usually an *object* (a door, a sign, an NPC on a ledge) that
is itself off the walkable floor: the target is snapped to the nearest floor cell, so the
party walks up to it and stops in front of it.

The camera scrolls with the party, so the map is kept in world pixels: every frame the
camera shift is estimated by matching the previous view against the current one (a failed
match is reported as a scene/room change and stops the skill), the visible floor is
stamped into a coarse occupancy map, and A* plans over the observed cells only.
"""

from __future__ import annotations

import heapq
import os
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .puzzles import game_view

CELL = 4  # game pixels per map cell
PALE = (199, 227, 242)  # Kris's pale-blue head highlight (leader marker)

MAP_W = 420  # cells -> 1680 game px
MAP_H = 300  # cells -> 1200 game px
# the game collides on the player's FEET bbox, not on its (x,y) sprite origin:
# bbox = [x, y+50, x+37, y+77] -> centre offset 18.5/63.5, half extents 18.5/13.5
_FEET_CX, _FEET_CY = 18.5, 63.5
_FEET_HW, _FEET_HH = 18.5, 13.5


# --------------------------------------------------------------------------- perception
def _components(mask: np.ndarray, min_area: int = 1):
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    seen = np.zeros((h, w), dtype=bool)
    out = []
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if seen[y0, x0]:
            continue
        seen[y0, x0] = True
        stack = [(y0, x0)]
        minx = maxx = x0
        miny = maxy = y0
        n = 0
        while stack:
            y, x = stack.pop()
            n += 1
            if x < minx:
                minx = x
            elif x > maxx:
                maxx = x
            if y < miny:
                miny = y
            elif y > maxy:
                maxy = y
            if y > 0 and mask[y - 1, x] and not seen[y - 1, x]:
                seen[y - 1, x] = True
                stack.append((y - 1, x))
            if y + 1 < h and mask[y + 1, x] and not seen[y + 1, x]:
                seen[y + 1, x] = True
                stack.append((y + 1, x))
            if x > 0 and mask[y, x - 1] and not seen[y, x - 1]:
                seen[y, x - 1] = True
                stack.append((y, x - 1))
            if x + 1 < w and mask[y, x + 1] and not seen[y, x + 1]:
                seen[y, x + 1] = True
                stack.append((y, x + 1))
        if n >= min_area:
            out.append((minx, miny, maxx, maxy, n))
    return out


def detect_player(view: np.ndarray) -> Dict[str, object]:
    """Kris's pale-blue head patch gives the leader's feet point (see puzzles.detect_player)."""
    r, g, b = view[:, :, 0].astype(np.int16), view[:, :, 1].astype(np.int16), view[:, :, 2].astype(np.int16)
    mask = (np.abs(r - PALE[0]) + np.abs(g - PALE[1]) + np.abs(b - PALE[2])) < 42
    mask[:30, :] = False  # ignore the very top (diagnostic text / UI)
    pts = []
    for x0, y0, x1, y1, n in _components(mask, min_area=3):
        if x1 - x0 + 1 <= 32 and y1 - y0 + 1 <= 26:
            pts.append((x0, y0, x1, y1, n))
    if not pts:
        return {"found": False, "feet": None}
    main = max(pts, key=lambda c: c[4])
    mx, my = (main[0] + main[2]) / 2.0, (main[1] + main[3]) / 2.0
    keep = [c for c in pts if abs((c[0] + c[2]) / 2.0 - mx) <= 28 and abs((c[1] + c[3]) / 2.0 - my) <= 24]
    tot = sum(c[4] for c in keep)
    cx = sum(((c[0] + c[2]) / 2.0) * c[4] for c in keep) / tot
    max_y = max(c[3] for c in keep)
    return {"found": True, "feet": (round(cx, 1), float(max_y + 2))}


PARTY_COLOURS = (
    (77, 204, 142),   # Ralsei's green robe / hat
    (56, 112, 94),    # Ralsei's dark green
    (136, 23, 106),   # Susie's purple hair
    (246, 14, 151),   # pink scarf (Ralsei / Susie)
    (235, 0, 149),    # pink scarf shade
)
PARTY_TOL = (40, 30, 36, 36, 36)


def detect_party(view: np.ndarray) -> Dict[str, object]:
    """Kris's pale patch when visible; otherwise the party cluster as a fallback anchor.

    When the party stops, the followers stack in front of Kris and hide the pale patch.
    The fallback is the bottom-centre of the whole party cluster (only trustworthy while
    stacked — `proxy=True` makes the solver use a looser arrival tolerance).
    """
    pl = detect_player(view)
    if pl.get("found"):
        pl["proxy"] = False
        return pl
    mask = np.zeros(view.shape[:2], dtype=bool)
    for c, tol in zip(PARTY_COLOURS, PARTY_TOL):
        mask |= np.abs(view - np.array(c, dtype=np.int16)).sum(axis=2) < tol
    mask[:30, :] = False
    pts = []
    for x0, y0, x1, y1, n in _components(mask, min_area=8):
        if x1 - x0 + 1 <= 90 and y1 - y0 + 1 <= 90:
            pts.append((x0, y0, x1, y1, n))
    if not pts:
        return {"found": False, "feet": None, "proxy": False}
    main = max(pts, key=lambda c: c[4])
    mx, my = (main[0] + main[2]) / 2.0, (main[1] + main[3]) / 2.0
    keep = [c for c in pts if abs((c[0] + c[2]) / 2.0 - mx) <= 80 and abs((c[1] + c[3]) / 2.0 - my) <= 80]
    x0 = min(c[0] for c in keep)
    x1 = max(c[2] for c in keep)
    y1 = max(c[3] for c in keep)
    return {"found": True, "feet": (round((x0 + x1) / 2.0, 1), float(y1 - 1)), "proxy": True}


def sample_floor_palette(view: np.ndarray, feet: Tuple[float, float]) -> List[Tuple[int, int, int]]:
    """Dominant ground colours in a wide band at the player's feet.

    The band spans +-48 px around the feet so the party sprite is only a minor share; the
    palette is the colours that cover a real part of the band (>= 22%).  This keeps sprite
    colours (hair / scarf / pale highlight) and wall bricks out of the floor mask.
    """
    h, w, _ = view.shape
    fx, fy = int(feet[0]), int(feet[1])
    y0, y1 = max(0, fy + 3), min(h, fy + 15)
    x0, x1 = max(0, fx - 48), min(w, fx + 49)
    if y1 - y0 < 2 or x1 - x0 < 8:
        return []
    patch = view[y0:y1, x0:x1].reshape(-1, 3)
    cols, counts = np.unique(patch, axis=0, return_counts=True)
    order = np.argsort(-counts)
    total = float(counts.sum())
    out: List[Tuple[int, int, int]] = []
    for i in order[:10]:
        if counts[i] < total * 0.22:
            break
        c = tuple(int(v) for v in cols[i])
        if sum(c) < 80:
            continue  # black void is never ground
        if any(sum(abs(c[k] - o[k]) for k in range(3)) <= 36 for o in out):
            continue
        out.append(c)  # type: ignore[arg-type]
        if len(out) >= 3:
            break
    return out


def under_feet_colors(view: np.ndarray, feet: Tuple[float, float]) -> List[Tuple[int, int, int]]:
    """Ground colours around the player's feet.

    A wide box centred on the feet estimate: the party sprite is only a minority (and its
    colours are several), walls are several brick shades and the void is black (skipped), so
    the colours covering a real part of the box (>= 25%) are the ground.  This survives the
    facing-dependent feet estimate (up-facing sprites extend below the pale patch) and
    ledges (half floor / half black or wall).
    """
    h, w, _ = view.shape
    fx, fy = int(feet[0]), int(feet[1])
    y0, y1 = max(0, fy - 14), min(h, fy + 15)
    x0, x1 = max(0, fx - 30), min(w, fx + 31)
    patch = view[y0:y1, x0:x1].reshape(-1, 3)
    keep = patch[patch.sum(axis=1) >= 80]
    if len(keep) < 50:
        return []
    cols, counts = np.unique(keep, axis=0, return_counts=True)
    order = np.argsort(-counts)
    total = float(counts.sum())
    out: List[Tuple[int, int, int]] = []
    for i in order[:8]:
        if counts[i] < total * 0.25:
            break
        c = tuple(int(v) for v in cols[i])
        if all(sum(abs(c[k] - o[k]) for k in range(3)) > 30 for o in out):
            out.append(c)  # type: ignore[arg-type]
        if len(out) >= 2:
            break
    return out


def floor_mask(view: np.ndarray, palette: Sequence[Tuple[int, int, int]], tol: int = 30) -> np.ndarray:
    mask = np.zeros(view.shape[:2], dtype=bool)
    for c in palette:
        d = np.abs(view - np.array(c, dtype=np.int16)).sum(axis=2)
        mask |= d < tol
    return mask


def coarse_mask(mask: np.ndarray, frac: float = 0.55) -> np.ndarray:
    """1 px = 1 game px -> CELL-sized cells; a cell is floor when enough of it is floor."""
    h, w = mask.shape
    ch, cw = h // CELL, w // CELL
    if ch == 0 or cw == 0:
        return np.zeros((0, 0), dtype=bool)
    m = mask[: ch * CELL, : cw * CELL].reshape(ch, CELL, cw, CELL).mean(axis=(1, 3))
    return m >= frac


def connected_from(mask: np.ndarray, seed: Tuple[int, int]) -> np.ndarray:
    """Flood fill (4-connected) of `mask` starting at cell `seed`."""
    h, w = mask.shape
    out = np.zeros_like(mask, dtype=bool)
    sx, sy = seed
    if not (0 <= sx < w and 0 <= sy < h) or not mask[sy, sx]:
        return out
    stack = [(sy, sx)]
    out[sy, sx] = True
    while stack:
        y, x = stack.pop()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not out[ny, nx]:
                out[ny, nx] = True
                stack.append((ny, nx))
    return out


# --------------------------------------------------------------------------- camera tracking
class CameraTracker:
    """Estimate the camera offset (world px of the view's top-left) by frame matching."""

    def __init__(self) -> None:
        self.cam = [0.0, 0.0]
        self.prev: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.cam = [0.0, 0.0]
        self.prev = None

    @staticmethod
    def _thumb(view: np.ndarray) -> np.ndarray:
        h, w, _ = view.shape
        th, tw = h // 4, w // 4
        return view[: th * 4, : tw * 4].reshape(th, 4, tw, 4, 3).mean(axis=(1, 3)).astype(np.float32)

    def update(self, view: np.ndarray, max_shift: int = 6) -> Tuple[bool, float]:
        """Return (scene_ok, best_mean_abs_diff).  Updates `cam` by the estimated shift."""
        cur = self._thumb(view)
        if self.prev is None or self.prev.shape != cur.shape:
            self.prev = cur
            return True, 0.0
        prev = self.prev
        th, tw, _ = cur.shape
        best = (1e18, 0, 0)
        margin = 4
        for dy in range(-max_shift, max_shift + 1):
            for dx in range(-max_shift, max_shift + 1):
                # cur[y, x] should match prev[y + dy, x + dx]
                ya0, ya1 = max(0, -dy), min(th, th - dy)
                xa0, xa1 = max(0, -dx), min(tw, tw - dx)
                if ya1 - ya0 <= margin or xa1 - xa0 <= margin:
                    continue
                a = cur[ya0:ya1, xa0:xa1]
                b = prev[ya0 + dy : ya1 + dy, xa0 + dx : xa1 + dx]
                err = float(np.abs(a - b).mean())
                if err < best[0]:
                    best = (err, dx, dy)
        err, dx, dy = best
        # prev[cell] == cur[cell - (dx, dy)]: the content moved by (-dx, -dy) cells on screen,
        # i.e. the camera moved by (+dx, +dy) * 4 game px.
        self.cam[0] += dx * 4.0
        self.cam[1] += dy * 4.0
        self.prev = cur
        return (err < 26.0), err


# --------------------------------------------------------------------------- map + A*
class WalkMap:
    """Coarse world occupancy grid: 1 floor, 0 blocked, -1 unknown."""

    def __init__(self, w: int = MAP_W, h: int = MAP_H, origin: int = 0) -> None:
        self.grid = np.full((h, w), -1, dtype=np.int8)
        self.origin = origin

    def load_bridge(self, state: Dict[str, object]) -> None:
        """Paint the exact 20-px walkability grid from the in-game bridge into this 4-px map."""
        grid = state.get("grid") or []
        cell = int(state.get("grid_cell") or 20)
        k = max(1, cell // CELL)
        self.grid[:] = 0  # the bridge covers the whole room: nothing is unknown
        h, w = self.grid.shape
        for j, row in enumerate(grid):  # type: ignore[union-attr]
            for i, ch in enumerate(str(row)):
                if ch == ".":
                    y0, x0 = j * k, i * k
                    y1, x1 = min(h, y0 + k), min(w, x0 + k)
                    if y1 > y0 and x1 > x0:
                        self.grid[y0:y1, x0:x1] = 1

    def update(self, visible: np.ndarray, cam: Sequence[float]) -> None:
        """Stamp a CELL-resolution visibility mask (floor True / blocked False)."""
        ch, cw = visible.shape
        ox = int(round(cam[0] / CELL)) + self.origin
        oy = int(round(cam[1] / CELL)) + self.origin
        x0, y0 = max(0, ox), max(0, oy)
        x1, y1 = min(self.grid.shape[1], ox + cw), min(self.grid.shape[0], oy + ch)
        if x1 <= x0 or y1 <= y0:
            return
        sub = visible[y0 - oy : y1 - oy, x0 - ox : x1 - ox]
        # never turn a known floor cell back into blocked (sprites/trees walk over the floor)
        cur = self.grid[y0:y1, x0:x1]
        cur[sub] = 1
        cur[(~sub) & (cur == -1)] = 0

    def world_to_cell(self, wx: float, wy: float) -> Tuple[int, int]:
        return int(round(wx / CELL)) + self.origin, int(round(wy / CELL)) + self.origin

    def cell_to_world(self, cx: int, cy: int) -> Tuple[float, float]:
        return (cx - self.origin) * CELL + CELL / 2.0, (cy - self.origin) * CELL + CELL / 2.0

    def _inflate(self, blocked: np.ndarray, r: int) -> np.ndarray:
        if r <= 0:
            return blocked
        out = blocked.copy()
        h, w = blocked.shape
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx == 0 and dy == 0:
                    continue
                ys0, ys1 = max(0, dy), min(h, h + dy)
                xs0, xs1 = max(0, dx), min(w, w + dx)
                out[ys0:ys1, xs0:xs1] |= blocked[ys0 - dy : ys1 - dy, xs0 - dx : xs1 - dx]
        return out

    def nearest_floor(self, cx: int, cy: int, radius: int = 20) -> Optional[Tuple[int, int]]:
        g = self.grid
        h, w = g.shape
        best = None
        best_d = 1e18
        for y in range(max(0, cy - radius), min(h, cy + radius + 1)):
            xs = np.nonzero(g[y, max(0, cx - radius) : min(w, cx + radius + 1)] == 1)[0]
            for xo in xs:
                x = max(0, cx - radius) + int(xo)
                d = (x - cx) ** 2 + (y - cy) ** 2
                if d < best_d:
                    best_d = d
                    best = (x, y)
        return best

    def reachable(self, floor: np.ndarray, start: Tuple[int, int], max_cells: int = 400000) -> np.ndarray:
        """4-connected flood fill of `floor` from `start` (boolean cell mask)."""
        from collections import deque

        h, w = floor.shape
        seen = np.zeros((h, w), dtype=bool)
        sx, sy = start
        if not (0 <= sx < w and 0 <= sy < h and floor[sy, sx]):
            return seen
        dq = deque([(sx, sy)])
        seen[sy, sx] = True
        n = 0
        while dq:
            x, y = dq.popleft()
            n += 1
            if n > max_cells:
                break
            if x + 1 < w and floor[y, x + 1] and not seen[y, x + 1]:
                seen[y, x + 1] = True
                dq.append((x + 1, y))
            if x - 1 >= 0 and floor[y, x - 1] and not seen[y, x - 1]:
                seen[y, x - 1] = True
                dq.append((x - 1, y))
            if y + 1 < h and floor[y + 1, x] and not seen[y + 1, x]:
                seen[y + 1, x] = True
                dq.append((x + 1 - 1, y + 1))
            if y - 1 >= 0 and floor[y - 1, x] and not seen[y - 1, x]:
                seen[y - 1, x] = True
                dq.append((x, y - 1))
        return seen

    def _nearest_in(self, mask: np.ndarray, cx: int, cy: int, radius: int) -> Optional[Tuple[int, int]]:
        h, w = mask.shape
        best = None
        best_d = 1e18
        x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
        y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
        ys, xs = np.nonzero(mask[y0:y1, x0:x1])
        for yo, xo in zip(ys, xs):
            x = x0 + int(xo)
            y = y0 + int(yo)
            d = (x - cx) * (x - cx) + (y - cy) * (y - cy)
            if d < best_d:
                best_d = d
                best = (x, y)
        return best

    def plan(
        self,
        start_world: Tuple[float, float],
        goal_world: Tuple[float, float],
        inflate: int = 3,
        goal_snap: int = 24,
        start_snap: int = 10,
    ) -> Optional[List[Tuple[float, float]]]:
        """A* over observed floor cells; returns world-px waypoints (cell centres)."""
        sc = self.world_to_cell(*start_world)
        gc0 = self.world_to_cell(*goal_world)
        sc = self.nearest_floor(sc[0], sc[1], radius=start_snap)
        if sc is None:
            return None
        g = self.grid
        h, w = g.shape
        # A door on the room edge can have a tiny floor sliver beside it that is not
        # connected to where the player stands: snap the goal to the nearest cell that
        # is reachable from the start instead of the nearest cell by distance alone.
        reach_radius = goal_snap
        for r in (inflate, 1, 0):
            blocked = g != 1
            if r > 0:
                blocked = self._inflate(blocked, r)
            if blocked[sc[1], sc[0]]:
                continue
            floor = ~blocked
            reach = self.reachable(floor, sc)
            gc = self._nearest_in(reach, gc0[0], gc0[1], reach_radius)
            if gc is None:
                continue
            path = self._astar(blocked, sc, gc)
            if path:
                return [self.cell_to_world(x, y) for x, y in path]
        return None

    @staticmethod
    def _astar(blocked: np.ndarray, start: Tuple[int, int], goal: Tuple[int, int]) -> List[Tuple[int, int]]:
        h, w = blocked.shape
        sx, sy = start
        gx, gy = goal
        openq: List[Tuple[float, int, int]] = [(0.0, sx, sy)]
        came: Dict[Tuple[int, int], Tuple[int, int]] = {}
        gscore: Dict[Tuple[int, int], float] = {(sx, sy): 0.0}
        closed = set()
        d = 2 ** 0.5
        while openq:
            f, x, y = heapq.heappop(openq)
            if (x, y) in closed:
                continue
            if (x, y) == (gx, gy):
                path = [(x, y)]
                cur = (x, y)
                while cur in came:
                    cur = came[cur]
                    path.append(cur)
                path.reverse()
                return path
            closed.add((x, y))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                nx, ny = x + dx, y + dy
                if not (0 <= nx < w and 0 <= ny < h) or blocked[ny, nx]:
                    continue
                if dx and dy and (blocked[y, nx] or blocked[ny, x]):
                    continue  # no corner cutting
                step = 1.0 if (dx == 0 or dy == 0) else d
                ng = gscore[(x, y)] + step
                if ng < gscore.get((nx, ny), 1e18):
                    gscore[(nx, ny)] = ng
                    came[(nx, ny)] = (x, y)
                    hx = abs(nx - gx) + abs(ny - gy) + (d - 2.0) * min(abs(nx - gx), abs(ny - gy))
                    heapq.heappush(openq, (ng + hx, nx, ny))
        return []


    def _dilate(self, blocked: np.ndarray, rx: int, ry: int) -> np.ndarray:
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

    @staticmethod
    def nearest_free(blocked: np.ndarray, cx: int, cy: int, radius: int = 12):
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

    def plan_feet(self, start_xy, goal_world, goal_snap: int = 24, start_snap: int = 12):
        """Feet-box A*: nav position = the player's feet centre (x+18.5, y+63.5); the
        solid cells are dilated by the feet half-extent (37x27 bbox) so the path keeps
        the actual collision box clear of walls (the old point-frame path hugged walls
        and the feet clipped them -> stuck).  Returns world-px waypoints or None."""
        g = self.grid
        rx = int((_FEET_HW + CELL - 1) // CELL)   # ceil(18.5/4) = 5 cells = 20 px
        ry = int((_FEET_HH + CELL - 1) // CELL)   # ceil(13.5/4) = 4 cells = 16 px
        blocked = self._dilate(g != 1, rx, ry)
        sc = self.world_to_cell(start_xy[0] + _FEET_CX, start_xy[1] + _FEET_CY)
        sc = self.nearest_free(blocked, sc[0], sc[1], radius=start_snap)
        if sc is None:
            return None
        reach = self.reachable(~blocked, sc)
        gc0 = self.world_to_cell(goal_world[0], goal_world[1])
        gc = self._nearest_in(reach, gc0[0], gc0[1], radius=goal_snap)
        if gc is None:
            return None
        path = self._astar(blocked, sc, gc)
        if not path:
            return None
        return [self.cell_to_world(x, y) for x, y in path]


# --------------------------------------------------------------------------- skill
class GoToSolver:
    """Walk to a point given in normalised screen coordinates (0-1)."""

    def __init__(
        self,
        capture_fn: Callable[[], Image.Image],
        kbd,
        log_fn: Optional[Callable[[str], None]] = None,
        abort_fn: Optional[Callable[[], bool]] = None,
        dry_run: bool = False,
    ) -> None:
        self.capture = capture_fn
        self.kbd = kbd
        self.log = log_fn or (lambda m: None)
        self.abort_fn = abort_fn
        self.dry_run = dry_run
        self.trace: List[str] = []
        self._held: Tuple[str, ...] = ()

    def _say(self, msg: str) -> None:
        self.trace.append(f"{time.time():.3f} {msg}")
        self.log(msg)

    def _held_set(self, dirs: Sequence[str], dry: bool = False) -> None:
        want = tuple(sorted(set(dirs)))
        if want == self._held:
            return
        self._held = want
        if dry:
            return
        try:
            self.kbd.set_held(list(want))
        except Exception:
            pass

    def _stop(self) -> None:
        self._held = ()
        self._held_set(())

    def _release(self) -> None:
        if self._held:
            self._held = ()
            self._held_set(())

    def run(
        self,
        target_nx: float,
        target_ny: float,
        timeout_s: float = 12.0,
        tolerance_px: float = 7.0,
        target_obj: Optional[str] = None,
        use_bridge: bool = True,
        target_world: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, object]:
        from .perception import analyze_frame  # local import keeps module light
        from .battle import is_battle_active
        from . import bridge
        from . import overworld_dodge

        if not hasattr(self, "_ow_tracker"):
            self._ow_tracker = overworld_dodge.OverworldTracker()
            self._ow_keys = []
        t0 = time.time()
        tracker = CameraTracker()
        wmap = WalkMap()
        palette: List[Tuple[int, int, int]] = []
        votes: Dict[Tuple[int, int, int], int] = {}
        target_obj = (target_obj or "").strip() or None
        bridge_room: Optional[str] = None
        prev_arr = None
        path: Optional[List[Tuple[float, float]]] = None
        goal_world: Optional[Tuple[float, float]] = None
        wp_index = 0
        last_plan = 0.0
        last_pos: Optional[Tuple[float, float]] = None
        last_move_t = time.time()
        _dlg_since = None
        _dlg_prev_pos = None
        stuck_replans = 0
        ticks = 0
        last_log = 0.0
        used_bridge = False
        result: Dict[str, object] = {
            "arrived": False,
            "reason": "",
            "ticks": 0,
            "path_points": 0,
            "elapsed_s": 0.0,
            "bridge": False,
            "trace": self.trace,
        }
        try:
            while time.time() - t0 < timeout_s:
                if self.abort_fn is not None and self.abort_fn():
                    result["reason"] = "aborted"
                    break
                # ---------- goal-directed overworld dodge fast-path (bridge v5) ----------
                # default OFF: overworld bullets do 0 damage (data.win patch) and the dodge
                # keys fight the model's own holds.  HARNESS_OW_DODGE=1 re-enables.
                _ow_dodge_on = os.environ.get("HARNESS_OW_DODGE", "0").strip().lower() in ("1", "on", "true", "yes")
                if _ow_dodge_on and use_bridge and not self.dry_run and path is not None:
                    try:
                        ow = bridge.read_overworld()
                    except Exception:
                        ow = None
                    if ow is not None and ow.get("player") and ow.get("bullets"):
                        try:
                            near = overworld_dodge.bullets_near(ow, 280.0)
                        except Exception:
                            near = False
                        if near:
                            try:
                                if bridge.read_bullets() is not None:
                                    self._release()
                                    result["reason"] = "battle"
                                    break
                            except Exception:
                                pass
                            now_fp = time.time()
                            _pb = ow["player"]["bbox"]
                            pw0 = ((float(_pb[0]) + float(_pb[2])) * 0.5, (float(_pb[1]) + float(_pb[3])) * 0.5)
                            if now_fp - last_plan > 0.8:
                                # dodging can carry the player off the old A* path: re-plan
                                # from the current position so the waypoints stay relevant
                                try:
                                    new_path = wmap.plan(pw0, goal_world)
                                    if new_path:
                                        path = new_path
                                        wp_index = min(1, len(path) - 1)
                                except Exception:
                                    pass
                                last_plan = now_fp
                            while wp_index < len(path) - 1:
                                wx0, wy0 = path[wp_index]
                                wx1, wy1 = path[wp_index + 1]
                                d0 = (wx0 - pw0[0]) ** 2 + (wy0 - pw0[1]) ** 2
                                d1 = (wx1 - pw0[0]) ** 2 + (wy1 - pw0[1]) ** 2
                                if d0 <= 8.0 ** 2 or d1 <= d0:
                                    wp_index += 1
                                else:
                                    break
                            wx, wy = path[wp_index]
                            rs = bridge.read_state()
                            ow = self._ow_tracker.update(ow)
                            keys, info = overworld_dodge.plan_step(
                                ow, (wx, wy),
                                grid=(rs or {}).get("grid"),
                                cell=int((rs or {}).get("grid_cell") or 20),
                                prev_keys=self._ow_keys,
                            )
                            self._ow_keys = keys
                            self.kbd.set_held(["x"] + list(keys))
                            ticks += 1
                            if now_fp - last_log > 0.7:
                                last_log = now_fp
                                self._say(f"[go_to] dodge pos=({pw0[0]:.0f},{pw0[1]:.0f}) goal_dist={info['goal_dist']} near={info['near']:.0f} clear={info['clear']} prog={info['prog']} keys={keys}")
                            time.sleep(0.02)
                            continue
                    else:
                        self._ow_keys = []
                img = self.capture()
                view = game_view(img)
                ticks += 1
                arr, metrics = analyze_frame(img, prev_arr)
                prev_arr = arr
                hint = str(metrics.get("screen_hint") or "")
                if hint == "choice_prompt":
                    result["reason"] = "choice"
                    break
                if hint == "dialogue_box":
                    # A real dialogue freezes player movement; some white-outline dark rooms
                    # (room_cc_2f) false-positive as dialogue_box for the whole visit.  Only
                    # believe the hint when the player is NOT moving (the go_to still holds keys).
                    _p = None
                    try:
                        _bst = bridge.read_state() if use_bridge else None
                        _p = (_bst or {}).get("player")
                    except Exception:
                        _p = None
                    _moving = False
                    if _p is not None and _dlg_prev_pos is not None:
                        try:
                            _moving = (abs(float(_p[0]) - float(_dlg_prev_pos[0])) + abs(float(_p[1]) - float(_dlg_prev_pos[1]))) > 1.0
                        except Exception:
                            _moving = False
                    if _p is not None:
                        _dlg_prev_pos = _p
                    if _moving:
                        _dlg_since = None
                    else:
                        if _dlg_since is None:
                            _dlg_since = time.time()
                        if time.time() - _dlg_since > 1.2:
                            result["reason"] = "dialogue"
                            break
                else:
                    _dlg_since = None
                if is_battle_active(view):
                    result["reason"] = "battle"
                    break
                now = time.time()
                bst = bridge.read_state() if use_bridge else None
                if bst is not None and bst.get("player") is None:
                    # room transition frame: the bridge already has the new room/grid but the
                    # player instance is not there yet -> wait, never crash on bst["player"]
                    self._stop()
                    time.sleep(0.03)
                    continue
                if used_bridge and bst is None and use_bridge:
                    # the bridge file can be mid-write; wait for the next frame instead of
                    # silently switching to the screen-only path (which cannot resolve objects)
                    self._stop()
                    time.sleep(0.03)
                    continue
                pl = detect_party(view)
                feet = pl["feet"] if pl.get("found") else None
                cam = tracker.cam
                if bst is not None:
                    # ---------- bridge path: exact room grid + exact player position ----------
                    if bridge_room is None:
                        bridge_room = str(bst["room"])
                        bsize = bst.get("size") or (0, 0)
                        wmap = WalkMap(w=max(MAP_W, int(bsize[0] / CELL) + 8), h=max(MAP_H, int(bsize[1] / CELL) + 8))
                        wmap.load_bridge(bst)
                        used_bridge = True
                        result["bridge"] = True
                        self._say(f"[go_to] bridge room={bridge_room} player={bst['player']} objects={len(bst['objects'])}")
                    elif str(bst["room"]) != bridge_room:
                        self._say(f"[go_to] room changed {bridge_room} -> {bst['room']}")
                        result["reason"] = "scene_changed"
                        break
                    pw = (float(bst["player"][0]), float(bst["player"][1]))  # type: ignore[index]
                    fpw = (pw[0] + _FEET_CX, pw[1] + _FEET_CY)
                    if goal_world is None:
                        if target_world is not None:
                            goal_world = (float(target_world[0]), float(target_world[1]))
                            self._say(f"[go_to] target world {goal_world}")
                        elif target_obj:
                            ob = bridge.find_object(bst, target_obj)
                            if ob is None:
                                self._say(f"[go_to] bridge: no object matching {target_obj!r} in {bridge_room}")
                                result["reason"] = "no_path"
                                break
                            bb = ob["bbox"]  # type: ignore[index]
                            goal_world = ((float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0)
                            self._say(f"[go_to] target object {ob['object']} at ({goal_world[0]:.0f},{goal_world[1]:.0f})")
                        elif feet is not None:
                            view_w, view_h = view.shape[1], view.shape[0]
                            room_w, room_h = (bst.get("size") or (0, 0))
                            if room_w and room_h and room_w <= view_w and room_h <= view_h:
                                # the whole room fits on screen: there is no camera scrolling,
                                # so screen coordinates are world coordinates
                                goal_world = (target_nx * view_w, target_ny * view_h)
                            else:
                                # scrolling room: the CV anchor is not the leader's sprite corner
                                # (it can sit on a follower), so this stays approximate; prefer
                                # object targets (go_to --target) for exact world positions
                                goal_world = (pw[0] + target_nx * view_w - feet[0], pw[1] + target_ny * view_h - feet[1])
                        else:
                            self._stop()
                            time.sleep(0.02)
                            continue
                else:
                    # ---------- screen-only fallback (floor colour + camera tracking) ----------
                    ok, err = tracker.update(view)
                    if not ok:
                        self._say(f"[go_to] scene changed (match err {err:.1f}); handing back")
                        result["reason"] = "scene_changed"
                        break
                    if feet is None:
                        self._stop()
                        time.sleep(0.02)
                        continue
                    for c in under_feet_colors(view, feet):
                        hit = None
                        for col, _vcount in votes.items():
                            if sum(abs(c[k] - col[k]) for k in range(3)) <= 28:
                                hit = col
                                break
                        if hit is not None:
                            votes[hit] += 1
                        else:
                            votes[c] = votes.get(c, 0) + 1
                        if votes.get(hit if hit is not None else c, 0) == 3:
                            col_add = hit if hit is not None else c
                            if all(sum(abs(col_add[k] - o[k]) for k in range(3)) > 30 for o in palette):
                                palette.append(col_add)
                                self._say(f"[go_to] floor palette {palette}")
                    if not palette:
                        self._stop()
                        time.sleep(0.02)
                        continue
                    fm = floor_mask(view, palette)
                    cm = coarse_mask(fm)
                    seed = (int(feet[0]) // CELL, int(feet[1]) // CELL)
                    if not (0 <= seed[0] < cm.shape[1] and 0 <= seed[1] < cm.shape[0] and cm[seed[1], seed[0]]):
                        best = None
                        for yy in range(max(0, seed[1] - 4), min(cm.shape[0], seed[1] + 5)):
                            for xx in range(max(0, seed[0] - 4), min(cm.shape[1], seed[0] + 5)):
                                if cm[yy, xx]:
                                    dd = (xx - seed[0]) ** 2 + (yy - seed[1]) ** 2
                                    if best is None or dd < best[0]:
                                        best = (dd, xx, yy)
                        if best is not None:
                            seed = (best[1], best[2])
                    vis = connected_from(cm, seed)
                    wmap.update(vis, cam)
                    pw = (cam[0] + feet[0], cam[1] + feet[1])
                    if goal_world is None:
                        if target_obj:
                            self._say("[go_to] target object needs the game bridge (unavailable); use x/y screen coordinates")
                            result["reason"] = "no_path"
                            break
                        goal_world = (cam[0] + target_nx * view.shape[1], cam[1] + target_ny * view.shape[0])
                assert goal_world is not None
                # bridge path: the nav frame is the feet centre; CV fallback already uses
                # the detected feet as its position
                navp = fpw if used_bridge else pw
                need_plan = path is None or now - last_plan > 1.0
                if need_plan:
                    new_path = wmap.plan_feet(pw, goal_world) if used_bridge else wmap.plan(pw, goal_world)
                    if new_path is None and used_bridge:
                        new_path = wmap.plan(pw, goal_world)  # last resort: the point-frame A*
                    last_plan = now
                    if new_path is None:
                        result["reason"] = "no_path"
                        result["path_points"] = 0
                        break
                    if new_path:
                        gcx, gcy = wmap.world_to_cell(goal_world[0], goal_world[1])
                        fcell = wmap.nearest_floor(gcx, gcy, radius=24)
                        if fcell is not None:
                            fx2, fy2 = wmap.cell_to_world(*fcell)
                            result["snap_px"] = round(((fx2 - goal_world[0]) ** 2 + (fy2 - goal_world[1]) ** 2) ** 0.5, 1)
                    if path is None or len(new_path) != len(path):
                        wp_index = min(1, len(new_path) - 1)
                    path = new_path
                assert path is not None
                while wp_index < len(path) - 1:
                    wx0, wy0 = path[wp_index]
                    wx1, wy1 = path[wp_index + 1]
                    d0 = (wx0 - navp[0]) ** 2 + (wy0 - navp[1]) ** 2
                    d1 = (wx1 - navp[0]) ** 2 + (wy1 - navp[1]) ** 2
                    # advance when the waypoint is reached OR the next one is already closer
                    # (the player moves ~10 px per tick, so it regularly skips 2-3 cells)
                    if d0 <= 8.0**2 or d1 <= d0:
                        wp_index += 1
                    else:
                        break
                wx, wy = path[wp_index]
                dx, dy = wx - navp[0], wy - navp[1]
                tol = tolerance_px * (1.9 if (not used_bridge and pl.get("proxy")) else 1.0)
                if wp_index == len(path) - 1 and dx * dx + dy * dy <= tol * tol:
                    self._release()
                    result["arrived"] = True
                    result["reason"] = "arrived"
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
                # bridge walks run (hold x -> 6/8/9 px per frame vs 4): the big rooms need it
                self._held_set(list(dirs) + (["x"] if used_bridge else []), dry=self.dry_run)
                if now - last_log > 0.7:
                    last_log = now
                    self._say(f"[go_to] pos=({pw[0]:.0f},{pw[1]:.0f}) wp[{wp_index}/{len(path)}]=({wx:.0f},{wy:.0f}) dirs={''.join(d[0] for d in dirs)} bridge={used_bridge} cam=({cam[0]:.0f},{cam[1]:.0f})")
                if last_pos is not None and (navp[0] - last_pos[0]) ** 2 + (navp[1] - last_pos[1]) ** 2 > 4.0:
                    last_move_t = now
                    stuck_replans = 0
                if now - last_move_t > 0.9:
                    stuck_replans += 1
                    self._say(f"[go_to] no progress at {pw[0]:.0f},{pw[1]:.0f}; re-planning ({stuck_replans})")
                    path = None
                    last_plan = 0.0
                    last_move_t = now
                    if stuck_replans >= 3:
                        result["reason"] = "stuck"
                        break
                last_pos = navp
                time.sleep(0.008)
            else:
                result["reason"] = "timeout"
        finally:
            self._release()
            if not self.dry_run:
                try:
                    self.kbd.release_all()
                except Exception:
                    pass
            result["ticks"] = ticks
            result["elapsed_s"] = round(time.time() - t0, 2)
            if path:
                result["path_points"] = len(path)
            if not result["reason"]:
                result["reason"] = "timeout" if not result["arrived"] else "arrived"
        return result
