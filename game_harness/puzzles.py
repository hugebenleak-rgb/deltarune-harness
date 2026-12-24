"""Timed glow-tile puzzle (room_field_puzzle2) — perception + closed-loop solver.

Mechanics, read from the decompiled chapter 1 scripts (obj_glowtilepuzz / obj_glowtile):

* The clock-looking object is the switch.  Interacting with it (enter in front) starts an
  8 s countdown (failmax = 240 frames at 30 fps).  Pressing again only works once the timer
  has run out; every press restarts the puzzle at stage 0.
* There are 3 stages (wonmax = 3).  Each stage lights up a set of tiles (room_field_puzzle2:
  stage 0 -> 1 tile, stage 1 -> 2 tiles, stage 2 -> 3 tiles).  The player must step on every
  currently lit tile; when all of them have been stepped the stage completes, the tiles
  switch off for ~4 frames and the next set lights up (~0.23 s later).
* Awaiting tile = animated spr_glowtile_step (white + rotating accent colour); stepped tile
  = solid pink (spr_glowtile_on); unlit tile = navy (spr_glowtile_off).
* Clock face = countdown: grey (spr_hourglass_switch_off) = idle; blue frames 0..8 sweep from
  full (frame 0, 8 s left) to empty (frame 8, time up).  The swept wedge (33,105,239) grows
  linearly, so the frame index is read from the dark/light ratio of the face.
* Success: clock turns off, screen shakes, a short dialogue starts and the spikes on the
  right retract.  Timeout: clock turns off, tiles reset; press the switch again to retry.

The LLM decides "solve the puzzle"; this module closes the 30 Hz loop (player tracking, tile
classification, steering) so the 8 s window is spent running instead of thinking.
"""

from __future__ import annotations

import glob
import os
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .battle import is_battle_active

_HERE = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_HERE)
SPRITE_ROOT = os.path.join(_PROJECT_ROOT, "exported_sprites", "ch1_all", "frames_4x")

GAME_H = 480
TIMED_TOTAL_S = 8.0

# 1x game-pixel colours (from the exported sprites / live frames)
FLOOR = (45, 95, 209)
CLOCK_OFF = (164, 132, 143)
CLOCK_LIGHT = (118, 163, 245)
CLOCK_DARK = (33, 105, 239)
TILE_OFF = (0, 0, 64)
TILE_ON = (255, 128, 255)
TILE_WHITE = (255, 255, 255)
STEP_ACCENTS = ((211, 179, 204), (167, 230, 153), (79, 204, 51), (255, 0, 255))
KRIS_HEAD = (199, 227, 242)

CLOCK_FACE_FRACTIONS = ()


def _load_clock_fractions() -> Tuple[float, ...]:
    """dark/(dark+light) of the 9 countdown faces, read from the exported sprite if present."""
    frames = sorted(glob.glob(os.path.join(SPRITE_ROOT, "spr_hourglass_switch_on", "frame*.png")))
    out: List[float] = []
    for f in frames:
        a = np.asarray(Image.open(f).convert("RGBA")).astype(np.int16)
        rgb, alpha = a[:, :, :3], a[:, :, 3]
        face = (alpha > 128)[:80]  # the face is the top half of the 80x160 (4x) frame
        px = rgb[:80][face]
        dark = int(np.abs(px - np.array(CLOCK_DARK)).sum(axis=1).__lt__(30).sum())
        light = int(np.abs(px - np.array(CLOCK_LIGHT)).sum(axis=1).__lt__(30).sum())
        out.append(dark / max(1, dark + light))
    return tuple(out) or (0.0661, 0.1592, 0.2459, 0.3360, 0.4228, 0.5100, 0.5968, 0.6813, 0.7510)


CLOCK_FACE_FRACTIONS = _load_clock_fractions()


def _dist(view: np.ndarray, color: Sequence[int]) -> np.ndarray:
    return np.abs(view - np.array(color, dtype=np.int16)).sum(axis=2)


def _components(mask: np.ndarray, min_area: int = 1) -> List[Tuple[int, int, int, int, int]]:
    """4-connected components of a boolean mask -> [(x0, y0, x1, y1, area)]."""
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    seen = np.zeros((h, w), dtype=bool)
    out: List[Tuple[int, int, int, int, int]] = []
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


def game_view(client_img: Image.Image) -> np.ndarray:
    """Downscale a client capture to 1 px = 1 game pixel (640x480 at 4:3, 768x480 at 16:10)."""
    w, h = client_img.size
    scale = h / float(GAME_H)
    gw = max(1, int(round(w / scale)))
    small = client_img.convert("RGB").resize((gw, GAME_H), Image.Resampling.NEAREST)
    return np.asarray(small).astype(np.int16)


def detect_clock(view: np.ndarray) -> Optional[Dict[str, object]]:
    grey = _dist(view, CLOCK_OFF) < 42
    light = _dist(view, CLOCK_LIGHT) < 48
    dark = _dist(view, CLOCK_DARK) < 40
    comps = [c for c in _components(grey | light | dark, min_area=250) if 22 <= c[2] - c[0] + 1 <= 56 and 22 <= c[3] - c[1] + 1 <= 56]
    if not comps:
        return None
    x0, y0, x1, y1, _ = max(comps, key=lambda c: c[4])
    box = view[y0 : y1 + 1, x0 : x1 + 1]
    n_grey = int((_dist(box, CLOCK_OFF) < 42).sum())
    n_light = int((_dist(box, CLOCK_LIGHT) < 48).sum())
    n_dark = int((_dist(box, CLOCK_DARK) < 40).sum())
    total = max(1, n_grey + n_light + n_dark)
    out: Dict[str, object] = {"cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0, "bbox": (x0, y0, x1, y1)}
    if n_grey / total > 0.55:
        out.update({"state": "off", "frame": None, "remaining_s": None})
        return out
    frac = n_dark / max(1, n_dark + n_light)
    frame = int(np.argmin([abs(frac - f) for f in CLOCK_FACE_FRACTIONS]))
    out.update({"state": "on", "frame": frame, "remaining_s": round((8 - frame) * TIMED_TOTAL_S / 8.0, 2)})
    return out


def _tile_state(view: np.ndarray, tile: Dict[str, object]) -> str:
    x0, y0, x1, y1 = tile["bbox"]  # type: ignore[misc]
    box = view[int(y0) : int(y1) + 1, int(x0) : int(x1) + 1]
    n_white = int(((box[:, :, 0] > 238) & (box[:, :, 1] > 238) & (box[:, :, 2] > 238)).sum())
    n_pink = int((_dist(box, TILE_ON) < 46).sum())
    n_navy = int((_dist(box, TILE_OFF) < 22).sum())
    total = max(1, box.shape[0] * box.shape[1])
    if n_white / total > 0.18:
        return "awaiting"
    if n_pink / total > 0.35:
        return "stepped"
    if n_navy / total > 0.35:
        return "off"
    return "unknown"


def detect_tiles(view: np.ndarray, floor_bbox: Tuple[int, int, int, int]) -> List[Dict[str, object]]:
    fx0, fy0, fx1, fy1 = floor_bbox
    region = np.zeros(view.shape[:2], dtype=bool)
    region[max(0, fy0 - 2) : min(view.shape[0], fy1 + 3), max(0, fx0 - 2) : min(view.shape[1], fx1 + 3)] = True
    mask = _dist(view, TILE_OFF) < 22
    mask |= _dist(view, TILE_ON) < 46
    mask |= (view[:, :, 0] > 238) & (view[:, :, 1] > 238) & (view[:, :, 2] > 238)
    for acc in STEP_ACCENTS:
        mask |= _dist(view, acc) < 46
    mask &= region
    tiles: List[Dict[str, object]] = []
    for x0, y0, x1, y1, n in _components(mask, min_area=60):
        w, h = x1 - x0 + 1, y1 - y0 + 1
        # Real glow tiles are ~36x32..36x36 squares.  This rejects the narrow dark slits
        # of the retracted exit spikes (36x12) that appear in the corridor after a stage
        # breaks a block, which would otherwise be read as extra 'awaiting' tiles.
        if not (24 <= w <= 38 and 24 <= h <= 38 and abs(w - h) <= 10 and n >= 400):
            continue
        tile: Dict[str, object] = {"cx": (x0 + x1) / 2.0, "cy": (y0 + y1) / 2.0, "bbox": (x0, y0, x1, y1)}
        tile["state"] = _tile_state(view, tile)
        tiles.append(tile)
    return tiles


def detect_player(view: np.ndarray, floor_bbox: Tuple[int, int, int, int]) -> Dict[str, object]:
    """Kris's pale-blue head patch gives the leader position; feet = bottom of the patch + 2."""
    fx0, fy0, fx1, fy1 = floor_bbox
    region = np.zeros(view.shape[:2], dtype=bool)
    region[max(0, fy0 - 60) : min(view.shape[0], fy1 + 4), max(0, fx0 - 50) : min(view.shape[1], fx1 + 50)] = True
    mask = (_dist(view, KRIS_HEAD) < 42) & region
    pts = []
    for x0, y0, x1, y1, n in _components(mask, min_area=3):
        if x1 - x0 + 1 <= 32 and y1 - y0 + 1 <= 26:
            pts.append((x0, y0, x1, y1, n))
    if not pts:
        return {"found": False, "feet": None}
    # keep the cluster around the biggest blob (the leader's head)
    main = max(pts, key=lambda c: c[4])
    mx, my = (main[0] + main[2]) / 2.0, (main[1] + main[3]) / 2.0
    keep = [c for c in pts if abs((c[0] + c[2]) / 2.0 - mx) <= 28 and abs((c[1] + c[3]) / 2.0 - my) <= 24]
    tot = sum(c[4] for c in keep)
    cx = sum(((c[0] + c[2]) / 2.0) * c[4] for c in keep) / tot
    max_y = max(c[3] for c in keep)
    return {"found": True, "head": (round(cx, 1), round(my, 1)), "feet": (round(cx, 1), float(max_y + 2))}


def detect_scene(client_img: Image.Image) -> Dict[str, object]:
    """One frame -> {ok, clock, tiles, player, floor_bbox}."""
    view = game_view(client_img)
    floor_mask = _dist(view, FLOOR) < 40
    ys, xs = np.nonzero(floor_mask)
    if len(xs) < 400:
        return {"ok": False, "clock": None, "tiles": [], "player": {"found": False, "feet": None}, "floor_bbox": None, "view": view}
    floor_bbox = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
    clock = detect_clock(view)
    tiles = detect_tiles(view, floor_bbox) if clock is not None else []
    player = detect_player(view, floor_bbox)
    floor_top_clock = None
    if clock is not None:
        cxl = max(0, int(clock["cx"]) - 25)
        cxr = min(view.shape[1], int(clock["cx"]) + 26)
        col_floor = floor_mask[:, cxl:cxr]
        rows = np.nonzero(col_floor.any(axis=1))[0]
        if len(rows):
            floor_top_clock = int(rows.min())
    return {
        "ok": True,
        "clock": clock,
        "tiles": tiles,
        "player": player,
        "floor_bbox": floor_bbox,
        "floor_top_clock": floor_top_clock,
        "view": view,
        "in_battle": bool(is_battle_active(view)),
    }


def puzzle_ui_state(img: Image.Image) -> Optional[Dict[str, object]]:
    """Lightweight observation helper for the harness: is this the glow-tile puzzle room?"""
    st = detect_scene(img)
    clock = st.get("clock")
    if not st.get("ok") or clock is None:
        return None
    return {
        "name": "glow_tiles",
        "clock": clock.get("state"),
        "remaining_s": clock.get("remaining_s"),
        "tiles": {s: sum(1 for t in st["tiles"] if t["state"] == s) for s in ("off", "awaiting", "stepped")},
        "tiles_total": len(st["tiles"]),
        "commands": ["puzzle glow_tiles"],
    }


class GlowTileSolver:
    """Closed-loop solver for the glow-tile puzzle.

    `capture_fn()` must return a fresh client-area PIL image of the game; `kbd` is a
    KeyboardController.  The solver owns the keyboard while it runs and always releases it.
    """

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
        self.log = log_fn or (lambda msg: None)
        self.abort_fn = abort_fn
        self.dry_run = dry_run
        self.trace: List[str] = []
        self._held_keys: Tuple[str, ...] = ()

    # ------------------------------------------------------------------ primitives
    def _say(self, msg: str) -> None:
        self.trace.append(f"{time.time():.3f} {msg}")
        self.log(msg)

    def _held(self, dirs: Sequence[str]) -> None:
        want = tuple(sorted(set(dirs)))
        if want == self._held_keys:
            return
        self._held_keys = want
        if self.dry_run:
            return
        try:
            self.kbd.set_held(list(want))
        except Exception:
            pass

    def _stop(self) -> None:
        self._held(())

    def _observe(self) -> Dict[str, object]:
        return detect_scene(self.capture())

    def _aborted(self) -> bool:
        return bool(self.abort_fn and self.abort_fn())

    def _steer_to(
        self,
        target_fn: Callable[[Dict[str, object]], Optional[Tuple[float, float]]],
        stop_fn: Callable[[Dict[str, object]], bool],
        timeout_s: float,
        tol: float = 7.0,
    ) -> str:
        """Hold direction keys until `stop_fn(scene)` or the feet reach the live target.

        The target is re-evaluated from every frame: the camera follows the party, so a
        fixed screen point would stay at a constant offset forever.
        """
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self._aborted():
                return "aborted"
            scene = self._observe()
            if not scene.get("ok"):
                return "lost"
            if stop_fn(scene):
                self._stop()
                return "stopped"
            player = scene["player"]
            target = target_fn(scene)
            if not player.get("found") or target is None:
                self._stop()
                time.sleep(0.03)
                continue
            fx, fy = player["feet"]
            dx = target[0] - fx
            dy = target[1] - fy
            dirs: List[str] = []
            if dx > tol:
                dirs.append("right")
            elif dx < -tol:
                dirs.append("left")
            if dy > tol:
                dirs.append("down")
            elif dy < -tol:
                dirs.append("up")
            if not dirs:
                self._stop()
                return "arrived"
            self._held(dirs)
        self._stop()
        return "timeout"

    def _tile_near(self, scene: Dict[str, object], target: Dict[str, object], radius: float = 14.0) -> Optional[Dict[str, object]]:
        best = None
        best_d = 1e9
        for t in scene.get("tiles", []):  # type: ignore[union-attr]
            d = (t["cx"] - target["cx"]) ** 2 + (t["cy"] - target["cy"]) ** 2
            if d < best_d:
                best_d = d
                best = t
        if best is not None and best_d <= radius * radius:
            return best
        return None

    def _step_on_next(self, deadline: float) -> str:
        """Walk into the nearest lit tile until it steps (re-detected every tick).

        The player's feet are steered onto the tile centre; the tile turns pink as soon as
        the leader's collision box touches it, which is the ground truth for 'counted'.
        """
        arrived_at = None
        while time.time() < deadline:
            if self._aborted():
                self._stop()
                return "aborted"
            scene = self._observe()
            if not scene.get("ok"):
                self._stop()
                return "lost"
            awaiting = [t for t in scene["tiles"] if t["state"] == "awaiting"]
            if not awaiting:
                self._stop()
                return "stepped"
            player = scene["player"]
            if not player.get("found"):
                self._stop()
                time.sleep(0.02)
                continue
            fx, fy = player["feet"]
            target = min(awaiting, key=lambda t: (t["cx"] - fx) ** 2 + (t["cy"] - fy) ** 2)
            dx = target["cx"] - fx
            dy = target["cy"] - fy
            if abs(dx) <= 5.0 and abs(dy) <= 5.0:
                # Standing on the tile centre but it is still 'awaiting': the feet estimate is
                # a few px off (facing changes the head patch).  Wiggle to force contact.
                if arrived_at is None:
                    arrived_at = time.time()
                    self._stop()
                    time.sleep(0.06)
                else:
                    k = int((time.time() - arrived_at) / 0.10) % 4
                    wiggle = (["down"], ["right"], ["up"], ["left"])[k]
                    self._held(wiggle)
                    time.sleep(0.06)
                continue
            arrived_at = None
            dirs: List[str] = []
            if dx > 5.0:
                dirs.append("right")
            elif dx < -5.0:
                dirs.append("left")
            if dy > 5.0:
                dirs.append("down")
            elif dy < -5.0:
                dirs.append("up")
            self._held(dirs)
        self._stop()
        return "timeout"

    def _sweep_tiles(self, tiles: List[Dict[str, object]], deadline: float) -> str:
        """Walk the leader through several tiles in a chain, then stop on the last one and wait.

        With a 3-person party the followers replay the leader's trail 12 and 24 frames behind
        (scr_makecaterpillar: target 12 / 24) and they also trigger the glow tiles
        (obj_glowtile collision with obj_caterpillarchara).  A stage that needs N tiles at
        once therefore wants the leader to *cross* the other tiles shortly before stopping
        on the final one: the followers are then still standing on the earlier tiles.
        The leg between two tiles is walked straight without stopping so the trail stays
        on the tile chain.
        """
        chain = [t for t in tiles]
        for k, tile in enumerate(chain):
            last = k == len(chain) - 1
            arrived_at = None
            while time.time() < deadline:
                if self._aborted():
                    self._stop()
                    return "aborted"
                scene = self._observe()
                if not scene.get("ok"):
                    self._stop()
                    return "lost"
                player = scene["player"]
                if not player.get("found"):
                    self._stop()
                    time.sleep(0.02)
                    continue
                fx, fy = player["feet"]
                dx = tile["cx"] - fx
                dy = tile["cy"] - fy
                # stop a little earlier on intermediate tiles so the trail is spaced over the chain
                stop_r = 9.0 if last else 6.0
                if abs(dx) <= stop_r and abs(dy) <= stop_r:
                    if not last:
                        break  # pass through: next tile right away (no pause)
                    if arrived_at is None:
                        arrived_at = time.time()
                        self._stop()
                        time.sleep(0.08)
                    else:
                        k2 = int((time.time() - arrived_at) / 0.10) % 4
                        self._held((["down"], ["right"], ["up"], ["left"])[k2])
                        time.sleep(0.06)
                    if time.time() - arrived_at > 1.1:
                        break
                    continue
                arrived_at = None
                dirs: List[str] = []
                if dx > 5.0:
                    dirs.append("right")
                elif dx < -5.0:
                    dirs.append("left")
                if dy > 5.0:
                    dirs.append("down")
                elif dy < -5.0:
                    dirs.append("up")
                self._held(dirs)
            # keep the same direction momentum on intermediate tiles: no stop() here
        self._stop()
        scene = self._observe()
        return "stepped" if scene.get("ok") and not [t for t in scene["tiles"] if t["state"] == "awaiting"] else "timeout"

    # ------------------------------------------------------------------ puzzle phases
    def _switch_spot(self, scene: Dict[str, object]) -> Tuple[float, float]:
        clock = scene["clock"]  # type: ignore[index]
        top = scene.get("floor_top_clock")
        if top is None:
            top = scene["floor_bbox"][1]  # type: ignore[index]
        return (float(clock["cx"]), float(top) + 6.0)

    def _press_switch(self, deadline: float) -> bool:
        """Stand right under the clock, face up, press enter until the clock turns blue."""
        scene = self._observe()
        if not scene.get("ok") or scene.get("clock") is None:
            return False
        clock = scene["clock"]
        if clock.get("state") == "on":
            return True
        sx, sy = self._switch_spot(scene)

        def live_spot(sc: Dict[str, object], _off: float = 0.0) -> Optional[Tuple[float, float]]:
            if sc.get("clock") is None or sc.get("floor_top_clock") is None:
                return None
            return (float(sc["clock"]["cx"]), float(sc["floor_top_clock"]) + 6.0 + _off)

        def at_top(sc: Dict[str, object]) -> bool:
            clk = sc.get("clock")
            top = sc.get("floor_top_clock")
            p = sc.get("player") or {}
            if not clk or top is None or not p.get("found"):
                return False
            fx, fy = p["feet"]
            return abs(fx - clk["cx"]) <= 5.0 and (fy - top) <= 16.0

        self._steer_to(live_spot, at_top, timeout_s=min(3.0, max(0.4, deadline - time.time())), tol=5.0)
        self._stop()
        for off in (0, 6, -4, 10, -7, 4):
            if time.time() > deadline:
                return False
            if self.dry_run:
                self._say(f"[puzzle] dry-run: would press enter under the clock at offset {off} (x={sx:.0f}, y={sy:.0f})")
                return False
            # face up (short tap): also nudges slightly against the top wall
            self.kbd.tap("up", hold_ms=80)
            time.sleep(0.06)
            self.kbd.tap("enter", hold_ms=100)
            time.sleep(0.22)
            sc = self._observe()
            if sc.get("clock") and sc["clock"].get("state") == "on":
                return True
            # not triggered: try another stand-off distance and press again
            self._steer_to(lambda s, _o=off: live_spot(s, _o), at_top, timeout_s=0.6, tol=4.0)
            self._stop()
        return False

    def _attempt(self, attempt: int) -> str:
        """One switch-to-finish run. Returns 'solved' | 'timeout' | 'aborted' | 'inert' | 'error'."""
        scene = self._observe()
        if not scene.get("ok") or scene.get("clock") is None:
            return "error"
        clock = scene["clock"]
        if clock.get("state") == "on":
            # a previous timer is still running: wait until it expires (max 8.5 s)
            self._say(f"[puzzle] waiting for a running clock to expire ({clock.get('remaining_s')}s left)")
            end = time.time() + 8.8
            while time.time() < end:
                time.sleep(0.15)
                sc = self._observe()
                if sc.get("clock") and sc["clock"].get("state") != "on":
                    break
        if not self._press_switch(time.time() + 3.5):
            self._say("[puzzle] switch did not activate (already solved, or the stand spot was wrong)")
            return "inert"
        t0 = time.time()
        deadline = t0 + TIMED_TOTAL_S + 0.6
        self._say(f"[puzzle] attempt {attempt}: clock on, timer started")
        stages_seen = 0
        stage_set: Optional[List[Tuple[float, float]]] = None  # positions of the current stage's tiles
        stage_t0 = time.time()
        sweep_tried_at = 0.0
        new_since = 0.0
        while time.time() < deadline:
            if self._aborted():
                self._stop()
                return "aborted"
            scene = self._observe()
            if not scene.get("ok"):
                self._stop()
                return "error"
            if scene.get("in_battle"):
                self._stop()
                self._say("[puzzle] a battle started; solver hands back")
                return "aborted"
            clock = scene.get("clock")
            elapsed = time.time() - t0
            tiles = scene["tiles"]
            awaiting = [t for t in tiles if t["state"] == "awaiting"]
            stepped = [t for t in tiles if t["state"] == "stepped"]
            clock_on = bool(clock and clock.get("state") == "on")
            if not clock_on:
                if elapsed <= 0.20:
                    self._stop()
                    time.sleep(0.02)
                    continue
                # the clock went grey: the clock only stops early when the last stage is won
                # (or the 8 s ran out).  If the current stage's tiles are all stepped it is solved.
                if stage_set is not None and not awaiting and stepped:
                    stages_seen += 1
                    self._say(f"[puzzle] solved ({stages_seen}/3) at {elapsed:.2f}s")
                    return "solved"
                break
            active_pos = [(t["cx"], t["cy"]) for t in (awaiting + stepped)]
            if stage_set is None and active_pos:
                stage_set = active_pos
                stage_t0 = time.time()
                sweep_tried_at = 0.0
            elif stage_set is not None and active_pos:
                # A stage that advanced shows tiles at positions the previous stage did not have
                # (puzzle 1: {2}->{0,1}->{1,2}; puzzle 2: {3}->{2,1}->{2,3,4}).  Tiles of the same
                # stage only ever toggle between 'awaiting' and 'stepped' at the same positions.
                fresh = [
                    p for p in active_pos
                    if all((p[0] - x) ** 2 + (p[1] - y) ** 2 > 14.0**2 for x, y in stage_set)
                ]
                if fresh:
                    if new_since == 0.0:
                        new_since = time.time()
                    elif time.time() - new_since > 0.08:
                        stages_seen += 1
                        self._say(f"[puzzle] stage {stages_seen}/3 cleared at {elapsed:.2f}s")
                        stage_set = active_pos
                        stage_t0 = time.time()
                        sweep_tried_at = 0.0
                        new_since = 0.0
                        self._stop()
                        time.sleep(0.05)
                        continue
                else:
                    new_since = 0.0
            if awaiting:
                # multi-tile stage that is stalling with the plain "nearest lit tile" walk:
                # try one straight sweep through the stage's tiles so the followers cover
                # the earlier ones (3-person stages need all tiles stepped at the same time)
                if (
                    stage_set is not None
                    and len(stage_set) >= 2
                    and time.time() - stage_t0 > 1.7
                    and time.time() - sweep_tried_at > 2.5
                    and len(awaiting) >= 2
                ):
                    sweep_tried_at = time.time()
                    player = scene.get("player") or {}
                    if player.get("found"):
                        fx, fy = player["feet"]
                        chain = sorted(awaiting, key=lambda t: (t["cx"] - fx) ** 2 + (t["cy"] - fy) ** 2)
                    else:
                        chain = list(awaiting)
                    self._say(f"[puzzle] multi-tile stage stalled ({len(stage_set)} tiles); sweep: " + " -> ".join(f"({t['cx']:.0f},{t['cy']:.0f})" for t in chain))
                    res2 = self._sweep_tiles(chain, deadline)
                    if res2 == "aborted":
                        self._stop()
                        return "aborted"
                    if res2 == "stepped":
                        continue
                res = self._step_on_next(deadline)
                if res == "stepped":
                    self._say(f"[puzzle] stepped a lit tile at {time.time() - t0:.2f}s ({len(awaiting)} lit)")
                elif res == "aborted":
                    self._stop()
                    return "aborted"
                elif res == "timeout":
                    break
            else:
                self._stop()
                time.sleep(0.02)
        self._stop()
        elapsed = time.time() - t0
        self._say(f"[puzzle] timeout at {elapsed:.2f}s (stages_done={stages_seen})")
        return "timeout"

    def run(self, max_attempts: int = 4, dry_run: bool = False) -> Dict[str, object]:
        """Solve the puzzle; returns a structured result for the model/log."""
        self.dry_run = dry_run or self.dry_run
        t_start = time.time()
        result: Dict[str, object] = {"solved": False, "attempts": 0, "elapsed_s": 0.0, "reason": "", "trace": self.trace}
        try:
            for attempt in range(1, max_attempts + 1):
                if self._aborted():
                    result["reason"] = "aborted"
                    break
                result["attempts"] = attempt
                outcome = self._attempt(attempt)
                if outcome == "solved":
                    result["solved"] = True
                    result["reason"] = "solved"
                    break
                if outcome in ("aborted", "error", "inert"):
                    result["reason"] = outcome
                    break
                # timeout: the clock is off again, loop and press the switch once more
        finally:
            self._stop()
            if not self.dry_run:
                try:
                    self.kbd.release_all()
                except Exception:
                    pass
        result["elapsed_s"] = round(time.time() - t_start, 2)
        if not result["reason"]:
            result["reason"] = "attempts exhausted"
        return result
