"""DodgeEnv -- a fast bullet-dodge simulator for DELTARUNE ch1 in *game pixels*.

Units: game px, 1 step = 1 frame @ 30 fps.  A full API description lives in
``dodge_model/DESIGN.md`` ("Env API") and in the docstrings below.

Quick start
-----------
>>> from dodge_model.env import DodgeEnv
>>> env = DodgeEnv(pattern=None, seed=0)          # random pattern per reset
>>> obs = env.reset(seed=0)                        # obs: float32 (6, 43, 43)
>>> obs, reward, done, info = env.step(1)          # 1 = left (see ACTION_KEYS)

Everything is deterministic for a given seed: ``DodgeEnv(seed=S)`` and
``env.reset(seed=S)`` re-create the same pattern (with the same random parameters and
the same RNG stream), and the same actions reproduce the same trajectory.

Step order (one frame):
    1. soul moves by the action (4 px/frame, diagonal 0.7071 * 4 per axis), clamped so
       that its 15x15 bbox stays inside the box;
    2. ``pattern.spawn(state, frame)`` returns new bullets; a new bullet whose bbox
       overlaps the soul (expanded by SPAWN_CLEARANCE px) is dropped (fair spawns);
    3. bullets integrate: homing bullets steer toward the soul, bouncing bullets
       reflect off the box walls, all others move linearly by (hs, vs);
    4. ``pattern.update(state, frame)`` may re-position live bullets (terrain tiles);
    5. cull: bullets with ``dead`` or fully outside the box expanded by remove_margin;
    6. collision: soul bbox vs bullet bbox (strict AABB overlap, touching is safe);
    7. reward: +1 per surviving frame, -10 and done on a hit (shaping optional).

Graze (擦弹, see ``GRAZE_*`` below): a live bullet whose bbox overlaps the 50x50
heart-shaped graze mask (spr_grazemask) centred on the soul adds TP:
first contact for that bullet -> ``grazepoints``, every later overlapping frame ->
``grazepoints / 20`` (the real game's obj_grazebox collision).  Per-bullet fields
``grazepoints`` (default 5, obj_regularbullet) and ``graze_after`` (default
grazepoints/20) come from the pattern descriptor; ``grazepoints=0`` (jigsaw bullets)
counts contacts but adds no TP; ``graze_reset=N`` lets a bullet be grazed again after
N frames (obj_spinheart 15, obj_bigscythe 3, ...).  A frame that hits gets no graze
credit.  Episode totals are exposed on the env (``graze_tp``, ``graze_events``,
``graze_contacts``, ``graze_frames``) and, on the terminal step, in
``info["graze"] = {tp, events, contacts, frames, frames_alive, rate, tp_per_frame}``.
The optional ``graze_reward`` weight adds ``graze_reward * TP_gained`` per frame to
the reward (default 0 = legacy +1 / -10 reward).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:  # imported as dodge_model.env
    from .patterns import PATTERN_NAMES, Pattern, make_pattern, pattern_id
except ImportError:  # run as a plain script from inside dodge_model/
    from patterns import PATTERN_NAMES, Pattern, make_pattern, pattern_id

# --------------------------------------------------------------------------- constants
FPS = 30
SOUL_SIZE = 15.0
SOUL_HALF = SOUL_SIZE * 0.5
SOUL_SPEED = 4.0
DIAGONAL = 0.7071
DEFAULT_BOX: Tuple[float, float] = (86.0, 87.0)
DEFAULT_MAX_FRAMES = 600
GRID_SIZE = 43
OBS_CHANNELS = 6
SPEED_NORM = 10.0          # obs ch1/ch2 divide hs, vs by this and clip to [-1, 1]
SOUL_SIGMA_CELLS = 1.25    # obs ch3 gaussian sigma in cells
REMOVE_MARGIN = 36.0       # bullets fully outside box + margin are removed
SPAWN_CLEARANCE = 2.0      # new bullets overlapping the soul (+margin) are dropped
SHAPE_CAP = 20.0           # distance (px) below which optional proximity shaping applies
HIT_PENALTY = -10.0
SURVIVE_REWARD = 1.0

# --------------------------------------------------------------------------- graze (擦弹)
# GML evidence (exported_data/chapter1/code/CodeEntries):
#   * gml_Object_obj_heart_Create_0.gml:8  -> instance_create(x+10, y+10, obj_grazebox)
#     (obj_heart's 20x20 sprite has its centre at (x+10, y+10); the grazebox is created on
#     the heart centre)
#   * obj_grazebox uses the 50x50 heart-shaped mask spr_grazemask (ch1db/sprite_evidence.tsv:
#     spr_grazemask = OBJ_DEFAULT|OBJ_MASK for obj_grazebox; frames/spr_grazemask 50x50),
#     so the graze zone is a 50x50 heart centred on the soul (15x15 damage mask).
#   * gml_Object_obj_grazebox_Collision_obj_collidebullet.gml:3-40 (global.inv < 0):
#       grazed == 0 -> grazed = 1; scr_tensionheal(grazepoints)             # first contact
#       grazed == 1 -> scr_tensionheal(grazepoints / 20)                    # later frames
#     gml_GlobalScript_scr_tensionheal.gml:1-8: global.tension += arg0 (capped at maxtension)
#   * grazepoints / grazed live on the bullet; obj_regularbullet_Create_0.gml:1-3 sets
#     grazed=0, grazepoints=5, timepoints=5.  scr_bullet_inherit.gml:5-12 copies the
#     controller's grazepoints/timepoints and resets grazed on spawn.
# The sim has no i-frames (a hit ends the episode), so global.inv < 0 holds on every frame
# that is still being played; a frame that hits does not get graze credit (in the game the
# hit sets inv >= 0 / ends the turn).
GRAZE_SIZE = 50.0
GRAZE_HALF = GRAZE_SIZE * 0.5
# Row spans (x0, x1 inclusive, 1 px units) of spr_grazemask, rows 0..49 top->bottom,
# extracted from exported_sprites/ch1_all/frames/spr_grazemask/frame00.png (alpha > 10).
# 81% of the 50x50 square is filled: a heart (round top corners, pointed bottom).
GRAZE_ROW_SPANS: Tuple[Tuple[int, int], ...] = (
    (8, 41), (7, 42), (6, 43), (5, 44), (4, 45), (3, 46), (2, 47), (1, 48),
    (0, 49), (0, 49), (0, 49), (0, 49), (0, 49), (0, 49), (0, 49), (0, 49),
    (0, 49), (0, 49), (0, 49), (0, 49), (0, 49), (0, 49), (0, 49), (0, 49),
    (0, 49), (0, 49), (0, 49), (0, 49), (0, 49), (0, 49), (0, 49), (1, 48),
    (2, 47), (3, 46), (4, 45), (5, 44), (6, 43), (7, 42), (8, 41), (9, 40),
    (10, 39), (11, 38), (12, 37), (13, 36), (14, 35), (15, 34), (16, 33), (17, 32),
    (18, 31), (19, 30),
)
DEFAULT_GRAZEPOINTS = 5.0  # obj_regularbullet_Create_0.gml:2
GRAZE_REWARD_DEFAULT = 0.0  # reward weight per TP point; 0 keeps the legacy +1/-10 reward


def _graze_bands(spans: Sequence[Tuple[int, int]]) -> Tuple[Tuple[float, float, float, float], ...]:
    """Merge equal consecutive mask rows into (y0, y1, x0, x1) bands relative to the soul centre."""
    bands: List[Tuple[float, float, float, float]] = []
    for r, (x0, x1) in enumerate(spans):
        y0 = r - GRAZE_HALF
        y1 = y0 + 1.0
        dx0 = x0 - GRAZE_HALF
        dx1 = x1 + 1.0 - GRAZE_HALF
        if bands and bands[-1][1] == y0 and bands[-1][2] == dx0 and bands[-1][3] == dx1:
            bands[-1] = (bands[-1][0], y1, dx0, dx1)
        else:
            bands.append((y0, y1, dx0, dx1))
    return tuple(bands)


GRAZE_BANDS: Tuple[Tuple[float, float, float, float], ...] = _graze_bands(GRAZE_ROW_SPANS)


def rect_graze_overlap(soul_cx: float, soul_cy: float, bbox: Sequence[float]) -> bool:
    """True if an AABB [x0,y0,x1,y1] overlaps the 50x50 heart graze mask centred on the soul.

    Strict overlap (touching does not count), same convention as damage collision.
    """
    rx0 = float(bbox[0]) - soul_cx
    ry0 = float(bbox[1]) - soul_cy
    rx1 = float(bbox[2]) - soul_cx
    ry1 = float(bbox[3]) - soul_cy
    if rx1 <= -GRAZE_HALF or rx0 >= GRAZE_HALF or ry1 <= -GRAZE_HALF or ry0 >= GRAZE_HALF:
        return False
    for (y0, y1, x0, x1) in GRAZE_BANDS:
        if ry0 < y1 and ry1 > y0 and rx0 < x1 and rx1 > x0:
            return True
    return False

# Actions in the SAME order as game_harness.battle._CANDIDATES:
#   0 stay, 1 left, 2 right, 3 up, 4 down, 5 left+up, 6 right+up, 7 left+down, 8 right+down
ACTION_KEYS: Tuple[Tuple[str, ...], ...] = (
    (),
    ("left",),
    ("right",),
    ("up",),
    ("down",),
    ("left", "up"),
    ("right", "up"),
    ("left", "down"),
    ("right", "down"),
)
ACTION_NAMES: Tuple[str, ...] = (
    "stay", "left", "right", "up", "down",
    "left+up", "right+up", "left+down", "right+down",
)
N_ACTIONS = len(ACTION_KEYS)


def _action_vec(keys: Tuple[str, ...]) -> Tuple[float, float]:
    """Per-axis velocity multiplier (px/frame at SOUL_SPEED) for one action."""
    dx = float(("right" in keys) - ("left" in keys))
    dy = float(("down" in keys) - ("up" in keys))
    k = DIAGONAL if (dx and dy) else 1.0
    return dx * k, dy * k


ACTION_VEC: Tuple[Tuple[float, float], ...] = tuple(_action_vec(k) for k in ACTION_KEYS)

_UNSET = object()


# --------------------------------------------------------------------------- helpers
def rects_overlap(a: Sequence[float], b: Sequence[float], margin: float = 0.0) -> bool:
    """Strict AABB overlap of [x0, y0, x1, y1] rects, with an optional safety margin."""
    return (a[0] - margin < b[2] and a[2] + margin > b[0]
            and a[1] - margin < b[3] and a[3] + margin > b[1])


def rect_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Euclidean distance between two [x0, y0, x1, y1] AABBs (0 if they overlap)."""
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


class _CustomPattern(Pattern):
    """Placeholder used only if a caller passes a duck-typed pattern object."""

    name = "custom"


class DodgeEnv:
    """Bullet-dodge environment (single episode).

    Parameters
    ----------
    pattern : None | str | int | Pattern
        ``None`` -> a random pattern is drawn on every ``reset``; a name (see
        ``pattern_names``) or index pins the pattern; a ``Pattern`` instance is used
        as-is (its own RNG is not reseeded by the env).
    seed : int | None
        Seed for pattern selection + pattern parameters + any env randomness.
    box_size : (W, H)
        Playable box in game px.  The box is placed at (0, 0)-(W, H) (local coords)
        and the soul starts at its centre.
    max_frames : int
        Episode limit in frames (default 600 = 20 s at 30 fps).
    shaping : float
        Optional proximity penalty in [0, 1]: while the soul bbox is within
        SHAPE_CAP px of a bullet, reward -= shaping * (1 - d / SHAPE_CAP).
        Default 0 (pure +1 / -10).
    grid_size : int
        Observation raster size (default 43 -> 2 px cells for the 86x87 box).
    remove_margin : float
        Remove bullets that are completely outside the box + this margin (px).
    graze_reward : float
        Reward weight per TP point gained from grazing (default 0 = pure +1 / -10;
        e.g. 0.05 gives +0.25 for a first-graze on a grazepoints=5 bullet).
    """

    def __init__(self, pattern: Any = None, seed: Optional[int] = None,
                 box_size: Sequence[float] = DEFAULT_BOX, max_frames: int = DEFAULT_MAX_FRAMES,
                 shaping: float = 0.0, grid_size: int = GRID_SIZE,
                 remove_margin: float = REMOVE_MARGIN,
                 graze_reward: float = GRAZE_REWARD_DEFAULT):
        W, H = float(box_size[0]), float(box_size[1])
        if W < 30.0 or H < 30.0:
            raise ValueError("box_size too small: %r" % (box_size,))
        if int(grid_size) < 8:
            raise ValueError("grid_size too small")
        self.box_size = (W, H)
        self.max_frames = int(max_frames)
        self.shaping = float(shaping)
        self.grid_size = int(grid_size)
        self.remove_margin = float(remove_margin)
        self.graze_reward = float(graze_reward)

        # static public API attributes
        self.obs_shape: Tuple[int, int, int] = (OBS_CHANNELS, self.grid_size, self.grid_size)
        self.n_actions: int = N_ACTIONS
        self.action_names: List[str] = list(ACTION_NAMES)
        self.action_keys = ACTION_KEYS
        self.pattern_names: List[str] = list(PATTERN_NAMES)
        self.pattern_ids: Dict[str, int] = {n: i for i, n in enumerate(PATTERN_NAMES)}
        self.n_patterns: int = len(PATTERN_NAMES)

        self._pattern_arg: Any = pattern
        self._rng = np.random.default_rng(None if seed is None else int(seed))
        self._seed: Optional[int] = None if seed is None else int(seed)

        # precomputed raster geometry
        G = self.grid_size
        self._cell_x = ((np.arange(G, dtype=np.float32) + 0.5) * (W / G))
        self._cell_y = ((np.arange(G, dtype=np.float32) + 0.5) * (H / G))
        self._ramp_x = (2.0 * (np.arange(G, dtype=np.float32) + 0.5) / G - 1.0).astype(np.float32)
        self._ramp_y = (2.0 * (np.arange(G, dtype=np.float32) + 0.5) / G - 1.0).astype(np.float32)

        # episode state (filled by reset)
        self.box: Tuple[float, float, float, float] = (0.0, 0.0, W, H)
        self.soul = np.array([W * 0.5, H * 0.5], dtype=np.float64)
        self.bullets: List[Dict[str, Any]] = []
        self.frame = 0
        self.done = False
        self.episode_reward = 0.0
        self.failure_info: Optional[Dict[str, Any]] = None
        self.last_info: Dict[str, Any] = {}
        # graze totals for the current episode (reset() zeroes them)
        self.graze_tp = 0.0
        self.graze_events = 0
        self.graze_contacts = 0
        self.graze_frames = 0
        self.pattern: Pattern = None  # type: ignore[assignment]
        self.pattern_id = -1
        self.pattern_name = "unset"
        self.reset()

    # ------------------------------------------------------------------ episode setup
    def reset(self, seed: Optional[int] = None, pattern: Any = _UNSET):
        """Start a new episode and return the first observation (float32).

        ``seed`` re-seeds the env (pattern choice + parameters + RNG stream).
        ``pattern`` overrides the constructor's pattern for this and later resets.
        """
        if seed is not None:
            self._seed = int(seed)
            self._rng = np.random.default_rng(self._seed)
        if pattern is not _UNSET:
            self._pattern_arg = pattern
        arg = self._pattern_arg
        custom = None
        if arg is None:
            pid = int(self._rng.integers(self.n_patterns))
        elif isinstance(arg, (int, np.integer)) and not isinstance(arg, bool):
            pid = int(pattern_id(int(arg)))
        elif isinstance(arg, str):
            pid = int(pattern_id(arg))
        elif hasattr(arg, "spawn"):
            custom = arg
            pid = int(pattern_id(arg))
        else:
            raise TypeError("pattern must be None, a name, an index or a Pattern instance, got %r" % (arg,))
        if custom is not None:
            self.pattern = custom
            self.pattern_id = pid
        else:
            # derive a child seed for the pattern's own RNG so env RNG and pattern RNG
            # stay independent yet fully deterministic for a given env seed/reset order
            child_seed = int(self._rng.integers(0, 2 ** 31 - 1))
            self.pattern = make_pattern(pid, np.random.default_rng(child_seed), box_size=self.box_size)
            self.pattern_id = pid
        self.pattern_name = PATTERN_NAMES[pid] if 0 <= pid < self.n_patterns else str(getattr(self.pattern, "name", "custom"))

        W, H = self.box_size
        self.box = (0.0, 0.0, W, H)
        self.soul = np.array([W * 0.5, H * 0.5], dtype=np.float64)
        self.bullets = []
        self.frame = 0
        self.done = False
        self.episode_reward = 0.0
        self.failure_info = None
        self.graze_tp = 0.0
        self.graze_events = 0
        self.graze_contacts = 0
        self.graze_frames = 0
        self.last_info = {"hit": False, "timeout": False, "frame": 0, "pattern": self.pattern_name,
                          "pattern_id": self.pattern_id, "failure": None, "n_bullets": 0,
                          "episode_reward": 0.0, "graze_tp": 0.0}
        return self._obs()

    # ------------------------------------------------------------------ state helpers
    def soul_bbox(self) -> List[float]:
        """Soul AABB [x0, y0, x1, y1] (15x15) centred on ``self.soul``."""
        cx, cy = float(self.soul[0]), float(self.soul[1])
        return [cx - SOUL_HALF, cy - SOUL_HALF, cx + SOUL_HALF, cy + SOUL_HALF]

    def _make_state(self) -> Dict[str, Any]:
        """Internal state view handed to pattern.spawn()/update()."""
        W, H = self.box_size
        return {
            "box": self.box, "W": W, "H": H, "frame": self.frame,
            "soul": {"cx": float(self.soul[0]), "cy": float(self.soul[1]),
                     "bbox": self.soul_bbox(), "half": SOUL_HALF, "speed": SOUL_SPEED},
            "bullets": self.bullets,
        }

    def get_state(self) -> Dict[str, Any]:
        """Planner-compatible state for ``expert.expert_action`` / the real bridge.

        {"soul": {"bbox": [x0, y0, x1, y1], "speed": 4.0},
         "walls": [[x0, y0, x1, y1]],                       # the playable box
         "bullets": [{"bbox": [...], "hs": float, "vs": float, "kind": str}, ...]}
        """
        return {
            "soul": {"bbox": self.soul_bbox(), "speed": SOUL_SPEED},
            "walls": [list(self.box)],
            "bullets": [{"bbox": list(b["bbox"]), "hs": float(b["hs"]), "vs": float(b["vs"]),
                         "kind": b.get("kind", "bullet")} for b in self.bullets
                        if not (b.get("terrain") and b["bbox"][2] <= b["bbox"][0])],
        }

    def all_bullets(self) -> List[Dict[str, Any]]:
        """Every live bullet including hidden terrain slots (debugging)."""
        return self.bullets

    def render_text(self) -> str:
        """ASCII view of the box (one character per observation cell) + a status line.

        '.' empty  '#' bullet  'S' soul cell  'X' both  ('k' marks a bouncing/homing bullet?)
        The grid rows run top -> bottom; the header carries the sampled pattern state.
        """
        G = self.grid_size
        W, H = self.box_size
        sx, sy = W / G, H / G
        chars = [["." for _ in range(G)] for _ in range(G)]
        for b in self.bullets:
            bx0, by0, bx1, by1 = b["bbox"]
            if bx1 <= bx0 or by1 <= by0:
                continue
            x = max(bx0, 0.0)
            X = min(bx1, W)
            y = max(by0, 0.0)
            Y = min(by1, H)
            if X <= x or Y <= y:
                continue
            i0, i1 = int(x / sx), min(G - 1, int((X - 1e-7) / sx))
            j0, j1 = int(y / sy), min(G - 1, int((Y - 1e-7) / sy))
            for j in range(max(0, j0), j1 + 1):
                for i in range(max(0, i0), i1 + 1):
                    chars[j][i] = "#"
        si = min(G - 1, max(0, int(float(self.soul[0]) / sx)))
        sj = min(G - 1, max(0, int(float(self.soul[1]) / sy)))
        chars[sj][si] = "X" if chars[sj][si] == "#" else "S"
        border = "+" + "-" * G + "+"
        lines = [border] + ["|" + "".join(row) + "|" for row in chars] + [border]
        kinds: Dict[str, int] = {}
        for b in self.bullets:
            kinds[str(b.get("kind", "?"))] = kinds.get(str(b.get("kind", "?")), 0) + 1
        head = ("DodgeEnv pattern=%s(%d) frame=%d/%d done=%s soul=(%.1f, %.1f) bullets=%d %s"
                % (self.pattern_name, self.pattern_id, self.frame, self.max_frames, self.done,
                   float(self.soul[0]), float(self.soul[1]), len(self.bullets), kinds))
        tail = "legend: . empty  # bullet  S soul  X overlap   (one char = %.2f x %.2f px)" % (sx, sy)
        if self.failure_info:
            tail += "\nlast hit: %s" % (self.failure_info,)
        return head + "\n" + "\n".join(lines) + "\n" + tail

    # ------------------------------------------------------------------ mechanics
    def _spawn_bullets(self, descriptors: Optional[Iterable[Dict[str, Any]]], soul_bbox: Sequence[float]) -> int:
        """Append valid new bullets; returns how many were dropped as unfair spawns."""
        if not descriptors:
            return 0
        dropped = 0
        for d in descriptors:
            bb = d.get("bbox")
            if bb is None or len(bb) < 4:
                raise ValueError("pattern %r produced a bullet without a 4-value bbox: %r" % (self.pattern_name, d))
            x0, x1 = sorted((float(bb[0]), float(bb[2])))
            y0, y1 = sorted((float(bb[1]), float(bb[3])))
            hs = float(d.get("hs", 0.0))
            vs = float(d.get("vs", 0.0))
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1, hs, vs)):
                raise ValueError("pattern %r produced a non-finite bullet: %r" % (self.pattern_name, d))
            if rects_overlap((x0, y0, x1, y1), soul_bbox, SPAWN_CLEARANCE) and not d.get("unsafe_spawn"):
                # bullets flagged unsafe_spawn model attacks that really do appear on the
                # heart (obj_spinheart: x = obj_heart.x+8 ...); they carry a short "delay"
                # before they can collide (see _spawn_bullets doc / BULLET_TYPES.md).
                dropped += 1
                continue
            b: Dict[str, Any] = {"bbox": [x0, y0, x1, y1], "hs": hs, "vs": vs,
                                 "kind": str(d.get("kind", "bullet"))}
            for k, v in d.items():
                if k not in ("bbox", "hs", "vs", "kind"):
                    b[k] = v
            if "homing" in b and isinstance(b["homing"], dict):
                b["homing"] = dict(b["homing"])
            # graze state (always per-bullet, never inherited from the descriptor)
            gp = float(b.get("grazepoints", DEFAULT_GRAZEPOINTS))
            b["grazepoints"] = gp
            b["graze_after"] = float(b.get("graze_after", gp / 20.0))
            b["grazed"] = False
            b["graze_timer"] = 0
            self.bullets.append(b)
        return dropped

    def _advance_bullets(self) -> None:
        """Integrate every bullet: homing steering first, then linear or bouncing motion."""
        bx0, by0, bx1, by1 = self.box
        scx, scy = float(self.soul[0]), float(self.soul[1])
        for b in self.bullets:
            hm = b.get("homing")
            if isinstance(hm, dict) and int(hm.get("left", 0)) > 0:
                bb = b["bbox"]
                cx, cy = (bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5
                vx, vy = float(b["hs"]), float(b["vs"])
                sp = math.hypot(vx, vy)
                cur = math.atan2(vy, vx) if sp > 1e-9 else 0.0
                des = math.atan2(scy - cy, scx - cx)
                diff = (des - cur + math.pi) % (2.0 * math.pi) - math.pi
                turn = float(hm.get("turn", 0.04))
                cur += max(-turn, min(turn, diff))
                sp = min(float(hm.get("vmax", sp)), sp + float(hm.get("accel", 0.0)))
                b["hs"] = sp * math.cos(cur)
                b["vs"] = sp * math.sin(cur)
                hm["left"] = int(hm.get("left", 0)) - 1
            if b.get("bounce"):
                x0, y0, x1, y1 = b["bbox"]
                hs, vs = float(b["hs"]), float(b["vs"])
                w = x1 - x0
                h = y1 - y0
                x0 += hs
                x1 += hs
                y0 += vs
                y1 += vs
                for _ in range(4):  # rigid-box reflection at the walls (handles overshoot)
                    if x1 > bx1:
                        over = x1 - bx1
                        x1 = bx1 - over
                        x0 = x1 - w
                        hs = -hs
                    elif x0 < bx0:
                        over = bx0 - x0
                        x0 = bx0 + over
                        x1 = x0 + w
                        hs = -hs
                    else:
                        break
                for _ in range(4):
                    if y1 > by1:
                        over = y1 - by1
                        y1 = by1 - over
                        y0 = y1 - h
                        vs = -vs
                    elif y0 < by0:
                        over = by0 - y0
                        y0 = by0 + over
                        y1 = y0 + h
                        vs = -vs
                    else:
                        break
                # if a bullet is wider than the box, keep it inside (degenerate case)
                if x1 - x0 > bx1 - bx0:
                    x0, x1 = bx0, bx1
                elif x0 < bx0:
                    x0, x1 = bx0, bx0 + w
                elif x1 > bx1:
                    x1, x0 = bx1, bx1 - w
                if y1 - y0 > by1 - by0:
                    y0, y1 = by0, by1
                elif y0 < by0:
                    y0, y1 = by0, by0 + h
                elif y1 > by1:
                    y1, y0 = by1, by1 - h
                b["bbox"] = [x0, y0, x1, y1]
                b["hs"] = hs
                b["vs"] = vs
            else:
                b["bbox"][0] += float(b["hs"])
                b["bbox"][2] += float(b["hs"])
                b["bbox"][1] += float(b["vs"])
                b["bbox"][3] += float(b["vs"])
            if "ttl" in b:  # optional limited lifetime (frames); 0 => expires after this step
                b["ttl"] = int(b["ttl"]) - 1
                if b["ttl"] <= 0:
                    b["dead"] = True
            if "delay" in b:  # optional activation delay: not collidable/grazable while > 0
                b["delay"] = max(0, int(b["delay"]) - 1)

    def _cull_bullets(self) -> None:
        bx0, by0, bx1, by1 = self.box
        m = self.remove_margin
        keep: List[Dict[str, Any]] = []
        for b in self.bullets:
            if b.get("dead"):
                continue
            x0, y0, x1, y1 = b["bbox"]
            if x1 < bx0 - m or x0 > bx1 + m or y1 < by0 - m or y0 > by1 + m:
                continue
            keep.append(b)
        self.bullets = keep

    def _collision_index(self, soul_bbox: Sequence[float]) -> int:
        sx0, sy0, sx1, sy1 = soul_bbox
        for i, b in enumerate(self.bullets):
            if int(b.get("delay", 0) or 0) > 0:
                continue
            x0, y0, x1, y1 = b["bbox"]
            if x0 < sx1 and x1 > sx0 and y0 < sy1 and y1 > sy0:
                return i
        return -1

    def _min_clearance(self, soul_bbox: Sequence[float]) -> float:
        best = SHAPE_CAP
        for b in self.bullets:
            d = rect_distance(b["bbox"], soul_bbox)
            if d < best:
                best = d
        return best

    # ------------------------------------------------------------------ graze
    def _graze_step(self, soul_bbox: Sequence[float]) -> float:
        """One frame of the obj_grazebox collision: returns TP gained this frame.

        Every live bullet whose bbox overlaps the 50x50 heart mask can graze (even
        grazepoints=0 bullets count a contact and set their grazed flag).  ``graze_reset``
        bullets become grazable again ``N`` frames after a graze (obj_spinheart: 15,
        obj_bigscythe: 3); the default (no graze_reset) matches obj_regularbullet, whose
        grazed flag is never cleared, so a bullet that stays inside the mask pays
        grazepoints/20 on every overlapping frame.
        """
        cx = (float(soul_bbox[0]) + float(soul_bbox[2])) * 0.5
        cy = (float(soul_bbox[1]) + float(soul_bbox[3])) * 0.5
        tp = 0.0
        contacts = 0
        for b in self.bullets:
            if int(b.get("delay", 0) or 0) > 0:
                continue
            reset = int(b.get("graze_reset", 0) or 0)
            if reset > 0 and b.get("grazed"):
                b["graze_timer"] = int(b.get("graze_timer", 0)) + 1
                if b["graze_timer"] >= reset:
                    b["grazed"] = False
                    b["graze_timer"] = 0
            if not rect_graze_overlap(cx, cy, b["bbox"]):
                continue
            contacts += 1
            if b.get("grazed"):
                gain = float(b.get("graze_after", 0.0))
            else:
                b["grazed"] = True
                b["graze_timer"] = 0
                self.graze_events += 1
                gain = float(b.get("grazepoints", DEFAULT_GRAZEPOINTS))
            if gain:
                tp += gain
        if contacts:
            self.graze_contacts += contacts
            self.graze_frames += 1
            self.graze_tp += tp
        return tp

    def _graze_summary(self) -> Dict[str, Any]:
        alive = max(1, int(self.frame))
        return {"tp": float(self.graze_tp), "events": int(self.graze_events),
                "contacts": int(self.graze_contacts), "frames": int(self.graze_frames),
                "frames_alive": int(self.frame),
                "rate": float(self.graze_frames) / alive,
                "tp_per_frame": float(self.graze_tp) / alive}

    # ------------------------------------------------------------------ step
    def step(self, action: int):
        """Advance one frame (30 fps).  Returns (obs, reward, done, info)."""
        if self.done:
            raise RuntimeError("episode is done; call reset() before step()")
        if isinstance(action, bool) or not isinstance(action, (int, np.integer)):
            raise TypeError("action must be an int in [0, %d], got %r" % (N_ACTIONS - 1, action))
        a = int(action)
        if not 0 <= a < N_ACTIONS:
            raise ValueError("action out of range: %r (expected 0..%d)" % (action, N_ACTIONS - 1))
        W, H = self.box_size
        self.frame += 1

        # 1. soul move + clamp to the box interior (15x15 mask)
        dx, dy = ACTION_VEC[a]
        self.soul[0] = min(max(float(self.soul[0]) + dx * SOUL_SPEED, SOUL_HALF), W - SOUL_HALF)
        self.soul[1] = min(max(float(self.soul[1]) + dy * SOUL_SPEED, SOUL_HALF), H - SOUL_HALF)
        sb = self.soul_bbox()

        # 2. pattern spawns new bullets (unsafe spawns are dropped)
        new = self.pattern.spawn(self._make_state(), self.frame)
        self._spawn_bullets(new, sb)

        # 3. integrate existing + new bullets
        self._advance_bullets()

        # 4. pattern post-integration hook (terrain tiles)
        upd = getattr(self.pattern, "update", None)
        if upd is not None:
            upd(self._make_state(), self.frame)

        # 5. cull
        self._cull_bullets()

        # 6. collision (damage first: a hit ends the turn and gets no graze credit)
        hit_idx = self._collision_index(sb)
        reward = SURVIVE_REWARD
        if self.shaping:
            d = self._min_clearance(sb)
            if d < SHAPE_CAP:
                reward -= self.shaping * (1.0 - d / SHAPE_CAP)
        step_tp = 0.0
        if hit_idx < 0:
            step_tp = self._graze_step(sb)
            if step_tp and self.graze_reward:
                reward += self.graze_reward * step_tp

        info: Dict[str, Any] = {"hit": False, "timeout": False, "frame": self.frame,
                                "pattern": self.pattern_name, "pattern_id": self.pattern_id,
                                "failure": None, "n_bullets": len(self.bullets),
                                "graze_tp": float(step_tp)}
        if hit_idx >= 0:
            b = self.bullets[hit_idx]
            reward = HIT_PENALTY
            self.done = True
            self.failure_info = {
                "frame": self.frame, "action": a, "pattern": self.pattern_name,
                "soul_bbox": [float(v) for v in sb],
                "bullet_kind": b.get("kind", "bullet"),
                "bullet_bbox": [float(v) for v in b["bbox"]],
                "bullet_hs": float(b["hs"]), "bullet_vs": float(b["vs"]),
                "n_bullets": len(self.bullets),
            }
            info["hit"] = True
            info["failure"] = self.failure_info
        elif self.frame >= self.max_frames:
            self.done = True
            info["timeout"] = True

        self.episode_reward += reward
        info["episode_reward"] = float(self.episode_reward)
        if self.done:
            info["graze"] = self._graze_summary()
        self.last_info = info
        obs = self._obs()
        return obs, float(reward), bool(self.done), info

    # ------------------------------------------------------------------ observation
    def _obs(self) -> np.ndarray:
        """float32 (6, G, G) raster of the box (G=43 by default -> 2 px cells).

        ch0  bullet occupancy (1 where any bullet bbox overlaps the cell)
        ch1  mean hs of the bullets in the cell, divided by SPEED_NORM, clipped [-1, 1]
        ch2  mean vs of the bullets in the cell, divided by SPEED_NORM, clipped [-1, 1]
        ch3  soul position: gaussian centred on the soul (peak 1, sigma 1.25 cells)
        ch4  x-position ramp: -1 at the left wall .. +1 at the right wall (per column)
        ch5  y-position ramp: -1 at the top wall  .. +1 at the bottom wall (per row)
        """
        G = self.grid_size
        W, H = self.box_size
        sx, sy = W / G, H / G
        occ = np.zeros((G, G), dtype=np.float32)
        hsum = np.zeros((G, G), dtype=np.float32)
        vsum = np.zeros((G, G), dtype=np.float32)
        cnt = np.zeros((G, G), dtype=np.float32)
        for b in self.bullets:
            bx0, by0, bx1, by1 = b["bbox"]
            ax = max(bx0, 0.0)
            bx = min(bx1, W)
            if bx <= ax:
                continue
            ay = max(by0, 0.0)
            by = min(by1, H)
            if by <= ay:
                continue
            i0 = min(max(int(ax / sx), 0), G - 1)
            i1 = min(max(int((bx - 1e-7) / sx), 0), G - 1)
            j0 = min(max(int(ay / sy), 0), G - 1)
            j1 = min(max(int((by - 1e-7) / sy), 0), G - 1)
            occ[j0:j1 + 1, i0:i1 + 1] = 1.0
            hsum[j0:j1 + 1, i0:i1 + 1] += float(b["hs"])
            vsum[j0:j1 + 1, i0:i1 + 1] += float(b["vs"])
            cnt[j0:j1 + 1, i0:i1 + 1] += 1.0

        obs = np.zeros((OBS_CHANNELS, G, G), dtype=np.float32)
        obs[0] = occ
        inv = 1.0 / np.maximum(cnt, 1.0)
        obs[1] = np.clip(hsum * inv / SPEED_NORM, -1.0, 1.0)
        obs[2] = np.clip(vsum * inv / SPEED_NORM, -1.0, 1.0)
        gx = np.exp(-0.5 * ((self._cell_x - float(self.soul[0])) / (sx * SOUL_SIGMA_CELLS)) ** 2)
        gy = np.exp(-0.5 * ((self._cell_y - float(self.soul[1])) / (sy * SOUL_SIGMA_CELLS)) ** 2)
        obs[3] = np.outer(gy, gx).astype(np.float32)
        obs[4] = self._ramp_x[None, :]
        obs[5] = self._ramp_y[:, None]
        return obs


# --------------------------------------------------------------------------- vector helper
class VecDodgeEnv:
    """Tiny synchronous vector wrapper: N independent ``DodgeEnv`` with auto-reset.

    reset() -> obs (N, C, H, W)
    step(actions) -> (obs, rewards (N,), dones (N,), infos) ; envs that finished are
    reset automatically and their terminal info is stored in ``infos[i]["final"]``.
    """

    def __init__(self, n_envs: int = 8, pattern: Any = None, seed: Optional[int] = None,
                 **kwargs: Any):
        self.n_envs = int(n_envs)
        if self.n_envs <= 0:
            raise ValueError("n_envs must be positive")
        self._seed0 = 0 if seed is None else int(seed)
        self._seed_counter = self._seed0
        self._seeded = seed is not None
        self.envs = [DodgeEnv(pattern=pattern, seed=None if seed is None else self._seed0 + 1000003 * i, **kwargs)
                     for i in range(self.n_envs)]
        e0 = self.envs[0]
        self.obs_shape = e0.obs_shape
        self.n_actions = e0.n_actions
        self.action_names = e0.action_names
        self.pattern_names = e0.pattern_names

    def reset(self, seed: Optional[int] = None) -> np.ndarray:
        if seed is not None:
            self._seed0 = int(seed)
            self._seed_counter = self._seed0
            self._seeded = True
        obs = []
        for env in self.envs:
            s = self._next_seed() if self._seeded else None
            obs.append(env.reset(seed=s))
        return np.stack(obs).astype(np.float32)

    def _next_seed(self) -> int:
        s = self._seed_counter
        self._seed_counter += 7919
        return int(s)

    def step(self, actions: Sequence[int]):
        acts = np.asarray(actions).reshape(-1)
        if acts.shape[0] != self.n_envs:
            raise ValueError("expected %d actions, got %d" % (self.n_envs, acts.shape[0]))
        obs_list: List[np.ndarray] = []
        rewards = np.zeros(self.n_envs, dtype=np.float32)
        dones = np.zeros(self.n_envs, dtype=bool)
        infos: List[Dict[str, Any]] = []
        for i, (env, a) in enumerate(zip(self.envs, acts.tolist())):
            o, r, d, info = env.step(int(a))
            rewards[i] = r
            dones[i] = d
            if d:
                info = dict(info)
                info["final"] = {k: v for k, v in info.items() if k != "obs"}
                o = env.reset(seed=self._next_seed())
            infos.append(info)
            obs_list.append(o)
        return np.stack(obs_list).astype(np.float32), rewards, dones, infos

    # convenience passthroughs -------------------------------------------------
    def get_state(self, i: int = 0) -> Dict[str, Any]:
        return self.envs[i].get_state()

    def render_text(self, i: int = 0) -> str:
        return self.envs[i].render_text()

    def close(self) -> None:
        return None


__all__ = [
    "FPS", "SOUL_SIZE", "SOUL_HALF", "SOUL_SPEED", "DIAGONAL", "DEFAULT_BOX", "DEFAULT_MAX_FRAMES",
    "GRID_SIZE", "OBS_CHANNELS", "SPEED_NORM", "SOUL_SIGMA_CELLS", "REMOVE_MARGIN",
    "SPAWN_CLEARANCE", "HIT_PENALTY", "SURVIVE_REWARD", "ACTION_KEYS", "ACTION_NAMES",
    "N_ACTIONS", "ACTION_VEC", "DodgeEnv", "VecDodgeEnv", "rects_overlap", "rect_distance",
    "GRAZE_SIZE", "GRAZE_HALF", "GRAZE_ROW_SPANS", "GRAZE_BANDS", "DEFAULT_GRAZEPOINTS",
    "GRAZE_REWARD_DEFAULT", "rect_graze_overlap",
]
