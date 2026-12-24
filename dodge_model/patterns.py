"""patterns.py -- parametric, game-inspired bullet attack patterns for DodgeEnv.

Every pattern is a small class with

  * ``configure()``      -- samples the per-episode random parameters from ``self.rng``
                            (a ``numpy.random.Generator``); call ``reset(seed)`` to re-roll.
  * ``spawn(state, frame)`` -> list of new-bullet descriptors for this frame
  * ``update(state, frame)`` (optional) -- re-position / re-velocity *live* bullets after
                            the env has integrated them and before collision (used by
                            CheckerSweep's terrain tiles).

Bullet descriptor keys (game px, px/frame):
    bbox   [x0, y0, x1, y1]  axis-aligned hitbox, box-local coords (0, 0)-(W, H)
    hs, vs                   velocity in px/frame
    kind   str               label (diamond / spade / tiles / ...) for debugging & analytics
  optional:
    bounce True              env reflects the bbox off the four box walls
    homing {"turn": rad/frame, "vmax": px/frame, "accel": px/frame^2, "left": frames}
                             env steers the bullet toward the soul for ``left`` frames
                             (generic radial chaser; unused by the shipped patterns - the
                             "homing" pattern instead does jigsaw-style axis tracking via
                             update(), see Homing)
    ttl    int               frames until the bullet expires (removed)
    any other keys are copied onto the env bullet (e.g. CheckerSweep's "terrain"/"slot").

``state`` passed to spawn()/update():
    {"box": (0, 0, W, H), "W": W, "H": H, "frame": int,
     "soul": {"cx": float, "cy": float, "bbox": [...], "half": 7.5, "speed": 4.0},
     "bullets": [live env bullet dicts]}          # box-local game px

Game facts used as inspiration (see dodge_model/DESIGN.md & dodge_model/all_objects.txt):
box ~86x87 (the recorded Rabbick fight uses a 149x149 box), soul 15x15, wspeed 4 px/frame,
30 fps; regular diamond-type bullets 10-20 px hitbox, 1.5-4.5 px/frame; blockbullet_fall
drops blocks in columns at ~5 px/frame; spadering = ring of spades; jigsaw/chase bullets
slowly track the soul; bigscythe = large hitbox crossing the box.

Calibration against the passive bridge recording (dodge_model/data/battles_20261222.jsonl,
345 frames of two Rabbick fights): real hitboxes are 15x15 (falling carrot bullets,
hs/vs = 0/7 px/frame i.e. 7 px/frame straight down) and 25x15 (thrown carrot, 4 px/frame
horizontally); the battle box there is 149x149.  Hence regular bullets here use
~2-4.5 px/frame, the vertical-drop family uses 5-7 px/frame, and every pattern scales
its counts/radii with the box size (pass ``box_size=(149, 149)`` to train on that).

All patterns are deterministic given the env seed (everything random goes through
``self.rng``).  Every pattern is designed to be survivable by a good player: holes are
at least 21 px wide (> the 15 px soul), aimed/dense spawns keep an escape lane, and
first volleys always have a warm-up delay.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_BOX: Tuple[float, float] = (86.0, 87.0)
SOUL_SIZE = 15.0
SOUL_HALF = SOUL_SIZE / 2.0
SOUL_SPEED = 4.0
TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------- helpers
def _wrap(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return (a + math.pi) % TWO_PI - math.pi


def _bb(cx: float, cy: float, w: float, h: float) -> List[float]:
    """bbox of a bullet centred at (cx, cy) with width w and height h."""
    return [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5]


def _bullet(cx: float, cy: float, w: float, h: float, hs: float, vs: float,
            kind: str = "diamond", **extra: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {"bbox": _bb(cx, cy, w, h), "hs": float(hs), "vs": float(vs), "kind": kind}
    d.update(extra)
    return d


def ring_descriptors(n: int, radius: float, size: float, speed: float, phase: float,
                     cx: float, cy: float, soul_cx: float, soul_cy: float,
                     kind: str = "spade", skip_lane: bool = True) -> List[Dict[str, Any]]:
    """A radial ring of ``n`` bullets spawned ``radius`` px around (cx, cy).

    When the soul is at/outside the ring's inner edge a lane around the soul's current
    angle is left open (1-3 bullets skipped) so the burst always has an escape gap that
    widens as the ring expands.  A soul well inside the ring is simply not in the way.
    """
    out: List[Dict[str, Any]] = []
    if n <= 0:
        return out
    da = TWO_PI / n
    soul_ang = math.atan2(soul_cy - cy, soul_cx - cx)
    soul_d = math.hypot(soul_cx - cx, soul_cy - cy)
    lane = bool(skip_lane) and soul_d > (radius - size * 0.5 - 2.0)
    skip_half = 1.25 * da
    for i in range(n):
        ang = phase + i * da
        if lane and abs(_wrap(ang - soul_ang)) < skip_half:
            continue
        bx = cx + radius * math.cos(ang)
        by = cy + radius * math.sin(ang)
        out.append(_bullet(bx, by, size, size, speed * math.cos(ang), speed * math.sin(ang), kind))
    return out


def _ray_box_dist(ox: float, oy: float, ux: float, uy: float, W: float, H: float) -> float:
    """Distance from (ox, oy) along the unit direction (ux, uy) to the box boundary."""
    ts = []
    if ux > 1e-9:
        ts.append((W - ox) / ux)
    elif ux < -1e-9:
        ts.append((0.0 - ox) / ux)
    if uy > 1e-9:
        ts.append((H - oy) / uy)
    elif uy < -1e-9:
        ts.append((0.0 - oy) / uy)
    ts = [t for t in ts if t > 0.0]
    return min(ts) if ts else 0.0


def _volley_ttl(ox: float, oy: float, aim: float, soul_cx: float, soul_cy: float,
                speed: float, life_extra: float, max_frac: float, W: float, H: float) -> int:
    """Short lifetime for aimed corner shots (frames).

    A shot travels at most ``max_frac`` of the way from its muzzle to the wall it would
    exit through, and at most ``dist(muzzle, soul) + life_extra`` px: it reaches the soul's
    position at spawn time but expires before reaching a far corner, so an expert that
    flees along the aim line to the opposite corner is not cornered by it.
    """
    exit_d = _ray_box_dist(ox, oy, math.cos(aim), math.sin(aim), W, H)
    travel = min(math.hypot(soul_cx - ox, soul_cy - oy) + life_extra, max_frac * exit_d)
    return max(8, int(round(travel / max(speed, 1e-6))))


def jigsaw_bullet(cx: float, cy: float, size: float, axis: int, track_speed: float,
                  track_frames: int, dash_speed: float, accel: float,
                  soul_cx: float, soul_cy: float, kind: str = "jigsaw") -> Dict[str, Any]:
    """Jigsaw/chase-style bullet: track the soul along one axis, then dash along it.

    axis 0: the bullet tracks the soul's x (moves horizontally), then dashes horizontally.
    axis 1: the bullet tracks the soul's y (moves vertically), then dashes vertically.
    The descriptor carries all state needed by :func:`jigsaw_update`.
    """
    coord = cx if axis == 0 else cy
    delta = (soul_cx if axis == 0 else soul_cy) - coord
    d = 1 if delta >= 0.0 else -1
    return _bullet(cx, cy, size, size, 0.0, 0.0, kind,
                   axis=int(axis), dir=int(d), phase=0, t_left=int(track_frames), speed=0.0,
                   track_speed=float(track_speed), dash_speed=float(dash_speed), accel=float(accel),
                   grazepoints=0.0)  # obj_jigsawbullet_Create_0.gml:2-4 (grazepoints = 0)


def jigsaw_update(bullets: Sequence[Dict[str, Any]], soul_cx: float, soul_cy: float) -> None:
    """Per-frame steering for jigsaw bullets (called from Pattern.update hooks).

    Velocity chosen here is applied by the env on the NEXT frame (update() runs after the
    env has already integrated the current frame).  Track phase: slide along the bullet's
    axis toward the soul's current coordinate at <= track_speed (0 while aligned).  After
    ``t_left`` frames the bullet commits: dash along the same axis (direction = towards
    the soul if it is clearly on one side, else the last tracking direction), accelerating
    to dash_speed, then straight until it leaves the box.
    """
    for b in bullets:
        if b.get("kind") != "jigsaw" or "axis" not in b or "phase" not in b:
            continue
        axis = int(b["axis"])
        bb = b["bbox"]
        cx = (bb[0] + bb[2]) * 0.5
        cy = (bb[1] + bb[3]) * 0.5
        delta = (soul_cx - cx) if axis == 0 else (soul_cy - cy)
        track_speed = float(b.get("track_speed", 2.0))
        if int(b["phase"]) == 0:
            if abs(delta) > 1.5:
                v = max(-track_speed, min(track_speed, delta))
                b["dir"] = 1 if v > 0.0 else -1
                b["speed"] = abs(v)
            else:
                v = 0.0
                b["speed"] = 0.0
            b["t_left"] = int(b.get("t_left", 0)) - 1
            if b["t_left"] <= 0:
                b["phase"] = 1
                b["speed"] = 0.35 * float(b.get("dash_speed", 4.0))
                if abs(delta) > 3.0:
                    b["dir"] = 1 if delta > 0.0 else -1
                v = int(b["dir"]) * b["speed"]
        else:
            sp = min(float(b.get("dash_speed", 4.0)), float(b["speed"]) + float(b.get("accel", 0.5)))
            b["speed"] = sp
            v = int(b["dir"]) * sp
        if axis == 0:
            b["hs"], b["vs"] = float(v), 0.0
        else:
            b["hs"], b["vs"] = 0.0, float(v)


def _random_inside_point(rng: np.random.Generator, W: float, H: float, size: float,
                         soul_cx: float, soul_cy: float, min_dist: float) -> Tuple[float, float]:
    """A bullet centre inside the box (bbox fully inside) at least min_dist from the soul."""
    lo_x, hi_x = size * 0.5 + 0.5, W - size * 0.5 - 0.5
    lo_y, hi_y = size * 0.5 + 0.5, H - size * 0.5 - 0.5
    best = (lo_x, lo_y)
    best_d = -1.0
    for _ in range(24):
        x = float(rng.uniform(lo_x, hi_x))
        y = float(rng.uniform(lo_y, hi_y))
        d = math.hypot(x - soul_cx, y - soul_cy)
        if d >= min_dist:
            return x, y
        if d > best_d:
            best_d, best = d, (x, y)
    return best


# --------------------------------------------------------------------------- base
class Pattern:
    """Base class.  Subclasses implement ``configure`` (and usually ``spawn``)."""

    name = "pattern"
    #: upper bound of the number of live bullets this pattern keeps in the env; used by
    #: tests / diagnostics (None = unbounded / mixed).
    max_live = None

    def __init__(self, rng: Optional[np.random.Generator] = None,
                 box_size: Tuple[float, float] = DEFAULT_BOX):
        if rng is None:
            rng = np.random.default_rng()
        elif not isinstance(rng, np.random.Generator):
            rng = np.random.default_rng(int(rng))
        self.rng: np.random.Generator = rng
        self.box_size = (float(box_size[0]), float(box_size[1]))
        self.W, self.H = self.box_size
        self.box = (0.0, 0.0, self.W, self.H)
        #: reference size (default box is 86x87) and scale factor for box-size aware patterns:
        #: the real Rabbick fight recorded by the bridge uses a 149x149 box, so counts/radii
        #: scale with the box while the soul and the bullet hitboxes stay the same size.
        self.S = min(self.W, self.H)
        self.k = self.S / 86.5
        self.configure()

    # -- override in subclasses -------------------------------------------------
    def configure(self) -> None:  # pragma: no cover - interface
        """Sample all per-episode parameters from self.rng."""

    def spawn(self, state: Dict[str, Any], frame: int) -> List[Dict[str, Any]]:
        return []

    def update(self, state: Dict[str, Any], frame: int) -> None:
        """Optional hook: mutate live bullets (bbox / hs / vs / dead) after integration."""

    def reset(self, seed: Optional[int] = None) -> "Pattern":
        """Re-roll the per-episode parameters (same object, new rng state)."""
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        self.configure()
        return self

    def describe(self) -> Dict[str, Any]:
        """Sampled parameters (debugging)."""
        skip = {"rng", "box_size", "box", "_slots", "_terrain", "_slot_to_bullet"}
        return {k: v for k, v in self.__dict__.items() if k not in skip and not k.startswith("_")}


# --------------------------------------------------------------------------- 1. wall / stream
class HorizontalWall(Pattern):
    """Horizontal wall / stream from one side.

    variant "wall": every ``period`` frames a full-height column of touching diamonds
    (size s, 2 px gaps) sweeps across the box; one hole (2*gap_half ~ 32-38 px) is left
    and its centre random-walks <= 18 px per wall.  The first hole starts near the box
    centre (where the soul starts).  No stream shots are mixed into the wall variant:
    a stream shot can push the planner out of the hole just before a wall arrives.
    variant "stream": one diamond every ~10-16 frames at a random y.
    (Inspired by regular diamond streams / block walls in ch1.)
    """

    name = "horizontal_wall"
    max_live = 40

    def configure(self) -> None:
        r = self.rng
        self.direction = 1 if r.random() < 0.5 else -1        # +1: left -> right
        self.variant = "wall" if r.random() < 0.65 else "stream"
        self.size = float(r.uniform(10.5, 13.5))
        self.gap_half = float(r.uniform(15.5, 18.5)) * (0.85 + 0.15 * self.k)
        self.delay0 = int(r.integers(18, 33))
        lo = self.gap_half + 4.0
        hi = self.H - self.gap_half - 4.0
        self.gc = float(min(max(self.H * 0.5 + r.uniform(-12.0, 12.0), lo), hi))
        self.max_step = 18.0
        self.next_wall = self.delay0 + 20                    # unused in stream variant
        if self.variant == "wall":
            self.speed = float(r.uniform(2.2, 3.4))
            self.period = max(30, int(round((self.W + 2.0 * self.size + float(r.uniform(20, 38))) / self.speed)))
            self._walls_made = 0
            ys = [float(y) for y in np.arange(0.0, self.H - self.size + 1e-6, self.size + 2.0)]
            if ys and ys[-1] + self.size < self.H - 1.0:
                ys.append(self.H - self.size)
            self._ys = ys
            self.stream_period = 0
        else:
            self.speed = float(r.uniform(2.8, 3.6))
            self.period = 0
            self.stream_period = int(r.integers(16, 22))
            self._ys = []
        self.stream_speed = self.speed
        self.stream_size = float(r.uniform(8.5, 11.5))
        self.stream_delay = int(r.integers(8, 21))
        self.next_stream = self.delay0 + self.stream_delay
        self.max_live = max(40, int(50 * self.k))

    def spawn(self, state, frame):
        if frame < self.delay0:
            return []
        out: List[Dict[str, Any]] = []
        if self.variant == "wall":
            if frame >= self.next_wall:
                self.next_wall += self.period
                if self._walls_made > 0:
                    lo = self.gap_half + 3.0
                    hi = self.H - self.gap_half - 3.0
                    step = float(self.rng.uniform(-self.max_step, self.max_step))
                    self.gc = float(min(max(self.gc + step, lo), hi))
                self._walls_made += 1
                s = self.size
                xc = (-s * 0.5 - 2.0) if self.direction > 0 else (self.W + s * 0.5 + 2.0)
                hs = self.direction * self.speed
                gl, gr = self.gc - self.gap_half, self.gc + self.gap_half
                for y in self._ys:
                    if (y + s <= gl) or (y >= gr):
                        out.append(_bullet(xc, y + s * 0.5, s, s, hs, 0.0, "diamond"))
            return out
        while frame >= self.next_stream:
            self.next_stream += self.stream_period
            s2 = self.stream_size
            lo = s2 * 0.5 + 1.0
            hi = self.H - s2 * 0.5 - 1.0
            # keep >= 30 px between in-flight stream shots so two of them can never stack
            # into a solid band that pins the soul against a wall (gaps stay >= 18 px)
            live_y = [0.5 * (b["bbox"][1] + b["bbox"][3]) for b in state["bullets"]
                      if b.get("kind") == "diamond" and abs(float(b.get("hs", 0.0))) > 1e-6]
            best_y, best_sep = None, -1.0
            for _ in range(16):
                yc = float(self.rng.uniform(lo, hi))
                sep = min([abs(yc - y) for y in live_y] or [1e9])
                if sep > best_sep:
                    best_y, best_sep = yc, sep
                if sep >= 30.0:
                    break
            if best_y is None or best_sep < 26.0:
                continue
            xc = (-s2 * 0.5 - 2.0) if self.direction > 0 else (self.W + s2 * 0.5 + 2.0)
            out.append(_bullet(xc, best_y, s2, s2, self.direction * self.stream_speed, 0.0, "diamond"))
        return out


# --------------------------------------------------------------------------- 2. corner spread
class CornerSpread(Pattern):
    """Aimed 3-5 shot spread from a corner, towards the soul's position at spawn time.

    The muzzle is a corner far from the soul (one of the corners within 12 px of the
    farthest one - never the soul's own corner), so a volley always crosses the box and
    the soul has room to side-step instead of being cornered by a point-blank shot.
    Each shot is short-lived: it expires 6-12 px after the soul's position at spawn time
    and in any case <= 74% of the way to the wall it would exit through (ttl), so fleeing
    along the aim line to the opposite corner is a valid dodge.  Without such a short ttl
    the shot keeps flying to that corner and a greedy planner, which only looks 3.65
    frames ahead, gets cornered there (ttl sweeps: 6-12 px extra -> 20/20 expert
    survivals, 20 px -> 4/20, no ttl -> 0/20 on the 86x87 box).
    """

    name = "corner_spread"
    max_live = 30

    def configure(self) -> None:
        r = self.rng
        self.period = int(r.integers(56, 80))
        self.delay0 = int(r.integers(24, 39))
        self.n = int(r.integers(3, 6))                  # 3..5
        self.spread = math.radians(float(r.uniform(16.0, 30.0)))
        self.speed = float(r.uniform(2.2, 3.2))
        self.size = float(r.uniform(10.0, 12.5))
        self.jitter = math.radians(float(r.uniform(0.0, 3.0)))
        self.life_extra = float(r.uniform(6.0, 12.0)) * self.k
        self.next_volley = self.delay0

    def spawn(self, state, frame):
        if frame < self.next_volley:
            return []
        self.next_volley += self.period
        soul = state["soul"]
        scx, scy = float(soul["cx"]), float(soul["cy"])
        s = self.size
        W, H = self.W, self.H
        cands = []
        for (cx0, cy0) in ((0.0, 0.0), (W, 0.0), (0.0, H), (W, H)):
            ox = s * 0.5 + 1.0 if cx0 <= 0.0 else W - s * 0.5 - 1.0
            oy = s * 0.5 + 1.0 if cy0 <= 0.0 else H - s * 0.5 - 1.0
            cands.append((math.hypot(scx - ox, scy - oy), ox, oy))
        dmax = max(c[0] for c in cands)
        far = [c for c in cands if c[0] >= dmax - 12.0]
        _, ox, oy = far[int(self.rng.integers(len(far)))]
        aim = math.atan2(scy - oy, scx - ox)
        ttl = _volley_ttl(ox, oy, aim, scx, scy, self.speed, self.life_extra, 0.74, self.W, self.H)
        out: List[Dict[str, Any]] = []
        n = self.n
        for i in range(n):
            frac = (i / (n - 1) - 0.5) if n > 1 else 0.0
            ang = aim + frac * self.spread + float(self.rng.uniform(-self.jitter, self.jitter))
            out.append(_bullet(ox, oy, s, s, self.speed * math.cos(ang), self.speed * math.sin(ang),
                               "diamond", ttl=ttl))
        return out


# --------------------------------------------------------------------------- 3. ring burst
class RingBurst(Pattern):
    """Ring burst from the box centre (spadering-like), with an open lane at the soul's angle.

    n (10-14) bullets appear on a circle of radius ~18-22 px around the centre and
    radiate outward; 1-3 bullets around the soul's current angle are skipped so the
    burst always has a widening escape lane.  ~half of the bursts are doubled with a
    second, slightly larger ring a few frames later.
    """

    name = "ring_burst"
    max_live = 40

    def configure(self) -> None:
        r = self.rng
        self.period = int(r.integers(80, 117))
        self.delay0 = int(r.integers(26, 43))
        self.radius = float(r.uniform(0.210, 0.260) * self.S)
        self.size = float(r.uniform(9.0, 11.5))
        # bullets spaced ~9-11.5 px apart along the ring at spawn (10-14 for the 86 px box)
        self.n = int(min(30, max(8, round(TWO_PI * self.radius / float(r.uniform(9.0, 11.5))))))
        self.speed = float(r.uniform(1.9, 2.7))
        self.double = bool(r.random() < 0.5)
        self.second_gap = int(r.integers(12, 21))
        self.next_burst = self.delay0
        self.burst_idx = 0
        self._pending: List[Tuple[int, int, float, float, float]] = []

    def _emit(self, state, n: int, radius: float, speed: float, size: float, phase: float):
        return ring_descriptors(n, radius, size, speed, phase, self.W * 0.5, self.H * 0.5,
                                float(state["soul"]["cx"]), float(state["soul"]["cy"]),
                                kind="spade")

    def spawn(self, state, frame):
        out: List[Dict[str, Any]] = []
        if frame >= self.next_burst:
            self.next_burst += self.period
            phase = float(self.rng.uniform(0.0, TWO_PI))
            out += self._emit(state, self.n, self.radius, self.speed, self.size, phase)
            if self.double:
                n2 = int(min(32, max(8, self.n + int(self.rng.choice([-2, -1, 1, 2])))))
                self._pending.append((frame + self.second_gap, n2,
                                      float(self.rng.uniform(0.243, 0.306) * self.S),
                                      self.speed * float(self.rng.uniform(0.85, 1.15)),
                                      float(self.rng.uniform(0.0, TWO_PI))))
            self.burst_idx += 1
        still: List[Tuple[int, int, float, float, float]] = []
        for job in self._pending:
            if frame >= job[0]:
                out += self._emit(state, job[1], job[2], job[3], self.size, job[4])
            else:
                still.append(job)
        self._pending = still
        return out


# --------------------------------------------------------------------------- 4. spiral
class Spiral(Pattern):
    """Rotating emitter: spiral arms of bullets radiate from an emitter that slowly orbits
    the box centre (so the 'hole' around the emitter is not a fixed camp spot)."""

    name = "spiral"
    max_live = 60

    def configure(self) -> None:
        r = self.rng
        self.orbit_radius = float(r.uniform(0.081, 0.173) * self.S)     # 7-15 px for the 86 px box
        self.orbit_speed = float(r.uniform(0.020, 0.034)) * (1.0 if r.random() < 0.5 else -1.0)
        self.orbit_phase = float(r.uniform(0.0, TWO_PI))
        self.arms = int(min(3, max(1, round(float(r.integers(1, 3)) * self.k))))  # 1-2 (3 on big boxes)
        self.interval = int(r.integers(10, 15))
        self.angle_step = math.radians(float(r.uniform(24.0, 36.0))) * (1.0 if r.random() < 0.5 else -1.0)
        self.spawn_radius = float(r.uniform(0.173, 0.220) * self.S)     # 15-19 px for the 86 px box
        self.speed = float(r.uniform(1.9, 2.6))
        self.size = float(r.uniform(8.0, 10.0))
        self.delay0 = int(r.integers(22, 37))
        self.phase0 = float(r.uniform(0.0, TWO_PI))
        self.next_emit = self.delay0
        self._phase = self.phase0
        self._emitted = 0
        self.max_live = max(60, int(80 * self.k))

    def emitter(self, frame: float) -> Tuple[float, float]:
        t = max(0.0, float(frame) - self.delay0)
        a = self.orbit_phase + self.orbit_speed * t
        return self.W * 0.5 + self.orbit_radius * math.cos(a), self.H * 0.5 + self.orbit_radius * math.sin(a)

    def spawn(self, state, frame):
        out: List[Dict[str, Any]] = []
        while frame >= self.next_emit:
            self.next_emit += self.interval
            ex, ey = self.emitter(frame)
            for a in range(self.arms):
                ang = self._phase + a * TWO_PI / self.arms
                bx = ex + self.spawn_radius * math.cos(ang)
                by = ey + self.spawn_radius * math.sin(ang)
                out.append(_bullet(bx, by, self.size, self.size,
                                   self.speed * math.cos(ang), self.speed * math.sin(ang), "diamond"))
            self._phase += self.angle_step
            self._emitted += 1
        return out


# --------------------------------------------------------------------------- 5. checkerboard sweep
class CheckerSweep(Pattern):
    """Moving tile rows with sliding holes (K.Round-like checkerboard sweep).

    The box is split into 4 horizontal rows (21.75 px tall) of solid tiles; tile rows
    cover the full height except for 2.5 px slits, so the soul cannot slip between rows.
    Each row has one hole that sweeps left/right sinusoidally; the holes are *aligned*
    across rows (one sweeping vertical corridor, 32-38 px wide = slack for the soul), and
    odd rows are offset by half a tile so the tile rows look like a checkerboard in
    motion.  Holes are wide and move at <= ~1.4 px/frame on purpose: the bridge planner
    only evaluates 14.6 px candidate moves and misses narrow/fast sliding holes.  Tiles
    are persistent terrain bullets re-positioned by update(); their hs is the real
    hole-edge velocity so the planner extrapolates the moving edges correctly.
    """

    name = "checker_sweep"
    max_live = 40

    def configure(self) -> None:
        r = self.rng
        self.n_rows = max(4, int(round(self.H / 21.75)))     # 4 rows for the 86x87 box
        self.row_h = self.H / self.n_rows
        self.tile_h = self.row_h - 2.5
        self.tile_w = float(r.uniform(15.0, 18.5))
        self.gap_w = float(r.uniform(0.372, 0.442) * self.S)
        self.amp = (self.W - self.gap_w) * 0.5 - 4.0
        wscale = max(1.0, self.W / 86.0)
        self.period = float(r.uniform(105.0, 145.0)) * wscale
        self.omega = TWO_PI / self.period
        self.t_move = float(r.integers(8, 17))
        self.slots_per_side = int(math.ceil((self.W - self.gap_w) / self.tile_w)) + 1
        self._n_slots = self.n_rows * 2 * self.slots_per_side
        self._built = False
        self.max_live = self._n_slots + 12

    # -- geometry ---------------------------------------------------------------
    def gap_center(self, row: int, frame: float) -> float:
        """Hole centre (x) for any row at ``frame``; all rows share the same corridor."""
        t = max(0.0, float(frame) - self.t_move)
        return self.W * 0.5 + self.amp * math.sin(self.omega * t)

    def _gap_velocity(self, row: int, frame: int) -> float:
        return self.gap_center(row, frame) - self.gap_center(row, frame - 1)

    def _all_boxes(self, frame: int) -> List[Tuple[int, List[float], float]]:
        res: List[Tuple[int, List[float], float]] = []
        s = self.tile_w
        for row in range(self.n_rows):
            xc = self.gap_center(row, frame)
            gl, gr = xc - self.gap_w * 0.5, xc + self.gap_w * 0.5
            vx = self._gap_velocity(row, frame)
            y0 = row * self.row_h + 1.25
            y1 = (row + 1) * self.row_h - 1.25
            off = (0.5 * s) if (row % 2) else 0.0      # checkerboard look (holes stay aligned)
            for side in (0, 1):
                for k in range(self.slots_per_side):
                    slot = (row * 2 + side) * self.slots_per_side + k
                    if side == 0:
                        rx1 = gl - k * s - off
                        rx0 = rx1 - s
                        cx0, cx1 = max(0.0, rx0), min(self.W, rx1)
                        if (cx1 - cx0) < 4.0:      # no wall slivers: skip tiles clipped to < 4 px
                            res.append((slot, [0.0, 0.0, 0.0, 0.0], 0.0))
                        else:
                            res.append((slot, [cx0, y0, cx1, y1], vx))
                    else:
                        rx0 = gr + k * s + off
                        rx1 = rx0 + s
                        cx0, cx1 = max(0.0, rx0), min(self.W, rx1)
                        if (cx1 - cx0) < 4.0:
                            res.append((slot, [0.0, 0.0, 0.0, 0.0], 0.0))
                        else:
                            res.append((slot, [cx0, y0, cx1, y1], vx))
        return res

    # -- pattern hooks ----------------------------------------------------------
    def spawn(self, state, frame):
        if self._built:
            return []
        self._built = True
        out: List[Dict[str, Any]] = []
        for slot, bbox, vx in self._all_boxes(frame):
            out.append({"bbox": list(bbox), "hs": float(vx), "vs": 0.0, "kind": "tiles",
                        "terrain": True, "slot": int(slot)})
        return out

    def update(self, state, frame):
        if not self._built:
            return
        terrain = {int(b["slot"]): b for b in state["bullets"] if b.get("terrain") and "slot" in b}
        for slot, bbox, vx in self._all_boxes(frame):
            b = terrain.get(slot)
            if b is None:
                continue
            b["bbox"] = list(bbox)
            b["hs"] = float(vx)
            b["vs"] = 0.0


# --------------------------------------------------------------------------- 6. homing
class Homing(Pattern):
    """Jigsaw / chase-style tracking bullets: slow single-axis chase, then a straight dash.

    A bullet appears at a random point >= 32 px from the soul and picks an axis
    (horizontal or vertical).  For ``track_frames`` frames it drifts along that axis
    toward the soul's current coordinate at <= track_speed (slower than the 4 px/frame
    soul) - i.e. it lines itself up with the soul's row/column, like the game's jigsaw
    bullets.  It then commits: a straight dash along the same axis in the soul's
    direction, accelerating to dash_speed (3.8-5.2 px/frame), straight until it leaves
    the box.  The soul dodges by stepping off the lane perpendicular to the dash, so no
    corner is a dead end.  (A radially-turning chaser is *not* used: the bridge planner
    only looks 3.65 frames / 14.6 px ahead and gets pinned in a corner by one.)
    """

    name = "homing"
    max_live = 5

    def configure(self) -> None:
        r = self.rng
        self.period = int(r.integers(54, 80))
        self.delay0 = int(r.integers(28, 43))
        self.size = float(r.uniform(9.5, 12.0))
        self.track_speed = float(r.uniform(1.6, 2.6))
        self.track_frames = int(r.integers(22, 37))
        self.dash_speed = float(r.uniform(3.8, 5.2))
        self.dash_accel = float(r.uniform(0.45, 0.8))
        self.min_spawn_dist = 32.0 * self.k
        self.next_spawn = self.delay0

    def spawn(self, state, frame):
        if frame < self.next_spawn:
            return []
        self.next_spawn += self.period
        soul = state["soul"]
        scx, scy = float(soul["cx"]), float(soul["cy"])
        cx, cy = _random_inside_point(self.rng, self.W, self.H, self.size, scx, scy, self.min_spawn_dist)
        axis = int(self.rng.integers(2))
        return [jigsaw_bullet(cx, cy, self.size, axis, self.track_speed, self.track_frames,
                              self.dash_speed, self.dash_accel, scx, scy)]

    def update(self, state, frame):
        soul = state["soul"]
        jigsaw_update(state["bullets"], float(soul["cx"]), float(soul["cy"]))


# --------------------------------------------------------------------------- 7. vertical columns
class VerticalColumns(Pattern):
    """Blocks dropping from the top in 3-5 lanes (blockbullet_fall-like).

    One block at a time, falling at 3.0-4.2 px/frame, every 17-25 frames; lanes are
    chosen randomly (never the same lane twice in a row) and aim at the soul's lane
    with ~30-45% probability, so the soul has to weave but always gets >= 17 frames to
    shift one lane.
    """

    name = "vertical_columns"
    max_live = 10

    def configure(self) -> None:
        r = self.rng
        self.n_cols = max(3, int(round(self.W / 21.5)))       # 4 lanes for the 86 px box
        self.lane_w = self.W / self.n_cols
        # <= 14 px wide => a soul anywhere in the lane can clear a block with one 14.6 px
        # planner step sideways; slower than the 4 px/frame soul => running down the lane
        # is not a dead end.  (The real recorded carrots are 15x15 at 7 px/frame; see the
        # calibration note at the top of this file.)
        self.block_w = float(min(14.0, self.lane_w - 2.5))
        self.block_h = float(r.uniform(15.0, 19.0))
        self.speed = float(r.uniform(2.8, 3.6))
        self.interval = int(r.integers(18, 28))
        self.delay0 = int(r.integers(20, 35))
        self.aim_prob = float(r.uniform(0.28, 0.45))
        self.prev_lane = -1
        self.next_drop = self.delay0
        self.max_live = self.n_cols + 4

    def spawn(self, state, frame):
        if frame < self.next_drop:
            return []
        self.next_drop += self.interval
        soul_lane = int(float(state["soul"]["cx"]) / self.lane_w)
        soul_lane = min(max(soul_lane, 0), self.n_cols - 1)
        lane = -1
        if soul_lane != self.prev_lane and float(self.rng.random()) < self.aim_prob:
            lane = soul_lane
        if lane < 0:
            cands = [c for c in range(self.n_cols) if c != self.prev_lane]
            lane = int(cands[int(self.rng.integers(len(cands)))])
        self.prev_lane = lane
        cx = (lane + 0.5) * self.lane_w
        cy = -self.block_h * 0.5 - 2.0
        return [_bullet(cx, cy, self.block_w, self.block_h, 0.0, self.speed, "block")]


# --------------------------------------------------------------------------- 8. bouncers
class Bouncers(Pattern):
    """2-3 bouncing diamonds launched from the box edges; they reflect off all four walls."""

    name = "bouncers"
    max_live = 5

    def configure(self) -> None:
        r = self.rng
        # 2 slow, small bouncers on the 86x87 box: the bridge planner extrapolates
        # bullets linearly, so every wall bounce is a small surprise; slow small ones
        # with a long gap stay ~85% expert-survivable (bouncers are the planner's
        # weakest family - see the caveats in DESIGN.md).
        self.n = int(min(5, max(2, round(float(r.uniform(2.0, 2.5)) * self.k))))
        self.size = float(r.uniform(7.5, 10.0))
        self.speed = float(r.uniform(0.30, 0.50))
        self.delay0 = int(r.integers(26, 41))
        self.gap = int(r.integers(85, 116))
        self.min_soul_dist = 30.0 * self.k
        self.next_spawn = self.delay0
        self.spawned = 0
        self.max_live = self.n + 1

    def spawn(self, state, frame):
        if frame < self.next_spawn or self.spawned >= self.n:
            return []
        self.next_spawn = frame + self.gap
        soul = state["soul"]
        scx, scy = float(soul["cx"]), float(soul["cy"])
        s = self.size
        r = self.rng
        for _ in range(24):
            side = int(r.integers(4))
            along = float(r.uniform(0.0, 1.0))
            # start just inside the edge that the bullet launches from
            if side == 0:
                cx, cy = s * 0.5 + 0.5, s * 0.5 + along * (self.H - s - 1.0)
                base = 0.0
            elif side == 1:
                cx, cy = self.W - s * 0.5 - 0.5, s * 0.5 + along * (self.H - s - 1.0)
                base = math.pi
            elif side == 2:
                cx, cy = s * 0.5 + along * (self.W - s - 1.0), s * 0.5 + 0.5
                base = math.pi * 0.5
            else:
                cx, cy = s * 0.5 + along * (self.W - s - 1.0), self.H - s * 0.5 - 0.5
                base = -math.pi * 0.5
            if math.hypot(cx - scx, cy - scy) < self.min_soul_dist:
                continue
            ang = base + float(r.uniform(-0.9, 0.9)) * (1.0 if r.random() < 0.5 else -1.0)
            self.spawned += 1
            return [_bullet(cx, cy, s, s, self.speed * math.cos(ang), self.speed * math.sin(ang),
                            "bouncer", bounce=True)]
        # fallback: launch from the corner farthest from the soul
        cx, cy = (self.W - s * 0.5 - 0.5, self.H - s * 0.5 - 0.5) if scx < self.W * 0.5 else (s * 0.5 + 0.5, s * 0.5 + 0.5)
        ang = math.atan2(self.H * 0.5 - cy, self.W * 0.5 - cx)
        self.spawned += 1
        return [_bullet(cx, cy, s, s, self.speed * math.cos(ang), self.speed * math.sin(ang),
                        "bouncer", bounce=True)]


# --------------------------------------------------------------------------- 9. scythe
class Scythe(Pattern):
    """A big scythe hitbox sweeping across the box along one side; one at a time.

    The scythe is a long rectangle (36-46 px along its travel, 24-31 px thick for the
    86x87 box) that crosses the box at 4.2-5.6 px/frame hugging the top, bottom, left or
    right wall, leaving a >= 55 px free strip.  It spawns 8-20 px outside the box (so the
    planner sees it as soon as it exists), never repeats the previous lane and alternates
    its travel direction.  Lanes are edge bands on purpose: the bridge planner's lookahead
    (3.65 frames = 14.6 px of soul movement) cannot clear a big fast hitbox that comes
    straight through the box centre, while an edge sweep is dodged by staying in the free
    strip - and a centre-camping policy is *not* safe if it drifts to an edge.
    """

    name = "scythe"
    max_live = 4

    def configure(self) -> None:
        r = self.rng
        self.band = float(r.uniform(0.278, 0.360) * self.S)     # 24-31 px thick
        self.length = float(r.uniform(0.417, 0.531) * self.S)   # 36-46 px along travel
        self.speed = float(r.uniform(0.049, 0.065) * self.S)    # 4.2-5.6 px/frame
        self.period = int(r.integers(96, 140) * max(1.0, (self.W / 86.0 + self.H / 87.0) * 0.5))
        self.delay0 = int(r.integers(26, 43))
        self.side = 1 if r.random() < 0.5 else -1               # +1: from left/top, -1: right/bottom
        self.outside = float(r.uniform(8.0, 20.0))
        self.lane = int(r.integers(4))                         # 0 top, 1 right, 2 bottom, 3 left
        self.next_scythe = self.delay0

    def spawn(self, state, frame):
        if frame < self.next_scythe:
            return []
        self.next_scythe += self.period
        lanes = [l for l in range(4) if l != self.lane]
        self.lane = int(lanes[int(self.rng.integers(len(lanes)))])
        band, length, d = self.band, self.length, self.outside
        inset = 0.5
        lane = self.lane
        if lane in (0, 2):                                     # horizontal sweep, top / bottom band
            yc = (inset + band * 0.5) if lane == 0 else (self.H - inset - band * 0.5)
            xc = (-length * 0.5 - d) if self.side > 0 else (self.W + length * 0.5 + d)
            hs, vs = self.side * self.speed, 0.0
            w, h = length, band
        else:                                                  # vertical sweep, right / left band
            xc = (self.W - inset - band * 0.5) if lane == 1 else (inset + band * 0.5)
            yc = (-length * 0.5 - d) if self.side > 0 else (self.H + length * 0.5 + d)
            hs, vs = 0.0, self.side * self.speed
            w, h = band, length
        self.side = -self.side
        # obj_bigscythe_Create_0.gml:6-8 (grazepoints = 10); Step_0.gml:29-34 resets grazed
        # every 3 frames while grazing.
        return [_bullet(xc, yc, w, h, hs, vs, "scythe", grazepoints=10.0, graze_reset=3)]


# --------------------------------------------------------------------------- 10. mixed
class Mixed(Pattern):
    """Random spawner: 2 light generators run concurrently (for robustness).

    Generators: spray (single side shots), aimed (1-2 short-lived aimed corner shots),
    ring (sparse ring with a lane), homing (one jigsaw tracker), drop (single falling
    block, random lane), bounce (one slow bouncer, max 2), scythe (edge-band sweep away
    from the soul).  Each generator fires at ~1.7x its single-family period and the mix
    is meant to be the stress test of the library.  (The bridge planner survives the
    single families ~100% but only ~85% of the mixed episodes - see DESIGN.md caveats.)
    """

    name = "mixed"
    max_live = 45

    # "bounce" is deliberately absent: bouncing bullets are the bridge planner's weakest
    # family (unpredictable wall reflections), and mixing them with other sources herded
    # the planner into corners (mixed with "bounce": 34/40 -> without: see DESIGN.md).
    _TYPES = ("spray", "aimed", "ring", "homing", "drop", "scythe")

    def configure(self) -> None:
        r = self.rng
        # 2 generators on the 86x87 box; 2-3 on larger boxes (the mix must stay lighter
        # than any single family, otherwise the bridge planner gets herded into corners)
        k = 2 if self.k < 1.2 else int(r.integers(2, 4))
        idx = [int(i) for i in r.permutation(len(self._TYPES))[:k]]
        self.types = [self._TYPES[i] for i in idx]
        self.delay0 = int(r.integers(20, 35))
        self.p: Dict[str, Dict[str, Any]] = {}
        self.next: Dict[str, int] = {}
        self.side = 1
        self.prev_lane = -1
        self.scythe_lane = int(r.integers(4))
        self.bounce_count = 0
        for t in self.types:
            off = int(r.integers(0, 14))
            # periods ~1.7x the single-family values: the mix must be clearly lighter than
            # any one family, otherwise the planner is herded into corners between two
            # sources (period x1.0 -> 27/40, x1.25 -> 29/40, x1.5 -> 31/40, x1.8 -> 34/40)
            if t == "spray":
                self.p[t] = {"period": int(r.integers(37, 55)), "speed": float(r.uniform(1.8, 2.6)),
                             "size": float(r.uniform(8.5, 11.0))}
            elif t == "aimed":
                self.p[t] = {"period": int(r.integers(95, 137)), "speed": float(r.uniform(2.2, 3.0)),
                             "size": float(r.uniform(9.0, 11.5)), "n": int(r.integers(1, 3)),
                             "spread": math.radians(float(r.uniform(8.0, 16.0))),
                             "life_extra": float(r.uniform(6.0, 12.0)) * self.k}
            elif t == "ring":
                rad = float(r.uniform(0.21, 0.255) * self.S)
                self.p[t] = {"period": int(r.integers(221, 307)),
                             "n": int(min(14, max(6, round(TWO_PI * rad / 11.5)))),
                             "radius": rad, "speed": float(r.uniform(1.8, 2.4)),
                             "size": float(r.uniform(9.0, 11.0))}
            elif t == "homing":
                self.p[t] = {"period": int(r.integers(204, 290)), "size": float(r.uniform(9.5, 12.0)),
                             "track_speed": float(r.uniform(1.4, 2.0)),
                             "track_frames": int(r.integers(14, 25)),
                             "dash_speed": float(r.uniform(3.2, 4.0)),
                             "accel": float(r.uniform(0.4, 0.65))}
            elif t == "drop":
                cols = max(4, int(round(self.W / 21.5)))
                self.p[t] = {"period": int(r.integers(82, 117)), "speed": float(r.uniform(2.6, 3.4)),
                             "cols": cols, "w": float(min(14.0, self.W / cols - 2.5)),
                             "h": float(r.uniform(15.0, 17.0)), "aim_prob": 0.0}
            elif t == "bounce":
                self.p[t] = {"period": int(r.integers(255, 341)), "size": float(r.uniform(7.5, 10.0)),
                             "speed": float(r.uniform(0.30, 0.50)), "max": 2}
            else:  # scythe: edge band sweep (see Scythe for why not through the centre)
                self.p[t] = {"period": int(r.integers(340, 443)),
                             "band": float(r.uniform(0.26, 0.33) * self.S),
                             "length": float(r.uniform(0.40, 0.50) * self.S),
                             "speed": float(r.uniform(0.046, 0.056) * self.S),
                             "outside": float(r.uniform(8.0, 18.0))}
            # falling blocks get an extra warm-up so the first one never lands while the
            # soul is still reacting to the first spray/aimed shots
            self.next[t] = self.delay0 + off + (20 if t == "drop" else 0)

    # -- individual generators --------------------------------------------------
    def _gen(self, t: str, state, frame: int) -> List[Dict[str, Any]]:
        p = self.p[t]
        soul = state["soul"]
        scx, scy = float(soul["cx"]), float(soul["cy"])
        W, H = self.W, self.H
        r = self.rng
        out: List[Dict[str, Any]] = []
        if t == "spray":
            s = p["size"]
            yc = float(r.uniform(s * 0.5 + 1.0, H - s * 0.5 - 1.0))
            xc = (-s * 0.5 - 2.0) if self.side > 0 else (W + s * 0.5 + 2.0)
            out.append(_bullet(xc, yc, s, s, self.side * p["speed"], 0.0, "diamond_spray"))
            self.side = -self.side
        elif t == "aimed":
            s = p["size"]
            cands = []
            for (cx0, cy0) in ((0.0, 0.0), (W, 0.0), (0.0, H), (W, H)):
                ox = s * 0.5 + 1.0 if cx0 <= 0.0 else W - s * 0.5 - 1.0
                oy = s * 0.5 + 1.0 if cy0 <= 0.0 else H - s * 0.5 - 1.0
                cands.append((math.hypot(scx - ox, scy - oy), ox, oy))
            dmax = max(c[0] for c in cands)
            far = [c for c in cands if c[0] >= dmax - 12.0 * self.k]
            _, ox, oy = far[int(r.integers(len(far)))]
            aim = math.atan2(scy - oy, scx - ox)
            ttl = _volley_ttl(ox, oy, aim, scx, scy, p["speed"], p["life_extra"], 0.62, W, H)
            n = p["n"]
            for i in range(n):
                frac = (i / (n - 1) - 0.5) if n > 1 else 0.0
                ang = aim + frac * p["spread"] + float(r.uniform(-0.03, 0.03))
                out.append(_bullet(ox, oy, s, s, p["speed"] * math.cos(ang), p["speed"] * math.sin(ang),
                                   "diamond_aimed", ttl=ttl))
        elif t == "ring":
            phase = float(r.uniform(0.0, TWO_PI))
            out += ring_descriptors(p["n"], p["radius"], p["size"], p["speed"], phase,
                                    W * 0.5, H * 0.5, scx, scy, kind="spade")
        elif t == "homing":
            s = p["size"]
            cx, cy = _random_inside_point(r, W, H, s, scx, scy, 34.0 * self.k)
            axis = int(r.integers(2))
            out.append(jigsaw_bullet(cx, cy, s, axis, p["track_speed"], p["track_frames"],
                                     p["dash_speed"], p["accel"], scx, scy))
        elif t == "drop":
            n = p["cols"]
            lane_w = W / n
            soul_lane = min(max(int(scx / lane_w), 0), n - 1)
            lane = -1
            if soul_lane != self.prev_lane and float(r.random()) < p["aim_prob"]:
                lane = soul_lane
            if lane < 0:
                cands = [c for c in range(n) if c != self.prev_lane]
                lane = int(cands[int(r.integers(len(cands)))])
            self.prev_lane = lane
            out.append(_bullet((lane + 0.5) * lane_w, -p["h"] * 0.5 - 2.0, p["w"], p["h"], 0.0, p["speed"], "block"))
        elif t == "bounce":
            if self.bounce_count < p["max"]:
                s = p["size"]
                for _ in range(20):
                    side = int(r.integers(4))
                    along = float(r.uniform(0.0, 1.0))
                    if side == 0:
                        cx, cy, base = s * 0.5 + 0.5, s * 0.5 + along * (H - s - 1.0), 0.0
                    elif side == 1:
                        cx, cy, base = W - s * 0.5 - 0.5, s * 0.5 + along * (H - s - 1.0), math.pi
                    elif side == 2:
                        cx, cy, base = s * 0.5 + along * (W - s - 1.0), s * 0.5 + 0.5, math.pi * 0.5
                    else:
                        cx, cy, base = s * 0.5 + along * (W - s - 1.0), H - s * 0.5 - 0.5, -math.pi * 0.5
                    if math.hypot(cx - scx, cy - scy) < 30.0 * self.k:
                        continue
                    ang = base + float(r.uniform(-0.8, 0.8))
                    self.bounce_count += 1
                    out.append(_bullet(cx, cy, s, s, p["speed"] * math.cos(ang), p["speed"] * math.sin(ang),
                                       "bouncer", bounce=True))
                    break
        else:  # scythe: edge band, never repeats the previous lane
            band, length, d = p["band"], p["length"], p["outside"]
            inset = 0.5
            lanes = [l for l in range(4) if l != self.scythe_lane]
            # sweep the edge band the soul is currently farthest from (a mix must not trap
            # an edge-hugging soul the way a pure sweep never does)
            sx0, sy0, sx1, sy1 = float(soul["bbox"][0]), float(soul["bbox"][1]), float(soul["bbox"][2]), float(soul["bbox"][3])

            def lane_clear(l: int) -> float:  # distance from the soul bbox to that edge band
                if l == 0:
                    return max(0.0, sy0 - (inset + band))
                if l == 2:
                    return max(0.0, (H - inset - band) - sy1)
                if l == 3:
                    return max(0.0, sx0 - (inset + band))
                return max(0.0, (W - inset - band) - sx1)

            clears = [lane_clear(l) for l in lanes]
            best_c = max(clears)
            lane = int(lanes[int(r.choice([i for i, c in enumerate(clears) if c >= best_c - 1e-9]))])
            self.scythe_lane = lane
            if lane in (0, 2):
                yc = (inset + band * 0.5) if lane == 0 else (H - inset - band * 0.5)
                xc = (-length * 0.5 - d) if self.side > 0 else (W + length * 0.5 + d)
                out.append(_bullet(xc, yc, length, band, self.side * p["speed"], 0.0, "scythe",
                                   grazepoints=10.0, graze_reset=3))
            else:
                xc = (W - inset - band * 0.5) if lane == 1 else (inset + band * 0.5)
                yc = (-length * 0.5 - d) if self.side > 0 else (H + length * 0.5 + d)
                out.append(_bullet(xc, yc, band, length, 0.0, self.side * p["speed"], "scythe",
                                   grazepoints=10.0, graze_reset=3))
            self.side = -self.side
        return out

    def spawn(self, state, frame):
        out: List[Dict[str, Any]] = []
        for t in self.types:
            if frame >= self.next[t]:
                self.next[t] += self.p[t]["period"]
                out += self._gen(t, state, frame)
        return out

    def update(self, state, frame):
        soul = state["soul"]
        jigsaw_update(state["bullets"], float(soul["cx"]), float(soul["cy"]))


# ===========================================================================
# GML-derived families added 2026-12-23 (audit: dodge_model/BULLET_TYPES.md)
# All files live in exported_data/chapter1/code/CodeEntries/ unless noted.
# They are appended AFTER the original ten so existing pattern ids/checkpoints
# stay valid.
# ===========================================================================

# --------------------------------------------------------------------------- 11. rabbick
class Rabbick(Pattern):
    """Rabbick (forest): hopping rabbit bullets + carrot drops.

    GML sources:
      * obj_rabbick_enemy_Step_0.gml:76-99  picks dbulletcontroller type 30 (rabbit) or
        32 (carrot thrower); dc.grazepoints = 9, dc.timepoints = 3.
      * obj_dbulletcontroller_Step_0.gml:647-680  type 30: spawns obj_rabbitbullet at the
        right edge every 34/46/60 frames (1/2/3 enemies); type 32: spawns ONE
        obj_carrotthrower and destroys itself.
      * obj_rabbitbullet_Create_0.gml:18-23  hspeed = -3 - random(1); jumpspeed = 8 +
        random(4); jumpheight = 50 + random(10); sprite 30x30.
      * obj_rabbitbullet_Step_0.gml:10-12  y = bottomy + sin(jumpsiner / jumpspeed) *
        jumpheight - jumpheight; x += hspeed (a hopping sine arc across the box).
      * obj_carrotthrower_Step_0.gml:36-85  hovers below the top of the box at 4 px/frame,
        aligns with the heart column (|x - (heart.x + 10)| < 30), then throws a
        obj_collidebullet carrot straight down with vspeed 7/6/5 (1/2/3 enemies).
      * bridge recordings (dodge_model/data/battles_20261223.jsonl, rooms area0/maze1,
        box 149x149): obj_rabbitbullet bbox 25x21, hs -3.0..-4.0; carrots obj_collidebullet
        bbox 15x15, vs = 6.0 in every recorded frame.
    Sim: 25x21 rabbit hops (sine, small amplitude) while crossing right->left; 15x15
    carrots fall from the top near the soul's column.  Real drop speed is 6-7 px/f and the
    rabbit is 3-6 px/f with a 50-60 px jump; the defaults (2.8-3.4 px/f carrots, 2.6-3.4
    px/f rabbits, 26-36 px jumps) are sim-scaled down so the myopic BC expert (3.65-frame
    lookahead) survives at least part of the time; even so this family is the hardest one
    for the planner (it is a 25x21 hitbox crossing the whole 86x87 box while carrots fall
    on the soul's column), which is exactly why RL is used on top of BC.
    """

    name = "rabbick"
    max_live = 30

    def configure(self) -> None:
        r = self.rng
        self.hop_period = int(r.integers(38, 52))            # type 30 bmax 34/46/60
        self.hop_speed = float(r.uniform(2.6, 3.4))          # rabbitbullet hspeed -3..-6
        self.hop_jump = float(r.uniform(26.0, 36.0) * max(0.75, min(1.25, self.k)))
        self.hop_period_sine = float(r.uniform(10.0, 14.0))  # jumpspeed 8+random(4)
        self.carrot_period = int(r.integers(24, 33))         # ~ anim (3f) + alarm[4] 15f
        self.carrot_speed = float(r.uniform(2.8, 3.4))       # real vspeed 6-7
        self.carrot_spread = float(r.uniform(24.0, 32.0))
        self.carrot_size = 15.0
        self.rabbit_w, self.rabbit_h = 25.0, 21.0            # recorded hitbox
        self._next_hop = int(r.integers(10, 24))
        self._next_carrot = int(r.integers(26, 40))

    def _rabbit_y(self, base: float, jump: float, jspeed: float, age: float) -> float:
        return base - jump + math.sin(age / jspeed) * jump

    def spawn(self, state, frame):
        r = self.rng
        out: List[Dict[str, Any]] = []
        soul = state["soul"]
        if frame >= self._next_hop:
            self._next_hop = frame + self.hop_period
            base = self.H - 20.0 - self.rabbit_h * 0.5      # bottom = H - 20 (bottomy)
            y = self._rabbit_y(base, self.hop_jump, self.hop_period_sine, 0.0)
            out.append(_bullet(self.W + self.rabbit_w * 0.5 + 4.0, y, self.rabbit_w, self.rabbit_h,
                               -self.hop_speed, 0.0, "rabbit", grazepoints=9.0,
                               _base=base, _jump=self.hop_jump, _jspeed=self.hop_period_sine, _age=0.0))
        if frame >= self._next_carrot:
            self._next_carrot = frame + self.carrot_period
            x = min(max(float(soul["cx"]) + float(r.uniform(-self.carrot_spread, self.carrot_spread)),
                        9.0), self.W - 9.0)
            out.append(_bullet(x, -self.carrot_size * 0.5 - 2.0, self.carrot_size, self.carrot_size,
                               0.0, self.carrot_speed, "carrot", grazepoints=9.0))
        return out

    def update(self, state, frame):
        for b in state["bullets"]:
            if b.get("kind") != "rabbit" or b.get("dead"):
                continue
            age = float(b.get("_age", 0.0)) + 1.0
            b["_age"] = age
            y = self._rabbit_y(float(b["_base"]), float(b["_jump"]), float(b["_jspeed"]), age)
            h = float(b["bbox"][3] - b["bbox"][1])
            b["bbox"][1] = y - h * 0.5
            b["bbox"][3] = y + h * 0.5
            # report the instantaneous hop velocity so the bridge planner (which extrapolates
            # linearly from hs/vs) can see the arc; GML leaves vspeed at 0 and sets y directly
            b["vs"] = (self._rabbit_y(float(b["_base"]), float(b["_jump"]), float(b["_jspeed"]), age - 1.0) - y)


# --------------------------------------------------------------------------- 12. clubs
class Clubs(Pattern):
    """Clover (forest): horizontal club lines + dark clubs that burst from the top corners.

    GML sources:
      * obj_clubsenemy_Step_0.gml:99-118  picks dbulletcontroller type 2 or 4.
      * obj_dbulletcontroller_Step_0.gml:38-59  type 2: every 20*ratio frames a
        obj_clubsbullet is created off-screen (x = view-20 or view+660) at a random y with
        speed 12 and direction 0/180 (17x5 hitbox in the recording).
      * obj_dbulletcontroller_Step_0.gml:96-131  type 4: every 30*ratio frames an
        obj_clubsbullet_dark (16x16) is created 400 px from the heart at 225/315 degrees
        and flies toward the heart at speed 20 with friction 1 (decelerating).
      * obj_clubsbullet_Collision_obj_battlesolid.gml:1-37  a club that touches the box
        wall (or the batttle solid) breaks into 3 clubsballs: speed-6 along its heading,
        speed-8 at +/-25 degrees; grazepoints 3 each.
      * obj_clubsbullet_dark_Create_0.gml:4-6 (grazepoints=1); Step_0.gml:2-104: splits at
        dtimer 15/19/23 into 3 clubsballs at speed 4, +/-17 degrees, grazepoints 2.
      * bridge recording room_forest_area3: obj_clubsbullet 17x5 at hs=-12; dark clubs 16x16
        decelerating diagonally; clubsballs obj_regularbullet 3x3..5x5.
    Sim: 17x5 clubs sweep across at a speed the expert can still dodge (default 6.2-7.6;
    real 12) and 16x16 dark clubs fly in from the top corners and decelerate.  The
    3-ball splits are not simulated (they would add 9 extra bullets per dark club).
    """

    name = "clubs"
    max_live = 24

    def configure(self) -> None:
        r = self.rng
        self.period = int(r.integers(18, 25))                # real 20 * ratio
        self.club_speed = float(r.uniform(6.0, 7.2))         # real 12
        self.dark_period = int(r.integers(28, 36))           # real 30 * ratio
        self.dark_speed = float(r.uniform(6.5, 7.5))         # real 20
        self.dark_friction = float(r.uniform(0.28, 0.34))    # real 1.0 (px/frame^2)
        # GML spawns 400 px from the heart; the env culls beyond box+36 px, so the dark club
        # starts 54-66 px up-left/up-right of the soul (it still decelerates through the heart).
        self.dark_dist = float(r.uniform(54.0, 66.0) * max(0.85, min(1.15, self.k)))
        self._next_club = int(r.integers(22, 38))
        self._next_dark = int(r.integers(44, 70))
        self.side = 1

    def spawn(self, state, frame):
        r = self.rng
        out: List[Dict[str, Any]] = []
        soul = state["soul"]
        if frame >= self._next_club:
            self._next_club = frame + self.period
            self.side = -self.side
            x = -10.0 if self.side < 0 else self.W + 10.0
            y = float(r.uniform(8.0, self.H - 8.0))
            out.append(_bullet(x, y, 17.0, 5.0, self.side * self.club_speed, 0.0, "club",
                               grazepoints=3.0))
        if frame >= self._next_dark:
            self._next_dark = frame + self.dark_period
            s = 1.0 if r.random() < 0.5 else -1.0
            v = self.dark_speed
            d = self.dark_dist
            # spawn up-left/up-right of the heart, travel down-right/down-left toward it
            x = float(soul["cx"]) + s * d
            y = float(soul["cy"]) - d
            out.append(_bullet(x, y, 16.0, 16.0, -s * v * 0.7071, v * 0.7071, "darkclub",
                               grazepoints=1.0, _fric=self.dark_friction))
        return out

    def update(self, state, frame):
        for b in state["bullets"]:
            if b.get("kind") != "darkclub" or b.get("dead"):
                continue
            spd = math.hypot(float(b["hs"]), float(b["vs"]))
            fric = float(b.get("_fric", 0.35))
            if spd <= fric + 1e-6:
                b["dead"] = True
                continue
            k = (spd - fric) / spd
            b["hs"] = float(b["hs"]) * k
            b["vs"] = float(b["vs"]) * k


# --------------------------------------------------------------------------- 13. bloxer
class Bloxer(Pattern):
    """Bloxer (forest/maze): 2x2 accelerating blocks (dbulletcontroller type 26).

    GML sources:
      * obj_bloxer_enemy_Step_0.gml:87-103  picks dbulletcontroller type 26 (2x2 blocks,
        grazepoints 5, timepoints 2) or type 27 (falling column blocks, grazepoints 5;
        type 27 is already approximated by ``vertical_columns``).
      * obj_dbulletcontroller_Step_0.gml:527-585  type 26: every 35/52.5/77 frames
        (1/2/3 enemies) four obj_regularbullet blocks (spr_blockbullet, 24x24 hitbox in
        the recordings) are spawned in a 2x2 grid with 80 px pitch at the right of the
        box; hspeed = -2, vspeed = -y_o_o/160 (y_o_o in [-80,80]), friction = -0.07
        (they accelerate leftwards) and image_alpha fades in from 0.
      * bridge recordings (rooms beforeclover/area4/maze2): obj_regularbullet 24x24 with
        hs -2.07..-6.12 and gradual acceleration, plus obj_blockbullet_fall 25x19.
    Sim: a 2x2 grid of 24x24 blocks sweeps in from the right at 1.8-2.3 px/f and
    accelerates by 0.07 px/frame (capped at 7.5 px/f) - see update().  The block-fall
    half of Bloxer is the existing ``vertical_columns`` family.
    """

    name = "bloxer"
    max_live = 16

    def configure(self) -> None:
        r = self.rng
        self.period = int(r.integers(31, 40))                # real 35 (1 enemy)
        self.speed = float(r.uniform(1.8, 2.3))              # real h_s = -2
        self.accel = 0.07                                    # real friction -0.07
        self.max_speed = 7.5
        self.size = 24.0                                     # recorded hitbox
        self.pitch = 80.0
        self._next = int(r.integers(14, 30))
        self._y_off = 0.0

    def spawn(self, state, frame):
        r = self.rng
        out: List[Dict[str, Any]] = []
        if frame < self._next:
            return out
        self._next = frame + self.period
        y_o_o = float(r.uniform(-24.0, 24.0))
        vs = -y_o_o / 160.0
        base_y = self.H * 0.5 - 40.0 + y_o_o
        for i in range(2):
            for j in range(2):
                # GML spawns the two columns 200/280 px right of the battle centre, far
                # outside the env's 36 px remove margin; the sim starts the wave with the
                # leading column just outside the right wall and the second column 80 px
                # behind it (inside the box), keeping the 80 px pitch.
                x = self.W + 10.0 - i * self.pitch
                y = base_y + j * self.pitch
                out.append(_bullet(x, y, self.size, self.size, -self.speed, vs, "block",
                                   grazepoints=5.0, _max_speed=self.max_speed, _accel=self.accel))
        return out

    def update(self, state, frame):
        for b in state["bullets"]:
            if b.get("kind") != "block" or b.get("dead"):
                continue
            b["hs"] = max(float(b["hs"]) - float(b.get("_accel", 0.07)),
                          -float(b.get("_max_speed", 7.5)))


# --------------------------------------------------------------------------- 14. susie
class Susie(Pattern):
    """Susie & Lancer (fightsusie): axes + spade rain + side spades.

    GML sources:
      * obj_susieenemy_Step_0.gml:29-52 and obj_lancerboss2_Step_0.gml:65-90 pick
        dbulletcontroller type 85 (Susie's axes), 20 (spade rain) or 21 (side spades).
      * obj_dbulletcontroller_Step_0.gml:871-984  type 85: every 27 frames spawns an
        obj_axebullet at x = view+540 (right of the box), y = battle centre;
        obj_axebullet_Create_0.gml:6-8: hspeed = -7.6 - random(1.5), vspeed = -2 +
        random(4), gravity 0.13 (to the left) -> accelerates into the box;
        grazepoints = 4 in Create but overwritten to 5 by scr_bullet_inherit
        (obj_susieenemy_Step_0.gml:33-34 sets dc.grazepoints = 5).
      * obj_dbulletcontroller_Step_0.gml:328-360  type 20: every 8 frames a spade
        (obj_regularbullet + spr_spadebullet) at the heart column +/-80 px from the top;
        vspeed 3, gravity 0.3, hspeed -0.6..+0.6; dc.grazepoints = 3.
      * obj_dbulletcontroller_Step_0.gml:362-418  type 21: every 9 frames a side spade
        from the left/right box edge at a random y, speed 5, friction -0.1 (accelerating).
      * obj_lancerboss2_Step_0.gml:65-90: Lancer's turn = type 20/21; Susie's = 85/20.
    Sim (one mixed family, periods/speeds scaled down for the myopic BC expert):
    axes every 40-48 f (24x22 hitbox, real speed 7.6-9.1 px/f + 0.13 accel; default
    2.2-2.8 px/f + 0.04 accel), spade rain every 18-23 f (14x14 hitbox, vs 2.0-2.4 +
    0.05 gravity, grazepoints 3), side spades every 24-31 f (speed 2.4-2.9 + 0.05 accel).
    The expert still dies often here (axes): a 24x22 hitbox entering from the right beats
    a 14.6 px lookahead; the RL stage is what teaches this family.
    The spade hitbox is not visible in the bridge recordings yet (the fight is upcoming);
    14x14 is an estimate from the 36x34 sprite - see BULLET_TYPES.md.
    """

    name = "susie"
    max_live = 60

    def configure(self) -> None:
        r = self.rng
        self.axe_period = int(r.integers(40, 48))            # real 27
        self.axe_speed = float(r.uniform(2.2, 2.8))          # real 7.6-9.1
        self.axe_gravity = 0.04                              # real 0.13
        self.axe_w, self.axe_h = 24.0, 22.0                  # estimate (sprite 32x30)
        self.spade_period = int(r.integers(18, 23))          # real 8
        self.spade_speed = float(r.uniform(2.0, 2.4))        # real 3.0
        self.spade_gravity = 0.05                            # real 0.3
        self.side_period = int(r.integers(24, 31))           # real 9
        self.side_speed = float(r.uniform(2.4, 2.9))         # real 5.0
        self.side_accel = 0.05                               # real friction -0.1
        self.spade_size = 14.0                               # estimate
        self._next_axe = int(r.integers(14, 28))
        self._next_spade = int(r.integers(8, 18))
        self._next_side = int(r.integers(20, 36))
        self.side = 1

    def spawn(self, state, frame):
        r = self.rng
        out: List[Dict[str, Any]] = []
        soul = state["soul"]
        if frame >= self._next_axe:
            self._next_axe = frame + self.axe_period
            y = float(r.uniform(0.15 * self.H, 0.85 * self.H))
            out.append(_bullet(self.W + self.axe_w * 0.5 + 16.0, y, self.axe_w, self.axe_h,
                               -(self.axe_speed + float(r.uniform(0.0, 0.6))),
                               float(r.uniform(-1.2, 1.2)), "axe", grazepoints=5.0,
                               _grav=self.axe_gravity, _max_speed=9.0, ttl=120))
        if frame >= self._next_spade:
            self._next_spade = frame + self.spade_period
            x = min(max(float(soul["cx"]) + float(r.uniform(-70.0, 70.0)), 8.0), self.W - 8.0)
            out.append(_bullet(x, -self.spade_size * 0.5 - 2.0, self.spade_size, self.spade_size,
                               float(r.uniform(-0.5, 0.5)), self.spade_speed, "spadefall",
                               grazepoints=3.0, _grav=self.spade_gravity, _max_speed=7.0))
        if frame >= self._next_side:
            self._next_side = frame + self.side_period
            self.side = -self.side
            x = -self.spade_size * 0.5 - 2.0 if self.side < 0 else self.W + self.spade_size * 0.5 + 2.0
            y = float(r.uniform(8.0, self.H - 8.0))
            out.append(_bullet(x, y, self.spade_size, self.spade_size, self.side * self.side_speed, 0.0,
                               "spadeside", grazepoints=5.0, _accel=self.side_accel,
                               _max_speed=8.0, _sgn=float(self.side)))
        return out

    def update(self, state, frame):
        for b in state["bullets"]:
            if b.get("dead"):
                continue
            kind = b.get("kind")
            if kind == "axe":
                b["hs"] = max(float(b["hs"]) - float(b.get("_grav", 0.12)),
                              -float(b.get("_max_speed", 9.0)))
            elif kind == "spadefall":
                b["vs"] = min(float(b["vs"]) + float(b.get("_grav", 0.3)),
                              float(b.get("_max_speed", 7.0)))
            elif kind == "spadeside":
                spd = math.hypot(float(b["hs"]), float(b["vs"])) + float(b.get("_accel", 0.1))
                spd = min(spd, float(b.get("_max_speed", 8.0)))
                b["hs"] = float(b.get("_sgn", 1.0)) * spd
                b["vs"] = 0.0


# --------------------------------------------------------------------------- 15. hathy
class Hathy(Pattern):
    """Hathy (Card Castle): contracting heart ring + spinhearts that launch at the heart.

    GML sources:
      * obj_heartenemy_Step_0.gml:64-71 and obj_headhathy_Step_0.gml:64-72 pick
        obj_spinheart (type 0, joker=1 for Head Hathy) or dbulletcontroller type 33
        (obj_heartshaper, type 1, maxradius 50; headhathy: ratio 1.3 - n/10).
      * obj_heartshaper_Step_0.gml:19-110  type 1: 16 obj_regularbullet_permanent hearts
        (spr_heartbullet), spawn radius 160 around a point near the box centre, radius
        shrinks 4 px/frame while > maxradius, then grows 8 px/frame and fades out; heart
        positions follow a circle: x = sin(pi*t/8 + siner/20)*r, y = cos(...)*r;
        grazepoints = 2.
      * obj_spinheart_Create_0.gml:1-14 and Step_0.gml:1-96: the spinheart appears at
        the heart's position (x = obj_heart.x+8, y = obj_heart.y+8), becomes active after
        its fade-in, spins (image_angle += 24/frame for 26.25..37.5 frames), then launches
        in the resulting cardinal direction (left/down/right/up) at speed 2.5 with
        friction -0.5 (accelerating 0.5 px/frame^2); grazepoints = 5; its grazed flag is
        reset every 15 frames while grazing (Step_0.gml:81-92).
      * obj_smallcheckers_enemy_Step_0.gml:47-51 also spawns obj_spinheart on K.Round's
        small checker (Card Castle); the same family is reused there.
    Sim: a 16-heart ring (16x16, grazepoints 2) closes from outside the box to
    r_min = 0.46*S (the GML maxradius=50 scaled to the box), then fades.  Spinhearts
    (18x18, grazepoints 5, graze_reset 15) are spawned on a cardinal lane through the
    heart, 26 px to the side of the soul (the real one spawns exactly on the heart; that
    is unescapable for the sim expert, which returns 'stay' when a bullet overlaps the
    soul); they charge 24-36 frames via the env's ``delay`` flag, then launch along the
    lane at 2.5 px/f + 0.5 px/f^2 (max 8).
    """

    name = "hathy"
    max_live = 40

    def configure(self) -> None:
        r = self.rng
        self.ring_period = int(r.integers(72, 100))          # GML controller ≈ every 26f; stretched
        self.ring_n = 16
        self.ring_size = 16.0
        self.ring_r0 = min(0.80 * self.S, 0.5 * self.S + 24.0)
        self.ring_rmin = 0.46 * self.S
        self.ring_shrink = float(r.uniform(3.6, 4.4))        # real radius -= 4
        self.ring_grow = 6.0
        self.spin_period = int(r.integers(52, 72))
        self.spin_charge = int(r.integers(24, 37))
        self.spin_speed0 = 2.5
        self.spin_accel = 0.5
        self.spin_max = 8.0
        self.spin_size = 18.0
        self.spin_offset = 26.0
        self._next_ring = int(r.integers(20, 40))
        self._next_spin = int(r.integers(34, 60))

    def _ring_bbox(self, cx: float, cy: float, r: float, t: int, siner: float) -> List[float]:
        ang = math.pi * t / 8.0 + siner / 20.0
        x = cx + math.sin(ang) * r
        y = cy - math.cos(ang) * r
        h = self.ring_size * 0.5
        return [x - h, y - h, x + h, y + h]

    def spawn(self, state, frame):
        r = self.rng
        out: List[Dict[str, Any]] = []
        if frame >= self._next_ring:
            self._next_ring = frame + self.ring_period
            cx = self.W * 0.5 + float(r.uniform(-8.0, 8.0))
            cy = self.H * 0.5 + float(r.uniform(-8.0, 8.0))
            for t in range(self.ring_n):
                bb = self._ring_bbox(cx, cy, self.ring_r0, t, 0.0)
                out.append({"bbox": bb, "hs": 0.0, "vs": 0.0, "kind": "heartring",
                            "grazepoints": 2.0, "_cx": cx, "_cy": cy, "_r": self.ring_r0,
                            "_t": t, "_siner": 0.0, "_state": 0, "_fade": 0})
        if frame >= self._next_spin:
            self._next_spin = frame + self.spin_period
            soul = state["soul"]
            d = int(r.integers(4))
            dx, dy = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))[d]
            h = self.spin_size * 0.5
            # The real spinheart appears ON the heart (and the sim expert cannot escape a
            # bullet that already overlaps the soul - it returns 'stay'), so the sim spawns
            # it on the lane through the heart but offset 26 px to the side; it charges there
            # (delay = charge + 2, invisible to damage/graze) and then launches along that
            # cardinal lane, accelerating 0.5 px/frame^2 up to 8 px/frame.
            px = float(soul["cx"]) + (-dy) * self.spin_offset
            py = float(soul["cy"]) + dx * self.spin_offset
            out.append({"bbox": [px - h, py - h, px + h, py + h],
                        "hs": 0.0, "vs": 0.0, "kind": "spinheart", "grazepoints": 5.0,
                        "graze_reset": 15, "delay": self.spin_charge + 2,
                        "_charge": 0, "_dirx": dx, "_diry": dy,
                        "_spd": self.spin_speed0, "_accel": self.spin_accel,
                        "_max_speed": self.spin_max})
        return out

    def update(self, state, frame):
        for b in state["bullets"]:
            if b.get("dead"):
                continue
            if b.get("kind") == "heartring":
                r = float(b["_r"])
                if int(b["_state"]) == 0:
                    r -= self.ring_shrink
                    if r <= self.ring_rmin:
                        r = self.ring_rmin
                        b["_state"] = 1
                else:
                    r += self.ring_grow
                    b["_fade"] = int(b.get("_fade", 0)) + 1
                    if b["_fade"] >= 8:
                        b["dead"] = True
                b["_r"] = r
                siner = float(b.get("_siner", 0.0)) + 1.5
                b["_siner"] = siner
                b["bbox"] = self._ring_bbox(float(b["_cx"]), float(b["_cy"]), r, int(b["_t"]), siner)
            elif b.get("kind") == "spinheart":
                if int(b.get("delay", 0) or 0) > 0:
                    b["hs"] = 0.0
                    b["vs"] = 0.0
                else:
                    spd = min(float(b.get("_spd", 2.5)) + float(b.get("_accel", 0.5)),
                              float(b.get("_max_speed", 8.0)))
                    b["_spd"] = spd
                    b["hs"] = float(b["_dirx"]) * spd
                    b["vs"] = float(b["_diry"]) * spd


# --------------------------------------------------------------------------- registry
PATTERN_CLASSES: Tuple[type, ...] = (
    HorizontalWall,
    CornerSpread,
    RingBurst,
    Spiral,
    CheckerSweep,
    Homing,
    VerticalColumns,
    Bouncers,
    Scythe,
    Mixed,
    Rabbick,
    Clubs,
    Bloxer,
    Susie,
    Hathy,
)
PATTERN_NAMES: Tuple[str, ...] = tuple(c.name for c in PATTERN_CLASSES)
PATTERN_IDS: Dict[str, int] = {n: i for i, n in enumerate(PATTERN_NAMES)}
PATTERNS_BY_NAME: Dict[str, type] = {c.name: c for c in PATTERN_CLASSES}


def pattern_id(pattern: Any) -> int:
    """Resolve a pattern name / index / instance to its id (raises for unknown names)."""
    if isinstance(pattern, (int, np.integer)):
        pid = int(pattern)
        if not 0 <= pid < len(PATTERN_NAMES):
            raise ValueError("pattern id out of range: %r" % (pattern,))
        return pid
    if isinstance(pattern, str):
        if pattern not in PATTERN_IDS:
            raise ValueError("unknown pattern %r (known: %s)" % (pattern, ", ".join(PATTERN_NAMES)))
        return PATTERN_IDS[pattern]
    name = getattr(pattern, "name", None)
    if name in PATTERN_IDS:
        return PATTERN_IDS[name]
    return -1


def make_pattern(pattern: Any, rng: Optional[np.random.Generator] = None,
                 box_size: Tuple[float, float] = DEFAULT_BOX) -> Pattern:
    """Instantiate a pattern by name, index or class (fresh per-episode parameters)."""
    if isinstance(pattern, type) and issubclass(pattern, Pattern):
        return pattern(rng, box_size)
    pid = pattern_id(pattern)
    if pid < 0:
        raise ValueError("unknown pattern %r" % (pattern,))
    return PATTERN_CLASSES[pid](rng, box_size)


__all__ = [
    "DEFAULT_BOX", "SOUL_SIZE", "SOUL_HALF", "SOUL_SPEED", "Pattern", "PATTERN_CLASSES",
    "PATTERN_NAMES", "PATTERN_IDS", "PATTERNS_BY_NAME", "make_pattern", "pattern_id",
    "ring_descriptors", "HorizontalWall", "CornerSpread", "RingBurst", "Spiral",
    "CheckerSweep", "Homing", "VerticalColumns", "Bouncers", "Scythe", "Mixed",
    "Rabbick", "Clubs", "Bloxer", "Susie", "Hathy",
]
