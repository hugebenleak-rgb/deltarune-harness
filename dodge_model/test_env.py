"""test_env.py -- offline self-tests for the dodge simulator (numpy only, no torch).

Run:      python dodge_model/test_env.py
Options:  python dodge_model/test_env.py --bench N     # N seeds per pattern for the
                                                       # expert-rollout table (default 3)

Covers:
  * API constants, observation shape/dtype/normalisation, action order (= battle._CANDIDATES)
  * 9 actions (diagonals 0.7071 * 4 px), clamping of the 15x15 soul to the box interior
  * collision / edge-touching / reward / done / timeout / failure_info / spawn safety / ttl
  * bullet culling outside box+margin, rigid bouncing, jigsaw tracking, optional shaping
  * observation raster: occupancy, mean hs/vs channels (clipped), soul gaussian, ramps
  * pattern factory: names, ids, determinism, reset(seed), spawn-before-60-frames, descriptor
    sanity, per-seed determinism of the spawn sequence
  * expert_action: key -> action mapping, simple-state behaviour (an approaching bullet from
    the right never yields 'right'), None-fallback, consistency with battle._CANDIDATES
  * expert-driven rollouts (per pattern x seeds): survival table + random-policy baseline
  * VecDodgeEnv: shapes, auto-reset, determinism

Prints ALL PASSED when everything holds.
"""
from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dodge_model.env import (  # noqa: E402
    ACTION_KEYS, ACTION_NAMES, N_ACTIONS, OBS_CHANNELS, GRID_SIZE, SOUL_HALF, SOUL_SPEED,
    DIAGONAL, SPEED_NORM, REMOVE_MARGIN, SPAWN_CLEARANCE, HIT_PENALTY, SURVIVE_REWARD,
    SHAPE_CAP, DodgeEnv, VecDodgeEnv,
)
from dodge_model.patterns import (  # noqa: E402
    PATTERN_NAMES, PATTERN_CLASSES, PATTERNS_BY_NAME, make_pattern, pattern_id, Pattern,
    jigsaw_bullet,
)
from dodge_model import expert as expert_mod  # noqa: E402
from dodge_model.expert import expert_action, keys_to_action, action_to_keys, planner_keys  # noqa: E402

BOX_W, BOX_H = 86.0, 87.0
BOX = (0.0, 0.0, BOX_W, BOX_H)
FRAMES = 600
CENTER = (BOX_W * 0.5, BOX_H * 0.5)          # (43.0, 43.5) = soul start (centre of the box)

_FAILS = []
_N_CHECKS = 0


def check(cond, msg):
    global _N_CHECKS
    _N_CHECKS += 1
    if not cond:
        _FAILS.append(msg)
        print("  [FAIL] " + str(msg))


def approx(a, b, tol=1e-4):
    return abs(float(a) - float(b)) <= tol


def section(title):
    print("\n== " + title + " ==")


# --------------------------------------------------------------------------- test patterns
class IdlePattern(Pattern):
    """Spawns nothing (soul movement / clamp / obs tests)."""
    name = "idle_test"

    def configure(self):
        pass


class OneBulletPattern(Pattern):
    """One known bullet at frame 1: bbox [10,10,20,20], hs=+2, vs=-3."""
    name = "one_bullet_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [10.0, 10.0, 20.0, 20.0], "hs": 2.0, "vs": -3.0, "kind": "test"}]


class FastBulletPattern(Pattern):
    """A bullet that ends up inside the box with |v| = 50 px/frame (obs speed clip test)."""
    name = "fast_bullet_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [60.0, 60.0, 70.0, 70.0], "hs": -50.0, "vs": -50.0, "kind": "test"}]


class ApproachPattern(Pattern):
    """Bullet [70,36,80,46] moving left at 6 px/frame: hits the centred soul on frame 4."""
    name = "approach_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [70.0, 36.0, 80.0, 46.0], "hs": -6.0, "vs": 0.0, "kind": "test"}]


class TouchPattern(Pattern):
    """Bullet that comes to rest edge-to-edge with the soul (frame 4), then overlaps (frame 5)."""
    name = "touch_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [70.5, 36.0, 80.5, 46.0], "hs": -5.0, "vs": 0.0, "kind": "test"}]


class UnsafeSpawnPattern(Pattern):
    """Spawns one bullet right on top of the soul -> must be dropped by the spawn filter."""
    name = "unsafe_spawn_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [35.5, 36.0, 50.5, 51.0], "hs": 0.0, "vs": 0.0, "kind": "test"}]


class NearSpawnPattern(Pattern):
    """Spawns a bullet 1 px outside the soul's bbox (inside SPAWN_CLEARANCE) -> dropped."""
    name = "near_spawn_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [52.0, 36.0, 62.0, 46.0], "hs": 0.0, "vs": 0.0, "kind": "test"}]


class ExitPattern(Pattern):
    """Bullet spawned outside the box moving further out: kept on frame 1, culled on frame 2."""
    name = "exit_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [-30.0, 10.0, -20.0, 20.0], "hs": -10.0, "vs": 0.0, "kind": "test"}]


class BounceXPattern(Pattern):
    """A bouncer in the top lane (y 8-18): bounces left<->right, never reaches the soul."""
    name = "bounce_x_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [74.0, 8.0, 84.0, 18.0], "hs": 3.2, "vs": 0.0, "kind": "test", "bounce": True}]


class BounceYPattern(Pattern):
    """A bouncer in the left lane (x 8-18) moving down: bounces off the bottom wall."""
    name = "bounce_y_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [8.0, 76.0, 18.0, 86.0], "hs": 0.0, "vs": 3.2, "kind": "test", "bounce": True}]


class NearPattern(Pattern):
    """A static bullet 5 px to the right of the soul (shaping test; never hits while staying)."""
    name = "near_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [55.5, 38.5, 65.5, 48.5], "hs": 0.0, "vs": 0.0, "kind": "test"}]


class TtlPattern(Pattern):
    """A bullet in the soul's lane that would hit on frame 2, but expires at the end of
    frame 2 before the collision check (ttl = 2 frames)."""
    name = "ttl_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [{"bbox": [60.0, 36.0, 70.0, 46.0], "hs": -6.0, "vs": 0.0, "kind": "test", "ttl": 2}]


class JigsawPattern(Pattern):
    """One jigsaw bullet at (10, 43.5) tracking the soul's x, then dashing right."""
    name = "jigsaw_test"

    def configure(self):
        self.fired = False

    def spawn(self, state, frame):
        if self.fired:
            return []
        self.fired = True
        return [jigsaw_bullet(10.0, 43.5, 10.0, 0, 2.0, 5, 4.0, 1.0, 43.0, 43.5)]

    def update(self, state, frame):
        soul = state["soul"]
        from dodge_model.patterns import jigsaw_update
        jigsaw_update(state["bullets"], float(soul["cx"]), float(soul["cy"]))


def _env_with(pattern, seed=0, **kw):
    """Env built with a custom (deterministic) pattern instance."""
    kw.setdefault("box_size", (BOX_W, BOX_H))
    return DodgeEnv(pattern=pattern, seed=seed, **kw)


def idle_env(**kw):
    return _env_with(IdlePattern(np.random.default_rng(0)), **kw)


def _mk_state(soul_bbox, bullets, walls=None):
    return {
        "soul": {"bbox": list(soul_bbox), "speed": SOUL_SPEED},
        "walls": [list(BOX)] if walls is None else walls,
        "bullets": [{"bbox": list(b[0:4]), "hs": float(b[4]), "vs": float(b[5]), "kind": "test"} for b in bullets],
    }


# --------------------------------------------------------------------------- 1. API / obs
def test_api_and_obs():
    section("API constants, obs shape/dtype/normalisation, action order")
    env = DodgeEnv(seed=0)
    obs = env.reset(seed=0)
    check(env.obs_shape == (OBS_CHANNELS, GRID_SIZE, GRID_SIZE) == (6, 43, 43), "obs_shape == (6, 43, 43)")
    check(isinstance(obs, np.ndarray) and obs.shape == env.obs_shape and obs.dtype == np.float32,
          "reset() -> float32 array of obs_shape")
    check(np.isfinite(obs).all(), "obs is finite")
    check(float(obs.min()) >= -1.0 and float(obs.max()) <= 1.0, "obs within [-1, 1]")
    check(float(obs[0].max()) == 0.0, "no bullets at reset -> ch0 all zero")
    check(float(obs[1].max()) == 0.0 and float(obs[2].min()) == 0.0, "speed channels zero at reset")
    check(env.n_actions == 9 and N_ACTIONS == 9 and len(ACTION_KEYS) == 9, "9 actions")
    expected_names = ["stay", "left", "right", "up", "down", "left+up", "right+up", "left+down", "right+down"]
    check(list(env.action_names) == expected_names == list(ACTION_NAMES), "action_names order")
    check(tuple(env.action_keys) == ACTION_KEYS, "action_keys exposed")
    check(tuple(ACTION_KEYS[0]) == () and tuple(ACTION_KEYS[5]) == ("left", "up") and tuple(ACTION_KEYS[8]) == ("right", "down"),
          "action index 0=stay, 5=left+up, 8=right+down (same order as battle._CANDIDATES)")
    check(tuple(env.pattern_names) == tuple(PATTERN_NAMES) and len(PATTERN_NAMES) == 15,
          "pattern_names == 15 built-in families (10 original + 5 GML-derived)")
    check(len(set(PATTERN_NAMES)) == len(PATTERN_NAMES), "pattern names unique")
    check(all(0 <= env.pattern_ids[n] < 15 for n in PATTERN_NAMES) and
          env.pattern_ids[PATTERN_NAMES[3]] == 3, "pattern_ids mapping")
    check(env.pattern.name in PATTERN_NAMES and env.pattern_id == env.pattern_ids[env.pattern.name] and
          env.pattern_name == env.pattern.name, "reset() picks a built-in pattern and records its id")
    # soul gaussian at the centre: peak in cell (21, 21) with value ~1
    check(np.unravel_index(int(obs[3].argmax()), obs[3].shape) == (21, 21), "soul gaussian peaks at the centre cell")
    check(float(obs[3].max()) > 0.99, "soul gaussian peak ~ 1")
    check(float(obs[3].sum()) > 1.0 and float(obs[3][21, 25]) < 0.99, "soul gaussian is localised")
    # wall ramps
    check(np.allclose(obs[4], obs[4][0:1, :]) and approx(obs[4][0, 0], 2 * 0.5 / 43 - 1) and
          approx(obs[4][0, 42], 2 * 42.5 / 43 - 1), "ch4 = x ramp (-1 left .. +1 right)")
    check(np.allclose(obs[5], obs[5][:, 0:1]) and approx(obs[5][0, 0], 2 * 0.5 / 43 - 1) and
          approx(obs[5][42, 0], 2 * 42.5 / 43 - 1), "ch5 = y ramp (-1 top .. +1 bottom)")
    # repeatability of reset(seed)
    obs2 = env.reset(seed=0)
    check(np.array_equal(obs, obs2), "reset(seed) is repeatable")
    names = {DodgeEnv(seed=s).pattern_name for s in range(40)}
    check(len(names) >= 8, "random pattern selection covers most families (%d distinct in 40 seeds)" % len(names))
    # box size / grid are configurable
    e2 = DodgeEnv(pattern="scythe", seed=1, box_size=(149.0, 149.0))
    o2 = e2.reset()
    check(e2.obs_shape == (6, 43, 43) and o2.shape == (6, 43, 43), "obs_shape is fixed (43x43) for any box size")
    check(approx(e2.soul[0], 74.5) and approx(e2.soul[1], 74.5), "soul starts at the centre of a custom box")


def test_actions_and_clamp():
    section("actions: 9 moves (diagonal 0.7071 * 4 px), clamp to the 15x15 interior")
    sx0, sy0 = CENTER
    for a, keys in enumerate(ACTION_KEYS):
        env = idle_env()
        env.reset()
        env.step(a)
        dx = ("right" in keys) - ("left" in keys)
        dy = ("down" in keys) - ("up" in keys)
        k = DIAGONAL if (dx and dy) else 1.0
        ex = min(max(sx0 + dx * k * SOUL_SPEED, SOUL_HALF), BOX_W - SOUL_HALF)
        ey = min(max(sy0 + dy * k * SOUL_SPEED, SOUL_HALF), BOX_H - SOUL_HALF)
        check(approx(env.soul[0], ex) and approx(env.soul[1], ey),
              "action %d (%s) displacement %.4f %.4f" % (a, ACTION_NAMES[a], env.soul[0] - sx0, env.soul[1] - sy0))
    # diagonal speed per axis = 0.7071 * 4
    env = idle_env()
    env.reset()
    env.step(5)
    check(approx(env.soul[0] - sx0, -DIAGONAL * SOUL_SPEED) and approx(env.soul[1] - sy0, -DIAGONAL * SOUL_SPEED),
          "left+up = -0.7071*4 on both axes")
    # clamp to the interior: soul bbox stays inside the box
    env = idle_env()
    env.reset()
    for _ in range(40):
        env.step(1)
    check(approx(env.soul[0], SOUL_HALF) and approx(env.soul_bbox()[0], 0.0), "left wall clamp: bbox x0 == 0")
    for _ in range(40):
        env.step(3)
    check(approx(env.soul[1], SOUL_HALF) and approx(env.soul_bbox()[1], 0.0), "top wall clamp: bbox y0 == 0")
    env = idle_env()
    env.reset()
    for _ in range(40):
        env.step(2)
    check(approx(env.soul[0], BOX_W - SOUL_HALF) and approx(env.soul_bbox()[2], BOX_W), "right wall clamp: bbox x1 == W")
    for _ in range(40):
        env.step(4)
    check(approx(env.soul[1], BOX_H - SOUL_HALF) and approx(env.soul_bbox()[3], BOX_H), "bottom wall clamp: bbox y1 == H")
    env = idle_env()
    env.reset()
    for _ in range(40):
        env.step(5)
    check(approx(env.soul[0], SOUL_HALF) and approx(env.soul[1], SOUL_HALF), "diagonal clamp at top-left")
    for _ in range(80):
        env.step(8)
    check(approx(env.soul[0], BOX_W - SOUL_HALF) and approx(env.soul[1], BOX_H - SOUL_HALF), "diagonal clamp at bottom-right")
    # invalid actions
    env = idle_env()
    env.reset()
    for bad, exc in ((9, ValueError), (-1, ValueError), (100, ValueError), (1.5, TypeError), ("left", TypeError), (True, TypeError)):
        try:
            env.step(bad)
            check(False, "step(%r) must raise %s" % (bad, exc.__name__))
        except exc:
            check(True, "")
    # np integer actions are accepted
    env = idle_env()
    env.reset()
    env.step(np.int64(2))
    check(approx(env.soul[0], sx0 + SOUL_SPEED), "np.int64 action accepted")


def test_obs_raster():
    section("observation raster: occupancy, mean-speed channels, clipping, soul gaussian")
    env = _env_with(OneBulletPattern(np.random.default_rng(0)))
    obs = env.reset()
    check(obs.shape == (6, 43, 43) and float(obs[0].max()) == 0.0, "clean reset obs")
    obs, r, done, info = env.step(0)
    check(len(env.bullets) == 1 and all(approx(v, w) for v, w in zip(env.bullets[0]["bbox"], [12.0, 7.0, 22.0, 17.0])),
          "test bullet moved to [12, 7, 22, 17]")
    occ = obs[0]
    # 2 px cells: x in [12,22) -> cols 6..10 ; y in [7,17) -> rows 3..8
    check(int(occ.sum()) == 30, "occupancy covers exactly 5 x 6 cells (sum 30), got %d" % int(occ.sum()))
    check(bool(occ[3:9, 6:11].all()), "occupied cells are rows 3..8 x cols 6..10")
    check(float(occ[:3].sum()) == 0.0 and float(occ[9:].sum()) == 0.0 and float(occ[:, :6].sum()) == 0.0 and
          float(occ[:, 11:].sum()) == 0.0, "no stray occupied cells")
    v = 2.0 / SPEED_NORM
    check(bool(np.allclose(obs[1][3:9, 6:11], v)) and float(obs[1][0, 0]) == 0.0, "ch1 = hs / 10 in occupied cells only")
    check(bool(np.allclose(obs[2][3:9, 6:11], -3.0 / SPEED_NORM)) and float(obs[2][0, 42]) == 0.0,
          "ch2 = vs / 10 in occupied cells only")
    check(approx(obs[1].max(), 0.2, 1e-6) and approx(obs[2].min(), -0.3, 1e-6), "speed channel extrema")
    # soul gaussian follows the soul: 2 rights -> centre x = 51 -> cell 25
    env = idle_env()
    env.reset()
    for _ in range(2):
        obs, r, done, info = env.step(2)
    check(approx(env.soul[0], 51.0), "soul centre x == 51 after 2 right steps")
    peak = np.unravel_index(int(obs[3].argmax()), obs[3].shape)
    check(peak == (21, 25) and float(obs[3].max()) > 0.99, "soul gaussian peak moved to cell (21, 25)")
    check(float(obs[3][21, 25]) > float(obs[3][21, 28]) > float(obs[3][21, 35]),
          "soul gaussian decays away from the soul")
    check(float(obs[3][0, 0]) < 0.01, "soul gaussian is negligible in the far corner")
    # speed channels clip at +-1
    env = _env_with(FastBulletPattern(np.random.default_rng(0)))
    env.reset()
    obs, r, done, info = env.step(0)
    check(len(env.bullets) == 1 and abs(float(env.bullets[0]["hs"])) > 10.0, "fast test bullet moved into the box")
    check(approx(obs[1].min(), -1.0) and approx(obs[2].min(), -1.0), "fast speed channels clip to -1")
    check(float(obs[1].max()) <= 1.0 and float(obs[2].max()) <= 1.0 and np.isfinite(obs).all(), "obs stays finite/bounded")
    check(approx(86.0 / 43, 2.0), "default box: 43 cells -> 2.0 px per cell in x")


def test_collision_reward_done():
    section("collision / edge touch / reward / done / failure_info / timeout / culling / spawn filter")
    # ---- hit on frame 4
    env = _env_with(ApproachPattern(np.random.default_rng(0)))
    env.reset()
    rewards, dones = [], []
    for _ in range(4):
        obs, r, d, info = env.step(0)
        rewards.append(r)
        dones.append(d)
        check(obs.shape == env.obs_shape and obs.dtype == np.float32 and np.isfinite(obs).all(), "step obs is valid")
    check(rewards[:3] == [1.0, 1.0, 1.0] and dones[:3] == [False, False, False], "3 surviving frames: +1, not done")
    check(rewards[3] == HIT_PENALTY == -10.0 and dones[3] is True, "hit frame: reward -10 and done")
    check(info["hit"] is True and info["timeout"] is False and info["frame"] == 4, "info: hit at frame 4")
    f = info["failure"]
    check(isinstance(f, dict) and f["frame"] == 4 and f["action"] == 0 and f["bullet_kind"] == "test", "failure_info fields")
    check(all(approx(a, b) for a, b in zip(f["soul_bbox"], [35.5, 36.0, 50.5, 51.0])), "failure soul_bbox")
    check(approx(f["bullet_hs"], -6.0) and approx(f["bullet_vs"], 0.0) and f["n_bullets"] == 1, "failure bullet velocity/count")
    check(f == env.failure_info, "env.failure_info is the same failure record")
    check(approx(info["episode_reward"], 1.0 + 1.0 + 1.0 - 10.0) and approx(env.episode_reward, -7.0), "cumulative reward -7")
    try:
        env.step(0)
        check(False, "step() after done must raise RuntimeError")
    except RuntimeError:
        check(True, "")
    # ---- edge-touching is safe, overlap is not
    env = _env_with(TouchPattern(np.random.default_rng(0)))
    env.reset()
    for i in range(4):
        obs, r, d, info = env.step(0)
        check(r == 1.0 and d is False, "touching edge on step %d does not collide" % (i + 1))
    check(len(env.bullets) == 1 and approx(env.bullets[0]["bbox"][0], 50.5), "bullet sits edge-to-edge (x0 == soul x1)")
    obs, r, d, info = env.step(0)
    check(r == -10.0 and d is True and info["hit"] is True and info["frame"] == 5, "one more pixel -> overlap -> hit")
    # ---- unsafe spawns are dropped (no instant death)
    for pat_cls in (UnsafeSpawnPattern, NearSpawnPattern):
        env = _env_with(pat_cls(np.random.default_rng(0)))
        env.reset()
        obs, r, d, info = env.step(0)
        check(len(env.bullets) == 0 and r == 1.0 and d is False and info["hit"] is False,
              "%s: spawn overlapping soul (+%g px clearance) is dropped" % (pat_cls.__name__, SPAWN_CLEARANCE))
    # ---- timeout / max_frames
    env = idle_env(max_frames=5)
    env.reset()
    for i in range(4):
        obs, r, d, info = env.step(0)
        check(r == 1.0 and d is False and info["timeout"] is False, "idle step %d: +1, not done" % (i + 1))
    obs, r, d, info = env.step(0)
    check(d is True and info["timeout"] is True and info["hit"] is False and info["failure"] is None and r == 1.0,
          "5th step: timeout, done, +1, no failure")
    check(approx(info["episode_reward"], 5.0) and env.failure_info is None, "episode reward 5.0, no failure_info")
    check(env.done is True, "env.done after timeout")
    try:
        env.step(0)
        check(False, "step() after timeout must raise RuntimeError")
    except RuntimeError:
        check(True, "")
    # ---- default episode length is 600 frames
    env = DodgeEnv(pattern="ring_burst", seed=0)
    check(env.max_frames == FRAMES, "default max_frames == 600 (20 s at 30 fps)")
    # ---- culling outside box + margin
    env = _env_with(ExitPattern(np.random.default_rng(0)))
    env.reset()
    env.step(0)
    check(len(env.bullets) == 1 and approx(env.bullets[0]["bbox"][0], -40.0), "bullet just outside margin is kept")
    env.step(0)
    check(len(env.bullets) == 0, "bullet fully outside box+margin is removed")
    env.step(0)
    check(len(env.bullets) == 0 and env.done is False, "culled bullet leaves the episode alive")
    # ---- ttl
    env = _env_with(TtlPattern(np.random.default_rng(0)))
    env.reset()
    seen = []
    for i in range(6):
        obs, r, d, info = env.step(0)
        seen.append((len(env.bullets), r, d))
    check(seen[0][0] == 1 and seen[1][0] == 0, "ttl bullet alive for exactly its 2 frames")
    check(all(x[0] == 0 for x in seen[2:]) and all(x[1] == 1.0 and x[2] is False for x in seen),
          "ttl bullet expires before the collision check; no hit")
    # ---- rigid bouncing: horizontal and vertical
    env = _env_with(BounceXPattern(np.random.default_rng(0)))
    env.reset()
    flips = 0
    prev_hs = None
    ok_bounds = True
    for i in range(400):
        obs, r, d, info = env.step(0)
        if d:
            ok_bounds = False
            break
        check_ok = len(env.bullets) == 1
        if not check_ok:
            ok_bounds = False
            break
        bb = env.bullets[0]["bbox"]
        if not (bb[0] >= -1e-9 and bb[2] <= BOX_W + 1e-9 and bb[1] >= -1e-9 and bb[3] <= BOX_H + 1e-9):
            ok_bounds = False
            break
        hs = env.bullets[0]["hs"]
        if prev_hs is not None and hs * prev_hs < 0:
            flips += 1
        prev_hs = hs
    check(ok_bounds and env.done is False, "bouncer stays inside the box and never hits the soul in the top lane (400 frames)")
    check(flips >= 4, "bouncing bullet reversed at the walls %d times" % flips)
    env = _env_with(BounceYPattern(np.random.default_rng(0)))
    env.reset()
    env.step(0)
    b = env.bullets[0]
    check(all(approx(v, w) for v, w in zip(b["bbox"], [8.0, 74.8, 18.0, 84.8])) and approx(b["vs"], -3.2),
          "vertical bounce: bbox reflected inside the bottom wall, vs flipped")
    # ---- optional proximity shaping
    env = _env_with(NearPattern(np.random.default_rng(0)), shaping=0.5)
    env.reset()
    obs, r, d, info = env.step(0)
    expected = SURVIVE_REWARD - 0.5 * (1.0 - 5.0 / SHAPE_CAP)
    check(approx(r, expected) and d is False, "shaping=0.5: reward %.4f (clearance 5 px)" % r)
    env = _env_with(NearPattern(np.random.default_rng(0)))
    env.reset()
    obs, r, d, info = env.step(0)
    check(r == 1.0, "shaping=0 (default): plain +1 reward even when close")
    # ---- jigsaw tracking / dash
    env = _env_with(JigsawPattern(np.random.default_rng(0)))
    env.reset()
    xs, ys, hs = [], [], []
    for i in range(9):
        obs, r, d, info = env.step(0)
        b = env.bullets[0]
        xs.append((b["bbox"][0] + b["bbox"][2]) * 0.5)
        ys.append((b["bbox"][1] + b["bbox"][3]) * 0.5)
        hs.append(b["hs"])
    check(all(approx(y, 43.5) for y in ys), "jigsaw tracker moves only along its axis (y stays 43.5)")
    check(xs[4] > xs[0], "jigsaw tracker moves toward the soul's x coordinate (%.1f -> %.1f)" % (xs[0], xs[4]))
    check(all(h >= 0.0 for h in hs) and hs[-1] > hs[4] + 2.0, "jigsaw commits to a faster dash after tracking (%s)" % [round(h, 2) for h in hs])


# --------------------------------------------------------------------------- pattern sanity
def _dummy_state(frame, bullets):
    """State for calling pattern.spawn() directly: soul on a Lissajous path inside the box."""
    cx = 43.0 + 20.0 * math.sin(frame * 0.05)
    cy = 43.5 + 20.0 * math.cos(frame * 0.037)
    return {"box": BOX, "W": BOX_W, "H": BOX_H, "frame": frame,
            "soul": {"cx": cx, "cy": cy, "bbox": [cx - SOUL_HALF, cy - SOUL_HALF, cx + SOUL_HALF, cy + SOUL_HALF],
                     "half": SOUL_HALF, "speed": SOUL_SPEED},
            "bullets": bullets}


def test_pattern_factory():
    section("pattern factory: names/ids, determinism, reset(seed), spawns within 60 frames, descriptors")
    check(len(PATTERN_NAMES) == len(PATTERN_CLASSES) == 15, "15 pattern classes registered")
    for i, name in enumerate(PATTERN_NAMES):
        cls = PATTERNS_BY_NAME[name]
        check(cls.name == name and PATTERN_CLASSES[i] is cls, "%s: class/name/index consistent" % name)
        p1 = make_pattern(name, np.random.default_rng(123))
        p2 = make_pattern(i, np.random.default_rng(123))
        check(type(p1) is cls and type(p2) is cls and isinstance(p1, Pattern), "%s: make_pattern by name and index" % name)
        check(p1.describe() == p2.describe(), "%s: sampled parameters deterministic for a seed" % name)
        p3 = make_pattern(i, np.random.default_rng(123))
        p1.reset(123)
        check(p1.describe() == p3.describe(), "%s: reset(seed) reproduces construction with that seed" % name)
        p4 = make_pattern(name, np.random.default_rng(124))
        check(p4.describe() != p3.describe(), "%s: different seed -> different parameters" % name)
        for fn in ("spawn", "update", "describe", "reset"):
            check(callable(getattr(p1, fn, None)), "%s: has %s()" % (name, fn))
    for bad in ("nope", 99, -1, 1.5):
        try:
            make_pattern(bad, np.random.default_rng(0))
            check(False, "make_pattern(%r) must raise ValueError" % (bad,))
        except ValueError:
            check(True, "")
    check(pattern_id("corner_spread") == 1 and pattern_id(3) == 3 and
          pattern_id(make_pattern("spiral")) == 3, "pattern_id(name/index/instance)")
    # ---- spawn sequence sanity with a moving dummy soul
    for name in PATTERN_NAMES:
        max_dim = 0.0
        min_dim = 1e9
        n_pos = 0
        first_frame = None
        bad = []
        for seed in (0, 1, 2):
            p = make_pattern(name, np.random.default_rng(100 + seed))
            live = []
            for frame in range(1, 121):
                out = p.spawn(_dummy_state(frame, live), frame) or []
                for d in out:
                    bb = d.get("bbox")
                    if bb is None or len(bb) != 4 or not all(math.isfinite(float(v)) for v in bb):
                        bad.append((seed, frame, d))
                        continue
                    hs, vs = float(d.get("hs", 0.0)), float(d.get("vs", 0.0))
                    if not (math.isfinite(hs) and math.isfinite(vs)):
                        bad.append((seed, frame, "velocity"))
                    x0, x1 = min(bb[0], bb[2]), max(bb[0], bb[2])
                    y0, y1 = min(bb[1], bb[3]), max(bb[1], bb[3])
                    w, h = x1 - x0, y1 - y0
                    if w <= 0.01 or h <= 0.01:
                        continue  # hidden terrain slots (CheckerSweep) are zero-area
                    n_pos += 1
                    if first_frame is None or frame < first_frame:
                        first_frame = frame
                    max_dim = max(max_dim, w, h)
                    min_dim = min(min_dim, w, h)
                    # must intersect the box + removal margin, otherwise the env culls it at once
                    if not (x1 > -REMOVE_MARGIN - 0.01 and x0 < BOX_W + REMOVE_MARGIN + 0.01 and
                            y1 > -REMOVE_MARGIN - 0.01 and y0 < BOX_H + REMOVE_MARGIN + 0.01):
                        bad.append((seed, frame, "spawned fully outside box+margin", bb))
                live = (live + [d for d in out if d.get("bbox") and (d["bbox"][2] - d["bbox"][0]) > 0.01])[-50:]
        check(not bad, "%s: every spawned descriptor is finite/valid (%d bad)" % (name, len(bad)))
        check(first_frame is not None and first_frame <= 60, "%s: spawns bullets within 60 frames (first at %s)" % (name, first_frame))
        check(min_dim >= 4.0 and max_dim <= 60.0, "%s: bullet hitboxes 4..60 px (min %.1f max %.1f)" % (name, min_dim, max_dim))
    # ---- exact determinism of the spawn sequence for a given seed
    for name in PATTERN_NAMES:
        def _seq():
            p = make_pattern(name, np.random.default_rng(7))
            live = []
            seq = []
            for frame in range(1, 81):
                out = p.spawn(_dummy_state(frame, live), frame) or []
                seq.append([(tuple(round(float(v), 9) for v in d["bbox"]), round(float(d.get("hs", 0.0)), 9),
                             round(float(d.get("vs", 0.0)), 9), d.get("kind")) for d in out])
                live = (live + [d for d in out if (d["bbox"][2] - d["bbox"][0]) > 0.01])[-50:]
            return seq
        check(_seq() == _seq(), "%s: spawn sequence deterministic for a seed" % name)


def test_env_bullet_invariants(seeds):
    """Expert rollouts + env invariants (soul in box, bullets bounded, obs valid, info sane)."""
    section("expert rollouts per pattern x %d seeds: env invariants + survival table" % len(seeds))
    rows = []
    for name in PATTERN_NAMES:
        surv, hits, kinds = [], 0, []
        for seed in seeds:
            env = DodgeEnv(pattern=name, seed=seed)
            obs = env.reset(seed=seed)
            pname = env.pattern_name
            bad = []
            if pname != name:
                bad.append("pattern_name %r != %r" % (pname, name))
            while not env.done:
                st = env.get_state()
                a = expert_action(st)
                if not (0 <= a < 9):
                    bad.append("expert returned %r" % (a,))
                obs, r, d, info = env.step(a)
                # --- invariants every frame
                if not (SOUL_HALF - 1e-9 <= env.soul[0] <= BOX_W - SOUL_HALF + 1e-9 and
                        SOUL_HALF - 1e-9 <= env.soul[1] <= BOX_H - SOUL_HALF + 1e-9):
                    bad.append("soul outside box at frame %d" % env.frame)
                sb = env.soul_bbox()
                if not (sb[0] >= -1e-9 and sb[1] >= -1e-9 and sb[2] <= BOX_W + 1e-9 and sb[3] <= BOX_H + 1e-9):
                    bad.append("soul bbox outside box at frame %d" % env.frame)
                if len(env.bullets) > 160:
                    bad.append("%d bullets at frame %d" % (len(env.bullets), env.frame))
                for b in env.bullets:
                    bb = b["bbox"]
                    w, h = bb[2] - bb[0], bb[3] - bb[1]
                    if not all(math.isfinite(float(v)) for v in bb):
                        bad.append("non-finite bullet at frame %d" % env.frame)
                        break
                    if w < -1e-9 or h < -1e-9 or w > 60.0 + 1e-6 or h > 60.0 + 1e-6:
                        bad.append("bullet size %.2fx%.2f at frame %d" % (w, h, env.frame))
                        break
                    if w > 0.01 and h > 0.01:
                        # active bullets must intersect box + margin (else they would have been culled)
                        if not (bb[2] > -REMOVE_MARGIN - 1e-6 and bb[0] < BOX_W + REMOVE_MARGIN + 1e-6 and
                                bb[3] > -REMOVE_MARGIN - 1e-6 and bb[1] < BOX_H + REMOVE_MARGIN + 1e-6):
                            bad.append("bullet fully outside box+margin at frame %d: %s" % (env.frame, bb))
                            break
                if obs.shape != (6, 43, 43) or obs.dtype != np.float32 or not np.isfinite(obs).all():
                    bad.append("bad obs at frame %d" % env.frame)
                elif float(obs.min()) < -1.0 - 1e-6 or float(obs.max()) > 1.0 + 1e-6:
                    bad.append("obs out of [-1,1] at frame %d" % env.frame)
                if r not in (SURVIVE_REWARD, HIT_PENALTY):
                    bad.append("unexpected reward %r" % (r,))
                if d:
                    if not (info["hit"] or info["timeout"]):
                        bad.append("done without hit/timeout")
                    if info["hit"] and (info["failure"] is None or env.failure_info != info["failure"]):
                        bad.append("hit without matching failure_info")
                    if info["timeout"] and (info["failure"] is not None or env.failure_info is not None):
                        bad.append("timeout with failure_info")
                if bad:
                    break
            check(not bad, "%s seed %d: env invariants (%s)" % (name, seed, "; ".join(bad[:2])))
            if env.done and env.frame < env.max_frames:
                hits += 1
                kinds.append(env.failure_info["bullet_kind"])
            surv.append(env.frame / float(env.max_frames))
        rows.append({"name": name, "seeds": list(seeds), "mean_survival": float(np.mean(surv)), "hits": hits,
                     "kinds": kinds, "min": float(np.min(surv))})
    # ---- print table
    print("  %-17s %-10s %-9s %s" % ("pattern", "survival", "hit/seeds", "hit kinds"))
    for r in rows:
        print("  %-17s %-10s %d/%d       %s" % (r["name"], "%.3f" % r["mean_survival"], r["hits"], len(seeds),
                                                ", ".join(r["kinds"]) if r["kinds"] else "-"))
    # The first ten families are the ones the hand-written max-min planner (BC expert)
    # was calibrated on.  The five GML-derived families appended later (rabbick, clubs,
    # bloxer, susie, hathy) are deliberately outside the planner's 3.65-frame lookahead:
    # a 25x21 rabbit or a 24x22 axe entering the box cannot be dodged by it, which is
    # exactly why the RL/DAgger stage trains on them.  So the >=0.85 gate only applies
    # to the original ten; the new families are printed and reported for information.
    orig = rows[:10]
    overall = float(np.mean([r["mean_survival"] for r in orig]))
    worst = min(orig, key=lambda r: r["mean_survival"])
    print("  overall expert survival, original 10 families (mean over patterns x seeds): %.4f" % overall)
    print("  GML-derived 5 families (outside the planner's calibration, RL targets): " +
          ", ".join("%s %.2f" % (r["name"], r["mean_survival"]) for r in rows[10:]))
    # ---- assertions (deterministic for the default seeds 0,1,2: all 600/600)
    check(overall >= 0.95, "overall expert survival of the original 10 families >= 0.95 (got %.4f)" % overall)
    check(worst["mean_survival"] >= 0.85, "every original pattern's expert survival >= 0.85 (worst: %s %.3f)" % (worst["name"], worst["mean_survival"]))
    for r in rows:
        if r["mean_survival"] < 1.0:
            print("  note: expert died in %s (%d/%d seeds), hit by: %s" % (r["name"], r["hits"], len(seeds), r["kinds"]))
    return rows


def random_rollout(name, seed, frames=FRAMES):
    env = DodgeEnv(pattern=name, seed=seed)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed + 12345)
    while not env.done:
        env.step(int(rng.integers(N_ACTIONS)))
    return env.frame / float(frames)


def test_random_baseline():
    section("random-policy baseline (context for the expert table)")
    means = {}
    for name in PATTERN_NAMES:
        means[name] = float(np.mean([random_rollout(name, s) for s in (0, 1, 2)]))
        print("  %-17s random survival %.3f" % (name, means[name]))
    overall = float(np.mean(list(means.values())))
    print("  overall random survival: %.4f" % overall)
    check(overall < 0.8, "random policy is clearly worse than the expert (%.3f)" % overall)
    return means


# --------------------------------------------------------------------------- expert
def test_expert():
    section("expert_action: action mapping, approaching-bullet behaviour, fallbacks, planner consistency")
    # ---- consistency of the action tables
    check(expert_mod.ACTION_KEYS == ACTION_KEYS, "expert.ACTION_KEYS == env.ACTION_KEYS")
    try:
        from game_harness.battle import _CANDIDATES
        check(tuple(tuple(k) for k in _CANDIDATES) == ACTION_KEYS, "ACTION_KEYS == battle._CANDIDATES (order)")
    except Exception as e:  # pragma: no cover
        check(False, "cannot import game_harness.battle: %r" % (e,))
    for i, keys in enumerate(ACTION_KEYS):
        check(keys_to_action(keys) == i, "keys_to_action(%r) == %d" % (keys, i))
        check(keys_to_action(list(reversed(keys))) == i, "keys_to_action ignores key order (%r)" % (keys,))
        check(action_to_keys(i) == keys, "action_to_keys(%d)" % i)
    check(keys_to_action([]) == 0 and keys_to_action(None) == 0 and keys_to_action(["up", "down"]) == 0 and
          keys_to_action(["jump"]) == 0, "empty/unknown keys fall back to 0 (stay)")
    check(expert_mod.planner_keys(None) == [], "planner_keys(None) -> []")
    # ---- state helpers
    center_bbox = [35.5, 36.0, 50.5, 51.0]
    # no bullets, centred -> stay (0)
    st = _mk_state(center_bbox, [])
    check(planner_keys(st) == [] and expert_action(st) == 0, "no bullets, centred -> stay (0)")
    # bullet approaching from the right (moving left) -> must not move right
    st = _mk_state(center_bbox, [(60.0, 36.0, 72.0, 48.0, -3.0, 0.0)])
    a = expert_action(st)
    keys = action_to_keys(a)
    check("right" not in keys, "bullet approaching from the right -> never 'right' (got %r)" % (keys,))
    check(a in (1, 3, 4, 5, 7), "approaching from the right -> escapes left/vertical (got %r)" % (keys,))
    print("  bullet from the right  -> action %d %r" % (a, keys))
    # bullet approaching from the left -> must not move left
    st = _mk_state(center_bbox, [(14.0, 36.0, 26.0, 48.0, 3.0, 0.0)])
    a = expert_action(st)
    keys = action_to_keys(a)
    check("left" not in keys, "bullet approaching from the left -> never 'left' (got %r)" % (keys,))
    check(a in (2, 3, 4, 6, 8), "approaching from the left -> escapes right/vertical (got %r)" % (keys,))
    print("  bullet from the left   -> action %d %r" % (a, keys))
    # bullet falling from above -> must not move up
    st = _mk_state(center_bbox, [(38.0, 14.0, 50.0, 26.0, 0.0, 3.0)])
    a = expert_action(st)
    check("up" not in action_to_keys(a), "bullet falling from above -> never 'up' (got %r)" % (action_to_keys(a),))
    # sandwich: two bullets in the same lane from both sides -> leaves the lane vertically
    st = _mk_state(center_bbox, [(60.0, 36.0, 72.0, 48.0, -3.0, 0.0), (14.0, 36.0, 26.0, 48.0, 3.0, 0.0)])
    a = expert_action(st)
    check(a in (3, 4), "sandwich -> leaves the lane vertically (got %r)" % (action_to_keys(a),))
    # bullet emerging from the right wall, soul hugging the right wall -> not right / not left-clipped
    st = _mk_state([71.0, 36.0, 86.0, 51.0], [(56.0, 36.0, 68.0, 48.0, 3.0, 0.0)])
    a = expert_action(st)
    check("right" not in action_to_keys(a), "wall-hugging soul does not move into the wall/attacker (got %r)" % (action_to_keys(a),))
    # ---- fallbacks when the planner cannot run
    check(expert_action({}) == 0, "empty state -> 0")
    check(expert_action({"soul": {"bbox": center_bbox, "speed": 4.0}, "walls": [], "bullets": []}) == 0,
          "no walls/box -> planner returns None -> 0 (stay)")
    check(expert_action({"soul": {"bbox": center_bbox, "speed": 4.0}, "walls": [[0, 0, 5, 5]], "bullets": []}) == 0,
          "degenerate box -> 0 (stay)")
    # numpy / tuple inputs are accepted
    st_np = {"soul": {"bbox": tuple(center_bbox), "speed": 4.0}, "walls": [np.array(BOX)], "bullets": [
        {"bbox": np.array([60.0, 36.0, 72.0, 48.0]), "hs": -3.0, "vs": 0.0}]}
    a_right = expert_action(_mk_state(center_bbox, [(60.0, 36.0, 72.0, 48.0, -3.0, 0.0)]))
    check(isinstance(expert_action(st_np), int) and expert_action(st_np) == a_right,
          "numpy/tuple state accepted and gives the same action as the list state")
    # ---- on real env states
    env = DodgeEnv(pattern="corner_spread", seed=0)
    env.reset(seed=0)
    actions = []
    while not env.done:
        a = expert_action(env.get_state())
        check_ok = isinstance(a, int) and 0 <= a < 9
        if not check_ok:
            check(False, "expert_action returned invalid action %r" % (a,))
        actions.append(a)
        env.step(a)
    check(len(actions) > 0 and all(0 <= x < 9 for x in actions), "expert_action on env.get_state() returns ints 0..8")
    keys = planner_keys(env.get_state())
    check(isinstance(keys, list) and (not keys or set(keys) <= {"left", "right", "up", "down"}),
          "planner_keys returns valid key names")
    # hysteresis argument is accepted and forwarded (prev_keys)
    env = DodgeEnv(pattern="bouncers", seed=1)
    env.reset(seed=1)
    prev = None
    ok = True
    for _ in range(60):
        a = expert_action(env.get_state(), prev_keys=prev)
        ok = ok and isinstance(a, int) and 0 <= a < 9
        prev = action_to_keys(a)
        env.step(a)
        if env.done:
            break
    check(ok, "expert_action(prev_keys=...) accepted")


# --------------------------------------------------------------------------- vector env
def test_vec_env():
    section("VecDodgeEnv: shapes, auto-reset, determinism")
    v = VecDodgeEnv(n_envs=4, seed=11, pattern="homing", max_frames=25)
    obs = v.reset(seed=11)
    check(obs.shape == (4, 6, 43, 43) and obs.dtype == np.float32, "vec obs shape (4, 6, 43, 43) float32")
    check(v.n_actions == 9 and v.action_names == list(ACTION_NAMES) and v.pattern_names == list(PATTERN_NAMES),
          "vec env exposes action/pattern names")
    v2 = VecDodgeEnv(n_envs=4, seed=11, pattern="homing", max_frames=25)
    obs2 = v2.reset(seed=11)
    check(np.array_equal(obs, obs2), "vec reset(seed) deterministic")
    rng = np.random.default_rng(5)
    saw_final = False
    shape_checked = False
    for step in range(30):
        acts = [int(x) for x in rng.integers(9, size=4)]
        o1, r1, d1, i1 = v.step(acts)
        o2, r2, d2, i2 = v2.step(acts)
        if not shape_checked:
            check(o1.shape == (4, 6, 43, 43) and r1.shape == (4,) and d1.shape == (4,) and d1.dtype == bool and len(i1) == 4,
                  "vec step output shapes")
            shape_checked = True
        check(np.array_equal(o1, o2) and np.array_equal(r1, r2) and np.array_equal(d1, d2), "vec step deterministic (step %d)" % step)
        if d1.any():
            saw_final = True
            for k in np.nonzero(d1)[0]:
                fin = i1[int(k)].get("final")
                check(isinstance(fin, dict) and bool(fin.get("timeout") or fin.get("hit")),
                      "auto-reset keeps terminal info in info['final']")
                check(o1[int(k)].shape == (6, 43, 43) and np.isfinite(o1[int(k)]).all(),
                      "post-auto-reset obs has the right shape")
    check(saw_final, "auto-reset path exercised (some env finished within 25 frames)")
    # forced timeout: 2 envs, max_frames 6, stay still (homing has a warm-up > 6 frames -> no hit)
    v3 = VecDodgeEnv(n_envs=2, seed=3, pattern="scythe", max_frames=6)
    o = v3.reset(seed=3)
    check(o.shape == (2, 6, 43, 43), "vec reset shape")
    finals = []
    for i in range(6):
        o, r, d, infos = v3.step([0, 0])
        finals = infos
    check(bool(d.all()), "both envs done on the 6th frame (timeout)")
    check(all(info["final"]["timeout"] and info["final"]["frame"] == 6 for info in finals), "terminal info: timeout at frame 6")
    check(all(env.pattern_name == "scythe" and env.frame == 0 for env in v3.envs), "envs auto-reset to a fresh scythe episode")
    check(all(float(env.episode_reward) == 0.0 for env in v3.envs), "auto-reset cleared the episode reward")
    check(o.shape == (2, 6, 43, 43) and np.isfinite(o).all(), "post-auto-reset obs valid")


# --------------------------------------------------------------------------- main
def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    bench = 3
    if "--bench" in argv:
        bench = int(argv[argv.index("--bench") + 1])
    bench = max(1, int(bench))
    seeds = list(range(bench))
    t0 = time.time()
    test_api_and_obs()
    test_actions_and_clamp()
    test_obs_raster()
    test_collision_reward_done()
    test_pattern_factory()
    test_expert()
    rows = test_env_bullet_invariants(seeds)
    test_random_baseline()
    test_vec_env()
    dt = time.time() - t0
    print("\n" + "=" * 72)
    print("%d checks, %d failed, %.1fs" % (_N_CHECKS, len(_FAILS), dt))
    if _FAILS:
        print("FAILED CHECKS:")
        for f in _FAILS:
            print("  - " + str(f))
        print("SOME TESTS FAILED")
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
