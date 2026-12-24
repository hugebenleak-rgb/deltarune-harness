"""test_graze.py -- tests for the graze (擦弹 / TP) mechanics of DodgeEnv.

GML reference (exported_data/chapter1/code/CodeEntries):
  * gml_Object_obj_heart_Create_0.gml:8        grazebox created on the heart centre
  * gml_Object_obj_grazebox_Create_0.gml:1-5   follows the heart (+10,+10 = its centre)
  * gml_Object_obj_grazebox_Step_2.gml:1-5     follows the heart every frame
  * gml_Object_obj_grazebox_Collision_obj_collidebullet.gml:3-40
        global.inv < 0:
          grazed == 0 -> grazed = 1; scr_tensionheal(grazepoints)
          grazed == 1 -> scr_tensionheal(grazepoints / 20)
  * gml_GlobalScript_scr_tensionheal.gml:1-8   global.tension += arg0 (capped at maxtension)
  * spr_grazemask = 50x50 heart mask on obj_grazebox (ch1db/sprite_evidence.tsv);
    exported_sprites/ch1_all/frames/spr_grazemask/frame00.png = 50x50, 81% filled.
  * grazepoints live on the bullet: obj_regularbullet_Create_0.gml:1-3 (=5),
    obj_bigscythe_Create_0.gml:6-8 (=10), obj_jigsawbullet_Create_0.gml:2-4 (=0),
    scr_bullet_inherit.gml:5-12 (controller value copied on spawn), ...

Run:  python dodge_model/test_graze.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from dodge_model.env import (  # noqa: E402
    DodgeEnv, DEFAULT_GRAZEPOINTS, GRAZE_BANDS, GRAZE_HALF, GRAZE_ROW_SPANS, GRAZE_SIZE,
    HIT_PENALTY, SURVIVE_REWARD, rect_graze_overlap,
)
from dodge_model.patterns import Homing, Pattern, RingBurst, Scythe  # noqa: E402

CHECKS = {"n": 0, "failed": []}


def check(ok: bool, msg: str) -> None:
    CHECKS["n"] += 1
    if not ok:
        CHECKS["failed"].append(msg)
        print("  FAIL:", msg)


def approx(a, b, tol=1e-6):
    return abs(float(a) - float(b)) <= tol


class FixedPattern(Pattern):
    """Spawns a fixed list of descriptors once at ``first`` (then nothing)."""

    name = "fixed"

    def __init__(self, rng=None, box_size=(86.0, 87.0), descs=None, first=1):
        self._descs = list(descs or [])
        self._first = int(first)
        self._spawned = False
        super().__init__(rng if rng is not None else np.random.default_rng(0), box_size)

    def configure(self):
        pass

    def spawn(self, state, frame):
        if not self._spawned and frame >= self._first:
            self._spawned = True
            s = state["soul"]
            cx, cy = float(s["cx"]), float(s["cy"])
            out = []
            for d in self._descs:
                e = dict(d)
                dx, dy = e.pop("_dx", 12.0), e.pop("_dy", 0.0)
                w = e.pop("_w", 6.0)
                h = e.pop("_h", 6.0)
                e.setdefault("bbox", [cx + dx - w / 2, cy + dy - h / 2, cx + dx + w / 2, cy + dy + h / 2])
                e.setdefault("hs", 0.0)
                e.setdefault("vs", 0.0)
                e.setdefault("kind", "test")
                out.append(e)
            return out
        return []


def make_env(descs=None, first=1, max_frames=30, graze_reward=0.0, **kw):
    pat = FixedPattern(descs=descs or [], first=first)
    env = DodgeEnv(pattern=pat, seed=0, max_frames=max_frames, graze_reward=graze_reward, **kw)
    env.reset(seed=0, pattern=pat)
    return env


def run_steps(env, n=1, action=0):
    out = []
    for _ in range(n):
        obs, r, d, info = env.step(action)
        out.append((r, d, info))
        if d:
            break
    return out


def test_geometry():
    print("== graze mask geometry (spr_grazemask 50x50 heart, centred on the soul) ==")
    check(GRAZE_SIZE == 50.0 and GRAZE_HALF == 25.0, "graze box is 50x50 px (GRAZE_HALF=25)")
    check(len(GRAZE_ROW_SPANS) == 50 and all(len(s) == 2 for s in GRAZE_ROW_SPANS), "50 row spans")
    filled = sum(x1 - x0 + 1 for x0, x1 in GRAZE_ROW_SPANS) / (50.0 * 50.0)
    check(0.78 < filled < 0.84, "heart mask fills ~81%% of the square (%.3f)" % filled)
    check(len(GRAZE_BANDS) < 50, "equal rows merged into %d bands" % len(GRAZE_BANDS))
    check(rect_graze_overlap(0.0, 0.0, [20.0, -3.0, 26.0, 3.0]), "bullet at +20..26 px grazes")
    check(rect_graze_overlap(0.0, 0.0, [-26.0, -3.0, -20.0, 3.0]), "bullet at -26..-20 px grazes")
    check(rect_graze_overlap(0.0, 0.0, [-3.0, -26.0, 3.0, -20.0]), "bullet above (y=-26..-20) grazes")
    check(not rect_graze_overlap(0.0, 0.0, [26.0, -3.0, 30.0, 3.0]), "bullet at +26..30 px is outside")
    check(not rect_graze_overlap(0.0, 0.0, [-3.0, 26.0, 3.0, 30.0]), "bullet below (y=26..30) is outside")
    check(not rect_graze_overlap(0.0, 0.0, [25.0, -3.0, 31.0, 3.0]), "touching the 50x50 edge is not an overlap")
    # the corners of the 50x50 square are empty in the heart mask
    check(not rect_graze_overlap(0.0, 0.0, [20.0, 20.0, 24.0, 24.0]), "bottom-right square corner is empty (heart shape)")
    check(not rect_graze_overlap(0.0, 0.0, [-24.0, -25.0, -20.0, -24.0]), "top-left square corner is empty (heart shape)")
    check(not rect_graze_overlap(0.0, 0.0, [20.0, -25.0, 24.0, -24.0]), "top-right square corner is empty (heart shape)")
    check(rect_graze_overlap(0.0, 0.0, [0.0, 20.0, 6.0, 24.0]), "bottom centre (heart tip) grazes")
    # soul-bbox (15x15) touching a bullet is safe for damage, but the same gap is deep inside graze
    check(rect_graze_overlap(0.0, 0.0, [8.0, -3.0, 16.0, 3.0]), "bullet 0.5 px from the soul bbox grazes")


def test_first_and_continuing():
    print("== first contact = grazepoints, later overlapping frames = grazepoints/20 ==")
    env = make_env([{"_dx": 14.0}], max_frames=30, graze_reward=0.1)
    res = run_steps(env, 4)
    rs = [r for r, _, _ in res]
    check(approx(rs[0], SURVIVE_REWARD + 0.1 * 5.0), "frame 1 reward = 1 + 0.1*5 (got %.4f)" % rs[0])
    check(approx(rs[1], SURVIVE_REWARD + 0.1 * 0.25), "frame 2 reward = 1 + 0.1*0.25 (got %.4f)" % rs[1])
    check(approx(env.graze_tp, 5.0 + 3 * 0.25), "4 overlapping frames -> TP 5.75 (got %.4f)" % env.graze_tp)
    check(env.graze_events == 1 and env.graze_contacts == 4 and env.graze_frames == 4,
          "events=1 contacts=4 frames=4 (got %d/%d/%d)" % (env.graze_events, env.graze_contacts, env.graze_frames))
    check(res[-1][2]["graze_tp"] == 0.25, "info['graze_tp'] of a continuing frame = 0.25")
    # default weight 0 keeps the legacy +1 reward while still accumulating TP
    env = make_env([{"_dx": 14.0}], max_frames=30)
    r, d, info = run_steps(env, 1)[0]
    check(r == SURVIVE_REWARD and env.graze_tp == 5.0, "graze_reward=0: reward stays +1, TP still 5")
    # a bullet with grazepoints=9 (Rabbick carrot) pays 9 then 9/20 = 0.45
    env = make_env([{"_dx": 14.0, "grazepoints": 9.0}], max_frames=30)
    run_steps(env, 3)
    check(approx(env.graze_tp, 9.0 + 2 * 0.45), "grazepoints=9 -> 9 + 2*0.45 (got %.4f)" % env.graze_tp)


def test_default_grazepoints():
    print("== defaults: grazepoints=5 (obj_regularbullet), per-bullet independence ==")
    env = make_env([{"_dx": 14.0}, {"_dx": -14.0}], max_frames=30)
    run_steps(env, 1)
    check(env.graze_tp == 2 * DEFAULT_GRAZEPOINTS == 10.0, "two bullets first-graze in one frame -> TP 10")
    check(env.graze_events == 2 and env.graze_contacts == 2 and env.graze_frames == 1,
          "two contacts, one graze frame (got %d/%d/%d)" % (env.graze_events, env.graze_contacts, env.graze_frames))
    env = make_env([{"_dx": 14.0}, {"_dx": 20.0}], max_frames=30)
    run_steps(env, 1)
    check(env.graze_events == 2 and env.graze_tp == 10.0, "each bullet has its own grazed flag")
    # no contact -> no TP, no graze frame
    env = make_env([{"_dx": 40.0}], max_frames=10)
    run_steps(env, 5)
    check(env.graze_tp == 0.0 and env.graze_events == 0 and env.graze_contacts == 0 and env.graze_frames == 0,
          "bullet outside the mask never grazes")


def test_zero_and_single():
    print("== grazepoints=0 (jigsaw) counts contacts only; graze_after=0 (blockbullet_fall) ==")
    env = make_env([{"_dx": 14.0, "grazepoints": 0.0, "kind": "jigsaw"}], max_frames=30)
    run_steps(env, 3)
    check(env.graze_tp == 0.0 and env.graze_events == 1 and env.graze_contacts == 3 and env.graze_frames == 3,
          "grazepoints=0: TP 0 but events=1 contacts=3 frames=3 (got %.2f/%d/%d/%d)"
          % (env.graze_tp, env.graze_events, env.graze_contacts, env.graze_frames))
    # obj_blockbullet_fall_Step_0.gml:47-51: once grazed, grazepoints/timepoints are set to 0
    env = make_env([{"_dx": 14.0, "grazepoints": 5.0, "graze_after": 0.0, "kind": "block"}], max_frames=30)
    run_steps(env, 4)
    check(approx(env.graze_tp, 5.0) and env.graze_events == 1, "graze_after=0: only the first graze pays (got %.2f)" % env.graze_tp)
    check(env.graze_frames == 4 and env.graze_contacts == 4, "contacts/frames still counted after graze_after=0")


def test_reset_and_delay():
    print("== graze_reset (spinheart 15 / bigscythe 3) and delay bullets ==")
    env = make_env([{"_dx": 14.0, "grazepoints": 5.0, "graze_reset": 3}], max_frames=30)
    run_steps(env, 4)
    # f1: 5 (grazed), f2: timer1 -> 0.25, f3: timer2 -> 0.25, f4: timer3 -> reset -> 5
    check(approx(env.graze_tp, 10.5), "graze_reset=3: 5 + 0.25 + 0.25 + 5 = 10.5 (got %.4f)" % env.graze_tp)
    check(env.graze_events == 2, "graze_reset=3: two first-graze events in 4 frames (got %d)" % env.graze_events)
    # a bullet spawned with unsafe_spawn + delay overlapping the soul must not hurt/graze while delayed
    env = make_env([{"_dx": 0.0, "unsafe_spawn": True, "delay": 4, "grazepoints": 5.0}], max_frames=20)
    runs = run_steps(env, 2)
    check(not any(d for _, d, _ in runs) and env.graze_tp == 0.0,
          "delay=4: no hit and no graze during the first 2 frames (tp %.2f)" % env.graze_tp)
    # hits on the very frame the delay expires (delay 2 -> frame 3 is active)
    env = make_env([{"_dx": 0.0, "unsafe_spawn": True, "delay": 2, "grazepoints": 5.0}], max_frames=20)
    runs = run_steps(env, 5)
    last = runs[-1]
    check(last[1] is True and last[2]["hit"] is True, "delay=2 + overlapping soul: hit when the delay expires")
    check(env.graze_tp == 0.0 and last[2]["graze_tp"] == 0.0, "a hit frame gets no graze credit")


def test_hit_and_summary():
    print("== hit frame gets no graze credit; terminal info['graze'] summary; reset clears ==")
    # bullet overlapping the soul (damage) -> hit on frame 1
    env = make_env([{"_dx": 0.0, "unsafe_spawn": True}], max_frames=10)
    r, d, info = run_steps(env, 1)[0]
    check(d and info["hit"] and r == HIT_PENALTY and info["graze_tp"] == 0.0 and env.graze_tp == 0.0,
          "hit is terminal, reward -10, no graze on the hit frame")
    check("graze" in info and info["graze"]["tp"] == 0.0, "terminal hit info carries a graze summary")
    # survive to timeout with a steady graze (bullet at +12 stays inside the mask)
    env = make_env([{"_dx": 14.0, "grazepoints": 5.0}], max_frames=10)
    res = run_steps(env, 20)
    last = res[-1]
    g = last[2]["graze"]
    check(last[1] and last[2]["timeout"] is True, "episode ends by timeout at max_frames")
    check(g["tp"] > 0 and g["frames"] > 0 and g["events"] == 1 and g["frames_alive"] == 10,
          "summary: tp>0 frames>0 events=1 frames_alive=10")
    check(approx(g["rate"], g["frames"] / 10.0) and approx(g["tp_per_frame"], g["tp"] / 10.0),
          "summary rate/tp_per_frame are per alive frame")
    check(approx(g["tp"], env.graze_tp) and g["contacts"] == env.graze_contacts, "summary matches env totals")
    env.reset(seed=1, pattern="ring_burst")
    check(env.graze_tp == 0.0 and env.graze_events == 0 and env.graze_contacts == 0 and env.graze_frames == 0,
          "reset() clears the graze totals")


def test_pattern_metadata():
    print("== pattern descriptors carry the GML grazepoints ==")
    box = (86.0, 87.0)
    # Homing / jigsaw: obj_jigsawbullet_Create_0.gml:2 grazepoints=0
    p = Homing(np.random.default_rng(1), box)
    b = p.spawn({"box": (0, 0, 86, 87), "W": 86, "H": 87, "frame": 1,
                 "soul": {"cx": 43.0, "cy": 43.5, "bbox": [35.5, 36.0, 50.5, 51.0], "half": 7.5, "speed": 4.0},
                 "bullets": []}, 999)
    check(len(b) >= 1 and all(d.get("grazepoints") == 0.0 for d in b), "homing/jigsaw bullet has grazepoints=0")
    # Scythe / bigscythe: obj_bigscythe_Create_0.gml:7 grazepoints=10, Step_0.gml:30-34 reset every 3f
    p = Scythe(np.random.default_rng(1), box)
    b = None
    for f in range(1, 300):
        out = p.spawn({"box": (0, 0, 86, 87), "W": 86, "H": 87, "frame": f,
                       "soul": {"cx": 43.0, "cy": 43.5, "bbox": [35.5, 36.0, 50.5, 51.0], "half": 7.5, "speed": 4.0},
                       "bullets": []}, f)
        if out:
            b = out[0]
            break
    check(b is not None and b.get("grazepoints") == 10.0 and b.get("graze_reset") == 3,
          "scythe bullet has grazepoints=10 and graze_reset=3")
    # a regular ring bullet: env defaults to 5 (obj_regularbullet)
    p = RingBurst(np.random.default_rng(3), box)
    b = None
    for f in range(1, 300):
        out = p.spawn({"box": (0, 0, 86, 87), "W": 86, "H": 87, "frame": f,
                       "soul": {"cx": 43.0, "cy": 43.5, "bbox": [35.5, 36.0, 50.5, 51.0], "half": 7.5, "speed": 4.0},
                       "bullets": []}, f)
        if out:
            b = out[0]
            break
    check(b is not None and "grazepoints" not in b, "ring_burst bullets use the env default (5)")
    env = DodgeEnv(pattern="ring_burst", seed=3, max_frames=5)
    env.reset(seed=3, pattern="ring_burst")
    env._spawn_bullets([{"bbox": [10, 10, 20, 20], "hs": 0, "vs": 0, "kind": "x"}], [35, 35, 50, 50])
    check(env.bullets[0]["grazepoints"] == 5.0 and env.bullets[0]["graze_after"] == 0.25,
          "env applies defaults grazepoints=5, graze_after=0.25")


def test_new_patterns_graze_in_env():
    print("== end-to-end: graze metrics on several real patterns ==")
    for name in ("ring_burst", "bloxer", "hathy", "clubs", "scythe"):
        env = DodgeEnv(pattern=name, seed=5, max_frames=300, graze_reward=0.05)
        obs = env.reset(seed=5, pattern=name)
        from dodge_model.expert import expert_action
        while True:
            obs, r, d, info = env.step(expert_action(env.get_state()))
            if d:
                break
        g = info.get("graze") if info.get("hit") else (info.get("graze") or env._graze_summary())
        check(isinstance(g, dict) and g["frames_alive"] > 0 and g["tp"] >= 0.0 and g["tp_per_frame"] >= 0.0,
              "%s: episode yields a graze summary (tp=%.1f events=%d rate=%.3f)" % (name, g["tp"], g["events"], g["rate"]))
        check(abs(info["episode_reward"] - (env.episode_reward)) < 1e-9, "%s: episode_reward consistent" % name)


def main():
    test_geometry()
    test_first_and_continuing()
    test_default_grazepoints()
    test_zero_and_single()
    test_reset_and_delay()
    test_hit_and_summary()
    test_pattern_metadata()
    test_new_patterns_graze_in_env()
    print()
    print("=" * 72)
    if CHECKS["failed"]:
        print("%d checks, %d failed" % (CHECKS["n"], len(CHECKS["failed"])))
        for f in CHECKS["failed"]:
            print("  -", f)
        print("SOME TESTS FAILED")
        return 1
    print("%d checks, 0 failed" % CHECKS["n"])
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
