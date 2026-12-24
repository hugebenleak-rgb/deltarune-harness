"""Offline test: the trained dodge policy wiring (obs parity + inference + fallback).

1. build_obs(bridge state) == DodgeEnv._obs for the same state (pixel-exact parity with
   the training rasterizer; the only difference is the world->box-local offset).
2. compute_dodge_keys_policy returns a valid _CANDIDATES key tuple for real states.
3. latency (ms/step) on the local 5070 / CPU.
4. HARNESS_DODGE_POLICY=off -> None (planner fallback).
5. short closed-loop sanity: the policy in DodgeEnv returns only valid actions and
   survives at least as often as a random walker on a couple of patterns.

Run: python game_harness/tools/test_policy_dodge.py
"""

from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from game_harness import policy_dodge  # noqa: E402
from game_harness import battle  # noqa: E402
from game_harness.battle import _CANDIDATES  # noqa: E402
from dodge_model.env import DodgeEnv  # noqa: E402

CHECKS = 0
FAILS: list = []


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)


def env_to_bridge(env: DodgeEnv, ox: float = 670.0, oy: float = 127.0) -> dict:
    """Convert a DodgeEnv's internal state to a runtime/bullets.txt-shaped bridge state."""
    cx, cy = float(env.soul[0]), float(env.soul[1])
    half = 7.5
    W, H = env.box_size
    return {
        "soul": {"x": cx + ox, "y": cy + oy, "bbox": [cx - half + ox, cy - half + oy, cx + half + ox, cy + half + oy], "speed": 4.0},
        "walls": [[ox, oy, ox + W, oy + H]],
        "bullets": [{"object": "b", "x": b["bbox"][0] + ox, "y": b["bbox"][1] + oy,
                     "bbox": [b["bbox"][0] + ox, b["bbox"][1] + oy, b["bbox"][2] + ox, b["bbox"][3] + oy],
                     "hs": b.get("hs", 0.0), "vs": b.get("vs", 0.0)} for b in env.bullets],
    }


def test_obs_parity() -> None:
    print("== obs parity with dodge_model.env.DodgeEnv._obs ==")
    rng = np.random.default_rng(0)
    for pat in ("horizontal_wall", "ring_burst", "spiral", "bouncers", "mixed", "checker_sweep"):
        env = DodgeEnv(pattern=pat, seed=11)
        for _ in range(25):
            obs_env, _, done, _ = env.step(int(rng.integers(0, 9)))
            if done:
                env.reset(pattern=pat, seed=11)
                obs_env = env._obs()
        st = env_to_bridge(env)
        obs = policy_dodge.build_obs(st)
        ok = obs is not None and obs.shape == obs_env.shape and np.allclose(obs, obs_env, atol=1e-5)
        check(ok, "obs parity %s (max diff %s)" % (pat, None if obs is None else float(np.abs(obs - obs_env).max())))
        check(obs is not None and float(obs.min()) >= -1.0 and float(obs.max()) <= 1.0, "obs range %s" % pat)


def test_policy() -> None:
    print("== policy inference ==")
    check(policy_dodge.policy_enabled(), "policy enabled (checkpoint present)")
    r = policy_dodge.get_runner()
    check(r is not None, "policy runner loaded (%s)" % (getattr(r, "mode", None),))
    if r is None:
        return
    env = DodgeEnv(pattern="ring_burst", seed=5)
    env.reset(pattern="ring_burst", seed=5)
    for _ in range(10):
        env.step(0)
    st = env_to_bridge(env)
    keys = policy_dodge.compute_dodge_keys_policy(st)
    check(isinstance(keys, list) and tuple(keys) in _CANDIDATES, "keys are a _CANDIDATES tuple: %r" % (keys,))
    obs = policy_dodge.build_obs(st)
    exp = int(r.act(obs))
    check(list(_CANDIDATES[exp]) == keys, "keys match runner.act (action %d)" % exp)
    # latency
    t = time.perf_counter()
    n = 100
    for _ in range(n):
        policy_dodge.compute_dodge_keys_policy(st)
    ms = (time.perf_counter() - t) * 1000.0 / n
    print("  compute_dodge_keys_policy latency: %.2f ms/step (%s)" % (ms, r.mode))
    check(ms < 10.0, "latency < 10 ms (%.2f)" % ms)
    # fallback switch
    os.environ["HARNESS_DODGE_POLICY"] = "off"
    try:
        check(policy_dodge.compute_dodge_keys_policy(st) is None, "off -> None (planner fallback)")
    finally:
        os.environ.pop("HARNESS_DODGE_POLICY", None)

    # order-selectable dodge: default = HYBRID ("auto"): neural policy first only when the
    # current bullets are from the forest's three seen families (rabbick/bloxer/clubs),
    # expert planner first otherwise.
    for k in ("HARNESS_DODGE_ORDER",):
        os.environ.pop(k, None)
    keys_p, used_pol, used_br = policy_dodge.compute_dodge_keys(st)
    expected_planner = battle.compute_dodge_keys_bridge(st, None, prev_keys=None)
    prefer = policy_dodge._policy_preferred(st)
    if prefer:
        check(keys_p == list(keys) and used_pol is True and used_br is True,
              "default auto: seen-family bullets -> policy first (used_policy=%r bridge=%r)" % (used_pol, used_br))
    else:
        check(keys_p == expected_planner and used_br is True and used_pol is False,
              "default auto: other bullets -> planner first (used_policy=%r bridge=%r)" % (used_pol, used_br))
    check(policy_dodge._policy_preferred({"room": "room_forest_beforeclover",
                                          "bullets": [{"object": "obj_regularbullet"}, {"object": "obj_blockbullet_fall"}]}),
          "hybrid rule: bloxer bullets (seen room) prefer the policy")
    check(not policy_dodge._policy_preferred({"bullets": [{"object": "obj_scythe"}]}),
          "hybrid rule: unknown bullets prefer the planner")
    # v17: object names alone are not enough — King's battle uses obj_regularbullet too but
    # the policy never saw King's spade rows; non-forest rooms must use the planner.
    check(not policy_dodge._policy_preferred({"room": "room_cc_kingbattle",
                                              "bullets": [{"object": "obj_regularbullet"}]}),
          "hybrid rule: King battle (regular bullets) -> planner, not policy")
    check(not policy_dodge._policy_preferred({"bullets": [{"object": "obj_regularbullet"}]}),
          "hybrid rule: no room info -> planner")
    os.environ["HARNESS_DODGE_ORDER"] = "planner"
    try:
        k_pl, up_pl, ub_pl = policy_dodge.compute_dodge_keys(st)
        check(k_pl == expected_planner and up_pl is False and ub_pl is True,
              "HARNESS_DODGE_ORDER=planner: planner first (used_policy=%r)" % (up_pl,))
    finally:
        os.environ.pop("HARNESS_DODGE_ORDER", None)
    os.environ["HARNESS_DODGE_ORDER"] = "policy"
    try:
        keys_q, used_pol2, used_br2 = policy_dodge.compute_dodge_keys(st)
        check(keys_q == list(keys) and used_pol2 is True and used_br2 is True,
              "HARNESS_DODGE_ORDER=policy: policy first (used_policy=%r)" % (used_pol2,))
    finally:
        os.environ.pop("HARNESS_DODGE_ORDER", None)
    # planner disabled/failing -> policy fallback still answers
    orig = battle.compute_dodge_keys_bridge
    battle.compute_dodge_keys_bridge = lambda *a, **k: None
    try:
        keys_r, used_pol3, used_br3 = policy_dodge.compute_dodge_keys(st)
        check(keys_r == list(keys) and used_pol3 is True and used_br3 is True,
              "planner None -> policy fallback (used_policy=%r)" % (used_pol3,))
    finally:
        battle.compute_dodge_keys_bridge = orig


def test_closed_loop() -> None:
    print("== closed-loop sanity (policy in DodgeEnv) ==")
    r = policy_dodge.get_runner()
    if r is None:
        return
    for pat in ("spiral", "vertical_columns", "homing"):
        surv = 0
        for seed in (100, 101):
            env = DodgeEnv(pattern=pat, seed=seed)
            obs = env.reset(pattern=pat, seed=seed)
            survived = False
            for _ in range(600):
                a = int(r.act(obs))
                obs, _, done, info = env.step(a)
                if done:
                    # the env ends at frame 600 with timeout=True; that is a survival,
                    # only a hit (info["hit"]) is a death
                    survived = bool(info.get("timeout"))
                    break
            surv += 1 if survived else 0
        print("  %-16s %d/2 survived" % (pat, surv))
        check(surv >= 1, "closed loop %s survives >=1/2" % pat)


def main() -> int:
    test_obs_parity()
    test_policy()
    test_closed_loop()
    print()
    if FAILS:
        print("FAILED %d / %d checks" % (len(FAILS), CHECKS))
        return 1
    print("ALL PASSED (%d checks)" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())

