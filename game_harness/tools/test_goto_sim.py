"""Regression checks for the go_to diagnostics platform (goto_sim.py).

The fixture is a real bridge room snapshot (forest_area1, 1400x920, walk grid,
objects).  The simulation must reproduce the old failure (stuck in the y~603
corridor / timeouts) and prove the fix (feet-frame A* + run) reaches the door
within the 12 s timeout.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness.tools.goto_sim import GotoSim, load_state, obj_center  # noqa: E402

CHECKS = 0
FAILS = []


def check(cond, msg):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)


def main() -> int:
    st = load_state(os.path.join(HERE, "fixtures", "room_forest_area1_state.txt"))
    door_a = obj_center(st, "obj_doorA")
    starts = [(320, 162), (510, 602), (765, 602), (943, 602), (64, 162), (759, 550), (670, 550)]

    old = GotoSim(st, frame="xy", inflate=3, speed="walk", timeout_s=12.0)
    old_fail = 0
    old_stuck_corridor = 0
    for s in starts:
        r = old.run(s, door_a)
        if r["reason"] in ("timeout", "stuck", "no_path"):
            old_fail += 1
        if r["reason"] == "stuck" and r.get("stuck_at") and abs(r["stuck_at"][1] - 603) < 12:
            old_stuck_corridor += 1
    check(old_fail >= 4, "old nav fails on the real starts (%d/7)" % old_fail)
    check(old_stuck_corridor >= 1, "old nav reproduces the y~603 corridor stuck (%d)" % old_stuck_corridor)

    # the shipped fix: feet-frame A* (WalkMap.plan_feet) + run (x), 12 s timeout
    new = GotoSim(st, frame="feet", inflate=3, speed="run", timeout_s=12.0)
    for s in starts:
        r = new.run(s, door_a)
        check(r["reason"] == "arrived" and r["time_s"] < 12.0,
              "new nav reaches the door from %s (%s in %.1fs)" % (s, r["reason"], r["time_s"]))
        print("  new %-12s %s %.1fs final %s" % (s, r["reason"], r["time_s"], r["final"]))

    # timeout alone does not fix the stuck
    old30 = GotoSim(st, frame="xy", inflate=3, speed="walk", timeout_s=30.0)
    r = old30.run((510, 602), door_a)
    check(r["reason"] != "arrived", "timeout alone does not fix the stuck (%s)" % r["reason"])

    print()
    if FAILS:
        print("FAILED %d / %d checks" % (len(FAILS), CHECKS))
        return 1
    print("ALL PASSED (%d checks)" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
