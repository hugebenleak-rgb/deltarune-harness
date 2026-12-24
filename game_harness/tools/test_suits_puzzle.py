"""Offline test: jail suit puzzle CV reader (game_harness/puzzle_suits.py)."""
from __future__ import annotations
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from PIL import Image
from game_harness.puzzle_suits import read_suits_puzzle

CHECKS = 0; FAILS = []
def check(cond, msg):
    global CHECKS; CHECKS += 1
    if not cond:
        FAILS.append(msg); print("  FAIL:", msg)

def main():
    p = os.path.join(ROOT, "game_harness", "runs", "_restart", "cc_jail.png")
    if os.path.exists(p):
        r = read_suits_puzzle(Image.open(p))
        check(r is not None, "jail frame -> detected")
        if r:
            check(r.get("name") == "suits", "name suits")
            check(r.get("clue") == ["♣", "♥", "♠"], "clue == ['♣','♥','♠'] (sol=[3,4,1]): %r" % (r.get("clue"),))
            check(r.get("slots") == ["", "", ""], "slots blank on the fresh frame: %r" % (r.get("slots"),))
            check(r.get("cursor") == "up", "cursor up (heart on 切换): %r" % (r.get("cursor"),))
            check(r.get("options", {}).get("left") == "加黑桃" and r.get("options", {}).get("right") == "加方块"
                  and r.get("options", {}).get("up") == "切换", "option map")
            check(r.get("solved") is False, "not solved yet")
    for name in ("maze_now2.png", "relax_now.png", "tm_body.png"):
        q = os.path.join(ROOT, "game_harness", "runs", "_restart", name)
        if os.path.exists(q):
            check(read_suits_puzzle(Image.open(q)) is None, "no false positive on %s" % name)
    print()
    if FAILS:
        print("FAILED %d / %d checks" % (len(FAILS), CHECKS)); return 1
    print("ALL PASSED (%d checks)" % CHECKS); return 0

if __name__ == "__main__":
    sys.exit(main())
