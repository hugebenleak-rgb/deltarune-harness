"""Offline test platform for the bullet bridge (exact battle data -> dodge planner).

Nothing touches the live game: the parser is tested on a temp file, and the bridge
planner (`compute_dodge_keys_bridge`) is driven through a tiny deterministic 2D
simulation (30 Hz, game px & px/frame) plus property checks.

Run:
    python game_harness/tools/test_bullet_bridge.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness import bridge as _bridge  # noqa: E402
from game_harness.battle import (  # noqa: E402
    _CANDIDATES,
    compute_dodge_keys_bridge,
    inner_box_from_walls,
)

CHECKS = 0
FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)


# ---------------------------------------------------------------- parser tests
def test_parser() -> None:
    print("== parser ==")
    txt = "\n".join([
        "room=room_field_checkersboss",
        "soul=300,150,300,150,320,170,4",
        "wall=0,0,10,480",
        "wall=630,0,640,480",
        "wall=0,0,640,10",
        "wall=0,470,640,480",
        "bl=obj_regularbullet,400,200,390,190,410,210,-3,0.5",
        "bl=obj_jigsawbullet,100,100,90,90,110,110,0,0",
        "end",
    ]) + "\n"
    fd, path = tempfile.mkstemp(suffix=".txt")
    os.close(fd)
    try:
        open(path, "w", encoding="utf-8").write(txt)
        st = _bridge.read_bullets(path)
        check(st is not None, "parser: reads a complete file")
        check(st["room"] == "room_field_checkersboss", "parser: room")
        check(st["soul"]["speed"] == 4.0 and st["soul"]["bbox"] == [300.0, 150.0, 320.0, 170.0], "parser: soul bbox/speed")
        check(len(st["walls"]) == 4, "parser: 4 walls")
        check(len(st["bullets"]) == 2, "parser: 2 bullets")
        b0 = st["bullets"][0]
        check(b0["object"] == "obj_regularbullet" and b0["bbox"] == [390.0, 190.0, 410.0, 210.0], "parser: bullet bbox")
        check(b0["hs"] == -3.0 and b0["vs"] == 0.5, "parser: bullet velocity")

        # half-written -> None
        open(path, "w", encoding="utf-8").write("\n".join(txt.splitlines()[:-1]) + "\n")
        check(_bridge.read_bullets(path) is None, "parser: half-written (no end) -> None")
        # stale -> None
        open(path, "w", encoding="utf-8").write(txt)
        old = time.time() - 30
        os.utime(path, (old, old))
        check(_bridge.read_bullets(path, max_age_s=0.4) is None, "parser: stale -> None")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def test_walls() -> None:
    print("== walls -> inner box ==")
    walls = [(0, 100, 10, 240), (630, 100, 640, 240), (0, 50, 640, 60), (0, 300, 640, 310)]
    inner = inner_box_from_walls(walls)
    check(inner == (10.0, 60.0, 630.0, 300.0), "walls: inner box inferred: %r" % (inner,))
    check(inner_box_from_walls([]) is None, "walls: empty -> None")
    check(inner_box_from_walls([(0, 0, 5, 5)]) is None, "walls: degenerate -> None")
    # the game's obj_battlesolid is a single rect = the playable box (room coords)
    check(inner_box_from_walls([(670.0, 127.0, 756.0, 214.0)]) == (670.0, 127.0, 756.0, 214.0),
          "walls: single battlesolid rect is the box")
    # no box at all -> planner cannot plan (None) so the daemon falls back to CV
    st0 = _state((704, 162, 721, 177), [], walls=[])
    check(compute_dodge_keys_bridge(st0, None) is None, "no box -> None (CV fallback)")
    # real captured shape: soul bbox + single wall; planner works in room coordinates
    st1 = _state((706, 162, 721, 177), [], walls=[[670.0, 127.0, 756.0, 214.0]])
    k = compute_dodge_keys_bridge(st1, None)
    check(k is not None, "single-wall state plans (%r)" % (k,))


def _state(soul_bbox, bullets, walls=None):
    x0, y0, x1, y1 = soul_bbox
    return {
        "soul": {"x": x0, "y": y0, "bbox": list(soul_bbox), "speed": 4.0},
        "walls": walls or [],
        "bullets": [{"object": "obj_testbullet", "x": b[0], "y": b[1], "bbox": list(b[:4]), "hs": b[4], "vs": b[5]}
                    for b in bullets],
    }


def simulate(bullets, soul_xy=(90.0, 90.0), box=(0.0, 0.0, 200.0, 200.0), frames=150, soul_speed=4.0):
    """Tiny deterministic sim: the planner is asked every frame (as the daemon does).

    bullets: list of [x, y, w, h, hs, vs].  Returns (collision_steps, min_clearance, keys_seen).
    """
    bx0, by0, bx1, by1 = box
    cur = [[float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5])] for b in bullets]
    sx, sy = soul_xy
    size = 20.0
    min_clear = 1e9
    hits = 0
    keys_seen = set()
    for _ in range(frames):
        st = {"soul": {"x": sx, "y": sy, "bbox": [sx, sy, sx + size, sy + size], "speed": soul_speed}, "walls": [],
              "bullets": [{"object": "b", "x": b[0], "y": b[1],
                           "bbox": [b[0], b[1], b[0] + b[2], b[1] + b[3]], "hs": b[4], "vs": b[5]} for b in cur]}
        keys = compute_dodge_keys_bridge(st, box)
        keys_seen.add(tuple(keys))
        dx = (1 if "right" in keys else 0) - (1 if "left" in keys else 0)
        dy = (1 if "down" in keys else 0) - (1 if "up" in keys else 0)
        if dx and dy:
            k = 0.7071
        else:
            k = 1.0
        sx = min(max(sx + dx * k * soul_speed, bx0 + 4), bx1 - size - 4)
        sy = min(max(sy + dy * k * soul_speed, by0 + 4), by1 - size - 4)
        for b in cur:
            b[0] += b[4]
            b[1] += b[5]
        for b in cur:
            ax0, ay0, ax1, ay1 = b[0], b[1], b[0] + b[2], b[1] + b[3]
            gx = max(ax0 - (sx + size), sx - ax1, 0.0)
            gy = max(ay0 - (sy + size), sy - ay1, 0.0)
            d = math.hypot(gx, gy)
            min_clear = min(min_clear, d)
            if d <= 0.0:
                hits += 1
    return hits, min_clear, keys_seen


def test_planner() -> None:
    print("== planner properties ==")
    box = (0.0, 0.0, 200.0, 200.0)

    # 1. bullet coming straight from the right (moving left) -> never move right / stay
    st = _state((90, 90, 110, 110), [(150, 90, 150 + 20, 90 + 20, -3, 0)])
    keys = compute_dodge_keys_bridge(st, box)
    check("right" not in keys, "right-approach: does not move right (%r)" % (keys,))
    check(bool(keys), "right-approach: moves (%r)" % (keys,))

    # 2. bullet from the left -> not left
    st = _state((90, 90, 110, 110), [(30, 90, 50, 110, 3, 0)])
    keys = compute_dodge_keys_bridge(st, box)
    check("left" not in keys, "left-approach: does not move left (%r)" % (keys,))

    # 3. two bullets, same lane, both sides -> must leave the lane (up or down)
    st = _state((90, 90, 110, 110), [(140, 90, 160, 110, -3, 0), (40, 90, 60, 110, 3, 0)])
    keys = compute_dodge_keys_bridge(st, box)
    check(("up" in keys) or ("down" in keys), "sandwich: leaves the lane vertically (%r)" % (keys,))

    # 4. static hazard right next to the soul -> moves away
    st = _state((90, 90, 110, 110), [(112, 90, 132, 110, 0, 0)])
    keys = compute_dodge_keys_bridge(st, box)
    check("right" not in keys, "static hazard: moves away (%r)" % (keys,))

    # 5. wall clipping: soul hugging the left wall, bullet from the left -> not left
    st = _state((6, 90, 26, 110), [(40, 90, 60, 110, 3, 0)])
    keys = compute_dodge_keys_bridge(st, box)
    check("left" not in keys, "wall: does not clip into the wall (%r)" % (keys,))

    # 6. no bullets, soul in a corner -> drifts toward the centre (center pull)
    st = _state((4, 4, 24, 24), [])
    keys = compute_dodge_keys_bridge(st, box)
    check(("right" in keys) or ("down" in keys), "no bullets: drifts toward centre (%r)" % (keys,))

    # 7. no bullets, soul centred -> stays (empty keys or the best tie-break)
    st = _state((90, 90, 110, 110), [])
    keys = compute_dodge_keys_bridge(st, box)
    check(keys == [] or set(keys) <= {"left", "right", "up", "down"}, "no bullets centred: harmless (%r)" % (keys,))

    # 8. complete map: candidate directions are valid names
    for keys in _CANDIDATES:
        check(set(keys) <= {"left", "right", "up", "down"}, "candidates are valid")

    # 9. performance with many bullets
    many = [(10 + (i % 10) * 18, 10 + (i // 10) * 18, 10, 10, 1.5 - (i % 3), 0.8) for i in range(150)]
    st = _state((90, 90, 110, 110), many)
    t0 = time.perf_counter()
    for _ in range(60):
        compute_dodge_keys_bridge(st, box)
    dt = (time.perf_counter() - t0) / 60
    check(dt < 0.01, "perf: %0.2f ms/plan with 150 bullets" % (dt * 1000.0))
    print("  perf: %.2f ms/plan (150 bullets)" % (dt * 1000.0))


def test_sim() -> None:
    print("== mini dodge simulation (30 Hz) ==")
    # a) one slow bullet from the right
    hits, clear, seen = simulate([[190, 90, 20, 20, -2.0, 0.0]])
    check(hits == 0, "sim1: no hit (hits=%d, min_clear=%.1f)" % (hits, clear))
    print("  sim1: hits=%d min_clear=%.1f keys=%d combos" % (hits, clear, len(seen)))

    # b) bullets from both sides in the same lane (must go vertical and survive)
    hits, clear, seen = simulate([[175, 90, 20, 20, -2.5, 0.0], [5, 90, 20, 20, 2.5, 0.0]])
    check(hits == 0, "sim2: sandwich survives (hits=%d, min_clear=%.1f)" % (hits, clear))
    print("  sim2: hits=%d min_clear=%.1f" % (hits, clear))

    # c) slanted bullets from the top-right
    hits, clear, seen = simulate([[190, 20, 20, 20, -2.0, 1.2], [170, 10, 20, 20, -1.5, 1.5], [150, 100, 20, 20, -2.2, 0.2]])
    check(hits == 0, "sim3: slanted bullets survive (hits=%d, min_clear=%.1f)" % (hits, clear))
    print("  sim3: hits=%d min_clear=%.1f" % (hits, clear))

    # d) a wall of slow bullets from the right (5 spread over the lane) -> keeps a gap
    wall = [[190, 10 + i * 55, 20, 20, -1.5, 0.0] for i in range(4)]
    hits, clear, seen = simulate(wall)
    check(hits == 0, "sim4: sparse wall survives (hits=%d, min_clear=%.1f)" % (hits, clear))
    print("  sim4: hits=%d min_clear=%.1f" % (hits, clear))


def test_king_rules() -> None:
    """v18: damage classification (obj_collidebullet children only), harmless chain
    visuals, bouncer border ring, dmg/mdx parser fields."""
    print("== King rules (dmg flag / harmless chain / bouncer border) ==")
    # parser: v18 bl= has mdx,mdy,dmg after vs
    txt = "\n".join([
        "room=room_cc_kingbattle",
        "soul=790,165,792,167,807,182,4",
        "bl=obj_regularbullet,100,100,90,90,110,110,3,0,0.5,-0.5,1",
        "bl=obj_chainpiece,200,200,190,195,210,205,0,0,2,0,0",
        "end",
    ]) + "\n"
    fd, path = tempfile.mkstemp(suffix=".txt")
    os.close(fd)
    try:
        open(path, "w", encoding="utf-8").write(txt)
        st = _bridge.read_bullets(path)
        b0, b1 = st["bullets"][0], st["bullets"][1]
        check(b0.get("dmg") is True and b1.get("dmg") is False, "parser: dmg flag (1=True 0=False)")
        check(abs(b0.get("mdx", 0) - 0.5) < 1e-9 and abs(b0.get("mdy", 0) + 0.5) < 1e-9, "parser: mdx/mdy")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass

    box = (0.0, 0.0, 200.0, 200.0)
    # harmless chain visuals overlapping the soul must NOT make it flee (same as no bullets)
    st = _state((90, 90, 110, 110), [(88, 88, 118, 100, 0, 0)])
    st["bullets"][0]["object"] = "obj_wavechain"; st["bullets"][0]["dmg"] = False
    check(compute_dodge_keys_bridge(st, box) == [], "harmless wavechain: soul stays (no dodge needed)")
    st2 = _state((90, 90, 110, 110), [(88, 88, 118, 100, 0, 0)])
    st2["bullets"][0]["object"] = "obj_chainpiece"; st2["bullets"][0]["dmg"] = False
    check(compute_dodge_keys_bridge(st2, box) == [], "harmless chainpiece ignored")
    # same bbox but damaging -> flees
    st3 = _state((90, 90, 110, 110), [(88, 88, 118, 100, 0, 0)])
    st3["bullets"][0]["object"] = "obj_regularbullet"; st3["bullets"][0]["dmg"] = True
    check(bool(compute_dodge_keys_bridge(st3, box)), "damaging bullet at the soul -> moves")
    # bouncer = box frame: soul near the top-left border must move INWARD (right/down)
    st4 = {"soul": {"bbox": [20, 20, 35, 35], "speed": 4.0}, "walls": [],
           "box": [10, 10, 125, 125],
           "bullets": [{"object": "obj_growtangle_bouncer", "bbox": [11, 11, 126, 126],
                        "hs": 0, "vs": 0, "dmg": True}]}
    keys = compute_dodge_keys_bridge(st4, None)
    check(bool(keys) and ("right" in keys or "down" in keys), "bouncer border: moves inward (%r)" % (keys,))
    # bouncer centre: not forced toward a wall
    st5 = {"soul": {"bbox": [57, 57, 72, 72], "speed": 4.0}, "walls": [],
           "box": [10, 10, 125, 125],
           "bullets": [{"object": "obj_growtangle_bouncer", "bbox": [11, 11, 126, 126],
                        "hs": 0, "vs": 0, "dmg": True}]}
    keys = compute_dodge_keys_bridge(st5, None)
    check(keys == [] or set(keys) <= {"left", "right", "up", "down"}, "bouncer centre: harmless (%r)" % (keys,))
    # big obj_regularbullet_permanent = the finalchain SPIKE FRAME (hollow box, follows the
    # chain box): the heart at its centre is SAFE and must stay there; treating the 100x100
    # bbox as solid made the planner run across the frame (live 18:58: ring median 3px,
    # party wipe).  The frame's border strips are the hazard.
    st6 = {"soul": {"bbox": [62, 82, 77, 97], "speed": 4.0}, "walls": [],
           "box": [20, 40, 120, 140],
           "bullets": [{"object": "obj_regularbullet_permanent", "bbox": [20, 40, 120, 140],
                        "hs": 0, "vs": 0, "dmg": True}]}
    keys = compute_dodge_keys_bridge(st6, None)
    check(keys == [], "spike frame interior: heart stays at the centre (%r)" % (keys,))
    # small permanent spades (finalchain type-0 grid, 18x17) are still SOLID bullets
    st7 = {"soul": {"bbox": [62, 82, 77, 97], "speed": 4.0}, "walls": [],
           "box": [20, 40, 120, 140],
           "bullets": [{"object": "obj_regularbullet_permanent", "bbox": [80, 85, 98, 102],
                        "hs": 0, "vs": 0, "dmg": True}]}
    keys = compute_dodge_keys_bridge(st7, None)
    check(bool(keys) and ("left" in keys or "up" in keys), "small permanent spade: solid, flees (%r)" % (keys,))


def main() -> int:
    test_parser()
    test_walls()
    test_planner()
    test_sim()
    test_king_rules()
    print()
    if FAILS:
        print("FAILED %d / %d checks" % (len(FAILS), CHECKS))
        return 1
    print("ALL PASSED (%d checks)" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())

