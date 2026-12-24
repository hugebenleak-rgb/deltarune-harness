"""Offline test platform for the goal-directed overworld dodge (bridge v5 data).

Pure logic: no game window / keys / run-agent touched.
  * unit tests of plan_step (goal pull / bullet avoidance / walls / stay / hysteresis)
  * a 30 Hz mini-simulation of the real room_forest_area2 layout: 4 dark-Ponman
    rotating diamond rings + the room's walk grid (from runtime/room_state.txt if it
    is the area2 snapshot), the player walking from the entrance to the east door
    with the goal-directed planner vs a goal-only baseline.

Run: python game_harness/tools/test_overworld_dodge.py
"""

from __future__ import annotations

import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness.overworld_dodge import OverworldTracker, bullets_near, plan_step  # noqa: E402

CHECKS = 0
FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)


def mk_ow(px, py, bullets):
    """Player feet bbox 38x16 near (px, py); bullets [(cx,cy,half_w,half_h,vx,vy)] in px/frame."""
    bbox = [px, py - 16.0, px + 38.0, py]
    bl = []
    for (cx, cy, hw, hh, vx, vy) in bullets:
        bl.append({"object": "obj_overworldbulletparent", "x": cx, "y": cy,
                   "bbox": [cx - hw, cy - hh, cx + hw, cy + hh], "active": 1, "damage": 16.0,
                   "vx": vx, "vy": vy})
    return {"player": {"x": px, "y": py, "bbox": bbox, "battlemode": 1}, "bullets": bl}


def test_unit() -> None:
    print("== unit tests ==")
    # 1. no bullets -> walk toward the goal
    keys, info = plan_step(mk_ow(100, 100, []), (300, 100))
    check("right" in keys, "no bullets: moves toward goal (%r)" % (keys,))
    # 2. a bullet sitting on the goal line, slightly ahead -> never walk into it
    keys, info = plan_step(mk_ow(100, 100, [(150, 95, 8, 8, 0, 0)]), (300, 100))
    check("right" not in keys, "bullet ahead: does not move right (%r)" % (keys,))
    # 3. bullet from the right approaching -> not right
    keys, info = plan_step(mk_ow(100, 100, [(190, 95, 8, 8, -3, 0)]), (300, 100))
    check("right" not in keys, "bullet approaching from goal side: sidestep (%r)" % (keys,))
    # 4. bullet to the left of the player, goal to the right -> keep going right
    keys, info = plan_step(mk_ow(100, 100, [(40, 95, 8, 8, 0, 0)]), (300, 100))
    check("right" in keys, "bullet behind: still toward goal (%r)" % (keys,))
    # 5. wall: right side blocked -> does not pick right
    grid = ["....#", "....#", "....#", "....#"]
    keys, info = plan_step(mk_ow(70, 66, []), (200, 66), grid=grid, cell=20)
    check("right" not in keys, "wall: does not walk into blocked cell (%r)" % (keys,))
    # 6. walls on left/right, goal above -> up
    grid = [".....", ".#.#.", ".#.#.", "....."]
    keys, info = plan_step(mk_ow(60, 70, []), (60, 10), grid=grid, cell=20)
    check("up" in keys, "corridor: goes up (%r)" % (keys,))
    # 7. stay candidate is allowed (surrounded / goal at self)
    keys, info = plan_step(mk_ow(100, 100, []), (100, 100))
    check(isinstance(keys, list), "goal at self: returns a direction list (%r)" % (keys,))
    # 8. bullets_near
    ow = mk_ow(100, 100, [(200, 95, 8, 8, 0, 0)])
    check(bullets_near(ow, 280) is True, "bullets_near inside radius")
    check(bullets_near(ow, 50) is False, "bullets_near outside radius")
    # 8b. stay-safe goal (goal = own feet centre): pure clearance maximisation, used by
    #     the persistent daemon overworld dodge while the LLM is thinking
    ow = mk_ow(100, 100, [(160, 92, 8, 8, 0, 0)])
    keys, info = plan_step(ow, (119, 92))
    check("left" in keys, "stay-safe: moves away from the bullet (keys=%r)" % (keys,))
    # 8c. danger-adaptive: a bullet close to the goal direction -> the dodge wins over the
    #     goal pull (previously the goal weight 0.6 kept the character hovering in place)
    ow = mk_ow(100, 100, [(150, 92, 8, 8, 0, 0)])
    keys, info = plan_step(ow, (300, 100))
    check("right" not in keys, "danger: bullet near -> dodge over goal (%r danger=%.2f)" % (keys, info["danger"]))
    check(info["danger"] > 0.3, "danger > 0.3 near a close bullet (%.2f)" % info["danger"])
    ow = mk_ow(100, 100, [(400, 92, 8, 8, 0, 0)])
    keys, info = plan_step(ow, (300, 100))
    check("right" in keys, "far bullet -> still walks toward the goal (%r)" % (keys,))
    check(info["danger"] == 0.0, "danger 0 when far (%.2f)" % info["danger"])
    # 9. tracker velocity from successive frames
    tr = OverworldTracker()
    t = 100.0
    ow1 = {"player": {"x": 0, "y": 0, "bbox": [0, -16, 38, 0]}, "bullets": [{"object": "b", "x": 100.0, "y": 100.0, "bbox": [92, 92, 108, 108], "active": 1}]}
    ow2 = {"player": {"x": 0, "y": 0, "bbox": [0, -16, 38, 0]}, "bullets": [{"object": "b", "x": 100.0 + 2.0, "y": 100.0 - 1.0, "bbox": [94, 91, 110, 107], "active": 1}]}
    tr.update(ow1, t)
    tr.update(ow2, t + 1 / 30.0)
    b = ow2["bullets"][0]
    check(abs(b["vx"] - 2.0) < 0.2 and abs(b["vy"] + 1.0) < 0.2, "tracker velocity per frame (%r, %r)" % (b["vx"], b["vy"]))


def ponman_ring(cx, cy, rot, off=30.0):
    """8 diamond bullets on a rotating arm (radius 20..160) around a dark Ponman."""
    out = []
    for i in range(8):
        r = 10.0 * (2 + i * 2) + off
        th = math.radians(rot - i * 2)
        out.append((cx + r * math.cos(th), cy + r * math.sin(th), 8.0, 8.0))
    return out


def simulate(mode: str, max_frames: int = 1800):
    """30 Hz sim of room_forest_area2: start (74,640) -> the top door area.

    The player's (px,py) is its (x,y) origin (nav/WalkMap convention); the bullet hitbox
    is the feet box [px, py+60, px+38, py+76].  The path comes from the real WalkMap
    planner on the room's bridge grid.  mode: 'dodge' (plan_step) or 'goal_only'.
    Returns (reached, frames, hits, min_clear).
    """
    from game_harness import bridge
    from game_harness.navigate import WalkMap, MAP_W, MAP_H, CELL
    rs = bridge.read_state()
    if rs is None or str(rs.get("room")) != "room_forest_area2":
        print("  (note: room_state is not the area2 snapshot; using an empty grid)")
        grid = ["." * 70 for _ in range(50)]
        cell = 20
        wmap = None
    else:
        grid = rs["grid"]
        cell = int(rs["grid_cell"])
        bsize = rs["size"]
        wmap = WalkMap(w=max(MAP_W, int(bsize[0] / CELL) + 8), h=max(MAP_H, int(bsize[1] / CELL) + 8))
        wmap.load_bridge(rs)
    # nav frame = the player's feet centre: the (74,640) origin -> feet centre (93, 708)
    start = (93.0, 708.0)
    goal = (140.0, 12.0)
    if wmap is not None:
        path = wmap.plan_feet((74.0, 640.0), goal)
    else:
        # no area2 snapshot available (the live room_state is transient): straight path
        path = [(start[0] + (goal[0] - start[0]) * t / 30.0, start[1] + (goal[1] - start[1]) * t / 30.0)
                for t in range(31)]
    if not path:
        print("  [sim] no path")
        return False, 0, 0, 0.0
    path = [(float(a), float(b)) for (a, b) in path]
    goal = path[-1]
    pons = [(430, 650), (870, 650), (430, 210), (870, 210)]
    rots = [0.0, 0.0, 180.0, 180.0]
    rotspeed = [4.0, 4.0, -4.0, -4.0]
    px, py = start
    wp = 1
    hits = 0
    invuln = 0
    min_clear = 1e9
    tr = OverworldTracker()
    keys_prev = []
    now = 1000.0
    W, H = len(grid[0]), len(grid)
    for frame in range(max_frames):
        for i in range(4):
            rots[i] += rotspeed[i]
        owb = []
        for i, (cx, cy) in enumerate(pons):
            if abs(cx - px) > 560 or abs(cy - py) > 460:
                continue
            for (bx, by, hw, hh) in ponman_ring(cx, cy, rots[i]):
                owb.append((bx, by, hw, hh))
        feet = [px - 19.0, py - 8.0, px + 19.0, py + 8.0]
        ow = {"player": {"x": px, "y": py, "bbox": feet, "battlemode": 1},
              "bullets": [{"object": "wb", "x": bx, "y": by, "bbox": [bx - hw, by - hh, bx + hw, by + hh], "active": 1,
                           "damage": 16.0} for (bx, by, hw, hh) in owb]}
        tr.update(ow, now)
        now += 1 / 30.0
        if frame % 24 == 0 and wmap is not None and frame > 0:
            np2 = wmap.plan((px, py), goal)
            if np2:
                path = [(float(a), float(b)) for (a, b) in np2]
                wp = 1
        while wp < len(path) - 1:
            wx0, wy0 = path[wp]
            wx1, wy1 = path[wp + 1]
            d0 = (wx0 - px) ** 2 + (wy0 - py) ** 2
            d1 = (wx1 - px) ** 2 + (wy1 - py) ** 2
            if d0 <= 12.0 ** 2 or d1 <= d0:
                wp += 1
            else:
                break
        wx, wy = path[wp]
        if mode == "dodge":
            keys, info = plan_step(ow, (wx, wy), grid=grid, cell=cell, prev_keys=keys_prev)
            keys_prev = keys
        else:
            dx, dy = wx - px, wy - py
            keys = []
            if dx > 4:
                keys.append("right")
            elif dx < -4:
                keys.append("left")
            if dy > 4:
                keys.append("down")
            elif dy < -4:
                keys.append("up")
        mx = (("right" in keys) - ("left" in keys)) * 4.0
        my = (("down" in keys) - ("up" in keys)) * 4.0
        if mx and my:
            mx *= 0.7071
            my *= 0.7071
        nx, ny = px + mx, py + my
        cx0, cy0 = int(nx // cell), int(ny // cell)
        if 0 <= cy0 < H and 0 <= cx0 < W and grid[cy0][cx0] != "#":
            px, py = nx, ny
        pb = [px - 19.0, py - 8.0, px + 19.0, py + 8.0]
        for (bx, by, hw, hh) in owb:
            ddx = max((bx - hw) - pb[2], pb[0] - (bx + hw), 0.0)
            ddy = max((by - hh) - pb[3], pb[1] - (by + hh), 0.0)
            d = math.hypot(ddx, ddy)
            min_clear = min(min_clear, d)
            if d <= 0.0 and invuln <= 0:
                hits += 1
                invuln = 15
        invuln -= 1
        if math.hypot(px - goal[0], py - goal[1]) <= 30.0:
            return True, frame, hits, min_clear
    return False, max_frames, hits, min_clear


def test_sim() -> None:
    print("== area2 30Hz simulation (4 dark-Ponman rings) ==")
    for mode in ("goal_only", "dodge"):
        reached, frames, hits, min_clear = simulate(mode)
        print("  %-9s reached=%s frames=%d hits=%d min_clear=%.1f" % (mode, reached, frames, hits, min_clear))
        if mode == "dodge":
            check(reached, "dodge: reaches the door")
            check(hits <= 2, "dodge: few hits (hits=%d)" % hits)
    r1 = simulate("goal_only")
    r2 = simulate("dodge")
    check(r2[2] <= r1[2], "dodge: no more hits than goal-only (%d vs %d)" % (r2[2], r1[2]))


def main() -> int:
    test_unit()
    test_sim()
    print()
    if FAILS:
        print("FAILED %d / %d checks" % (len(FAILS), CHECKS))
        return 1
    print("ALL PASSED (%d checks)" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())


