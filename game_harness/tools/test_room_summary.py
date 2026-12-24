"""Offline test for the enriched bridge.room_summary (what the text model "sees").

The model used to get only {object, x, y} for each room object plus player position:
no walls, no reachability, no idea that obj_readable_room1 is a signboard.  In
room_forest_area5 the top sign (874,180) is what removes the temporary block-trees
that seal the corridor to obj_doorA, and the model instead walked into the wall for
20 minutes.  room_summary now adds kind/act/reachable, blocked_objects + note, and a
local ASCII minimap.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness import bridge  # noqa: E402

CHECKS = 0
FAILS = []


def check(cond, msg):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)


def make_state():
    # 20x12 cells of 20px = 400x240.  A full-height wall at col 12 separates the right
    # side; the sign is on our side, the door is beyond the wall.
    cols, rows = 20, 12
    grid = []
    for r in range(rows):
        row = []
        for c in range(cols):
            if c == 12:
                row.append("#")
            elif r < 4 or r > 7:  # keep rows 4..7 (y 80..159) hall open on both sides?
                row.append("#")
            else:
                row.append(".")
        grid.append("".join(row))
    # rows 4..7 open: y 80..159 (80px tall); left of wall and right of wall
    objs = [
        {"object": "obj_readable_room1", "bbox": [150, 90, 189, 129]},  # sign near the player
        {"object": "obj_readable_room1", "bbox": [40, 90, 79, 129]},    # another sign board
        {"object": "obj_doorA", "bbox": [300, 90, 319, 129]},  # in the cut-off right side
    ]
    return {
        "room": "room_test_wall", "plot": 75, "size": [400, 240],
        "player": (80.0, 40.0),  # feet (98.5, 103.5) -> cell (5, 5) on the open row
        "objects": objs, "grid": grid, "grid_cell": 20, "age_s": 0.0,
    }


def main() -> int:
    st = make_state()
    rs = bridge.room_summary(st)
    check(rs is not None, "summary exists")
    objs = rs["objects"]
    by = {}
    for o in objs:
        by.setdefault(o["object"], []).append(o)
    sign = by["obj_readable_room1"][0]
    door = by["obj_doorA"][0]
    check(sign.get("kind") == "sign" and "告示牌" in sign.get("act", ""), "sign kind+act: %r" % (sign,))
    check(door.get("kind") == "door" and "门" in door.get("act", ""), "door kind+act: %r" % (door,))
    check(sign.get("reachable") is True, "sign reachable True")
    check(door.get("reachable") is False, "door beyond wall reachable False")
    check(any("obj_doorA" in b for b in (rs.get("blocked_objects") or [])), "blocked_objects lists the door: %r" % (rs.get("blocked_objects"),))
    check("blocked_note" in rs and "告示牌" in rs["blocked_note"], "blocked_note suggests signs")
    mm = rs.get("minimap")
    check(mm is not None and len(mm.get("rows", [])) > 3, "minimap present")
    txt = "\n".join(mm["rows"])
    check("P" in txt, "minimap has P (player)")
    check("S" in txt, "minimap has S (sign)")
    check("D" in txt, "minimap has D (door)")
    check("#" in txt, "minimap has walls")
    check("." in txt, "minimap has reachable floor")
    check("o" in txt, "minimap marks floor cut off by the wall")

    # object_kind spot checks for names seen in the forest run
    for name, kind in (("obj_doorA_musfade", "door"), ("obj_savepoint", "savepoint"),
                       ("obj_npc_room", "npc"), ("obj_suitspuzz_button", "button"),
                       ("obj_starwalker_offswitch", "switch"), ("obj_treasure_room", "treasure"),
                       ("obj_weird_thing", "interactable")):
        check(bridge.object_kind(name)[0] == kind, "kind %s -> %s (%r)" % (name, kind, bridge.object_kind(name)))

    # same-name objects: name@x,y resolves to the closest one (room_summary gives the target)
    s1 = bridge.find_object(st, "obj_readable_room1@160,100")
    s2 = bridge.find_object(st, "obj_readable_room1@40,100")
    check(s1 is not None and s1.get("bbox", [0])[0] == 150, "name@coords picks the sign at x=150: %r" % (s1,))
    check(s2 is not None and s2.get("bbox", [0])[0] == 40, "name@coords picks the sign at x=40: %r" % (s2,))
    check(bridge.find_object(st, "obj_readable_room1") is not None, "plain name still resolves (first match)")
    check(any(str(o.get("target", "")).startswith("obj_readable_room1@") for o in objs), "objects carry a unique target id")

    # v8 bridge: obj_marker (Lancer/Susie) + maze flags are exported and summarised
    st2 = make_state()
    st2["markers"] = [{"x": 400.0, "y": 245.0, "sprite": "spr_lancer_dark"}]
    st2["flags"] = {291: 2, 292: 0, 293: 1, 294: 0}
    rs2 = bridge.room_summary(st2)
    mk = rs2.get("markers") or []
    check(len(mk) == 1 and mk[0].get("who") == "Lancer" and mk[0].get("x") == 400, "markers exposes Lancer@400: %r" % (mk,))
    check("Lancer" in (rs2.get("markers_note") or ""), "markers_note explains the hint figures")
    check(rs2.get("flags", {}).get("291") == 2, "flags exposed: %r" % (rs2.get("flags"),))
    check("markers" not in (bridge.room_summary(make_state()) or {}), "no markers key when there are none")
    print()
    if FAILS:
        print("FAILED %d / %d checks" % (len(FAILS), CHECKS))
        return 1
    print("ALL PASSED (%d checks)" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
