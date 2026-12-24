"""Walk back to room_forest_savepoint1, save (full HP), then walk forward to area3.

Why: DELTARUNE only rescues HP at savepoints and only saves there.  Before the Clover
battle (in area3, plot 75) there is NO savepoint and the party HP carries over from the
Rabbick + Bloxer battles.  On 2026-12-23 two Clover attempts started at Kris 21% /
Ralsei 13% and 63% / 26%, and the enemy's first bullet phase killed the party (retry
reloads savepoint1 at plot 60 -> lose the whole forest run).  Full HP (90 / 70) makes
the 270-HP fight winnable.

Door semantics (exported GML):
  obj_doorA -> room_goto_next; obj_doorB -> previous; obj_doorC -> +2; obj_doorD -> -2.
Room order: savepoint1(73) area0(74) area1(75) area2(76) area2A(77) puzzle1(78)
            beforeclover(79) area3A(80) area3(81) savepoint2(82)

Backtrack: area3 -doorD-> beforeclover -doorB-> puzzle1 -doorD-> area2 -doorB-> area1
           -doorB-> area0 -doorB-> savepoint1.
Forward:   savepoint1 -doorA-> area0 -doorA-> area1 -doorA-> area2 -doorC-> puzzle1
           -doorA-> beforeclover -doorC-> area3  (then the play job goes north to Clover).

Preconditions: Bloxer defeated, area3 puzzle solved, player in room_forest_area3 (or any
room on the chain).  The puzzle1/beforeclover events are plot-gated so re-crossing them
does not replay the puzzle/battle (plot >= 72 at this point).

Run instead of the play job (both use the keyboard):
  python game_harness/tools/forest_heal_roundtrip.py [--run-id run_play]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness import bridge  # noqa: E402
from game_harness.harness import GameHarness  # noqa: E402
from game_harness.navigate import GoToSolver  # noqa: E402
from game_harness.perception import analyze_frame  # noqa: E402
from game_harness.win_backend import capture_window_client  # noqa: E402
from game_harness.tools.save_at_savepoint import save_mtimes  # noqa: E402

BACK = {
    "room_forest_area3": "obj_doorD",
    "room_forest_beforeclover": "obj_doorB",
    "room_forest_puzzle1": "obj_doorD",
    "room_forest_area2": "obj_doorB",
    "room_forest_area1": "obj_doorB",
    "room_forest_area0": "obj_doorB",
}
FORWARD = [
    ("room_forest_savepoint1", "obj_doorA"),
    ("room_forest_area0", "obj_doorA"),
    ("room_forest_area1", "obj_doorA"),
    ("room_forest_area2", "obj_doorC"),
    ("room_forest_puzzle1", "obj_doorA"),
    ("room_forest_beforeclover", "obj_doorC"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="run_play")
    ap.add_argument("--stop-after-save", action="store_true",
                    help="only backtrack + save, stop at savepoint1 (the play job walks forward; "
                         "beforeclover respawns its Bloxer on every entry)")
    args = ap.parse_args(argv)

    h = GameHarness(run_id=args.run_id)
    win = h.ensure_window(auto_launch=False)
    h.focus()
    time.sleep(0.5)

    def shot_hint():
        img = capture_window_client(win.hwnd)
        _a, m = analyze_frame(img)
        return img, str(m.get("screen_hint") or "")

    def close_dialogue(max_presses=40):
        for _ in range(max_presses):
            _img, hint = shot_hint()
            if hint != "dialogue_box":
                return True
            h.kbd.tap("enter", 90)
            time.sleep(0.33)
        return False

    def locate_door(room_state, base):
        """Find the room's door object whose name starts with base (e.g. obj_doorA_musfade)."""
        for o in room_state.get("objects") or []:
            if str(o.get("object") or "").startswith(base):
                return o
        return None

    def use_door(base, timeout=16.0):
        """Walk into the door with the given base name; wait for the room transition."""
        cur = bridge.read_state() or {}
        door = locate_door(cur, base)
        if door is None:
            print("  no door %r in %s (objs=%s)" % (base, cur.get("room"), [o.get("object") for o in cur.get("objects") or []]), flush=True)
            return False
        room0 = str(cur.get("room"))
        bb = door["bbox"]
        cx, cy = (float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0
        solver = GoToSolver(capture_fn=lambda: capture_window_client(win.hwnd), kbd=h.kbd, log_fn=lambda m: None)
        res = solver.run(0.5, 0.5, timeout_s=timeout, target_world=(cx, cy), target_obj=str(door["object"]))
        print("  door %-18s -> %s %.1fs" % (str(door["object"]), res.get("reason"), res.get("elapsed_s") or 0), flush=True)
        # wait for the transition
        for _ in range(30):
            time.sleep(0.3)
            st = bridge.read_state() or {}
            if str(st.get("room")) not in ("", room0):
                close_dialogue(10)
                st = bridge.read_state() or {}
                print("  now in", st.get("room"), "plot", st.get("plot"), "player", st.get("player"), flush=True)
                return True
        print("  transition did not happen (still %s)" % room0, flush=True)
        return False

    close_dialogue()
    st = bridge.read_state() or {}
    room = str(st.get("room"))
    print("start room:", room, "plot:", st.get("plot"), "player:", st.get("player"), flush=True)

    # ---- 1) walk back to savepoint1 ----
    for _ in range(8):
        if room == "room_forest_savepoint1":
            break
        base = BACK.get(room)
        if base is None:
            print("FAILED: unknown room", room, "- cannot backtrack", flush=True)
            return 1
        if not use_door(base):
            print("FAILED: door", base, "from", room, flush=True)
            return 1
        st = bridge.read_state() or {}
        room = str(st.get("room"))
    if room != "room_forest_savepoint1":
        print("FAILED: did not reach savepoint1 (room=%s)" % room, flush=True)
        return 1

    # ---- 2) save at the savepoint (also heals the party to full) ----
    sp = [o for o in (st.get("objects") or []) if o.get("object") == "obj_savepoint"]
    if not sp:
        print("FAILED: no obj_savepoint in savepoint1", flush=True)
        return 1
    before = save_mtimes()
    bb = sp[0]["bbox"]
    cx, cy = (float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0
    solver = GoToSolver(capture_fn=lambda: capture_window_client(win.hwnd), kbd=h.kbd, log_fn=lambda m: None)
    res = solver.run(0.5, 0.5, timeout_s=12.0, target_world=(cx, cy))
    print("  go_to savepoint: %s %.1fs" % (res.get("reason"), res.get("elapsed_s") or 0), flush=True)
    saved = False
    for k in range(9):
        h.kbd.tap("enter", 90)
        time.sleep(0.85)
        if save_mtimes() != before:
            saved = True
            print("  saved after %d enter presses" % (k + 1), flush=True)
            break
    if not saved:
        print("FAILED: save file did not change", flush=True)
        return 1
    time.sleep(0.5)
    h.kbd.tap("enter", 90)   # close the "saved" menu
    time.sleep(0.7)
    close_dialogue(6)
    st = bridge.read_state() or {}
    room = str(st.get("room"))
    print("after save: room", room, "player", st.get("player"), flush=True)
    if room != "room_forest_savepoint1":
        print("FAILED: left savepoint1 unexpectedly (%s)" % room, flush=True)
        return 1
    if args.stop_after_save:
        h.append_memory("[harness] forest_heal_roundtrip --stop-after-save：已走回 savepoint1 存档（满血 90/70，plot 已保存）。接着从 savepoint1 往回走到 area3：doorA→area0→doorA→area1→doorA→area2→doorC→puzzle1(已解)→doorA→beforeclover(Bloxer 会重生，打掉)→doorC→area3→往北打 Clover。")
        print("DONE: saved at savepoint1 (full HP); stop before walking forward", flush=True)
        return 0

    # ---- 3) walk forward to area3 (puzzles/battles are plot-gated, already done) ----
    for expect_room, base in FORWARD:
        st = bridge.read_state() or {}
        room = str(st.get("room"))
        if room == "room_forest_area3":
            break
        if room != expect_room:
            print("FAILED: expected %s got %s before door %s" % (expect_room, room, base), flush=True)
            return 1
        if not use_door(base, timeout=18.0):
            print("FAILED: door", base, "from", room, flush=True)
            return 1
    st = bridge.read_state() or {}
    room = str(st.get("room"))
    print("end room:", room, "plot:", st.get("plot"), "player:", st.get("player"), flush=True)
    if room != "room_forest_area3":
        print("FAILED: did not end in area3", flush=True)
        return 1
    h.append_memory("[harness] forest_heal_roundtrip：走回 savepoint1 存档（回满血 90/70，plot 保存）→ 走回 area3。现在可直接往北打 Clover（满血）。")
    print("DONE: full HP + saved, back in room_forest_area3", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
