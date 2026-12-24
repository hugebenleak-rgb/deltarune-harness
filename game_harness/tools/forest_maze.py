"""Forest maze runner: 9-step correct-side sequence (room_forest_maze1/maze2).

From the exported GML (obj_forestmaze_controller + obj_doorX_Alarm_2):

  global.flag[291] = number of correct choices in a row (0..8, 9 -> savepoint3, plot=120).
  Taking the top door of maze1 / maze2 evaluates `sidechoice` from the player's x:
      maze1: x <= room_width/2 (320) -> 0 (left door),  x >= 320 -> 1 (right door)
      maze2: x >= 100 -> 2,  x >= 260 -> 3,  x >= 420 -> 4   (left / middle / right door)
  A correct choice returns to the same maze room (roomno = flag[291]); a wrong one
  resets flag[291] to 0 and two wrongs in a row send you to maze_deadend.
  The sequence (proper_choice per roomno, from the Create event):
      0: left   1: right   2: left   3: right   4: left
      (flag==4 & plot<100 -> room_forest_maze_susie, which sets flag=5)
      5: middle  6: right  7: left  8: middle  -> flag==9 -> room_forest_savepoint3
  The maze rooms also have overworld bullets (battlemoder): the BattleReflexDaemon is
  started here so the walker keeps dodging while it moves.

Usage (stop the play job first - shared keyboard):
  python game_harness/tools/forest_maze.py            # go to relax -> maze1 -> run sequence
  python game_harness/tools/forest_maze.py --save     # also save at savepoint3 at the end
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
from game_harness.battle import BattleReflexDaemon  # noqa: E402
from game_harness.harness import GameHarness  # noqa: E402
from game_harness.navigate import GoToSolver  # noqa: E402
from game_harness.perception import analyze_frame  # noqa: E402
from game_harness.win_backend import capture_window_client  # noqa: E402

MAZE1 = "room_forest_maze1"
MAZE2 = "room_forest_maze2"
SUSIE = "room_forest_maze_susie"
RELAX = "room_forest_savepoint_relax"
SAVEPOINT3 = "room_forest_savepoint3"

# current room -> (door object name, next room)
ROUTE = {
    "room_forest_dancers1": ("obj_doorC", "room_forest_thrashmaker"),
    "room_forest_thrashmaker": ("obj_doorA", "room_forest_starwalker"),
    "room_forest_starwalker": ("obj_doorA", "room_forest_area5"),
    "room_forest_area5": ("obj_doorA", RELAX),
    RELAX: ("obj_doorX", MAZE1),
    "room_forest_maze_deadend": ("obj_doorB", MAZE1),
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="run_play")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--max-steps", type=int, default=30)
    args = ap.parse_args(argv)

    h = GameHarness(run_id=args.run_id)
    win = h.ensure_window(auto_launch=False)
    h.focus()
    time.sleep(0.4)
    daemon = BattleReflexDaemon(win.hwnd, h.kbd, log_fn=lambda m: None).start()
    time.sleep(0.3)

    def state():
        return bridge.read_state() or {}

    def room():
        return str(state().get("room") or "")

    def doors(st, top=None):
        out = []
        for o in st.get("objects") or []:
            if "door" not in str(o.get("object", "")).lower():
                continue
            bb = o.get("bbox") or [0, 0, 0, 0]
            cx, cy = (float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0
            if top is True and cy > 140:
                continue
            if top is False and cy < 600:
                continue
            out.append({"object": str(o["object"]), "x": cx, "y": cy, "w": float(bb[2]) - float(bb[0]), "h": float(bb[3]) - float(bb[1])})
        return out

    def advance_dialogues(max_sec=25.0):
        t0 = time.time()
        while time.time() - t0 < max_sec:
            img = capture_window_client(win.hwnd)
            _a, m = analyze_frame(img)
            hint = str(m.get("screen_hint") or "")
            if hint == "dialogue_box":
                h.kbd.tap("enter", 90)
                time.sleep(0.3)
                continue
            if hint == "choice_prompt":
                return "choice"
            if hint == "active":
                return "ok"
            time.sleep(0.2)
        return "timeout"

    solver = GoToSolver(capture_fn=lambda: capture_window_client(win.hwnd), kbd=h.kbd, log_fn=lambda m: None)

    def execute_one(obj, timeout=28.0):
        st = state()
        if not st.get("objects"):
            return "no_state"
        goals = [o for o in st["objects"] if str(o.get("object")) == obj]
        if not goals:
            return "missing:" + obj
        o = goals[0]
        bb = o.get("bbox") or [0, 0, 0, 0]
        cx, cy = (float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0
        res = solver.run(0.5, 0.5, timeout_s=timeout, target_world=(cx, cy), target_obj=f"{obj}@{round(cx)},{round(cy)}")
        return str(res.get("reason") or "")

    def wait_room_change(old, timeout=8.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(0.25)
            if room() != old:
                return True
        return False

    # ---- Phase A: navigate to maze1 ------------------------------------------------
    print("start room:", room(), "plot:", state().get("plot"), flush=True)
    for _ in range(10):
        r = room()
        if r == MAZE1:
            break
        if r in (MAZE2, SUSIE):
            break
        step = ROUTE.get(r)
        if step is None:
            print("NO_ROUTE from", r, flush=True)
            break
        door_name, nxt = step
        for attempt in range(4):
            reason = execute_one(door_name, timeout=45.0)
            if reason == "dialogue":
                advance_dialogues()
                continue
            if wait_room_change(r, 1.0):
                break
            if reason in ("stuck", "no_path"):
                break
        if wait_room_change(r, 6.0):
            print("->", room(), "plot:", state().get("plot"), flush=True)
        else:
            print("could not leave", r, "via", door_name, "reason:", reason, flush=True)
            break

    # ---- Phase B: the 9-step sequence ---------------------------------------------
    # Each entry: (room expected before the move, side, step label)
    seq = [
        (MAZE1, "L", 0), (MAZE1, "R", 1), (MAZE1, "L", 2), (MAZE1, "R", 3), (MAZE1, "L", 4),
        (MAZE2, "M", 5), (MAZE2, "R", 6), (MAZE2, "L", 7), (MAZE2, "M", 8),
    ]
    ok = 0
    for expected, side, no in seq:
        r = room()
        if r == SUSIE:
            # Susie cutscene room: advance the dialogue then leave via the top door (sets flag=5)
            advance_dialogues(40.0)
            st = state()
            tops = sorted(doors(st, top=True), key=lambda d: d["x"])
            if not tops:
                print("maze_susie: no top door found", flush=True)
                break
            d = tops[0]
            res = execute_one(d["object"]) if len(tops) == 1 else execute_one(d["object"])
            advance_dialogues(10.0)
            t0 = time.time()
            while time.time() - t0 < 8.0 and room() == SUSIE:
                time.sleep(0.25)
            print("maze_susie ->", room(), "plot:", state().get("plot"), flush=True)
            r = room()
        if r != expected:
            print("warning: expected", expected, "but in", r, "before step", no, flush=True)
        st = state()
        tops = sorted(doors(st, top=True), key=lambda d: d["x"])
        if not tops:
            print("step", no, ": no top doors in", r, flush=True)
            break
        if len(tops) >= 3:
            pick = {"L": tops[0], "M": tops[1], "R": tops[-1]}.get(side, tops[0])
        else:
            pick = {"L": tops[0], "R": tops[-1], "M": tops[0]}.get(side, tops[0])
        print("step %d side=%s room=%s -> %s@(%d,%d) top doors x=%s" % (
            no, side, r, pick["object"], round(pick["x"]), round(pick["y"]), [round(d["x"]) for d in tops]), flush=True)
        before = state()
        bp = before.get("player") or [0, 0]
        # go_to the door; same-room reload (maze1->maze1) leaves the room name unchanged,
        # so also accept "player back at the bottom spawn / screen faded".
        res = execute_one(pick["object"], timeout=36.0)
        if res == "dialogue":
            advance_dialogues(15.0)
        t0 = time.time()
        changed = False
        while time.time() - t0 < 10.0:
            time.sleep(0.25)
            st2 = state()
            r2 = str(st2.get("room") or "")
            pp = st2.get("player") or [0, 0]
            if r2 != r:
                changed = True
                break
            # same room: reload puts the player back near the bottom spawn (y ~ 672)
            if abs(float(pp[1]) - float(bp[1])) > 120 and float(pp[1]) > 560:
                changed = True
                break
        st3 = state()
        print("   -> room=%s player=%s plot=%s %s" % (st3.get("room"), st3.get("player"), st3.get("plot"), "ok" if changed else "NO-CHANGE"), flush=True)
        if not changed:
            # maybe a dialogue opened (NPC/event) between; clear it and retry once
            advance_dialogues(15.0)
        ok += 1

    print("after sequence: room=%s plot=%s player=%s" % (room(), state().get("plot"), state().get("player")), flush=True)
    if room() == SAVEPOINT3 and args.save:
        for k in range(3):
            for _ in range(2):
                img = capture_window_client(win.hwnd)
                _a, m = analyze_frame(img)
                if str(m.get("screen_hint") or "") == "dialogue_box":
                    h.kbd.tap("enter", 90)
                    time.sleep(0.32)
            break
    daemon.stop()
    return 0 if room() in (SAVEPOINT3, MAZE2, SUSIE, MAZE1) else 1


if __name__ == "__main__":
    sys.exit(main())
