"""Walk to the savepoint in the current room and save (also heals the party to full).

Why: DELTARUNE only saves at savepoints and a retry after death reloads the LAST SAVE.
On 2026-12-23 Kris died at the Clover battle (plot 75) and the last save was back at
room_forest_savepoint1 (14:45) -> ~1.5h of progress (Bloxer, area3 puzzle, Lancer
cutscene) would have been lost on any retry.  This script makes saving one command call.

Savepoint mechanic (exported GML obj_savepoint / obj_savemenu):
  - interacting (enter) starts a short dialogue (2 pages in forest savepoints) and
    heals every party member to max HP;
  - once the dialogue closes, obj_savemenu opens with the heart on 「保存」 (coord=0):
      enter -> scr_save() writes the current slot, coord=2
      enter -> closes the menu
  - only the currently loaded slot is written; filech1_0 / filech1_3 (the user's own
    saves) are never touched as long as the game was loaded from slot 2 (filech1_1).

Run instead of the play job (both use the keyboard):
  python game_harness/tools/save_at_savepoint.py [--run-id run_play]
"""

from __future__ import annotations

import argparse
import glob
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

SAVE_DIR = os.path.join(os.environ.get("LOCALAPPDATA", ""), "DELTARUNE")


def save_mtimes() -> dict:
    out = {}
    for p in glob.glob(os.path.join(SAVE_DIR, "filech1_*")):
        try:
            out[os.path.basename(p)] = (os.path.getmtime(p), os.path.getsize(p))
        except OSError:
            pass
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="run_play")
    args = ap.parse_args(argv)

    h = GameHarness(run_id=args.run_id)
    win = h.ensure_window(auto_launch=False)
    h.focus()
    time.sleep(0.5)

    # close any open dialogue first
    for _ in range(80):
        img = capture_window_client(win.hwnd)
        _a, m = analyze_frame(img)
        if str(m.get("screen_hint") or "") != "dialogue_box":
            break
        h.kbd.tap("enter", 90)
        time.sleep(0.32)

    st = bridge.read_state() or {}
    room = st.get("room")
    objs = st.get("objects") or []
    sp = [o for o in objs if o.get("object") == "obj_savepoint"]
    print("room:", room, "plot:", st.get("plot"), "player:", st.get("player"), "savepoints:", [(o.get("bbox")) for o in sp], flush=True)
    if not sp:
        print("NO_SAVEPOINT: this room has no obj_savepoint", flush=True)
        return 1
    if str(room) == "PLACE_FAILURE" or str(room).startswith("PLACE_"):
        print("FAILED: not in gameplay room", flush=True)
        return 1

    before = save_mtimes()
    bb = sp[0]["bbox"]
    cx, cy = (float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0
    solver = GoToSolver(capture_fn=lambda: capture_window_client(win.hwnd), kbd=h.kbd, log_fn=lambda m: None)
    res = solver.run(0.5, 0.5, timeout_s=12.0, target_world=(cx, cy))
    time.sleep(0.3)
    print("go_to savepoint: %s %.1fs" % (res.get("reason"), res.get("elapsed_s") or 0), flush=True)

    # go_to stops within its arrival tolerance; the star can still be ~15-25 px away and
    # then enter does nothing (seen at room_forest_savepoint_relax: the player stopped
    # ABOVE the star).  Walk the remaining few px toward the star centre first.
    for _ in range(4):
        st_p = bridge.read_state() or {}
        pp = st_p.get("player")
        if not pp:
            break
        dx = cx - (float(pp[0]) + 18.5)
        dy = cy - (float(pp[1]) + 63.5)
        if abs(dx) <= 8 and abs(dy) <= 8:
            break
        keys = []
        if dy > 8:
            keys.append("down")
        elif dy < -8:
            keys.append("up")
        if dx > 8:
            keys.append("right")
        elif dx < -8:
            keys.append("left")
        if not keys:
            break
        h.kbd.hold_combo(keys, 240)
        time.sleep(0.15)
    st_p = bridge.read_state() or {}
    print("nudged player to", st_p.get("player"), flush=True)

    saved = False
    for k in range(14):
        # enter advances the savepoint dialogue OR picks 保存 in the save menu; check the
        # file mtime after every press so a save is never missed.
        h.kbd.tap("enter", 90)
        time.sleep(0.85)
        now = save_mtimes()
        if now != before:
            saved = True
            print("save file written after %d enter presses: %s" % (k + 1, {n: time.strftime('%H:%M:%S', time.localtime(v[0])) for n, v in now.items()}), flush=True)
            break
    if saved:
        # the menu is now on the "saved" screen (coord=2): one more enter closes it
        time.sleep(0.5)
        h.kbd.tap("enter", 90)
        time.sleep(0.6)
    else:
        print("NOT_SAVED: no save file mtime change after 9 enters", flush=True)

    # verify: no dialogue / menu left open, player still in the same room
    img = capture_window_client(win.hwnd)
    _a, m = analyze_frame(img)
    st2 = bridge.read_state() or {}
    print("after: room=%s player=%s hint=%s" % (st2.get("room"), st2.get("player"), m.get("screen_hint")), flush=True)
    if saved:
        h.append_memory("[harness] 已在 %s 的存档点保存（回满血）；当前存档 = Slot 2 filech1_1" % room)
        print("SAVED", flush=True)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
