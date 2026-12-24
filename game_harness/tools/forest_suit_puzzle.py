"""Scripted solver for room_forest_puzzle1 (the suit / 花色 button puzzle).

The LLM got stuck ~45 min doing trial-and-error here, so the harness solves it.

Mechanic (from exported GML):
  obj_suitspuzz draws the clue row (sol = [3,4,3] -> club, heart, club) at y+0 and the
  input row (suit[]) at y+40.  obj_suitspuzz_button (Z/enter interaction, 3 buttons):
    left   (type 0) -> fill the next empty slot with 1 (spade)
    middle (type 1) -> fill the next empty slot with 2 (diamond)
    right  (type 2) -> swap every filled slot: 1<->3, 2<->4
  Pressing with all 3 slots full RESETS the row (cur_s=0, all zero).
  Solution: empty row -> spade, diamond, spade  ([1,2,1]) -> swap -> [3,4,3] == clue
  -> spikes open -> go through doorA.

Run instead of the play job (both use the keyboard):
  python game_harness/tools/forest_suit_puzzle.py
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness import bridge  # noqa: E402
from game_harness.harness import GameHarness  # noqa: E402
from game_harness.navigate import GoToSolver  # noqa: E402
from game_harness.puzzles import game_view  # noqa: E402
from game_harness.win_backend import capture_window_client  # noqa: E402

VIEW_W, VIEW_H = 640, 480
BTN = {"left": (179.5, 199.5), "mid": (239.5, 199.5), "right": (299.5, 199.5)}
# obj_suitspuzz at (180,60): clue row y+0..32, input row y+40..72, cells 40 px apart, 2x sprites
CELL_X = [180 + i * 40 for i in range(3)]
CELL_Y = 100
CELL = 32
DOOR_A = (634.5, 299.5)


def read_row(img) -> list:
    """Non-white fraction of each input cell (>0.12 -> filled with a suit icon)."""
    view = game_view(img)
    out = []
    for x in CELL_X:
        cell = view[CELL_Y:CELL_Y + CELL, x:x + CELL].astype(np.float32)
        br = cell.mean(axis=2)
        sat = cell.max(axis=2) - cell.min(axis=2)
        out.append(round(float(((br < 200) | (sat > 60)).mean()), 3))
    return out


def filled(row) -> list:
    return [v > 0.30 for v in row]


def main() -> int:
    h = GameHarness(run_id="run_play")
    win = h.ensure_window(auto_launch=False)
    h.focus()
    time.sleep(0.5)

    def shot():
        img = capture_window_client(win.hwnd)
        return img, read_row(img)

    def go_to(x, y, timeout=8.0, label=""):
        solver = GoToSolver(
            capture_fn=lambda: capture_window_client(win.hwnd),
            kbd=h.kbd,
            log_fn=lambda m: None,
        )
        res = solver.run(x / VIEW_W, y / VIEW_H, timeout_s=timeout)
        time.sleep(0.25)
        print("  go_to %-6s (%.0f,%.0f): %s %.1fs" % (label, x, y, res.get("reason"), res.get("elapsed_s") or 0), flush=True)
        return res

    def press():
        # the interact only triggers while FACING the button: a short up tap turns the
        # player toward the wall buttons (model observation: hold up + enter works)
        h.kbd.tap("up", 80)
        time.sleep(0.18)
        h.kbd.tap("enter", 90)
        time.sleep(0.55)

    def press_at(btn, label=""):
        go_to(*BTN[btn], label=label or btn)
        press()
        img, row = shot()
        print("  press %-6s -> row %s filled %s" % (btn, row, filled(row)), flush=True)
        return img, row

    st = bridge.read_state()
    print("room:", st.get("room") if st else None, "player:", st.get("player") if st else None, flush=True)
    img, row = shot()
    print("start row:", row, "filled:", filled(row), flush=True)
    if img is not None:
        img.save(os.path.join(ROOT, "game_harness", "runs", "run_play", "suit_start.png"))

    # 1) reset to an empty row: pressing spade cycles cur_s 0->1->2->3->0, so <=4 presses
    if any(filled(row)):
        for k in range(6):
            img, row = press_at("left", "reset%d" % k)
            if not any(filled(row)):
                break
        if any(filled(row)):
            print("FAILED to reset; abort", flush=True)
            return 1
    print("row cleared:", read_row(img), flush=True)

    # 2) spade -> diamond -> spade  => [1,2,1]
    for btn in ("left", "mid", "left"):
        img, row = press_at(btn)
    f = filled(row)
    print("after input:", row, f, "expect 3 filled", flush=True)
    if sum(f) < 3:
        print("input row incomplete; abort", flush=True)
        return 1

    # 3) swap => [3,4,3] == clue -> spikes open
    img, row = press_at("right", "swap")
    img.save(os.path.join(ROOT, "game_harness", "runs", "run_play", "suit_after_swap.png"))
    print("after swap row:", row, filled(row), flush=True)
    time.sleep(2.0)  # the event plays the win text/animation
    # the win dialogue (Susie/Lancer) blocks the door: advance it with enter until the
    # bridge dlg is empty
    try:
        from game_harness import bridge as _b
        for _ in range(60):
            stt = _b.read_state()
            if not str((stt or {}).get("dlg") or "").strip():
                break
            h.kbd.tap("enter", 100)
            time.sleep(0.36)
        print("win dialogue advanced", flush=True)
    except Exception as exc:
        print("dialogue advance failed:", exc, flush=True)
        for _ in range(20):
            h.kbd.tap("enter", 100); time.sleep(0.36)
    time.sleep(0.6)

    # 4) verify via the bridge grid: the solid block in front of the door is gone
    st = bridge.read_state()
    print("room after:", st.get("room") if st else None, "player:", st.get("player") if st else None, flush=True)
    # 5) go through doorA (right edge)
    for k in range(3):
        go_to(*DOOR_A, timeout=10.0, label="doorA")
        time.sleep(1.2)
        st = bridge.read_state()
        room = st.get("room") if st else None
        print("  room now:", room, flush=True)
        if room and room != "room_forest_puzzle1":
            print("DONE: left the puzzle room ->", room, flush=True)
            h.append_memory("[harness] 花色谜题由脚本 solver 解出（重置→♠→♦→♠→交换），已从 puzzle1 进入 %s" % room)
            return 0
    print("did not leave the room (spikes still shut?)", flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())

