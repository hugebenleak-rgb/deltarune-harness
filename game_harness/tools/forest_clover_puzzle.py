"""Scripted solver for room_forest_area3 (the clover / second suit puzzle).

Mechanic (from exported GML, obj_cloverpuzzle_event_Create_0 / Step_0):
  obj_suitspuzz at (500,440), max_suit=3, drawclue=0, sol[] = 9,9,9.
  Win condition (obj_cloverpuzzle_event Step):
      puzzle.suit[0] == 4 && puzzle.suit[1] == 1 && puzzle.suit[2] == 2
  -> destroys blockn (the solid block at 520,280), sets flag[234]=1.
  Buttons (obj_suitspuzz_button, type assigned by instance order):
      type 0 (left, 460)  -> fill next slot with 1 (spade)
      type 1 (middle, 540) -> fill next slot with 2 (diamond)
      type 2 (right, 620)  -> swap all: 1<->3, 2<->4   (shows a heart icon)
      IMPORTANT: only the two fill buttons reset when the row is full
      (cur_s == 3 -> event_user(0)); the swap button never resets.
  Target [4,1,2] = [heart, spade, diamond], reachable as:
      diamond(fill) -> swap -> spade(fill) -> diamond(fill)
  The sign in this room is just Lancer's rant ("no clubs!" is the only hint).

Live calibration (2026-12-23): instance order here is left=type0, mid=type1,
right=type2 (same as room_forest_puzzle1), and the on-screen input row can be
read back at world (500+40i, 480); camera = clamp(player.x + 17.5 - 320,
0, room_w-640), clamp(player.y - 240, 0, room_h-480).

Run instead of the play job (both use the keyboard):
  python game_harness/tools/forest_clover_puzzle.py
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
from game_harness.perception import analyze_frame  # noqa: E402
from game_harness.puzzles import game_view  # noqa: E402
from game_harness.win_backend import capture_window_client  # noqa: E402

VIEW_W, VIEW_H = 640, 480
ROOM_W, ROOM_H = 1340, 720
BTN_CX = {"left": 475.5, "mid": 555.5, "right": 635.5}
STAND_Y = 554.0
FEET_CX, FEET_CY = 18.5, 63.5
ROW_X0, ROW_Y0 = 500, 480
CAM_CX = 17.5  # camera centres on player.x + ~17.5


def read_row(img, st) -> list:
    """Non-white fraction of the 3 input cells (camera-follows-player)."""
    view = game_view(img)
    px = float(st["player"][0])
    py = float(st["player"][1])
    cam_x = min(max(px + CAM_CX - VIEW_W / 2.0, 0.0), ROOM_W - VIEW_W)
    cam_y = min(max(py - VIEW_H / 2.0, 0.0), ROOM_H - VIEW_H)
    out = []
    for i in range(3):
        x0 = int(ROW_X0 + i * 40 - cam_x) - 1
        y0 = int(ROW_Y0 - cam_y) + 2
        x1, y1 = x0 + 39, y0 + 37
        if x0 < 0 or y0 < 0 or x1 > view.shape[1] or y1 > view.shape[0]:
            out.append(-1.0)
            continue
        cell = view[y0:y1, x0:x1].astype(np.float32)
        br = cell.mean(axis=2)
        sat = cell.max(axis=2) - cell.min(axis=2)
        out.append(round(float(((br < 200) | (sat > 60)).mean()), 3))
    return out


def filled(row) -> list:
    return [v > 0.30 for v in row]


def blocked_segment(st) -> str:
    grid = st.get("grid") or []
    rows = grid if isinstance(grid, list) else str(grid).splitlines()
    try:
        return "".join(rows[r][24:32] for r in (14, 15))
    except Exception:
        return ""


def main() -> int:
    h = GameHarness(run_id="run_play")
    win = h.ensure_window(auto_launch=False)
    h.focus()
    time.sleep(0.5)

    def shot():
        img = capture_window_client(win.hwnd)
        st = bridge.read_state()
        return img, st, read_row(img, st)

    # close any open dialogue (the sign rant) so movement works
    for _ in range(80):
        img = capture_window_client(win.hwnd)
        _arr, m = analyze_frame(img)
        if str(m.get("screen_hint") or "") != "dialogue_box":
            break
        h.kbd.tap("enter", 90)
        time.sleep(0.32)
    else:
        print("FAILED to close dialogue; abort", flush=True)
        return 1

    st = bridge.read_state()
    if not st or st.get("room") != "room_forest_area3":
        print("unexpected room:", st.get("room") if st else None, "abort", flush=True)
        return 1
    print("room:", st.get("room"), "plot:", st.get("plot"), "player:", st.get("player"), flush=True)
    seg0 = blocked_segment(st)
    print("block cells before:", repr(seg0), flush=True)

    def go_world(wx, wy, timeout=10.0, label=""):
        solver = GoToSolver(
            capture_fn=lambda: capture_window_client(win.hwnd),
            kbd=h.kbd,
            log_fn=lambda m: None,
        )
        res = solver.run(0.5, 0.5, timeout_s=timeout, target_world=(wx, wy))
        time.sleep(0.2)
        print("  go_to %-6s (%5.1f,%5.1f): %s %.1fs" % (label, wx, wy, res.get("reason"), res.get("elapsed_s") or 0), flush=True)
        return res

    def press(btn):
        bx = BTN_CX[btn]
        go_world(bx - 9.5 + FEET_CX, STAND_Y + FEET_CY, label=btn)
        stt = bridge.read_state()
        h.kbd.tap("up", 80)
        time.sleep(0.16)
        h.kbd.tap("enter", 90)
        time.sleep(0.65)
        img, stt, row = shot()
        print("  press %-6s @%s row=%s filled=%s" % (btn, (stt or {}).get("player"), row, filled(row)), flush=True)
        return img, stt, row

    img, st, row = shot()
    print("start row:", row, "filled:", filled(row), flush=True)

    # ensure the row is empty: pressing a FILL button cycles fill->...->full->reset
    for _ in range(6):
        if not any(filled(row)):
            break
        img, st, row = press("left")
    if any(filled(row)):
        print("FAILED to clear the row:", row, "abort", flush=True)
        return 1
    print("row cleared:", read_row(img, st), flush=True)

    # known mapping (live-calibrated): mid=diamond(fill 2), right=swap, left=spade(fill 1)
    # target [4,1,2] = heart, spade, diamond
    def try_sequence(seq, label):
        for b in seq:
            img, st, row = press(b)
        time.sleep(2.2)
        stt = bridge.read_state()
        seg = blocked_segment(stt)
        print("sequence %s %s -> block cells %r" % (label, seq, seg), flush=True)
        return seg != seg0

    candidates = [
        (("mid", "right", "left", "mid"), "A(mid=♦,right=swap,left=♠)"),
        (("mid", "left", "right", "mid"), "B(left=swap,right=♠)"),
    ]
    ok = False
    for seq, label in candidates:
        print("trying", label, seq, flush=True)
        ok = try_sequence(seq, label)
        if ok:
            print("SOLVED with", label, flush=True)
            break
        # clear the wrong (full or partial) row before the next attempt
        for _ in range(6):
            img, st, row = shot()
            if not any(filled(row)):
                break
            img, st, row = press("left")
        time.sleep(0.3)
    if not ok:
        print("puzzle not solved", flush=True)
        return 1

    time.sleep(0.8)
    st = bridge.read_state()
    print("room after:", st.get("room"), "player:", st.get("player"), flush=True)
    img, st, row = shot()
    img.save(os.path.join(ROOT, "game_harness", "runs", "run_play", "clover_solved.png"))
    h.append_memory(
        "[harness] area3 三叶草/花色谜题由脚本 solver 解出：三个按钮从左到右 = ♠(填1) / ♦(填2) / 交换(♥图标)，"
        "解 = ♦→交换→♠→♦（得到 [♥,♠,♦]，对应 GML 的 [4,1,2]）；注意**只有填充键会在满格时重置，交换键不会**。"
        "解完会炸掉 (520,280) 的方块，再往北走到 y<=80 触发 Lancer 剧情（plot→75）。房间告示牌只是 Lancer 抱怨，没有谜面。"
    )
    h.append_memory("[harness] 已解出 area3 谜题，仍在 room_forest_area3；下一步往北 (520,80) 触发剧情。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
