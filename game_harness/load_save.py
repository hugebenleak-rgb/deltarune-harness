"""Load the latest save after the game has been launched (server 2026-12-24).

Flow (Deltarune 1.41 launcher):
  1. launcher chapter-select: cursor starts on 第5章 → press UP x6 (clamps at 第1章)
     → ENTER ("游玩" on 第1章) — the chapter-1 game boots (room_legend ...).
  2. chapter-1 intro: ENTER through room_legend / PLACE_LOGO until PLACE_MENU
     (the in-game file select).
  3. file select: DOWN + ENTER + ENTER → the save loads (room_cc*).

State-driven: works from any directory, survives lost keys (it keeps pressing as long
as the launcher/intro is on screen).  Used by control_ui.py's "启动游戏并读档" button.

    python game_harness/load_save.py [run_id]
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness.harness import GameHarness  # noqa: E402
from game_harness import bridge  # noqa: E402

CH1_ROOMS = ("room_legend", "PLACE_LOGO", "PLACE_MENU")


def main() -> int:
    run_id = sys.argv[1] if len(sys.argv) > 1 else "run_play"
    h = GameHarness(run_id=run_id)
    win = h.ensure_window(auto_launch=False)
    h.focus()
    time.sleep(0.5)
    st = bridge.read_state() or {}
    room = str(st.get("room") or "")
    in_ch1 = room.startswith("room_cc") or room in CH1_ROOMS
    if in_ch1:
        print("already in chapter 1:", room, flush=True)
    else:
        # launcher chapter-select (cursor may be anywhere): clamp to the top = 第1章
        time.sleep(2.5)
        h.kbd.tap("up", 90)
        for _ in range(5):
            time.sleep(0.28)
            h.kbd.tap("up", 90)
        time.sleep(0.4)
        h.kbd.tap("enter", 120)
        print("chapter select: up x6 + enter (第1章 游玩)", flush=True)
    t0 = time.time()
    last = None
    loaded = False
    last_enter = 0.0
    while time.time() - t0 < 210:
        time.sleep(1.2)
        s = bridge.read_state() or {}
        r = str(s.get("room") or "")
        if r and r != last:
            print("%5.0fs room=%s plot=%s" % (time.time() - t0, r, s.get("plot")), flush=True)
            last = r
        if r == "PLACE_MENU" and not loaded:
            loaded = True
            time.sleep(0.8)
            h.kbd.tap("down", 100)
            time.sleep(0.6)
            h.kbd.tap("enter", 120)
            time.sleep(1.4)
            h.kbd.tap("enter", 130)
            print("file select: down+enter+enter", flush=True)
            continue
        if loaded and r.startswith("room_cc"):
            print("loaded:", r, "plot", s.get("plot"), "player", s.get("player"), flush=True)
            return 0
        if (not loaded) and (r == "" or r in ("room_legend", "PLACE_LOGO")) and time.time() - last_enter > 3.5:
            # intro / logo: ENTER to skip; (before the chapter game writes state, r == "")
            last_enter = time.time()
            h.kbd.tap("enter", 120)
    print("timeout; last", last, flush=True)
    return 1


if __name__ == "__main__":
    sys.exit(main())
