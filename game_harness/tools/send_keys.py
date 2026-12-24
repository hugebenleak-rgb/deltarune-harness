"""Send keys to the DELTARUNE window on this machine (handy for driving the launcher).

    python game_harness/tools/send_keys.py down 3
    python game_harness/tools/send_keys.py enter 1 --focus
    python game_harness/tools/send_keys.py right 1 --hold 400 --focus
Keys are sent with the harness's KeyboardController (SendInput scan codes); the
DELTARUNE window is activated first when --focus is given.
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness.win_backend import KeyboardController, find_game_window, activate_window  # noqa: E402


def main():
    argv = sys.argv[1:]
    key = "enter"
    rep = 1
    hold = 90
    focus = False
    pos = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--focus":
            focus = True
        elif a == "--hold" and i + 1 < len(argv):
            hold = int(argv[i + 1]); i += 1
        else:
            pos.append(a)
        i += 1
    if len(pos) >= 1:
        key = pos[0]
    if len(pos) >= 2:
        rep = int(pos[1])
    win = find_game_window("DELTARUNE")
    if win is None:
        print("game window not found")
        return 2
    if focus:
        try:
            activate_window(win.hwnd)
        except Exception as exc:
            print("activate failed:", exc)
        time.sleep(0.4)
    k = KeyboardController()
    for _ in range(rep):
        k.tap(key, hold_ms=hold)
        time.sleep(0.28)
    print("sent", key, "x", rep, "to", win.title, "(pid %s hwnd %s)" % (win.pid, win.hwnd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
