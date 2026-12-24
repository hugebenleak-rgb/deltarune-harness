"""Independent battle watcher (read-only): grab the game window a few times per second,
log battle-phase transitions and save dodge-box frames as evidence.

Run alongside `python -m game_harness run-agent ...`:
    python game_harness/tools/watch_battle.py --seconds 300 --out-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from game_harness import battle  # noqa: E402
from game_harness.win_backend import capture_window_client, find_game_window  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=120.0)
    ap.add_argument("--every", type=float, default=0.25, help="seconds between grabs")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "game_harness", "runs", "watch"))
    ap.add_argument("--save-every", type=int, default=2, help="save every Nth dodge frame")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    win = find_game_window("DELTARUNE")
    if win is None:
        print("game window not found", flush=True)
        return 1

    t0 = time.time()
    last_phase = None
    timeline = []
    dodge_frames = 0
    souls = []
    n = 0
    while (time.time() - t0) < args.seconds:
        loop_t = time.time()
        try:
            img = capture_window_client(win.hwnd)
        except Exception as exc:
            print(json.dumps({"t": round(time.time() - t0, 2), "error": str(exc)}), flush=True)
            time.sleep(1.0)
            win = find_game_window("DELTARUNE") or win
            continue
        st = battle.inspect_battle_state(img)
        phase = st["phase"]
        if phase != last_phase:
            last_phase = phase
            rec = {"t": round(time.time() - t0, 2), "phase": phase, "in_battle": st["in_battle"], "dodge_box": st["dodge_box"]}
            timeline.append(rec)
            print(json.dumps(rec, ensure_ascii=False), flush=True)
        if phase == "dodge_box" and st["dodge_box"]:
            arr, _ = battle._to_small_rgb(img)
            soul = battle.find_red_soul(arr, tuple(st["dodge_box"]))
            souls.append({"t": round(time.time() - t0, 2), "soul": soul})
            if n % max(1, args.save_every) == 0:
                img.save(os.path.join(args.out_dir, f"dodge_{dodge_frames:04d}.png"))
                dodge_frames += 1
            n += 1
        else:
            n = 0
        remain = args.every - (time.time() - loop_t)
        if remain > 0:
            time.sleep(remain)

    summary = {"elapsed_s": round(time.time() - t0, 1), "timeline": timeline, "dodge_frames_saved": dodge_frames, "souls": souls}
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({"elapsed_s": summary["elapsed_s"], "dodge_frames_saved": dodge_frames, "phases": [r["phase"] for r in timeline]}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
