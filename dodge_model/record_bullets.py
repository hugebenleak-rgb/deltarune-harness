"""Passive recorder for live bullet patterns from the game bridge.

Polls game_harness/runtime/bullets.txt (~30 Hz, written by the injected GML every
game frame while a dodge heart exists) and appends every fresh frame to
dodge_model/data/battles_<YYYYMMDD>.jsonl.

Read-only: never touches the game window, keys, or the play agent -> does not
interfere with a running run-agent.

Run:  python dodge_model/record_bullets.py [--out dodge_model/data]
Stop: Ctrl+C / kill the process.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BULLETS = os.path.join(ROOT, "game_harness", "runtime", "bullets.txt")


def parse(lines):
    st = {"room": "", "soul": None, "walls": [], "bullets": []}
    if not lines or not lines[-1].startswith("end"):
        return None
    for line in lines:
        if line.startswith("room="):
            st["room"] = line[5:].strip()
        elif line.startswith("soul="):
            a = line[5:].split(",")
            if len(a) >= 7:
                st["soul"] = [float(v) for v in a[0:7]]
        elif line.startswith("wall="):
            a = line[5:].split(",")
            if len(a) >= 4:
                st["walls"].append([float(v) for v in a[0:4]])
        elif line.startswith("bl="):
            a = line[3:].split(",")
            if len(a) >= 9:
                bb = {"object": a[0], "bbox": [float(v) for v in a[3:7]],
                      "hs": float(a[7]), "vs": float(a[8])}
                if len(a) >= 11:
                    bb["mdx"] = float(a[9]); bb["mdy"] = float(a[10])
                if len(a) >= 12:
                    bb["dmg"] = int(float(a[11])) != 0
                st["bullets"].append(bb)
        elif line.startswith("box="):
            # v17+: the actual movement box of chain attacks (obj_nonsolid_growtangle).
            # 2026-12-24 19:42 wavechain: box=[748,y,854,y+66] — a 106x66 box that MOVES
            # vertically; the old CHAIN_BOX constant (118x210) was only a bounding range of
            # the heart over a whole wave -> strict offline eval must use the recorded box.
            a = line[4:].split(",")
            if len(a) >= 4:
                st["box"] = [float(v) for v in a[0:4]]
        elif line.startswith("dmg="):
            pass
    if st["soul"] is None:
        return None
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "data"))
    ap.add_argument("--max-age", type=float, default=0.35)
    ap.add_argument("--sleep", type=float, default=0.022)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "battles_%s.jsonl" % time.strftime("%Y%m%d"))
    seen_mtime = 0.0
    frames = 0
    battles = 0
    in_battle = False
    last_t = 0.0
    print("recording ->", out_path, flush=True)
    while True:
        try:
            if os.path.exists(BULLETS):
                m = os.path.getmtime(BULLETS)
                age = time.time() - m
                if m != seen_mtime and age <= args.max_age:
                    lines = open(BULLETS, encoding="utf-8", errors="replace").read().splitlines()
                    st = parse(lines)
                    if st is None:
                        # torn write (no `end` line): do NOT mark this mtime as seen — retry
                        # on the next poll (4 ms later) instead of dropping the frame.  A
                        # dropped frame broke the recorder's 1:1 frame mapping (strict eval).
                        time.sleep(0.004)
                        continue
                    seen_mtime = m
                    if st is not None:
                        t = time.time()
                        gap = t - last_t if last_t else 0.0
                        last_t = t
                        if not in_battle or gap > 1.5:
                            in_battle = True
                            battles += 1
                            st["battle_start"] = True
                        st["t"] = round(t, 4)
                        st["gap_s"] = round(gap, 3)
                        with open(out_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps(st, ensure_ascii=False) + "\n")
                        frames += 1
                        if frames % 300 == 1:
                            print("frames=%d battles=%d room=%s bullets=%d" % (frames, battles, st["room"], len(st["bullets"])), flush=True)
                elif age > 0.6:
                    in_battle = False
        except Exception as e:  # keep the recorder alive
            print("rec err:", e, flush=True)
        time.sleep(args.sleep)


if __name__ == "__main__":
    sys.exit(main())
