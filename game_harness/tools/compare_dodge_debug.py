"""Compare the live daemon's dodge decisions (runtime/dodge_debug.jsonl, HARNESS_DODGE_DEBUG=1)
against the recorded battle frames and against the offline planner on the SAME state.

Questions answered:
  1. does the planner reproduce the daemon's keys on the daemon's own state?
     (if not -> the live process runs different code / an exception path)
  2. how stale / offset is the daemon's state vs the recorded game frame?
     (if the daemon is 1-2 frames behind and the recorded trajectory hugs the border,
      the lookahead/capture is the problem, not the planner)

Run: python game_harness/tools/compare_dodge_debug.py [seg_index ...]
"""
from __future__ import annotations
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from game_harness import battle  # noqa: E402
from game_harness.tools import eval_king_dodge as ev  # noqa: E402
from game_harness.tools import eval_king_dodge_strict as evs  # noqa: E402

DEBUG = os.path.join(ROOT, "game_harness", "runtime", "dodge_debug.jsonl")


def load_debug():
    rows = []
    if not os.path.exists(DEBUG):
        return rows
    for line in open(DEBUG, encoding="utf-8", errors="replace"):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            pass
    return rows


def seg_state_from_debug(d):
    """The daemon's planner state reconstructed from its debug line."""
    bl = []
    for b in d.get("b") or []:
        nm, bb, hs, vs, mdx, mdy = b[0], b[1], b[2], b[3], b[4], b[5]
        bl.append({"object": nm, "bbox": bb, "hs": hs or 0.0, "vs": vs or 0.0,
                   "mdx": mdx or 0.0, "mdy": mdy or 0.0, "dmg": True})
    return {"soul": {"bbox": d.get("soul"), "speed": 4.0}, "walls": [d["walls"]] if d.get("walls") else [],
            "box": d.get("box"), "bullets": bl}


def main():
    segs = ev.load_segments()
    dbg = load_debug()
    want = [int(a) for a in sys.argv[1:]] or list(range(80, len(segs)))
    print("debug lines:", len(dbg))
    for si in want:
        if si >= len(segs):
            continue
        seg = segs[si]
        t0, t1 = seg[0]["t"] - 0.5, seg[-1]["t"] + 0.5
        rows = [d for d in dbg if t0 <= d.get("t", 0) <= t1]
        if not rows:
            print("seg", si, "no debug lines in", round(t0, 1), round(t1, 1))
            continue
        # match by soul bbox
        rec = {tuple(round(float(v), 1) for v in r["soul"][2:6]): (f, r) for f, r in enumerate(seg)}
        boxes = evs.infer_boxes(seg)
        same_keys = 0
        diff = []
        for d in rows:
            key = tuple(round(float(v), 1) for v in (d.get("soul") or []))
            hit = rec.get(key)
            if hit is None:
                continue
            f, r = hit
            k1 = list(d.get("keys") or [])
            # offline planner on the RECORDED frame (full bullet list; mdx/mdy from the
            # daemon's own bridge read when the bbox matches, so both see the same data)
            dbg_map = {}
            for b in d.get("b") or []:
                dbg_map[tuple(round(float(v), 1) for v in b[1])] = b
            bl = []
            for b in r.get("bullets") or []:
                nm = b["object"]
                k = tuple(round(float(v), 1) for v in b["bbox"])
                db = dbg_map.get(k)
                bl.append({"object": nm, "bbox": b["bbox"], "hs": float(b.get("hs") or 0.0),
                           "vs": float(b.get("vs") or 0.0),
                           "mdx": 0.0 if db is None else float(db[4] or 0.0),
                           "mdy": 0.0 if db is None else float(db[5] or 0.0),
                           "dmg": nm in battle.DAMAGING_BY_NAME if hasattr(battle, "DAMAGING_BY_NAME")
                                  else nm in ev.DAMAGING})
            walls = r.get("walls") or []
            st = {"soul": {"bbox": [float(v) for v in r["soul"][2:6]], "speed": 4.0},
                  "walls": walls, "box": None if walls else list(boxes[f][0]), "bullets": bl}
            k2 = battle.compute_dodge_keys_bridge(st, None)
            if sorted(k1) == sorted(k2 or []):
                same_keys += 1
            else:
                diff.append((f, k1, k2))
        print("seg %d: frames %d, debug matches %d, planner==daemon %d, diff %d"
              % (si, len(seg), len(rows), same_keys, len(diff)))
        for x in diff[:8]:
            print("   f=%d daemon=%r planner_on_same_state=%r" % x)
        # timing: how the debug soul bbox lines up with the recorded frames
        d0 = rows[0]
        print("   first debug soul %r vs record f0 %r; last debug soul %r vs record fN %r"
              % (d0.get("soul"), seg[0]["soul"][2:6], rows[-1].get("soul"), seg[-1]["soul"][2:6]))


if __name__ == "__main__":
    main()
