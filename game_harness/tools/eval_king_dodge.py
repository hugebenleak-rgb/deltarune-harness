"""Offline A/B evaluation of the King dodge planner on the recorded battle data.

Replays every recorded King segment (room_cc_kingbattle) with our own simulated soul:
the planner (old v1 vs new roll-out v18) is asked every frame on the *recorded* bullets
and the soul moves 4 px/frame with the returned keys, clamped to the box.  Collisions are
checked against the next recorded frame's bullet bboxes.

Damage model (data.win object parent dump + user confirmation 2026-12-24):
  * hurt:  obj_regularbullet, obj_regularbullet_permanent, obj_skychain, obj_fadechain,
           obj_growtangle_bouncer (border ring only, thickness BORDER_T)
  * visual only: obj_chainpiece, obj_wavechain, obj_finalchain, obj_chainking
Metrics per segment: hit EVENTS (with 30-frame i-frames), collision frames, and for the
bouncer segment the min / median distance of the soul from the box border.

Run: python game_harness/tools/eval_king_dodge.py
"""
from __future__ import annotations
import glob
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from game_harness import battle  # noqa: E402

CHAIN_BOX = (741.0, 72.0, 859.0, 282.0)
DAMAGING = {"obj_regularbullet", "obj_regularbullet_permanent", "obj_skychain", "obj_fadechain",
            "obj_growtangle_bouncer"}
BORDER = {"obj_growtangle_bouncer"}
BORDER_T = 20.0  # keep in sync with battle.BORDER_THICKNESS
FRAME_T = 12.0   # big obj_regularbullet_permanent = finalchain spike frame (battle.FRAME_THICKNESS)


def _is_frame(nm, bb):
    """big permanent = finalchain spike frame (mask = box frame, hollow) -> border ring."""
    return nm == "obj_regularbullet_permanent" and (bb[2] - bb[0]) * (bb[3] - bb[1]) > 3.0 * 15.0 * 15.0


def _with_velocity(prev_bullets, cur_bullets):
    """controller-moved bullets report hs=vs=0; estimate mdx/mdy from the previous frame."""
    out = []
    for b in cur_bullets:
        hs, vs = float(b.get("hs", 0.0)), float(b.get("vs", 0.0))
        bb = b["bbox"]
        if abs(hs) < 1e-6 and abs(vs) < 1e-6:
            cx, cy = (bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5
            best, bd = None, 1e18
            for p in prev_bullets or []:
                if p["object"] != b["object"]:
                    continue
                pb = p["bbox"]
                d = ((pb[0] + pb[2]) * 0.5 - cx) ** 2 + ((pb[1] + pb[3]) * 0.5 - cy) ** 2
                if d < bd:
                    bd, best = d, pb
            if best is not None and bd < 40.0 ** 2:
                hs = ((bb[0] + bb[2]) - (best[0] + best[2])) * 0.5
                vs = ((bb[1] + bb[3]) - (best[1] + best[3])) * 0.5
        out.append({"object": b["object"], "bbox": bb, "hs": hs, "vs": vs})
    return out


def load_segments():
    frames = []
    for path in sorted(glob.glob(os.path.join(ROOT, "dodge_model", "data", "battles_*.jsonl"))):
        for line in open(path, encoding="utf-8", errors="replace"):
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("room") != "room_cc_kingbattle" or r.get("soul") is None:
                continue
            frames.append(r)
    segs, cur, last_t = [], None, 0.0
    for r in frames:
        if cur is None or r.get("battle_start") or (r.get("t", 0) - last_t) > 1.5:
            cur = []
            segs.append(cur)
        cur.append(r)
        last_t = r.get("t", last_t)
    return segs


def ring_dist(soul, box):
    sl, st_, sr, sb = soul
    x0, y0, x1, y1 = box
    return min(sl - x0, x1 - sr, st_ - y0, y1 - sb)


def ring_touch(soul, bb, T):
    """True when the soul bbox overlaps the T-px border strip of the box `bb`.

    (ring_dist alone is negative when the soul is OUTSIDE the bbox — must not count.)
    """
    sl, st_, sr, sb = soul
    x0, y0, x1, y1 = bb
    if not (x0 < sr and x1 > sl and y0 < sb and y1 > st_):
        return False  # no overlap with the frame at all
    inside_safe = (sl >= x0 + T and sr <= x1 - T and st_ >= y0 + T and sb <= y1 - T)
    return not inside_safe


def simulate(seg, planner, iframes=30, border_T=BORDER_T):
    s0 = seg[0]["soul"]
    soul = [float(v) for v in s0[2:6]]
    speed = float(s0[6]) if len(s0) > 6 else 4.0
    if speed <= 0.1:
        speed = 4.0
    bw_ = soul[2] - soul[0]
    bh_ = soul[3] - soul[1]
    prev = []
    hit_events = 0
    last_hit = -999
    coll_frames = 0
    ring_vals = []
    for f in range(len(seg) - 1):
        r, rn = seg[f], seg[f + 1]
        walls = r.get("walls") or []
        box = walls[0] if walls else CHAIN_BOX
        x0, y0, x1, y1 = [float(v) for v in box]
        lim = max(6.0, 0.09 * min(x1 - x0, y1 - y0))
        st = {"soul": {"bbox": list(soul), "x": soul[0], "y": soul[1], "speed": speed},
              "walls": walls, "box": None if walls else CHAIN_BOX,
              "bullets": _with_velocity(
                  [{"object": b["object"], "bbox": b["bbox"], "hs": b.get("hs", 0.0),
                    "vs": b.get("vs", 0.0)} for b in (seg[f - 1].get("bullets") or [])] if f > 0 else [],
                  [{"object": b["object"], "bbox": b["bbox"], "hs": b.get("hs", 0.0),
                    "vs": b.get("vs", 0.0)} for b in r.get("bullets") or []])}
        keys = planner(st, None, prev_keys=prev)
        prev = keys
        dx = (1 if "right" in keys else 0) - (1 if "left" in keys else 0)
        dy = (1 if "down" in keys else 0) - (1 if "up" in keys else 0)
        k = 0.7071 if (dx and dy) else 1.0
        scx = (soul[0] + soul[2]) * 0.5 + dx * k * speed
        scy = (soul[1] + soul[3]) * 0.5 + dy * k * speed
        scx = min(max(scx, x0 + lim), x1 - lim)
        scy = min(max(scy, y0 + lim), y1 - lim)
        soul = [scx - bw_ * 0.5, scy - bh_ * 0.5, scx + bw_ * 0.5, scy + bh_ * 0.5]
        hit = False
        for b in rn.get("bullets") or []:
            nm = b["object"]
            if nm not in DAMAGING:
                continue
            bb = b["bbox"]
            if nm in BORDER:
                rd = ring_dist(soul, bb)
                ring_vals.append(rd)
                if ring_touch(soul, bb, border_T):
                    hit = True
            elif _is_frame(nm, bb):
                rd = ring_dist(soul, bb)
                ring_vals.append(rd)
                if ring_touch(soul, bb, FRAME_T):
                    hit = True
            else:
                if bb[0] < soul[2] and bb[2] > soul[0] and bb[1] < soul[3] and bb[3] > soul[1]:
                    hit = True
        if hit:
            coll_frames += 1
            if f - last_hit >= iframes:
                hit_events += 1
                last_hit = f
    out = {"hits": hit_events, "frames": len(seg), "hit_frames": coll_frames}
    if ring_vals:
        ring_vals_sorted = sorted(ring_vals)
        out["ring_min"] = round(min(ring_vals), 1)
        out["ring_median"] = round(ring_vals_sorted[len(ring_vals_sorted) // 2], 1)
        out["ring_near_frac"] = round(sum(1 for v in ring_vals if v < 14.0) / len(ring_vals), 2)
    return out


PATTERNS = [
    (59, "spades sparse (atk1)"), (57, "spades dense (atk9)"), (63, "wavechain (atk2/5/10)"),
    (61, "skychain sparse (atk3)"), (55, "skychain dense (atk7)"), (54, "finalchain (atk6/11)"),
    (62, "bouncer (atk4/8)"), (53, "wavechain B"), (60, "wavechain C"),
]


def main():
    segs = load_segments()
    print("segments:", len(segs))
    print("%-26s %-22s %-24s" % ("pattern", "OLD v1 planner", "NEW v18 roll-out"))
    tot_old = tot_new = 0
    for si, name in PATTERNS:
        if si >= len(segs):
            continue
        seg = segs[si]
        a = simulate(seg, battle.compute_dodge_keys_bridge_v1)
        b = simulate(seg, battle.compute_dodge_keys_bridge)
        tot_old += a["hits"]
        tot_new += b["hits"]

        def fmt(d):
            s = "hits %d/%df" % (d["hits"], d["frames"])
            if "ring_median" in d:
                s += " ring med %s min %s near %.0f%%" % (d["ring_median"], d["ring_min"], 100 * d["ring_near_frac"])
            return s
        print("%-26s %-22s %-24s" % ("%d %s" % (si, name), fmt(a), fmt(b)))
    print("TOTAL hit events: old %d -> new %d" % (tot_old, tot_new))


if __name__ == "__main__":
    main()
