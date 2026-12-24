"""STRICT offline evaluation of the King dodge planner against recorded battles.

Why a second evaluator: `eval_king_dodge.py` used a normalised diagonal (0.7071 per
axis) and a looser clamp, so its simulated heart was slower than the real game's
(4 px/frame/axis on a diagonal) and could sit in places the game does not allow.  The
live 19:23 bouncer wave showed the real heart OVERSHOOTING to the box corner and
getting squeezed (ring median 8, min 3) while that sim promised ring median 42 — so the
old sim was not strict enough.  This script reproduces the game physics:

  * movement: px = +/-4, py = +/-4 PER AXIS when a direction is held (the game does NOT
    normalise diagonals: diagonal = 5.66 px/frame total);
  * clamp: the heart bbox is clamped inside the movement box as the game does it
    (measured margins: solid obj_growtangle L/T=6, R/B=5; final-chain frame 4/4/3/3;
    wave/sky chain box 7/7 — inferred from the recorded heart's extents);
  * bullets move with the bridge's hspeed/vspeed, or (hs=vs=0) with their recorded
    per-frame displacement (what the bridge exports as mdx/mdy);
  * damage model: regular/skychain/fadechain = bbox overlap; bouncer = bbox within 16 px
    of the bouncer box edge (spike sprites are 13 px, drawn 3 px inside the edge);
    final-chain frame = bbox within 7 px of the frame edge (the mask is the box outline);
  * a hit gives 30 frames of invincibility; both hit EVENTS and hit FRAMES are reported.

Run: python game_harness/tools/eval_king_dodge_strict.py [seg ...]
"""
from __future__ import annotations
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from game_harness import battle  # noqa: E402
from game_harness.tools import eval_king_dodge as ev  # noqa: E402

DAMAGING = {"obj_regularbullet", "obj_regularbullet_permanent", "obj_skychain", "obj_fadechain",
            "obj_growtangle_bouncer"}
FRAME = {"obj_regularbullet_permanent"}
SPIKE_REACH = 16.0     # bouncer: spike 13 px drawn 3 px inside the edge
FRAME_REACH = 7.0      # final-chain frame: mask = box outline (a few px at 2x)


def _is_frame_bullet(b):
    return (b["object"] in FRAME and (b["bbox"][2] - b["bbox"][0]) > 60
            and (b["bbox"][3] - b["bbox"][1]) > 60)


def infer_boxes(seg):
    """Per-frame clamp box (x0,y0,x1,y1) + margins for the recorded segment."""
    out = []
    chain_ext = [1e9, 1e9, -1e9, -1e9]
    for r in seg:
        for b in r.get("bullets") or []:
            if _is_frame_bullet(b):
                bb = b["bbox"]
                chain_ext = [min(chain_ext[0], bb[0]), min(chain_ext[1], bb[1]),
                             max(chain_ext[2], bb[2]), max(chain_ext[3], bb[3])]
    for r in seg:
        walls = r.get("walls") or []
        fr = [b["bbox"] for b in (r.get("bullets") or []) if _is_frame_bullet(b)]
        if walls:
            out.append((walls[0], (6.0, 6.0, 5.0, 5.0)))
        elif r.get("box"):
            # the real movement box (obj_nonsolid_growtangle) recorded from the bridge:
            # e.g. wavechain 106x66 that MOVES vertically — clamp = [l+5, r-22] on
            # obj_heart.x -> bbox margins 7/7/5/5 (nonsolid growtangle Step_2).
            out.append((list(r["box"]), (7.0, 7.0, 5.0, 5.0)))
        elif fr:
            # final chain: the frame IS the movement box (obj_nonsolid_growtangle with
            # spr_battlebg_1, spike = permanent*0.96); measured margins 4/4/3/3
            out.append((fr[0], (4.0, 4.0, 3.0, 3.0)))
        else:
            sl, st_, sr, sb = r["soul"][2:6]
            chain_ext = [min(chain_ext[0], sl), min(chain_ext[1], st_),
                         max(chain_ext[2], sr), max(chain_ext[3], sb)]
            out.append((None, (7.0, 7.0, 5.0, 5.0)))
    # chain box: from the recorded heart extents (bbox = [x+2, x+17]); clamp bbox in
    # [l+7, r-5] x [t+7, b-5] => l = min_left-7, r = max_right+5, ...
    l = chain_ext[0] - 7.0
    r = chain_ext[2] + 5.0
    t = chain_ext[1] - 7.0
    b = chain_ext[3] + 5.0
    box = (l, t, r, b)
    return [(bx if bx is not None else box, m) for bx, m in out]


def _bullets_state(r, prev_r):
    """Bullets as the live bridge sees them (dmg flag + hs/vs or mdx/mdy)."""
    out = []
    for b in r.get("bullets") or []:
        nm = b["object"]
        dmg = b.get("dmg") if b.get("dmg") is not None else (nm in DAMAGING)
        hs = float(b.get("hs") or 0.0)
        vs = float(b.get("vs") or 0.0)
        if abs(hs) < 1e-6 and abs(vs) < 1e-6 and "mdx" in b and "mdy" in b and (b.get("mdx") or b.get("mdy")):
            hs = float(b.get("mdx") or 0.0)
            vs = float(b.get("mdy") or 0.0)
        elif abs(hs) < 1e-6 and abs(vs) < 1e-6:
            if dmg:
                # controller-moved: the bridge exports the real displacement (mdx/mdy);
                # estimate it from this frame and the previous one (same object, nearest)
                bb = b["bbox"]
                best = 0.0
                bd = 1e18
                for pb in (prev_r or {}).get("bullets") or []:
                    if pb["object"] != nm:
                        continue
                    pb_ = pb["bbox"]
                    d = abs((pb_[0] + pb_[2]) - (bb[0] + bb[2])) + abs((pb_[1] + pb_[3]) - (bb[1] + bb[3]))
                    if d < bd:
                        bd = d
                        best = ((bb[0] + bb[2]) - (pb_[0] + pb_[2])) * 0.5
                        bestv = ((bb[1] + bb[3]) - (pb_[1] + pb_[3])) * 0.5
                if bd < 1e17:
                    hs, vs = best, bestv
            else:
                out.append({"object": nm, "bbox": b["bbox"], "hs": 0.0, "vs": 0.0, "dmg": False})
                continue
        out.append({"object": nm, "bbox": b["bbox"], "hs": hs, "vs": vs, "dmg": dmg})
    return out


def strict_simulate(seg, planner, iframes=30):
    boxes = infer_boxes(seg)
    s0 = seg[0]["soul"]
    soul = [float(v) for v in s0[2:6]]
    speed = float(s0[6]) if len(s0) > 6 else 4.0
    if speed <= 0.1:
        speed = 4.0
    prev = []
    hit_events = 0
    last_hit = -999
    hit_frames = 0
    rings = []
    for f in range(len(seg) - 1):
        r, rn = seg[f], seg[f + 1]
        box, (ml, mt, mr, mb) = boxes[f]
        x0, y0, x1, y1 = [float(v) for v in box]
        walls = r.get("walls") or []
        bullets = _bullets_state(r, seg[f - 1] if f > 0 else None)
        st = {"soul": {"bbox": list(soul), "speed": speed}, "walls": walls,
              "box": None if walls else list(box), "bullets": bullets}
        if not walls and box is not None and f > 0 and boxes[f - 1][0] is not None:
            # the daemon estimates the box velocity from successive bridge reads; here the
            # recorded box delta is exactly that (per game frame)
            _pb = boxes[f - 1][0]
            st["box_v"] = [float(box[0]) - float(_pb[0]), float(box[1]) - float(_pb[1])]
        keys = planner(st, None, prev_keys=prev)
        prev = keys
        dx = (1 if "right" in keys else 0) - (1 if "left" in keys else 0)
        dy = (1 if "down" in keys else 0) - (1 if "up" in keys else 0)
        # GAME movement: 4 px per axis, diagonals NOT normalised
        soul = [soul[0] + dx * speed, soul[1] + dy * speed,
                soul[2] + dx * speed, soul[3] + dy * speed]
        # GAME clamp on the bbox
        if soul[0] < x0 + ml:
            soul[2] += (x0 + ml) - soul[0]; soul[0] = x0 + ml
        if soul[2] > x1 - mr:
            soul[0] -= soul[2] - (x1 - mr); soul[2] = x1 - mr
        if soul[1] < y0 + mt:
            soul[3] += (y0 + mt) - soul[1]; soul[1] = y0 + mt
        if soul[3] > y1 - mb:
            soul[1] -= soul[3] - (y1 - mb); soul[3] = y1 - mb
        sl, st_, sr, sb = soul
        hit = False
        for b in rn.get("bullets") or []:
            nm = b["object"]
            if nm not in DAMAGING:
                continue
            bb = b["bbox"]
            if nm == "obj_growtangle_bouncer" or _is_frame_bullet(b):
                rd = min(sl - bb[0], bb[2] - sr, st_ - bb[1], bb[3] - sb)
                rings.append(rd)
                if rd < (SPIKE_REACH if nm == "obj_growtangle_bouncer" else FRAME_REACH):
                    hit = True
            elif bb[0] < sr and bb[2] > sl and bb[1] < sb and bb[3] > st_:
                hit = True
        if hit:
            hit_frames += 1
            if f - last_hit >= iframes:
                hit_events += 1
                last_hit = f
    out = {"hits": hit_events, "frames": len(seg), "hit_frames": hit_frames}
    if rings:
        rs = sorted(rings)
        out["ring_min"] = round(min(rs), 1)
        out["ring_median"] = round(rs[len(rs) // 2], 1)
    return out


PATTERNS = [
    (66, "spades"), (72, "spades"), (67, "wavechain"), (73, "wavechain"), (76, "wavechain"),
    (68, "skychain"), (74, "skychain"), (78, "skychain"),
    (62, "bouncer"), (69, "bouncer"), (75, "bouncer"), (79, "bouncer"),
    (71, "finalchain"), (77, "finalchain"), (54, "finalchain"),
]


def main():
    segs = ev.load_segments()
    want = [int(a) for a in sys.argv[1:]] or [si for si, _ in PATTERNS]
    names = dict(PATTERNS)
    print("%-22s %-28s %-28s %s" % ("seg", "OLD v1", "NEW v18", "live record (hp note)"))
    for si in want:
        if si >= len(segs):
            continue
        seg = segs[si]
        a = strict_simulate(seg, battle.compute_dodge_keys_bridge_v1)
        b = strict_simulate(seg, battle.compute_dodge_keys_bridge)

        def fmt(d):
            s = "hits %d/%df(%dfr)" % (d["hits"], d["frames"], d["hit_frames"])
            if "ring_median" in d:
                s += " ring %s/%s" % (d["ring_median"], d["ring_min"])
            return s
        print("%-22s %-28s %-28s" % ("%d %s" % (si, names.get(si, "?")), fmt(a), fmt(b)))


if __name__ == "__main__":
    main()
