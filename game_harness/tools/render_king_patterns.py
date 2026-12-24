"""Render King's (room_cc_kingbattle) bullet patterns from the in-game bridge recordings.

Data: dodge_model/data/battles_*.jsonl — every frame recorded from runtime/bullets.txt
during real King fights: soul bbox (+wspeed), obj_bulletparent bboxes (x/y/bbox/hs/vs),
obj_battlesolid walls.  This script draws:
  * the battle view (640x480, view x=600..1240, y=0..480 — solid box is at xx+320, yy+170)
  * the activity box (walls; for the chain attacks the non-solid box the heart is clamped to)
  * every bullet as a colored rectangle (color per object class)
  * the red heart at its recorded soul bbox
and writes an mp4 (ffmpeg) with a caption per pattern.

Usage:
  python game_harness/tools/render_king_patterns.py --sheet 59,57,63,53,61,55,54,62
  python game_harness/tools/render_king_patterns.py --video game_harness/runs/_restart/king_patterns.mp4
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_GLOB = os.path.join(ROOT, "dodge_model", "data", "battles_*.jsonl")
FFMPEG = shutil.which("ffmpeg") or r"ffmpeg"
FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"

VIEW = (600.0, 0.0, 1240.0, 480.0)     # xx..xx+640, yy..yy+480 (xx=600, yy=0 from the box position)
SCALE = 2.0
TOP = 64                               # caption bar height (px, before scaling)
BOTTOM = 44
OUT_W = int((VIEW[2] - VIEW[0]) * SCALE)
OUT_H = TOP + int((VIEW[3] - VIEW[1]) * SCALE) + BOTTOM

# Chain attacks: the movement box is obj_nonsolid_growtangle at xx+200, yy+175 with
# sprite spr_battlebg_wavechain (118x210).  Derived from obj_nonsolid_growtangle_Step_2's
# clamp: heart.x in [x - sw/2 + 5, x + sw/2 - 22] -> bbox [l+7, r-5] = [741, 72, 859, 282].
CHAIN_BOX = (741.0, 72.0, 859.0, 282.0)

COLORS = {
    "obj_regularbullet": (255, 214, 80),
    "obj_regularbullet_permanent": (255, 176, 64),
    "obj_chainpiece": (255, 130, 72),
    "obj_wavechain": (80, 220, 255),
    "obj_finalchain": (255, 96, 220),
    "obj_skychain": (130, 170, 255),
    "obj_fadechain": (150, 110, 255),
    "obj_chainking": (255, 64, 64),
    "obj_growtangle_bouncer": (255, 64, 64),
}
OUTLINE_ONLY = {"obj_chainking", "obj_growtangle_bouncer"}


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def load_segments() -> List[List[dict]]:
    frames = []
    for path in sorted(glob.glob(DATA_GLOB)):
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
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
    segs: List[List[dict]] = []
    cur: List[dict] = None
    last_t = 0.0
    for r in frames:
        if cur is None or r.get("battle_start") or (r.get("t", 0) - last_t) > 1.5:
            cur = []
            segs.append(cur)
        cur.append(r)
        last_t = r.get("t", last_t)
    return segs


# ---------------------------------------------------------------- pattern catalogue
# Pattern name/description (from obj_king_boss_Other_15.gml attack==N + the bullet objects
# seen in the recording).  attack numbers: 1/9 = spade rows (dbullet type 21/23), 2/5/10 =
# chainking type1 + wavechain, 3/7 = skychain (dbullet type 34/35), 4/8 = growtangle_bouncer
# (type 5/3), 6/11 = chainking type2 + finalchain.
PATTERNS = [
    {"seg": 59, "title": "① 横向黑桃弹（稀疏）",
     "sub": "攻击1 · obj_regularbullet（dbullet type 21，每 9 帧一侧）· 左右两侧交替射黑桃，y 随机 · 框 149×149"},
    {"seg": 57, "title": "② 横向黑桃弹（密集）",
     "sub": "攻击9 · obj_regularbullet（dbullet type 23，每 7 帧一侧）· 同类黑桃，频率更高"},
    {"seg": 63, "title": "③ 波浪链",
     "sub": "攻击2/5/10（3 种 subtype，起始方向/高度略不同）· chainking(type1) + obj_wavechain + obj_chainpiece · 非实体框 118×210"},
    {"seg": 61, "title": "④ 天空链（稀疏）",
     "sub": "攻击3 · obj_skychain + obj_fadechain（dbullet type 34，每 28 帧从上方/两侧落下）· 框 149×149"},
    {"seg": 55, "title": "⑤ 天空链（密集）",
     "sub": "攻击7 · obj_skychain + obj_fadechain（dbullet type 35，每 22 帧）"},
    {"seg": 62, "title": "⑥ 弹跳盒",
     "sub": "攻击4/8 · obj_growtangle_bouncer（整只盒子带着红心在屏幕里弹跳，框≈弹跳盒；type 5 / type 3）"},
    {"seg": 54, "title": "⑦ 终结链",
     "sub": "攻击6/11 · chainking(type2) + obj_finalchain + obj_regularbullet_permanent（大黑桃）· 约 11 秒 · 非实体框 118×210"},
]

LEGEND = [
    ("黑桃弹 obj_regularbullet", (255, 214, 80)),
    ("永久黑桃 obj_regularbullet_permanent", (255, 176, 64)),
    ("链节 obj_chainpiece", (255, 130, 72)),
    ("波浪链 obj_wavechain", (80, 220, 255)),
    ("终结链 obj_finalchain", (255, 96, 220)),
    ("天空链 obj_skychain", (130, 170, 255)),
    ("渐隐链 obj_fadechain", (150, 110, 255)),
    ("链头/国王 obj_chainking · 弹跳盒 bouncer（红框）", (255, 64, 64)),
]


def _vx(x: float) -> float:
    return (float(x) - VIEW[0]) * SCALE


def _vy(y: float) -> float:
    return TOP + (float(y) - VIEW[1]) * SCALE


def draw_frame(r: dict, draw: ImageDraw.ImageDraw, title: str = "", sub: str = "",
               highlight: str = "") -> None:
    # background
    draw.rectangle([0, 0, OUT_W, OUT_H], fill=(10, 10, 16))
    draw.rectangle([0, TOP - 2, OUT_W, TOP - 1], fill=(70, 70, 90))
    # caption
    if title:
        draw.text((14, 6), title, font=_font(FONT_B, 26), fill=(255, 255, 255))
    if sub:
        draw.text((14, 38), sub, font=_font(FONT, 14), fill=(170, 200, 230))
    # legend at bottom
    lx = 12
    ly = TOP + (VIEW[3] - VIEW[1]) * SCALE + 8
    f = _font(FONT, 12)
    for i, (name, col) in enumerate(LEGEND):
        colx = 12 + (i % 4) * 316
        rowy = ly + (i // 4) * 16
        draw.rectangle([colx, rowy + 3, colx + 10, rowy + 11], fill=col)
        draw.text((colx + 14, rowy), name, font=f, fill=(200, 200, 210))
    # activity box
    walls = r.get("walls") or []
    if walls:
        for w in walls:
            x0, y0, x1, y1 = [float(v) for v in w]
            draw.rectangle([_vx(x0), _vy(y0), _vx(x1), _vy(y1)], outline=(90, 230, 120), width=2)
    else:
        x0, y0, x1, y1 = CHAIN_BOX
        # dashed (approx: draw thin outline)
        draw.rectangle([_vx(x0), _vy(y0), _vx(x1), _vy(y1)], outline=(90, 200, 120), width=1)
    # bullets
    bl = r.get("bullets") or []
    # draw chainpieces first, then others, overlay/outline objects last-but-one, heart on top
    order = sorted(bl, key=lambda b: (b.get("object") in OUTLINE_ONLY, b.get("object") == "obj_chainpiece"))
    for b in order:
        name = str(b.get("object") or "")
        col = COLORS.get(name, (220, 220, 220))
        bb = b.get("bbox") or []
        if len(bb) < 4:
            continue
        x0, y0, x1, y1 = [float(v) for v in bb]
        p = [_vx(x0), _vy(y0), _vx(x1), _vy(y1)]
        if name in OUTLINE_ONLY:
            draw.rectangle(p, outline=col, width=2)
        else:
            if p[2] - p[0] < 2.5:
                p[2] = p[0] + 2.5
            if p[3] - p[1] < 2.5:
                p[3] = p[1] + 2.5
            draw.rectangle(p, fill=col)
    # soul (red heart) at its recorded bbox
    sb = r.get("soul")[2:6]
    cx = _vx((float(sb[0]) + float(sb[2])) * 0.5)
    cy = _vy((float(sb[1]) + float(sb[3])) * 0.5)
    s = max(14.0, (float(sb[2]) - float(sb[0])) * SCALE)
    draw_heart(draw, cx, cy, s)


def draw_heart(draw: ImageDraw.ImageDraw, cx: float, cy: float, size: float) -> None:
    """A red soul heart (two lobes + a point), roughly size x size, centred at (cx, cy)."""
    r = size * 0.30
    pts = []
    # parametrised heart curve
    import math
    for i in range(60):
        t = math.pi * 2 * i / 60
        hx = 16 * math.sin(t) ** 3
        hy = -(13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))
        pts.append((cx + hx * size / 34.0, cy + hy * size / 34.0))
    draw.polygon(pts, fill=(255, 30, 40), outline=(255, 200, 200))


# ---------------------------------------------------------------- rendering modes
def render_sheet(segs: List[List[dict]], idxs: List[int], out_png: str, per: int = 6) -> None:
    tiles = []
    for si in idxs:
        seg = segs[si]
        for k in range(per):
            fi = min(len(seg) - 1, int(round(k * (len(seg) - 1) / max(1, per - 1))))
            tiles.append((si, fi, seg[fi]))
    cols = per
    rows = len(idxs)
    tw, th = OUT_W, OUT_H
    sheet = Image.new("RGB", (tw * cols, th * rows), (0, 0, 0))
    for i, (si, fi, r) in enumerate(tiles):
        im = Image.new("RGB", (OUT_W, OUT_H), (10, 10, 16))
        d = ImageDraw.Draw(im)
        draw_frame(r, d, title="seg %d  f%d/%d  t=%.1f" % (si, fi, len(segs[si]) - 1, r.get("t", 0)),
                   sub="")
        sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
    sheet.save(out_png)
    print("sheet ->", out_png, sheet.size)


def render_video(segs: List[List[dict]], out_mp4: str, fps: int = 30, title_s: float = 1.2,
                 intro_s: float = 2.5) -> None:
    tmp = tempfile.mkdtemp(prefix="king_patterns_")
    n = 0
    try:
        def write(im: Image.Image) -> None:
            nonlocal n
            im.save(os.path.join(tmp, "f_%06d.png" % n))
            n += 1

        # intro card
        im = Image.new("RGB", (OUT_W, OUT_H), (8, 8, 14))
        d = ImageDraw.Draw(im)
        d.text((60, 150), "国王（King）弹幕全景", font=_font(FONT_B, 56), fill=(255, 255, 255))
        d.text((60, 240), "从游戏内 bridge 录像逐帧渲染（room_cc_kingbattle）", font=_font(FONT, 24), fill=(180, 200, 230))
        d.text((60, 300), "红心 = 玩家灵魂（录像中的真实位置，不是理想轨迹）", font=_font(FONT, 22), fill=(255, 120, 120))
        d.text((60, 340), "框 = 活动框（wall=obj_battlesolid；链子攻击为 obj_nonsolid_growtangle）", font=_font(FONT, 20), fill=(130, 200, 150))
        d.text((60, 380), "颜色对应弹幕对象见每帧底部图例；来源：King 的 11 种攻击（attack 1..11）", font=_font(FONT, 20), fill=(160, 160, 180))
        y = 450
        for name, col in LEGEND:
            d.rectangle([60, y + 5, 80, y + 20], fill=col)
            d.text((90, y), name, font=_font(FONT, 20), fill=(210, 210, 220))
            y += 32
        for _ in range(int(intro_s * fps)):
            write(im)

        for pat in PATTERNS:
            seg = segs[pat["seg"]]
            # title card: first frame + big label
            im = Image.new("RGB", (OUT_W, OUT_H), (8, 8, 14))
            d = ImageDraw.Draw(im)
            draw_frame(seg[0], d, title=pat["title"], sub=pat["sub"])
            write(im)
            for _ in range(int(title_s * fps) - 1):
                write(im)
            for r in seg:
                im = Image.new("RGB", (OUT_W, OUT_H), (8, 8, 14))
                d = ImageDraw.Draw(im)
                draw_frame(r, d, title=pat["title"], sub=pat["sub"])
                write(im)
        # outro
        im = Image.new("RGB", (OUT_W, OUT_H), (8, 8, 14))
        d = ImageDraw.Draw(im)
        d.text((60, 220), "完", font=_font(FONT_B, 64), fill=(255, 255, 255))
        d.text((60, 320), "King 的 11 种攻击 → 7 个代表片段：黑桃弹(攻击1,9) / 波浪链(2,5,10) / 天空链(3,7) / 弹跳盒(4,8) / 终结链(6,11)",
               font=_font(FONT, 20), fill=(180, 200, 230))
        for _ in range(int(1.6 * fps)):
            write(im)

        print("frames:", n, "->", out_mp4)
        cmd = [FFMPEG, "-y", "-framerate", str(fps), "-i", os.path.join(tmp, "f_%06d.png"),
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium",
               "-movflags", "+faststart", out_mp4]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print("video ->", out_mp4, "size", os.path.getsize(out_mp4))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default="")
    ap.add_argument("--video", default="")
    ap.add_argument("--out-png", default=os.path.join(ROOT, "game_harness", "runs", "_restart", "king_sheet.png"))
    ap.add_argument("--per", type=int, default=5)
    args = ap.parse_args()
    segs = load_segments()
    print("king segments:", len(segs))
    if args.sheet:
        idxs = [int(v) for v in args.sheet.split(",") if v.strip()]
        render_sheet(segs, idxs, args.out_png, per=args.per)
    if args.video:
        render_video(segs, args.video)
    return 0


if __name__ == "__main__":
    sys.exit(main())
