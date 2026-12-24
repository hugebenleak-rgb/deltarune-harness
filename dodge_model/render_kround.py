"""Render simple simulation videos of the K.Round (King checker piece) bullets.

Usage (from the repo root):
    python dodge_model/render_kround.py                 # the default set of 5 clips
    python dodge_model/render_kround.py --only kround_mix_compare

Clips go to dodge_model/out/videos/*.mp4 (H.264, 30 fps, simple vector shapes:
gold diamonds, white checker tiles, red heart soul, tiny HUD).
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from dodge_model.env import DodgeEnv  # noqa: E402
from dodge_model.expert import expert_action  # noqa: E402
from dodge_model.infer_local import PolicyRunner  # noqa: E402
from dodge_model.kround import KRoundDiamonds, KRoundJump, KRoundMix  # noqa: E402
from dodge_model.patterns import CheckerSweep  # noqa: E402

BOX = (86.0, 87.0)
SCALE = 6.0
MX = 14
LAND = 46
HUD_TOP = 34
HUD_BOT = 28
BG = (17, 19, 29)
BOXBG = (9, 11, 19)
BORDER = (62, 74, 108)
FONT = ImageFont.load_default()


def _pattern(name: str, seed: int):
    rng = np.random.default_rng(int(seed))
    if name == "kround_diamonds":
        return KRoundDiamonds(rng=rng, box_size=BOX)
    if name == "kround_checkerboard":
        return CheckerSweep(rng=rng, box_size=BOX)
    if name == "kround_mix":
        return KRoundMix(rng=rng, box_size=BOX)
    if name == "kround_jump":
        return KRoundJump(rng=rng, box_size=BOX)
    raise ValueError("unknown kround pattern: %r" % (name,))


def _agent(name: str, seed: int, policy_path: Optional[str] = None) -> Callable[[DodgeEnv, np.ndarray], int]:
    if name == "policy":
        runner = PolicyRunner(policy_path)
        return lambda env, obs: int(runner.act(obs))
    if name == "expert":
        return lambda env, obs: int(expert_action(env.get_state()))
    if name == "random":
        rng = np.random.default_rng(int(seed) + 777)
        return lambda env, obs: int(rng.integers(9))
    raise ValueError("unknown agent: %r" % (name,))


def _heart_points(cx: float, cy: float, r: float) -> List[tuple]:
    pts = []
    for deg in range(0, 360, 12):
        t = math.radians(deg)
        x = 16.0 * math.sin(t) ** 3
        y = 13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((cx + x * r / 16.0, cy - y * r / 16.0))
    return pts


def _panel_size() -> tuple:
    bw, bh = int(BOX[0] * SCALE), int(BOX[1] * SCALE)
    return (bw + 2 * MX, bh + 2 * MX + HUD_TOP + LAND + HUD_BOT)


def _draw_episode_frame(draw: ImageDraw.ImageDraw, env: DodgeEnv, ox: int, oy: int,
                        title: str, state: str, frame: int, max_frames: int, hit: bool) -> None:
    panel_w, panel_h = _panel_size()
    draw.rectangle([ox, oy, ox + panel_w - 1, oy + panel_h - 1], fill=BG)
    bx0, by0 = ox + MX, oy + MX + HUD_TOP + LAND
    bw, bh = BOX[0] * SCALE, BOX[1] * SCALE
    draw.rectangle([bx0, by0, bx0 + bw, by0 + bh], fill=BOXBG, outline=BORDER, width=2)

    def P(x: float, y: float):
        return (bx0 + x * SCALE, by0 + y * SCALE)

    # telegraph markers (K.Round's diamond "maker" above the box): pulsing form + aim line
    soul_px = P(float(env.soul[0]), float(env.soul[1]))
    for m in getattr(env, "markers", []) or []:
        mx, my = P(float(m["x"]), float(m["y"]))
        age = int(m.get("age", 0))
        draw.line([(mx, my), soul_px], fill=(96, 54, 66), width=1)
        r = 5 + min(4, age // 3)
        draw.polygon([(mx, my - r), (mx + r, my), (mx, my + r), (mx - r, my)],
                     outline=(255, 210, 130), fill=(74, 58, 30))
        draw.ellipse([mx - 2, my - 2, mx + 2, my + 2], fill=(255, 235, 180))

    # bullets
    for b in env.bullets:
        x0, y0, x1, y1 = [float(v) for v in b["bbox"]]
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        kind = str(b.get("kind", "bullet"))
        if "diamond" in kind or "dbullet" in kind:
            rx, ry = (x1 - x0) * 0.5 + 1.5, (y1 - y0) * 0.5 + 1.5
            draw.polygon([P(cx, cy - ry), P(cx + rx, cy), P(cx, cy + ry), P(cx - rx, cy)],
                         fill=(255, 206, 96), outline=(255, 242, 190))
        elif kind == "leap":
            # the king checker leaping down: a round checker piece
            draw.ellipse([P(x0, y0), P(x1, y1)], fill=(238, 238, 248), outline=(120, 126, 150), width=2)
            cx_, cy_ = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            rw, rh = max(1.0, (x1 - x0) * 0.28), max(1.0, (y1 - y0) * 0.28)
            draw.ellipse([P(cx_ - rw, cy_ - rh), P(cx_ + rw, cy_ + rh)], outline=(150, 156, 180), width=2)
        elif any(k in kind for k in ("tile", "checker", "block", "terrain", "wall")):
            draw.rectangle([P(x0, y0), P(x1, y1)], fill=(226, 228, 238), outline=(255, 255, 255))
        else:
            rx, ry = max(2.0, (x1 - x0) * 0.5), max(2.0, (y1 - y0) * 0.5)
            draw.ellipse([P(cx - rx, cy - ry), P(cx + rx, cy + ry)], fill=(240, 150, 90))

    # soul (red heart, ~15 px)
    sx, sy = float(env.soul[0]), float(env.soul[1])
    pts = _heart_points(0.0, 0.0, 13.0)
    draw.polygon([(bx0 + (sx + x) * SCALE, by0 + (sy + y) * SCALE) for (x, y) in pts],
                 fill=(255, 62, 88), outline=(255, 190, 200))

    # HUD
    draw.text((ox + 10, oy + 9), title[:52], fill=(225, 230, 245), font=FONT)
    col = (255, 110, 110) if hit else ((140, 235, 160) if state.startswith("SURVIVED") else (165, 175, 200))
    draw.text((ox + 10, oy + panel_h - HUD_BOT - 4), state, fill=col, font=FONT)
    fr = "frame %3d/%d  bullets %2d" % (frame, max_frames, len(env.bullets))
    draw.text((ox + panel_w - 170, oy + panel_h - HUD_BOT - 4), fr, fill=(140, 150, 175), font=FONT)
    if hit:
        draw.rectangle([bx0 + 2, by0 + 2, bx0 + bw - 2, by0 + bh - 2], outline=(255, 80, 80), width=6)


def _run_episode(env: DodgeEnv, agent: Callable[[DodgeEnv, np.ndarray], int], pattern_name: str,
                 seed: int, max_frames: int) -> List[Dict[str, Any]]:
    """Run one episode, returning a list of per-frame snapshots (soul, bullets, hit/state)."""
    pat = _pattern(pattern_name, seed)
    obs = env.reset(seed=seed, pattern=pat)
    frames: List[Dict[str, Any]] = []
    hit = False
    for frame in range(max_frames):
        snap_bullets = [{"bbox": list(b["bbox"]), "kind": b.get("kind", "bullet")} for b in env.bullets]
        frames.append({"soul": (float(env.soul[0]), float(env.soul[1])), "bullets": snap_bullets,
                       "markers": [dict(m) for m in (getattr(env.pattern, "markers", None) or [])],
                       "frame": env.frame, "hit": hit})
        a = int(agent(env, obs))
        obs, reward, done, info = env.step(a)
        if done:
            hit = bool(info.get("hit"))
            break
    frames.append({"soul": (float(env.soul[0]), float(env.soul[1])),
                   "bullets": [{"bbox": list(b["bbox"]), "kind": b.get("kind", "bullet")} for b in env.bullets],
                   "markers": [dict(m) for m in (getattr(env.pattern, "markers", None) or [])],
                   "frame": env.frame, "hit": hit})
    return frames


def _render_clip(out_path: str, episodes: List[Dict[str, Any]], max_frames: int, fps: int = 30) -> None:
    """episodes: [{frames, title, env_box, ...}] rendered side by side."""
    ffmpeg = shutil.which("ffmpeg") or r"ffmpeg"
    panel_w, panel_h = _panel_size()
    n = len(episodes)
    W, H = panel_w * n, panel_h
    proc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "image2pipe", "-vcodec", "png", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryfast",
         "-movflags", "+faststart", out_path],
        stdin=subprocess.PIPE)
    assert proc.stdin is not None
    total = max(len(e["frames"]) for e in episodes) + 18   # freeze the final frame ~0.6 s
    for i in range(total):
        img = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(img)
        for k, ep in enumerate(episodes):
            fr = ep["frames"][min(i, len(ep["frames"]) - 1)]
            hit = bool(fr.get("hit", False))
            done = i >= len(ep["frames"])
            if fr.get("hit"):
                state = "HIT at frame %d" % fr["frame"]
            elif done or fr["frame"] >= max_frames:
                state = "SURVIVED %d/%d" % (max_frames, max_frames)
            else:
                state = "dodging..."
            # temporary mini-env-like holder for drawing
            class _Shim:
                pass
            sh = _Shim()
            sh.bullets = fr["bullets"]
            sh.soul = fr["soul"]
            sh.markers = fr.get("markers", [])
            _draw_episode_frame(draw, sh, k * panel_w, 0, ep["title"], state, fr["frame"], max_frames, hit)
        proc.stdin.write(img.tobytes() if False else _png(img))
    proc.stdin.close()
    proc.wait()


def _png(img: Image.Image) -> bytes:
    import io
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _clip_specs(args) -> List[Dict[str, Any]]:
    specs = [
        {"file": "kround_diamonds_expert.mp4", "pattern": "kround_diamonds", "agents": ["expert"], "seed": 100},
        {"file": "kround_diamonds_compare.mp4", "pattern": "kround_diamonds", "agents": ["policy", "expert", "random"], "seed": 100},
        {"file": "kround_checkerboard_policy.mp4", "pattern": "kround_checkerboard", "agents": ["policy"], "seed": 100},
        {"file": "kround_checkerboard_compare.mp4", "pattern": "kround_checkerboard", "agents": ["policy", "expert", "random"], "seed": 100},
        {"file": "kround_jump_policy.mp4", "pattern": "kround_jump", "agents": ["policy"], "seed": 100},
        {"file": "kround_jump_compare.mp4", "pattern": "kround_jump", "agents": ["policy", "expert", "random"], "seed": 100},
        {"file": "kround_mix_expert.mp4", "pattern": "kround_mix", "agents": ["expert"], "seed": 100},
        {"file": "kround_mix_compare.mp4", "pattern": "kround_mix", "agents": ["policy", "expert", "random"], "seed": 100},
    ]
    if args.only:
        specs = [s for s in specs if any(o in s["file"] for o in args.only)]
    return specs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=os.path.join(HERE, "out", "policy.pt"))
    ap.add_argument("--out-dir", default=os.path.join(HERE, "out", "videos"))
    ap.add_argument("--max-frames", type=int, default=600)
    ap.add_argument("--seed", type=int, default=None, help="override the clip seed")
    ap.add_argument("--only", nargs="*", default=None, help="render only clips whose filename contains one of these")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    results = []
    for spec in _clip_specs(args):
        seed = spec["seed"] if args.seed is None else args.seed
        episodes = []
        for agent in spec["agents"]:
            env = DodgeEnv(box_size=BOX, max_frames=args.max_frames)
            agent_fn = _agent(agent, seed, args.policy)
            frames = _run_episode(env, agent_fn, spec["pattern"], seed, args.max_frames)
            hit = bool(frames[-1].get("hit"))
            episodes.append({"frames": frames, "title": "%s  ·  %s  ·  seed %d" % (spec["pattern"], agent, seed),
                             "agent": agent, "hit": hit, "frames_run": frames[-1]["frame"]})
            results.append((spec["file"], agent, frames[-1]["frame"], "HIT" if hit else "SURVIVED"))
            print("  %-28s %-7s frames=%d %s" % (spec["pattern"], agent, frames[-1]["frame"],
                                                 "HIT" if hit else "SURVIVED"), flush=True)
        out_path = os.path.join(args.out_dir, spec["file"])
        _render_clip(out_path, episodes, args.max_frames)
        print("wrote", out_path, flush=True)
    # small summary file
    lines = ["| clip | pattern | agents | seed | result |", "|---|---|---|---|---|"]
    for (f, ag, fr, res) in results:
        lines.append("| %s | %s | %s | %d | %s (%d frames) |" % (f, f.split("_")[1], ag,
                     next(s["seed"] for s in _clip_specs(args) if s["file"] == f), res, fr))
    with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as fh:
        fh.write("# K.Round (King checker piece) simulation videos\n\n")
        fh.write("Patterns: `kround_diamonds` = aimed diamond shots (dbullet_maker: aims at the heart) + "
                 "vertical diamond drops (dbullet_vert); `kround_checkerboard` = CheckerSweep (checkerboard tiles); "
                 "`kround_jump` = the king checker leap (falls from above onto the soul's column, lands at the bottom, crouches, leaps 3-4 times); `kround_mix` = checkerboard + diamonds + leap.  Sim: `dodge_model.env.DodgeEnv`, 86x87 K.Round box, 30 fps, 600 frames max.\n")
        fh.write("Agents: policy = trained BC+DAgger checkpoint (`out/policy.pt`), expert = max-min planner, "
                 "random = uniform.\n\n")
        fh.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
