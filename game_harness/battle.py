from __future__ import annotations

import json
import math
import os
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from .win_backend import (
    KeyboardController,
    activate_window,
    capture_window_client,
    capture_window_region,
    find_game_window,
    get_client_screen_rect,
    is_foreground,
)

# All CV runs on a 320px-wide copy of the client area ("small" coordinates).
SMALL_W = 320


def attack_debug(event: str, **kw) -> None:
    """Append one line to game_harness/runtime/attack_debug.jsonl when
    HARNESS_ATTACK_DEBUG is set (diagnostics only; never raises)."""
    if not os.environ.get("HARNESS_ATTACK_DEBUG"):
        return
    try:
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime")
        os.makedirs(d, exist_ok=True)
        rec = {"ts": int(time.time() * 1000), "event": event}
        rec.update(kw)
        with open(os.path.join(d, "attack_debug.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass
# Phases the reflex layer owns in real time; the LLM must not send keys during them.
REFLEX_PHASES = ("dodge_box", "attack_bar")

# Fractional ROIs of the full frame: (x0, y0, x1, y1)
# The battle UI shifts horizontally with the window aspect ratio (4:3: TP bar at x~6-9%,
# 16:10: x~14-16%), so these ROIs are wide enough for both layouts.
_TP_ROI = (0.04, 0.12, 0.20, 0.48)
_ATTACK_ROI = (0.14, 0.73, 0.72, 0.86)
_YELLOW_ROI = (0.04, 0.76, 0.65, 0.95)
# Client-area capture windows for the fast paths (slightly larger than the analysis ROIs)
_ATTACK_CAPTURE = (0.06, 0.72, 0.78, 0.89)
_TP_CAPTURE = (0.04, 0.12, 0.20, 0.48)
_TP_BAR_MIN_COLUMNS = 3
_TP_BAR_MAX_COLUMNS = 40


def _to_small_rgb(img: Image.Image, target_w: int = SMALL_W, scale: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """Downscale image for ultra-fast CV polling (~2-4ms per frame).

    `scale` overrides the target width so cropped ROI captures keep the same
    small-pixels-per-client-pixel ratio as the full frame.
    """
    w, h = img.size
    if scale is None:
        scale = target_w / float(w)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    arr = np.asarray(img.convert("RGB").resize((new_w, new_h), Image.Resampling.NEAREST), dtype=np.uint8)
    return arr, scale


def _slice_view(
    arr: np.ndarray,
    full_size: Optional[Tuple[int, int]],
    origin: Tuple[float, float],
    frac: Tuple[float, float, float, float],
) -> Tuple[np.ndarray, int, int]:
    """Slice a global fractional ROI out of a (possibly cropped) view.

    `full_size` is the small-frame size of the whole client area and `origin` the view's
    top-left in those global small coordinates; both are omitted for a full-frame array.
    Returns (slice, x0, y0) in view coordinates.
    """
    h, w, _ = arr.shape
    fw, fh = full_size or (w, h)
    ox, oy = int(round(origin[0])), int(round(origin[1]))
    x0 = max(0, min(w, int(fw * frac[0]) - ox))
    y0 = max(0, min(h, int(fh * frac[1]) - oy))
    x1 = max(0, min(w, int(fw * frac[2]) - ox))
    y1 = max(0, min(h, int(fh * frac[3]) - oy))
    return arr[y0:y1, x0:x1], x0, y0


def find_dodge_box(
    arr: np.ndarray,
    search: Optional[Tuple[float, float, float, float]] = (0.20, 0.14, 0.80, 0.72),
    full_size: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """Detect the bright green bullet-hell battle box in DELTARUNE.

    Returns (x0, y0, x1, y1) in `arr` coordinates, or None.
    `search` restricts the scan to a fractional ROI of `arr` (None = whole array, used for
    cropped fast-path views); `full_size` is the small-frame size of the whole client area
    so the size gates stay absolute when `arr` is a crop.
    """
    h, w, _ = arr.shape
    fw, fh = full_size or (w, h)
    if search is None:
        x_lo, y_lo, x_hi, y_hi = 0, 0, w, h
    else:
        x_lo, y_lo = int(w * search[0]), int(h * search[1])
        x_hi, y_hi = int(w * search[2]), int(h * search[3])
    roi = arr[y_lo:y_hi, x_lo:x_hi]
    if roi.size == 0:
        return None

    # Bright green border pixels
    green = (roi[:, :, 1] > 175) & (roi[:, :, 0] < 55) & (roi[:, :, 2] < 55)
    row_counts = np.sum(green, axis=1)
    col_counts = np.sum(green, axis=0)

    h_lines = np.where(row_counts > int(roi.shape[1] * 0.20))[0]
    v_lines = np.where(col_counts > int(roi.shape[0] * 0.25))[0]
    if len(h_lines) < 2 or len(v_lines) < 2:
        return None

    y0 = int(h_lines[0]) + y_lo
    y1 = int(h_lines[-1]) + y_lo
    x0 = int(v_lines[0]) + x_lo
    x1 = int(v_lines[-1]) + x_lo

    bw, bh = x1 - x0, y1 - y0
    if bw < int(fw * 0.12) or bh < int(fh * 0.14) or bw > int(fw * 0.45) or bh > int(fh * 0.50):
        return None
    return (x0, y0, x1, y1)


def find_red_soul(arr: np.ndarray, box: Tuple[int, int, int, int]) -> Optional[Tuple[float, float]]:
    x0, y0, x1, y1 = box
    inner = arr[y0 + 3 : y1 - 3, x0 + 3 : x1 - 3]
    if inner.size == 0:
        return None
    red = (inner[:, :, 0] > 205) & (inner[:, :, 1] < 50) & (inner[:, :, 2] < 50)
    ys, xs = np.where(red)
    if len(xs) < 4:
        return None
    return (float(xs.mean() + x0 + 3), float(ys.mean() + y0 + 3))


def tp_bar_score(
    arr: np.ndarray,
    full_size: Optional[Tuple[int, int]] = None,
    origin: Tuple[float, float] = (0.0, 0.0),
) -> float:
    """Vertical-bar score of the TP gauge (0..1): the best column's fraction of bar pixels.

    A real TP bar (dark-red track, orange fill) spans the whole ROI height in a narrow band
    of columns and scores ~0.9; scattered red scenery stays far below.  Also used as the
    cheap overworld pre-check, so it must not depend on how full the gauge is.
    """
    roi, _, _ = _slice_view(arr, full_size, origin, _TP_ROI)
    if roi.size == 0:
        return 0.0
    red_bar = (roi[:, :, 0] > 110) & (roi[:, :, 1] < 40) & (roi[:, :, 2] < 35)
    orange_bar = (roi[:, :, 0] > 210) & (roi[:, :, 1] > 120) & (roi[:, :, 2] < 70)
    col_frac = np.mean(red_bar | orange_bar, axis=0)
    if col_frac.size == 0:
        return 0.0
    bar_cols = int(np.sum(col_frac >= 0.6))
    if not (_TP_BAR_MIN_COLUMNS <= bar_cols <= _TP_BAR_MAX_COLUMNS):
        return 0.0
    return float(np.max(col_frac))


def is_battle_active(arr: np.ndarray) -> bool:
    """Detect DELTARUNE battle screen by looking for TP bar / bottom dark combat UI."""
    h, w, _ = arr.shape
    # Check dark bottom UI band
    bot = arr[int(h * 0.72) : int(h * 0.96), :]
    bot_dark = float(np.mean(np.max(bot, axis=2) < 25))
    return tp_bar_score(arr) > 0.6 and bot_dark > 0.65


def has_spareable_yellow(
    arr: np.ndarray,
    full_size: Optional[Tuple[int, int]] = None,
    origin: Tuple[float, float] = (0.0, 0.0),
) -> bool:
    """Detect bright yellow spareable enemy name text in the bottom command area."""
    roi, _, _ = _slice_view(arr, full_size, origin, _YELLOW_ROI)
    if roi.size == 0:
        return False
    yellow = (roi[:, :, 0] > 225) & (roi[:, :, 1] > 210) & (roi[:, :, 2] < 85)
    return int(np.sum(yellow)) >= 35


def _longest_vertical_run(mask: np.ndarray) -> np.ndarray:
    """Per-column length of the longest contiguous True run (vectorized over rows)."""
    rows, cols = mask.shape
    best = np.zeros(cols, dtype=np.int32)
    cur = np.zeros(cols, dtype=np.int32)
    for r in range(rows):
        cur = np.where(mask[r], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def find_attack_timing(
    arr: np.ndarray,
    full_size: Optional[Tuple[int, int]] = None,
    origin: Tuple[float, float] = (0.0, 0.0),
) -> Optional[Tuple[Optional[float], List[float]]]:
    """Locate the FIGHT attack bar's cyan target zone and sweeping white cursor bar(s).

    Returns (target_right_x, white_bar_xs) in `arr` pixel coordinates if an active
    attack bar is visible, or None otherwise.  The white cursor and the cyan target-box
    edges are tall vertical bars spanning most of the ROI height; text (enemy names such
    as a blue "Rudinn" or white "Hathy") is rejected by that vertical-run requirement.
    """
    if has_spareable_yellow(arr, full_size, origin):
        return None
    roi, x0, y0 = _slice_view(arr, full_size, origin, _ATTACK_ROI)
    if roi.size == 0:
        return None

    neutral_white = (roi[:, :, 0] > 235) & (roi[:, :, 1] > 235) & (roi[:, :, 2] > 235)
    # Exclude normal white-bordered dialogue boxes
    row_white = np.mean(neutral_white, axis=1)
    if int(np.sum(row_white > 0.85)) >= 2:
        return None

    min_run = max(6, int(round(roi.shape[0] * 0.45)))
    bright_cols = np.sum(neutral_white, axis=0)
    white_runs = _longest_vertical_run(neutral_white)
    wcols = np.where((bright_cols >= 4) & (white_runs >= min_run))[0] + x0
    if len(wcols) == 0 or len(wcols) > 20:
        return None

    # Group contiguous white bar columns into bar centers (handles multi-character bars)
    white_xs: List[float] = []
    start = int(wcols[0])
    prev = int(wcols[0])
    for col in wcols[1:]:
        c = int(col)
        if c <= prev + 2:
            prev = c
        else:
            white_xs.append((start + prev) * 0.5)
            start = c
            prev = c
    white_xs.append((start + prev) * 0.5)

    # Detect the cyan target box outline: its vertical edges are tall cyan columns.
    cyan = (roi[:, :, 0] < 65) & (roi[:, :, 1] > 145) & (roi[:, :, 2] > 215)
    cyan_cols = np.sum(cyan, axis=0)
    cyan_runs = _longest_vertical_run(cyan)
    ccols = np.where((cyan_cols >= 4) & (cyan_runs >= min_run))[0] + x0
    if len(ccols) == 0 or len(white_xs) > 4:
        return None
    target_right: float = float(ccols[-1])
    return (target_right, white_xs)


def has_attack_bar(arr: np.ndarray) -> bool:
    """Detect active FIGHT timing bar track (pure white vertical cursor bar)."""
    return find_attack_timing(arr) is not None


_CANDIDATES: Tuple[Tuple[str, ...], ...] = (
    (),
    ("left",),
    ("right",),
    ("up",),
    ("down",),
    ("left", "up"),
    ("right", "up"),
    ("left", "down"),
    ("right", "down"),
)


_SOUL_SPEED = 60.0  # small px/s (about 4 game px per frame at 30 fps)
_MAX_BULLET_SPEED = 220.0  # small px/s; faster matches are treated as noise
_MIN_SPRITE_PIXELS = 4


def _components(mask: np.ndarray) -> List[Tuple[List[int], List[int]]]:
    """8-connected components of a boolean mask as (ys, xs) index lists."""
    h, w = mask.shape
    visited = np.zeros(mask.shape, dtype=bool)
    comps: List[Tuple[List[int], List[int]]] = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if visited[y0, x0]:
            continue
        visited[y0, x0] = True
        stack = [(y0, x0)]
        cy: List[int] = []
        cx: List[int] = []
        while stack:
            y, x = stack.pop()
            cy.append(y)
            cx.append(x)
            for ny in (y - 1, y, y + 1):
                if ny < 0 or ny >= h:
                    continue
                for nx in (x - 1, x, x + 1):
                    if nx < 0 or nx >= w or visited[ny, nx] or not mask[ny, nx]:
                        continue
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        comps.append((cy, cx))
    return comps


def _bullet_samples(
    arr: np.ndarray,
    box: Tuple[int, int, int, int],
    sx: float,
    sy: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bright threat pixels around `box` in view coordinates, grouped into sprites.

    The scan reaches a few pixels outside the box so bullets that are about to enter it
    are already visible to the planner.  The red soul and the green border are excluded.
    Returns (xs, ys, sprite_id_per_sample, sprite_centroids, sprite_pixel_counts).
    """
    empty = (np.empty(0, np.float32), np.empty(0, np.float32), np.empty(0, np.int32), np.empty((0, 2), np.float32), np.empty(0, np.int32))
    x0, y0, x1, y1 = box
    outer = 6
    ry0, ry1 = max(0, y0 - outer), min(arr.shape[0], y1 + outer)
    rx0, rx1 = max(0, x0 - outer), min(arr.shape[1], x1 + outer)
    region = arr[ry0:ry1, rx0:rx1]
    if region.size == 0:
        return empty
    r = region[:, :, 0].astype(np.int16)
    g = region[:, :, 1].astype(np.int16)
    b = region[:, :, 2].astype(np.int16)
    # Any bright sprite is a threat (white, cyan, yellow, pink, ...); the red soul and the
    # green box border are not.
    mx = np.maximum(np.maximum(r, g), b)
    soul_red = (r > 190) & (g < 70) & (b < 70)
    border_green = (g > 150) & (r < 110) & (b < 110)
    comps = _components((mx > 140) & ~soul_red & ~border_green)
    if not comps:
        return empty
    xs_l: List[np.ndarray] = []
    ys_l: List[np.ndarray] = []
    id_l: List[np.ndarray] = []
    cents: List[Tuple[float, float]] = []
    counts: List[int] = []
    for k, (cy, cx) in enumerate(comps):
        ys_a = np.asarray(cy, dtype=np.int32)
        xs_a = np.asarray(cx, dtype=np.int32)
        xs_l.append(xs_a)
        ys_l.append(ys_a)
        id_l.append(np.full(len(cx), k, dtype=np.int32))
        cents.append((float(xs_a.mean()) + rx0, float(ys_a.mean()) + ry0))
        counts.append(len(cx))
    xs = np.concatenate(xs_l)
    ys = np.concatenate(ys_l)
    ids = np.concatenate(id_l)
    if len(xs) > 600:
        stride = int(math.ceil(len(xs) / 600.0))
        xs = xs[::stride]
        ys = ys[::stride]
        ids = ids[::stride]
    bxs = xs.astype(np.float32) + rx0
    bys = ys.astype(np.float32) + ry0
    # Drop the soul's own pixels (hurt flash) so it never repels itself.
    red_px = int(np.sum((r > 205) & (g < 50) & (b < 50)))
    soul_r = min(8.0, max(2.5, math.sqrt(red_px / math.pi) * 1.35))
    keep = (bxs - sx) ** 2 + (bys - sy) ** 2 > (soul_r + 1.0) ** 2
    return bxs[keep], bys[keep], ids[keep], np.asarray(cents, dtype=np.float32), np.asarray(counts, dtype=np.int32)


def _sprite_velocities(
    cents: np.ndarray,
    counts: np.ndarray,
    prev_cents: Optional[np.ndarray],
    prev_counts: Optional[np.ndarray],
    prev_dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-sprite velocity (small px/s) from centroid matching with the previous frame."""
    k = len(cents)
    vx = np.zeros(k, dtype=np.float32)
    vy = np.zeros(k, dtype=np.float32)
    if prev_cents is None or prev_counts is None or len(prev_cents) == 0 or not (0.004 < prev_dt < 0.3):
        return vx, vy
    d = np.hypot(cents[:, None, 0] - prev_cents[None, :, 0], cents[:, None, 1] - prev_cents[None, :, 1])
    j = np.argmin(d, axis=1)
    dist = d[np.arange(k), j]
    big = np.maximum(counts, prev_counts[j])
    small = np.minimum(counts, prev_counts[j])
    ok = (dist <= _MAX_BULLET_SPEED * prev_dt) & (big <= 2.5 * small + 4) & (counts >= _MIN_SPRITE_PIXELS)
    vx[ok] = (cents[ok, 0] - prev_cents[j[ok], 0]) / prev_dt
    vy[ok] = (cents[ok, 1] - prev_cents[j[ok], 1]) / prev_dt
    return vx, vy


def inner_box_from_walls(walls, fallback=None):
    """Infer the playable inner box from the obj_battlesolid wall bboxes (game px)."""
    if not walls:
        return fallback
    if len(walls) == 1:
        w = walls[0]
        if w[2] - w[0] >= 20 and w[3] - w[1] >= 20:
            return (float(w[0]), float(w[1]), float(w[2]), float(w[3]))
    try:
        ol = min(w[0] for w in walls); ot = min(w[1] for w in walls)
        orr = max(w[2] for w in walls); ob = max(w[3] for w in walls)
    except Exception:
        return fallback
    cx, cy = (ol + orr) * 0.5, (ot + ob) * 0.5
    L = T = R = B = None
    for (x0, y0, x1, y1) in walls:
        ww, hh = x1 - x0, y1 - y0
        mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        if hh > ww:
            if mx < cx:
                L = x1 if L is None else max(L, x1)
            else:
                R = x0 if R is None else min(R, x0)
        else:
            if my < cy:
                T = y1 if T is None else max(T, y1)
            else:
                B = y0 if B is None else min(B, y0)
    if L is None or T is None or R is None or B is None or R - L < 20 or B - T < 20:
        return fallback
    return (float(L), float(T), float(R), float(B))


# ---- damage classification (data.win object parent dump, tools/gml_patch/dump_parents.csx)
# The heart only has a collision event with obj_collidebullet and its children, so ONLY
# these objects can hurt:
#   obj_regularbullet (+obj_regularbullet_permanent -> the 100x100 big spade)
#   obj_skychain / obj_fadechain (sky chain, attack 3/7)
#   obj_growtangle_bouncer (attack 4/8, via obj_regularbullet_permanent)
# NOT damaging (parent = obj_bulletparent only, no collidebullet):
#   obj_chainpiece, obj_wavechain, obj_finalchain, obj_chainking
# (user-confirmed 2026-12-24: in the wave-chain attacks the long chain drawn into the
#  battle box does NOT hurt; in the bouncer attack the damage is the box BORDER — the
#  bouncer is the box frame + inward spikes, its bbox is the whole box.)
NON_DAMAGING_OBJECTS = {"obj_chainpiece", "obj_wavechain", "obj_finalchain", "obj_chainking",
                        "obj_chain_of_hell", "obj_heartshaper", "obj_heartbomb_blast"}
BORDER_OBJECTS = {"obj_growtangle_bouncer"}
# px inward from the box edge that must stay clear of the soul bbox: the bouncer's frame +
# spikes (spr_bouncebox_spike is 7x13 px, drawn every 11 px along all 4 edges) reach ~13 px
# into the box.  14 px was too tight (user: "还是会碰到边框上的刺"); 20 px gives the
# spikes + frame a safe margin.  The 115x115 box still leaves a 115-2*(20+7.5)=60 px wide
# safe centre area, and the heart (4 px/frame/axis) outruns the box (2.9 px/frame/axis).
BORDER_THICKNESS = 20.0
# finalchain spike frame (obj_regularbullet_permanent big): its mask is the plain box frame
# (box.sprite_index, a few px at 2x) — the spike frame itself is ~6-8 px thick; 12 px keeps
# the soul bbox clear of it.
FRAME_THICKNESS = 12.0
LOOKAHEAD_FRAMES = 14        # roll-out length, ~0.47 s at 30 fps


def compute_dodge_keys_bridge(state, box=None, prev_keys=None):
    """Roll-out max-min clearance planner on the exact bridge data (game px, px/frame).

    v18 (2026-12-24, from the King feedback):
      * only DAMAGING bullets count (obj_collidebullet children; see NON_DAMAGING_OBJECTS);
      * obj_growtangle_bouncer is the box FRAME (spikes) -> 4 thin border strips, so the
        heart is pushed toward the middle of the bouncing box instead of hugging the rim;
      * 14-frame roll-out that actually MOVES the soul along each candidate direction
        (clamped to the box) and takes the minimum clearance over the whole roll-out, so
        the next link of a long sky chain is seen in time (old: 2 samples 6 frames ahead
        -> dodged one link, got boxed in by the next);
      * non-damaging chain visuals are ignored for clearance (still drawn by the game).
    """
    soul = state.get("soul") or {}
    sb = soul.get("bbox")
    if not sb or len(sb) < 4:
        return None
    sl, st_, sr, sbb = [float(v) for v in sb[0:4]]
    scx, scy = (sl + sr) * 0.5, (st_ + sbb) * 0.5
    speed = float(soul.get("speed") or 4.0)
    if speed <= 0.1:
        speed = 4.0
    walls = state.get("walls") or []
    inner = (inner_box_from_walls(walls, box) if walls else None) or box or state.get("box")
    if inner is None:
        return None
    x0, y0, x1, y1 = [float(v) for v in inner]
    bw, bh = x1 - x0, y1 - y0
    if bw < 20 or bh < 20:
        return None
    soul_area = max(1.0, (sr - sl) * (sbb - st_))
    # v20 (2026-12-24 20:1x): the movement box can MOVE (bouncer: the box bounces at up to
    # 3.4 px/frame/axis; final chain: the frame drifts; wavechain: 106x66 box travels up
    # and down at ~2-3 px/frame).  The roll-out clamp must move with the box, otherwise the
    # planner thinks the heart can stay where the initial box was while the wall strips run
    # away -> it "escapes" to the old corner; live bouncer seg 87/92: heart pinned at the
    # top-right corner (rel +46,-46 = ring 5) with keys right+up while the box moved away.
    #   box_v = the frame/bouncer bullet's own velocity (hs/vs or mdx/mdy), else the
    #           daemon-estimated box displacement from state["box_v"] (wave/sky chain).
    box_vx, box_vy = 0.0, 0.0
    try:
        _bv = state.get("box_v")
        if _bv and len(_bv) >= 2:
            box_vx, box_vy = float(_bv[0]), float(_bv[1])
    except Exception:
        box_vx, box_vy = 0.0, 0.0
    rows = []
    for b in (state.get("bullets") or []):
        bb = b.get("bbox") or []
        if len(bb) < 4:
            continue
        name = str(b.get("object") or "")
        dmg = b.get("dmg")
        if dmg is None:
            dmg = 0 if name in NON_DAMAGING_OBJECTS else 1
        if not dmg:
            continue
        bh_ = float(b.get("hs") or 0.0)
        bv_ = float(b.get("vs") or 0.0)
        if abs(bh_) < 1e-6 and abs(bv_) < 1e-6:
            # controller-moved bullets report hspeed=vspeed=0; the bridge exports their
            # real displacement as mdx/mdy
            bh_ = float(b.get("mdx") or 0.0)
            bv_ = float(b.get("mdy") or 0.0)
        u0, v0, u1, v1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
        # 2026-12-24 19:0x (live finalchain 18:58, seg 71): the big `obj_regularbullet_permanent`
        # of King's final chain is NOT a solid spade — obj_finalchain_Step_0 creates it as the
        # SPIKE FRAME of the chain box: spike.mask_index = box.sprite_index (the hollow box
        # frame), sprite = spr_battlebg_spikes, and spike.x/y = box.x/y (it travels with the
        # box).  Treating its 100x100 bbox as solid made the planner "escape" out of the box
        # interior -> across the frame -> the heart hugged the spike (ring median 3 px, 193/212
        # frames ring<10) -> party wipe.  The safe place is INSIDE the frame (away from its
        # border), like the bouncer.  Small permanent spades (finalchain type 0 grid, 18x17,
        # image_xscale 0.5) stay solid obstacles.
        permanent_big = (name == "obj_regularbullet_permanent"
                         and (u1 - u0) * (v1 - v0) > 3.0 * soul_area)
        if name in BORDER_OBJECTS or permanent_big:
            T = BORDER_THICKNESS if name in BORDER_OBJECTS else FRAME_THICKNESS
            rows += [(u0, v0, u1, v0 + T, bh_, bv_), (u0, v1 - T, u1, v1, bh_, bv_),
                     (u0, v0, u0 + T, v1, bh_, bv_), (u1 - T, v0, u1, v1, bh_, bv_)]
            box_vx, box_vy = bh_, bv_   # the box (walls) travels with its frame
            continue
        # a big SOLID damaging bullet that contains the soul is NOT skipped: the signed
        # distance below lets the planner escape toward the nearest edge.
        rows.append((u0, v0, u1, v1, bh_, bv_))

    # v19 (2026-12-24 19:5x): the roll-out clamp must be the GAME's clamp, not a guess:
    #   solid obj_growtangle (bouncer etc.): heart.x in [l+5, r-22] -> bbox [l+7, r-5]
    #   nonsolid chain box (wavechain 106x66 moving vertically!): same [l+5, r-22] rule
    # The old lim = max(6, 0.09*min(w,h)) was far too loose for the 66-tall wavechain box
    # (center could reach t+6 instead of t+14.5) -> the planner believed the heart could
    # reach rows the game clamps away from; strict sim: wavechain 2-3 hits every wave.
    # bbox margins measured from recordings: solid L/T 6, R/B 5; chain L/T 7, R/B 5.
    hw, hh = (sr - sl) * 0.5, (sbb - st_) * 0.5
    if walls:
        _ml, _mt, _mr, _mb = 6.0, 6.0, 5.0, 5.0
    else:
        _ml, _mt, _mr, _mb = 7.0, 7.0, 5.0, 5.0
    lx0, lx1 = x0 + _ml + hw, x1 - _mr - hw
    ly0, ly1 = y0 + _mt + hh, y1 - _mb - hh
    if lx1 < lx0:
        lx0 = lx1 = (x0 + x1) * 0.5
    if ly1 < ly0:
        ly0 = ly1 = (y0 + y1) * 0.5
    bcx, bcy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    half_diag = max(1.0, 0.5 * math.hypot(bw, bh))
    cap = float(max(36.0, 0.55 * min(bw, bh)))
    K = int(LOOKAHEAD_FRAMES)
    prev = set(prev_keys or ())
    P = None
    if rows:
        B = np.asarray(rows, dtype=np.float64)
        t = np.arange(1, K + 1, dtype=np.float64)[:, None]
        P = np.empty((K, B.shape[0], 4), dtype=np.float64)
        P[:, :, 0] = B[None, :, 0] + B[None, :, 4] * t
        P[:, :, 1] = B[None, :, 1] + B[None, :, 5] * t
        P[:, :, 2] = B[None, :, 2] + B[None, :, 4] * t
        P[:, :, 3] = B[None, :, 3] + B[None, :, 5] * t

    def rollout(keys) -> float:
        dx = ("right" in keys) - ("left" in keys)
        dy = ("down" in keys) - ("up" in keys)
        k = 0.7071 if (dx and dy) else 1.0
        vx, vy = dx * k * speed, dy * k * speed
        cx, cy = scx, scy
        clamped = 0
        min_clear = cap
        hit_at = 0
        last_d = None
        for step_i in range(K):
            t = step_i + 1
            # the clamp bounds move with the box (box_v)
            lo_x = lx0 + box_vx * t; hi_x = lx1 + box_vx * t
            lo_y = ly0 + box_vy * t; hi_y = ly1 + box_vy * t
            if lo_x > hi_x:
                lo_x = hi_x = (lo_x + hi_x) * 0.5
            if lo_y > hi_y:
                lo_y = hi_y = (lo_y + hi_y) * 0.5
            nx, ny = cx + vx, cy + vy
            if nx < lo_x or nx > hi_x or ny < lo_y or ny > hi_y:
                clamped += 1
            cx = min(max(nx, lo_x), hi_x)
            cy = min(max(ny, lo_y), hi_y)
            if P is not None:
                a0 = P[step_i, :, 0]; a1 = P[step_i, :, 2]
                c0 = P[step_i, :, 1]; c1 = P[step_i, :, 3]
                bx0, bx1 = cx - hw, cx + hw
                by0, by1 = cy - hh, cy + hh
                gx = np.maximum(a0 - bx1, bx0 - a1)      # > 0: separated in x
                gy = np.maximum(c0 - by1, by0 - c1)      # > 0: separated in y
                sep = (gx >= 0.0) | (gy >= 0.0)
                # signed distance: positive gap, NEGATIVE = penetration depth (overlap)
                darr = np.where(sep, np.hypot(np.maximum(gx, 0.0), np.maximum(gy, 0.0)),
                                np.maximum(gx, gy))
                d = float(np.min(darr))
                if d < min_clear:
                    min_clear = d
                last_d = d
                if d <= 0.0 and hit_at == 0:
                    hit_at = step_i + 1
        center_norm = math.hypot(cx - (bcx + box_vx * K), cy - (bcy + box_vy * K)) / half_diag
        wall_norm = clamped / float(K)
        if hit_at:
            # collision: prefer it as LATE as possible and, above all, END the roll-out
            # clear of the bullet (final signed clearance): when a big spade spawns on top
            # of the heart, escape toward a direction that actually leaves it (and does not
            # run into the wall while still overlapping vertically, like 'left' did).
            fc = last_d if last_d is not None else -1.0
            score = -100.0 - (K - hit_at) + 0.8 * fc
        else:
            score = min_clear - 0.8 * center_norm - 1.0 * wall_norm
        if keys and set(keys) == prev:
            score += 0.35
        return score

    best_keys = ()
    best_score = -1e18
    stay_score = -1e18
    for keys in _CANDIDATES:
        sc = rollout(keys)
        if not keys:
            stay_score = sc
        if sc > best_score:
            best_score = sc
            best_keys = keys
    if best_keys and best_score > stay_score:
        return list(best_keys)
    return []


def compute_dodge_keys_bridge_v1(state, box=None, prev_keys=None):
    """Old (v1) 2-sample max-min planner — kept for A/B offline evaluation only.

    Same candidate set / scoring shape as `compute_dodge_keys`, but the soul box,
    bullet hitboxes (bboxes) and their per-frame velocities come straight from the
    game (runtime/bullets.txt) instead of CV pixel sampling.
    """
    soul = state.get("soul") or {}
    sb = soul.get("bbox")
    if not sb or len(sb) < 4:
        return None
    sl, st_, sr, sbb = [float(v) for v in sb[0:4]]
    scx, scy = (sl + sr) * 0.5, (st_ + sbb) * 0.5
    speed = float(soul.get("speed") or 4.0)
    if speed <= 0.1:
        speed = 4.0
    walls = state.get("walls") or []
    # v17: King's chain attacks have NO obj_battlesolid (`wall=` empty) and use a non-solid
    # movement box (obj_nonsolid_growtangle) exported as `box=`.  Without this fallback the
    # planner returned None and the daemon fell back to the CV planner (heart stood still
    # while the chain swept over it).
    inner = (inner_box_from_walls(walls, box) if walls else None) or box or state.get("box")
    if inner is None:
        return None
    x0, y0, x1, y1 = [float(v) for v in inner]
    bw, bh = x1 - x0, y1 - y0
    if bw < 20 or bh < 20:
        return None
    bullets = []
    soul_area = max(1.0, (sr - sl) * (sbb - st_))
    for b in (state.get("bullets") or []):
        bb = b.get("bbox") or []
        if len(bb) < 4:
            continue
        # giant overlay objects that CONTAIN the soul (King's growtangle_bouncer = the
        # bouncing box frame the heart rides inside) are not projectiles: as an obstacle
        # they made every candidate's clearance 0 and froze the planner.
        if ((float(bb[2]) - float(bb[0])) * (float(bb[3]) - float(bb[1])) > 3.0 * soul_area
                and float(bb[0]) <= scx <= float(bb[2]) and float(bb[1]) <= scy <= float(bb[3])):
            continue
        bh = float(b.get("hs") or 0.0)
        bv = float(b.get("vs") or 0.0)
        if abs(bh) < 1e-6 and abs(bv) < 1e-6:
            # controller-moved bullets (King's chain pieces / skychain / fadechain) report
            # hspeed=vspeed=0; the bridge exports their real displacement as mdx/mdy.
            # Without this the planner treated the chain as stationary and stood in it.
            bh = float(b.get("mdx") or 0.0)
            bv = float(b.get("mdy") or 0.0)
        bullets.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]), bh, bv))
    step = float(np.clip(0.17 * min(bw, bh), 8.0, 24.0))
    cap = float(max(36.0, 0.55 * min(bw, bh)))
    lim = max(6.0, 0.09 * min(bw, bh))
    lx0, lx1, ly0, ly1 = x0 + lim, x1 - lim, y0 + lim, y1 - lim
    bcx, bcy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    half_diag = max(1.0, 0.5 * math.hypot(bw, bh))
    prev = set(prev_keys or ())
    horizon = step / speed  # frames

    def clear(ox, oy, t):
        bx0 = sl + ox; bx1 = sr + ox; by0 = st_ + oy; by1 = sbb + oy
        best = cap
        for (u0, v0, u1, v1, hs, vs) in bullets:
            a0 = u0 + hs * t; a1 = u1 + hs * t; c0 = v0 + vs * t; c1 = v1 + vs * t
            dx = max(a0 - bx1, bx0 - a1, 0.0)
            dy = max(c0 - by1, by0 - c1, 0.0)
            d = math.hypot(dx, dy)
            if d < best:
                best = d
        return best

    best_keys = ()
    best_score = -1e9
    stay_score = -1e9
    for keys in _CANDIDATES:
        if keys:
            dx = ("right" in keys) - ("left" in keys)
            dy = ("down" in keys) - ("up" in keys)
            k = 0.7071 if (dx and dy) else 1.0
            ox, oy = dx * k * step, dy * k * step
        else:
            ox = oy = 0.0
        tcx, tcy = scx + ox, scy + oy
        ccx, ccy = min(max(tcx, lx0), lx1), min(max(tcy, ly0), ly1)
        rx, ry = ccx - scx, ccy - scy
        d = min(clear(rx * 0.5, ry * 0.5, 0.5 * horizon), clear(rx, ry, horizon))
        wall = math.hypot(tcx - ccx, tcy - ccy)
        score = min(d, cap) - 1.2 * wall - 1.5 * (math.hypot(ccx - bcx, ccy - bcy) / half_diag)
        if keys and set(keys) == prev:
            score += 0.6
        if not keys:
            stay_score = score
        if score > best_score:
            best_score = score
            best_keys = keys
    if best_keys and best_score > stay_score:
        return list(best_keys)
    return []


def compute_dodge_keys(
    arr: np.ndarray,
    box: Tuple[int, int, int, int],
    soul_hint: Optional[Tuple[float, float]] = None,
    prev_keys: Optional[Sequence[str]] = None,
    prev_sprites: Optional[Dict[str, np.ndarray]] = None,
    prev_dt: float = 0.0,
    stats: Optional[Dict[str, object]] = None,
) -> List[str]:
    """Pick steering keys that maximise clearance from bullets over the next ~0.2s.

    Scores 8 directions plus staying put at two look-ahead distances and keeps the
    candidate with the largest minimum distance to any bullet pixel (a "max-min" escape).
    When the previous frame's sprites are given (`{"centroids", "counts"}` in this view's
    coordinates), each bullet's velocity is estimated from its centroid and the bullets
    are extrapolated to the moment the soul reaches each candidate.  Wall clipping, a mild
    pull toward the box centre and hysteresis break the ties.
    `soul_hint` is the last known soul position, used while the soul blinks (i-frames).
    `stats` (optional) receives this frame's sprites for the next call.
    """
    x0, y0, x1, y1 = box
    bw, bh = float(x1 - x0), float(y1 - y0)
    if bw < 10 or bh < 10:
        return []
    soul = find_red_soul(arr, box)
    if soul is None:
        soul = soul_hint
    if soul is None:
        return []
    sx = min(max(float(soul[0]), x0 + 1.0), x1 - 1.0)
    sy = min(max(float(soul[1]), y0 + 1.0), y1 - 1.0)

    bxs, bys, ids, cents, counts = _bullet_samples(arr, box, sx, sy)
    svx = np.zeros(len(bxs), dtype=np.float32)
    svy = np.zeros(len(bxs), dtype=np.float32)
    if prev_sprites is not None and len(bxs):
        pvx, pvy = _sprite_velocities(cents, counts, prev_sprites.get("centroids"), prev_sprites.get("counts"), prev_dt)
        svx = pvx[ids]
        svy = pvy[ids]
    if stats is not None:
        stats["centroids"] = cents
        stats["counts"] = counts

    step = float(np.clip(0.17 * min(bw, bh), 4.0, 12.0))
    cap = float(max(18.0, 0.55 * min(bw, bh)))
    lim = max(3.0, 0.09 * min(bw, bh))
    lx0, lx1, ly0, ly1 = x0 + lim, x1 - lim, y0 + lim, y1 - lim
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    half_diag = max(1.0, 0.5 * math.hypot(bw, bh))
    prev = set(prev_keys or ())
    horizon = step / _SOUL_SPEED
    has_bullets = len(bxs) > 0

    def clear(px: float, py: float, t: float) -> float:
        if not has_bullets:
            return cap
        return float(np.min(np.hypot(bxs + svx * t - px, bys + svy * t - py)))

    best_keys: Tuple[str, ...] = ()
    best_score = -1e9
    stay_score = -1e9
    for keys in _CANDIDATES:
        if keys:
            dx = ("right" in keys) - ("left" in keys)
            dy = ("down" in keys) - ("up" in keys)
            k = 0.7071 if (dx and dy) else 1.0
            tx, ty = sx + dx * k * step, sy + dy * k * step
            hx, hy = sx + dx * k * step * 0.5, sy + dy * k * step * 0.5
        else:
            tx = hx = sx
            ty = hy = sy
        c2x, c2y = min(max(tx, lx0), lx1), min(max(ty, ly0), ly1)
        c1x, c1y = min(max(hx, lx0), lx1), min(max(hy, ly0), ly1)
        d = min(clear(c1x, c1y, 0.5 * horizon), clear(c2x, c2y, horizon))
        wall = math.hypot(tx - c2x, ty - c2y)
        score = min(d, cap) - 1.2 * wall - 1.5 * (math.hypot(c2x - cx, c2y - cy) / half_diag)
        if keys and set(keys) == prev:
            score += 0.6
        if not keys:
            stay_score = score
        if score > best_score:
            best_score = score
            best_keys = keys
    if best_keys and best_score > stay_score:
        return list(best_keys)
    return []


def inspect_battle_state(img: Image.Image) -> Dict[str, object]:
    arr, _ = _to_small_rgb(img, target_w=SMALL_W)
    box = find_dodge_box(arr)
    battle = is_battle_active(arr) or (box is not None)
    atk = battle and (box is None) and has_attack_bar(arr)
    spareable = battle and has_spareable_yellow(arr)
    if box is not None:
        phase = "dodge_box"
    elif atk:
        phase = "attack_bar"
    elif battle:
        phase = "battle_menu"
    else:
        phase = "none"
    return {
        "in_battle": battle,
        "phase": phase,
        "spareable_yellow": spareable,
        "dodge_box": list(box) if box else None,
    }


# --------------------------------------------------------------------------- battle intents
# The model speaks intents, the harness validates them against the visible state and turns
# them into keys.  TP costs / command names follow DELTARUNE chapter 1.
BATTLE_COMMANDS = ("fight", "act", "magic", "item", "mercy", "defend")
PARTY_MEMBERS = ("kris", "ralsei", "susie")
PARTY_ALIASES = {
    "kris": "kris", "克里斯": "kris",
    "ralsei": "ralsei", "拉尔赛": "ralsei", "拉尔塞": "ralsei",
    "susie": "susie", "苏西": "susie",
}
SPELL_TP_COST = {"heal_prayer": 32, "pacify": 16, "rude_buster": 50}
SPELL_ALIASES = {
    "heal_prayer": {"heal_prayer", "heal prayer", "heal", "healprayer", "治愈祈祷", "治愈", "治疗", "回血"},
    "pacify": {"pacify", "安抚", "pacify(安抚)"},
    # Susie's spell (scr_spellinfo case 4: name 粗暴碎击, cost 125 -> 50 TP; 100 -> 40 TP with her axe)
    "rude_buster": {"rude_buster", "rude buster", "rudebuster", "rude", "粗暴碎击", "粗暴碎击!", "碎击"},
}
HEAL_SPELLS = {"heal_prayer"}
# Battle menus: Kris = [FIGHT, ACT, ITEM, SPARE, DEFEND]; Susie / Ralsei =
# [FIGHT, MAGIC, ITEM, SPARE, DEFEND] -- only Kris has ACT, the others' 2nd slot is MAGIC.
MAGIC_USERS = ("ralsei", "susie")
# The harness can drive these menus today (verified against live frames).  act / magic / item
# are validated (three-layer ACT rule, TP cost, targets) but still need raw keys until their
# submenus have been verified.
EXECUTABLE_COMMANDS = ("fight", "defend", "mercy")


def _norm_name(raw: object) -> str:
    return str(raw or "").strip().lower().replace(" ", "_").replace("-", "_")


def resolve_spell(raw: str) -> Optional[str]:
    key = _norm_name(raw)
    for spell, aliases in SPELL_ALIASES.items():
        if key in {_norm_name(a) for a in aliases}:
            return spell
    return None


def estimate_tp_pct(arr: np.ndarray) -> float:
    """Approximate TP gauge percentage (0-100) from the orange fill of the vertical bar.

    The bar has pointed ends, so the estimate is only accurate to about +-5 percentage
    points; validators keep a safety margin and never trust a border-line value.
    """
    h, w, _ = arr.shape
    x0, x1 = int(w * 0.04), int(w * 0.20)
    y0, y1 = int(h * 0.10), int(h * 0.52)
    roi = arr[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    r = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    b = roi[:, :, 2].astype(np.int16)
    red = (r > 95) & (r < 175) & (g < 45) & (b < 45)
    orange = (r > 200) & (g > 110) & (g < 200) & (b < 90)
    bar = red | orange
    colcnt = np.sum(bar, axis=0)
    cols = np.where(colcnt >= max(3, int((y1 - y0) * 0.15)))[0]
    if len(cols) == 0:
        return 0.0
    cx0, cx1 = int(cols.min()), int(cols.max()) + 1
    width = cx1 - cx0
    rows_red = np.sum(red[:, cx0:cx1], axis=1)
    rows_orange = np.sum(orange[:, cx0:cx1], axis=1)
    rows_bar = np.where((rows_red + rows_orange) >= max(2, int(width * 0.5)))[0]
    if len(rows_bar) == 0:
        return 0.0
    top, bottom = int(rows_bar.min()), int(rows_bar.max())
    span = np.arange(len(rows_orange))
    orange_rows = int(np.sum((rows_orange >= max(1, int(width * 0.4))) & (span >= top) & (span <= bottom)))
    return float(100.0 * orange_rows / max(1, bottom - top + 1))


def estimate_party_hp(arr: np.ndarray) -> Dict[str, Dict[str, object]]:
    """Per-member HP bar fill (0-100) and alive flag from the bottom status row.

    A bar is a thick horizontal run of the member colour followed by a dark-red remainder;
    menu box borders are thin lines and are filtered out by the thickness requirement.
    """
    h, w, _ = arr.shape
    y0, y1 = int(h * 0.58), int(h * 0.77)
    band = arr[y0:y1]
    out: Dict[str, Dict[str, object]] = {}
    if band.size == 0 or band.shape[0] < 3:
        return out
    r = band[:, :, 0].astype(np.int16)
    g = band[:, :, 1].astype(np.int16)
    b = band[:, :, 2].astype(np.int16)
    colours = {
        "kris": (r < 90) & (g > 170) & (b > 170),
        "ralsei": (r < 110) & (g > 195) & (b < 110),
        # Susie's HP bar fill is magenta (255,0,255) — seen in the K.Round solo battle
        "susie": (r > 200) & (g < 60) & (b > 200),
    }
    darkred = (r > 95) & (r < 190) & (g < 45) & (b < 45)
    for name, mask in colours.items():
        thick = mask & np.roll(mask, 1, axis=0) & np.roll(mask, -1, axis=0)
        thick[0, :] = False
        thick[-1, :] = False
        rowsum = np.sum(thick, axis=1)
        if rowsum.size == 0 or int(rowsum.max()) < 3:
            out[name] = {"hp_pct": 0.0, "alive": False}
            continue
        best = (0, 0, 0, 0)  # row, x0, x1, run length
        for ry in np.where(rowsum >= 3)[0]:
            xs = np.where(thick[ry])[0]
            start = prev = int(xs[0])
            for x in xs[1:]:
                x = int(x)
                if x == prev + 1:
                    prev = x
                else:
                    if prev - start + 1 > best[3]:
                        best = (int(ry), start, prev, prev - start + 1)
                    start = prev = x
            if prev - start + 1 > best[3]:
                best = (int(ry), start, prev, prev - start + 1)
        ry, fx0, fx1, fill = best
        remainder = 0
        x = fx1 + 1
        while x < w and darkred[ry, x]:
            remainder += 1
            x += 1
        frac = 100.0 * fill / max(1, fill + remainder)
        out[name] = {"hp_pct": round(frac, 1), "alive": True}
    return out


def find_battle_menu_cursor(img: Image.Image) -> Optional[int]:
    """Index (0..4) of the highlighted battle command icon, or None when not on a menu.

    The active actor's command row shows the selected icon as a solid yellow block (the
    others are orange outlines); icons repeat every 35 px in the 640x480 view.
    GML (obj_battlecontroller_Step_0, cursor movement): left: 0 -> 4, right: 4 -> 0 --
    the menu cursor WRAPS, so `left x5` is an identity, NOT a clamp to FIGHT.  The key
    sequences must move from the actual cursor position (an unknown cursor used to send
    e.g. FIGHT's keys into ITEM -> "Kris阅读了手册" with zero damage).
    """
    try:
        v = np.asarray(img.convert("RGB").resize((640, 480), Image.NEAREST)).astype(np.int32)
    except Exception:
        return None
    R, G, B = v[..., 0], v[..., 1], v[..., 2]
    yellow = (R > 200) & (G > 180) & (B < 120)
    band = yellow[300:400, :]
    cols = band.sum(axis=0)
    idx = np.where(cols >= 6)[0]
    if len(idx) == 0:
        return None
    runs = []
    s = pr = int(idx[0])
    for c in idx[1:]:
        c = int(c)
        if c <= pr + 10:
            pr = c
        else:
            runs.append((s, pr))
            s = c
            pr = c
    runs.append((s, pr))
    blocks = []
    for a, b in runs:
        if 24 <= b - a + 1 <= 42:
            ys = np.where(yellow[300:400, a:b + 1].sum(axis=1) >= 6)[0]
            if len(ys) >= 14:
                blocks.append((a, b, 300 + int(ys.min()), 300 + int(ys.max())))
    if len(blocks) != 1:
        return None
    a, b, ya, yb = blocks[0]
    warm = (R > 150) & (G > 80) & (B < 120)
    n = 0
    for k in range(1, 5):
        x0 = a - 35 * k
        if x0 < 0:
            break
        if warm[ya - 2:yb + 3, max(0, x0 - 2):x0 + 32].sum() >= 30:
            n += 1
        else:
            break
    return n


_CHAR_NAMES = {1: "kris", 2: "susie", 3: "ralsei"}
_ACT_ACTOR_LABEL = {0: "kris", 1: "kris", 2: "susie", 3: "ralsei", 4: "susie+ralsei"}


def build_battle_options(bs: Dict[str, object]) -> Dict[str, object]:
    """LIVE battle options from the bridge (v15, game tables, refreshed every 8 frames).

    Source: global.monster/monstername/monsterhp/mercymod/mercymax (enemies),
    global.canact/actname/actcost/actactor (ACT), global.spell/spellcost/spelltarget/
    spellnameb (MAGIC; char ids 1=Kris, 2=Susie, 3=Ralsei), global.item/itemname +
    scr_iteminfo (usable/target).  Commands are the fixed 5-icon menu: Kris has ACT in
    slot 2, Susie/Ralsei have MAGIC there; everyone has FIGHT/ITEM/MERCY/DEFEND.
    """
    # accepts EITHER the full bridge state (battle= + enem/act/spell/item lines) OR the
    # bare `battle` dict (legacy tests): battle fields live under bs["battle"] when present.
    b = bs.get("battle") if isinstance(bs.get("battle"), dict) else bs
    tension = float(b.get("tension") or 0.0)
    tp = round(tension / 2.5, 1)
    party = []
    present: Dict[str, Dict[str, object]] = {}
    for slot, it in enumerate(b.get("party") or []):
        cid = int(it.get("char") or 0)
        name = _CHAR_NAMES.get(cid)
        if not name:
            continue
        hp = float(it.get("hp") or 0.0)
        mx = float(it.get("maxhp") or 0.0)
        commands = ["fight", "act" if cid == 1 else "magic", "item", "mercy", "defend"]
        party.append({"name": name, "char_id": cid, "slot": slot, "hp": hp, "maxhp": mx,
                      "alive": hp > 0, "commands": commands})
        present[name] = {"slot": slot, "alive": hp > 0, "char_id": cid}
    enem_rows = {int(e.get("slot", -1)): e for e in (bs.get("enem") or [])}
    enemies = []
    for slot in sorted(enem_rows):
        e = enem_rows[slot]
        hp = float(e.get("hp") or 0.0)
        acts = []
        raw_acts = [a for a in (bs.get("acts") or []) if int(a.get("enemy", -1)) == slot]
        name_counts: Dict[str, int] = {}
        for a in raw_acts:
            nm = str(a.get("name") or "")
            name_counts[nm] = name_counts.get(nm, 0) + 1
        for a in raw_acts:
            aa = int(a.get("actor") or 1)
            need = []
            if aa in (2, 4):
                need.append("susie")
            if aa in (3, 4):
                need.append("ralsei")
            why = ""
            for m in need:
                info = present.get(m)
                if not info:
                    why = f"需要 {m} 一起行动，但 {m} 不在队伍里"
                    break
                if not info.get("alive"):
                    why = f"需要 {m} 一起行动，但 {m} 已倒下"
                    break
            cost_t = float(a.get("cost_tension") or 0.0)
            cost_tp = round(cost_t / 2.5, 1)
            affordable = tension + 0.5 >= cost_t
            if not why and not affordable:
                why = f"TP 不足（需要 {cost_tp:.0f}%，当前 {tp:.0f}%）"
            nm = str(a.get("name") or "")
            actor = _ACT_ACTOR_LABEL.get(aa, "kris")
            # same visible name can belong to different performers (King: 交谈 by Kris /
            # Susie / Ralsei are 3 menu entries) -> expose a disambiguated `label` the
            # model can copy into `action`; plain `name` still works for unique names.
            label = nm
            if name_counts.get(nm, 0) > 1 and actor not in nm:
                label = f"{nm}({actor})"
            acts.append({"slot": int(a.get("slot") or 0), "name": nm, "label": label,
                         "cost_tp": cost_tp, "cost_tension": cost_t,
                         "actor": actor, "actor_id": aa,
                         "available": not why, "why": why})
        mmax = float(e.get("mercymax") or 0.0)
        mmod = float(e.get("mercymod") or 0.0)
        status = int(e.get("status") or 0)
        enemies.append({"slot": slot, "name": str(e.get("name") or ""), "hp": hp,
                        "maxhp": float(e.get("maxhp") or 0.0), "atk": float(e.get("atk") or 0.0),
                        "status": status, "tired": status == 1,
                        "mercymod": mmod, "mercymax": mmax,
                        "spareable": mmax > 0 and mmod >= mmax,
                        "acts": acts})
    spells: Dict[str, List[Dict[str, object]]] = {"kris": [], "susie": [], "ralsei": []}
    for s in (bs.get("spells") or []):
        cid = int(s.get("char_id") or 0)
        name = _CHAR_NAMES.get(cid)
        if not name or name == "kris":
            continue  # Kris has ACT in slot 2, not MAGIC (global.spell[1][0]=7 is a placeholder)
        cost_t = float(s.get("cost_tension") or 0.0)
        target = int(s.get("target") or 0)
        spells[name].append({"slot": int(s.get("slot") or 0), "id": int(s.get("spell_id") or 0),
                             "name": str(s.get("nameb") or s.get("name") or ""),
                             "name_full": str(s.get("name") or ""),
                             "cost_tp": round(cost_t / 2.5, 1), "cost_tension": cost_t,
                             "target": {0: "none", 1: "party", 2: "enemy"}.get(target, "none"),
                             "affordable": tension + 0.5 >= cost_t})
    items = []
    for it in (bs.get("items") or []):
        items.append({"slot": int(it.get("slot") or 0), "id": int(it.get("item_id") or 0),
                      "name": str(it.get("name") or ""), "usable": bool(it.get("usable")),
                      "target": {0: "self", 1: "party", 2: "all_party"}.get(int(it.get("target") or 0), "self")})
    turn = _CHAR_NAMES.get(int(b.get("char") or 0))
    return {"actor": turn, "tp_pct": tp, "party": party, "enemies": enemies,
            "spells": spells, "items": items,
            "source": "game_tables"}


def battle_ui_state(img: Image.Image) -> Dict[str, object]:
    """Structured battle state for validators and prompts (phase, TP, party, spareable).

    TP and party bars only exist in battle; outside battle they are reported as None / {}
    so the model is never told "Kris is down" on the overworld screen.
    """
    arr, _ = _to_small_rgb(img, target_w=SMALL_W)
    st = inspect_battle_state(img)
    if st["in_battle"]:
        st["tp_pct"] = round(estimate_tp_pct(arr), 1)
        st["party"] = estimate_party_hp(arr)
    else:
        st["tp_pct"] = None
        st["party"] = {}
    try:
        st["cursor"] = find_battle_menu_cursor(img)
    except Exception:
        st["cursor"] = None
    # v10 (harness10): the game itself exports the battle menu state (turn actor + command
    # cursor, from global.bmenucoord / global.charturn).  Prefer the SOURCE over the
    # screenshot heuristics: the yellow-block cursor read was flaky (2026-12-24 step 4653:
    # read 4 while the cursor was 0 -> right x2 landed on ITEM -> "Ralsei阅读了手册!").
    try:
        from . import bridge as _bridge
        _full = _bridge.read_state() or {}
        bs = _full.get("battle")
    except Exception:
        _full = {}
        bs = None
    if isinstance(bs, dict):
        st["battle_source"] = True
        st["actor"] = {1: "kris", 2: "susie", 3: "ralsei"}.get(int(bs.get("char", -1)))
        # TP straight from the source: global.tension / 2.5 == TP% (scr_spellinfo costs:
        # heal_prayer 80 -> 32%, pacify 40 -> 16%, Rude Buster 125 -> 50%).  The CV orange
        # bar estimate is +-3% off; trust the source when present.
        try:
            if bs.get("tension") is not None and st.get("in_battle"):
                st["tp_pct"] = round(float(bs.get("tension")) / 2.5, 1)
        except Exception:
            pass
        st["bmenuno"] = int(bs.get("bmenuno", -1))
        st["myfight"] = int(bs.get("myfight", -1))
        # Battle dialogue / turn execution (source: myfight == 3 = scr_endturn / scr_mnendturn
        # -> "回合执行中"): the ACT Talk / enemy taunts / narration textboxes play here and
        # the command menu is NOT open.  The CV still calls it "battle_menu", so the model
        # kept sending battle orders while Susie's dialogue box was waiting for enter
        # (2026-12-24 King battle: "行了，听着。" / Ralsei queued to heal).  When the writer
        # textbox is showing (bridge dlg non-empty), report phase battle_dialogue instead.
        try:
            _dlg = str((_bridge.read_state() or {}).get("dlg") or "").strip()
        except Exception:
            _dlg = ""
        # 2026-12-24: the King's in-battle speech bubble arrives with myfight == -1 (not 3)
        # and the CV hint stays "active" (the bubble is not a bottom textbox), so the model
        # was told "battle_busy" and did not know it was dialogue.  Any non-menu source
        # state with writer text showing is a battle dialogue the model must advance with
        # dialogue/enter — report battle_dialogue for myfight 3 as well as -1 (and other
        # non-zero states), only falling back to battle_busy when there is no text.
        if (st["in_battle"] and _dlg and str(st.get("phase")) in ("battle_menu", "none")
                and int(bs.get("myfight", -1)) == 3):
            st["phase"] = "battle_dialogue"
        # Any other non-menu source state (myfight 1/4/-1 ... or a submenu bmenuno != 0):
        # the CV still says battle_menu, but there is no command menu to drive (myfight=-1
        # / bmenuno=3 during the King fight made the model fumble raw keys & read bmenuno
        # as the cursor).  Report battle_busy so battle intents wait / get told why.
        if (st["in_battle"] and _dlg and str(st.get("phase")) in ("battle_menu", "none")
                and int(bs.get("myfight", 0)) in (3, -1, 4)):
            # non-menu speech states + writer text present: myfight=-1 King speech bubble,
            # 3 = endturn text, 4 = turn narration ("Ralsei施展了治疗祷言！") which also waits
            # for enter (lead hands-on 12:58: stuck on it while phase said battle_busy).
            # NOT myfight 1 (attack bar): the dlg there is stale and Enter there hits the
            # attack bar (12:52).
            st["phase"] = "battle_dialogue"
        if (st["in_battle"] and str(st.get("phase")) in ("battle_menu", "none")
                and (int(bs.get("myfight", 0)) != 0 or int(bs.get("bmenuno", 0)) != 0)):
            st["phase"] = "battle_busy"
        # source party HP (exact; chars 1=kris 2=susie 3=ralsei) replaces the CV bars
        try:
            srcparty = {}
            for it in (bs.get("party") or []):
                name = {1: "kris", 2: "susie", 3: "ralsei"}.get(int(it.get("char", -1)))
                if not name:
                    continue
                hp = float(it.get("hp") or 0.0)
                mx = float(it.get("maxhp") or 0.0)
                srcparty[name] = {"hp": hp, "maxhp": mx,
                                  "hp_pct": round(100.0 * hp / mx, 1) if mx > 0 else 0.0,
                                  "alive": hp > 0}
            if srcparty:
                st["party_source"] = True
                if st["in_battle"]:
                    st["party"] = srcparty
        except Exception:
            pass
        if st["in_battle"] and int(bs.get("myfight", -1)) == 0 and int(bs.get("bmenuno", 0)) == 0:
            st["cursor"] = int(bs["coord"][0])  # the command row cursor, straight from bmenucoord[0][charturn]
        # v15: LIVE options (what can actually be chosen right now) from the game tables
        # ONLY while a battle is on screen: global.monster[]/monsterhp[] keep stale values
        # from the last battle in the overworld (observed: throneroom showed 3x20HP monsters),
        # so outside battle they must not be exposed as selectable enemies.
        if st.get("in_battle"):
            try:
                # full bridge state carries BOTH battle= and the live option tables
                opts = build_battle_options(_full)
                if opts.get("enemies") or opts.get("party"):
                    st["options"] = opts
                en = opts.get("enemies") or []
                if en:
                    st["spareable"] = bool(any(e.get("spareable") for e in en))
                    st["spareable_enemy"] = next((e["name"] for e in en if e.get("spareable")), None)
            except Exception:
                pass
        if int(bs.get("myfight", -1)) == 1 and st.get("in_battle"):
            try:
                from . import bridge as _bridge2
                _atk = _bridge2.read_attack()
            except Exception:
                _atk = None
            if _atk is not None:
                st["attack_points"] = _atk.get("points")
                st["attack_bolts"] = _atk.get("bolts")
    return st


def validate_battle_order(order: Dict[str, object], state: Dict[str, object]) -> Optional[str]:
    """Check one battle intent; return None when valid, else a human-readable reason.

    Designed around the three-layer ACT rule (command + target + specific act) and the TP
    cost of spells (a spell you cannot afford is invalid, never a silent no-op).  Intents
    that are valid but not automatable yet return a reason starting with '未启用'.
    """
    actor_raw = str(order.get("actor") or "").strip()
    if not actor_raw:
        return "缺少 actor（kris / ralsei）"
    actor = PARTY_ALIASES.get(actor_raw.lower(), _norm_name(actor_raw))
    if actor not in PARTY_MEMBERS:
        return f"未知角色 '{actor_raw}'（可用：kris、ralsei）"
    if not state.get("in_battle"):
        return "当前不在战斗中"
    if str(state.get("phase")) == "battle_busy":
        return ("战斗中正在演出/过渡/子菜单（myfight=%s, bmenuno=%s）：现在不是指令菜单。"
                "等回到 myfight=0 且 bmenuno=0 的指令菜单再下 battle 指令；"
                "若 bmenuno != 0（子菜单，如 3=选目标）可按 x 取消回菜单，或 enter 确认当前项。"
                % (state.get("myfight"), state.get("bmenuno")))
    if str(state.get("phase")) == "battle_dialogue":
        return ("战斗中正在播对话/演出（battle.phase=battle_dialogue，如 ACT Talk 后 Susie 说话、"
                "敌人台词/旁白）：先用 enter 或 dialogue 动作逐页推进，等回到指令菜单（battle.phase=battle_menu）再下 battle 指令")
    if str(state.get("phase")) in ("dodge_box", "attack_bar"):
        return "现在不是选指令阶段（攻击条/弹幕中），等回到指令菜单再下指令"
    if str(state.get("phase")) != "battle_menu":
        return "指令菜单尚未出现"
    turn_actor = str(state.get("actor") or "")
    if turn_actor and turn_actor != actor:
        # source state (harness10): whose turn it is = the menu's actor.  Sending another
        # member's keys would act as the WRONG actor (the menu is per-actor).
        return f"现在轮到 {turn_actor} 行动（菜单显示 {turn_actor}），不是 {actor}；请给 {turn_actor} 下指令"
    party = state.get("party") or {}
    info = party.get(actor) if isinstance(party, dict) else None
    if isinstance(info, dict) and info.get("alive") is False:
        # "not in this battle" and "downed" look the same in the CV estimate; the usable
        # actors are those with a bar (alive True) or no estimate at all.  Important for
        # Susie's solo battles (e.g. K.Round): kris/ralsei are not present, so use susie.
        usable = [m for m in PARTY_MEMBERS
                  if not isinstance(party.get(m), dict) or party.get(m, {}).get("alive") is not False]
        hint = ("；当前可用队员：" + "/".join(usable)) if usable else ""
        return f"{actor} 不在场或已倒下，不能行动（选其他队员的指令{hint}）"

    command = _norm_name(order.get("command"))
    if command not in BATTLE_COMMANDS:
        return f"未知指令 '{order.get('command')}'（可用：fight、act、magic、item、mercy、defend）"
    target_raw = str(order.get("target") or "").strip()
    target = PARTY_ALIASES.get(target_raw.lower(), target_raw)
    action_raw = str(order.get("action") or "").strip()

    if command == "defend":
        return None
    if command == "fight":
        if target_raw and target_raw.lower() not in ("first", "1", "第一个"):
            return "当前自动执行只能攻击第一个敌人：fight 的 target 请留空；要换目标请用原始按键"
        return None
    if command == "mercy":
        if not state.get("spareable"):
            return "敌人还不可饶恕（名字未变黄/★），mercy 无效"
        return None
    if command == "act":
        # three layers: ACT command + target enemy + the specific act
        if not target_raw:
            return "act 缺少行动对象：act 需要『行动命令 + 目标对象 + 具体行动』三层，请填 target"
        if not action_raw:
            return "act 缺少具体行动：act 需要『行动命令 + 目标对象 + 具体行动』三层，请填 action（如 查看 / 劝说）"
        return (f"未启用：act（{actor} -> {target_raw} / {action_raw}）暂不支持自动执行；"
                "ACT 只有 Kris 有（第 2 格）；Susie/Ralsei 没有 ACT（第 2 格是 MAGIC）。"
                "ACT 子菜单纯文本看不到，别用原始按键硬试（会卡在菜单里）。"
                "需要输出就改用 fight（或 Susie 的 magic rude_buster），攒 TP/减伤用 defend，"
                "敌人可饶恕时用 mercy。")
    if command == "magic":
        if actor not in MAGIC_USERS:
            return f"{actor} 没有 MAGIC（Kris 的第 2 格是 ACT；有 MAGIC 的是 Susie、Ralsei）"
        if not action_raw:
            return "magic 缺少具体法术：请填 action（Susie: rude_buster；Ralsei: heal_prayer / pacify）"
        spell = resolve_spell(action_raw)
        if spell is None:
            return f"未知法术 '{action_raw}'（Susie: rude_buster；Ralsei: heal_prayer、pacify）"
        if spell == "rude_buster" and actor != "susie":
            return "rude_buster 是 Susie 的法术（Ralsei 用 heal_prayer / pacify）"
        if spell != "rude_buster" and actor == "susie":
            return f"susie 不会 {spell}（Susie 的 MAGIC 是 rude_buster；heal_prayer/pacify 是 Ralsei 的）"
        cost = SPELL_TP_COST.get(spell, 0)
        tp = float(state.get("tp_pct") or 0.0)
        if cost and tp + 5.0 < cost:
            return f"TP 不足：当前约 {tp:.0f}%，{spell} 需要 {cost}%（无效施法，未执行）"
        if spell in HEAL_SPELLS:
            if not target_raw:
                return "heal_prayer 缺少目标：请填 target（kris / ralsei）"
            if target not in PARTY_MEMBERS:
                return f"heal_prayer 的目标 '{target_raw}' 不是队员（kris / ralsei）"
        else:  # pacify
            if not target_raw:
                return "pacify 缺少目标：请填 target（敌人名）"
        return None
    if command == "item":
        if not action_raw:
            return "item 缺少具体道具：请填 action（道具名）"
        if target_raw and target not in PARTY_MEMBERS and target_raw.lower() not in ("first", "1"):
            return f"item 目标 '{target_raw}' 不是队员（kris / ralsei）"
        return f"未启用：item '{action_raw}' 已校验，但自动执行尚未开放，请用原始按键使用（图标 3 → 道具 → 目标）"
    return "未知指令"


# command icon index in the 5-icon battle menu.  Kris: [FIGHT, ACT, ITEM, SPARE, DEFEND];
# Ralsei: [FIGHT, MAGIC, ITEM, SPARE, DEFEND].  (act/magic/item are not auto-executed
# except heal_prayer/pacify; their index is kept for completeness.)
_CMD_ICON = {"fight": 0, "act": 1, "magic": 1, "item": 2, "mercy": 3, "defend": 4}


def battle_icon_index(command: object) -> Optional[int]:
    """Icon index (0..4) the command menu must highlight for this command."""
    return _CMD_ICON.get(_norm_name(command))


def battle_order_keys(order: Dict[str, object], cursor: Optional[int] = None) -> List[str]:
    """Key presses that drive the command menu for one executable battle intent.

    `cursor` is the currently highlighted icon index (0..4) from
    find_battle_menu_cursor / battle_ui_state["cursor"].  The menu cursor WRAPS
    (GML: left 0->4, right 4->0), so the keys move by (target - cursor) % 5.  With
    cursor=None the legacy "left x5 then right x target" sequence is returned; it is
    only correct when the cursor was already on FIGHT (left x5 is an identity).
    """
    command = _norm_name(order.get("command"))
    target = _CMD_ICON.get(command)
    if target is None:
        return []
    if cursor is None:
        move = ["left"] * 5 + ["right"] * target
    else:
        move = ["right"] * ((int(target) - int(cursor)) % 5)
    if command == "fight":
        return move + ["enter", "enter"]
    if command == "defend":
        return move + ["enter"]
    if command == "mercy":
        return move + ["enter", "enter"]
    if command == "magic":
        # Ralsei's spell list: Pacify is the first entry, Heal Prayer the second.
        spell = resolve_spell(str(order.get("action") or ""))
        if spell == "heal_prayer":
            keys = move + ["enter", "down", "enter"]
            # target menu: party list in order kris, ralsei
            if str(order.get("target") or "").strip().lower() in ("ralsei", "2"):
                keys += ["right"]
            keys += ["enter"]
            return keys
        if spell == "pacify":
            return move + ["enter", "enter", "enter"]
        if spell == "rude_buster":
            # Susie's spell list: Rude Buster is the first entry; target = the first enemy
            return move + ["enter", "enter", "enter"]
    return []


def run_battle_reflex(
    hwnd: int,
    kbd: KeyboardController,
    max_duration_s: float = 14.0,
    log_fn=None,
) -> Dict[str, object]:
    """Legacy blocking reflex loop (one call = one enemy turn).

    Superseded by `BattleReflexDaemon`, which runs concurrently with the LLM turn;
    kept for manual single-shot use.
    """
    t0 = time.time()
    dodges = 0
    hits = 0
    saw_reflex = False
    idle_since: Optional[float] = None
    last_hit_t = 0.0

    try:
        while (time.time() - t0) < max_duration_s:
            img = capture_window_client(hwnd)
            arr, _ = _to_small_rgb(img, target_w=SMALL_W)
            box = find_dodge_box(arr)

            if box is not None:
                saw_reflex = True
                idle_since = None
                keys = compute_dodge_keys(arr, box)
                if keys:
                    kbd.hold_combo(keys, 35)
                    dodges += 1
                else:
                    time.sleep(0.02)
                continue

            battle = is_battle_active(arr)
            if battle:
                timing = find_attack_timing(arr)
                if timing is not None:
                    saw_reflex = True
                    idle_since = None
                    target_right, white_xs = timing
                    # Sweeping right -> left toward cyan target box (~x=61..64 at 320w).
                    # Trigger slightly early (+5 px lead) to compensate for capture + key latency.
                    hit_threshold = (target_right + 5.0) if target_right is not None else (arr.shape[1] * 0.24)
                    should_hit = any(wx <= hit_threshold for wx in white_xs)
                    now = time.time()
                    if should_hit and (now - last_hit_t >= 0.28):
                        kbd.tap("enter", hold_ms=40)
                        hits += 1
                        last_hit_t = now
                    time.sleep(0.015)
                    continue

            # Back to menu or overworld — wait long enough for enemy attack intro animation!
            if idle_since is None:
                idle_since = time.time()
            elif (time.time() - idle_since) >= (1.8 if saw_reflex else 1.2):
                break
            time.sleep(0.03)
    finally:
        kbd.release_all()

    summary = {
        "saw_reflex": saw_reflex,
        "dodges": dodges,
        "attack_hits": hits,
        "elapsed_s": round(time.time() - t0, 2),
    }
    if log_fn and saw_reflex:
        log_fn(f"battle_reflex: {summary}")
    return summary


def _touches_view_edge(box: Tuple[int, int, int, int], arr: np.ndarray) -> bool:
    """True when a detected box hugs the view border (i.e. the crop may have clipped it)."""
    h, w, _ = arr.shape
    x0, y0, x1, y1 = box
    return x0 <= 1 or y0 <= 1 or x1 >= w - 2 or y1 >= h - 2


class BattleReflexDaemon:
    """Background fast-CV reflex that keeps dodging/timing while the slow LLM thinks.

    An LLM turn takes 5-30 s, but DELTARUNE's bullet hell runs in real time, so the reflex
    cannot be a blocking call between turns.  This thread polls the game window continuously
    and owns the keyboard whenever a real-time phase is on screen (`dodge_box` /
    `attack_bar`); the main loop sends its own keys only while the daemon reports
    `battle_menu` / `none`.  Three polling tiers keep it cheap:

      - idle (overworld): a ~3% TP-bar strip pre-check, full frame only when it passes
      - battle (menu): full frame, ~14 Hz
      - dodge / attack: cropped ROI captures at ~45 Hz with continuous key holding
    """

    def __init__(
        self,
        hwnd: int,
        kbd: Optional[KeyboardController] = None,
        log_fn: Optional[Callable[[str], None]] = None,
        title_substring: str = "DELTARUNE",
        idle_hz: float = 12.0,
        battle_hz: float = 14.0,
        reflex_hz: float = 45.0,
        capture_fn: Optional[Callable[[int, Optional[Tuple[int, int, int, int]]], Tuple[Image.Image, Tuple[int, int]]]] = None,
        client_rect_fn: Optional[Callable[[int], Tuple[int, int, int, int]]] = None,
        focus_fn: Optional[Callable[[int], bool]] = None,
        busy_fn: Optional[Callable[[], bool]] = None,
    ) -> None:
        self._hwnd = int(hwnd)
        self._title = title_substring
        self._kbd = kbd or KeyboardController()
        self._log = log_fn
        # busy_fn() True -> a go_to solver currently owns the keys (its fast-path does the
        # overworld dodge with the goal); the daemon must not touch the keys then.
        self._busy_fn = busy_fn
        self._ow_tracker = None
        self._ow_keys: List[str] = []
        self._ow_active = False
        self._hz = {"idle": float(idle_hz), "battle": float(battle_hz), "dodge": float(reflex_hz), "attack": float(reflex_hz)}
        self._capture = capture_fn or capture_window_region
        self._client_rect = client_rect_fn or get_client_screen_rect
        self._focus = focus_fn or activate_window
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state: Dict[str, object] = {
            "phase": "none",
            "in_battle": False,
            "updated_at": 0.0,
            "dodges": 0,
            "dodge_phases": 0,
            "attack_hits": 0,
            "errors": 0,
            "hz": 0.0,
        }

    # ------------------------------------------------------------------ public API

    def start(self) -> "BattleReflexDaemon":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="battle-reflex", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 3.0) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        try:
            self._kbd.release_all()
        except Exception:
            pass

    @property
    def running(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            st = dict(self._state)
        updated = float(st.get("updated_at") or 0.0)
        st["age_s"] = round(time.time() - updated, 3) if updated else None
        st["running"] = self.running
        return st

    def reflex_active(self, max_age_s: float = 0.6) -> bool:
        """True while a real-time phase is on screen (state is fresh and the thread is alive)."""
        st = self.snapshot()
        age = st.get("age_s")
        return bool(st.get("running") and st.get("phase") in REFLEX_PHASES and age is not None and age <= max_age_s)

    def wait_until_actionable(self, timeout_s: float = 90.0, settle_s: float = 0.3, poll_s: float = 0.05) -> Dict[str, object]:
        """Block while the reflex owns the game; return the live state once the LLM may act.

        A stale state (daemon not updating, e.g. a wedged detection) never blocks the loop.
        """
        if settle_s > 0:
            time.sleep(settle_s)
        deadline = time.time() + max(0.0, timeout_s)
        while True:
            st = self.snapshot()
            age = st.get("age_s")
            if not (st.get("phase") in REFLEX_PHASES and st.get("running") and age is not None and age <= 1.5):
                return st
            if time.time() >= deadline:
                return st
            time.sleep(poll_s)

    # ------------------------------------------------------------------ internals

    def _publish(self, phase: str, in_battle: bool, rate: float, **counters: int) -> None:
        with self._lock:
            st = self._state
            st["phase"] = phase
            st["in_battle"] = bool(in_battle)
            st["updated_at"] = time.time()
            st["hz"] = round(rate, 1)
            for key, value in counters.items():
                st[key] = int(st.get(key, 0)) + int(value)

    def _bump(self, **counters: int) -> None:
        with self._lock:
            for key, value in counters.items():
                self._state[key] = int(self._state.get(key, 0)) + int(value)

    def _grab(self, hwnd: int, roi: Optional[Tuple[int, int, int, int]], scale: float) -> Tuple[np.ndarray, Tuple[float, float]]:
        img, off = self._capture(hwnd, roi)
        arr, _ = _to_small_rgb(img, scale=scale)
        return arr, (off[0] * scale, off[1] * scale)

    def _pace(self, mode: str, t0: float) -> None:
        period = 1.0 / max(1.0, self._hz.get(mode, 10.0))
        remain = period - (time.perf_counter() - t0)
        if mode in ("dodge", "attack"):
            remain = max(0.002, remain)
        if remain > 0:
            self._stop.wait(remain)

    def _loop(self) -> None:
        kbd = self._kbd
        mode = "idle"
        box_g: Optional[Tuple[float, float, float, float]] = None
        soul_g: Optional[Tuple[float, float]] = None
        soul_t = 0.0
        prev_keys: List[str] = []
        prev_sprites_g: Optional[Dict[str, np.ndarray]] = None  # last frame's bullet sprites, global small coords
        prev_frame_t = 0.0
        last_bar: Optional[Tuple[float, float]] = None
        last_hit_t = 0.0
        armed = True
        attack_since = 0.0
        dodge_t0 = 0.0
        dodge_updates = 0
        frame_no = 0
        force_full = False
        full_cooldown_until = 0.0
        rate = 0.0
        last_src_press = 0.0
        src_done: set = set()
        last_bdodge_t = 0.0
        _prev_box = None
        _prev_box_t = 0.0

        def maybe_press(timing: Tuple[Optional[float], List[float]], origin: Tuple[float, float]) -> bool:
            """Tap `enter` when the sweeping white bar reaches the cyan target zone."""
            nonlocal last_bar, last_hit_t, armed
            target_right, white_xs = timing
            if not white_xs:
                return False
            bar_x = min(white_xs) + origin[0]
            tgt = (target_right if target_right is not None else SMALL_W * 0.24) + origin[0]
            now = time.perf_counter()
            # Sweeping right -> left: lead the press by (bar speed x capture latency).
            lead = 1.0
            if last_bar is not None:
                dt = now - last_bar[0]
                dx = last_bar[1] - bar_x
                if 0.004 < dt < 0.25 and dx > 0.15:
                    lead = float(np.clip(dx / dt * 0.012, 0.5, 4.0))
            last_bar = (now, bar_x)
            if bar_x > tgt + lead:
                armed = True  # a fresh sweep approaching the zone
            elif armed and (now - last_hit_t) >= 0.28:
                # One press per sweep: a lingering bar must not be pressed twice.
                kbd.tap("enter", hold_ms=40)
                last_hit_t = time.perf_counter()
                last_bar = None
                armed = False
                self._publish("attack_bar", True, rate, attack_hits=1)
                if os.environ.get("HARNESS_ATTACK_DEBUG"):
                    # debug: save the frame the press was based on + the detector numbers
                    try:
                        _img, _ = self._capture(self._hwnd, None)
                        _dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime")
                        os.makedirs(_dir, exist_ok=True)
                        _ts = int(time.time() * 1000)
                        _img.save(os.path.join(_dir, f"attack_{_ts}.png"))
                        with open(os.path.join(_dir, "attack_debug.jsonl"), "a", encoding="utf-8") as _f:
                            _f.write(json.dumps({
                                "ts": _ts, "bar_x": round(float(bar_x), 1), "tgt": round(float(tgt), 1),
                                "lead": round(float(lead), 2), "white_xs": [round(float(v), 1) for v in white_xs],
                                "origin": [round(float(origin[0]), 1), round(float(origin[1]), 1)],
                                "arr_shape": list(arr.shape),
                            }) + "\n")
                    except Exception:
                        pass
                return True
            return False

        while not self._stop.is_set():
            t0 = time.perf_counter()
            frame_no += 1
            try:
                # ---------- source-based FIGHT attack bar (bridge v15) ----------
                # The old CV timing only saw the FIRST bar row (ROI covered y=175..206 of
                # 240) -> only Kris's bolt got pressed; Susie/Ralsei's bolts (rows y+38,
                # y+76) were never hit.  obj_attackpress exports every bolt's `close` each
                # frame, so press per bolt: one-button mode (flag13=0) confirm hits the
                # closest live bolt; -5 < close < 15 qualifies, best is close==0.
                try:
                    from . import bridge as _bridge
                    _atk = _bridge.read_attack()
                except Exception:
                    _atk = None
                if _atk is not None and _atk.get("bolts") is not None:
                    mode = "attack"
                    _bar = _atk.get("bar") or {}
                    _bolts = _atk.get("bolts") or []
                    _flag13 = int(_bar.get("flag13") or 0)
                    _now = time.perf_counter()
                    if _now - last_src_press >= 0.10:
                        # press when the next frame's check sees close in [-2, 1] -> 110..150 pts
                        _cand = [b for b in _bolts
                                 if b.get("alive") and -1.0 <= float(b.get("close", 99.0)) <= 2.0
                                 and (b.get("i"), b.get("slot")) not in src_done]
                        if _cand:
                            if _flag13 == 0:
                                _b = min(_cand, key=lambda b: abs(float(b.get("close", 99.0))))
                                _key = "enter"
                            else:
                                _b = min(_cand, key=lambda b: abs(float(b.get("close", 99.0))))
                                _key = ("enter", "x", "c")[int(_b.get("slot", 0)) % 3]
                            try:
                                kbd.tap(_key, hold_ms=40)
                            except Exception:
                                pass
                            src_done.add((_b.get("i"), _b.get("slot")))
                            last_src_press = time.perf_counter()
                            with self._lock:
                                self._state["attack_hits"] = int(self._state.get("attack_hits", 0)) + 1
                            if os.environ.get("HARNESS_ATTACK_DEBUG"):
                                try:
                                    attack_debug("src_press", bolt=int(_b.get("i", -1)),
                                                 slot=int(_b.get("slot", -1)),
                                                 close=float(_b.get("close", 0.0)),
                                                 key=_key, flag13=_flag13,
                                                 bolts=[{"i": b.get("i"), "slot": b.get("slot"),
                                                         "close": b.get("close"), "alive": b.get("alive")}
                                                        for b in _bolts],
                                                 chars=_atk.get("chars"), points=_atk.get("points"))
                                except Exception:
                                    pass
                    # forget bolts that are no longer alive (pressed or expired)
                    _live = {(b.get("i"), b.get("slot")) for b in _bolts if b.get("alive")}
                    src_done &= _live
                    self._publish("attack_bar", True, rate)
                    if os.environ.get("HARNESS_ATTACK_DEBUG") and frame_no % 3 == 0:
                        attack_debug("src_bar", bolts=[{"i": b.get("i"), "slot": b.get("slot"),
                                                        "close": b.get("close"), "alive": b.get("alive")}
                                                       for b in _bolts],
                                     points=_atk.get("points"), chars=_atk.get("chars"))
                    self._pace("attack", t0)
                    continue
                # ---------- bridge-driven dodge (v19) ----------
                # runtime/bullets.txt is rewritten every game frame while obj_heart exists
                # (soul + movement box + bullets), so it is the authority for the dodge
                # phase.  The CV find_dodge_box/find_red_soul heuristics are NOT reliable for
                # every King attack: for the bouncer wave (box = spike frame;
                # spr_battlebg_spikes) the CV never found the box, the daemon stayed in
                # "battle" mode and sent NO keys — the heart stood still inside the bouncing
                # box and got grazed by the border (2026-12-24 18:54:25: the dodges/bridge
                # counters did not advance during the whole wave, Ralsei 52 -> -26; user:
                # "弹跳盒还是会碰到边框上的刺").  Enter dodge mode purely from the bridge.
                _bdodge = None
                try:
                    from . import bridge as _bridge
                    _bdodge = _bridge.read_bullets()
                except Exception:
                    _bdodge = None
                if _bdodge is None and mode == "dodge" and (time.time() - last_bdodge_t) < 0.25:
                    # transient torn/stale read while a dodge is running: KEEP the previous
                    # keys.  Falling through to the CV path released them for a frame (the
                    # CV cannot even see the bouncer box) -> the heart stuttered and drifted
                    # into the bouncer border (live 19:23 seg 79: ring median 8 vs strict
                    # sim 36).  Retry on the next loop tick; the end of the wave is detected
                    # by read_bullets staying None for > 0.25 s.
                    self._pace("dodge", t0)
                    continue
                if _bdodge is not None and _bdodge.get("soul") is not None:
                    _nowb = time.time()
                    last_bdodge_t = _nowb
                    # box velocity per game frame (wave/sky chain boxes move; the planner's
                    # roll-out clamp has to move with the box — see compute_dodge_keys_bridge)
                    try:
                        _box_now = _bdodge.get("box")
                        if _box_now and _prev_box and 0.0 < (_nowb - _prev_box_t) < 0.2:
                            _nf = max(1.0, (_nowb - _prev_box_t) * 30.0)
                            _bdodge["box_v"] = [(_box_now[0] - _prev_box[0]) / _nf,
                                                (_box_now[1] - _prev_box[1]) / _nf]
                        if _box_now:
                            _prev_box = list(_box_now)
                            _prev_box_t = _nowb
                    except Exception:
                        pass
                    if mode != "dodge":
                        mode = "dodge"
                        dodge_t0 = time.time()
                        dodge_updates = 0
                        try:
                            if not is_foreground(self._hwnd):
                                self._focus(self._hwnd)
                        except Exception:
                            pass
                    _k, _used_pol, _used_br = None, False, False
                    try:
                        from . import policy_dodge
                        _k, _used_pol, _used_br = policy_dodge.compute_dodge_keys(
                            _bdodge, None, prev_keys=prev_keys)
                    except Exception:
                        _k, _used_pol, _used_br = None, False, False
                    if _k is None:
                        try:
                            _k = compute_dodge_keys_bridge(_bdodge, None, prev_keys=prev_keys)
                            if _k is not None:
                                _used_br = True
                        except Exception:
                            _k = None
                    if _k is not None:
                        try:
                            kbd.set_held(_k)
                        except Exception:
                            pass
                        if os.environ.get("HARNESS_DODGE_DEBUG"):
                            try:
                                import json as _json
                                _rel = [b for b in (_bdodge.get("bullets") or []) if b.get("dmg")]
                                _dbg = {"t": round(time.time(), 3),
                                        "soul": (_bdodge.get("soul") or {}).get("bbox"),
                                        "keys": list(_k),
                                        "b": [[b.get("object"), b.get("bbox"), b.get("hs"), b.get("vs"), b.get("mdx"), b.get("mdy")] for b in _rel],
                                        "walls": (_bdodge.get("walls") or [None])[0],
                                        "box": _bdodge.get("box"),
                                        "box_v": _bdodge.get("box_v")}
                                with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime", "dodge_debug.jsonl"), "a", encoding="utf-8") as _f:
                                    _f.write(_json.dumps(_dbg, ensure_ascii=False) + "\n")
                            except Exception:
                                pass
                        prev_keys = _k
                        dodge_updates += 1
                        self._publish("dodge_box", True, rate, dodges=1 if _k else 0,
                                      bridge=1 if _used_br else 0, policy=1 if _used_pol else 0)
                        self._pace("dodge", t0)
                        continue
                # ---------- persistent overworld dodge (bridge v5) ----------
                # DISABLED by default: the overworld bullet damage was patched to 0 in
                # data.win (harness7), so the auto-dodge is not needed and its key presses
                # fight the model's own movement holds (room_cc_2f: holds moved 4-40 px).
                # Set HARNESS_OW_DODGE=1 to re-enable.
                _ow_dodge_on = os.environ.get("HARNESS_OW_DODGE", "0").strip().lower() in ("1", "on", "true", "yes")
                # Runs in the idle (overworld) phase even while the LLM is thinking: the
                # dark-Ponman rotating rings keep flying and all-at-1 HP is a game over.
                # The go_to fast-path owns the keys while a go_to runs (busy_fn); an actual
                # battle (box/attack bar) is handled below and never reaches this branch.
                if mode == "idle" and _ow_dodge_on:
                    busy = bool(self._busy_fn()) if self._busy_fn is not None else False
                    if busy:
                        pass  # the go_to solver owns the keys; don't touch them
                    else:
                        ow = None
                        try:
                            from . import bridge as _bridge
                            from . import overworld_dodge
                            ow = _bridge.read_overworld()
                        except Exception:
                            ow = None
                        if ow is not None and ow.get("player") and ow.get("bullets") and overworld_dodge.bullets_near(ow, 280.0):
                            try:
                                if self._ow_tracker is None:
                                    self._ow_tracker = overworld_dodge.OverworldTracker()
                                ow = self._ow_tracker.update(ow)
                                pb = ow["player"]["bbox"]
                                cx, cy = (float(pb[0]) + float(pb[2])) * 0.5, (float(pb[1]) + float(pb[3])) * 0.5
                                rs = _bridge.read_state()
                                keys, info = overworld_dodge.plan_step(
                                    ow, (cx, cy), grid=(rs or {}).get("grid"),
                                    cell=int((rs or {}).get("grid_cell") or 20), prev_keys=self._ow_keys)
                                self._ow_keys = keys
                                self._ow_active = True
                                kbd.set_held(["x"] + list(keys))
                                self._publish("ow_dodge", False, rate, dodges=1)
                                self._pace("dodge", t0)
                                continue
                            except Exception:
                                pass
                        if self._ow_active:
                            # bullets gone / no longer near: release the overworld-dodge keys
                            self._ow_active = False
                            self._ow_keys = []
                            try:
                                kbd.set_held([])
                            except Exception:
                                pass
                hwnd = self._hwnd
                crect = self._client_rect(hwnd)
                cw, ch = crect[2] - crect[0], crect[3] - crect[1]
                if cw < 64 or ch < 64:
                    raise RuntimeError(f"client rect unusable: {crect}")
                scale = SMALL_W / float(cw)
                full_size = (SMALL_W, max(1, int(round(ch * scale))))

                roi: Optional[Tuple[int, int, int, int]] = None
                if not force_full:
                    if mode == "dodge" and box_g is not None and frame_no % 15 != 0:
                        margin_x = max(6.0, 0.22 * (box_g[2] - box_g[0]))
                        margin_y = max(6.0, 0.22 * (box_g[3] - box_g[1]))
                        roi = (
                            int((box_g[0] - margin_x) / scale),
                            int((box_g[1] - margin_y) / scale),
                            int((box_g[2] + margin_x) / scale) + 1,
                            int((box_g[3] + margin_y) / scale) + 1,
                        )
                    elif mode == "attack" and frame_no % 8 != 0:
                        roi = tuple(int(v * (cw if i % 2 == 0 else ch)) for i, v in enumerate(_ATTACK_CAPTURE))  # type: ignore[assignment]
                    elif mode == "idle" and frame_no % 12 != 0:
                        roi = tuple(int(v * (cw if i % 2 == 0 else ch)) for i, v in enumerate(_TP_CAPTURE))  # type: ignore[assignment]
                force_full = False

                arr, origin = self._grab(hwnd, roi, scale)
                is_full = roi is None

                if mode == "idle" and not is_full:
                    # Cheap pre-check: no TP bar -> definitely not a battle.
                    if tp_bar_score(arr, full_size, origin) <= 0.6 or time.time() < full_cooldown_until:
                        self._publish("none", False, rate)
                        self._pace(mode, t0)
                        continue
                    arr, origin = self._grab(hwnd, None, scale)
                    is_full = True

                if mode == "attack" and not is_full:
                    timing = find_attack_timing(arr, full_size, origin)
                    if timing is not None and (time.time() - attack_since) < 3.0:
                        if os.environ.get("HARNESS_ATTACK_DEBUG") and frame_no % 4 == 0:
                            _t, _w = timing
                            _bx = (min(_w) + origin[0]) if _w else None
                            _tg = (_t + origin[0]) if _t is not None else None
                            attack_debug("bar", bar_x=None if _bx is None else round(float(_bx), 1),
                                         tgt=None if _tg is None else round(float(_tg), 1),
                                         armed=bool(armed), white_xs=[round(float(v), 1) for v in _w])
                        maybe_press(timing, origin)
                        self._publish("attack_bar", True, rate)
                    else:
                        # Bar gone (or detection wedged for >3s): re-evaluate on a full frame.
                        attack_debug("attack_gone", why=("none" if timing is None else "timeout"))
                        armed = True
                        last_bar = None
                        mode = "battle"
                    self._pace(mode, t0)
                    continue

                box_l = find_dodge_box(arr) if is_full else find_dodge_box(arr, search=None, full_size=full_size)
                soul_l = find_red_soul(arr, box_l) if box_l is not None else None
                now = time.time()
                hint_fresh = soul_g is not None and (now - soul_t) < 0.6

                if box_l is not None and (soul_l is not None or hint_fresh):
                    if not is_full and _touches_view_edge(box_l, arr):
                        force_full = True
                        self._pace(mode, t0)
                        continue
                    if mode != "dodge":
                        mode = "dodge"
                        dodge_t0 = now
                        dodge_updates = 0
                        if not is_foreground(hwnd):
                            self._focus(hwnd)
                    box_g = (box_l[0] + origin[0], box_l[1] + origin[1], box_l[2] + origin[0], box_l[3] + origin[1])
                    hint: Optional[Tuple[float, float]] = None
                    if soul_l is not None:
                        soul_g = (soul_l[0] + origin[0], soul_l[1] + origin[1])
                        soul_t = now
                    elif soul_g is not None:
                        hint = (soul_g[0] - origin[0], soul_g[1] - origin[1])
                    stats: Dict[str, object] = {}
                    prev_view: Optional[Dict[str, np.ndarray]] = None
                    if prev_sprites_g is not None:
                        prev_view = {
                            "centroids": prev_sprites_g["centroids"] - np.asarray(origin, dtype=np.float32),
                            "counts": prev_sprites_g["counts"],
                        }
                    used_bridge = False
                    used_policy = False
                    keys = None
                    try:
                        from . import bridge as _bridge
                        bstate = _bridge.read_bullets()
                    except Exception:
                        bstate = None
                    if bstate is not None and bstate.get("soul") is not None:
                        # NOTE: bullets.txt coordinates are room/world coordinates (obj_heart.x
                        # etc.), while the CV box is screen space -- never mix them: plan with
                        # the bridge's own battlesolid rect only, fall back to CV when absent.
                        # HARNESS_DODGE_ORDER selects planner-first (default: expert planner
                        # 98.3% > policy 90.0%, and 100% vs 50% on bouncers) or policy-first.
                        try:
                            from . import policy_dodge
                            keys, used_policy, used_bridge = policy_dodge.compute_dodge_keys(
                                bstate, None, prev_keys=prev_keys)
                        except Exception:
                            keys, used_policy, used_bridge = None, False, False
                        if keys is None:
                            keys = compute_dodge_keys_bridge(bstate, None, prev_keys=prev_keys)
                            if keys is not None:
                                used_bridge = True
                    if keys is None:
                        keys = compute_dodge_keys(
                            arr,
                            box_l,
                            soul_hint=hint,
                            prev_keys=prev_keys,
                            prev_sprites=prev_view,
                            prev_dt=t0 - prev_frame_t,
                            stats=stats,
                        )
                    cents = stats.get("centroids")
                    if isinstance(cents, np.ndarray) and len(cents):
                        prev_sprites_g = {
                            "centroids": cents + np.asarray(origin, dtype=np.float32),
                            "counts": np.asarray(stats.get("counts"), dtype=np.int32),
                        }
                        prev_frame_t = t0
                    else:
                        prev_sprites_g = None
                    kbd.set_held(keys)
                    prev_keys = keys
                    dodge_updates += 1
                    self._publish("dodge_box", True, rate, dodges=1 if keys else 0,
                                  bridge=1 if used_bridge else 0, policy=1 if used_policy else 0)
                else:
                    prev_sprites_g = None
                    if mode == "dodge" and not is_full:
                        # Lost the box in a cropped view: confirm on a full frame before acting.
                        force_full = True
                        kbd.set_held([])
                        prev_keys = []
                        self._pace(mode, t0)
                        continue
                    if mode == "dodge":
                        kbd.set_held([])
                        prev_keys = []
                        if self._log:
                            self._log(
                                f"battle_reflex: 弹幕阶段 {time.time() - dodge_t0:.1f}s，闪避更新 {dodge_updates} 次"
                            )
                        self._bump(dodge_phases=1)
                    timing = find_attack_timing(arr)
                    if timing is not None:
                        if mode != "attack":
                            attack_since = time.time()
                            if not is_foreground(hwnd):
                                self._focus(hwnd)
                            _t0, _w0 = timing
                            attack_debug("attack_seen", target_right=_t0,
                                         white_xs=[round(float(v), 1) for v in _w0],
                                         origin=[round(float(origin[0]), 1), round(float(origin[1]), 1)],
                                         is_full=bool(is_full), arr_shape=list(arr.shape))
                        mode = "attack"
                        maybe_press(timing, origin)
                        self._publish("attack_bar", True, rate)
                    elif is_battle_active(arr):
                        armed = True
                        last_bar = None
                        mode = "battle"
                        self._publish("battle_menu", True, rate)
                    else:
                        armed = True
                        last_bar = None
                        mode = "idle"
                        full_cooldown_until = time.time() + 0.5
                        self._publish("none", False, rate)
            except Exception:
                with self._lock:
                    self._state["errors"] = int(self._state.get("errors", 0)) + 1
                try:
                    kbd.set_held([])
                except Exception:
                    pass
                mode = "idle"
                box_g = None
                prev_keys = []
                prev_sprites_g = None
                if not self._stop.is_set():
                    win = None
                    try:
                        win = find_game_window(self._title)
                    except Exception:
                        win = None
                    if win is not None:
                        self._hwnd = int(win.hwnd)
                self._stop.wait(0.25)
                continue

            elapsed = time.perf_counter() - t0
            if elapsed > 0:
                rate = 0.8 * rate + 0.2 * (1.0 / max(elapsed, 1e-3)) if rate else 1.0 / max(elapsed, 1e-3)
            self._pace(mode, t0)
