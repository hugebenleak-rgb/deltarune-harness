from __future__ import annotations

import base64
import io
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def resize_for_model(img: Image.Image, max_width: int = 960) -> Image.Image:
    w, h = img.size
    if w <= max_width:
        return img
    scale = max_width / float(w)
    new_size = (max_width, max(1, int(round(h * scale))))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def image_to_base64_png(img: Image.Image, max_width: int = 960) -> str:
    scaled = resize_for_model(img, max_width=max_width)
    buf = io.BytesIO()
    scaled.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _has_heart_cursor(
    red_mask: np.ndarray,
    luma_band: np.ndarray,
    min_area: int = 55,
    max_area: int = 400,
    max_side: int = 24,
    min_fill: float = 0.38,
) -> bool:
    """True when the band contains a heart-shaped red cursor next to option text.

    A heart is a compact, dense (~40-80% filled), roughly square red blob with bright text
    on the same rows; red scenery (trees, birds, decorations) is either sparse or has no
    text beside it.
    """
    ys, xs = np.nonzero(red_mask)
    if len(xs) < min_area:
        return False
    h, w = red_mask.shape
    visited = np.zeros((h, w), dtype=bool)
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
                    if nx < 0 or nx >= w or visited[ny, nx] or not red_mask[ny, nx]:
                        continue
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        n = len(cy)
        if not (min_area <= n <= max_area):
            continue
        yy = np.asarray(cy)
        xx = np.asarray(cx)
        bw = int(xx.max() - xx.min() + 1)
        bh = int(yy.max() - yy.min() + 1)
        if bw < 7 or bh < 7 or bw > max_side or bh > max_side:
            continue
        if not (0.6 <= bw / float(bh) <= 1.7):
            continue
        if n / float(bw * bh) < min_fill:
            continue
        # option text sits beside the heart on the same rows
        ry0, ry1 = max(0, int(yy.min()) - 6), min(h, int(yy.max()) + 7)
        rx0, rx1 = max(0, int(xx.min()) - 280), min(w, int(xx.max()) + 280)
        rows = luma_band[ry0:ry1, rx0:rx1].copy()
        rows[:, max(0, int(xx.min()) - rx0 - 2) : int(xx.max()) - rx0 + 3] = 0
        if int(np.sum(rows > 170)) < 40:
            continue
        return True
    return False


def analyze_frame(
    img: Image.Image,
    prev_arr: Optional[np.ndarray] = None,
    diff_threshold: int = 18,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Compute lightweight perception statistics for any game frame.

    Returns:
      (current_rgb_array_small, metrics_dict)
    """
    small = img.convert("RGB")
    if small.width > 640:
        scale = 640.0 / small.width
        small = small.resize((640, max(1, int(round(small.height * scale)))), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.uint8)

    # Approximate luma
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    mean_luma = float(np.mean(luma))
    max_luma = float(np.max(luma))
    bright_ratio = float(np.mean(luma > 160))
    is_pure_black = mean_luma < 0.2 and max_luma < 15.0
    is_dark_fade = is_pure_black
    is_sparse_dark_ui = (not is_pure_black) and mean_luma < 12.0 and max_luma > 180.0 and bright_ratio < 0.08

    motion_score = 0.0
    changed_ratio = 0.0
    changed_bbox: Optional[List[int]] = None
    resolution_changed = False

    if prev_arr is not None:
        if prev_arr.shape != arr.shape:
            resolution_changed = True
            motion_score = 100.0
            changed_ratio = 1.0
        else:
            diff = np.abs(arr.astype(np.int16) - prev_arr.astype(np.int16))
            max_diff = np.max(diff, axis=2)
            motion_score = float(np.mean(max_diff))
            mask = max_diff > diff_threshold
            changed_ratio = float(np.mean(mask))
            if np.any(mask):
                ys, xs = np.where(mask)
                changed_bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

    # Very lightweight screen hint (no game-specific hardcoding beyond generic UI/dialogue heuristics)
    # Generic RPG dialogue box check: bright horizontal borders spanning bottom or top region with dark interior
    dialogue_bands: List[Tuple[int, int]] = []
    if arr.shape[0] >= 120 and arr.shape[1] >= 200:
        # Check bottom region (66%-96% height) and top region (4%-34% height)
        for y0, y1 in ((int(arr.shape[0] * 0.66), int(arr.shape[0] * 0.96)), (int(arr.shape[0] * 0.04), int(arr.shape[0] * 0.34))):
            band = luma[y0:y1, int(arr.shape[1] * 0.14) : int(arr.shape[1] * 0.86)]
            dark_frac = float(np.mean(band < 20.0))
            row_white = np.mean(band > 220.0, axis=1)
            # A real text box contains TEXT rows (partially bright, 2%-80% white across the
            # band).  The preroof's black room with white frame outlines has only full-width
            # border lines and a black interior (2026-12-24 false dialogue_box), so require
            # at least 3 text-like rows as well.
            # >5% bright rows separate real glyph text (10-60% white rows) from tiny
            # decorative symbols (preroof: 4 specks at the top -> 0 text rows at 5%).
            text_rows = int(np.sum((row_white > 0.05) & (row_white < 0.80)))
            if dark_frac > 0.62 and int(np.sum(row_white > 0.85)) >= 2 and text_rows >= 3:
                dialogue_bands.append((y0, y1))

    # Detect the red heart cursor ONLY inside a band that really holds a dialogue box: a compact,
    # dense red blob (a heart) with option text beside it.  Red scenery elsewhere on screen (trees,
    # NPC decorations) or sparse red detail inside the box is not a choice prompt.
    has_choice_soul = False
    for y0, y1 in dialogue_bands:
        x_lo, x_hi = int(arr.shape[1] * 0.10), int(arr.shape[1] * 0.90)
        band_rgb = arr[y0:y1, x_lo:x_hi]
        red_mask = (band_rgb[:, :, 0] > 210) & (band_rgb[:, :, 1] < 45) & (band_rgb[:, :, 2] < 45)
        if _has_heart_cursor(red_mask, luma[y0:y1, x_lo:x_hi]):
            has_choice_soul = True
            break

    has_dialogue_box = bool(dialogue_bands)

    if is_pure_black:
        screen_hint = "dark_or_fade"
    elif has_choice_soul:
        screen_hint = "choice_prompt"
    elif has_dialogue_box:
        screen_hint = "dialogue_box"
    elif is_sparse_dark_ui:
        screen_hint = "sparse_dark_ui"
    elif resolution_changed:
        screen_hint = "resolution_changed"
    elif prev_arr is not None and motion_score < 0.8:
        screen_hint = "static"
    elif prev_arr is not None and motion_score > 18.0:
        screen_hint = "large_transition"
    else:
        screen_hint = "active"

    metrics: Dict[str, object] = {
        "mean_luma": round(mean_luma, 2),
        "max_luma": round(max_luma, 1),
        "bright_ratio": round(bright_ratio, 4),
        "motion_score": round(motion_score, 2),
        "is_dark_fade": is_dark_fade,
        "has_dialogue_box": has_dialogue_box,
        "changed_ratio": round(changed_ratio, 4),
        "changed_bbox": changed_bbox,
        "screen_hint": screen_hint,
    }
    return arr, metrics
