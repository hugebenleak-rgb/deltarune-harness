"""CV reader for the Card Castle jail suit puzzle (obj_suitspuzz in room_cc_prison_cells).

The text-only model cannot see the 3x2 suit grid in the screenshot.  The puzzle is
purely visual, so the harness reads it from the frame and puts it in extra["puzzle"]:

  * clue (top row)  = the target suit sequence.  Fixed by the source:
    obj_prisonevent_Create_0.gml sets `sol[0]=3; sol[1]=4; sol[2]=1; max_suit=3` and
    obj_suitspuzz_Draw draws sol[i] with spr_suitsicon_fade frame sol[i]-1.
    spr_suitsicon frame order: 0=♠ 1=♦ 2=♣ 3=♥ 4=blank  ->  sol=[3,4,1] = ["♣","♥","♠"].
  * slots (bottom row) = the player's current picks (suit[i], spr_suitsicon frames;
    read here by matching the frames against the screenshot).
  * options (obj_choicer_neo_Step + scr_text case 290/291):
        left  = 加黑桃 -> suit[cur_s] = 1 (♠)
        right = 加方块 -> suit[cur_s] = 2 (♦)
        up    = 切换   -> toggle every filled slot: 1<->3 (♠<->♣), 2<->4 (♦<->♥)
  * win: obj_suitspuzz_Draw sets won=1 when suit[i] == sol[i] for all i, i.e. make the
    bottom row equal the clue row.  (prisonevent also checks [3,4,3] for a joke line;
    it does NOT open the cell.)
  * cursor: the red heart in the choice box -> which option is highlighted.

The forest puzzle (obj_suitspuzzle_event / beforeclover) uses the same object but a
different clue (sol=[1,2,3] and [2,4,3,1]); those rooms are solved by scripts, so the
reader only handles the jail (3 slots, clue ["♣","♥","♠"]) and returns None elsewhere.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

_SPR_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "exported_sprites", "ch1_all", "frames")
_VAL2NAME = {1: "♠", 2: "♦", 3: "♣", 4: "♥", 0: ""}
_OPTIONS = {"left": "加黑桃", "right": "加方块", "up": "切换"}
JAIL_CLUE = ["♣", "♥", "♠"]  # sol = [3,4,1] (obj_prisonevent_Create_0)

_tmpl_cache: Dict[str, List[np.ndarray]] = {}


def _load_templates() -> Dict[str, List[np.ndarray]]:
    if _tmpl_cache:
        return _tmpl_cache
    for kind, d in (("normal", "spr_suitsicon"), ("fade", "spr_suitsicon_fade")):
        out: List[np.ndarray] = []
        for i in range(5 if kind == "normal" else 4):
            p = os.path.join(_SPR_DIR, d, "frame%02d.png" % i)
            try:
                a = Image.open(p).convert("RGB").resize((20, 20), Image.NEAREST)
            except Exception:
                break
            out.append(np.asarray(a).astype(np.float32))
        _tmpl_cache[kind] = out
    return _tmpl_cache


def _cell_value(patch: np.ndarray, kind: str = "normal") -> int:
    """Suit value 1..4 of one 36x36 cell (0 = blank), by RGB template matching."""
    t = _load_templates().get(kind) or []
    if not t:
        return 0
    p = np.asarray(Image.fromarray(patch.astype(np.uint8)).resize((20, 20), Image.NEAREST)).astype(np.float32)
    sc = [float(np.abs(p - tm).mean()) for tm in t]
    idx = int(np.argmin(sc))
    if kind == "normal":
        return idx + 1 if idx < 4 else 0
    return idx + 1 if idx < 4 else 0


def _find_grid(v: np.ndarray) -> Optional[Dict[str, int]]:
    """Locate the 3x2 grid of 36px light cells (40px pitch) on the dark wall."""
    lum = v.astype(np.float32).mean(axis=2)
    mask = lum > 165
    H, W = mask.shape
    for y in range(20, H - 90, 2):
        row = mask[y].astype(np.int32)
        cs = np.concatenate([[0], np.cumsum(row)])
        w = 116
        win = cs[w:] - cs[:-w]
        cand = np.where(win >= 100)[0]
        for x0 in cand[:8]:
            x0 = int(x0)
            if x0 < 4 or x0 + 120 >= W:
                continue
            if int(mask[y + 34, x0:x0 + 116].sum()) >= 80 and int(mask[y + 40, x0:x0 + 116].sum()) >= 100:
                return {"x": x0, "y": y}
    return None


def read_suits_puzzle(img: Image.Image) -> Optional[Dict[str, Any]]:
    """Recognise the jail suit puzzle from a screenshot (None when absent)."""
    try:
        from .puzzles import game_view
        v = np.asarray(game_view(img)).astype(np.uint8)
        if v.shape[0] != 480 or v.shape[1] != 640:
            return None
        grid = _find_grid(v)
        if grid is None:
            return None
        x0, y0 = grid["x"], grid["y"]
        slots: List[str] = []
        for i in range(3):
            patch = v[y0 + 40:y0 + 76, x0 + i * 40:x0 + i * 40 + 36]
            if patch.shape[0] < 36 or patch.shape[1] < 36:
                return None
            slots.append(_VAL2NAME.get(_cell_value(patch, "normal"), ""))
        hb = v[300:480, :, :]
        R, G, B = hb[:, :, 0], hb[:, :, 1], hb[:, :, 2]
        red = (R > 190) & (G < 70) & (B < 70)
        ys, xs = np.where(red)
        cursor = None
        if len(xs) >= 30:
            hx = float(xs.mean())
            cursor = "left" if hx < 210 else ("right" if hx > 430 else "up")
        if cursor is None:
            # the real jail puzzle always shows its option menu (red heart).  Without the
            # heart this is some other bright grid (e.g. the spike-tile grid in
            # room_cc_rurus1) -> not the suit puzzle.
            return None
        clue = list(JAIL_CLUE)
        solved = all(c and s and c == s for c, s in zip(clue, slots))
        return {"name": "suits", "clue": clue, "slots": slots, "cursor": cursor,
                "options": dict(_OPTIONS), "solved": solved}
    except Exception:
        return None
