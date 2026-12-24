"""Fast advancing for plain (non-choice) dialogue boxes.

DELTARUNE's dialogue boxes are pure "press Z/Enter" pages; a long NPC conversation costs
one LLM turn per press when driven by the model.  `advance_dialogue` closes that loop
locally: it keeps pressing the confirm key until the box closes, a real choice (red heart
cursor + option text -> `choice_prompt`) appears, or the page budget runs out.  It never
presses through a choice: `choice_prompt` stops it immediately so the model decides.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional

from PIL import Image

from .perception import analyze_frame


def advance_dialogue(
    capture_fn: Callable[[], Image.Image],
    kbd,
    max_presses: int = 24,
    timeout_s: float = 8.0,
    press_key: str = "enter",
    hold_ms: int = 70,
    wait_ms: float = 90.0,
    abort_fn: Optional[Callable[[], bool]] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    textbox_fn: Optional[Callable[[], bool]] = None,
    stop_fn: Optional[Callable[[], bool]] = None,
) -> Dict[str, object]:
    """stop_fn(): checked right before each confirm press.  When it returns True the loop
    stops WITHOUT pressing — used in battle so a dialogue that ends into the battle command
    menu never sends Enter into the menu (2026-12-24 16:4x: the stray Enter opened the ACT
    list, then Susie's FIGHT-target submenu; the next defend plan was swallowed by the
    submenu)."""
    t0 = time.time()
    presses = 0
    prev = None
    last_hint = "unknown"
    stopped = "max_presses"
    # Loop guard: pressing Enter at a sign/re-readable whose text has only 2-3 pages
    # re-opens the SAME dialogue right after it closes, so the auto-advance would cycle
    # forever ("max_presses" then the model presses again -> infinite).  Remember a small
    # grayscale thumbnail of each captured page; if the same screen reappears after at
    # least 2 different screens, this is a loop -> stop and let the model do something
    # else (walk away / use the door).
    thumbs = []
    try:
        import numpy as _np
    except Exception:
        _np = None
    # Stuck guard (2026-12-24): the preroof's black room with white frame outlines made the
    # screenshot classifier report dialogue_box, but the screen was NOT a dialogue (the
    # obj_writer text was stale, Enter did nothing).  If N consecutive captures are the
    # SAME screen (mean diff < 0.7, while real page changes are ~15-40), Enter is doing
    # nothing -> report "stuck" instead of silently burning 38 presses / the timeout.
    prev_th = None
    static_streak = 0
    changed_pages = 0
    while presses < max_presses and time.time() - t0 < timeout_s:
        if abort_fn is not None and abort_fn():
            stopped = "aborted"
            break
        img = capture_fn()
        arr, m = analyze_frame(img, prev)
        prev = arr
        last_hint = str(m.get("screen_hint") or "")
        if _np is not None:
            try:
                th = _np.asarray(img.convert("L").resize((160, 120)), dtype=_np.float32)
                if prev_th is not None and float(_np.abs(th - prev_th).mean()) < 0.7:
                    static_streak += 1
                else:
                    static_streak = 0
                    if prev_th is not None:
                        changed_pages += 1
                prev_th = th
                # Stuck = Enter has changed NOTHING since the first capture (preroof false
                # dialogue_box).  A real dialogue changes pages at least once, so only fire
                # while no page change has been observed at all.
                if static_streak >= 4 and changed_pages == 0:
                    stopped = "stuck"
                    break
                looped = False
                matched = None
                for j, old in enumerate(thumbs):
                    if float(_np.abs(th - old).mean()) < 0.7:
                        matched = j
                        break
                if matched is not None:
                    # count DISTINCT pages seen since that occurrence; a real cycle has
                    # >= 2 different pages in between, a stalled last page has only itself
                    cluster = []
                    for old in thumbs[matched + 1:]:
                        if all(float(_np.abs(old - c).mean()) >= 0.7 for c in cluster):
                            cluster.append(old)
                    if len(cluster) >= 2:
                        looped = True
                thumbs.append(th)
                if looped:
                    # Finish the CURRENT dialogue so the box closes, then stop: leaving
                    # the box open would block movement/go_to (the model tried to walk
                    # away and the door interaction was refused with reason="dialogue").
                    # Up to 5 presses; stop as soon as the box is gone.
                    for _ in range(14):
                        try:
                            _img2 = capture_fn()
                            _a2, _m2 = analyze_frame(_img2, None)
                            if str(_m2.get("screen_hint") or "") != "dialogue_box":
                                break
                        except Exception:
                            break
                        kbd.tap(press_key, hold_ms=hold_ms)
                        presses += 1
                        time.sleep(max(0.0, wait_ms / 1000.0))
                    stopped = "looped"
                    break
            except Exception:
                pass
        if last_hint == "choice_prompt":
            stopped = "choice"
            break
        in_box = last_hint == "dialogue_box"
        if not in_box and textbox_fn is not None:
            try:
                in_box = bool(textbox_fn())
            except Exception:
                in_box = False
        if not in_box:
            stopped = "finished"
            break
        if stop_fn is not None:
            try:
                if stop_fn():
                    stopped = "interrupted"
                    break
            except Exception:
                pass
        kbd.tap(press_key, hold_ms=hold_ms)
        presses += 1
        time.sleep(max(0.0, wait_ms / 1000.0))
    else:
        stopped = "max_presses" if presses >= max_presses else "timeout"
    if log_fn is not None:
        log_fn(f"[dialogue] {presses} presses -> {stopped} (hint={last_hint})")
    return {
        "presses": presses,
        "stopped": stopped,
        "final_hint": last_hint,
        "elapsed_s": round(time.time() - t0, 2),
    }


def advance_dialogue_hold(
    capture_fn: Callable[[], Image.Image],
    kbd,
    hold_key: str = "c",
    max_s: float = 8.0,
    abort_fn: Optional[Callable[[], bool]] = None,
    log_fn: Optional[Callable[[str], None]] = None,
    textbox_fn: Optional[Callable[[], bool]] = None,
    stop_fn: Optional[Callable[[], bool]] = None,
    poll_ms: float = 25.0,
) -> Dict[str, object]:
    """Fast-advance a dialogue by HOLDING the skip key (C = button3_h), 2026-12-24.

    obj_writer_Draw_0: while `button3_h()` is held and `global.flag[10] == 1` (unlocked
    after the intro scene) the writer auto-mashes itself every other frame (`button1 = 1 /
    button2 = 1` local flags), so the pages shoot by — and the real Enter key is NEVER
    pressed, so it can never leak into a just-opened menu / select an item (the 16:4x King
    battle bug where a stray Enter opened the ACT list and Susie's FIGHT-target submenu).

    Stops (and releases the key) when the box closes, a real choice appears (choice_prompt),
    stop_fn() says a battle menu is up, abort_fn() fires, or max_s elapses.  Returns the
    same dict shape as advance_dialogue (presses = poll ticks while holding) + mode/key.
    The C key is released in `finally`: it is a single press-and-hold, never re-pressed.
    """
    t0 = time.time()
    ticks = 0
    held = False
    last_hint = "unknown"
    stopped = "max_s"
    try:
        while True:
            if (time.time() - t0) > max_s:
                stopped = "max_s"
                break
            if abort_fn is not None and abort_fn():
                stopped = "aborted"
                break
            img = capture_fn()
            _arr, m = analyze_frame(img, None)
            last_hint = str(m.get("screen_hint") or "")
            if last_hint == "choice_prompt":
                stopped = "choice"
                break
            in_box = last_hint == "dialogue_box"
            if not in_box and textbox_fn is not None:
                try:
                    in_box = bool(textbox_fn())
                except Exception:
                    in_box = False
            if not in_box:
                stopped = "finished"
                break
            if stop_fn is not None:
                try:
                    if stop_fn():
                        stopped = "interrupted"
                        break
                except Exception:
                    pass
            if not held:
                try:
                    kbd.set_held([hold_key])
                    held = True
                except Exception:
                    stopped = "no_hold_support"
                    break
            ticks += 1
            time.sleep(max(0.005, poll_ms / 1000.0))
    finally:
        if held:
            try:
                kbd.release_all()
            except Exception:
                pass
    if log_fn is not None:
        log_fn("[dialogue-hold] %s held %.1fs -> %s (hint=%s)" % (hold_key, time.time() - t0, stopped, last_hint))
    return {
        "presses": ticks,
        "stopped": stopped,
        "final_hint": last_hint,
        "elapsed_s": round(time.time() - t0, 2),
        "mode": "hold_" + hold_key,
        "key": hold_key,
    }
