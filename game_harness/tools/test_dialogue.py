"""Offline test: advance_dialogue loop guard.

A re-readable sign (e.g. the cc_1f elevator sign: 2-3 pages) re-opens the SAME dialogue
right after it closes, so the old auto-advance pressed Enter forever.  The loop guard
compares 160x120 grayscale thumbnails of the pages and stops with stopped="looped".
Frames dlgp_0..3.png are real 1920x1440 captures from that sign (4 pages, cycle 0..3).
"""
from __future__ import annotations
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import numpy as np
from PIL import Image
from game_harness.dialogue import advance_dialogue, advance_dialogue_hold

CHECKS = 0
FAILS = []
FRAME_DIR = os.path.join(ROOT, "game_harness", "runs", "_restart")


def check(cond, msg):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)


class Kbd:
    def __init__(self):
        self.taps = 0

    def tap(self, key, hold_ms=70):
        self.taps += 1


def run(frames, textbox=True, timeout_s=3.0, stop_fn=None):
    seq = list(frames)
    kbd = Kbd()
    out = advance_dialogue(
        capture_fn=lambda: seq[min(kbd.taps, len(seq) - 1)],
        kbd=kbd,
        max_presses=20,
        timeout_s=timeout_s,
        wait_ms=1.0,
        textbox_fn=(lambda: True) if textbox else None,
        stop_fn=stop_fn,
    )
    return out, kbd


def main():
    real = []
    for i in range(4):
        p = os.path.join(FRAME_DIR, "dlgp_%d.png" % i)
        if os.path.exists(p):
            real.append(Image.open(p).convert("RGB"))

    if len(real) == 4:
        # 1) the real sign pages repeated: the guard must stop as "looped" (a closed cycle
        #    is detected at the 5th capture = 4 presses), not run to max_presses
        cyc = [real[i % 4] for i in range(12)]
        out, kbd = run(cyc)
        check(out.get("stopped") == "looped", "real pages cycling -> looped (got %r)" % (out.get("stopped"),))
        check(kbd.taps <= 19, "loop guard stops after first repeat + box-closing presses (got %d)" % kbd.taps)

        # 2) the same 4 real pages read once (no cycle): must not be called a loop
        out, kbd = run(real)
        check(out.get("stopped") == "max_presses", "4 distinct pages -> max_presses (got %r)" % (out.get("stopped"),))
        check(kbd.taps == 20, "keeps pressing distinct pages (got %d)" % kbd.taps)
    else:
        print("  (skipping real-frame checks: dlgp_0..3.png not found)")

    # 3) no dialogue box at all -> finished without pressing
    out, kbd = run([Image.new("RGB", (640, 480), (10, 10, 20))], textbox=False)
    check(out.get("stopped") == "finished", "no box -> finished (got %r)" % (out.get("stopped"),))
    check(kbd.taps == 0, "no presses without a box")

    # 4) stop_fn (battle command menu appeared while a dialogue was advancing): stop
    #    WITHOUT pressing Enter into the menu (2026-12-24 16:4x King battle: a stray Enter
    #    opened the ACT list then Susie's FIGHT-target submenu and swallowed the next plan)
    calls = {"n": 0}

    def _stop():
        calls["n"] += 1
        return calls["n"] >= 2

    out, kbd = run([Image.new("RGB", (640, 480), (10, 10, 20))], textbox=True, stop_fn=_stop)
    check(out.get("stopped") == "interrupted", "stop_fn -> interrupted (got %r)" % (out.get("stopped"),))
    check(kbd.taps == 1, "stop_fn prevents the Enter into the battle menu (taps=%d)" % kbd.taps)

    # 5) v19 hold-C dialogue (user request): hold C once, release when the box closes;
    #    Enter is never pressed (so it cannot leak into a menu).
    class HoldKbd:
        def __init__(self):
            self.held = []
            self.presses = 0
            self.releases = 0

        def set_held(self, keys):
            self.held = list(keys)
            if keys:
                self.presses += 1

        def release_all(self):
            self.held = []
            self.releases += 1

    dark = Image.new("RGB", (640, 480), (10, 10, 20))
    calls = {"n": 0}

    def _tb():
        calls["n"] += 1
        return calls["n"] <= 4

    hk = HoldKbd()
    out = advance_dialogue_hold(capture_fn=lambda: dark, kbd=hk, hold_key="c", max_s=3.0,
                                textbox_fn=_tb, poll_ms=5.0)
    check(out.get("stopped") == "finished", "hold-C: box closes -> finished (got %r)" % (out.get("stopped"),))
    check(out.get("mode") == "hold_c" and hk.presses == 1, "hold-C: C held ONCE (presses=%d)" % hk.presses)
    check(hk.held == [] and hk.releases >= 1, "hold-C: C released at the end")
    check(out.get("presses", 0) >= 2, "hold-C: held for several polls (ticks=%s)" % out.get("presses"))
    # stop_fn (battle menu up) stops + releases
    hk2 = HoldKbd()
    calls2 = {"n": 0}

    def _stop2():
        calls2["n"] += 1
        return calls2["n"] >= 3

    out2 = advance_dialogue_hold(capture_fn=lambda: dark, kbd=hk2, hold_key="c", max_s=3.0,
                                 textbox_fn=lambda: True, stop_fn=_stop2, poll_ms=5.0)
    check(out2.get("stopped") == "interrupted" and hk2.held == [], "hold-C: stop_fn -> interrupted + released")
    # max_s cap
    hk3 = HoldKbd()
    out3 = advance_dialogue_hold(capture_fn=lambda: dark, kbd=hk3, hold_key="c", max_s=0.05,
                                 textbox_fn=lambda: True, poll_ms=10.0)
    check(out3.get("stopped") == "max_s" and hk3.held == [], "hold-C: max_s stops + releases")

    # 6) v20: dialogue / menu / cutscene state from the game's global.interact, NOT CV
    from game_harness.bridge import refine_hint
    check(refine_hint("dialogue_box", {"interact": 0}, False) == "active",
          "interact=0 + CV dialogue_box (black&white scene) -> active")
    check(refine_hint("active", {"interact": 1}, False) == "dialogue_box",
          "interact=1 (talking) -> dialogue_box even when CV says active")
    check(refine_hint("dialogue_box", {"interact": 5}, False) == "menu_open",
          "interact=5 (pause menu) -> menu_open")
    check(refine_hint("dialogue_box", {"interact": 3}, False) == "cutscene",
          "interact=3 -> cutscene")
    check(refine_hint("dialogue_box", {"interact": 1}, True, "battle_dialogue") == "dialogue_box",
          "battle_dialogue stays dialogue_box")
    check(refine_hint("active", {"interact": 1}, True, "battle_menu") == "active",
          "in battle: only the battle phase decides")
    check(refine_hint("choice_prompt", {"interact": 1}, False) == "choice_prompt",
          "choice_prompt is kept during a dialogue")
    check(refine_hint("dialogue_box", None, False) == "dialogue_box",
          "no bridge state -> CV hint unchanged (fallback)")
    # 7) post-battle cutscene: interact stays 2 while a real textbox (obj_writer: txt>0)
    check(refine_hint("dialogue_box", {"interact": 2, "txt": 1}, False) == "dialogue_box",
          "interact=2 + txt>0 (post-battle textbox) -> dialogue_box")
    check(refine_hint("active", {"interact": 2, "txt": 1}, False) == "dialogue_box",
          "interact=2 + txt>0 -> dialogue_box even when CV says active")
    check(refine_hint("dialogue_box", {"interact": 2, "txt": 0}, False) == "active",
          "interact=2 without a writer -> active")
    check(refine_hint("dialogue_box", {"interact": 0, "txt": 1}, False) == "dialogue_box",
          "any interact + live writer -> dialogue_box")
    check(refine_hint("dialogue_box", {"interact": 5, "txt": 1}, False) == "menu_open",
          "pause menu wins over a stale writer")

    print()
    if FAILS:
        print("FAILED %d / %d checks" % (len(FAILS), CHECKS))
        return 1
    print("ALL PASSED (%d checks)" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
