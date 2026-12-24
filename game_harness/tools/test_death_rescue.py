"""Offline test for the game-over (PLACE_FAILURE) auto rescue.

The prompt's heart sits in the middle (enter does nothing): LEFT selects 是, then
enter retries.  The rescue must: advance ending text with enter; on the prompt
press left+enter; stop as soon as the room leaves PLACE_FAILURE.
"""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness import bridge  # noqa: E402
from game_harness.harness import GameHarness  # noqa: E402

CHECKS = 0
FAILS = []


def check(cond, msg):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)


class FakeKbd:
    def __init__(self):
        self.taps = []

    def tap(self, key, dur=80):
        self.taps.append(key)


def run_case(script):
    """script: list of (room, dlg, death) states; the last one is sticky."""
    calls = {"n": 0}
    h = GameHarness.__new__(GameHarness)
    h.kbd = FakeKbd()
    orig = bridge.read_state

    def fake_read_state(*a, **k):
        i = min(calls["n"], len(script) - 1)
        calls["n"] += 1
        item = script[i]
        room, dlg = item[0], item[1]
        death = item[2] if len(item) > 2 else None
        return {"room": room, "dlg": dlg, "player": (0, 0), "grid": [], "grid_cell": 20, "objects": [], "size": (640, 480), "death": death}

    bridge.read_state = fake_read_state
    try:
        ok = h.rescue_death_screen(max_presses=10, budget_s=20.0)
    finally:
        bridge.read_state = orig
    run_case.last_gave_up = bool(getattr(h, "last_death_gave_up", False))
    return ok, h.kbd.taps


def main() -> int:
    ending = ("PLACE_FAILURE", "* 看来你已经到达了一个结局。")
    prompt = ("PLACE_FAILURE", "\\M0 你还想再 试一次吗？ | \\TX \\F0 \\E2 \\FL \\TL % | * 从现在开始^1。 我们将无休无止地.../")
    loaded = ("room_forest_savepoint1", "")
    check(GameHarness._death_prompt(prompt[1]) is True, "prompt dlg recognised")
    check(GameHarness._death_prompt("\M0 你还想坚持下去吗？ | \TX \F0") is True, "prompt variant 坚持下去 recognised")
    check(GameHarness._death_prompt(ending[1]) is False, "ending dlg not a prompt")
    check(GameHarness._death_prompt("") is False, "empty dlg not a prompt")

    ok, taps = run_case([ending, ending, prompt, loaded])
    check(ok is True, "ending x2 -> prompt -> loaded: rescued")
    check(taps == ["enter", "enter", "left", "enter"], "ending enter x2 then left+enter (%r)" % (taps,))

    ok, taps = run_case([prompt, loaded])
    check(ok is True and taps == ["left", "enter"], "prompt first -> left+enter (%r)" % (taps,))

    ok, taps = run_case([loaded])
    check(ok is True and taps == [], "already loaded -> no keys (%r)" % (taps,))

    # prompt text persists in dlg while ending text is still on screen: left+enter is
    # harmless then, and the rescue still terminates on the loaded room
    ok, taps = run_case([("PLACE_FAILURE", "* 结局\n你还想再试一次吗？"), loaded])
    check(ok is True and taps == ["left", "enter"], "dlg with both texts -> left+enter (%r)" % (taps,))

    # source-based (bridge death=EVENT,choice,CURX,prompt)
    src_center = ("PLACE_FAILURE", "", {"event": 5, "choice": -1, "curx": -1, "prompt": True})
    src_yes = ("PLACE_FAILURE", "", {"event": 5, "choice": -1, "curx": 0, "prompt": True})
    src_no = ("PLACE_FAILURE", "", {"event": 5, "choice": -1, "curx": 1, "prompt": True})
    src_text = ("PLACE_FAILURE", "", {"event": 1, "choice": -1, "curx": -9, "prompt": False})
    src_retry = ("PLACE_FAILURE", "", {"event": 8, "choice": 0, "curx": 0, "prompt": False})
    ok, taps = run_case([src_text, src_center, loaded])
    check(ok is True and taps == ["enter", "left", "enter"], "source: text enter -> prompt centre left+enter (%r)" % (taps,))
    ok, taps = run_case([src_yes, loaded])
    check(ok is True and taps == ["enter"], "source: 是 already selected -> enter (%r)" % (taps,))
    ok, taps = run_case([src_no, loaded])
    check(ok is True and taps == ["left", "enter"], "source: 否 selected -> left+enter (%r)" % (taps,))
    ok, taps = run_case([src_retry, loaded])
    check(ok is True and taps == [], "source: retry path (EVENT 6-11) -> wait, no keys (%r)" % (taps,))

    # 否 already confirmed (choice==1, EVENT>=26): the give-up ending is running and the
    # game closes itself.  Pressing enter only speeds it up; bail out with the flag so
    # the CLI can stop cleanly (stale model keys hit the death prompt on 2026-12-23).
    src_giveup = ("PLACE_FAILURE", "", {"event": 26, "choice": 1, "curx": -9, "prompt": False})
    ok, taps = run_case([src_giveup, src_giveup, src_giveup])
    check(ok is False and taps == [], "source: 否 confirmed -> no keys, not rescued (%r)" % (taps,))
    check(run_case.last_gave_up is True, "source: 否 confirmed -> last_death_gave_up flag set")
    src_ending = ("PLACE_FAILURE", "", {"event": 28, "choice": 1, "curx": -9, "prompt": False})
    ok, taps = run_case([src_ending])
    check(ok is False and taps == [] and run_case.last_gave_up is True, "source: EVENT 28 give-up -> flag set, no keys (%r)" % (taps,))
    # a plain text page before the prompt must NOT set the flag
    ok, taps = run_case([src_text, loaded])
    check(ok is True and run_case.last_gave_up is False, "source: text page -> no give-up flag")

    # parser regression: PLACE_FAILURE room_state has no obj= lines -> the fields after the
    # grid (mhp/dlg/death) must still be parsed (grid_mode used to swallow them)
    import tempfile, time as _t
    txt = "\n".join([
        "room=PLACE_FAILURE", "plot=70", "size=640,480", "facing=2", "grid=20,640,480",
        "..##....", "........",
        "mhp=-9;0;0;", "mmax=120;0;0;", "mat=8;0;0;",
        "dlg=\\M0 你还想再试一次吗？ | * 从现在开始.../",
        "death=5,-1,-1,1", "end", "",
    ])
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(txt)
        tmp = f.name
    try:
        st = bridge._read_once(tmp, 999.0)
        check(st is not None and str(st.get("room")) == "PLACE_FAILURE", "parser: room parsed (%r)" % (st and st.get("room")))
        check(st is not None and st.get("death") == {"event": 5, "choice": -1, "curx": -1, "prompt": True},
              "parser: death parsed (%r)" % (st and st.get("death")))
        check(st is not None and "你还想再试一次吗" in str(st.get("dlg")), "parser: dlg parsed (%r)" % (st and str(st.get("dlg"))[:40]))
        check(st is not None and len(st.get("grid") or []) == 2, "parser: grid rows kept (%r)" % (st and len(st.get("grid") or [])))
    finally:
        import os as _os
        _os.unlink(tmp)

    print()
    if FAILS:
        print("FAILED %d / %d checks" % (len(FAILS), CHECKS))
        return 1
    print("ALL PASSED (%d checks)" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
