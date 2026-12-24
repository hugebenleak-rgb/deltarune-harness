"""Offline test platform for the generalized battle-feedback system.

Nothing here touches the live game or a running run-agent: the tracker in
`game_harness/battle_feedback.py` is pure logic, so we can

  1. drive it with synthetic bridge states (unit tests), and
  2. replay a recorded run's steps.jsonl (every battle observation already carries
     the bridge-derived `feedback` block) and check that the generalized tracker
     reproduces the same enemy HP / meter / delta values, plus report stalls.

Run:
    python game_harness/tools/test_battle_feedback.py
    python game_harness/tools/test_battle_feedback.py runs/run_play/steps.jsonl
"""

from __future__ import annotations

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness.battle_feedback import (  # noqa: E402
    BattleFeedbackTracker,
    JOINT_ACTS,
    MECHANICS,
    enemies_from_state,
    joint_action_notes,
    mechanics_from_state,
)

CHECKS = 0
FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)


def state(hp=1300.0, atk=7.5, crown=None, milk=None, bow=None, secondtime=None, dlg="", extra_enemies=()):
    """Build a bridge-shaped state."""
    mhp = [float(hp)] + [float(e[0]) for e in extra_enemies] + [0.0] * 3
    mmax = [1300.0] + [float(e[0]) for e in extra_enemies] + [0.0] * 3
    mat = [float(atk)] + [float(e[1]) for e in extra_enemies] + [0.0] * 3
    st = {"mhp": mhp[:3], "mmax": mmax[:3], "mat": mat[:3], "dlg": dlg}
    if crown is not None:
        st["boss"] = {"idx": 0, "crown": float(crown), "milk": int(milk or 0), "bow": int(bow or 0),
                      "attacked": 0, "secondtime": int(secondtime or 0)}
    return st


def notes_of(fb) -> str:
    return " || ".join(fb.get("notes") or [])


def test_unit() -> None:
    print("== unit tests (synthetic bridge states) ==")

    # 1. bow: crown 0 -> 20 (+20)
    t = BattleFeedbackTracker()
    fb = t.update(state(crown=0), party={"ralsei": {"alive": True}})
    fb = t.update(state(crown=20), party={"ralsei": {"alive": True}})
    check(fb["kround"]["crown_pct"] == 20, "bow: crown_pct=20")
    check(fb["kround"].get("crown_delta") == 20, "bow: crown_delta=+20")
    check("皇冠松动 +20%" in notes_of(fb), "bow: note says crown +20%")
    check("深鞠躬" not in notes_of(fb) or "非法" not in notes_of(fb), "bow: no illegal note when Ralsei alive")

    # 2. attack -> the boss drinks milk: hp +300, atk +0.5
    t = BattleFeedbackTracker()
    t.update(state(hp=945, atk=7.5, crown=40), party={"ralsei": {"alive": True}})
    fb = t.update(state(hp=1245, atk=8.0, crown=40, milk=1), party={"ralsei": {"alive": True}})
    e = fb["enemies"][0]
    check(e["hp"] == 1245 and e["hp_delta"] == 300, "milk: hp +300 delta")
    check(e["atk"] == 8.0 and e["atk_delta"] == 0.5, "milk: atk +0.5 delta")
    n = notes_of(fb)
    check("回血/强化" in n, "milk: note explains heal/strengthen")
    check("变强了" in n, "milk: note says atk up")

    # 3. plain damage
    t = BattleFeedbackTracker()
    t.update(state(hp=1245, atk=8.0, crown=40), party={})
    fb = t.update(state(hp=1142, atk=8.0, crown=40), party={})
    check(fb["enemies"][0]["hp_delta"] == -103, "damage: hp -103")
    check("回血/强化" not in notes_of(fb), "damage: no heal note")

    # 4. crown reaches 100 -> mercy hint
    t = BattleFeedbackTracker()
    t.update(state(crown=80), party={"ralsei": {"alive": True}})
    fb = t.update(state(crown=100), party={"ralsei": {"alive": True}})
    check("MERCY" in notes_of(fb), "crown>=100 -> MERCY hint")

    # 5. illegal joint action when Ralsei is down
    t = BattleFeedbackTracker()
    t.update(state(crown=60), party={"ralsei": {"alive": True}})
    fb = t.update(state(crown=60), party={"ralsei": {"alive": False}, "kris": {"alive": True}})
    check("深鞠躬" in notes_of(fb) and "非法" in notes_of(fb), "Ralsei down -> deep-bow illegal hint")
    check("鞠躬（+15%）" in notes_of(fb), "Ralsei down -> fallback 鞠躬 hint")
    fb2 = t.update(state(crown=60), party={"ralsei": {"alive": True}})
    check("非法" not in notes_of(fb2), "Ralsei alive -> no illegal hint")

    # 6. generic stall detection
    t = BattleFeedbackTracker(stall_threshold=5)
    for i in range(4):
        fb = t.update(state(crown=60, dlg="same"), party={"ralsei": {"alive": True}}, tried_menu=True)
    check("连续" not in notes_of(fb), "stall: no hint before threshold (4 < 5)")
    for i in range(2):
        fb = t.update(state(crown=60, dlg="same"), party={"ralsei": {"alive": True}}, tried_menu=True)
    check("连续" in notes_of(fb) and "非法" in notes_of(fb), "stall: hint after 5 unchanged menu attempts")
    fb = t.update(state(crown=80, dlg="same"), party={"ralsei": {"alive": True}}, tried_menu=True)
    check("连续" not in notes_of(fb), "stall: reset after a state change")

    # 7. wait/dialogue steps (tried_menu=False) never count as stalls
    t = BattleFeedbackTracker(stall_threshold=3)
    for i in range(6):
        fb = t.update(state(crown=60, dlg="same"), party={}, tried_menu=False)
    check("连续" not in notes_of(fb), "stall: non-menu steps do not trigger")

    # 8. dialogue text change also breaks the stall (narration advancing)
    t = BattleFeedbackTracker(stall_threshold=3)
    for i in range(3):
        fb = t.update(state(crown=60, dlg="page %d" % i), party={}, tried_menu=True)
    check("连续" not in notes_of(fb), "stall: changing text resets it")

    # 9. multiple generic enemies (no boss) + overworld reset
    t = BattleFeedbackTracker()
    fb = t.update(state(hp=20, atk=3, extra_enemies=((20, 3),)), party={})
    check(len(fb["enemies"]) == 2 and "kround" not in fb, "generic enemies: 2 slots, no boss meter")
    check(t.update({"mhp": [0, 0, 0], "mmax": [0, 0, 0], "mat": [0, 0, 0], "dlg": ""}, party={}) is None, "empty state -> None")
    fb = t.update(state(hp=20, atk=3), party={})
    check("hp_delta" not in fb["enemies"][0], "reset after None: no bogus delta")

    # 10. other boss mechanic can be registered without touching the tracker
    old = dict(MECHANICS)
    try:
        MECHANICS["kround"] = lambda cur, prev, party, notes: notes.append("custom-mechanic")
        t = BattleFeedbackTracker()
        fb = t.update(state(crown=0), party={})
        check("custom-mechanic" in notes_of(fb), "MECHANICS registry is extensible")
    finally:
        MECHANICS.clear()
        MECHANICS.update(old)
    check("kround" in JOINT_ACTS, "JOINT_ACTS registry present")


def _fb_to_state(fb, dlg):
    """Reconstruct the bridge state from a recorded feedback block (inverse of the builder)."""
    st = {"mhp": [], "mmax": [], "mat": [], "dlg": dlg or ""}
    n = 0
    for i in range(3):
        e = next((x for x in (fb.get("enemies") or []) if x.get("slot") == i), None)
        st["mhp"].append(float(e["hp"]) if e else 0.0)
        st["mmax"].append(float(e["max_hp"]) if e else 0.0)
        st["mat"].append(float(e["atk"]) if e else 0.0)
        if e:
            n += 1
    k = fb.get("kround")
    if isinstance(k, dict):
        st["boss"] = {"idx": 0, "crown": float(k.get("crown_pct", 0)), "milk": int(k.get("milk_count", 0)),
                      "bow": int(k.get("bow_count", 0)), "attacked": 0, "secondtime": int(k.get("secondtime", 0))}
    return st


def test_replay(path: str) -> None:
    print("== replay %s ==" % path)
    if not os.path.exists(path):
        print("  (skip: file not found)")
        return
    tracker = BattleFeedbackTracker()
    n_steps = n_battle = n_cmp = 0
    mismatches: list[str] = []
    stalls = 0
    crowns: list[int] = []
    hp_seq: list[int] = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            ent = json.loads(line)
        except Exception:
            continue
        n_steps += 1
        obs = ent.get("obs") or {}
        extra = obs.get("extra") or {}
        b = extra.get("battle") or {}
        fb_rec = b.get("feedback")
        if not b.get("in_battle"):
            tracker.reset()
            continue
        if not isinstance(fb_rec, dict):
            continue
        n_battle += 1
        st = _fb_to_state(fb_rec, extra.get("dialogue"))
        last_actions = obs.get("last_actions") or []
        tried = any(str((a or {}).get("type", "")) in ("tap", "hold", "combo") for a in last_actions[-3:])
        fb_new = tracker.update(st, party=b.get("party"), tried_menu=tried)
        if fb_new is None:
            mismatches.append("step %s: tracker returned None for recorded feedback" % obs.get("step_index"))
            continue
        if tracker.stall >= tracker.stall_threshold:
            stalls += 1
        if "kround" in fb_rec:
            crowns.append(int(fb_rec["kround"].get("crown_pct", 0)))
        if fb_rec.get("enemies"):
            hp_seq.append(int(fb_rec["enemies"][0].get("hp", 0)))
        for e in fb_rec.get("enemies") or []:
            e2 = next((x for x in fb_new["enemies"] if x["slot"] == e.get("slot")), None)
            if e2 is None:
                mismatches.append("step %s: missing enemy slot %s" % (obs.get("step_index"), e.get("slot")))
                continue
            n_cmp += 1
            for key in ("hp", "max_hp", "atk"):
                if e2.get(key) != e.get(key):
                    mismatches.append("step %s: enemy %s %s %r != %r" % (obs.get("step_index"), e.get("slot"), key, e2.get(key), e.get(key)))
            for key in ("hp_delta", "atk_delta"):
                if e.get(key) is not None and e2.get(key) != e.get(key):
                    mismatches.append("step %s: enemy %s %s %r != %r" % (obs.get("step_index"), e.get("slot"), key, e2.get(key), e.get(key)))
        k_rec = fb_rec.get("kround")
        if isinstance(k_rec, dict):
            k_new = fb_new.get("kround") or {}
            n_cmp += 1
            for key in ("crown_pct", "bow_count", "milk_count", "secondtime", "crown_delta"):
                if k_rec.get(key) is not None and k_new.get(key) != k_rec.get(key):
                    mismatches.append("step %s: kround %s %r != %r" % (obs.get("step_index"), key, k_new.get(key), k_rec.get(key)))
            if k_rec.get("crown_delta"):
                if ("皇冠松动 +%d%%" % int(k_rec["crown_delta"])) not in notes_of(fb_new):
                    mismatches.append("step %s: missing crown-delta note" % obs.get("step_index"))
    print("  steps=%d battle_steps=%d comparisons=%d mismatches=%d" % (n_steps, n_battle, n_cmp, len(mismatches)))
    if crowns:
        print("  recorded crown_pct sequence (unique): %s" % sorted(set(crowns)))
    if hp_seq:
        print("  recorded boss hp range: %d..%d" % (min(hp_seq), max(hp_seq)))
    print("  stall-hint steps in replay: %d" % stalls)
    for m in mismatches[:12]:
        print("   ", m)
    check(len(mismatches) == 0, "replay: generalized tracker reproduces recorded feedback (%d mismatches)" % len(mismatches))
    check(n_battle > 0, "replay: found battle steps to compare")
    check(n_cmp > 0, "replay: numeric comparisons happened")


def main() -> int:
    test_unit()
    replay = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "game_harness", "runs", "run_play", "steps.jsonl")
    test_replay(replay)
    print()
    if FAILS:
        print("FAILED %d / %d checks" % (len(FAILS), CHECKS))
        return 1
    print("ALL PASSED (%d checks)" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
