"""Generalized battle turn-feedback builder (pure logic, no I/O, unit-testable).

The harness bridge (GML injected into the game) writes a few battle variables into
runtime/room_state.txt every ~0.27 s:

    mhp=1300;0;0;       enemy HP slots (global.monsterhp[0..2])
    mmax=1300;0;0;      enemy max HP
    mat=7.5;0;0;        enemy attack
    boss=0,60,1,0,0,0   K.Round-ish boss meters: myself,crown,milk_counter,bowcounter,attacked,secondtime
    dlg=...             current / last dialogue or battle-narration text

`BattleFeedbackTracker.update()` turns successive states into the model-facing block
`obs.extra.battle.feedback`:

    {"enemies": [{"slot","hp","max_hp","atk","hp_delta","atk_delta"}],
     "kround":  {"crown_pct","crown_delta","bow_count","milk_count","secondtime"},
     "notes":   ["...plain-language hints..."]}

Deltas are against the previous sample, i.e. they are the RESULT of the last action
(attack -> hp_delta>0 / atk_delta>0 => the enemy healed and got stronger; bow ->
crown_delta>0 => the mechanic advanced).

Two generalization layers:

* `MECHANICS` - per-boss adapters that explain a special meter (currently K.Round's
  crown).  Add a new adapter here for new bosses whose meters the bridge exposes.
* Illegal / ineffective action hints:
    - joint-action requirements (`JOINT_ACTS`): an ACT that needs a living partner
      (K.Round's 深鞠躬 needs Ralsei) is flagged illegal when that partner is down;
    - stall detection: `stall_threshold` consecutive menu attempts that leave the
      whole battle signature (enemy hp/atk, meters, dialogue text) unchanged produce
      a generic "this selection seems illegal / ineffective, try another" note.

`tools/test_battle_feedback.py` is the offline test platform: synthetic sequences plus
a replay over a recorded run's steps.jsonl.  Neither touches the live game.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional


def _f(x: Any, default: float = 0.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


def enemies_from_state(state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Enemy HK/ATK slots from the bridge state (all battles, not boss-specific)."""
    mhp = list(state.get("mhp") or [])
    mmax = list(state.get("mmax") or [])
    mat = list(state.get("mat") or [])
    out: List[Dict[str, Any]] = []
    for i in range(min(3, max(len(mhp), len(mmax), len(mat)))):
        hp = _f(mhp[i] if i < len(mhp) else 0)
        mx = _f(mmax[i] if i < len(mmax) else 0)
        at = _f(mat[i] if i < len(mat) else 0)
        if hp > 0 or mx > 0:
            out.append({"slot": i, "hp": int(round(hp)), "max_hp": int(round(mx)), "atk": round(at, 1)})
    return out


def mechanics_from_state(state: Dict[str, Any]) -> Dict[str, Any]:
    """Special boss meters exposed by the bridge, keyed by mechanic name."""
    out: Dict[str, Any] = {}
    boss = state.get("boss")
    if isinstance(boss, dict):
        out["kround"] = {
            "crown_pct": int(round(_f(boss.get("crown", 0)))),
            "bow_count": int(_f(boss.get("bow", 0))),
            "milk_count": int(_f(boss.get("milk", 0))),
            "secondtime": int(_f(boss.get("secondtime", 0))),
        }
    return out


# ---------------------------------------------------------------- mechanic adapters
def _kround_notes(cur: Dict[str, Any], prev: Optional[Dict[str, Any]], party: Optional[Dict[str, Any]], notes: List[str]) -> None:
    k = cur.get("kround")
    if not k:
        return
    crown = int(k.get("crown_pct", 0))
    if crown >= 100:
        notes.append("皇冠已松脱(>=100%)：可以 MERCY 饶恕了（黄色名字）")
        return
    notes.append(f"皇冠 {crown}%：继续 ACT 鞠躬（+15%）/深鞠躬（+20%）；别 FIGHT（打它会回血加攻）")


MECHANICS = {"kround": _kround_notes}

# ------------------------------------------------------- joint-action requirements
# ACT name -> party member that must be alive for the ACT to be legal.
JOINT_ACTS = {
    "kround": [{"act": "深鞠躬", "needs": ["ralsei"], "fallback": "鞠躬（+15%）"}],
}


def joint_action_notes(mechanics: Dict[str, Any], party: Optional[Dict[str, Any]]) -> List[str]:
    notes: List[str] = []
    for mk, acts in JOINT_ACTS.items():
        if mk not in mechanics:
            continue
        for spec in acts:
            dead = [who for who in spec["needs"] if isinstance((party or {}).get(who), dict) and (party or {})[who].get("alive") is False]
            if dead:
                notes.append("「%s」需要 %s 存活（当前倒下）→ 该选项非法；改用 %s" % (spec["act"], "/".join(dead), spec.get("fallback", "其他动作")))
    return notes


class BattleFeedbackTracker:
    """Stateful delta/stall tracker.  Feed it successive bridge states."""

    def __init__(self, stall_threshold: int = 5) -> None:
        self.stall_threshold = stall_threshold
        self.prev: Optional[Dict[str, Any]] = None
        self._sig: Optional[tuple] = None
        self.stall: int = 0

    def reset(self) -> None:
        self.prev = None
        self._sig = None
        self.stall = 0

    @staticmethod
    def signature(enemies: List[Dict[str, Any]], mechanics: Dict[str, Any], dlg: str) -> tuple:
        return (
            tuple((e["slot"], e["hp"], e["atk"]) for e in enemies),
            tuple(sorted((mk, tuple(sorted(v.items()))) for mk, v in mechanics.items())),
            dlg or "",
        )

    def update(
        self,
        state: Dict[str, Any],
        party: Optional[Dict[str, Any]] = None,
        tried_menu: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """One sampling step.  `tried_menu` = the previous action was a menu attempt
        (tap/hold/combo), needed so wait/dialogue steps are not counted as stalls."""
        enemies = enemies_from_state(state)
        mechanics = mechanics_from_state(state)
        if not enemies and not mechanics:
            self.reset()
            return None

        cur: Dict[str, Any] = {"enemies": enemies}
        cur.update(mechanics)
        notes: List[str] = []

        prev = self.prev
        if prev is not None:
            for e in enemies:
                pe = next((x for x in (prev.get("enemies") or []) if x["slot"] == e["slot"]), None)
                if pe is None:
                    continue
                dh = e["hp"] - pe["hp"]
                da = e["atk"] - pe["atk"]
                if dh:
                    e["hp_delta"] = dh
                if abs(da) > 1e-6:
                    e["atk_delta"] = round(da, 1)
                if dh > 0:
                    notes.append("敌人hp +%d（回血/强化：攻击它反而帮它）" % dh)
                elif dh < 0:
                    notes.append("敌人hp %d" % dh)
                if da > 0:
                    notes.append("敌人atk +%s（变强了）" % da)
            for mk, info in mechanics.items():
                pi = prev.get(mk) if isinstance(prev, dict) else None
                if isinstance(pi, dict) and "crown_pct" in info and "crown_pct" in pi:
                    dc = int(info["crown_pct"]) - int(pi["crown_pct"])
                    if dc:
                        info["crown_delta"] = dc
                    if dc > 0:
                        notes.append("皇冠松动 +%d%% -> 现 %d%%（动作生效）" % (dc, info["crown_pct"]))
                    elif dc < 0:
                        notes.append("皇冠松动 %d%%" % dc)

        for mk, fn in MECHANICS.items():
            fn(cur, prev, party, notes)
        notes.extend(joint_action_notes(mechanics, party))

        dlg = str(state.get("dlg") or "")
        sig = self.signature(enemies, mechanics, dlg)
        if tried_menu and sig == self._sig:
            self.stall += 1
        else:
            self.stall = 0
        self._sig = sig
        if self.stall >= self.stall_threshold:
            notes.insert(
                0,
                "⚠ 连续 %d 步战斗状态无变化（敌人hp/atk、机制数值、文本都没动）：你选的菜单动作很可能非法/无效"
                "（例如需要队友存活、条件不满足、或菜单层级不对）。别反复按同一个——按下面 notes 换一个动作。" % self.stall,
            )

        cur["notes"] = notes
        sample = copy.deepcopy(cur)
        sample.pop("notes", None)
        self.prev = sample
        return cur
