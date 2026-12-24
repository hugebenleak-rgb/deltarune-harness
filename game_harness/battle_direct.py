"""JSON-driven battle orders ("direct mode", harness v15).

The model returns a list of battle orders for the current turn.  This module validates
the WHOLE list against the LIVE options exported by the game bridge
(``extra.battle.options``: ``global.canact/actname/actcost/actactor``, ``global.spell`` /
``spellcost`` / ``spelltarget`` / ``spellnameb``, ``global.item`` / ``itemname``,
``global.monster`` / ``monstername`` / ``monsterhp`` / ``mercymod`` — refreshed every 8
frames, so commands / ACTs / spells / items follow the battle and the turn).  The return
value is either the resolved game actions or a list of invalid reasons naming what is
currently available (e.g. ``无该行动「鞠躬」：King 当前可选 ACT 是 查看 / 交谈 / 朱红碎击``).

Validated orders are written one at a time to ``runtime/battle_cmd.txt`` as
    seq|actor_char_id|ca|fa|cs|ct|tp_delta|heal_delta|act_enemy|act_slot|item_id
The injected game bridge applies them directly to the game's action variables at the
command menu (myfight==0 && bmenuno==0) and calls scr_nexthero() itself — no cursor keys,
menus/icons untouched.  ``ca/fa/cs/ct`` mirror the game's own confirm paths:
    FIGHT  ca=1  fa=1  ct=enemy slot (0-based)
    MAGIC  ca=2  fa=2  cs=spell id (heal 2 / pacify 3 / rude_buster 4) ct=target
    SPARE  ca=2  fa=10 cs=100 ct=enemy slot
    DEFEND ca=10 fa=4  heal=40 (+16% TP via scr_tensionheal(40))
    ITEM   ca=4  fa=3  cs=item id+200, ct=party slot (single-target item); item_id set
    ACT    act_enemy/act_slot set; the bridge mirrors the bmenuno==9 confirm path
           (monsterinstance[enemy].acting, acting[], faceaction=6/charaction=9, TP cost)
``ct`` for party-targeted spells/items is the PARTY SLOT (0=Kris,1=Susie,2=Ralsei):
scr_spell() does ``scr_heal(star, ...)`` -> ``global.char[star]``; it is NOT a char id.
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

RUNTIME_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime")
CMD_PATH = os.path.join(RUNTIME_DIR, "battle_cmd.txt")

CHAR_IDS = {"kris": 1, "susie": 2, "ralsei": 3}
TURN_ORDER = {"kris": 0, "susie": 1, "ralsei": 2}
BATTLE_COMMANDS = ("fight", "act", "magic", "item", "mercy", "defend")

# Fallback tables, used ONLY when the bridge has no live options (old data.win / a
# synthetic state in a test): spell id / tension cost / caster / target kind.
SPELLS = {
    2: {"key": "heal_prayer", "id": 2, "cost": 80, "tp": 32.0, "by": "ralsei", "target": "party"},
    3: {"key": "pacify", "id": 3, "cost": 40, "tp": 16.0, "by": "ralsei", "target": "enemy"},
    4: {"key": "rude_buster", "id": 4, "cost": 125, "tp": 50.0, "by": "susie", "target": "enemy"},
}
SPELL_KEYS = {v["key"]: v for v in SPELLS.values()}
SPELL_ALIASES = {
    "heal_prayer": {"heal_prayer", "heal prayer", "heal", "healprayer", "治愈祈祷", "治愈", "治疗", "回血", "治疗祷言"},
    "pacify": {"pacify", "安抚", "pacify(安抚)"},
    "rude_buster": {"rude_buster", "rude buster", "rudebuster", "rude", "粗暴碎击", "粗暴碎击!", "碎击"},
}
# commands each actor has in the 5-icon battle menu (Kris slot 2 = ACT, others = MAGIC)
ACTOR_COMMANDS = {
    "kris": ["fight", "act", "item", "mercy", "defend"],
    "susie": ["fight", "magic", "item", "mercy", "defend"],
    "ralsei": ["fight", "magic", "item", "mercy", "defend"],
}
ALIASES = {
    "kris": "kris", "克里斯": "kris",
    "ralsei": "ralsei", "拉尔赛": "ralsei", "拉尔塞": "ralsei",
    "susie": "susie", "苏西": "susie",
}
ACT_ACTOR_MEMBERS = {0: ["kris"], 1: ["kris"], 2: ["susie"], 3: ["ralsei"], 4: ["susie", "ralsei"]}


def _norm(s: object) -> str:
    return str(s or "").strip().lower().replace(" ", "_").replace("-", "_")


def _resolve_actor(raw: object) -> Optional[str]:
    a = ALIASES.get(str(raw or "").strip().lower())
    if a:
        return a
    n = _norm(raw)
    return n if n in CHAR_IDS else None


def _synth_options(state: Dict[str, object]) -> Dict[str, object]:
    """Minimal options from a legacy state (no bridge options available)."""
    party_info = state.get("party") or {}
    party = []
    for name in ("kris", "susie", "ralsei"):
        info = party_info.get(name) if isinstance(party_info, dict) else None
        if not isinstance(info, dict):
            continue
        party.append({"name": name, "char_id": CHAR_IDS[name], "slot": CHAR_IDS[name] - 1,
                      "hp": info.get("hp"), "maxhp": info.get("maxhp"),
                      "alive": info.get("alive", True), "commands": list(ACTOR_COMMANDS[name])})
    enemies = []
    for e in (state.get("enemies") or []):
        enemies.append({"slot": int(e.get("slot", 0)), "name": str(e.get("name") or f"enemy{e.get('slot', 0)}"),
                        "hp": e.get("hp"), "maxhp": e.get("maxhp"), "atk": e.get("atk"),
                        "spareable": bool(state.get("spareable")), "spareable_reason": "",
                        "mercymod": None, "mercymax": None, "status": 0, "tired": False, "acts": []})
    spells: Dict[str, List[Dict[str, object]]] = {"kris": [], "susie": [], "ralsei": []}
    tp = float(state.get("tp_pct") or 0.0)
    for spec in SPELLS.values():
        spells[spec["by"]].append({"slot": 0, "id": spec["id"], "name": spec["key"],
                                   "name_full": spec["key"], "cost_tp": spec["tp"],
                                   "cost_tension": spec["cost"], "target": spec["target"],
                                   "affordable": tp + 0.5 >= spec["tp"]})
    return {"actor": state.get("actor"), "tp_pct": tp, "party": party, "enemies": enemies,
            "spells": spells, "items": [], "synthetic": True}


def _spell_static_key(spell: Dict[str, object]) -> Optional[str]:
    sid = int(spell.get("id") or 0)
    if sid in SPELLS:
        return SPELLS[sid]["key"]
    return None


def _spell_keys(spell: Dict[str, object]) -> set:
    keys = {_norm(spell.get("name")), _norm(spell.get("name_full")),
            str(spell.get("id")), str(spell.get("slot"))}
    sk = _spell_static_key(spell)
    if sk:
        keys |= {_norm(a) for a in SPELL_ALIASES.get(sk, set())}
        keys.add(_norm(sk))
    return {k for k in keys if k}


def _match_spell(action_raw: str, spells: List[Dict[str, object]]) -> Optional[Dict[str, object]]:
    key = _norm(action_raw)
    if not key:
        return None
    for sp in spells:
        if key in _spell_keys(sp):
            return sp
    return None


def _act_label(a: Dict[str, object]) -> str:
    return str(a.get("label") or a.get("name") or "")


def _match_act(action_raw: str, acts: List[Dict[str, object]]) -> Optional[Dict[str, object]]:
    key = _norm(action_raw)
    if not key:
        return None

    def keys_of(a: Dict[str, object]) -> set:
        base = _norm(a.get("name"))
        actor = _norm(a.get("actor"))
        out = {base, _norm(a.get("label")), str(a.get("slot"))}
        if base and actor:
            out |= {f"{base}({actor})", f"{base}（{actor}）", f"{base}_{actor}", f"{base}:{actor}"}
        return {k for k in out if k}

    for a in acts:
        if key in keys_of(a):
            return a
    for a in acts:
        base = _norm(a.get("name"))
        if base and (base in key or key in base):
            return a
    return None


def _match_item(action_raw: str, items: List[Dict[str, object]]) -> Optional[Dict[str, object]]:
    key = _norm(action_raw)
    if not key:
        return None
    for it in items:
        if key in (_norm(it.get("name")), str(it.get("id")), str(it.get("slot"))):
            return it
    for it in items:
        nm = _norm(it.get("name"))
        if nm and (nm in key or key in nm):
            return it
    return None


def _resolve_enemy(target_raw: str, enemies: List[Dict[str, object]], default_first: bool = True) -> Optional[int]:
    """Resolve a fight/magic/spare/act target to an enemy slot.  Empty/'first' -> first."""
    t = str(target_raw or "").strip().lower()
    if t in ("", "first", "1", "第一个", "首个", "第一个敌人", "enemy0", "slot0"):
        return int(enemies[0]["slot"]) if (enemies and default_first) else None
    for e in enemies:
        nm = str(e.get("name") or "").strip().lower()
        if nm and t == nm:
            return int(e["slot"])
    for e in enemies:
        nm = str(e.get("name") or "").strip().lower()
        if nm and (nm in t or t in nm):
            return int(e["slot"])
    if t.isdigit():
        for e in enemies:
            if int(e["slot"]) == int(t):
                return int(e["slot"])
    return None


def _enemy_list_text(enemies: List[Dict[str, object]]) -> str:
    if not enemies:
        return "无"
    return " / ".join(f"{e.get('name') or '?'}(slot {e.get('slot')})" for e in enemies)


def _acts_text(acts: List[Dict[str, object]]) -> str:
    if not acts:
        return "无"
    parts = []
    for a in acts:
        c = float(a.get("cost_tp") or 0.0)
        tag = f"（{c:g}% TP）" if c > 0 else ""
        parts.append(f"{_act_label(a)}{tag}")
    return " / ".join(parts)


def _spells_text(spells: List[Dict[str, object]]) -> str:
    if not spells:
        return "无"
    return " / ".join(f"{sp.get('name')}（{float(sp.get('cost_tp') or 0):g}% TP）" for sp in spells)


def _items_text(items: List[Dict[str, object]]) -> str:
    if not items:
        return "无"
    return " / ".join(f"{it.get('name')}（{it.get('target')}）" for it in items)


def _party_text(party: List[Dict[str, object]]) -> str:
    if not party:
        return "无"
    return " / ".join(f"{p['name']}{'✓' if p.get('alive') else '(倒下)'}" for p in party)


def validate_plan(orders: List[Dict[str, object]], state: Dict[str, object]) -> Tuple[List[dict], List[str]]:
    """Validate a whole turn's battle orders against the LIVE options.

    `orders`: [{actor, command, action, target}] (the decision's battle actions).
    `state`:  {options: <build_battle_options dict>, actor?, party?, tp_pct?, spareable?,
               enemies?}.  `options` is authoritative; the legacy flat fields are only a
               fallback when the bridge does not provide options.
    Returns (resolved_actions_in_turn_order, errors); errors non-empty => reject ALL.
    """
    errors: List[str] = []
    resolved: List[dict] = []
    if not orders:
        return [], ["没有 battle 指令（battle 订单为空）"]
    # Live phase from the source (myfight/bmenuno), NOT just the CV hint: direct commands
    # are applied only at the command menu (myfight==0 && bmenuno==0).  A plan validated
    # while a submenu / dialogue / attack bar is up would be written and then silently
    # ignored by the bridge (old 5s "游戏没在 5s 内应用" timeout, 2026-12-24 16:4x).
    _phase = str(state.get("phase") or "")
    _myf = state.get("myfight")
    _bmenu = state.get("bmenuno")
    if state.get("in_battle") is False:
        return [], ["当前不在战斗中：battle 指令无效（还没进战斗菜单）"]
    if _phase == "battle_dialogue":
        return [], ["战斗中正在播对话/演出（battle.phase=battle_dialogue）：先用 dialogue 或 enter 推进，"
                    "回到指令菜单（battle_menu）再下 battle 指令"]
    if _phase in ("dodge_box", "attack_bar"):
        return [], ["现在不是选指令阶段（攻击条/弹幕中）：等回到指令菜单再下指令"]
    if (_myf is not None and int(_myf) != 0) or (_bmenu is not None and int(_bmenu) != 0):
        return [], [f"现在不是指令菜单（myfight={_myf}, bmenuno={_bmenu}）：子菜单/演出中不接收 battle 指令；"
                    f"先按 x 取消子菜单或推进对话，回到 myfight=0 且 bmenuno=0 再下指令（整批未执行）"]
    opts = state.get("options") if isinstance(state.get("options"), dict) else None
    if not opts or not (opts.get("party") or opts.get("enemies")):
        opts = _synth_options(state)
    tp_now = float(opts.get("tp_pct") if opts.get("tp_pct") is not None else (state.get("tp_pct") or 0.0))
    party = {str(p.get("name")): p for p in (opts.get("party") or [])}
    enemies = list(opts.get("enemies") or [])
    spells_by: Dict[str, List[Dict[str, object]]] = opts.get("spells") or {}
    items = list(opts.get("items") or [])
    current_actor = str(opts.get("actor") or state.get("actor") or "").strip().lower() or None
    current_idx = TURN_ORDER.get(current_actor, 0) if current_actor else 0
    seen: set = set()
    total_tp = 0.0
    tp_breakdown: List[str] = []

    for o in orders:
        actor_raw = str(o.get("actor") or "").strip()
        actor = _resolve_actor(actor_raw)
        cmd_raw = str(o.get("command") or "").strip()
        cmd = _norm(cmd_raw)
        act_raw = str(o.get("action") or "").strip()
        tgt_raw = str(o.get("target") or "").strip()
        label = f"{actor or actor_raw or '?'}:{cmd or '?'}"
        if actor is None:
            errors.append(f"{label}: 无此角色「{actor_raw}」（当前队伍：{_party_text(list(party.values()))}；可用：kris、susie、ralsei）")
            continue
        if actor in seen:
            errors.append(f"{label}: {actor} 在这一轮里出现了两次（每个队员每轮只能下一个指令）")
            continue
        seen.add(actor)
        pinfo = party.get(actor)
        if pinfo is None:
            errors.append(f"{label}: {actor} 不在当前战斗中（在场队员：{_party_text(list(party.values()))}）")
            continue
        if pinfo.get("alive") is False:
            alive = [p["name"] for p in party.values() if p.get("alive")]
            errors.append(f"{label}: {actor} 已倒下，不能行动（当前可行动队员：{' / '.join(alive) or '无'}）")
            continue
        if TURN_ORDER.get(actor, 0) < current_idx:
            errors.append(
                f"{label}: {actor} 这一轮已经行动过了（现在轮到 {current_actor}）；整批被拒。"
                f"请只从 {current_actor} 开始排（轮到谁就写谁，别带已经行动过的队员）")
            continue
        commands = list(pinfo.get("commands") or ACTOR_COMMANDS[actor])
        if cmd not in commands:
            if cmd == "magic":
                why = f"{actor} 没有 MAGIC（第 2 格是 ACT；只有 Susie、Ralsei 有 MAGIC）"
            elif cmd == "act":
                why = f"{actor} 没有 ACT（只有 Kris 的第 2 格是 ACT；{actor} 的第 2 格是 MAGIC）"
            elif cmd in BATTLE_COMMANDS:
                why = f"{actor} 现在没有「{cmd}」指令"
            else:
                why = f"无该行动「{cmd_raw}」"
            errors.append(f"{label}: {why}；{actor} 当前可选指令：{' / '.join(commands)}")
            continue

        if cmd == "defend":
            resolved.append({"actor": actor, "label": label, "kind": "defend", "ca": 10, "fa": 4,
                             "cs": 0, "ct": 0, "tp": 0, "heal": 40, "act_enemy": -1, "act_slot": 0,
                             "item_id": 0, "consumes": [actor]})
            continue

        if cmd == "fight":
            idx = _resolve_enemy(tgt_raw, enemies)
            if idx is None:
                errors.append(f"{label}: 无此目标「{tgt_raw}」；当前敌人：{_enemy_list_text(enemies)}。"
                              f"target 写敌人名或留空（默认第一个）")
                continue
            resolved.append({"actor": actor, "label": label, "kind": "fight", "ca": 1, "fa": 1,
                             "cs": 0, "ct": idx, "tp": 0, "heal": 0, "act_enemy": -1, "act_slot": 0,
                             "item_id": 0, "consumes": [actor]})
            continue

        if cmd == "mercy":
            idx = _resolve_enemy(tgt_raw, enemies)
            if idx is None:
                errors.append(f"{label}: 无此目标「{tgt_raw}」；当前敌人：{_enemy_list_text(enemies)}")
                continue
            e = next((x for x in enemies if int(x["slot"]) == idx), None) or {}
            if not e.get("spareable"):
                sp_ok = [x.get("name") for x in enemies if x.get("spareable")]
                _mm = e.get("mercymod")
                _mx = e.get("mercymax")
                _mtext = (f"{float(_mm):g}/{float(_mx):g}" if _mm is not None and _mx is not None else "?")
                errors.append(
                    f"{label}: 无该行动「mercy」：{e.get('name') or '?'} 还不可饶恕"
                    f"（mercy {_mtext}，名字未变黄/★）；"
                    f"当前可饶恕的敌人：{' / '.join([s for s in sp_ok if s]) or '无'}。"
                    f"不可饶恕时 mercy 无效，请用 fight / act / magic / defend")
                continue
            resolved.append({"actor": actor, "label": label, "kind": "mercy", "ca": 2, "fa": 10,
                             "cs": 100, "ct": idx, "tp": 0, "heal": 0, "act_enemy": -1, "act_slot": 0,
                             "item_id": 0, "consumes": [actor]})
            continue

        if cmd == "act":
            if not tgt_raw:
                errors.append(f"{label}: 缺少目标：act 需要『行动命令 + 敌人 + 具体行动』三层，请填 target"
                              f"（当前敌人：{_enemy_list_text(enemies)}；每人的可选行动见 options.enemies[].acts）")
                continue
            idx = _resolve_enemy(tgt_raw, enemies, default_first=False)
            if idx is None:
                errors.append(f"{label}: 无此目标「{tgt_raw}」；当前敌人：{_enemy_list_text(enemies)}")
                continue
            e = next((x for x in enemies if int(x["slot"]) == idx), None) or {}
            acts = list(e.get("acts") or [])
            if not act_raw:
                _hint_names = " / ".join([_act_label(x) for x in acts[:3]]) or "无"
                errors.append(f"{label}: 缺少具体行动：{e.get('name')} 当前可选 ACT：{_acts_text(acts)}；"
                              f"请填 action（如 {_hint_names}）")
                continue
            a = _match_act(act_raw, acts)
            if a is None:
                errors.append(f"{label}: 无该行动「{act_raw}」：{e.get('name')} 当前可选 ACT 是：{_acts_text(acts)}"
                              f"（该行动在当前战斗中不存在/不适用于 {e.get('name')}；未执行）")
                continue
            if not a.get("available"):
                errors.append(f"{label}: 无该行动「{_act_label(a)}」：{a.get('why') or '当前不可用'}；"
                              f"{e.get('name')} 当前可用 ACT："
                              f"{_acts_text([x for x in acts if x.get('available')])}")
                continue
            aa = int(a.get("actor_id") or 1)
            cost_t = float(a.get("cost_tension") or 0.0)
            cost_tp = float(a.get("cost_tp") or 0.0)
            consumes = [actor] + [m for m in ACT_ACTOR_MEMBERS.get(aa, []) if m != actor]
            if aa in (2, 4):
                consumes.append("susie")
            if aa in (3, 4):
                consumes.append("ralsei")
            consumes = list(dict.fromkeys(consumes))
            resolved.append({"actor": actor, "label": label, "kind": "act", "ca": 9, "fa": 6,
                             "cs": 0, "ct": 0, "tp": -cost_t, "heal": 0,
                             "act_enemy": int(e["slot"]), "act_slot": int(a["slot"]), "item_id": 0,
                             "act_name": str(a.get("name")), "act_actor": str(a.get("actor") or "kris"),
                             "consumes": consumes})
            if cost_tp > 0:
                total_tp += cost_tp
                tp_breakdown.append(f"ACT {a.get('name')} {cost_tp:g}%")
            continue

        if cmd == "magic":
            spells = list(spells_by.get(actor) or [])
            if not spells:
                errors.append(f"{label}: 无该行动「magic」：{actor} 当前没有可选法术；"
                              f"{actor} 当前可选指令：{' / '.join(commands)}")
                continue
            if not act_raw:
                errors.append(f"{label}: 缺少具体法术：{actor} 当前可选法术：{_spells_text(spells)}；"
                              f"请填 action")
                continue
            sp = _match_spell(act_raw, spells)
            if sp is None:
                errors.append(f"{label}: 无该行动「{act_raw}」：{actor} 当前可选法术是：{_spells_text(spells)}"
                              f"（该法术不在 {actor} 当前的 MAGIC 列表里；未执行）")
                continue
            cost_t = float(sp.get("cost_tension") or 0.0)
            cost_tp = float(sp.get("cost_tp") or 0.0)
            target_kind = str(sp.get("target") or "enemy")
            if target_kind == "party":
                if tgt_raw:
                    who = _resolve_actor(tgt_raw)
                    if who is None or who not in party:
                        errors.append(f"{label}: 无此目标「{tgt_raw}」：{sp.get('name')} 的目标必须是当前队员"
                                      f"（{_party_text(list(party.values()))}）；不填则对自己用")
                        continue
                else:
                    who = actor
                ct = int(party[who]["slot"])
            elif target_kind == "enemy":
                idx = _resolve_enemy(tgt_raw, enemies)
                if idx is None:
                    errors.append(f"{label}: 无此目标「{tgt_raw}」：{sp.get('name')} 的目标必须是当前敌人"
                                  f"（{_enemy_list_text(enemies)}）；target 留空 = 第一个敌人")
                    continue
                ct = idx
            else:
                ct = 0
            if not sp.get("affordable"):
                errors.append(f"{label}: TP 不足：{sp.get('name')} 需要 {cost_tp:g}% TP，当前 TP {tp_now:.0f}%"
                              f"（未执行）")
                continue
            resolved.append({"actor": actor, "label": label, "kind": "magic", "ca": 2, "fa": 2,
                             "cs": int(sp.get("id") or 0), "ct": ct, "tp": -cost_t, "heal": 0,
                             "act_enemy": -1, "act_slot": 0, "item_id": 0,
                             "spell_name": str(sp.get("name")), "consumes": [actor]})
            total_tp += cost_tp
            tp_breakdown.append(f"{sp.get('name')} {cost_tp:g}%")
            continue

        if cmd == "item":
            if not act_raw:
                errors.append(f"{label}: 缺少具体道具：请填 action（当前道具：{_items_text(items)}）")
                continue
            it = _match_item(act_raw, items)
            if it is None:
                errors.append(f"{label}: 无该物品「{act_raw}」：当前道具是：{_items_text(items)}"
                              f"（背包里没有该道具；未执行）")
                continue
            if not it.get("usable"):
                errors.append(f"{label}: 无该行动「{it.get('name')}」：该道具现在不能使用；"
                              f"当前可用道具：{_items_text([x for x in items if x.get('usable')])}")
                continue
            tkind = str(it.get("target") or "self")
            ct = 0
            if tkind == "party":
                if tgt_raw:
                    who = _resolve_actor(tgt_raw)
                    if who is None or who not in party:
                        errors.append(f"{label}: 无此目标「{tgt_raw}」：{it.get('name')} 的目标必须是当前队员"
                                      f"（{_party_text(list(party.values()))}）；不填则对自己用")
                        continue
                else:
                    who = actor
                ct = int(party[who]["slot"])
            resolved.append({"actor": actor, "label": label, "kind": "item", "ca": 4, "fa": 3,
                             "cs": int(it.get("id") or 0) + 200, "ct": ct, "tp": 0, "heal": 0,
                             "act_enemy": -1, "act_slot": 0, "item_id": int(it.get("id") or 0),
                             "item_name": str(it.get("name")), "consumes": [actor]})
            continue

    # ---- decision-level total TP check (the WHOLE decision's spells + ACTs) ----
    if total_tp > tp_now + 0.5:
        errors.append(
            f"TP 不足：本次决策总消耗 TP {total_tp:g}%（" + " + ".join(tp_breakdown) +
            f"）> 当前 TP {tp_now:.1f}%（整批被拒，未执行；请减少法术/ACT，或改用 defend 攒 TP）")

    resolved.sort(key=lambda a: TURN_ORDER.get(a["actor"], 9))

    # ---- turn-order / ACT-consumption simulation ----
    # The game advances the menu via scr_nexthero(): from the current actor to the next
    # present & alive member; a member consumed by an ACT (global.acting[slot]==1) is
    # skipped.  If the plan skips a member whose menu WILL appear, the direct executor
    # waits for a char that never gets a menu (5s timeout per order) -> reject up front.
    if resolved and not any("已经行动过" in e for e in errors):
        consumed: Dict[str, str] = {}
        for a in resolved:
            if a["actor"] in consumed:
                errors.append(
                    f"{a['label']}: {a['actor']} 已被 {consumed[a['actor']]} 占用（该 ACT 由 {a['actor']} 执行，"
                    f"{a['actor']} 这一轮不会再出指令菜单），不能再给 {a['actor']} 下指令；本次决策作废，请删掉这一条")
            for m in (a.get("consumes") or [a["actor"]]):
                consumed.setdefault(m, a["label"])
        by_actor = {a["actor"]: a for a in resolved}
        order_seq: List[str] = []
        skip: set = set()
        for a in resolved:
            for m in (a.get("consumes") or [a["actor"]]):
                skip.add(m)
        for p in sorted(party.values(), key=lambda x: TURN_ORDER.get(str(x.get("name")), 9)):
            nm = str(p.get("name"))
            if TURN_ORDER.get(nm, 9) < current_idx:
                continue
            if not p.get("alive"):
                continue
            if nm in consumed and nm not in by_actor:
                continue  # consumed by an ACT, no order -> skipped on purpose
            if nm in by_actor:
                order_seq.append(nm)
                for m in (by_actor[nm].get("consumes") or [nm]):
                    # a later order for a member consumed by this ACT is an error
                    if m != nm and m in by_actor and TURN_ORDER.get(m, 9) > TURN_ORDER.get(nm, 9) and m not in order_seq:
                        # handled by the consumed check above (errors already added)
                        pass
                continue
            # nm has NO order: fine only if no later order exists in the plan
            later = [x for x in by_actor if TURN_ORDER.get(x, 9) > TURN_ORDER.get(nm, 9)]
            if later:
                alive_order = [p2["name"] for p2 in sorted(party.values(),
                                                          key=lambda x: TURN_ORDER.get(str(x.get("name")), 9))
                               if p2.get("alive") and TURN_ORDER.get(str(p2.get("name")), 9) >= current_idx]
                errors.append(
                    f"缺少 {nm} 的指令：现在轮到 {current_actor}，行动顺序是 {' → '.join(alive_order)}；"
                    f"不能跳过 {nm} 直接给 {later[0]} 下指令（整批被拒）。请按顺序从 {current_actor} 开始写，"
                    f"或本轮只写 {nm}")
                break

    if errors:
        return [], errors
    return resolved, []


def clear_command() -> None:
    """Empty runtime/battle_cmd.txt so a timed-out REJECTED plan can never be applied
    later (the bridge polls the file whenever char[charturn]==actor at the command menu;
    a stale command left behind after a 5s timeout was applied later when the actor's
    menu came back — 2026-12-24 16:4x King battle)."""
    try:
        os.makedirs(RUNTIME_DIR, exist_ok=True)
        with open(CMD_PATH, "w", encoding="utf-8") as f:
            f.write("")
    except Exception:
        pass


def write_command(action: dict, seq: int) -> None:
    os.makedirs(RUNTIME_DIR, exist_ok=True)
    line = "%d|%d|%d|%d|%d|%d|%d|%d|%d|%d|%d" % (
        seq, CHAR_IDS[action["actor"]], int(action.get("ca", 0)), int(action.get("fa", 0)),
        int(action.get("cs", 0)), int(action.get("ct", 0)), int(action.get("tp", 0)),
        int(action.get("heal", 0)), int(action.get("act_enemy", -1)), int(action.get("act_slot", 0)),
        int(action.get("item_id", 0)),
    )
    with open(CMD_PATH, "w", encoding="utf-8") as f:
        f.write(line)
