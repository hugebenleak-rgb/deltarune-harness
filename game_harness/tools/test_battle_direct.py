"""Offline tests for the v15 direct battle validator (live options + invalid reasons).

Run: python game_harness/tools/test_battle_direct.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from game_harness import battle, battle_direct as bd  # noqa: E402

FAILS = []
CHECKS = 0


def check(name, cond, detail=""):
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(name)
        print("FAIL", name, detail)


def king_options(tp=30.0, ralsei_alive=True, susie_alive=True, extra_acts=None, spareable=False, actor="kris"):
    party = [
        {"name": "kris", "char_id": 1, "slot": 0, "hp": 42.0, "maxhp": 90.0, "alive": True,
         "commands": ["fight", "act", "item", "mercy", "defend"]},
    ]
    if susie_alive:
        party.append({"name": "susie", "char_id": 2, "slot": 1, "hp": 60.0, "maxhp": 110.0, "alive": True,
                      "commands": ["fight", "magic", "item", "mercy", "defend"]})
    else:
        party.append({"name": "susie", "char_id": 2, "slot": 1, "hp": 0.0, "maxhp": 110.0, "alive": False,
                      "commands": ["fight", "magic", "item", "mercy", "defend"]})
    party.append({"name": "ralsei", "char_id": 3, "slot": 2, "hp": 20.0 if ralsei_alive else 0.0,
                  "maxhp": 70.0, "alive": ralsei_alive,
                  "commands": ["fight", "magic", "item", "mercy", "defend"]})
    acts = [
        {"slot": 0, "name": "查看", "cost_tp": 0.0, "cost_tension": 0.0, "actor": "kris", "actor_id": 1,
         "available": True, "why": ""},
        {"slot": 1, "name": "交谈", "cost_tp": 0.0, "cost_tension": 0.0, "actor": "kris", "actor_id": 1,
         "available": True, "why": ""},
        {"slot": 2, "name": "朱红碎击", "cost_tp": 60.0, "cost_tension": 150.0, "actor": "kris", "actor_id": 1,
         "available": tp >= 60.0, "why": "" if tp >= 60.0 else f"TP 不足（需要 60%，当前 {tp:.0f}%）"},
    ]
    if extra_acts:
        for _a in extra_acts:
            _a = dict(_a)
            _aa = int(_a.get("actor_id") or 1)
            _why = ""
            if _aa in (2, 4) and not susie_alive:
                _why = "需要 susie 一起行动，但 susie 已倒下"
            if _aa in (3, 4) and not ralsei_alive:
                _why = "需要 ralsei 一起行动，但 ralsei 已倒下"
            if _why:
                _a["available"] = False
                _a["why"] = _why
            acts.append(_a)
    enemies = [{"slot": 0, "name": "King", "hp": 2373.0, "maxhp": 2800.0, "atk": 8.0, "status": 0,
                "tired": False, "mercymod": 100.0 if spareable else 20.0, "mercymax": 100.0,
                "spareable": spareable, "acts": acts}]
    spells = {
        "kris": [],
        "susie": [{"slot": 0, "id": 4, "name": "粗暴碎击", "name_full": "粗暴碎击", "cost_tp": 50.0,
                   "cost_tension": 125.0, "target": "enemy", "affordable": tp >= 50.0}],
        "ralsei": [
            {"slot": 0, "id": 3, "name": "安抚", "name_full": "安抚", "cost_tp": 16.0,
             "cost_tension": 40.0, "target": "enemy", "affordable": tp >= 16.0},
            {"slot": 1, "id": 2, "name": "治疗祷言", "name_full": "治疗祷言", "cost_tp": 32.0,
             "cost_tension": 80.0, "target": "party", "affordable": tp >= 32.0},
        ],
    }
    items = [
        {"slot": 0, "id": 1, "name": "黑暗糖果", "usable": True, "target": "party"},
        {"slot": 1, "id": 6, "name": "复活薄荷", "usable": True, "target": "all_party"},
        {"slot": 2, "id": 3, "name": "手册", "usable": False, "target": "self"},
    ]
    return {"actor": actor, "tp_pct": tp, "party": party, "enemies": enemies,
            "spells": spells, "items": items, "source": "game_tables"}


def run(opts, orders):
    return bd.validate_plan(orders, {"options": opts})


def main():
    # --- valid plans ---
    res, err = run(king_options(), [
        {"actor": "kris", "command": "fight", "target": "King"},
        {"actor": "susie", "command": "defend"},
    ])
    check("fight+defend valid", not err and [a["actor"] for a in res] == ["kris", "susie"], str(err))
    check("fight: ct = enemy slot", res and res[0]["ca"] == 1 and res[0]["ct"] == 0, str(res[:1]))
    check("defend: heal=40", res and res[1]["heal"] == 40 and res[1]["ca"] == 10, str(res[1:2]))

    res, err = run(king_options(), [
        {"actor": "kris", "command": "act", "target": "King", "action": "交谈"},
        {"actor": "susie", "command": "fight", "target": "King"},
        {"actor": "ralsei", "command": "defend"},
    ])
    check("act(交谈)+fight+defend valid", not err and len(res) == 3, str(err))
    check("act resolved to enemy/slot", res and res[0]["kind"] == "act" and res[0]["act_enemy"] == 0
          and res[0]["act_slot"] == 1, str(res[:1]))

    # --- invalid ACT names must name the CURRENT options (user request) ---
    res, err = run(king_options(), [
        {"actor": "kris", "command": "act", "target": "King", "action": "鞠躬"},
        {"actor": "susie", "command": "defend"},
    ])
    msg = "；".join(err)
    check("wrong ACT rejected", not res and bool(err), str(err))
    check("wrong ACT says 无该行动 + names", "无该行动「鞠躬」" in msg and "查看" in msg and "交谈" in msg
          and "朱红碎击" in msg and "King" in msg, msg)
    check("wrong ACT rejects WHOLE list (no partial)", "susie" not in [a.get("actor") for a in res], msg)

    res, err = run(king_options(tp=10.0), [
        {"actor": "kris", "command": "act", "target": "King", "action": "朱红碎击"},
    ])
    msg = "；".join(err)
    check("unavailable ACT rejected with why + available list",
          "无该行动「朱红碎击」" in msg and "TP 不足" in msg and "查看" in msg, msg)

    res, err = run(king_options(), [{"actor": "kris", "command": "act", "target": "King"}])
    check("ACT without action lists current acts", "缺少具体行动" in "；".join(err) and "交谈" in "；".join(err),
          "；".join(err))

    # --- invalid spell / item names expose the live lists ---
    res, err = run(king_options(tp=60.0), [
        {"actor": "ralsei", "command": "magic", "action": "火焰球", "target": "King"},
    ])
    msg = "；".join(err)
    check("unknown spell names current spells", "无该行动「火焰球」" in msg and "安抚" in msg
          and "治疗祷言" in msg, msg)

    res, err = run(king_options(), [{"actor": "kris", "command": "item", "action": "松皇冠"}])
    msg = "；".join(err)
    check("unknown item names current items", "无该物品「松皇冠」" in msg and "黑暗糖果" in msg
          and "复活薄荷" in msg, msg)

    res, err = run(king_options(), [{"actor": "kris", "command": "item", "action": "手册"}])
    check("unusable item rejected", not res and "不能使用" in "；".join(err), "；".join(err))

    res, err = run(king_options(), [{"actor": "kris", "command": "item", "action": "黑暗糖果", "target": "kris"}])
    check("valid item: ca=4 fa=3 cs=id+200 ct=party slot, item_id set",
          not err and res and res[0]["ca"] == 4 and res[0]["fa"] == 3 and res[0]["cs"] == 201
          and res[0]["ct"] == 0 and res[0]["item_id"] == 1, str(res) + str(err))

    # --- total TP of the WHOLE decision ---
    res, err = run(king_options(tp=70.0, actor="susie"), [
        {"actor": "susie", "command": "magic", "action": "粗暴碎击", "target": "King"},
        {"actor": "ralsei", "command": "magic", "action": "治疗祷言", "target": "kris"},
    ])
    msg = "；".join(err)
    check("total TP 50+32 > 70 rejected", not res and "TP 不足" in msg and "82" in msg and "粗暴碎击" in msg
          and "治疗祷言" in msg, msg)

    res, err = run(king_options(tp=66.0, actor="susie"), [
        {"actor": "susie", "command": "magic", "action": "粗暴碎击", "target": "King"},
        {"actor": "ralsei", "command": "magic", "action": "安抚", "target": "King"},
    ])
    check("total TP 66 == 66 valid", not err and len(res) == 2, str(err))
    check("spell cs = id / tp = -tension", res and res[0]["cs"] == 4 and res[0]["tp"] == -125
          and res[1]["cs"] == 3 and res[1]["tp"] == -40, str(res))

    res, err = run(king_options(tp=30.0), [
        {"actor": "kris", "command": "act", "target": "King", "action": "交谈"},
        {"actor": "susie", "command": "magic", "action": "粗暴碎击", "target": "King"},
    ])
    check("susie 粗暴碎击 unaffordable at 30% rejected", not res and "TP 不足" in "；".join(err), "；".join(err))

    res, err = run(king_options(tp=50.0, actor="susie"), [
        {"actor": "susie", "command": "magic", "action": "粗暴碎击", "target": "King"},
    ])
    check("susie 粗暴碎击 at 50% valid", not err, str(err))

    # --- heal target is the PARTY SLOT (0=kris,1=susie,2=ralsei), not a char id ---
    res, err = run(king_options(tp=80.0), [
        {"actor": "kris", "command": "defend"},
        {"actor": "susie", "command": "defend"},
        {"actor": "ralsei", "command": "magic", "action": "治疗祷言", "target": "kris"},
    ])
    check("heal kris -> ct=0 (party slot)", not err and res and res[2]["ct"] == 0 and res[2]["cs"] == 2,
          str(res) + str(err))
    res, err = run(king_options(tp=80.0), [
        {"actor": "ralsei", "command": "magic", "action": "治疗祷言", "target": "ralsei"},
    ]) if False else (None, None)
    res, err = run(king_options(tp=80.0), [
        {"actor": "kris", "command": "defend"},
        {"actor": "susie", "command": "defend"},
        {"actor": "ralsei", "command": "magic", "action": "治疗祷言", "target": "susie"},
    ])
    check("heal susie -> ct=1", not err and res and res[2]["ct"] == 1, str(res) + str(err))
    # self-heal + revive a downed member are legal in the game (scr_heal handles belowzero)
    res, err = run(king_options(tp=80.0, susie_alive=False), [
        {"actor": "kris", "command": "defend"},
        {"actor": "ralsei", "command": "magic", "action": "治疗祷言", "target": "susie"},
    ])
    check("heal may target a downed member (revive)", not err and res and res[1]["ct"] == 1,
          str(err))
    res, err = run(king_options(tp=80.0), [
        {"actor": "kris", "command": "defend"},
        {"actor": "susie", "command": "defend"},
        {"actor": "ralsei", "command": "magic", "action": "治疗祷言", "target": "ralsei"},
    ])
    check("self heal -> ct=2", not err and res and res[2]["ct"] == 2, str(res) + str(err))

    # --- command availability per actor (derived from the live commands list) ---
    res, err = run(king_options(), [{"actor": "kris", "command": "magic", "action": "治疗祷言", "target": "kris"}])
    msg = "；".join(err)
    check("kris has no MAGIC (slot 2 = ACT)", not res and "没有 MAGIC" in msg and "act" in msg
          and "不在" not in msg, msg)
    res, err = run(king_options(actor="susie"), [{"actor": "susie", "command": "defend"},
                                                 {"actor": "kris", "command": "fight"}])
    check("past actor rejected", not res and "已经行动过" in "；".join(err), "；".join(err))
    res, err = run(king_options(), [{"actor": "kris", "command": "dance"}])
    msg = "；".join(err)
    check("unknown command = 无该行动 + live commands", "无该行动「dance」" in msg and "fight" in msg
          and "act" in msg, msg)

    # --- turn sequence: cannot skip a living member's menu ---
    res, err = run(king_options(), [{"actor": "ralsei", "command": "defend"}])
    check("skip kris rejected", not res and "缺少 kris 的指令" in "；".join(err), "；".join(err))
    res, err = run(king_options(), [
        {"actor": "kris", "command": "fight"},
        {"actor": "ralsei", "command": "defend"},
    ])
    check("skip susie rejected", not res and "缺少 susie" in "；".join(err), "；".join(err))
    res, err = run(king_options(susie_alive=False), [
        {"actor": "kris", "command": "fight"},
        {"actor": "ralsei", "command": "defend"},
    ])
    check("dead susie is skipped naturally", not err, str(err))
    # partial plan: only the current actor is fine
    res, err = run(king_options(), [{"actor": "kris", "command": "defend"}])
    check("partial plan (only current actor) valid", not err and len(res) == 1, str(err))

    # --- ACT that consumes another member (actactor 2/3/4) ---
    susie_act = {"slot": 3, "name": "让苏西威胁", "cost_tp": 0.0, "cost_tension": 0.0,
                 "actor": "susie", "actor_id": 2, "available": True, "why": ""}
    res, err = run(king_options(extra_acts=[susie_act]), [
        {"actor": "kris", "command": "act", "target": "King", "action": "让苏西威胁"},
        {"actor": "ralsei", "command": "defend"},
    ])
    check("ACT performed by Susie skips her menu (ralsei still ordered)", not err and len(res) == 2
          and res[0]["kind"] == "act", str(err))
    res, err = run(king_options(extra_acts=[susie_act]), [
        {"actor": "kris", "command": "act", "target": "King", "action": "让苏西威胁"},
        {"actor": "susie", "command": "fight"},
    ])
    msg = "；".join(err)
    check("ACT performed by Susie + susie order rejected", not res and "已被" in msg and "占用" in msg, msg)
    res, err = run(king_options(susie_alive=False, extra_acts=[susie_act]), [
        {"actor": "kris", "command": "act", "target": "King", "action": "让苏西威胁"},
    ])
    msg = "；".join(err)
    check("ACT needing downed Susie unavailable", not res and "无该行动「让苏西威胁」" in msg and "倒下" in msg, msg)

    # --- spare requires per-enemy spareable (source mercymod >= mercymax) ---
    res, err = run(king_options(), [{"actor": "kris", "command": "mercy", "target": "King"}])
    msg = "；".join(err)
    check("mercy not spareable rejected with mercy values", not res and "还不可饶恕" in msg and "20/100" in msg, msg)
    res, err = run(king_options(spareable=True), [{"actor": "kris", "command": "mercy", "target": "King"}])
    check("mercy valid when spareable", not err and res and res[0]["cs"] == 100 and res[0]["fa"] == 10, str(err))

    # --- enemies / targets ---
    res, err = run(king_options(), [{"actor": "kris", "command": "fight", "target": "Rudinn"}])
    check("unknown enemy target names current enemies", not res and "无此目标「Rudinn」" in "；".join(err)
          and "King" in "；".join(err), "；".join(err))
    res, err = run(king_options(), [{"actor": "kris", "command": "defend"},
                                    {"actor": "susie", "command": "defend"},
                                    {"actor": "ralsei", "command": "magic", "action": "治疗祷言", "target": "Rudinn"}])
    check("heal target must be a party member", not res and "无此目标「Rudinn」" in "；".join(err), "；".join(err))

    # --- empty / missing options fallback ---
    res, err = bd.validate_plan([{"actor": "kris", "command": "defend"}], {
        "actor": "kris", "tp_pct": 10.0, "party": {"kris": {"alive": True}, "susie": {"alive": True}, "ralsei": {"alive": True}},
        "enemies": [{"slot": 0, "name": "King", "hp": 100, "maxhp": 100}]})
    check("legacy fallback (no options) can still defend", not err, str(err))
    res, err = bd.validate_plan([], {})
    check("empty orders rejected", not res and "没有 battle 指令" in "；".join(err), "；".join(err))

    # --- write_command format: 11 fields ---
    import tempfile
    tmp = tempfile.mkdtemp()
    old_path = bd.CMD_PATH
    bd.CMD_PATH = os.path.join(tmp, "battle_cmd.txt")
    try:
        bd.write_command({"actor": "kris", "ca": 9, "fa": 6, "cs": 0, "ct": 0, "tp": 0, "heal": 0,
                          "act_enemy": 0, "act_slot": 1, "item_id": 0}, 7)
        line = open(bd.CMD_PATH, encoding="utf-8").read().strip()
        check("write_command ACT line 11 fields", line == "7|1|9|6|0|0|0|0|0|1|0", line)
        bd.write_command({"actor": "ralsei", "ca": 4, "fa": 3, "cs": 201, "ct": 2, "tp": 0, "heal": 0,
                          "act_enemy": -1, "act_slot": 0, "item_id": 1}, 8)
        line = open(bd.CMD_PATH, encoding="utf-8").read().strip()
        check("write_command ITEM line 11 fields", line == "8|3|4|3|201|2|0|0|-1|0|1", line)
    finally:
        bd.CMD_PATH = old_path

    # --- build_battle_options from a synthetic bridge battle row ---
    bs = {
        "char": 1, "tension": 100.0,
        "party": [{"char": 1, "hp": 42.0, "maxhp": 90.0}, {"char": 2, "hp": 0.0, "maxhp": 110.0},
                  {"char": 3, "hp": 20.0, "maxhp": 70.0}],
        "enem": [{"slot": 0, "hp": 2373.0, "maxhp": 2800.0, "atk": 8.0, "mercymod": 0.0, "mercymax": 100.0,
                  "status": 0, "name": "King"}],
        "acts": [{"enemy": 0, "slot": 0, "cost_tension": 0.0, "actor": 1, "name": "查看"},
                 {"enemy": 0, "slot": 1, "cost_tension": 0.0, "actor": 1, "name": "交谈"},
                 {"enemy": 0, "slot": 2, "cost_tension": 150.0, "actor": 1, "name": "朱红碎击"}],
        "spells": [{"char_id": 1, "slot": 0, "spell_id": 7, "cost_tension": 0.0, "target": 0, "usable": 0,
                    "nameb": "?", "name": "?"},
                   {"char_id": 2, "slot": 0, "spell_id": 4, "cost_tension": 125.0, "target": 2, "usable": 0,
                    "nameb": "粗暴碎击", "name": "粗暴碎击"},
                   {"char_id": 3, "slot": 0, "spell_id": 3, "cost_tension": 40.0, "target": 2, "usable": 0,
                    "nameb": "安抚", "name": "安抚"},
                   {"char_id": 3, "slot": 1, "spell_id": 2, "cost_tension": 80.0, "target": 1, "usable": 1,
                    "nameb": "治疗祷言", "name": "治疗祷言"}],
        "items": [{"slot": 0, "item_id": 1, "name": "黑暗糖果", "target": 1, "usable": True}],
    }
    opts = battle.build_battle_options(bs)
    check("options: actor", opts["actor"] == "kris", str(opts.get("actor")))
    check("options: tp = tension/2.5", opts["tp_pct"] == 40.0, str(opts.get("tp_pct")))
    check("options: party alive/slots/dead", [p["name"] for p in opts["party"]] == ["kris", "susie", "ralsei"]
          and opts["party"][1]["alive"] is False and opts["party"][2]["slot"] == 2, str(opts["party"]))
    check("options: kris commands include act not magic", "act" in opts["party"][0]["commands"]
          and "magic" not in opts["party"][0]["commands"], str(opts["party"][0]["commands"]))
    check("options: susie magic / no act", "magic" in opts["party"][1]["commands"]
          and "act" not in opts["party"][1]["commands"], str(opts["party"][1]["commands"]))
    check("options: enemy acts cost/available", [a["name"] for a in opts["enemies"][0]["acts"]] ==
          ["查看", "交谈", "朱红碎击"] and opts["enemies"][0]["acts"][2]["available"] is False
          and opts["enemies"][0]["acts"][2]["cost_tp"] == 60.0, str(opts["enemies"][0]["acts"]))
    check("options: kris spells hidden; ralsei heal target party", opts["spells"]["kris"] == []
          and [s["name"] for s in opts["spells"]["ralsei"]] == ["安抚", "治疗祷言"]
          and opts["spells"]["ralsei"][1]["target"] == "party", str(opts["spells"]))
    check("options: heal affordable at 40%", opts["spells"]["ralsei"][1]["affordable"] is True, "")
    check("options: items", opts["items"][0]["name"] == "黑暗糖果" and opts["items"][0]["target"] == "party"
          and opts["items"][0]["usable"] is True, str(opts["items"]))
    # the exported options must validate through the same path
    res, err = bd.validate_plan([{"actor": "kris", "command": "act", "target": "King", "action": "交谈"},
                                 {"actor": "ralsei", "command": "magic", "action": "治疗祷言", "target": "kris"}],
                                {"options": opts})
    check("options -> validator: act + heal (susie dead skipped)", not err and len(res) == 2
          and res[1]["ct"] == 0, str(err))
    res, err = bd.validate_plan([{"actor": "kris", "command": "act", "target": "King", "action": "鞠躬"}],
                                {"options": opts})
    check("options -> validator: wrong ACT names live acts", "无该行动「鞠躬」" in "；".join(err)
          and "朱红碎击" in "；".join(err), "；".join(err))

    # full bridge state form (battle= sub-dict + tables at top level) + duplicate ACT labels
    full = {"battle": {k: bs[k] for k in ("char", "tension", "party")},
            "enem": bs["enem"], "acts": bs["acts"][:2] + [
                {"enemy": 0, "slot": 2, "cost_tension": 0.0, "actor": 2, "name": "交谈"},
                {"enemy": 0, "slot": 3, "cost_tension": 0.0, "actor": 3, "name": "交谈"}],
            "spells": bs["spells"], "items": bs["items"]}
    o2 = battle.build_battle_options(full)
    labs = [a["label"] for a in o2["enemies"][0]["acts"]]
    check("full-state options + duplicate ACT labels", labs == ["查看", "交谈(kris)", "交谈(susie)", "交谈(ralsei)"], str(labs))
    r2, e2 = bd.validate_plan([{"actor": "kris", "command": "act", "target": "King", "action": "交谈(ralsei)"}], {"options": o2})
    check("label action matches the Ralsei talk act", not e2 and r2 and r2[0]["act_slot"] == 3
          and r2[0]["consumes"] == ["kris", "ralsei"], str(r2) + str(e2))
    r2, e2 = bd.validate_plan([{"actor": "kris", "command": "act", "target": "King", "action": "交谈(susie)"}],
                              {"options": o2})
    check("act performed by downed Susie unavailable", not r2 and "无该行动「交谈(susie)」" in "；".join(e2)
          and "倒下" in "；".join(e2), "；".join(e2))

    # --- phase / submenu guard: direct commands apply ONLY at the command menu ---
    _def = [{"actor": "kris", "command": "defend"}]
    res, err = bd.validate_plan(_def, {"options": king_options(), "phase": "battle_busy",
                                       "in_battle": True, "myfight": 0, "bmenuno": 1})
    check("submenu (bmenuno=1) plan rejected with reason",
          not res and "现在不是指令菜单" in "；".join(err) and "bmenuno=1" in "；".join(err), "；".join(err))
    res, err = bd.validate_plan(_def, {"options": king_options(), "phase": "battle_dialogue",
                                       "in_battle": True, "myfight": 4, "bmenuno": 0})
    check("battle_dialogue plan rejected", not res and "battle_dialogue" in "；".join(err), "；".join(err))
    res, err = bd.validate_plan(_def, {"options": king_options(), "phase": "none", "in_battle": False})
    check("not-in-battle plan rejected", not res and "不在战斗中" in "；".join(err), "；".join(err))
    res, err = bd.validate_plan(_def, {"options": king_options(), "phase": "battle_menu",
                                       "in_battle": True, "myfight": 0, "bmenuno": 0})
    check("command menu plan accepted", not err, str(err))

    print("checks:", CHECKS, "failures:", len(FAILS))
    if FAILS:
        print("FAILED:", FAILS)
        return 1
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
