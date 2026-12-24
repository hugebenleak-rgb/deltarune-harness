"""Reader for the in-game harness bridge.

The chapter-1 data.win carries a tiny injected GML block (appended to
gml_Object_obj_time_Step_1, see tools/gml_patch/) that writes
game_harness/runtime/room_state.txt eight times a second:

    room=room_field_start
    plot=33
    size=640,1000
    facing=0
    player=300,380
    grid=20,640,1000
    ....####....          <- 20 px walkability grid ('#' = blocked for the player's collision)
    obj=obj_savepoint,300,580,300,600,339,619
    ...
    end

Everything here is optional: when the file is missing or stale the harness falls
back to pure screen perception.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional

DEFAULT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime", "room_state.txt")


def read_state(path: str = DEFAULT_PATH, max_age_s: float = 2.0) -> Optional[Dict[str, object]]:
    # The game rewrites the file ~4x/s; a read can land mid-write, so retry a couple of times.
    for attempt in range(3):
        st = _read_once(path, max_age_s)
        if st is not None:
            return st
        if attempt < 2:
            time.sleep(0.02)
    return None


def _read_once(path: str, max_age_s: float) -> Optional[Dict[str, object]]:
    try:
        if not os.path.exists(path):
            return None
        age = time.time() - os.path.getmtime(path)
        if age > max_age_s:
            return None
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except Exception:
        return None
    st: Dict[str, object] = {"age_s": round(age, 2), "room": "", "plot": None, "size": (0, 0), "facing": None,
                             "player": None, "grid_cell": 0, "grid": [], "objects": [],
                             "markers": [], "flags": {},
                             "mhp": [], "mmax": [], "mat": [], "boss": None, "dlg": "", "death": None,
                             "battle": None,
                             # v20 game state machine (dialogue/menu/cutscene detection without CV)
                             "interact": None, "menuno": None, "txt": 0,
                             # v15 live battle options (game tables, refreshed every 8 frames)
                             "enem": [], "acts": [], "spells": [], "items": [], "bossid": None}
    grid_mode = False
    seen = set()
    for line in lines:
        if grid_mode:
            # the grid rows are followed by sections that do NOT always include obj= lines
            # (e.g. PLACE_FAILURE has no interactables): stop at every known section key
            if line.startswith(("obj=", "marker=", "flags=", "interact=", "end", "mhp=", "mmax=", "mat=", "boss=", "dlg=", "death=",
                                "battle=", "save=", "player=", "facing=", "plot=", "size=", "room=",
                                "enem=", "act=", "spell=", "item=", "bossid=")):
                grid_mode = False
            else:
                st["grid"].append(line)  # type: ignore[union-attr]
                continue
        try:
            if line.startswith("room="):
                st["room"] = line[5:].strip()
            elif line.startswith("plot="):
                st["plot"] = int(float(line[5:] or 0))
            elif line.startswith("size="):
                a = line[5:].split(","); st["size"] = (int(float(a[0])), int(float(a[1])))
            elif line.startswith("facing="):
                st["facing"] = int(float(line[7:] or 0))
            elif line.startswith("player="):
                a = line[7:].split(","); st["player"] = (float(a[0]), float(a[1]))
            elif line.startswith("grid="):
                a = line[5:].split(","); st["grid_cell"] = int(float(a[0])); grid_mode = True
            elif line.startswith("dlg="):
                st["dlg"] = line[4:].strip()
            elif line.startswith("death="):
                # source state of the game-over screen: DEVICE_FAILURE.EVENT, global.choice,
                # DEVICE_CHOICE.CURX (-1 middle / 0 yes-retry / 1 no-giveup), prompt instance exists
                a = line[6:].split(",")
                if len(a) >= 4:
                    st["death"] = {"event": int(float(a[0])), "choice": int(float(a[1])),
                                   "curx": int(float(a[2])), "prompt": int(float(a[3])) != 0}
            elif line.startswith("mhp="):
                st["mhp"] = [float(v) for v in line[4:].split(";") if v.strip() != ""]
            elif line.startswith("mmax="):
                st["mmax"] = [float(v) for v in line[5:].split(";") if v.strip() != ""]
            elif line.startswith("mat="):
                st["mat"] = [float(v) for v in line[4:].split(";") if v.strip() != ""]
            elif line.startswith("boss="):
                a = line[5:].split(",")
                if len(a) >= 6:
                    st["boss"] = {"idx": int(float(a[0])), "crown": float(a[1]), "milk": int(float(a[2])),
                                  "bow": int(float(a[3])), "attacked": int(float(a[4])), "secondtime": int(float(a[5]))}
            elif line.startswith("battle="):
                # v10 (harness10): battle state straight from the game's globals:
                # myfight,mnfight,charturn,char_id,bmenuno,c0..c4,tension, <char:hp:max> x3
                a = line[7:].split(",")
                if len(a) >= 11:
                    b = {"myfight": int(float(a[0])), "mnfight": int(float(a[1])),
                         "charturn": int(float(a[2])), "char": int(float(a[3])),
                         "bmenuno": int(float(a[4])),
                         "coord": [int(float(v)) for v in a[5:10]],
                         "tension": float(a[10]), "party": []}
                    for item in a[11:14]:
                        q = item.split(":")
                        if len(q) == 3:
                            b["party"].append({"char": int(float(q[0])), "hp": float(q[1]), "maxhp": float(q[2])})
                    st["battle"] = b
            elif line.startswith("enem="):
                # v15: enemy slot from the game's own monster tables (name is last: may
                # contain commas; fields 0..6 are numeric)
                a = line[5:].split(",", 7)
                if len(a) >= 8:
                    st["enem"].append({  # type: ignore[union-attr]
                        "slot": int(float(a[0])), "hp": float(a[1]), "maxhp": float(a[2]),
                        "atk": float(a[3]), "mercymod": float(a[4]), "mercymax": float(a[5]),
                        "status": int(float(a[6])), "name": a[7].strip()})
            elif line.startswith("act="):
                a = line[4:].split(",", 4)
                if len(a) >= 5:
                    st["acts"].append({  # type: ignore[union-attr]
                        "enemy": int(float(a[0])), "slot": int(float(a[1])),
                        "cost_tension": float(a[2]), "actor": int(float(a[3])), "name": a[4].strip()})
            elif line.startswith("spell="):
                a = line[6:].split(",", 7)
                if len(a) >= 8:
                    st["spells"].append({  # type: ignore[union-attr]
                        "char_id": int(float(a[0])), "slot": int(float(a[1])),
                        "spell_id": int(float(a[2])), "cost_tension": float(a[3]),
                        "target": int(float(a[4])), "usable": int(float(a[5])),
                        "nameb": a[6].strip(), "name": a[7].strip()})
            elif line.startswith("item="):
                a = line[5:].split(",", 4)
                if len(a) >= 5:
                    st["items"].append({  # type: ignore[union-attr]
                        "slot": int(float(a[0])), "item_id": int(float(a[1])), "name": a[2].strip(),
                        "target": int(float(a[3])), "usable": int(float(a[4])) != 0})
            elif line.startswith("bossid="):
                a = line[7:].split(",")
                if len(a) >= 2:
                    slots = []
                    for part in a[:-1]:
                        if ":" in part:
                            k, v = part.split(":", 1)
                            slots.append({"slot": int(float(k)), "type": int(float(v))})
                    st["bossid"] = {"slots": slots, "encounter": int(float(a[-1]))}
            elif line.startswith("obj="):
                a = line[4:].split(",")
                if len(a) >= 7:
                    key = (a[0], a[1], a[2])
                    if key in seen:
                        continue
                    seen.add(key)
                    st["objects"].append({"object": a[0], "x": float(a[1]), "y": float(a[2]),
                                          "bbox": [float(v) for v in a[3:7]]})
            elif line.startswith("marker="):
                # v8: obj_marker (scr_dark_marker) — the forest maze's Lancer/Susie hint figures
                a = line[7:].split(",")
                if len(a) >= 3:
                    st["markers"].append({"x": float(a[0]), "y": float(a[1]), "sprite": a[2]})
            elif line.startswith("flags="):
                vals = [int(float(v)) for v in line[6:].split(",") if v.strip() != ""]
                st["flags"] = {291 + i: v for i, v in enumerate(vals)}
            elif line.startswith("interact="):
                # v20: global.interact, global.menuno, obj_writer instance count
                a = line[9:].split(",")
                if len(a) >= 3:
                    st["interact"] = int(float(a[0]))
                    st["menuno"] = int(float(a[1]))
                    st["txt"] = int(float(a[2]))
        except Exception:
            continue
    if not st["room"] or not st["grid"]:
        return None
    return st


def find_object(state: Optional[Dict[str, object]], want: str) -> Optional[Dict[str, object]]:
    """Resolve a target by object name or keyword (door / save / npc / sign).

    Rooms often hold SEVERAL objects with the same name (e.g. room_forest_area5 has
    three obj_readable_room1 signboards).  "name@x,y" (as given in room_summary's
    objects[*].target) picks the match closest to that world point; a plain name keeps
    returning the first match (old behaviour)."""
    if not state:
        return None
    objs: List[Dict[str, object]] = state.get("objects", [])  # type: ignore[assignment]
    want_l = (want or "").strip().lower()
    if not want_l:
        return None
    coord: Optional[Tuple[float, float]] = None
    if "@" in want_l:
        base, _sep, tail = want_l.partition("@")
        try:
            xs, ys = tail.split(",")
            coord = (float(xs), float(ys))
            want_l = base.strip()
        except Exception:
            coord = None
    alias = {"save": ["savepoint"], "exit": ["door"], "door": ["door"], "npc": ["interactable", "npc"], "sign": ["interactable", "readable", "sign"]}
    keys = alias.get(want_l, [want_l])

    def _center(o):
        bb = o.get("bbox") or [0, 0, 0, 0]
        return ((float(bb[0]) + float(bb[2])) / 2.0, (float(bb[1]) + float(bb[3])) / 2.0)

    matches = [o for o in objs if str(o["object"]).lower() == want_l]
    if not matches:
        matches = [o for o in objs if any(k in str(o["object"]).lower() for k in keys)]
    if not matches:
        return None
    if coord is not None and len(matches) > 1:
        return min(matches, key=lambda o: (_center(o)[0] - coord[0]) ** 2 + (_center(o)[1] - coord[1]) ** 2)
    return matches[0]


# Object name -> (kind, one-line interaction hint) for the model.  The old room summary
# only sent {object, x, y}: a text-only model had no idea that obj_readable_room1 is a
# signboard (and in room_forest_area5 READING the top sign at (874,180) is what removes
# the temp-block trees that seal the corridor to obj_doorA).  It kept walking into the
# wall for 20 minutes instead.
_OBJ_KINDS = (
    ("door", "door", "门/出口：走到门口会切到相邻房间（go_to target=door 或物体名）"),
    ("savepoint", "savepoint", "存档点：走到跟前按 enter 存档并回满血"),
    ("readable", "sign", "告示牌：走到跟前按 enter 阅读（常给线索，有些会触发机关/开路）"),
    ("sign", "sign", "告示牌：走到跟前按 enter 阅读"),
    ("npc", "npc", "NPC：走到跟前按 enter 对话"),
    ("suitspuzz_button", "button", "花色谜题按钮：面向它按 enter 按下"),
    ("button", "button", "按钮：面向它按 enter 按下"),
    ("offswitch", "switch", "开关：走过去按 enter"),
    ("tempblock", "obstacle", "临时障碍（可能被剧情/机关清掉）"),
    ("treasure", "treasure", "宝箱：走过去按 enter 打开"),
)

_KIND_MAP_CHAR = {"door": "D", "sign": "S", "npc": "N", "savepoint": "V", "button": "B", "switch": "X", "treasure": "T"}


def object_kind(name: str):
    n = str(name or "").lower()
    for key, kind, act in _OBJ_KINDS:
        if key in n:
            return kind, act
    return "interactable", "可交互物体：靠近后按 enter"


def _feet_reach(state: Dict[str, object]):
    """(WalkMap, reach_bool, feet_cell) using the same feet-dilated map as go_to."""
    try:
        from .navigate import WalkMap, CELL, _FEET_CX, _FEET_CY
        size = state.get("size") or (0, 0)
        w = WalkMap(w=max(420, int(size[0] / CELL) + 8), h=max(300, int(size[1] / CELL) + 8))
        w.load_bridge(state)
        blocked = w._dilate(w.grid != 1, 5, 4)
        pw = state.get("player")
        if not pw:
            return None
        sc = w.world_to_cell(float(pw[0]) + _FEET_CX, float(pw[1]) + _FEET_CY)
        sc = w.nearest_free(blocked, sc[0], sc[1], radius=12)
        if sc is None:
            return None
        return w, w.reachable(~blocked, sc), sc
    except Exception:
        return None


def _object_reachable(reach, w, bbox, margin_px: float = 28.0):
    """True when some reachable feet cell is within margin_px of the object's bbox.

    (Using the bbox, not the centre: a 40x80 door on a wall is reachable when its front
    is, while an object behind a wall has no reachable cell nearby.)"""
    if reach is None or w is None:
        return None
    try:
        from .navigate import CELL
        x0, y0, x1, y1 = [float(v) for v in (bbox or [0, 0, 0, 0])]
        gx0 = int(round((x0 - margin_px) / float(CELL))) + w.origin
        gx1 = int(round((x1 + margin_px) / float(CELL))) + w.origin
        gy0 = int(round((y0 - margin_px) / float(CELL))) + w.origin
        gy1 = int(round((y1 + margin_px) / float(CELL))) + w.origin
        sub = reach[max(0, gy0):max(0, gy1) + 1, max(0, gx0):max(0, gx1) + 1]
        return bool(sub.any())
    except Exception:
        return None


def _local_minimap(state: Dict[str, object], reach, w, compact, half_c: int = 14, half_r: int = 7):
    """Small ASCII map around the feet cell: P=you .=reachable floor o=floor cut off
    #=wall/obstacle, and object kind letters (D door, S sign, N npc, V savepoint, ...)."""
    try:
        from .navigate import CELL, _FEET_CX, _FEET_CY
        grid = state.get("grid") or []
        cell_px = int(state.get("grid_cell") or 20)
        pw = state.get("player")
        if not grid or not pw:
            return None
        H, W = len(grid), len(grid[0])
        fx = int((float(pw[0]) + _FEET_CX) // cell_px)
        fy = int((float(pw[1]) + _FEET_CY) // cell_px)
        c0, c1 = max(0, fx - half_c), min(W, fx + half_c + 1)
        r0, r1 = max(0, fy - half_r), min(H, fy + half_r + 1)
        marks = {}
        for o in compact:
            kind, _act = object_kind(str(o.get("object")))
            ch = _KIND_MAP_CHAR.get(kind, "?")
            marks[(int(o["x"]) // cell_px, int(o["y"]) // cell_px)] = ch
        rows = []
        for r in range(r0, r1):
            line = []
            for c in range(c0, c1):
                if c == fx and r == fy:
                    ch = "P"
                elif (c, r) in marks:
                    ch = marks[(c, r)]
                elif str(grid[r][c]) != ".":
                    ch = "#"
                else:
                    ok = None
                    if reach is not None and w is not None:
                        gx = int(round((c * cell_px + cell_px * 0.5) / float(CELL))) + w.origin
                        gy = int(round((r * cell_px + cell_px * 0.5) / float(CELL))) + w.origin
                        if 0 <= gy < reach.shape[0] and 0 <= gx < reach.shape[1]:
                            ok = bool(reach[gy, gx])
                    ch = "." if ok else ("o" if ok is False else "?")
                line.append(ch)
            rows.append("".join(line))
        return {
            "cell_px": cell_px,
            "x0": c0 * cell_px,
            "y0": r0 * cell_px,
            "legend": "P=你  .=你能走到的地板  o=地板但被墙隔开走不到  #=墙/障碍  D门 S告示牌 N NPC V存档点 B按钮 X开关 T宝箱 ?其他物体",
            "rows": rows,
        }
    except Exception:
        return None


def refine_hint(cv_hint, state: Optional[Dict[str, object]], in_battle: bool = False,
                battle_phase: Optional[str] = None) -> str:
    """Dialogue / menu / cutscene state from the GAME (global.interact), not from CV.

    The screenshot heuristic 'dialogue_box' is fooled by black & white scenes (the preroof
    bridge, card castle...): 2026-12-24 19:26 the preroof white lines read as dialogue_box,
    the model called `dialogue` over and over and hold-C pressed the pause-menu button in
    the overworld -> the item menu opened while the model believed King was still talking.
    global.interact: 0 free, 1 talking/dialogue, 2 encounter, 3 cutscene/scripted event,
    5 pause menu, 6 item-use animation.  Battle textboxes stay battle-phase driven.
    """
    h = str(cv_hint or "")
    if in_battle:
        return "dialogue_box" if str(battle_phase) == "battle_dialogue" else h
    if not state:
        return h
    it = state.get("interact")
    if it is None:
        return h
    it = int(it)
    txt = int(state.get("txt") or 0)
    if it == 5:
        return "menu_open"
    # 2026-12-24 20:1x: the post-battle cutscene keeps global.interact == 2 (encounter)
    # while a real textbox is on screen (obj_writer exists -> txt>0; CV also says
    # dialogue_box).  Only interacter==1 was accepted before -> hint forced to 'active'
    # and the dialogue action returned no_box during the whole ending dialogue
    # ("* 光之民... 我..." was visible).  A live obj_writer (txt>0) is a textbox, period.
    if it == 1 or txt > 0:
        return h if h == "choice_prompt" else "dialogue_box"
    if it in (3, 6):
        return h if h == "choice_prompt" else "cutscene"
    if it in (0, 2):
        # no writer: a CV 'dialogue_box' is a false positive in black & white scenes
        return "active" if h == "dialogue_box" else h
    return h


def room_summary(state: Optional[Dict[str, object]], max_objects: int = 20, exits: Optional[List[Dict[str, object]]] = None) -> Optional[Dict[str, object]]:
    """Compact room overview for the observation (model-friendly)."""
    if not state:
        return None
    objs = list(state.get("objects", []))  # type: ignore[assignment]
    # doors and save points first (a room with many NPCs used to truncate the doors away)
    def _prio(o):
        name = str(o.get("object", "")).lower()
        if "door" in name:
            return 0
        if "save" in name:
            return 1
        return 2
    objs.sort(key=_prio)
    reached = _feet_reach(state)
    w, reach, _sc = reached if reached else (None, None, None)
    compact = []
    for o in objs[:max_objects]:
        bbox = o.get("bbox") or [0, 0, 0, 0]
        cx = round((bbox[0] + bbox[2]) / 2.0)
        cy = round((bbox[1] + bbox[3]) / 2.0)
        kind, act = object_kind(str(o["object"]))
        entry = {"object": o["object"], "target": f"{o['object']}@{cx},{cy}", "x": cx, "y": cy, "kind": kind, "act": act}
        r = _object_reachable(reach, w, bbox)
        if r is not None:
            entry["reachable"] = r
        compact.append(entry)
    out = {"source": "game_bridge", "room": state["room"], "plot": state["plot"], "size": list(state["size"]),  # type: ignore[arg-type]
           "player": [round(v) for v in state["player"]] if state.get("player") else None,  # type: ignore[union-attr]
           "objects": compact, "age_s": state["age_s"]}
    # v20: the game's own interaction state (global.interact) — exact dialogue / menu /
    # cutscene detection, no CV heuristics (black & white scenes used to fake "dialogue_box").
    it = state.get("interact")
    if it is not None:
        _label = {0: "free", 1: "dialogue", 2: "encounter", 3: "cutscene", 5: "menu", 6: "item_use"}.get(int(it), "other:%s" % it)
        _txt = int(state.get("txt") or 0)
        if _txt > 0 and int(it) != 5:
            # a live obj_writer = a textbox is on screen (post-battle cutscene keeps
            # interact == 2 while the ending dialogue is shown; 2026-12-24 20:1x)
            _label = "dialogue"
        out["state"] = {"interact": int(it), "label": _label, "menu_open": int(it) == 5,
                        "textbox": _txt > 0}
        if int(it) == 5:
            out["state"]["note"] = "暂停菜单开着（menu_open）：先 tap x（或 c）关掉再操作。"
        elif _label == "dialogue":
            out["state"]["note"] = "对话中（dialogue）：用 dialogue 动作推进。"
        elif int(it) == 3:
            out["state"]["note"] = "过场/脚本演出中（cutscene），角色不能走：等它演完；有对话框就 dialogue。"
        elif int(it) == 2:
            out["state"]["note"] = "遭遇战正在进入（encounter）。"
        elif int(it) == 6:
            out["state"]["note"] = "使用道具动画中（item_use）：等它结束。"
    blocked = [o for o in compact if o.get("reachable") is False]
    if blocked:
        out["blocked_objects"] = [f"{o['object']}@({o['x']},{o['y']})" for o in blocked]
        out["blocked_note"] = ("blocked_objects 被墙/障碍隔开，现在走不过去（go_to 会 no_path/stuck）。"
                               "别硬往墙上走：先找 kind=sign（告示牌）/npc/switch 的可达物体交互，可能会开路。")
    mks = state.get("markers") or []
    if mks:
        named = []
        for m in mks:
            spr = str(m.get("sprite") or "").lower()
            if "lancer" in spr:
                who = "Lancer"
            elif "susie" in spr:
                who = "Susie"
            else:
                continue  # other obj_marker sprites (starwalker attack etc.) are not maze hints
            named.append({"who": who, "x": round(float(m.get("x") or 0)), "y": round(float(m.get("y") or 0))})
        if named:
            out["markers"] = named
            out["markers_note"] = ("markers 是 Lancer / Susie 站的位置（森林迷宫里的提示人物）。"
                                   "迷宫正确门 = 他们【没】站的那一边：maze1 只有 Lancer（x≈160=左边，x≈400=右边），走另一边；"
                                   "maze2 有 Lancer 和 Susie 各站一边，走三边里没人站的那边（x<260=左，260..419=中，≥420=右）。")
    fl = state.get("flags") or {}
    if fl:
        out["flags"] = {str(k): v for k, v in fl.items()}
    mm = _local_minimap(state, reach, w, compact)
    if mm:
        out["minimap"] = mm
    if exits:
        out["known_exits"] = exits
    return out

# ---------------------------------------------------------------------------
# Bullet bridge (v4): runtime/bullets.txt, rewritten every game frame while a
# dodge heart exists.  Game coordinates (640x480 frame), game px & px/frame.
#
#   room=room_field_checkersboss
#   soul=x,y,bbox_left,bbox_top,bbox_right,bbox_bottom,wspeed
#   wall=bbox_left,bbox_top,bbox_right,bbox_bottom        (0..n battle solid walls)
#   bl=object_name,x,y,bbox_left,bbox_top,bbox_right,bbox_bottom,hspeed,vspeed
#   end
# ---------------------------------------------------------------------------

BULLETS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime", "bullets.txt")


def read_bullets(path: str = BULLETS_PATH, max_age_s: float = 0.4) -> Optional[Dict[str, object]]:
    """Read the per-frame bullet snapshot.  None when missing/stale/mid-write.

    The GML bridge rewrites bullets.txt (~200 lines) every game frame, so a reader can
    catch it half-written (no `end` line).  A torn read used to look exactly like
    "no dodge": the daemon raised the keys for a frame (heart stutters / gets grazed).
    Retry a few times over ~12 ms so a complete write is picked up almost always.
    """
    for attempt in range(5):
        st = _read_bullets_once(path, max_age_s)
        if st is not None:
            return st
        if attempt < 4:
            time.sleep(0.003)
    return None


def _read_bullets_once(path: str, max_age_s: float) -> Optional[Dict[str, object]]:
    try:
        if not os.path.exists(path):
            return None
        age = time.time() - os.path.getmtime(path)
        if age > max_age_s:
            return None
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except Exception:
        return None
    if not lines or not lines[-1].startswith("end"):
        return None  # half-written
    st: Dict[str, object] = {"age_s": round(age, 3), "room": "", "soul": None, "walls": [], "bullets": [],
                             "box": None}
    try:
        for line in lines:
            if line.startswith("room="):
                st["room"] = line[5:].strip()
            elif line.startswith("soul="):
                a = line[5:].split(",")
                if len(a) >= 7:
                    st["soul"] = {"x": float(a[0]), "y": float(a[1]), "bbox": [float(v) for v in a[2:6]], "speed": float(a[6])}
            elif line.startswith("wall="):
                a = line[5:].split(",")
                if len(a) >= 4:
                    st["walls"].append([float(v) for v in a[0:4]])
            elif line.startswith("box="):
                # v17: the heart's reachable bbox from the non-solid movement box
                # (King's chain attacks); used when `wall=` is empty
                a = line[4:].split(",")
                if len(a) >= 4:
                    st["box"] = [float(v) for v in a[0:4]]
            elif line.startswith("bl="):
                a = line[3:].split(",")
                if len(a) >= 9:
                    b = {"object": a[0], "x": float(a[1]), "y": float(a[2]),
                         "bbox": [float(v) for v in a[3:7]], "hs": float(a[7]), "vs": float(a[8])}
                    if len(a) >= 11:
                        # v16: actual per-frame displacement (controller-moved bullets such as
                        # King's chain pieces have hspeed=vspeed=0 but DO move)
                        b["mdx"] = float(a[9])
                        b["mdy"] = float(a[10])
                    if len(a) >= 12:
                        # v18: 1 = child of obj_collidebullet (can hurt the heart); 0 = visual
                        # only (chainpiece / wavechain / finalchain / chainking)
                        b["dmg"] = int(float(a[11])) != 0
                    st["bullets"].append(b)
    except Exception:
        return None
    if st["soul"] is None:
        return None
    return st

# ---------------------------------------------------------------------------
# Overworld bullet bridge (v5): runtime/overworld.txt, rewritten every game frame
# while obj_overworldbulletparent instances exist (dark Ponman rings, scissor
# dancers, ...).  World coordinates; game px & px/frame.
#
#   room=room_forest_area2
#   player=x,y,bbox_l,bbox_t,bbox_r,bbox_b,5battlemode
#   wb=object,x,y,bbox_l,bbox_t,bbox_r,bbox_b,active,damage
#   end
# ---------------------------------------------------------------------------

OVERWORLD_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime", "overworld.txt")


def read_overworld(path: str = OVERWORLD_PATH, max_age_s: float = 0.35) -> Optional[Dict[str, object]]:
    """Read the per-frame overworld bullet snapshot. None when missing/stale/mid-write."""
    for attempt in range(2):
        st = _read_overworld_once(path, max_age_s)
        if st is not None:
            return st
        if attempt == 0:
            time.sleep(0.004)
    return None


def _read_overworld_once(path: str, max_age_s: float) -> Optional[Dict[str, object]]:
    try:
        if not os.path.exists(path):
            return None
        age = time.time() - os.path.getmtime(path)
        if age > max_age_s:
            return None
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except Exception:
        return None
    if not lines or not lines[-1].startswith("end"):
        return None
    st: Dict[str, object] = {"age_s": round(age, 3), "room": "", "player": None, "bullets": []}
    try:
        for line in lines:
            if line.startswith("room="):
                st["room"] = line[5:].strip()
            elif line.startswith("player="):
                a = line[7:].split(",")
                if len(a) >= 7:
                    st["player"] = {"x": float(a[0]), "y": float(a[1]), "bbox": [float(v) for v in a[2:6]], "battlemode": int(float(a[6]))}
            elif line.startswith("wb="):
                a = line[3:].split(",")
                if len(a) >= 9:
                    st["bullets"].append({"object": a[0], "x": float(a[1]), "y": float(a[2]),
                                          "bbox": [float(v) for v in a[3:7]], "active": int(float(a[7])), "damage": float(a[8])})
    except Exception:
        return None
    if st["player"] is None:
        return None
    return st


# ---------------------------------------------------------------------------
# Attack-bar bridge (v15): runtime/attack.txt, rewritten every game frame while
# obj_attackpress exists (the FIGHT timing bar; global.myfight == 1).
#
#   bar=x,y,boltspeed,boltx,bolttotal,flag13,active,timermax,imagetimer
#   have=havechar0,havechar1,havechar2,char_id0,char_id1,char_id2   (party SLOT -> char id)
#   points=points0,points1,points2
#   bolt=i,party_slot,boltframe,close,alive,red        (close = boltframe[i] - boltx)
#   end
#
# close <= 0 means the bolt has reached the press spot (x + 80).  scr_boltcheck_onebutton
# accepts -5 < close < 15 and scores 100..150 by |close|; the press is read in Draw
# BEFORE boltx += 1.  With flag13 == 0 one confirm press hits the closest live bolt
# (whichever party slot it belongs to); with flag13 == 1 button1/2/3 press per slot.
# ---------------------------------------------------------------------------

ATTACK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime", "attack.txt")


def read_attack(path: str = ATTACK_PATH, max_age_s: float = 0.2) -> Optional[Dict[str, object]]:
    """Read the per-frame attack-bar snapshot.  None when missing/stale/half-written."""
    for attempt in range(2):
        st = _read_attack_once(path, max_age_s)
        if st is not None:
            return st
        if attempt == 0:
            time.sleep(0.003)
    return None


def _read_attack_once(path: str, max_age_s: float) -> Optional[Dict[str, object]]:
    try:
        if not os.path.exists(path):
            return None
        age = time.time() - os.path.getmtime(path)
        if age > max_age_s:
            return None
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except Exception:
        return None
    if not lines or not lines[-1].startswith("end"):
        return None  # half-written
    st: Dict[str, object] = {"age_s": round(age, 3), "bar": {}, "have": [], "chars": [],
                             "points": [], "bolts": []}
    try:
        for line in lines:
            if line.startswith("bar="):
                a = line[4:].split(",")
                if len(a) >= 9:
                    st["bar"] = {"x": float(a[0]), "y": float(a[1]), "speed": float(a[2]),
                                 "boltx": float(a[3]), "total": int(float(a[4])),
                                 "flag13": int(float(a[5])), "active": int(float(a[6])),
                                 "timermax": float(a[7]), "imagetimer": float(a[8])}
            elif line.startswith("have="):
                a = line[5:].split(",")
                if len(a) >= 6:
                    st["have"] = [int(float(v)) for v in a[0:3]]
                    st["chars"] = [int(float(v)) for v in a[3:6]]
            elif line.startswith("points="):
                a = line[7:].split(",")
                if len(a) >= 3:
                    st["points"] = [float(v) for v in a[0:3]]
            elif line.startswith("bolt="):
                a = line[5:].split(",")
                if len(a) >= 6:
                    st["bolts"].append({"i": int(float(a[0])), "slot": int(float(a[1])),
                                        "frame": float(a[2]), "close": float(a[3]),
                                        "alive": int(float(a[4])) != 0, "red": int(float(a[5]))})
    except Exception:
        return None
    if not st["bar"]:
        return None
    return st
