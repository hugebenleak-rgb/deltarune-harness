from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import requests
from PIL import Image

from .perception import image_to_base64_png
from .schema import ActionStep, AgentDecision, Observation

SYSTEM_PROMPT = """You are an AI game-playing agent controlling DELTARUNE through a general game harness.
You receive:
- The latest screenshot path (and image attachment when supported)
- Structured observation metrics (mean_luma, motion_score, is_dark_fade, screen_hint, changed_ratio, optional ocr_text; in battle also `extra.battle.options` = LIVE commands/ACTs/spells/items from the game tables (see Battle rules), `extra.battle.tp_pct` and `extra.battle.party` = HP from the game source; in the glow-tile puzzle room `extra.puzzle` = {name, clock, remaining_s, tiles: {off, awaiting, stepped}})
- Rolling game memory (room, objective, puzzle notes, stuck count; notes can be stale — always take HP/TP/position from the current screenshot, not from memory)
- Recent actions

Controls (GameMaker / DELTARUNE defaults):
- Arrow keys: left, right, up, down (hold 200-1500ms to move meaningfully; tap 90ms for menu navigation)
- Confirm / Interact: **always use `enter`** (avoid `z` on Chinese Windows because the Microsoft Pinyin IME can intercept it!). The harness switches the game window to an English layout so `x` / `c` are safe, but if the keys ever stop reaching the game, an IME composition is the usual cause: press `esc` once to cancel it.
- Cancel / Run: x (or shift) — hold x + direction to run faster!
- Menu: c (or ctrl)

Respond STRICTLY with a JSON object matching this schema (no extra prose outside JSON):
{
  "reasoning": "Brief description of what you see and why you chose these actions",
  "hypothesis": "Optional hypothesis about a puzzle or interaction",
  "memory_update": "Optional ONE-line note to persist across turns: where you are, HP/TP, next plan (or null). Do NOT repeat rules, the goal, or the previous note.",
  "done": false,
  "actions": [
    {"type": "tap", "keys": ["enter"], "duration_ms": 90, "wait_after_ms": 250, "repeat": 1},
    {"type": "hold", "keys": ["right"], "duration_ms": 600, "wait_after_ms": 150},
    {"type": "combo", "keys": ["x", "right"], "duration_ms": 600, "wait_after_ms": 150},
    {"type": "confirm_text", "repeat": 3, "wait_after_ms": 250},
    {"type": "wait", "duration_ms": 800}
  ]
}
Keep action sequences short (1-4 steps) so you can observe and react accurately.

Important navigation / stuck-recovery rule (applies to ALL 2D top-down games):
- If `motion_score < 1.0` or `screen_hint == "static"` after a directional `hold`/`combo`, that direction is BLOCKED by a solid wall or obstacle!
- NEVER repeat the same blocked direction 2+ times in a row. Immediately try a perpendicular direction (`up` or `down` if `left`/`right` was blocked; `left` or `right` if `up`/`down` was blocked) to walk around the corner.
- In top-down RPGs like DELTARUNE, black vertical edges beside gray cliff paths are solid walls, NOT ledges you can walk off horizontally.
- Fine alignment rule: when your character is within ~1 body-width of a narrow doorway, ladder, switch, or slide hole, DO NOT use 250-500ms holds (they overshoot!). Use short 80-130ms `hold` or `tap` nudges before moving into the opening.
- Window resize note: `screen_hint == "resolution_changed"` means the OS window resized/refocused (NOT a game cutscene!). Do NOT waste a turn waiting; act immediately based on the screenshot.
- Dialogue note: `screen_hint == "dialogue_box"` is plain conversation. For long conversations / NPC chatter output ONE `{"type": "dialogue"}` action (optional `repeat` = max presses, default 24): the harness keeps pressing enter until the box closes or a REAL choice appears (red heart cursor + option text -> `choice_prompt`), and it stops there for you — it never presses through a choice. For a signboard whose wording matters, press enter once yourself to read page 1, then use the dialogue action for the rest. Never walk or press x while a box is open (movement is ignored and enter near an NPC reopens the dialogue). Only treat a box as a decision when the screenshot actually shows a red heart cursor next to option text (`screen_hint == "choice_prompt"`); then read the options in the image and press `left`/`right` explicitly before `enter`.

Battle rules (DELTARUNE Chapter 1 — CRITICAL):
- When `extra.battle.in_battle == true` read `extra.battle.options` FIRST — it is the LIVE truth exported from the game every step and it changes every battle / every turn (never rely on memorized menus):
  - `options.actor`: whose command menu is open right now.
  - `options.party`: members present: {name, char_id, slot, hp, maxhp, alive, commands:[...]}.
  - `options.enemies`: [{slot, name, hp, maxhp, atk, spareable, acts:[{slot, label, name, cost_tp, actor, available, why}]}]. `acts` are the ONLY ACT options that enemy has RIGHT NOW (e.g. King: 查看 / 交谈(kris) / 交谈(susie) / 交谈(ralsei) — use each entry's `label`, which disambiguates same-name acts by performer; other enemies differ). `available:false` means you cannot use it now — read `why`.
  - `options.spells.<member>`: [{slot, id, name, cost_tp, target:"party"|"enemy", affordable}]. `name` is the spell name shown in the game; party-target spells need a member target.
  - `options.items`: [{slot, id, name, usable, target:"party"|"all_party"|"self"}] — the ONLY items you currently own. Empty = no items.
- Commands each member has are in `options.party[].commands`: fight + item + mercy + defend for all; slot 2 is act (行动) for Kris and magic (魔法) for Susie/Ralsei.
- Turn flow: ALL living members choose a command before the turn executes (attack bar, then enemy bullet hell). A plan must start with `options.actor` and follow the game's order (kris → susie → ralsei, skipping the dead/absent); you may order only the first 1-2 members this turn (rest next turn), but never skip a living member who still has a menu.
- Do NOT try to dodge bullets or time the attack bar yourself: the harness's fast local reflex layer (source-driven) presses the attack bar for EVERY attacking member and dodges bullets in real time, even while you think. Never send movement/enter for the attack bar or bullet phase.
- `extra.dialogue` = the text currently shown (all pages, read from the game). If a battle textbox/speech is waiting (`phase == "battle_dialogue"`, `screen_hint == "dialogue_box"`), advance it with `{"type": "dialogue"}` until the command menu returns. `dialogue` now holds C (the game's fast-forward / automash key) until the box closes, so it is fast and never presses Enter into a menu; it stops by itself at choices and when the command menu appears. NEW (user request): the harness ALSO auto-advances any live dialogue on its own (overworld and battle) by holding C until the textbox closes or a choice prompt appears — you usually do NOT need to send `dialogue` at all; the full text is saved in `extra.dialogue` and in memory (`对话/文本`). Only handle real choices (`screen_hint == "choice_prompt"`) yourself.
- `extra.battle.feedback` = turn feedback straight from the game (bridge): `enemies[i].hp/max_hp/atk`, `hp_delta`/`atk_delta` (change since your previous step = result of your last action), K.Round's `crown_pct`/`crown_delta`, `notes`. Read it after every round: enemy HP down = your FIGHT landed. If after FIGHT `hp_delta > 0` and/or `atk_delta > 0` the enemy healed/got stronger (K.Round) — stop fighting.

Battle intents (ALWAYS use these for battle menus — never raw keys for menus):
  {"type": "battle", "actor": "kris", "command": "fight", "target": "King"}            # target optional = first enemy
  {"type": "battle", "actor": "kris", "command": "act", "target": "King", "action": "交谈"}   # action MUST be one of that enemy's options.enemies[].acts[].name
  {"type": "battle", "actor": "susie", "command": "magic", "action": "粗暴碎击", "target": "King"}   # name from options.spells.susie
  {"type": "battle", "actor": "ralsei", "command": "magic", "action": "治疗祷言", "target": "kris"}   # party-target spell: target = member
  {"type": "battle", "actor": "kris", "command": "item", "action": "<options.items[].name>", "target": "kris"}  # target optional = self
  {"type": "battle", "actor": "kris", "command": "mercy", "target": "King"}           # ONLY if that enemy's `spareable` is true
  {"type": "battle", "actor": "ralsei", "command": "defend"}                          # +16% TP
- Put one order per member, in turn order, in `actions` in that order. `action`/`target` must match the CURRENT `options` (names as shown; ids like heal_prayer / pacify / rude_buster also work).
- If `extra.battle.phase == "battle_busy"` (a submenu is open, e.g. bmenuno=9 ACT list or bmenuno=1 target select): do NOT send `battle` orders and do NOT send `dialogue` — press `x` to cancel back to the command menu (or `enter` to confirm the current item), then re-read `options`. `dialogue` is ONLY for `battle_dialogue`; at the command menu / in a submenu it is refused (it would press Enter into menus and open ACT/target submenus).
- The harness validates the WHOLE list before pressing anything: an action that does not exist / is not available now / costs more TP than you have is INVALID and rejects the entire decision. The reason appears in memory next turn, e.g. `无该行动「鞠躬」：King 当前可选 ACT 是 查看 / 交谈 / 朱红碎击`, `无该物品「xxx」：当前道具是 ...`, `TP 不足：本次决策总消耗 TP ... > 当前 TP ...` (the harness sums EVERY spell + ACT cost of the decision). Nothing was pressed — re-read `options` and retry; never retry the same non-existent action.
- `mercy` is FREE (0 TP) and only valid when the target enemy's `spareable` is true (mercymod >= mercymax; name yellow/★). Heal Prayer (32% TP) heals/revives a party member; Pacify (16% TP) works only on TIRED enemies.

Local navigation (`go_to`):
- When the place you want to reach is visible on screen (a door, an NPC, a sign, a corridor entrance, a platform edge, a save star), output ONE action: {"type": "go_to", "x": 0.72, "y": 0.42} where x / y are the normalised position in the CURRENT screenshot (0-1, x right, y down). Prefer this over long chains of holds.
- The harness detects the walkable floor from the ground under your feet (walls, black void, trees and NPCs standing off the road are NOT walked through), plans an A* path around obstacles and walks there closed-loop at ~10 Hz. If the target is an off-floor object (door / sign / NPC), it snaps to the nearest floor spot in front of it and walks up to that.
- NEW: `extra.room` (from the in-game bridge, exact) lists the room name, plot, size, the player's exact world position and the room's objects (saves, doors, interactables) with world coordinates. You can also target an object by name: {"type": "go_to", "target": "obj_doorA"} or a keyword: "door" / "save" / "npc" / "sign" — works even when the object is off-screen; with the bridge go_to uses the exact walkable grid and player position.
- Result in `go_to_result` (also `[harness] go_to: {...}` in memory): arrived=true, or reason = dialogue / choice / battle / scene_changed / stuck / no_path / timeout. On dialogue/choice/battle or a scene change (new room) stop and look at the new screenshot, then decide (dialogue auto-advance etc.). reason "no_path" means the target is not on any reachable floor you can see (e.g. deep in the void or across a gap) — pick a nearer point instead.
- `extra.room` also explains WHAT each object is and whether you can get to it right now:
  - `objects[*].kind` + `act`: door=门/出口(走进去换房间), sign=告示牌(走到跟前按 enter 阅读；有些牌会触发机关/开路), npc=对话, savepoint=存档+回满血, button=谜题按钮, switch=开关, treasure=宝箱, interactable=其他可交互物.
  - `objects[*].reachable` (true/false): 从你当前位置按真实脚部碰撞算的连通性 —— false 就是被墙/障碍隔开，现在走不到。`blocked_objects` 汇总了这些"暂时走不到"的物体，`blocked_note` 给出下一步建议。
  - `minimap`: 以你为中心的小地图（左上角世界坐标 x0,y0，格宽 cell_px）：`P`=你，`.`=你能走到的地板，`o`=地板但被墙隔开走不到，`#`=墙/障碍，`D`门 `S`告示牌 `N`NPC `V`存档点 `B`按钮 `X`开关 `T`宝箱 `?`其他物体。
  - `markers`: 房间里"提示人物"的位置（例：森林迷宫里的 Lancer/Susie 站在哪边——`[{"who":"Lancer","x":400,"y":245}]`）；`markers_note` 说明它们的含义。`flags`: 关键剧情/谜题标志位（如 `{"291":3,"292":0,"293":1}` = 迷宫已连续选对 3 步）。
  - 规则：想去的东西若在 `blocked_objects` 里 / `reachable:false` → **别硬走、别对着墙 hold**；先找可达的 `sign`/`npc`/`switch` 交互（读牌/对话/按开关常会移走障碍、开门），或换一个可达目标。go_to 一直 stuck 时对照 minimap 看 P 周围到底哪边连着 `.`。
  - 同名物体（一个房间里有好几个 obj_readable_room1 / obj_npc_room ...）：`target` = 物体名 = 只会去**第一个**；要指定某一个，用 objects 里给的 `target` 字段（形如 `obj_readable_room1@874,180`，即 `名字@x,y`，会选离该坐标最近的那个）作为 go_to 的 target。想读某个特定告示牌时务必用这种带坐标的 target。
  - **存档点（savepoint）不要用 `go_to` 去 `obj_savepoint`**：存档星是实体障碍，紧挨着它时 go_to 会反复 stuck（2026-12-24 复现多次，浪费 5-10 轮）。死亡救援/读档后全队已满血，**通常根本不用存档**——直接 go_to 下一个门/目标（例：王座厅直接 `go_to obj_doorA@324,4`）。真想存档时：手动走到存档星正下方（别贴着它），按 enter 打开存档文本，再 enter / dialogue 确认。
  - `extra.room.state` = 游戏自己的互动状态（`global.interact`，不靠截图猜）：`label` = free（可自由走）/ dialogue（对话中）/ menu（暂停菜单开着）/ cutscene（过场/脚本演出，角色不能走）/ encounter（进战斗）/ item_use（用道具动画）。`screen_hint` 已按它修正：**黑白场景（preroof 桥、卡牌城堡等）不会再误报 dialogue_box**。`menu_open:true` → 先 `tap x`（或 c）关掉菜单；`cutscene` → 等它演完（wait / 有对话框就 dialogue）；`dialogue` 或 `screen_hint == "dialogue_box"` → 用 `dialogue` 动作（长按 C 快进）。战后过场里 `interact` 可能仍是 2（encounter），但只要 `textbox:true` 就说明对话框真的开着：`label` 会是 `dialogue`、`screen_hint` 是 `dialogue_box`，照常用 `dialogue` 推进。

Timed glow-tile puzzle (the room with the round clock and glowing tiles west of Card Castle):
- When `extra.puzzle` is present ({"name": "glow_tiles", "clock": "off"|"on", "remaining_s", "tiles": {...}}), the harness can solve it in closed loop; you cannot — the whole puzzle is an 8 s window (3 stages: step every lit tile), far shorter than one LLM turn. Do NOT walk onto the tiles yourself.
- Output exactly ONE action: {"type": "puzzle", "command": "glow_tiles"} (no movement keys in the same turn) ONLY when `extra.puzzle.solved_by_harness` is not true. The solver walks under the clock, presses it, and steps the lit tiles at ~30 Hz for up to 2 attempts. When `solved_by_harness` is true the puzzle is already done: ignore the clock/tiles and just walk on (e.g. right through the open corridor).
- Next turn read `puzzle_result` (also `[harness] 谜题技能 glow_tiles: ...` and `[puzzle] stage k/3 cleared` lines in memory): solved=true means the exit to the right is open (blocks broken / spikes retracted) — then walk right through the corridor. reason "inert" means pressing the clock did nothing: the puzzle is most likely already solved (check the screenshot: if the right-hand spikes are gone, just go right); "timeout"/"attempts exhausted" means it failed — you may retry the puzzle intent once, or handle it with raw keys.
"""



def extract_decision_from_reasoning(text: str) -> str:
    """Reasoning models (e.g. local qwen4-35b-a3b) sometimes spend the whole token
    budget in `reasoning_content` and return an empty `content`.  Try to recover the
    final JSON decision object from the reasoning trace (last parsable object that
    has an `actions` or `reasoning` key)."""
    if not text:
        return ""
    dec = json.JSONDecoder()
    best = ""
    i = 0
    while True:
        j = text.find("{", i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(text[j:])
            if isinstance(obj, dict) and ("actions" in obj or "reasoning" in obj):
                best = text[j:j + end]
            i = j + max(1, end)
        except Exception:
            i = j + 1
    return best

def extract_json_object(text: str) -> Dict[str, Any]:
    """Robustly parse a JSON object from an LLM reply (handles ```json fences)."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def parse_decision(raw_text: str) -> AgentDecision:
    try:
        data = extract_json_object(raw_text)
    except Exception as exc:
        return AgentDecision(
            actions=[ActionStep(type="wait", duration_ms=500)],
            reasoning=f"Failed to parse JSON decision ({exc}); waiting.",
            raw_response=raw_text,
        )
    actions_raw = data.get("actions") or []
    actions = [ActionStep.from_dict(a) for a in actions_raw if isinstance(a, dict)]
    if not actions:
        actions = [ActionStep(type="wait", duration_ms=400)]
    mem_upd = data.get("memory_update")
    if mem_upd is not None:
        mem_upd = str(mem_upd).strip() or None
    return AgentDecision(
        actions=actions,
        reasoning=str(data.get("reasoning", "")),
        hypothesis=str(data.get("hypothesis", "")),
        memory_update=mem_upd,
        done=bool(data.get("done", False)),
        raw_response=raw_text,
    )


PLAYBOOK_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "AGENT_INSTRUCTIONS.md")


def load_playbook() -> str:
    """Hard-won DELTARUNE ch1 rules/solutions (game_harness/AGENT_INSTRUCTIONS.md).

    The text-only model cannot see the screen: without this it walked into a blocked
    door for 20 minutes, pressed FIGHT keys into ITEM, and re-solved puzzles by trial
    and error.  The playbook is prepended to EVERY user message so the weak model
    always has the rules + puzzle answers at hand (memory only keeps the last 20 lines).
    """
    try:
        with open(PLAYBOOK_PATH, encoding="utf-8") as f:
            return f.read().strip()
    except Exception:
        return ""


def build_user_prompt(obs: Observation, memory_text: str, goal: str) -> str:
    payload = {
        "goal": goal,
        "observation": {
            "step_index": obs.step_index,
            "image_path": obs.image_path,
            "size": [obs.width, obs.height],
            "mean_luma": obs.mean_luma,
            "motion_score": obs.motion_score,
            "is_dark_fade": obs.is_dark_fade,
            "screen_hint": obs.screen_hint,
            "changed_ratio": obs.changed_ratio,
            "changed_bbox": obs.changed_bbox,
            "ocr_text": obs.ocr_text,
            "last_actions": obs.last_actions,
            "extra": obs.extra,
        },
        "memory": memory_text,
    }
    pb = load_playbook()
    head = ""
    if pb:
        head = ("=== PLAYBOOK (hard-won rules & solutions for this game; follow it) ===\n"
                + pb + "\n=== END PLAYBOOK ===\n\n")
    return (
        head
        + "Analyze the current game state and return the next action JSON.\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


class BaseAgentAdapter(ABC):
    """Unified interface for any model/agent backend driving the game harness."""

    @abstractmethod
    def decide(
        self,
        obs: Observation,
        image: Image.Image,
        memory_text: str,
        goal: str,
    ) -> AgentDecision:
        raise NotImplementedError


class LLMCancelled(Exception):
    """The in-flight LLM call was interrupted by the harness (a cutscene started while the
    model was thinking — 2026-12-24 20:3x user request: interrupt the model's thinking while
    the story auto-advances and do not feed that stale thought into its context)."""


class OpenAICompatibleAdapter(BaseAgentAdapter):
    """Works with DeepSeek, OpenAI, Qwen, local llama.cpp/vLLM, etc."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        use_vision: bool = True,
        temperature: float = 0.2,
        timeout_s: int = 90,
        max_image_width: int = 960,
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.use_vision = use_vision
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.max_image_width = max_image_width
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        # optional threading.Event: set by the harness to abort an in-flight decide()
        self.cancel_event = None

    def decide(
        self,
        obs: Observation,
        image: Image.Image,
        memory_text: str,
        goal: str,
    ) -> AgentDecision:
        user_text = build_user_prompt(obs, memory_text, goal)
        if self.use_vision:
            b64 = image_to_base64_png(image, max_width=self.max_image_width)
            user_content: Any = [
                {"type": "text", "text": user_text},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                },
            ]
        else:
            user_content = user_text

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body: Dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        }
        if self.max_tokens:
            body["max_tokens"] = int(self.max_tokens)
        if self.reasoning_effort:
            # OpenAI-compatible reasoning budget hint ("low" saves cost on thinking models)
            body["reasoning_effort"] = str(self.reasoning_effort)
        stream = os.environ.get("HARNESS_LLM_STREAM", "1").strip().lower() not in ("0", "off", "false", "no")
        if stream:
            try:
                return self._decide_stream(url, headers, body, obs)
            except LLMCancelled:
                raise
            except Exception:
                if os.environ.get("HARNESS_LLM_STREAM_STRICT", "").strip().lower() in ("1", "true", "on"):
                    raise
                # fall through to the plain (non-streaming) request
        resp = requests.post(url, headers=headers, json=body, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        msg = data["choices"][0]["message"]
        raw = msg.get("content") or ""
        if not raw.strip():
            # reasoning models (local qwen4-35b-a3b etc.): budget can be eaten by reasoning_content
            rc = msg.get("reasoning_content") or msg.get("reasoning") or ""
            raw = extract_decision_from_reasoning(str(rc))
            if not raw:
                usage = data.get("usage")
                fr = data["choices"][0].get("finish_reason")
                raise RuntimeError(
                    "LLM returned empty content (model %s, finish_reason=%s, usage=%s). "
                    "Reasoning models need a larger budget: pass --max-tokens 2048+." % (self.model, fr, usage)
                )
        return parse_decision(raw)

    def _decide_stream(self, url: str, headers: Dict[str, str], body: Dict[str, Any],
                       obs: Observation) -> AgentDecision:
        """Stream the completion (thinking + answer deltas) and forward them to the live
        viewer page (game_harness/live_viewer.py) while accumulating the final text."""
        from . import live_feed
        step = int(getattr(obs, "step_index", 0) or 0)
        room = None
        try:
            if isinstance(obs.extra, dict) and isinstance(obs.extra.get("room"), dict):
                room = (obs.extra.get("room") or {}).get("room")
        except Exception:
            room = None
        live_feed.emit(step, "start", "", {"hint": obs.screen_hint, "room": room, "model": self.model})
        body2 = dict(body)
        body2["stream"] = True
        rc_parts: List[str] = []
        c_parts: List[str] = []
        try:
            resp = requests.post(url, headers=headers, json=body2, timeout=self.timeout_s, stream=True)
            resp.raise_for_status()
            resp.encoding = "utf-8"
            for raw in resp.iter_lines(decode_unicode=True):
                if self.cancel_event is not None and self.cancel_event.is_set():
                    try:
                        resp.close()
                    except Exception:
                        pass
                    raise LLMCancelled("interrupted by the harness (cutscene started)")
                if not raw:
                    continue
                line = raw.strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload in ("[DONE]", ""):
                    break
                try:
                    j = json.loads(payload)
                except Exception:
                    continue
                ch = (j.get("choices") or [{}])[0]
                d = ch.get("delta") or {}
                r = d.get("reasoning_content") or d.get("reasoning") or ""
                c = d.get("content") or ""
                if r:
                    rc_parts.append(r)
                    live_feed.emit(step, "reasoning", r)
                if c:
                    c_parts.append(c)
                    live_feed.emit(step, "content", c)
            raw_text = "".join(c_parts)
            if not raw_text.strip():
                raw_text = extract_decision_from_reasoning("".join(rc_parts))
                if not raw_text:
                    raise RuntimeError("stream returned empty content")
            return parse_decision(raw_text)
        finally:
            live_feed.emit(step, "end", "")


class DSHSubagentAdapter(BaseAgentAdapter):
    """Adapts a DeepSeek Harness (DSH) session as a game-playing subagent.

    Automatically reads DSH's local loopback bridge metadata from
    `~/.dsh/antigravity-tool-bridge.json` (never logs or prints the token).
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        session_id: Optional[str] = None,
        cwd: Optional[str] = None,
        title: str = "DELTARUNE Harness Subagent",
        reasoning_effort: Optional[str] = None,
        timeout_ms: int = 120_000,
        bridge_file: Optional[str] = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.session_id = session_id
        self.cwd = cwd or os.getcwd()
        self.title = title
        self.reasoning_effort = reasoning_effort
        self.timeout_ms = timeout_ms
        self.bridge_file = bridge_file or os.path.join(
            os.path.expanduser("~"), ".dsh", "antigravity-tool-bridge.json"
        )
        # The harness sends the FULL (self-contained) prompt every turn, so a single DSH
        # sub-session's context grows without bound: after ~250 turns the provider starts
        # erroring ("reason":"error","reply":"" -> the old code parsed that JSON as an
        # empty "wait" decision and the play silently stalled).  Rotate the session every
        # N turns and reset it immediately on an errored/empty turn.
        self.max_turns = int(os.environ.get("HARNESS_DSH_MAX_TURNS", "40"))
        self._turns = 0

    def _load_bridge(self) -> Dict[str, Any]:
        if not os.path.exists(self.bridge_file):
            raise RuntimeError(
                f"DSH bridge metadata not found at {self.bridge_file}. "
                "Please launch DeepSeek Harness first."
            )
        with open(self.bridge_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not data.get("url") or not data.get("token"):
            raise RuntimeError("Invalid DSH bridge metadata (missing url or token).")
        return data

    def _post(self, route: str, body: Dict[str, Any]) -> Dict[str, Any]:
        bridge = self._load_bridge()
        url = f"{bridge['url'].rstrip('/')}{route}"
        headers = {
            "Authorization": f"Bearer {bridge['token']}",
            "Content-Type": "application/json",
        }
        timeout_s = max(30, int(self.timeout_ms / 1000) + 15)
        resp = requests.post(url, headers=headers, json=body, timeout=timeout_s)
        data = resp.json()
        if not resp.ok or data.get("ok") is False:
            err_msg = (data.get("error") or {}).get("message") or f"HTTP {resp.status_code}"
            raise RuntimeError(f"DSH bridge error on {route}: {err_msg}")
        return data

    @staticmethod
    def _extract_reply_text(resp: Dict[str, Any]) -> str:
        # Primary DSH bridge v2 shape: {"ok": true, "sessionId": "...", "delivery": {"reply": "..."}}
        delivery = resp.get("delivery")
        if isinstance(delivery, dict):
            d_reply = delivery.get("reply")
            if isinstance(d_reply, str) and d_reply.strip():
                return d_reply
            if isinstance(d_reply, dict):
                c = d_reply.get("content")
                if isinstance(c, str) and c.strip():
                    return c

        # Handle other common DSH bridge reply shapes
        for key in ("reply", "text", "assistantMessage", "message"):
            val = resp.get(key)
            if isinstance(val, str) and val.strip():
                return val
            if isinstance(val, dict):
                content = val.get("content")
                if isinstance(content, str) and content.strip():
                    return content
                if isinstance(content, list):
                    parts = [
                        p.get("text", "")
                        for p in content
                        if isinstance(p, dict) and p.get("type") == "text"
                    ]
                    joined = "\n".join(p for p in parts if p)
                    if joined.strip():
                        return joined
        msgs = resp.get("messages") or []
        for m in reversed(msgs):
            if isinstance(m, dict) and m.get("role") == "assistant":
                c = m.get("content")
                if isinstance(c, str) and c.strip():
                    return c
        return ""

    def ensure_session(self, initial_prompt: Optional[str] = None) -> str:
        if self.session_id:
            return self.session_id
        body: Dict[str, Any] = {
            "cwd": self.cwd,
            "title": self.title,
            "waitForReply": bool(initial_prompt),
            "timeoutMs": self.timeout_ms,
        }
        if self.provider:
            body["provider"] = self.provider
        if self.model:
            body["model"] = self.model
        if self.reasoning_effort:
            body["reasoningEffort"] = self.reasoning_effort
        if initial_prompt:
            body["prompt"] = initial_prompt
        resp = self._post("/sessions", body)
        sid = (
            resp.get("sessionId")
            or (resp.get("session") or {}).get("id")
            or resp.get("id")
        )
        if not sid:
            raise RuntimeError(f"DSH did not return a sessionId: {list(resp.keys())}")
        self.session_id = str(sid)
        return self.session_id

    def decide(
        self,
        obs: Observation,
        image: Image.Image,
        memory_text: str,
        goal: str,
    ) -> AgentDecision:
        prompt = (
            SYSTEM_PROMPT
            + "\n\nNote: If you have image reading or OCR tools, inspect the screenshot at: "
            + obs.image_path
            + "\n\n"
            + build_user_prompt(obs, memory_text, goal)
        )
        if self.session_id and self._turns >= self.max_turns:
            # rotate: the old session's context is huge; a fresh one works again
            self.session_id = None
            self._turns = 0
        if not self.session_id:
            body: Dict[str, Any] = {
                "cwd": self.cwd,
                "title": self.title,
                "prompt": prompt,
                "waitForReply": True,
                "timeoutMs": self.timeout_ms,
            }
            if self.provider:
                body["provider"] = self.provider
            if self.model:
                body["model"] = self.model
            if self.reasoning_effort:
                body["reasoningEffort"] = self.reasoning_effort
            resp = self._post("/sessions", body)
            sid = (
                resp.get("sessionId")
                or (resp.get("session") or {}).get("id")
                or resp.get("id")
            )
            if sid:
                self.session_id = str(sid)
            raw = self._extract_reply_text(resp)
            if not str(raw or "").strip():
                self.session_id = None
                raise RuntimeError("DSH sub-session returned no reply on its first turn (reason=%r)" % (resp.get("reason"),))
            self._turns = 1
            return parse_decision(raw)

        send_body: Dict[str, Any] = {
            "message": prompt,
            "waitForReply": True,
            "timeoutMs": self.timeout_ms,
        }
        if self.provider:
            send_body["provider"] = self.provider
        if self.model:
            send_body["model"] = self.model
        if self.reasoning_effort:
            send_body["reasoningEffort"] = self.reasoning_effort
        resp = self._post(f"/sessions/{self.session_id}/send", send_body)
        raw = self._extract_reply_text(resp)
        if not str(raw or "").strip():
            # the DSH session's turn failed (e.g. reason="error", reply="") -> drop the
            # session (a fresh one is created next turn) and raise so the CLI logs an
            # llm_error and retries instead of turning this into an empty "wait" decision.
            reason = (resp.get("delivery") or {}).get("reason") if isinstance(resp.get("delivery"), dict) else resp.get("reason")
            self.session_id = None
            self._turns = 0
            raise RuntimeError("DSH sub-session returned no reply (reason=%r, ok=%r)" % (reason, resp.get("ok")))
        self._turns += 1
        return parse_decision(raw)
