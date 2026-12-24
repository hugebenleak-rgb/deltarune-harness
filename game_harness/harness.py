from __future__ import annotations

import json
import os
import time
from datetime import datetime
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from .battle import (
    BattleReflexDaemon,
    battle_order_keys,
    battle_ui_state,
    inspect_battle_state,
    run_battle_reflex,
    validate_battle_order,
)
from .puzzles import GlowTileSolver, detect_scene, puzzle_ui_state
from .perception import analyze_frame
from .schema import ActionStep, AgentDecision, Observation
from .win_backend import (
    KeyboardController,
    WindowInfo,
    activate_window,
    capture_window_client,
    ensure_english_input,
    find_game_window,
    get_keyboard_layout,
    launch_executable,
    set_keyboard_layout,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
# Paths are relative to the harness tree so the same code runs on any machine
# (local dev checkout or a remote game host).
DEFAULT_EXE = os.path.join(_ROOT, "DELTARUNE", "DELTARUNE.exe")
DEFAULT_RUNS_DIR = os.path.join(_HERE, "runs")


class GameHarness:
    """General Windows game harness with observation logging, memory, and pluggable LLM adapters."""

    def __init__(
        self,
        title_substring: str = "DELTARUNE",
        exe_path: str = DEFAULT_EXE,
        runs_dir: str = DEFAULT_RUNS_DIR,
        run_id: Optional[str] = None,
    ) -> None:
        self.title_substring = title_substring
        self.exe_path = exe_path
        self.runs_dir = Path(runs_dir)
        self.run_id = run_id or self._latest_or_new_run_id()
        self.run_dir = self.runs_dir / self.run_id
        self.frames_dir = self.run_dir / "frames"
        self.log_path = self.run_dir / "steps.jsonl"
        self.memory_path = self.run_dir / "memory.md"
        self.state_path = self.run_dir / "state.json"

        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.kbd = KeyboardController()
        self.daemon: Optional[BattleReflexDaemon] = None
        self._goto_active = False
        self.last_actions_aborted = False
        self.last_battle_errors: List[str] = []
        self.last_battle_executed: List[str] = []
        self.last_puzzle_result: Optional[Dict[str, object]] = None
        self.last_puzzle_trace: List[str] = []
        self.last_go_to_result: Optional[Dict[str, object]] = None
        self.last_go_to_trace: List[str] = []
        self.last_action_errors: List[str] = []
        self.last_dialogue_result: Optional[Dict[str, object]] = None
        # Remember a solved glow-tile puzzle for this run: the clock stays on screen while the
        # party walks through the (now open) corridor, so the observation tells the model not
        # to call the puzzle skill again.  Keyed on the tile count so a different puzzle room
        # (room_field_puzzle2 has more tiles) is not mislabelled.
        self.puzzle_solved: Optional[Dict[str, object]] = None
        self._prev_hkl: Optional[int] = None
        self._prev_arr: Optional[np.ndarray] = None
        self._load_state()

    def _latest_or_new_run_id(self) -> str:
        if self.runs_dir.exists():
            dirs = sorted([d.name for d in self.runs_dir.iterdir() if d.is_dir()])
            if dirs:
                return dirs[-1]
        return datetime.now().strftime("run_%Y%m%d_%H%M%S")

    def _load_state(self) -> None:
        if self.state_path.exists():
            try:
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                self.step_index = int(data.get("step_index", 0))
                self.last_actions: List[Dict[str, Any]] = list(data.get("last_actions", []))
                self.last_frame_path: Optional[str] = data.get("last_frame_path")
                self.puzzle_solved = data.get("puzzle_solved")
                if self.last_frame_path and os.path.exists(self.last_frame_path):
                    prev_img = Image.open(self.last_frame_path)
                    self._prev_arr, _ = analyze_frame(prev_img, None)
                return
            except Exception:
                pass
        self.step_index = 0
        self.last_actions = []
        self.last_frame_path = None

    def _save_state(self) -> None:
        data = {
            "run_id": self.run_id,
            "step_index": self.step_index,
            "last_actions": self.last_actions[-8:],
            "last_frame_path": self.last_frame_path,
            "puzzle_solved": self.puzzle_solved,
            "updated_at": datetime.now().isoformat(),
        }
        self.state_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def get_window(self) -> Optional[WindowInfo]:
        return find_game_window(self.title_substring)

    def ensure_window(self, auto_launch: bool = False, wait_s: float = 12.0) -> WindowInfo:
        win = self.get_window()
        if win is not None:
            return win
        if not auto_launch:
            raise RuntimeError(f"Game window matching '{self.title_substring}' not found.")
        launch_executable(self.exe_path)
        deadline = time.time() + wait_s
        while time.time() < deadline:
            time.sleep(0.5)
            win = self.get_window()
            if win is not None:
                return win
        raise RuntimeError(f"Launched {self.exe_path} but window did not appear within {wait_s}s.")

    def focus(self) -> WindowInfo:
        win = self.ensure_window(auto_launch=False)
        self._focus_game(win.hwnd)
        return self.get_window() or win

    def _focus_game(self, hwnd: int) -> bool:
        """Bring the game to the front and keep its input language IME-free."""
        ok = activate_window(hwnd)
        prev = ensure_english_input(hwnd)
        if prev is not None:
            if self._prev_hkl is None:
                self._prev_hkl = prev
            # WM_INPUTLANGCHANGEREQUEST is asynchronous: wait until the window's thread
            # really switched, otherwise the first keys still go through the IME.
            deadline = time.time() + 1.0
            while time.time() < deadline and (get_keyboard_layout(hwnd) & 0x3FF) != 0x09:
                time.sleep(0.02)
        return ok

    def restore_input_layout(self) -> None:
        """Give the game window the input language (e.g. Chinese IME) it had before."""
        if self._prev_hkl is not None:
            win = self.get_window()
            if win is not None:
                set_keyboard_layout(win.hwnd, self._prev_hkl)
            self._prev_hkl = None

    def should_save_frame(
        self,
        obs: Observation,
        save_mode: str = "review",
        save_every: int = 20,
        stuck_streak: int = 0,
    ) -> bool:
        """Decide whether to persist a frame PNG to disk under the active policy."""
        mode = (save_mode or "all").lower()
        if mode == "all":
            return True
        if mode == "none":
            return False
        # mode == "review": keep only key moments for post-hoc inspection
        if obs.step_index % max(1, save_every) == 0:
            return True
        if obs.screen_hint in ("choice_prompt", "resolution_changed"):
            return True
        if obs.motion_score >= 45.0:
            return True
        if stuck_streak >= 2:
            return True
        return False

    def save_frame_image(self, img: Image.Image, obs: Observation) -> str:
        frame_file = self.frames_dir / f"step_{obs.step_index:04d}.png"
        img.save(frame_file, format="PNG")
        obs.image_path = str(frame_file)
        self.last_frame_path = str(frame_file)
        self._save_state()
        return str(frame_file)

    def _battle_feedback(self, bstate, binfo=None, tried_menu=False):
        """Delegate to the pure, unit-tested BattleFeedbackTracker (battle_feedback.py)."""
        if not hasattr(self, "_fb_tracker") or self._fb_tracker is None:
            from .battle_feedback import BattleFeedbackTracker
            self._fb_tracker = BattleFeedbackTracker()
        party = (binfo or {}).get("party") if binfo else None
        fb = self._fb_tracker.update(bstate, party=party, tried_menu=bool(tried_menu))
        self._last_battle_feedback = fb
        return fb

    def capture(self, save: bool = True, ocr_text: Optional[str] = None) -> tuple[Observation, Image.Image]:
        win = self.ensure_window(auto_launch=False)
        img = capture_window_client(win.hwnd)
        arr, metrics = analyze_frame(img, self._prev_arr)
        self._prev_arr = arr
        self._last_capture_img = img
        # rolling latest screenshot for the web control UI (control_ui.py serves /shot)
        try:
            _rt = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime")
            os.makedirs(_rt, exist_ok=True)
            img.save(os.path.join(_rt, "latest.png"), format="PNG")
            with open(os.path.join(_rt, "latest.json"), "w", encoding="utf-8") as _lf:
                _lf.write('{"ts": %.3f, "step": %d}' % (time.time(), self.step_index))
        except Exception:
            pass

        self.step_index += 1
        frame_path = ""
        if save:
            frame_file = self.frames_dir / f"step_{self.step_index:04d}.png"
            img.save(frame_file, format="PNG")
            frame_path = str(frame_file)
            self.last_frame_path = frame_path

        binfo = battle_ui_state(img)
        if self.daemon is not None and self.daemon.running:
            binfo["reflex"] = self.daemon.snapshot()
        if str(binfo.get("phase")) == "battle_dialogue":
            # source say so: a battle textbox is waiting for enter -> expose it like an
            # overworld dialogue box so the model uses enter/dialogue instead of battle orders
            metrics["screen_hint"] = "dialogue_box"
        try:
            puzzle = None if binfo.get("in_battle") else puzzle_ui_state(img)
        except Exception:
            puzzle = None
        # Card Castle jail suit puzzle (3x2 suit grid + 加黑桃/加方块/切换 choice): read it
        # from the frame so the text-only model knows the clue row, its slots and which
        # option is highlighted (no dedicated solver - the model just picks keys:
        # left=加黑桃, right=加方块, up=切换, enter confirms).
        if puzzle is None and not binfo.get("in_battle"):
            try:
                from .puzzle_suits import read_suits_puzzle
                _sp = read_suits_puzzle(img)
                if _sp is not None:
                    puzzle = _sp
            except Exception:
                pass
        try:
            from . import bridge as _bridge
            from . import room_graph as _room_graph

            bstate = _bridge.read_state()
            if bstate is not None:
                cur_room = str(bstate.get("room") or "")
                if cur_room and cur_room != getattr(self, "_last_room", None):
                    _room_graph.add_room(str(self.run_dir), bstate)
                    self._last_room = cur_room
                room = _bridge.room_summary(bstate, exits=_room_graph.exits_for(str(self.run_dir), cur_room))
            else:
                room = None
            # v20: dialogue / menu / cutscene from the game's own interact state — the CV
            # 'dialogue_box' heuristic is fooled by black & white scenes (preroof bridge).
            if bstate is not None:
                metrics["screen_hint"] = _bridge.refine_hint(
                    metrics.get("screen_hint"), bstate,
                    in_battle=bool(binfo.get("in_battle")),
                    battle_phase=binfo.get("phase"))
        except Exception:
            room = None
        try:
            if binfo.get("in_battle") and bstate is not None:
                tried_menu = False
                try:
                    tried_menu = any(str(a.get("type", "")) in ("tap", "hold", "combo") for a in self.last_actions[-3:])
                except Exception:
                    tried_menu = False
                fb = self._battle_feedback(bstate, binfo, tried_menu=tried_menu)
                if fb:
                    binfo["feedback"] = fb
                    # info surface for the model: enemy list + boss name directly on `battle`
                    # (audit 2026-12-24: the model had to dig into feedback to see the
                    # King's HP; boss name was not exposed at all)
                    binfo["enemies"] = fb.get("enemies")
                    if not binfo.get("boss"):
                        binfo["boss"] = str((bstate or {}).get("boss") or "")
            else:
                if getattr(self, "_fb_tracker", None) is not None:
                    self._fb_tracker.reset()
                self._last_battle_feedback = None
        except Exception:
            pass
        dlg_text = ""
        dlg_new = False
        try:
            dlg_text = str((bstate or {}).get("dlg") or "")
            dlg_text = re.sub(r"\\[A-Za-z]+\d*", " ", dlg_text)   # \TX \F0 \E9 ... game text codes
            dlg_text = re.sub(r"\^\d+", "", dlg_text)               # ^1 pause codes
            dlg_text = dlg_text.replace("/", " ").replace("%", " ")
            dlg_text = re.sub(r"[ \t]+", " ", dlg_text)
            dlg_text = " | ".join(part.strip() for part in dlg_text.split(" | ") if part.strip())
            prev_dlg = getattr(self, "_last_dlg", None)
            if dlg_text and dlg_text != prev_dlg:
                self._last_dlg = dlg_text
                dlg_new = True
                try:
                    ts = datetime.now().strftime("%H:%M:%S")
                    dpath = self.run_dir / "dialogue.md"
                    with dpath.open("a", encoding="utf-8") as f:
                        f.write("- [" + ts + " step " + str(self.step_index) + " " + str((room or {}).get("room", "")) + "] " + dlg_text + "\n")
                    self.append_memory("[harness] 对话/文本: " + dlg_text[:1500])
                except Exception:
                    pass
        except Exception:
            dlg_text = ""
        if puzzle is not None and self.puzzle_solved and int(puzzle.get("tiles_total", -1)) == int(self.puzzle_solved.get("tiles_total", -2)):
            puzzle["solved_by_harness"] = True
        obs = Observation(
            step_index=self.step_index,
            timestamp=time.time(),
            image_path=frame_path,
            width=img.width,
            height=img.height,
            window_title=win.title,
            hwnd=win.hwnd,
            mean_luma=float(metrics["mean_luma"]),
            motion_score=float(metrics["motion_score"]),
            is_dark_fade=bool(metrics["is_dark_fade"]),
            screen_hint=str(metrics["screen_hint"]),
            changed_ratio=float(metrics["changed_ratio"]),
            changed_bbox=metrics["changed_bbox"],  # type: ignore[arg-type]
            ocr_text=ocr_text,
            last_actions=self.last_actions[-5:],
            extra={"battle": binfo, "puzzle": puzzle, "room": room, "dialogue": dlg_text or None, "dialogue_new": dlg_new},
        )
        self._save_state()
        return obs, img

    def auto_advance_dialogue(self, max_s: float = 10.0) -> Dict[str, object]:
        """Hold C until the live textbox closes or a choice prompt appears.

    User request 2026-12-24 20:3x: whenever the harness detects the dialogue state —
    overworld OR battle (global.interact == 1 or an obj_writer exists: txt > 0) — advance
    it automatically with the game's automash key (C); stop at the end of the dialogue or
    at a real choice.  capture() already writes the full text to memory (对话/文本) and
    dialogue.md and exposes it in obs.extra.dialogue, so the model keeps what was said
    without spending turns on `dialogue` / wait.
        """
        from .dialogue import advance_dialogue_hold
        from . import bridge as _bridge

        def _live() -> bool:
            try:
                st = _bridge.read_state()
            except Exception:
                return False
            if st is None:
                return False
            return int(st.get("interact") or 0) == 1 or int(st.get("txt") or 0) > 0

        win = self.ensure_window(auto_launch=False)
        res = advance_dialogue_hold(
            capture_fn=lambda: capture_window_client(win.hwnd),
            kbd=self.kbd,
            hold_key="c",
            max_s=max_s,
            textbox_fn=_live,
            poll_ms=25.0,
        )
        try:
            self.append_memory("[harness] 自动推进对话: stopped=%s elapsed=%ss"
                               % (res.get("stopped"), res.get("elapsed_s")))
        except Exception:
            pass
        return res

    @staticmethod
    def _sleep_checked(duration_ms: int, abort_if=None) -> bool:
        """Sleep in short slices so a reflex takeover is noticed within ~40ms."""
        end = time.time() + max(0.0, duration_ms / 1000.0)
        while True:
            if abort_if is not None and abort_if():
                return False
            remain = end - time.time()
            if remain <= 0:
                return True
            time.sleep(min(remain, 0.04))

    def _hold_checked(self, keys: List[str], duration_ms: int, abort_if=None) -> bool:
        if not keys:
            return self._sleep_checked(duration_ms, abort_if)
        try:
            for k in keys:
                self.kbd.key_down(k)
            return self._sleep_checked(max(30, duration_ms), abort_if)
        finally:
            for k in reversed(keys):
                try:
                    self.kbd.key_up(k)
                except Exception:
                    pass

    def _run_action(self, act: ActionStep, abort_if=None) -> bool:
        """Execute one action; return False when the reflex layer took over mid-action.

        Unknown / unsupported keys never crash the session: they are recorded in
        `last_action_errors` and the rest of the action list is dropped (nothing pressed).
        """
        from .win_backend import KEY_MAP

        for k in act.keys:
            if str(k).lower() not in KEY_MAP:
                self.last_action_errors.append(f"未知按键 {k!r}（可用：{', '.join(sorted(KEY_MAP))}）")
                return False
        try:
            return self._run_action_inner(act, abort_if)
        except Exception as exc:  # never let one bad action kill the agent loop
            self.last_action_errors.append(f"{act.type}: {type(exc).__name__}: {exc}"[:200])
            return False

    def _run_action_inner(self, act: ActionStep, abort_if=None) -> bool:
        def _abort() -> bool:
            return abort_if is not None and abort_if()

        if _abort():
            return False
        if act.type == "wait":
            return self._sleep_checked(act.duration_ms, abort_if)
        if act.type == "tap":
            key = act.keys[0] if act.keys else "z"
            for i in range(act.repeat):
                if _abort():
                    return False
                self.kbd.tap(key, hold_ms=min(max(act.duration_ms, 50), 250))
                if i + 1 < act.repeat and not self._sleep_checked(max(50, act.wait_after_ms), abort_if):
                    return False
        elif act.type in ("hold", "combo"):
            keys = act.keys[:1] if act.type == "hold" else act.keys
            if not self._hold_checked(keys, act.duration_ms, abort_if):
                return False
        elif act.type == "confirm_text":
            key = act.keys[0] if act.keys else "enter"
            for i in range(act.repeat):
                if _abort():
                    return False
                self.kbd.tap(key, hold_ms=80)
                if i + 1 < act.repeat and not self._sleep_checked(max(80, act.wait_after_ms), abort_if):
                    return False
        elif act.type == "dialogue":
            # advance plain dialogue locally until the box closes / a real choice appears
            from .dialogue import advance_dialogue

            win = self.ensure_window(auto_launch=False)

            def _battle_block() -> Optional[str]:
                """Why `dialogue` must NOT press Enter right now (None = allowed).

                `dialogue` presses Enter up to 24 times.  In a battle that only makes sense
                while a battle textbox is really waiting (phase == battle_dialogue); at the
                command menu / a submenu / the attack bar Enter walks into menus instead.
                2026-12-24 16:4x King battle: a `dialogue` action at the cutscene end pressed
                Enter into the just-opened command menu -> ACT list -> an ACT was selected ->
                Susie's menu -> FIGHT target submenu (bmenuno=1) stayed open; the model's
                next `susie:defend + ralsei:defend` plan was swallowed by that submenu (5s
                "游戏没在 5s 内应用" timeout) — the game "did not respond to the JSON".
                """
                try:
                    _bst = battle_ui_state(capture_window_client(win.hwnd))
                except Exception:
                    return None
                if not _bst.get("in_battle"):
                    return None
                if str(_bst.get("phase")) == "battle_dialogue":
                    return None
                return ("战斗中不是对话阶段（battle.phase=%s, myfight=%s, bmenuno=%s）：dialogue 动作只在 "
                        "battle_dialogue 时有效；指令菜单请用 battle 指令，子菜单按 x 取消，攻击条/弹幕交给 reflex"
                        % (_bst.get("phase"), _bst.get("myfight"), _bst.get("bmenuno")))

            _blk = _battle_block()
            if _blk:
                self.last_action_errors.append(_blk)
                self.last_dialogue_result = {"stopped": "blocked", "reason": _blk}
                return False
            max_presses = 24 if act.repeat <= 1 else min(60, int(act.repeat))
            dlg_state = {"last": None, "t": 0.0}

            def _textbox_live() -> bool:
                # v20: the game's own state is authoritative — interact==1 (talking) or a
                # live obj_writer (txt>0).  The old dlg-text-change heuristic could not tell
                # a stale cached dlg (bridge keeps the last text) from a live box.
                try:
                    from . import bridge as _bridge
                    _st = _bridge.read_state()
                    _it = (_st or {}).get("interact")
                    if _it == 1 or int((_st or {}).get("txt") or 0) > 0:
                        return True
                except Exception:
                    pass
                # Battle narration boxes are often not classified as "dialogue_box" by the
                # screen heuristic; the game bridge's dialogue text changing is a reliable
                # signal that a text box is live (each battle page creates a new writer).
                try:
                    from . import bridge as _bridge
                    st = _bridge.read_state()
                    d = str((st or {}).get("dlg") or "")
                except Exception:
                    return False
                now = time.time()
                if d and d != dlg_state["last"]:
                    dlg_state["last"] = d
                    dlg_state["t"] = now
                    return True
                # Short grace window only: the bridge's dlg text persists after a box
                # closes, so a long window kept "in_box" True at a re-readable sign and
                # the auto-advance pressed Enter again -> the sign re-opened -> infinite
                # loop.  0.35 s covers a page turn (dlg change -> next press) but not a
                # closed box.
                return bool(d) and (now - dlg_state["t"]) < 0.35

            # v20 (2026-12-24 19:3x): NEVER hold C unless the GAME says a textbox is live —
            # in the overworld C is the pause-menu button, so a false "dialogue_box" (preroof
            # black & white scene) opened the item menu.  interact==5 (menu open) -> close it
            # with x first; interact!=1 outside battle -> no live dialogue, report no_box
            # without touching C.
            try:
                from . import bridge as _bridge
                _st_now = _bridge.read_state()
            except Exception:
                _st_now = None
            _it_now = None if _st_now is None else _st_now.get("interact")
            if _it_now == 5:
                self.kbd.tap("x", hold_ms=60)
                if not self._sleep_checked(350, abort_if):
                    return False
                try:
                    _st_now = _bridge.read_state()
                except Exception:
                    _st_now = None
                _it_now = None if _st_now is None else _st_now.get("interact")
            try:
                _in_battle_now = bool(battle_ui_state(capture_window_client(win.hwnd)).get("in_battle"))
            except Exception:
                _in_battle_now = False
            # v20b (20:2x): a live obj_writer (txt>0) is a textbox even when interact stays 2
            # (post-battle cutscene: global.interact == 2 the whole ending dialogue).
            _txt_now = 0 if _st_now is None else int(_st_now.get("txt") or 0)
            if (_it_now is not None and not _in_battle_now and int(_it_now) != 1
                    and _txt_now <= 0):
                self.last_dialogue_result = {"stopped": "no_box", "presses": 0,
                                             "interact": int(_it_now),
                                             "hint": "menu" if _it_now == 5 else "no_dialogue"}
                return False

            # 2026-12-24 (user): fast-forward by HOLDING C (game: obj_writer_Draw_0 treats
            # button3_h() as automash once global.flag[10]==1) instead of tapping Enter
            # 24 times — much faster and it can never press Enter into a menu.  Fall back
            # to the Enter-tap loop only if the keyboard backend has no set_held().
            _hold_ok = hasattr(self.kbd, "set_held") and hasattr(self.kbd, "release_all")
            if _hold_ok:
                from .dialogue import advance_dialogue_hold
                self.last_dialogue_result = advance_dialogue_hold(
                    capture_fn=lambda: capture_window_client(win.hwnd),
                    kbd=self.kbd,
                    hold_key="c",
                    max_s=8.0,
                    abort_fn=(lambda: bool(abort_if())) if abort_if is not None else None,
                    textbox_fn=_textbox_live,
                    stop_fn=(lambda: _battle_block() is not None),
                )
            else:
                self.last_dialogue_result = advance_dialogue(
                    capture_fn=lambda: capture_window_client(win.hwnd),
                    kbd=self.kbd,
                    max_presses=max_presses,
                    timeout_s=8.0,
                    abort_fn=(lambda: bool(abort_if())) if abort_if is not None else None,
                    textbox_fn=_textbox_live,
                    stop_fn=(lambda: _battle_block() is not None),
                )
        elif act.type == "mash_dialogue":
            # Alternate X (finish typewriter) and Enter (advance box) for fast RPG dialogue skip
            for i in range(act.repeat):
                if _abort():
                    return False
                self.kbd.tap("x", hold_ms=45)
                if not self._sleep_checked(40, abort_if):
                    return False
                self.kbd.tap("enter", hold_ms=55)
                if i + 1 < act.repeat and not self._sleep_checked(max(60, act.wait_after_ms), abort_if):
                    return False
        else:
            raise ValueError(f"Unknown action type: {act.type}")
        if act.wait_after_ms > 0 and act.type != "wait":
            return self._sleep_checked(act.wait_after_ms, abort_if)
        return True

    def _run_direct_plan(self, orders: List[ActionStep], abort_if=None) -> bool:
        """JSON-driven battle: validate the whole turn plan, then feed the game bridge one
        direct command per actor (runtime/battle_cmd.txt) in turn order.  Returns False
        (reasons in last_battle_errors) when the plan is invalid — the model retries."""
        from . import battle_direct as bd
        from . import bridge as _bridge
        try:
            win = self.ensure_window(auto_launch=False)
            img = capture_window_client(win.hwnd)
        except Exception as exc:
            self.last_battle_errors.append(f"direct battle: 截图失败（{exc}）")
            return False
        st = battle_ui_state(img)

        # The bridge applies direct commands ONLY at the command menu (myfight==0 &&
        # bmenuno==0).  A submenu left open (e.g. FIGHT target select, bmenuno=1) used to
        # swallow the whole plan silently until the 5s "游戏没在 5s 内应用 ..." timeout
        # (2026-12-24 16:4x, King battle: Susie's FIGHT-target submenu stayed open after a
        # stray `dialogue` Enter, then `susie:defend + ralsei:defend` never applied).
        # (1) If only a submenu is open (myfight==0, bmenuno!=0), cancel it with x and
        # re-read;  (2) anything else => reject immediately with a precise reason (nothing
        # is written to battle_cmd.txt).
        for _cancel in range(3):
            if not (st.get("in_battle") and int(st.get("myfight") or 0) == 0
                    and int(st.get("bmenuno") or 0) != 0):
                break
            self.kbd.tap("x", hold_ms=90)
            time.sleep(0.55)
            img = capture_window_client(win.hwnd)
            st = battle_ui_state(img)
        if not st.get("in_battle"):
            self.last_battle_errors.append(
                "direct battle: 当前不在战斗中（battle.in_battle=false）——battle 指令没有执行；请先进入战斗菜单")
            return False
        if int(st.get("myfight") or 0) != 0 or int(st.get("bmenuno") or 0) != 0:
            if int(st.get("myfight") or 0) == 0:
                msg = (f"现在不是指令菜单（bmenuno={st.get('bmenuno')}：子菜单还开着，已尝试按 x 取消）；"
                       f"按 x 取消回指令菜单再下 battle 指令，整批未执行")
            else:
                msg = (f"现在不是指令菜单（myfight={st.get('myfight')}, bmenuno={st.get('bmenuno')}）："
                       f"攻击条/弹幕/演出中。若 phase=battle_dialogue 先用 dialogue 或 enter 推进；"
                       f"回到 myfight=0 且 bmenuno=0 的指令菜单再下 battle 指令，整批未执行")
            self.last_battle_errors.append("direct battle: " + msg)
            return False
        bs = _bridge.read_state() or {}
        srcb = bs.get("battle") or {}
        opts = st.get("options") or {}
        enemies = list(opts.get("enemies") or [])
        if not enemies:
            # bridge v15 options missing (old data.win): fall back to the hp arrays
            mhp = bs.get("mhp") or []
            mmax = bs.get("mmax") or []
            enemies = [{"slot": i, "hp": float(mhp[i]), "maxhp": float(mmax[i]) if i < len(mmax) else 0.0}
                       for i in range(len(mhp)) if float(mhp[i]) > 0]
        state = {
            # LIVE options (commands/ACTs/spells/items) from the game's own tables; the
            # validator names them in every "无该行动" rejection.
            "phase": st.get("phase"),
            "myfight": st.get("myfight"),
            "bmenuno": st.get("bmenuno"),
            "in_battle": bool(st.get("in_battle")),
            "options": opts,
            "actor": st.get("actor") or opts.get("actor"),
            "party": st.get("party") or {},
            "tp_pct": float(opts.get("tp_pct") if opts.get("tp_pct") is not None else (st.get("tp_pct") or 0.0)),
            "spareable": bool(st.get("spareable", st.get("spareable_yellow"))),
            "enemies": enemies,
        }
        order_dicts = [{"actor": a.actor, "command": a.command, "action": a.action, "target": a.target}
                       for a in orders]
        resolved, errors = bd.validate_plan(order_dicts, state)
        if errors:
            self.last_battle_errors.extend(errors)
            return False
        if str(st.get("phase")) not in ("battle_menu",):
            # validating/feeding during a dialogue or transition: the bridge applies only
            # at the command menu, so wait briefly for it, then still feed.
            pass
        seq = int(getattr(self, "_bd_seq", 0))
        if seq <= 0:
            # The game keeps `global.harness_cmd_seq` across play restarts.  A fresh harness
            # starting at 0 reused seq=1, which the bridge had already applied (a stale
            # susie:defend left from the timed-out plan) -> the very first plan was ignored
            # ("游戏没在 5s 内应用 ralsei:defend", 2026-12-24 16:5x).  Start from a
            # time-based value so a new process never collides with an applied seq.
            seq = int(time.time() * 100) % 1000000000
        for action in resolved:
            if abort_if is not None and abort_if():
                bd.clear_command()
                return False
            seq += 1
            self._bd_seq = seq
            bd.write_command(action, seq)
            oldb = (_bridge.read_state() or {}).get("battle") or {}
            old_char, old_turn, old_myf = oldb.get("char"), oldb.get("charturn"), oldb.get("myfight")
            deadline = time.time() + 5.0
            applied = False
            while time.time() < deadline:
                time.sleep(0.06)
                nb = (_bridge.read_state() or {}).get("battle") or {}
                if not nb:
                    continue
                if (nb.get("char") != old_char or nb.get("charturn") != old_turn
                        or nb.get("myfight") != old_myf or nb.get("myfight") != 0):
                    applied = True
                    break
            if not applied:
                # drop the un-applied command: otherwise the bridge applies this stale
                # command later when the actor's menu comes back (unexpected action!)
                bd.clear_command()
                self.last_battle_errors.append(
                    f"direct battle: 游戏没在 5s 内应用 {action['label']}（可能卡在子菜单/演出/对话）")
                return False
            # wait for the next actor's command menu to settle (or the turn to start executing)
            t2 = time.time() + 2.5
            while time.time() < t2:
                nb = (_bridge.read_state() or {}).get("battle") or {}
                if not nb or nb.get("myfight") != 0:
                    break
                if int(nb.get("bmenuno", 0)) == 0:
                    break
                time.sleep(0.06)
            self.last_battle_executed.append(
                f"{action['label']} -> direct ca={action['ca']} fa={action['fa']} cs={action['cs']} ct={action['ct']} tp={action['tp']} heal={action['heal']}")
        return True

    def _run_battle_order(self, act: ActionStep, abort_if=None) -> bool:
        """Validate one high-level battle intent against the live menu and drive the menu.

        Returns False when the intent is rejected (raw keys stay available as a fallback);
        the reason is stored in `last_battle_errors` for the next prompt/log.
        """
        order = {"actor": act.actor, "command": act.command, "target": act.target, "action": act.action}
        label = f"{act.actor or '?'}:{act.command or '?'}"
        try:
            win = self.ensure_window(auto_launch=False)
            img = capture_window_client(win.hwnd)
        except Exception as exc:
            self.last_battle_errors.append(f"{label}: 截图失败（{exc}）")
            return False
        state = battle_ui_state(img)
        # A previous actor's FIGHT may have entered the attack bar, or the enemy turn may be
        # showing bullets: never issue the order mid-phase.  Wait (abort-checked) for the next
        # command menu instead.
        deadline = time.time() + 20.0
        # NOTE: deliberately do NOT abort on abort_if here.  When the first actor's FIGHT
        # starts the attack bar, the reflex daemon takes over (reflex_active=True) and the
        # next actor's order must WAIT for its command menu, not be dropped.  Dropping it
        # is silent and was why "Kris FIGHT + Ralsei heal_prayer" only executed the FIGHT
        # (Ralsei never healed, 2026-12-23).  abort_if is still honoured while sending keys.
        while str(state.get("phase")) != "battle_menu" and time.time() < deadline:
            if str(state.get("phase")) == "battle_dialogue":
                # a battle textbox (Susie talking etc.) is waiting for enter: do not burn
                # 20s waiting for a menu that will not come; reject right away with a hint.
                self.last_battle_errors.append(f"{label}: 战斗中正在播对话/演出（先 enter/dialogue 推进，回到菜单再下指令）")
                return False
            d = getattr(self, "daemon", None)
            if d is not None and d.running:
                d.wait_until_actionable(timeout_s=2.0, settle_s=0.1)
            else:
                time.sleep(0.2)
            try:
                img = capture_window_client(win.hwnd)
                state = battle_ui_state(img)
            except Exception:
                break
        if abort_if is not None and abort_if():
            return False
        reason = validate_battle_order(order, state)
        if reason is not None:
            self.last_battle_errors.append(f"{label}: {reason}")
            return False
        # The command cursor wraps and may not start on FIGHT: move from the detected
        # highlighted icon (state["cursor"]) instead of assuming "left x5 clamps to FIGHT".
        #
        # CLOSED LOOP (2026-12-24): the highlight detection is flaky during menu
        # transitions (step 4653: read 4 while the actual cursor was 0 -> right x2 landed
        # on ITEM -> "Ralsei阅读了手册!" instead of the intended heal_prayer).  Move,
        # re-read the highlight, and correct until it really is on the command icon;
        # never press enter when it does not match (better to skip a turn than mis-click).
        from .battle import battle_icon_index

        target_icon = battle_icon_index(order.get("command"))
        cursor = state.get("cursor")
        aligned = target_icon is None
        for _attempt in range(4):
            if target_icon is None or cursor == target_icon:
                aligned = True
                break
            if cursor is None:
                move = ["left"] * 5 + ["right"] * int(target_icon)
            else:
                move = ["right"] * ((int(target_icon) - int(cursor)) % 5)
            for key in move:
                if abort_if is not None and abort_if():
                    return False
                self.kbd.tap(key, hold_ms=70)
                time.sleep(0.075)
            time.sleep(0.24)
            try:
                img = capture_window_client(win.hwnd)
                state = battle_ui_state(img)
                cursor = state.get("cursor")
            except Exception:
                cursor = None
        if target_icon is not None and cursor != target_icon:
            self.last_battle_errors.append(
                f"{label}: 菜单光标没对上（读到 {cursor}，目标 {target_icon}），没按 enter，避免点错（下次再试）"
            )
            return False
        # cursor is on the target icon now -> battle_order_keys returns only the rest
        # (enter / sub-menu navigation), with an empty move prefix.
        keys = battle_order_keys(order, cursor=cursor)
        if not keys:
            self.last_battle_errors.append(f"{label}: 该指令没有可执行的按键序列")
            return False
        for i, key in enumerate(keys):
            if abort_if is not None and abort_if():
                return False
            hold = 70 if key != "enter" else 80
            self.kbd.tap(key, hold_ms=hold)
            # enter needs a longer settle: it opens/confirms sub-menus and the attack bar
            time.sleep(0.34 if key == "enter" else 0.075)
        time.sleep(0.30)
        self.last_battle_executed.append(f"{label} -> {' '.join(keys)}")
        return True

    def _run_puzzle(self, act: ActionStep, abort_if=None) -> bool:
        """Run a closed-loop puzzle skill (the model only names the skill)."""
        name = (act.command or act.action or "glow_tiles").strip().lower()
        if name not in ("glow_tiles", "glow_tile", "glowtiles", "puzzle"):
            self.last_puzzle_result = {"name": name, "solved": False, "reason": "unknown puzzle skill", "attempts": 0, "elapsed_s": 0.0}
            return True
        win = self.ensure_window(auto_launch=False)
        self.last_puzzle_trace = []
        solver = GlowTileSolver(
            capture_fn=lambda: capture_window_client(win.hwnd),
            kbd=self.kbd,
            log_fn=self.last_puzzle_trace.append,
            abort_fn=(lambda: bool(abort_if())) if abort_if is not None else None,
        )
        result = solver.run(max_attempts=2)
        self.last_puzzle_result = {
            "name": "glow_tiles",
            "solved": bool(result.get("solved")),
            "attempts": result.get("attempts"),
            "elapsed_s": result.get("elapsed_s"),
            "reason": result.get("reason"),
            "trace": list(self.last_puzzle_trace)[-14:],
        }
        if result.get("solved"):
            try:
                st = detect_scene(self._last_capture_img) if getattr(self, "_last_capture_img", None) is not None else None
                tiles_total = len(st.get("tiles", [])) if st else None
            except Exception:
                tiles_total = None
            self.puzzle_solved = {"name": "glow_tiles", "tiles_total": tiles_total, "at": time.time()}
            self._save_state()
        return True

    def _run_go_to(self, act: ActionStep, abort_if=None) -> bool:
        """Local navigation skill: walk to a normalised screen point over the walkable floor."""
        from .navigate import GoToSolver

        target_obj = (act.target or "").strip() or None
        if target_obj is None:
            if act.x is None or act.y is None:
                self.last_action_errors.append("go_to 需要 x/y（0-1 的截图归一化坐标）或 target（游戏桥接里的物体名，如 obj_doorA / door / save / npc）")
                return False
            if not (0.0 <= float(act.x) <= 1.0 and 0.0 <= float(act.y) <= 1.0):
                self.last_action_errors.append(f"go_to 坐标越界: x={act.x}, y={act.y}（应在 0-1）")
                return False
        win = self.ensure_window(auto_launch=False)
        self.last_go_to_trace = []
        self._goto_active = True
        try:
            from . import bridge as _bridge

            b_before = _bridge.read_state()
        except Exception:
            b_before = None
        solver = GoToSolver(
            capture_fn=lambda: capture_window_client(win.hwnd),
            kbd=self.kbd,
            log_fn=self.last_go_to_trace.append,
            abort_fn=(lambda: bool(abort_if())) if abort_if is not None else None,
        )
        timeout = 12.0 if not act.duration_ms or act.duration_ms <= 1000 else min(30.0, act.duration_ms / 1000.0)
        res = solver.run(float(act.x or 0.0), float(act.y or 0.0), timeout_s=timeout, target_obj=target_obj)
        self.last_go_to_result = {
            "target": target_obj or f"screen({round(float(act.x), 2)},{round(float(act.y), 2)})",
            "arrived": bool(res.get("arrived")),
            "reason": res.get("reason"),
            "bridge": bool(res.get("bridge")),
            "ticks": res.get("ticks"),
            "elapsed_s": res.get("elapsed_s"),
            "path_points": res.get("path_points"),
            "snap_px": res.get("snap_px"),
            "trace": list(self.last_go_to_trace)[-10:],
        }
        try:
            from . import bridge as _bridge
            from . import room_graph as _room_graph

            b_after = _bridge.read_state()
            if b_before is not None and b_after is not None and b_before.get("room") != b_after.get("room"):
                _room_graph.add_edge(str(self.run_dir), str(b_before.get("room")), str(self.last_go_to_result.get("target") or "?"), str(b_after.get("room")))
                self._last_room = str(b_after.get("room"))
                self.last_go_to_result["room_after"] = str(b_after.get("room"))
        except Exception:
            pass
        finally:
            self._goto_active = False
        return True

    def _run_help(self, act: ActionStep, abort_if=None) -> None:
        """Ask the human/Lead for help: write runtime/help_request.json and wait for
        runtime/help_answer.txt, then append the answer to memory.md.

        The game keeps running while we wait (the battle daemon dodges in its thread); the
        Lead's reminder/inspection sees the request and answers.  Never raises.
        """
        from . import help as _help
        q = (act.target or act.action or act.command or "").strip()
        ctx: Dict[str, object] = {"step": self.step_index}
        try:
            from . import bridge as _bridge
            st = _bridge.read_state() or {}
            ctx.update({"room": st.get("room"), "plot": st.get("plot"), "player": st.get("player")})
        except Exception:
            pass
        try:
            req = _help.write_request(q, ctx, timeout_s=2400.0)
        except Exception as exc:
            self.append_memory("[harness] 求助信号写入失败: %s" % exc)
            return
        self.append_memory("[harness] 已发出求助（%s）→ 等待外部（Lead）回复；回复会出现在 memory 里。"
                           % (req.get("id"),))
        try:
            ans = _help.wait_for_answer(req, timeout_s=float(req.get("wait_timeout_s") or 2400.0),
                                        poll_s=2.0, log_fn=self.append_memory)
        except Exception:
            ans = None
        try:
            _help.mark_answered(req, ans)
        except Exception:
            pass
        if ans:
            self.append_memory("[harness] 求助回复: " + ans.replace("\n", " / ")[:1500] + " → 按这个来")
            self.last_help_result = {"answered": True, "answer": ans[:2000]}
        else:
            self.append_memory("[harness] 求助超时（没人回复）→ 别等，自己换个思路继续")
            self.last_help_result = {"answered": False}

    def execute_actions(self, actions: List[ActionStep], auto_focus: bool = True, abort_if=None) -> List[Dict[str, Any]]:
        """Send `actions` to the game.

        `abort_if` is polled between and during actions (waits/holds are sliced); when it
        returns True the remaining actions are dropped and `last_actions_aborted` is set.
        The agent loop passes the battle daemon's `reflex_active` so a stale menu decision
        can never fight the real-time dodge/attack reflex.

        `battle` actions are high-level intents validated against the live screen; the first
        rejected intent stops the list and is reported in `last_battle_errors`.
        """
        if auto_focus:
            self.focus()
        executed: List[Dict[str, Any]] = []
        self.last_actions_aborted = False
        self.last_battle_errors = []
        self.last_battle_executed = []
        self.last_puzzle_result = None
        self.last_action_errors = []
        self.last_dialogue_result = None
        self.last_go_to_result = None
        try:
            # JSON-driven battle ("direct mode"): validate the WHOLE turn plan once
            # (commands/spells/targets + total TP cost) and feed the game bridge one
            # direct command per actor.  An invalid plan rejects the whole decision with
            # reasons in last_battle_errors (no cursor keys are ever pressed).
            battle_acts = [a for a in actions if a.type == "battle"]
            if battle_acts:
                if not self._run_direct_plan(battle_acts, abort_if):
                    return executed
                for a in battle_acts:
                    executed.append(a.to_dict())
            for act in actions:
                if act.type == "help":
                    self._run_help(act, abort_if)
                    executed.append(act.to_dict())
                    continue
                if act.type == "battle":
                    continue  # already executed as a validated direct plan above
                if act.type == "puzzle":
                    self._run_puzzle(act, abort_if)
                    executed.append(act.to_dict())
                    break
                if act.type == "go_to":
                    if not self._run_go_to(act, abort_if):
                        break
                    executed.append(act.to_dict())
                    break
                if not self._run_action(act, abort_if):
                    if not self.last_action_errors:
                        self.last_actions_aborted = True
                    break
                executed.append(act.to_dict())
        finally:
            self.kbd.release_all()

        self.last_actions = (self.last_actions + executed)[-12:]
        self._save_state()
        return executed

    def append_log(self, obs: Observation, decision: Optional[AgentDecision] = None, extra: Optional[Dict[str, Any]] = None) -> None:
        entry: Dict[str, Any] = {"obs": obs.to_dict()}
        if decision is not None:
            entry["decision"] = decision.to_dict()
        if extra:
            entry["extra"] = extra
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def run_reflex_if_battle(self, max_duration_s: float = 14.0) -> Dict[str, object]:
        win = self.ensure_window(auto_launch=False)
        return run_battle_reflex(
            hwnd=win.hwnd,
            kbd=self.kbd,
            max_duration_s=max_duration_s,
            log_fn=self.append_memory,
        )

    def start_battle_daemon(self) -> BattleReflexDaemon:
        """Start the background reflex thread (dodges/timing even while the LLM is thinking)."""
        win = self.ensure_window(auto_launch=False)
        self._focus_game(win.hwnd)
        if self.daemon is None or not self.daemon.running:
            self.daemon = BattleReflexDaemon(
                hwnd=win.hwnd,
                kbd=self.kbd,
                log_fn=self.append_memory,
                title_substring=self.title_substring,
                focus_fn=self._focus_game,
                busy_fn=lambda: self._goto_active,
            )
            self.daemon.start()
        return self.daemon

    def stop_battle_daemon(self) -> None:
        if self.daemon is not None:
            self.daemon.stop()
            self.daemon = None

    def read_memory(self, max_lines: int = 20) -> str:
        if not self.memory_path.exists():
            return ""
        lines = self.memory_path.read_text(encoding="utf-8").splitlines()
        if max_lines > 0 and len(lines) > max_lines:
            lines = lines[-max_lines:]
        return "\n".join(lines)

    def append_memory(self, note: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self.memory_path.open("a", encoding="utf-8") as f:
            f.write(f"- [{ts} step {self.step_index}] {note.strip()}\n")

    @staticmethod
    def _death_prompt(dlg: str) -> bool:
        """True for the game-over retry prompt (是/否) rather than an ending text page.
        The game uses several phrasings: 你还想再试一次吗？ / 你还想坚持下去吗？"""
        compact = (dlg or "").replace(" ", "").replace("\u3000", "").replace("\n", "")
        return ("还想" in compact and "吗" in compact)

    def rescue_death_screen(self, max_presses: int = 40, budget_s: float = 45.0) -> bool:
        """PLACE_FAILURE (game over) screen.  Source-based: the bridge exposes
        DEVICE_FAILURE.EVENT, global.choice and DEVICE_CHOICE.CURX.  The prompt (DEVICE_CHOICE
        exists, EVENT 4/5) starts with CURX=-1 (heart in the middle): LEFT -> CURX=0 (是),
        ENTER -> global.choice=0 -> retry/reload.  EVENT 6-11 is the automatic retry path
        (text, fade, scr_tempload) and needs no input; text pages (EVENT 0-3) advance with
        ENTER.  Falls back to the dialogue-text heuristic when the bridge has no death line."""
        from . import bridge as _b

        t0 = time.time()
        pressed = 0
        self.last_death_gave_up = False
        while pressed < max_presses and time.time() - t0 < budget_s:
            st = _b.read_state()
            room = str((st or {}).get("room") or "")
            if room != "PLACE_FAILURE":
                return True
            dlg = str((st or {}).get("dlg") or "")
            death = (st or {}).get("death")
            try:
                if death is not None:
                    ev = int(death.get("event", 0))
                    curx = int(death.get("curx", -9))
                    choice = int(death.get("choice", -1))
                    if choice == 1 and ev >= 26:
                        # 否 (give up) was already confirmed: the give-up ending is running
                        # (EVENT 26->27->28) and the game closes itself.  No keypress can
                        # bring the retry prompt back; report it so the caller can stop
                        # cleanly and relaunch instead of pressing through the ending.
                        self.last_death_gave_up = True
                        return False
                    if bool(death.get("prompt")) or ev == 5:
                        if curx == 0:
                            self.kbd.tap("enter", 100)   # 是 already selected -> confirm
                        else:
                            self.kbd.tap("left", 90)     # middle / 否 -> move the heart to 是
                            time.sleep(0.25)
                            self.kbd.tap("enter", 100)
                        time.sleep(0.75)
                    elif 6 <= ev <= 11:
                        time.sleep(0.4)              # automatic retry/reload path
                    else:
                        self.kbd.tap("enter", 100)   # ending text page
                        time.sleep(0.45)
                elif self._death_prompt(dlg):
                    self.kbd.tap("left", 90)
                    time.sleep(0.25)
                    self.kbd.tap("enter", 100)
                    time.sleep(0.75)
                else:
                    self.kbd.tap("enter", 100)
                    time.sleep(0.45)
            except Exception:
                pass
            pressed += 1
        st = _b.read_state()
        return bool(st) and str((st or {}).get("room") or "") != "PLACE_FAILURE"

    def sweep_through(
        self,
        primary_dir: str,
        nudge_ms: int = 75,
        push_ms: int = 550,
        max_offsets: int = 6,
        motion_threshold: float = 8.0,
    ) -> tuple[Observation, bool]:
        """General narrow-opening passer for 2D top-down games.

        Probes `primary_dir`, and if blocked (motion_score < motion_threshold),
        performs expanding perpendicular micro-sweeps (+1, -2, +3, ...) while
        pushing into `primary_dir` until the character passes through the opening.
        """
        primary_dir = primary_dir.lower()
        if primary_dir in ("up", "down"):
            perp_pos, perp_neg = "right", "left"
        else:
            perp_pos, perp_neg = "down", "up"

        # 1. Try straight ahead first
        self.capture(save=False)  # baseline immediately before push
        self.execute_actions([ActionStep(type="hold", keys=[primary_dir], duration_ms=push_ms, wait_after_ms=150)], auto_focus=True)
        obs, _ = self.capture(save=True)
        self.append_log(obs, extra={"sweep": {"dir": primary_dir, "attempt": 0}})
        if obs.motion_score >= motion_threshold or obs.screen_hint in ("large_transition", "dialogue_box"):
            return obs, True

        # 2. Expanding lateral sweep: right 1, left 2, right 3, left 4, ...
        for i in range(1, max_offsets + 1):
            side = perp_pos if (i % 2 == 1) else perp_neg
            steps = i
            self.execute_actions(
                [ActionStep(type="hold", keys=[side], duration_ms=nudge_ms * steps, wait_after_ms=80)],
                auto_focus=True,
            )
            # Capture baseline AFTER lateral nudge so camera scroll doesn't cause false positive
            self.capture(save=False)
            self.execute_actions(
                [ActionStep(type="hold", keys=[primary_dir], duration_ms=push_ms, wait_after_ms=150)],
                auto_focus=True,
            )
            obs, _ = self.capture(save=True)
            self.append_log(obs, extra={"sweep": {"dir": primary_dir, "side": side, "steps": steps, "attempt": i}})
            if obs.motion_score >= motion_threshold or obs.screen_hint in ("large_transition", "dialogue_box"):
                return obs, True

        return obs, False

    def linear_sweep_through(
        self,
        primary_dir: str,
        scan_dir: str,
        step_ms: int = 35,
        push_ms: int = 350,
        max_steps: int = 20,
        motion_threshold: float = 12.0,
    ) -> tuple[Observation, bool]:
        """Monotonic micro-sweep along `scan_dir` to hit ultra-tight 1-2px openings.

        Unlike `sweep_through` (expanding bidirectional), this marches linearly
        in tiny `step_ms` increments (e.g. 35ms) and captures a fresh baseline
        before every `primary_dir` push so camera scroll never causes false positives.
        """
        primary_dir = primary_dir.lower()
        scan_dir = scan_dir.lower()
        obs: Optional[Observation] = None
        for i in range(max_steps):
            self.execute_actions([ActionStep(type="hold", keys=[scan_dir], duration_ms=step_ms, wait_after_ms=50)], auto_focus=True)
            self.capture(save=False)  # fresh baseline right before push
            self.execute_actions([ActionStep(type="hold", keys=[primary_dir], duration_ms=push_ms, wait_after_ms=50)], auto_focus=True)
            obs, _ = self.capture(save=False)
            if obs.motion_score >= motion_threshold or obs.screen_hint in ("large_transition", "dialogue_box"):
                obs_saved, _ = self.capture(save=True)
                self.append_log(obs_saved, extra={"linear_sweep": {"primary": primary_dir, "scan": scan_dir, "step": i}})
                return obs_saved, True
        obs_saved, _ = self.capture(save=True)
        self.append_log(obs_saved, extra={"linear_sweep": {"primary": primary_dir, "scan": scan_dir, "step": max_steps, "passed": False}})
        return obs_saved, False

    def step_with_actions(
        self,
        actions: List[ActionStep],
        settle_ms: int = 220,
        note: Optional[str] = None,
    ) -> Observation:
        executed = self.execute_actions(actions, auto_focus=True)
        if settle_ms > 0:
            time.sleep(settle_ms / 1000.0)
        obs, _ = self.capture(save=True)
        if note:
            self.append_memory(note)
        self.append_log(obs, extra={"executed": executed, "note": note})
        return obs
