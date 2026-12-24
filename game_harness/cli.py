from __future__ import annotations

import argparse
import atexit
import json
import os
import sys
import threading
import time
from typing import List

from . import bridge
from .adapters import DSHSubagentAdapter, LLMCancelled, OpenAICompatibleAdapter
from .harness import DEFAULT_EXE, GameHarness
from .schema import ActionStep


def _parse_actions_arg(raw: str) -> List[ActionStep]:
    data = json.loads(raw)
    if isinstance(data, dict):
        data = [data]
    return [ActionStep.from_dict(item) for item in data]


def _parse_dsl_seq(spec: str) -> List[ActionStep]:
    """Parse concise PowerShell-friendly action DSL:
    Examples:
      tap:enter,wait:500
      hold:right:700,tap:enter
      combo:x+right:600
      confirm:4:250
    """
    steps: List[ActionStep] = []
    for token in [t.strip() for t in spec.split(",") if t.strip()]:
        parts = token.split(":")
        kind = parts[0].lower()
        if kind == "wait":
            dur = int(parts[1]) if len(parts) > 1 else 500
            steps.append(ActionStep(type="wait", duration_ms=dur, wait_after_ms=0))
        elif kind == "tap":
            key = parts[1] if len(parts) > 1 else "enter"
            rep = int(parts[2]) if len(parts) > 2 else 1
            wait_ms = int(parts[3]) if len(parts) > 3 else 180
            steps.append(ActionStep(type="tap", keys=[key], duration_ms=90, repeat=rep, wait_after_ms=wait_ms))
        elif kind == "hold":
            key = parts[1] if len(parts) > 1 else "right"
            dur = int(parts[2]) if len(parts) > 2 else 450
            wait_ms = int(parts[3]) if len(parts) > 3 else 120
            steps.append(ActionStep(type="hold", keys=[key], duration_ms=dur, wait_after_ms=wait_ms))
        elif kind == "combo":
            keys = [k for k in (parts[1].split("+") if len(parts) > 1 else []) if k]
            dur = int(parts[2]) if len(parts) > 2 else 450
            wait_ms = int(parts[3]) if len(parts) > 3 else 120
            steps.append(ActionStep(type="combo", keys=keys, duration_ms=dur, wait_after_ms=wait_ms))
        elif kind == "confirm":
            rep = int(parts[1]) if len(parts) > 1 else 1
            wait_ms = int(parts[2]) if len(parts) > 2 else 220
            steps.append(ActionStep(type="confirm_text", keys=["enter"], duration_ms=80, repeat=rep, wait_after_ms=wait_ms))
        elif kind == "mash":
            rep = int(parts[1]) if len(parts) > 1 else 6
            wait_ms = int(parts[2]) if len(parts) > 2 else 90
            steps.append(ActionStep(type="mash_dialogue", keys=["x", "enter"], duration_ms=60, repeat=rep, wait_after_ms=wait_ms))
        else:
            raise ValueError(f"Unknown DSL action '{kind}' in '{token}'")
    return steps


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="General DELTARUNE / Windows game AI harness CLI")
    parser.add_argument("--run-id", default=None, help="Run directory name under game_harness/runs/")
    parser.add_argument("--title", default="DELTARUNE", help="Window title substring")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_launch = sub.add_parser("launch", help="Launch DELTARUNE if not running")
    p_launch.add_argument("--exe", default=DEFAULT_EXE)
    p_launch.add_argument("--wait", type=float, default=15.0)

    sub.add_parser("status", help="Show game window status and current harness state")
    sub.add_parser("focus", help="Bring game window to foreground")
    sub.add_parser("capture", help="Capture and analyze current game frame")

    p_step = sub.add_parser("step", help="Execute JSON action list, wait, capture new frame")
    p_step.add_argument("actions_json", nargs="?", default=None, help="JSON object or list of ActionStep dicts")
    p_step.add_argument("--actions-file", default=None, help="Path to JSON file containing actions")
    p_step.add_argument("--settle-ms", type=int, default=220)
    p_step.add_argument("--note", default=None)

    p_seq = sub.add_parser("seq", help="Execute concise DSL sequence (PowerShell-safe), e.g. hold:right:600,tap:enter")
    p_seq.add_argument("spec")
    p_seq.add_argument("--settle-ms", type=int, default=220)
    p_seq.add_argument("--note", default=None)

    p_sweep = sub.add_parser("sweep", help="Narrow-opening lateral sweep passer, e.g. sweep down")
    p_sweep.add_argument("direction", choices=["up", "down", "left", "right"])
    p_sweep.add_argument("--nudge-ms", type=int, default=75)
    p_sweep.add_argument("--push-ms", type=int, default=550)
    p_sweep.add_argument("--max-offsets", type=int, default=6)
    p_sweep.add_argument("--threshold", type=float, default=8.0)

    p_lsweep = sub.add_parser("linear-sweep", help="Monotonic micro-sweep for ultra-tight 1-2px openings")
    p_lsweep.add_argument("primary_dir", choices=["up", "down", "left", "right"])
    p_lsweep.add_argument("scan_dir", choices=["up", "down", "left", "right"])
    p_lsweep.add_argument("--step-ms", type=int, default=35)
    p_lsweep.add_argument("--push-ms", type=int, default=350)
    p_lsweep.add_argument("--max-steps", type=int, default=20)
    p_lsweep.add_argument("--threshold", type=float, default=12.0)

    p_hold = sub.add_parser("hold", help="Hold a single key for duration_ms and capture")
    p_hold.add_argument("key")
    p_hold.add_argument("duration_ms", type=int, nargs="?", default=450)
    p_hold.add_argument("--settle-ms", type=int, default=200)

    p_tap = sub.add_parser("tap", help="Tap a key repeat times and capture")
    p_tap.add_argument("key")
    p_tap.add_argument("--repeat", type=int, default=1)
    p_tap.add_argument("--wait-ms", type=int, default=220)
    p_tap.add_argument("--settle-ms", type=int, default=220)

    p_mem = sub.add_parser("memory", help="Read or append to run memory.md")
    p_mem.add_argument("--add", default=None)

    p_run = sub.add_parser("run-agent", help="Run autonomous agent loop with OpenAI-compat or DSH adapter")
    p_run.add_argument("--adapter", choices=["openai", "dsh"], required=True)
    p_run.add_argument("--goal", default="Play DELTARUNE Chapter 1 from a new save.")
    p_run.add_argument("--steps", type=int, default=5)
    p_run.add_argument("--provider", default=None, help="DSH provider (e.g. deepseek-official)")
    p_run.add_argument("--model", default=None, help="Model ID")
    p_run.add_argument("--max-tokens", type=int, default=None, help="max_tokens for the LLM request (reasoning models such as local qwen4-35b-a3b need ~2048+)")
    p_run.add_argument("--llm-timeout", type=int, default=90, help="LLM HTTP read timeout (s); qwen4-35b-a3b can be slow")
    p_run.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None, help="reasoning_effort hint for thinking models (e.g. low to save cost)")
    p_run.add_argument("--session-id", default=None, help="Reuse an existing DSH session ID")
    p_run.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.deepseek.com/v1"))
    p_run.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    p_run.add_argument("--fallback-base-url", default=None, help="Optional second endpoint tried when the primary LLM call fails")
    p_run.add_argument("--fallback-api-key", default="")
    p_run.add_argument("--fallback-model", default=None)
    p_run.add_argument("--no-vision", action="store_true")
    p_run.add_argument(
        "--save-frames",
        choices=["all", "review", "none"],
        default="review",
        help="Image storage policy: all=every step, review=key moments only (default), none=memory only",
    )
    p_run.add_argument(
        "--save-every",
        type=int,
        default=20,
        help="When --save-frames=review, also save a checkpoint frame every N steps",
    )
    p_run.add_argument(
        "--loop-delay",
        type=float,
        default=0.25,
        help="Seconds to pause between agent turns",
    )
    p_run.add_argument(
        "--battle-reflex",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run the background battle reflex (attack timing + bullet dodging) alongside the LLM",
    )
    p_run.add_argument(
        "--reflex-wait",
        type=float,
        default=90.0,
        help="Seconds to wait for an enemy turn (dodge/attack phase) to end before asking the LLM",
    )

    p_reflex = sub.add_parser("reflex", help="Run the background battle reflex alone (manual test, no LLM)")
    p_reflex.add_argument("--seconds", type=float, default=20.0)

    p_goto = sub.add_parser("go-to", help="Walk to a normalised screen point over the walkable floor (no LLM)")
    p_goto.add_argument("--x", type=float)
    p_goto.add_argument("--y", type=float)
    p_goto.add_argument("--target", default=None, help="Object name or keyword from the game bridge (door / save / npc / obj_doorA)")
    p_goto.add_argument("--timeout", type=float, default=12.0)

    p_puzzle = sub.add_parser("puzzle", help="Closed-loop glow-tile puzzle solver (manual test, no LLM)")
    p_puzzle.add_argument("--max-attempts", type=int, default=2)
    p_puzzle.add_argument("--dry-run", action="store_true", help="Only print what would be pressed")

    args = parser.parse_args(argv)
    harness = GameHarness(title_substring=args.title, run_id=args.run_id)
    # Every command focuses the game (and switches its input language away from an IME);
    # give the user's layout back when the process exits.
    atexit.register(harness.restore_input_layout)

    if args.cmd == "launch":
        harness.exe_path = args.exe
        win = harness.ensure_window(auto_launch=True, wait_s=args.wait)
        print(json.dumps({"ok": True, "run_id": harness.run_id, "window": win.__dict__}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "status":
        win = harness.get_window()
        print(
            json.dumps(
                {
                    "ok": True,
                    "run_id": harness.run_id,
                    "step_index": harness.step_index,
                    "last_frame_path": harness.last_frame_path,
                    "window": win.__dict__ if win else None,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if args.cmd == "focus":
        win = harness.focus()
        print(json.dumps({"ok": True, "window": win.__dict__}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "capture":
        obs, _ = harness.capture(save=True)
        harness.append_log(obs)
        print(json.dumps(obs.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "step":
        if args.actions_file:
            with open(args.actions_file, "r", encoding="utf-8") as f:
                actions = _parse_actions_arg(f.read())
        elif args.actions_json:
            actions = _parse_actions_arg(args.actions_json)
        else:
            raise RuntimeError("Provide either actions_json or --actions-file")
        obs = harness.step_with_actions(actions, settle_ms=args.settle_ms, note=args.note)
        print(json.dumps(obs.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "seq":
        actions = _parse_dsl_seq(args.spec)
        obs = harness.step_with_actions(actions, settle_ms=args.settle_ms, note=args.note)
        print(json.dumps(obs.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "sweep":
        obs, passed = harness.sweep_through(
            primary_dir=args.direction,
            nudge_ms=args.nudge_ms,
            push_ms=args.push_ms,
            max_offsets=args.max_offsets,
            motion_threshold=args.threshold,
        )
        out = obs.to_dict()
        out["sweep_passed"] = passed
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "linear-sweep":
        obs, passed = harness.linear_sweep_through(
            primary_dir=args.primary_dir,
            scan_dir=args.scan_dir,
            step_ms=args.step_ms,
            push_ms=args.push_ms,
            max_steps=args.max_steps,
            motion_threshold=args.threshold,
        )
        out = obs.to_dict()
        out["sweep_passed"] = passed
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "hold":
        act = ActionStep(type="hold", keys=[args.key], duration_ms=args.duration_ms, wait_after_ms=80)
        obs = harness.step_with_actions([act], settle_ms=args.settle_ms)
        print(json.dumps(obs.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "tap":
        act = ActionStep(type="tap", keys=[args.key], duration_ms=90, wait_after_ms=args.wait_ms, repeat=args.repeat)
        obs = harness.step_with_actions([act], settle_ms=args.settle_ms)
        print(json.dumps(obs.to_dict(), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "memory":
        if args.add:
            harness.append_memory(args.add)
        print(harness.read_memory())
        return 0

    if args.cmd == "run-agent":
        if args.adapter == "openai":
            if not args.api_key:
                raise RuntimeError("Missing --api-key (or OPENAI_API_KEY env var).")
            adapter = OpenAICompatibleAdapter(
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model or "deepseek-chat",
                use_vision=not args.no_vision,
                max_tokens=args.max_tokens,
                timeout_s=args.llm_timeout,
                reasoning_effort=args.reasoning_effort,
            )
        else:
            adapter = DSHSubagentAdapter(
                provider=args.provider,
                model=args.model,
                session_id=args.session_id,
                cwd=os.getcwd(),
                reasoning_effort=args.reasoning_effort,
                timeout_ms=max(60, int(args.llm_timeout)) * 1000,
            )
        fallback = None
        if args.fallback_base_url:
            if not args.fallback_api_key:
                raise RuntimeError("Missing --fallback-api-key for the fallback endpoint.")
            fallback = OpenAICompatibleAdapter(
                base_url=args.fallback_base_url,
                api_key=args.fallback_api_key,
                model=args.fallback_model or args.model or "deepseek-chat",
                use_vision=not args.no_vision,
        max_tokens=args.max_tokens,
                timeout_s=args.llm_timeout,
            )
        stuck_streak = 0
        # The reflex runs in its own thread for the whole session: the LLM turn takes
        # 5-30s and the game does not pause, so dodging must not wait for the next turn.
        daemon = harness.start_battle_daemon() if args.battle_reflex else None
        prev_in_battle = False

        # ---------- story helpers (user request 2026-12-24 20:3x) --------------------
        def _story_kind(st):
            """dialogue / cutscene / battle / menu / free from the game's own state."""
            if st is None:
                return "unknown"
            it = int(st.get("interact") or 0)
            txt = int(st.get("txt") or 0)
            bs = st.get("battle") or {}
            myf = bs.get("myfight")
            in_battle = myf is not None and -1 <= int(myf) <= 6
            if in_battle:
                return "dialogue" if (txt > 0 or it == 1) else "battle"
            if it == 5:
                return "menu"
            if txt > 0 or it == 1:
                return "dialogue"
            if it in (2, 3, 6):
                return "cutscene"
            return "free"

        def story_pass(obs, img, max_idle_s=18.0):
            """Auto-advance dialogues / wait out a cutscene until the story is over.

            Dialogue boxes are fast-forwarded by holding C (auto_advance_dialogue).  A
            cutscene without a textbox is waited out (poll 0.12 s); the next textbox is
            picked up the moment it appears.  The full dialogue text is written to memory
            and obs.extra.dialogue by capture(), so the next model turn gets the whole
            story.  Returns (obs, img, kind): free / menu / battle / choice / cutscene_idle.
            """
            idle_from = None
            for _ in range(3000):
                try:
                    st = bridge.read_state()
                except Exception:
                    st = None
                kind = _story_kind(st)
                if kind == "battle":
                    return obs, img, "battle"
                if kind in ("free", "menu", "unknown"):
                    if obs.screen_hint == "choice_prompt":
                        return obs, img, "choice"
                    return obs, img, kind
                if kind == "dialogue":
                    if obs.screen_hint == "choice_prompt":
                        return obs, img, "choice"
                    try:
                        res = harness.auto_advance_dialogue(max_s=10.0)
                    except Exception as exc:
                        harness.append_memory("[harness] 自动推进对话失败: %s" % (str(exc)[:160],))
                        res = {}
                    obs, img = harness.capture(save=(args.save_frames == "all"))
                    idle_from = time.time()
                    if str((res or {}).get("stopped") or "") == "choice" or obs.screen_hint == "choice_prompt":
                        return obs, img, "choice"
                    continue
                # kind == "cutscene": wait for the next textbox / the end of the scene
                now = time.time()
                if idle_from is None:
                    idle_from = now
                if obs.screen_hint == "choice_prompt":
                    return obs, img, "choice"
                if now - idle_from > max_idle_s:
                    return obs, img, "cutscene_idle"
                time.sleep(0.12)
            return obs, img, "timeout"

        def decide_interruptible(adapter_, obs_, img_):
            """Run adapter_.decide in a thread; if a dialogue / cutscene starts while the
            model is thinking, CANCEL it and return (None, 'interrupted').  The stale
            thought is discarded: no memory_update, no actions, no logged decision."""
            box = {}

            def _work():
                try:
                    box["decision"] = adapter_.decide(obs_, img_, harness.read_memory(), args.goal)
                except Exception as exc:
                    box["error"] = exc

            th = threading.Thread(target=_work, daemon=True)
            th.start()
            while th.is_alive():
                th.join(timeout=0.2)
                if not th.is_alive():
                    break
                try:
                    st = bridge.read_state()
                except Exception:
                    st = None
                if _story_kind(st) in ("dialogue", "cutscene"):
                    ce = getattr(adapter_, "cancel_event", None)
                    if ce is not None:
                        try:
                            ce.set()
                        except Exception:
                            pass
                    th.join(timeout=0.3)
                    return None, "interrupted"
            if "error" in box:
                raise box["error"]
            return box.get("decision"), "ok"

        try:
            for i in range(args.steps):
                if daemon is not None:
                    daemon.wait_until_actionable(timeout_s=args.reflex_wait, settle_s=0.3)
                # the game may have exited (e.g. the give-up ending) while the reflex/LLM
                # was busy: fail loudly with a recoverable marker instead of a traceback
                try:
                    alive = harness.get_window() is not None
                except Exception:
                    alive = False
                if not alive:
                    harness.append_memory("[harness] DELTARUNE 窗口消失（游戏已退出）→ 需要重新启动游戏并读档 (relaunch)")
                    print(json.dumps({"fatal": "game_window_lost", "loop": i + 1, "step_index": harness.step_index}, ensure_ascii=False), flush=True)
                    return 2
                obs, img = harness.capture(save=(args.save_frames == "all"))

                # ---------- game-over screen auto rescue (PLACE_FAILURE) ----------
                # The retry prompt's heart sits in the middle: enter does nothing; LEFT
                # picks 是, then enter reloads the last save.  Handle it in the harness so
                # slow/weak models cannot get stuck on the yes/no prompt.
                rescue_happened = False
                try:
                    if str((obs.extra.get("room") or {}).get("room") or "") == "PLACE_FAILURE":
                        rescue_happened = True
                        harness.append_memory("[harness] 死亡界面自动处理：推进文本 → 在『你还想再试一次吗？』按 left 选『是』+ enter 重试")
                        print(json.dumps({"loop": i + 1, "step_index": obs.step_index, "death_rescue": True}, ensure_ascii=False), flush=True)
                        if harness.rescue_death_screen():
                            obs, img = harness.capture(save=(args.save_frames == "all"))
                        elif getattr(harness, "last_death_gave_up", False):
                            # 否 was already confirmed (stale keys hit the prompt): the
                            # give-up ending is playing and the game is about to exit.
                            print(json.dumps({"fatal": "death_give_up", "loop": i + 1, "step_index": obs.step_index}, ensure_ascii=False), flush=True)
                            return 3
                except Exception as exc:
                    harness.append_memory(f"[harness] 死亡界面自动处理失败: {type(exc).__name__}: {exc}"[:200])

                # ---------- battle victory summary ----------
                # When a battle ends, the "你胜利了！" summary stays on screen and ignores
                # movement keys until ENTER dismisses it (screen_hint stays sparse_dark_ui, so
                # go_to just reports stuck/path_points 0 — the recurring "sticky spot after a
                # battle").  Press enter once here so the next model action can move again.
                try:
                    cur_in = bool(((obs.extra.get("battle") or {}).get("in_battle")))
                    if (prev_in_battle and not cur_in and not rescue_happened
                            and str((obs.extra.get("room") or {}).get("room") or "") not in ("", "PLACE_FAILURE")):
                        harness.kbd.tap("enter", 90)
                        time.sleep(0.45)
                        obs, img = harness.capture(save=(args.save_frames == "all"))
                        harness.append_memory("[harness] 战斗胜利结算画面 → 自动按 enter 关闭")
                    prev_in_battle = cur_in
                except Exception:
                    pass

                # ---------- story gate: auto-advance dialogues, wait out cutscenes --------
                # User request 2026-12-24 20:3x: while the story is playing (textbox live OR
                # cutscene state) the harness holds C / waits until the whole story is over;
                # the model is only activated afterwards and receives the complete dialogue
                # text (memory 对话/文本 + obs.extra.dialogue + dialogue.md).
                try:
                    obs, img, _story_stop = story_pass(obs, img)
                except Exception as exc:
                    harness.append_memory("[harness] 剧情处理失败: %s" % (str(exc)[:160],))

                if obs.screen_hint == "static" or obs.motion_score < 1.0:
                    stuck_streak += 1
                else:
                    stuck_streak = 0

                # Always keep a single rolling latest.png only when review/all is enabled
                if args.save_frames == "review" and harness.should_save_frame(
                    obs, save_mode="review", save_every=args.save_every, stuck_streak=stuck_streak
                ):
                    harness.save_frame_image(img, obs)
                elif args.save_frames != "all":
                    obs.image_path = f"<memory:step_{obs.step_index:04d}>"

                # Never spend an LLM turn during the attack bar / bullet phase: the reflex
                # owns the game there.  The wait above can race (the phase may start between
                # its return and this capture), so re-check before calling the model.
                try:
                    bphase = str((obs.extra.get("battle") or {}).get("phase") or "")
                    if (daemon is not None and daemon.reflex_active()) or bphase in ("attack_bar", "dodge_box"):
                        continue
                except Exception:
                    pass

                # A model endpoint timeout must not kill the session: the game keeps
                # running (and the reflex keeps dodging), so just retry on the next turn.
                # 20:3x: the decide runs in a thread; if a dialogue / cutscene starts while
                # the model is thinking, it is CANCELLED and its stale thought is discarded
                # (no memory_update, no actions, no logged decision) — then the story is
                # auto-advanced and the model is reactivated with the full story text.
                llm_note = ""
                decision = None
                _interrupted = False
                try:
                    try:
                        adapter.cancel_event = threading.Event()
                    except Exception:
                        pass
                    decision, _dst = decide_interruptible(adapter, obs, img)
                    if _dst == "interrupted":
                        _interrupted = True
                except LLMCancelled:
                    _interrupted = True
                except Exception as exc:  # network / endpoint errors
                    primary_err = f"{type(exc).__name__}: {exc}"[:220]
                    decision = None
                    if fallback is not None:
                        try:
                            try:
                                fallback.cancel_event = threading.Event()
                            except Exception:
                                pass
                            decision, _dst = decide_interruptible(fallback, obs, img)
                            if _dst == "interrupted":
                                _interrupted = True
                                decision = None
                            else:
                                llm_note = f"fallback used (primary: {primary_err})"
                        except LLMCancelled:
                            _interrupted = True
                            decision = None
                        except Exception as exc2:
                            err = f"primary {primary_err}; fallback {type(exc2).__name__}: {exc2}"[:320]
                    else:
                        err = primary_err[:300]
                    if not _interrupted and decision is None:
                        harness.append_log(obs, extra={"llm_error": err, "battle_reflex": daemon.snapshot() if daemon else None})
                        print(
                            json.dumps({"loop": i + 1, "step_index": obs.step_index, "llm_error": err}, ensure_ascii=False),
                            flush=True,
                        )
                        time.sleep(2.0)
                        continue
                if _interrupted:
                    # do NOT add the stale thought to the model's context (user request)
                    harness.append_memory("[harness] 剧情开始 → 打断模型思考，丢弃本次决策（不写入上下文）；剧情播完后重新激活")
                    continue
                if decision.memory_update:
                    harness.append_memory(decision.memory_update)

                # A decision made on a menu frame is stale once the enemy turn began
                # while the model was thinking: drop it instead of fighting the reflex.
                dropped = daemon is not None and daemon.reflex_active()
                # ...and if the game moved on to the game-over screen (PLACE_FAILURE) while
                # the model was thinking, its raw keys must NOT be sent at all: on the
                # retry prompt RIGHT+ENTER selects 否 (give up) and ends the run.  (Live
                # 2026-12-23: model planned ITEM-menu taps while Kris died; the taps hit
                # the death prompt -> 否 -> ending -> game exited.)  Drop it; the next
                # loop iteration runs the death rescue.
                if not dropped:
                    try:
                        live = bridge.read_state()
                    except Exception:
                        live = None
                    if str((live or {}).get("room") or "") == "PLACE_FAILURE":
                        dropped = True
                        harness.append_memory(
                            "[harness] 模型思考期间进入死亡界面 → 丢弃过期行动（否则 right+enter 会在死亡提示上选到『否』）"
                        )
                executed = []
                if not dropped:
                    try:
                        alive = harness.get_window() is not None
                    except Exception:
                        alive = False
                    if not alive:
                        harness.append_memory("[harness] DELTARUNE 窗口消失（游戏已退出）→ 需要重新启动游戏并读档 (relaunch)")
                        print(json.dumps({"fatal": "game_window_lost", "loop": i + 1, "step_index": harness.step_index}, ensure_ascii=False), flush=True)
                        return 2
                    executed = harness.execute_actions(
                        decision.actions,
                        auto_focus=True,
                        abort_if=(daemon.reflex_active if daemon is not None else None),
                    )
                reflex = daemon.snapshot() if daemon is not None else None
                battle_errors = list(getattr(harness, "last_battle_errors", []) or [])
                battle_executed = list(getattr(harness, "last_battle_executed", []) or [])
                action_errors = list(getattr(harness, "last_action_errors", []) or [])
                if action_errors:
                    harness.append_memory("[harness] 动作被拒绝（未执行）: " + "；".join(action_errors))
                go_to_result = getattr(harness, "last_go_to_result", None)
                if go_to_result:
                    harness.append_memory("[harness] go_to: " + json.dumps({k: v for k, v in go_to_result.items() if k != "trace"}, ensure_ascii=False))
                dialogue_result = getattr(harness, "last_dialogue_result", None)
                if dialogue_result:
                    harness.append_memory(
                        "[harness] 对话自动推进: "
                        + json.dumps(dialogue_result, ensure_ascii=False)
                        + ("（出现选项，接下来由你看图选择）" if dialogue_result.get("stopped") == "choice" else "")
                    )
                puzzle_result = getattr(harness, "last_puzzle_result", None)
                if puzzle_result:
                    pr = {k: v for k, v in puzzle_result.items() if k != "trace"}
                    harness.append_memory("[harness] 谜题技能 glow_tiles: " + json.dumps(pr, ensure_ascii=False))
                    for tr in (puzzle_result.get("trace") or [])[-6:]:
                        harness.append_memory("[harness] " + str(tr))
                if battle_errors:
                    # Make the rejection visible to the model on the next turn.
                    harness.append_memory("[harness] 战斗指令被拒绝（未执行）: " + "；".join(battle_errors))
                harness.append_log(
                    obs,
                    decision=decision,
                    extra={
                        "executed": executed,
                        "dropped_stale": dropped,
                        "aborted_by_reflex": harness.last_actions_aborted,
                        "battle_errors": battle_errors,
                        "battle_executed": battle_executed,
                        "action_errors": action_errors,
                        "dialogue_result": dialogue_result,
                        "go_to_result": {k: v for k, v in go_to_result.items() if k != "trace"} if go_to_result else None,
                        "llm_note": llm_note,
                        "puzzle_result": {k: v for k, v in puzzle_result.items() if k != "trace"} if puzzle_result else None,
                        "battle_reflex": reflex,
                        "save_frames": args.save_frames,
                        "frame_saved": not obs.image_path.startswith("<memory:"),
                        "stuck_streak": stuck_streak,
                    },
                )
                print(
                    json.dumps(
                        {
                            "loop": i + 1,
                            "step_index": obs.step_index,
                            "hint": obs.screen_hint,
                            "motion": obs.motion_score,
                            "saved": not obs.image_path.startswith("<memory:"),
                            "battle": obs.extra.get("battle"),
                            "reflex": reflex,
                            "dropped_stale": dropped,
                            "aborted_by_reflex": harness.last_actions_aborted,
                            "battle_errors": battle_errors,
                            "battle_executed": battle_executed,
                            "action_errors": action_errors,
                            "dialogue_result": dialogue_result,
                            "go_to_result": {k: v for k, v in go_to_result.items() if k != "trace"} if go_to_result else None,
                            "llm_note": llm_note,
                            "reasoning": decision.reasoning,
                            "actions": executed,
                            "done": decision.done,
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                if decision.done:
                    break
                time.sleep(max(0.0, args.loop_delay))
        finally:
            harness.stop_battle_daemon()
            harness.restore_input_layout()
        return 0

    if args.cmd == "reflex":
        daemon = harness.start_battle_daemon()
        last_phase = None
        deadline = time.time() + max(0.0, args.seconds)
        try:
            while time.time() < deadline and daemon.running:
                snap = daemon.snapshot()
                if snap.get("phase") != last_phase:
                    last_phase = snap.get("phase")
                    print(json.dumps(snap, ensure_ascii=False), flush=True)
                time.sleep(0.05)
            print(json.dumps(daemon.snapshot(), ensure_ascii=False, indent=2), flush=True)
        finally:
            harness.stop_battle_daemon()
            harness.restore_input_layout()
        return 0

    if args.cmd == "go-to":
        from .navigate import GoToSolver
        from .win_backend import capture_window_client

        win = harness.focus()
        solver = GoToSolver(lambda: capture_window_client(win.hwnd), harness.kbd, log_fn=lambda m: print(m, flush=True))
        result = solver.run(args.x or 0.0, args.y or 0.0, timeout_s=args.timeout, target_obj=args.target)
        print(json.dumps({k: v for k, v in result.items() if k != "trace"}, ensure_ascii=False, indent=2))
        harness.restore_input_layout()
        return 0 if result.get("arrived") else 2

    if args.cmd == "puzzle":
        from .puzzles import GlowTileSolver
        from .win_backend import capture_window_client

        win = harness.focus()
        solver = GlowTileSolver(
            capture_fn=lambda: capture_window_client(win.hwnd),
            kbd=harness.kbd,
            log_fn=lambda msg: print(msg, flush=True),
        )
        result = solver.run(max_attempts=args.max_attempts, dry_run=args.dry_run)
        print(json.dumps({k: v for k, v in result.items() if k != "trace"}, ensure_ascii=False, indent=2))
        harness.restore_input_layout()
        return 0 if result.get("solved") or args.dry_run else 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
