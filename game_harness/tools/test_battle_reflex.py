"""Offline regression tests for the battle reflex layer (no game / no Multisim needed).

Run:  python game_harness/tools/test_battle_reflex.py
Uses saved frames from the latest run when present, plus synthetic scenes.
"""
from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SPRITE_ROOT = os.path.join(ROOT, "exported_sprites", "ch1_all", "frames_4x")
sys.path.insert(0, ROOT)

from game_harness import battle  # noqa: E402
from game_harness.harness import GameHarness  # noqa: E402
from game_harness.schema import ActionStep  # noqa: E402

FRAMES = os.path.join(ROOT, "game_harness", "runs", "run_20261221_011503", "frames")
W, H = 2560, 1600
FAILURES: List[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" :: {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def load(name: str) -> Optional[Image.Image]:
    path = os.path.join(FRAMES, name)
    return Image.open(path).convert("RGB") if os.path.exists(path) else None


# ----------------------------------------------------------------- synthetic scenes

def synth_battle_frame(
    box: Optional[Tuple[int, int, int, int]] = None,
    soul: Optional[Tuple[int, int]] = None,
    bullets: Optional[List[Tuple[int, int, int]]] = None,
    bar_x: Optional[float] = None,
    target: Optional[Tuple[int, int]] = None,
) -> Image.Image:
    """Build a 2560x1600 DELTARUNE-like battle frame (TP bar, dark bottom band, optional box/bullets)."""
    img = Image.new("RGB", (W, H), (0, 0, 0))
    d = ImageDraw.Draw(img)
    # TP bar (dark red) inside the 12-20% x, 12-48% y ROI
    d.rectangle((352, 160, 400, 768), fill=(130, 0, 0))
    if box is not None:
        x0, y0, x1, y1 = box
        d.rectangle((x0, y0, x1, y1), outline=(0, 200, 0), width=16)
    if soul is not None:
        sx, sy = soul
        d.ellipse((sx - 34, sy - 34, sx + 34, sy + 34), fill=(255, 0, 0))
    for bx, by, br in bullets or []:
        d.ellipse((bx - br, by - br, bx + br, by + br), fill=(255, 255, 255))
    if target is not None:
        tx0, tx1 = target
        d.rectangle((tx0, 1232, tx1, 1504), fill=(0, 200, 255))
    if bar_x is not None:
        px = int(bar_x * 8)
        d.rectangle((px - 4, 1232, px + 4, 1504), fill=(255, 255, 255))
    return img


# ----------------------------------------------------------------- detectors

def test_detectors_on_saved_frames() -> None:
    dodge = load("step_0686.png")
    attack = load("step_0975.png")
    menu = load("step_0846.png")
    if not (dodge and attack and menu):
        print("[SKIP] saved frames not found")
        return

    arr, scale = battle._to_small_rgb(dodge)
    box = battle.find_dodge_box(arr)
    check("dodge frame: box detected", box == (129, 40, 191, 101), str(box))
    soul = battle.find_red_soul(arr, box) if box else None
    check("dodge frame: soul found", soul is not None and abs(soul[0] - 159.4) < 1 and abs(soul[1] - 69.8) < 1, str(soul))
    check("dodge frame: battle active", battle.is_battle_active(arr))

    # Same box through a cropped fast-path view (as the daemon captures it)
    x0, y0, x1, y1 = box  # type: ignore[misc]
    mx, my = max(6, int(0.22 * (x1 - x0))), max(6, int(0.22 * (y1 - y0)))
    roi = ((x0 - mx) / scale, (y0 - my) / scale, (x1 + mx) / scale + 1, (y1 + my) / scale + 1)
    crop = dodge.crop(tuple(int(v) for v in roi))
    carr, _ = battle._to_small_rgb(crop, scale=scale)
    cbox = battle.find_dodge_box(carr, search=None, full_size=(battle.SMALL_W, arr.shape[0]))
    check(
        "dodge frame: cropped view box matches full frame",
        cbox is not None and max(abs(a - b) for a, b in zip(cbox, (x0 - roi[0] * scale, y0 - roi[1] * scale, x1 - roi[0] * scale, y1 - roi[1] * scale))) <= 1.0,
        f"crop={cbox} full={box}",
    )
    check("dodge frame: cropped view not edge-clipped", cbox is not None and not battle._touches_view_edge(cbox, carr))

    full_timing = battle.find_attack_timing(battle._to_small_rgb(attack)[0])
    check("attack frame: timing detected", full_timing is not None and abs(full_timing[0] - 64.0) < 1 and len(full_timing[1]) == 1, str(full_timing))
    band = attack.crop((int(0.06 * W), int(0.73 * H), int(0.78 * W), int(0.97 * H)))
    barr, _ = battle._to_small_rgb(band, scale=scale)
    origin = (0.06 * W * scale, 0.73 * H * scale)
    band_timing = battle.find_attack_timing(barr, (battle.SMALL_W, arr.shape[0]), origin)
    ok = (
        band_timing is not None
        and full_timing is not None
        and abs((band_timing[0] + origin[0]) - full_timing[0]) <= 1.0
        and abs((band_timing[1][0] + origin[0]) - full_timing[1][0]) <= 1.0
    )
    check("attack frame: band view timing matches full frame", ok, str(band_timing))

    st = battle.inspect_battle_state(menu)
    check("menu frame: battle_menu + spareable", st["phase"] == "battle_menu" and st["spareable_yellow"] is True, str(st))
    check("menu frame: no false dodge box", st["dodge_box"] is None)

    # TP strip pre-check agrees with the full-frame check
    strip = attack.crop((int(0.04 * W), int(0.12 * H), int(0.20 * W), int(0.48 * H)))
    sarr, _ = battle._to_small_rgb(strip, scale=scale)
    check("tp strip pre-check passes in battle", battle.tp_bar_score(sarr, (battle.SMALL_W, arr.shape[0]), (0.04 * W * scale, 0.12 * H * scale)) > 0.6)


def test_layouts_and_overworld() -> None:
    """Battle detection must hold for 16:10 and 4:3 windows and never fire in the overworld."""
    root = os.path.join(ROOT, "game_harness", "runs")
    cases = [
        ("16:10 menu", "run_20261221_011503", "step_0846.png", "battle_menu", True),
        ("16:10 dodge", "run_20261221_011503", "step_0686.png", "dodge_box", True),
        ("16:10 attack", "run_20261221_011503", "step_0975.png", "attack_bar", True),
        ("4:3 menu", "run_qwen_battle_test", "step_0001.png", "battle_menu", True),
        ("overworld 16:10", "run_20261221_011503", "step_1196.png", "none", False),
        ("overworld 4:3", "run_qwen_reflex_test", "step_0008.png", "none", False),
    ]
    for name, run, frame, phase, in_battle in cases:
        path = os.path.join(root, run, "frames", frame)
        if not os.path.exists(path):
            print(f"[SKIP] {name}: {path} not found")
            continue
        img = Image.open(path).convert("RGB")
        st = battle.inspect_battle_state(img)
        check(f"{name}: phase={phase}", st["phase"] == phase and st["in_battle"] == in_battle, str(st))
        arr, scale = battle._to_small_rgb(img)
        strip = img.crop((int(0.04 * img.width), int(0.12 * img.height), int(0.20 * img.width), int(0.48 * img.height)))
        sarr, _ = battle._to_small_rgb(strip, scale=scale)
        score = battle.tp_bar_score(sarr, (battle.SMALL_W, arr.shape[0]), (0.04 * img.width * scale, 0.12 * img.height * scale))
        check(f"{name}: strip pre-check {'passes' if in_battle else 'rejects'}", (score > 0.6) == in_battle, f"score={score:.2f}")


# ----------------------------------------------------------------- steering

def test_steering() -> None:
    box = (1032, 320, 1532, 820)
    small_box = (129, 40, 191, 102)

    def keys_for(soul, bullets, **kw):
        img = synth_battle_frame(box=box, soul=soul, bullets=bullets)
        arr, _ = battle._to_small_rgb(img)
        return battle.compute_dodge_keys(arr, small_box, **kw)

    center = (1280, 570)
    k = keys_for(center, [(1500, 570, 40)])
    check("bullet on the right -> flee left", "left" in k and "right" not in k, str(k))

    k = keys_for(center, [(1060, 570, 40)])
    check("bullet on the left -> flee right", "right" in k and "left" not in k, str(k))

    k = keys_for(center, [(1500, 570, 40), (1060, 570, 40)])
    check("bullets on both sides -> go vertical", bool(k) and set(k) <= {"up", "down"}, str(k))

    k = keys_for((1080, 570), [(1500, 570, 40)])
    check("wall behind -> do not push into it", "left" not in k, str(k))

    k = keys_for(center, [])
    check("no bullets, centered -> stay", k == [], str(k))

    k = keys_for((1080, 570), [])
    check("no bullets, off-center -> drift to center", "right" in k, str(k))

    k = keys_for(center, [(1280, 380, 40)])
    check("bullet above -> flee down", "down" in k and "up" not in k, str(k))

    # coloured (non-white) bullets count too
    img = synth_battle_frame(box=box, soul=center)
    ImageDraw.Draw(img).ellipse((1440, 530, 1560, 650), fill=(60, 220, 255))
    arr, _ = battle._to_small_rgb(img)
    k = battle.compute_dodge_keys(arr, small_box)
    check("cyan bullet is treated as a threat", "left" in k, str(k))

    # no soul at all -> no keys; with a hint the last known position is used
    img = synth_battle_frame(box=box, bullets=[(1500, 570, 40)])
    arr, _ = battle._to_small_rgb(img)
    check("no soul -> no keys", battle.compute_dodge_keys(arr, small_box) == [])
    k = battle.compute_dodge_keys(arr, small_box, soul_hint=(160.0, 71.0))
    check("soul hint (blinking soul) keeps steering", "left" in k, str(k))

    # a wall of bullets with one gap: the gap direction wins
    wall = [(1040 + 60 * i, 420, 24) for i in range(9) if i != 6]
    k = keys_for(center, wall)
    check("gap in a bullet wall -> move toward the gap", bool(k) and ("up" in k or "down" in k), str(k))

    # bullets waiting just outside the border must be visible to the planner
    k = keys_for(center, [(1500, 570, 40), (1000, 570, 28)])
    check("bullet outside the border blocks the escape into it", set(k) != {"left"}, str(k))

    # predictive dodge: a bullet falling straight at the soul from above
    def small(img):
        return battle._to_small_rgb(img)[0]

    tall_box = (1032, 280, 1532, 1000)
    soul_low = (1280, 720)
    prev_frame = small(synth_battle_frame(box=tall_box, soul=soul_low, bullets=[(1280, 720 - 51 * 8, 30)]))
    tall_small = battle.find_dodge_box(prev_frame)
    prev_stats: dict = {}
    battle.compute_dodge_keys(prev_frame, tall_small, stats=prev_stats)
    falling = small(synth_battle_frame(box=tall_box, soul=soul_low, bullets=[(1280, 720 - 45 * 8, 30)]))
    static = battle.compute_dodge_keys(falling, tall_small)
    predictive = battle.compute_dodge_keys(falling, tall_small, prev_sprites=prev_stats, prev_dt=0.08)
    check("static planner ignores a still-distant falling bullet", "down" not in static, str(static))
    check("predictive planner flees a falling bullet early", "down" in predictive, str(predictive))

    # velocity estimate rejects a teleport (different bullet set)
    far_stats: dict = {}
    battle.compute_dodge_keys(small(synth_battle_frame(box=tall_box, soul=soul_low, bullets=[(1100, 400, 30)])), tall_small, stats=far_stats)
    k = battle.compute_dodge_keys(falling, tall_small, prev_sprites=far_stats, prev_dt=0.02)
    check("unmatched previous sprites do not produce bogus velocity", k == static, f"{k} vs {static}")


# ----------------------------------------------------------------- daemon

class MockKeyboard:
    def __init__(self) -> None:
        self.held: set[str] = set()
        self.taps: List[Tuple[str, float]] = []
        self.log: List[Tuple[str, ...]] = []

    def key_down(self, key: str) -> None:
        self.held.add(key.lower())

    def key_up(self, key: str) -> None:
        self.held.discard(key.lower())

    def set_held(self, keys) -> None:
        self.held = {k.lower() for k in keys}
        self.log.append(tuple(sorted(self.held)))

    def tap(self, key: str, hold_ms: int = 90) -> None:
        self.taps.append((key, time.perf_counter()))
        time.sleep(hold_ms / 1000.0)

    def release_all(self) -> None:
        self.held = set()
        self.log.append(())


def test_daemon_with_injected_capture() -> None:
    box = (1032, 320, 1532, 820)
    scene = {"name": "overworld", "t0": time.perf_counter()}
    stats = {"full": 0, "roi": 0}
    bar_positions: List[float] = []

    def frame_now() -> Image.Image:
        t = time.perf_counter() - scene["t0"]
        if scene["name"] == "overworld":
            return Image.new("RGB", (W, H), (40, 30, 60))
        if scene["name"] == "dodge":
            # bullet drifts toward the soul from the right (still to its right after 1s)
            return synth_battle_frame(box=box, soul=(1280, 570), bullets=[(1500 - 100 * t, 570, 40)])
        if scene["name"] == "attack":
            bar_x = 76.0 - 40.0 * t  # small px, sweeping right -> left through the 61-64.5 zone
            bar_positions.append(bar_x)
            return synth_battle_frame(bar_x=bar_x, target=(488, 516))
        return synth_battle_frame()  # menu

    def capture_fn(_hwnd: int, roi: Optional[Tuple[int, int, int, int]]):
        img = frame_now()
        if roi is None:
            stats["full"] += 1
            return img, (0, 0)
        stats["roi"] += 1
        x0, y0 = max(0, roi[0]), max(0, roi[1])
        x1, y1 = min(W, roi[2]), min(H, roi[3])
        return img.crop((x0, y0, x1, y1)), (x0, y0)

    def enter_scene(name: str) -> None:
        scene["name"] = name
        scene["t0"] = time.perf_counter()

    kbd = MockKeyboard()
    logs: List[str] = []
    daemon = battle.BattleReflexDaemon(
        hwnd=1,
        kbd=kbd,  # type: ignore[arg-type]
        log_fn=logs.append,
        capture_fn=capture_fn,
        client_rect_fn=lambda _h: (0, 0, W, H),
        focus_fn=lambda _h: True,
    )
    daemon.start()
    try:
        time.sleep(0.5)
        snap = daemon.snapshot()
        check("daemon idle: phase none, no keys", snap["phase"] == "none" and not kbd.held and not kbd.taps, str(snap))
        check("daemon idle: cheap strip pre-check used", stats["roi"] > stats["full"], str(stats))

        enter_scene("dodge")
        time.sleep(1.0)
        snap = daemon.snapshot()
        check("daemon dodge: phase dodge_box", snap["phase"] == "dodge_box" and daemon.reflex_active(), str(snap))
        check("daemon dodge: steering keys held", "left" in kbd.held, str(kbd.held))
        check("daemon dodge: dodge updates counted", int(snap["dodges"]) > 10, str(snap))
        check("daemon dodge: fast ROI captures dominate", stats["roi"] > stats["full"] * 5, str(stats))

        enter_scene("attack")
        time.sleep(0.8)
        snap = daemon.snapshot()
        check("daemon attack: enter pressed once", len(kbd.taps) == 1 and kbd.taps[0][0] == "enter", str(kbd.taps))
        bar_at_press = 76.0 - 40.0 * (kbd.taps[0][1] - scene["t0"]) if kbd.taps else None
        check("daemon attack: pressed inside the target zone", bar_at_press is not None and 60.0 <= bar_at_press <= 66.0, str(bar_at_press))
        check("daemon attack: no steering keys held", not kbd.held, str(kbd.held))

        enter_scene("menu")
        time.sleep(0.5)
        snap = daemon.snapshot()
        check("daemon menu: battle_menu, idle keys", snap["phase"] == "battle_menu" and not kbd.held and not daemon.reflex_active(), str(snap))

        enter_scene("overworld")
        time.sleep(0.5)
        snap = daemon.snapshot()
        check("daemon back to overworld: none", snap["phase"] == "none", str(snap))
        check("daemon logged the dodge phase", any("弹幕阶段" in line for line in logs), str(logs))
        check("daemon: no errors", int(snap["errors"]) == 0, str(snap))
    finally:
        daemon.stop()
    check("daemon stop: keys released", not kbd.held and not daemon.running)


# ----------------------------------------------------------------- reflex-aware actions

def test_reflex_aware_actions() -> None:
    h = GameHarness.__new__(GameHarness)  # no window / no state files needed
    h.kbd = MockKeyboard()  # type: ignore[assignment]
    h.last_actions = []
    h._save_state = lambda: None  # type: ignore[assignment]
    calls = {"n": 0}

    def abort_after_200ms() -> bool:
        calls["n"] += 1
        return (time.perf_counter() - t_start) > 0.2

    t_start = time.perf_counter()
    acts = [
        ActionStep(type="tap", keys=["enter"], duration_ms=90, wait_after_ms=10),
        ActionStep(type="wait", duration_ms=3000),
        ActionStep(type="tap", keys=["enter"], duration_ms=90, wait_after_ms=10),
    ]
    done = h.execute_actions(acts, auto_focus=False, abort_if=abort_after_200ms)
    elapsed = time.perf_counter() - t_start
    check("reflex takeover aborts a long wait", len(done) == 1 and h.last_actions_aborted and elapsed < 0.8, f"done={len(done)} elapsed={elapsed:.2f}")

    t_start = time.perf_counter()
    done = h.execute_actions(acts, auto_focus=False)
    check("no abort_if -> full sequence runs", len(done) == 3 and not h.last_actions_aborted, str(len(done)))

    t_start = time.perf_counter()
    done = h.execute_actions([ActionStep(type="hold", keys=["left"], duration_ms=2000)], auto_focus=False, abort_if=abort_after_200ms)
    check("reflex takeover releases a held key", h.last_actions_aborted and not h.kbd.held and len(done) == 0, str(done))


def test_dialogue_choice_detection() -> None:
    """A real heart cursor marks a choice; plain dialogue with red scenery must not."""
    from game_harness import perception

    root = os.path.join(ROOT, "game_harness", "runs")
    cases = [
        ("real choice prompt", "run_20261221_011503", "step_0772.png", "choice_prompt"),
        ("bird-NPC dialogue (red scenery, no options)", "run_qwen_play", "step_0090.png", "dialogue_box"),
        ("bird-NPC dialogue page 2", "run_qwen_play", "step_0100.png", "dialogue_box"),
        ("chef-bird dialogue", "run_qwen_play", "step_0087.png", "dialogue_box"),
    ]
    for name, run, frame, hint in cases:
        path = os.path.join(root, run, "frames", frame)
        if not os.path.exists(path):
            print(f"[SKIP] {name}: {path} not found")
            continue
        img = Image.open(path).convert("RGB")
        _, metrics = perception.analyze_frame(img, None)
        check(f"{name}: hint={hint}", metrics["screen_hint"] == hint, str(metrics["screen_hint"]))


def test_attack_bar_false_positives() -> None:
    """A battle menu (tired blue Rudinn + white Hathy text) must not look like an attack bar."""
    fixture = os.path.join(ROOT, "game_harness", "tools", "fixtures", "battle_menu_tired_rudinn_hathy.png")
    if not os.path.exists(fixture):
        print(f"[SKIP] fixture missing: {fixture}")
        return
    img = Image.open(fixture).convert("RGB")
    arr, _ = battle._to_small_rgb(img)
    check("menu with blue/white enemy names: no attack bar", battle.find_attack_timing(arr) is None)
    st = battle.inspect_battle_state(img)
    check("menu with blue/white enemy names: phase battle_menu", st["phase"] == "battle_menu" and st["in_battle"], str(st))
    # and the real attack-bar frame still detects after the vertical-run tightening
    attack = load("step_0975.png")
    if attack is not None:
        t = battle.find_attack_timing(battle._to_small_rgb(attack)[0])
        check("real attack bar still detected", t is not None and abs(t[0] - 64.0) < 1 and len(t[1]) == 1, str(t))


def test_stale_daemon_state_does_not_block() -> None:
    """wait_until_actionable must not hang on a stale 'attack_bar'/'dodge_box' state."""
    d = battle.BattleReflexDaemon(hwnd=1, capture_fn=lambda _h, _r: (Image.new("RGB", (64, 64)), (0, 0)))
    d._publish("attack_bar", True, 30.0)
    d._state["updated_at"] = time.time() - 5.0  # stale: daemon stopped updating
    t0 = time.time()
    d.wait_until_actionable(timeout_s=3.0, settle_s=0.0)
    check("stale reflex state returns immediately", (time.time() - t0) < 0.5, f"{time.time() - t0:.2f}s")

    class _Alive:
        def is_alive(self) -> bool:
            return True

    d._thread = _Alive()  # type: ignore[assignment]
    d._publish("attack_bar", True, 30.0)  # fresh state on a "running" daemon -> still blocks until timeout
    t0 = time.time()
    d.wait_until_actionable(timeout_s=0.4, settle_s=0.0)
    check("fresh reflex state still waits (timeout respected)", 0.3 < (time.time() - t0) < 1.2, f"{time.time() - t0:.2f}s")


def test_battle_intents() -> None:
    """Battle intent validator: three-layer ACT, TP-gated spells, targets, phases."""
    menu = {
        "in_battle": True, "phase": "battle_menu", "spareable": False, "tp_pct": 20.0,
        "party": {"kris": {"alive": True, "hp_pct": 79.0}, "ralsei": {"alive": True, "hp_pct": 19.0}},
    }
    rich = dict(menu, tp_pct=40.0)
    spare_ok = dict(menu, spareable=True)
    dead_ralsei = dict(menu, party={"kris": {"alive": True}, "ralsei": {"alive": False}})

    def v(order, state=menu):
        return battle.validate_battle_order(order, state)

    check("intent: kris fight valid", v({"actor": "kris", "command": "fight"}) is None)
    check("intent: ralsei defend valid", v({"actor": "ralsei", "command": "defend"}) is None)
    check("intent: unknown actor rejected", "未知角色" in (v({"actor": "noelle", "command": "defend"}) or ""))
    check("intent: unknown command rejected", "未知指令" in (v({"actor": "kris", "command": "dance"}) or ""))
    check("intent: mercy needs yellow/star", "不可饶恕" in (v({"actor": "kris", "command": "mercy"}) or ""))
    check("intent: mercy valid when spareable", v({"actor": "kris", "command": "mercy"}, spare_ok) is None)
    check("intent: KO'd actor rejected", "已倒下" in (v({"actor": "ralsei", "command": "defend"}, dead_ralsei) or ""))
    check("intent: fight only targets first enemy", "只能攻击第一个敌人" in (v({"actor": "kris", "command": "fight", "target": "Hathy"}) or ""))

    # three-layer ACT
    check("intent: ACT without target rejected", "缺少行动对象" in (v({"actor": "kris", "command": "act", "action": "劝说"}) or ""))
    check("intent: ACT without action rejected", "缺少具体行动" in (v({"actor": "kris", "command": "act", "target": "Rudinn"}) or ""))
    act_full = v({"actor": "kris", "command": "act", "target": "Rudinn", "action": "劝说"})
    check("intent: complete ACT validated but not executed yet", act_full is not None and act_full.startswith("未启用"), str(act_full))

    # TP-gated spells
    short = v({"actor": "ralsei", "command": "magic", "action": "heal_prayer", "target": "ralsei"})
    check("intent: Heal Prayer below 32% TP is invalid", "TP 不足" in (short or ""), str(short))
    ok = v({"actor": "ralsei", "command": "magic", "action": "heal_prayer", "target": "ralsei"}, rich)
    check("intent: Heal Prayer at 40% TP validates (executable now)", ok is None, str(ok))
    check("intent: Heal Prayer needs a target", "缺少目标" in (v({"actor": "ralsei", "command": "magic", "action": "heal_prayer"}, rich) or ""))
    check("intent: Heal Prayer target must be a party member", "不是队员" in (v({"actor": "ralsei", "command": "magic", "action": "heal_prayer", "target": "Rudinn"}, rich) or ""))
    check("intent: only Ralsei can cast", "没有 MAGIC" in (v({"actor": "kris", "command": "magic", "action": "heal_prayer", "target": "kris"}, rich) or ""))
    check("intent: unknown spell rejected", "未知法术" in (v({"actor": "ralsei", "command": "magic", "action": "fireball", "target": "Rudinn"}, rich) or ""))
    pac = v({"actor": "ralsei", "command": "magic", "action": "安抚", "target": "Rudinn"}, dict(menu, tp_pct=10.0))
    check("intent: Pacify below 16% TP is invalid", "TP 不足" in (pac or ""), str(pac))
    pac2 = v({"actor": "ralsei", "command": "magic", "action": "pacify", "target": "Rudinn"}, menu)
    check("intent: Pacify at 20% TP validates (executable now)", pac2 is None, str(pac2))
    check("intent: item needs a name", "缺少具体道具" in (v({"actor": "kris", "command": "item"}) or ""))
    check("intent: item validated but not executed yet", (v({"actor": "kris", "command": "item", "action": "手册"}) or "").startswith("未启用"))

    # phase checks
    check("intent: rejected outside battle", "不在战斗中" in (v({"actor": "kris", "command": "defend"}, {"in_battle": False, "phase": "none"}) or ""))
    check("intent: rejected during dodge/attack phases", "不是选指令阶段" in (v({"actor": "kris", "command": "defend"}, dict(menu, phase="dodge_box")) or ""))

    # key sequences for the executable commands
    fight = battle.battle_order_keys({"actor": "kris", "command": "fight"})
    check("keys: fight clamps left then enter twice", fight == ["left"] * 5 + ["enter", "enter"], str(fight))
    defend = battle.battle_order_keys({"actor": "ralsei", "command": "defend"})
    check("keys: defend moves 4 right then enter", defend == ["left"] * 5 + ["right"] * 4 + ["enter"], str(defend))
    mercy = battle.battle_order_keys({"actor": "kris", "command": "mercy"})
    check("keys: mercy = 3 right then enter twice", mercy == ["left"] * 5 + ["right"] * 3 + ["enter", "enter"], str(mercy))
    check("keys: validated-only commands emit no keys", battle.battle_order_keys({"command": "magic"}) == [])
    # Ralsei's menu is [FIGHT, MAGIC, ITEM, SPARE, DEFEND] (5 icons): MAGIC is right x1
    # (the old right x2 opened ITEM, so "heal_prayer" silently ate an item instead)
    heal_k = battle.battle_order_keys({"actor": "ralsei", "command": "magic", "action": "heal_prayer", "target": "kris"})
    check("keys: ralsei heal_prayer -> right x1, enter, down, enter, enter",
          heal_k == ["left"] * 5 + ["right", "enter", "down", "enter", "enter"], str(heal_k))
    heal_r = battle.battle_order_keys({"actor": "ralsei", "command": "magic", "action": "heal_prayer", "target": "ralsei"})
    check("keys: ralsei heal_prayer on ralsei adds one right for the target",
          heal_r == ["left"] * 5 + ["right", "enter", "down", "enter", "right", "enter"], str(heal_r))
    pac_k = battle.battle_order_keys({"actor": "ralsei", "command": "magic", "action": "pacify", "target": "Rabbick"})
    check("keys: ralsei pacify -> right x1 then enter x3",
          pac_k == ["left"] * 5 + ["right", "enter", "enter", "enter"], str(pac_k))
    check("intent: ACT rejection tells the model not to use raw keys", "别用原始按键" in (act_full or ""), str(act_full))
    # cursor-aware keys: the menu WRAPS (GML left 0->4, right 4->0), so the keys must
    # move by (target - cursor) % 5 instead of assuming "left x5 clamps to FIGHT".
    ck = lambda o, c: battle.battle_order_keys(o, cursor=c)
    check("cursor=3 fight -> right x2, enter, enter", ck({"command": "fight"}, 3) == ["right", "right", "enter", "enter"], str(ck({"command": "fight"}, 3)))
    check("cursor=2 defend -> right x2, enter", ck({"command": "defend"}, 2) == ["right", "right", "enter"], str(ck({"command": "defend"}, 2)))
    check("cursor=0 fight -> just enter, enter", ck({"command": "fight"}, 0) == ["enter", "enter"], str(ck({"command": "fight"}, 0)))
    check("cursor=4 magic heal -> right x2 to icon 1, enter, down, enter, enter",
          ck({"actor": "ralsei", "command": "magic", "action": "heal_prayer", "target": "kris"}, 4) == ["right", "right", "enter", "down", "enter", "enter"],
          str(ck({"actor": "ralsei", "command": "magic", "action": "heal_prayer", "target": "kris"}, 4)))
    check("cursor=1 mercy -> right x2, enter, enter", ck({"command": "mercy"}, 1) == ["right", "right", "enter", "enter"], str(ck({"command": "mercy"}, 1)))
    # cursor detection on real menu screenshots (magic-menu ralsei = index 1; spare kris = index 3)
    for _p, _exp in ((os.path.join(ROOT, "game_harness", "runs", "_restart", "battle_now2.png"), 1),
                     (os.path.join(ROOT, "game_harness", "runs", "_restart", "battle_step3.png"), 3)):
        if os.path.exists(_p):
            _img = Image.open(_p).convert("RGB")
            check("cursor CV %s -> %d" % (os.path.basename(_p), _exp), battle.find_battle_menu_cursor(_img) == _exp,
                  str(battle.find_battle_menu_cursor(_img)))
    _ov = os.path.join(ROOT, "game_harness", "runs", "_restart", "stuck.png")
    if os.path.exists(_ov):
        check("cursor CV overworld -> None", battle.find_battle_menu_cursor(Image.open(_ov).convert("RGB")) is None)

    # CV state estimates on saved frames (TP/HP are approximate)
    t4 = os.path.join(ROOT, "game_harness", "runs", "run_qwen_battle_test4b", "frames", "step_0001.png")
    t16 = os.path.join(ROOT, "game_harness", "runs", "run_20261221_011503", "frames", "step_0846.png")
    if os.path.exists(t4):
        st = battle.battle_ui_state(Image.open(t4).convert("RGB"))
        check("cv: 4:3 menu TP ~0%", st["tp_pct"] <= 5 and st["in_battle"] and st["phase"] == "battle_menu", str({k: st[k] for k in ("tp_pct", "phase")}))
        check("cv: 4:3 menu party bars found", st["party"].get("kris", {}).get("alive") and st["party"].get("ralsei", {}).get("alive"), str(st["party"]))
    if os.path.exists(t16):
        st = battle.battle_ui_state(Image.open(t16).convert("RGB"))
        check("cv: 16:10 menu TP ~25-35%", 20 <= st["tp_pct"] <= 35, f"{st['tp_pct']}%")
        check("cv: 16:10 menu Ralsei low HP detected", 5 <= st["party"].get("ralsei", {}).get("hp_pct", -1) <= 30, str(st["party"]))
    ow = os.path.join(ROOT, "game_harness", "runs", "run_20261221_011503", "frames", "step_1196.png")
    if os.path.exists(ow):
        st = battle.battle_ui_state(Image.open(ow).convert("RGB"))
        check("cv: overworld has no fake TP/party state", st["in_battle"] is False and st["tp_pct"] is None and st["party"] == {}, str({k: st[k] for k in ("in_battle", "tp_pct", "party")}))


def _overlay_sprite(frame_path, sprite_name, screen_xy, screen_size, frame_no=0):
    """Paste a 4x sprite (RGBA) scaled to screen_size at screen_xy on a copy of `frame_path`."""
    from PIL import Image as _I
    base = frame_path if isinstance(frame_path, _I.Image) else _I.open(frame_path).convert("RGB")
    base = base.convert("RGB").copy()
    sp = _I.open(os.path.join(SPRITE_ROOT, sprite_name, f"frame{frame_no:02d}.png")).convert("RGBA")
    sp = sp.resize(screen_size, _I.Resampling.NEAREST)
    base.paste(sp, screen_xy, sp)
    return base


def test_puzzle_perception() -> None:
    """Glow-tile puzzle perception: clock states, tile states, player anchor, fixtures."""
    import game_harness.puzzles as puzzles
    off1 = os.path.join(ROOT, "game_harness", "tools", "fixtures", "puzzle_room_clock_off.png")
    off2 = os.path.join(ROOT, "game_harness", "tools", "fixtures", "puzzle_room_clock_off_2.png")
    solved = os.path.join(ROOT, "game_harness", "tools", "fixtures", "puzzle_solved_open_exit.png")
    st = puzzles.detect_scene(Image.open(off1).convert("RGB"))
    check("puzzle: fixture ok", st["ok"] and not st["in_battle"])
    check("puzzle: grey clock detected at (472,98)", st["clock"] and st["clock"]["state"] == "off" and abs(st["clock"]["cx"] - 471.5) < 3 and abs(st["clock"]["cy"] - 98.5) < 3, str(st["clock"]))
    check("puzzle: three off tiles found", len(st["tiles"]) == 3 and all(t["state"] == "off" for t in st["tiles"]), str([(round(t["cx"]), round(t["cy"]), t["state"]) for t in st["tiles"]]))
    check("puzzle: player feet anchored near the top edge", st["player"]["found"] and abs(st["player"]["feet"][0] - 317) < 6 and 160 <= st["player"]["feet"][1] <= 178, str(st["player"]))
    check("puzzle: platform top at the clock column is 160", st.get("floor_top_clock") == 160, str(st.get("floor_top_clock")))
    st2 = puzzles.detect_scene(Image.open(off2).convert("RGB"))
    check("puzzle: second fixture also 3 off tiles", st2["clock"] and st2["clock"]["state"] == "off" and len(st2["tiles"]) == 3, str(st2["clock"]))
    ui = puzzles.puzzle_ui_state(Image.open(off1).convert("RGB"))
    check("puzzle: ui state exposes glow_tiles", ui and ui["name"] == "glow_tiles" and ui["clock"] == "off" and ui["tiles"]["off"] == 3 and ui["tiles"]["awaiting"] == 0, str(ui))
    # solved room: exit spikes retracted, clock grey, tiles off -> still detected (model can just walk right)
    st3 = puzzles.detect_scene(Image.open(solved).convert("RGB"))
    check("puzzle: solved room still detected (clock off, 3 tiles)", st3["clock"] and st3["clock"]["state"] == "off" and len(st3["tiles"]) == 3, str([(round(t["cx"]), round(t["cy"]), t["state"]) for t in st3["tiles"]]))

    # synthetic clock-on overlays: the 9 countdown frames must map back to the right frame index
    base = Image.open(off1).convert("RGB")
    px = base.width / 640.0  # 3.0 at 1920 wide
    clock_tl = (int(round((471.5 - 20) * px)), int(round((98.5 - 20) * px)))
    clock_size = (int(round(40 * px)), int(round(80 * px)))
    for idx in (0, 2, 4, 7, 8):
        img = _overlay_sprite(off1, "spr_hourglass_switch_on", clock_tl, clock_size, frame_no=idx)
        stc = puzzles.detect_scene(img)
        c = stc.get("clock") or {}
        check(f"puzzle: clock overlay frame {idx} read back", c.get("state") == "on" and c.get("frame") == idx, str(c))

    # synthetic tile overlays at the three tile positions
    steps = [(422, 298), (352, 338), (482, 338)]
    tile_size = (int(round(40 * px)), int(round(40 * px)))
    for name, sprite, frame_no in (("stepped", "spr_glowtile_on", 0), ("awaiting", "spr_glowtile_step", 0), ("awaiting", "spr_glowtile_step", 4)):
        img = base
        for (gx, gy) in steps:
            tl = (int(round((gx - 20) * px)), int(round((gy - 20) * px)))
            img = _overlay_sprite(img, sprite, tl, tile_size, frame_no=frame_no)
        stt = puzzles.detect_scene(img)
        states = [t["state"] for t in stt["tiles"]]
        check(f"puzzle: tile overlay {sprite}@{frame_no} -> {name}", len(states) == 3 and all(s == name for s in states), str(states))
    # one tile stepped + two awaiting
    img = base
    for i, (gx, gy) in enumerate(steps):
        tl = (int(round((gx - 20) * px)), int(round((gy - 20) * px)))
        img = _overlay_sprite(img, "spr_glowtile_on" if i == 0 else "spr_glowtile_step", tl, tile_size, frame_no=0)
    stm = puzzles.detect_scene(img)
    states = sorted(t["state"] for t in stm["tiles"])
    check("puzzle: mixed stepped/awaiting tiles", states == ["awaiting", "awaiting", "stepped"], str(states))


def test_puzzle_solver_keys() -> None:
    """Solver never sends keys in dry-run and reports a structured result."""
    import game_harness.puzzles as puzzles
    fixture = os.path.join(ROOT, "game_harness", "tools", "fixtures", "puzzle_room_clock_off.png")
    sent = []

    class _Kbd:
        def set_held(self, keys):
            sent.append(tuple(keys))

        def tap(self, key, hold_ms=90):
            sent.append((key,))

        def release_all(self):
            sent.append(("release",))

    solver = puzzles.GlowTileSolver(lambda: Image.open(fixture).convert("RGB"), _Kbd(), dry_run=True)
    res = solver.run(max_attempts=1, dry_run=True)
    check("puzzle: dry-run never presses keys", not any(k[0] in ("enter", "up", "left", "right", "down") for k in sent), str(sent[:6]))
    check("puzzle: dry-run result structured", set(["solved", "attempts", "elapsed_s", "reason", "trace"]).issubset(res.keys()) and res["solved"] is False, str({k: res[k] for k in ("solved", "attempts", "reason")}))


def test_dialogue_auto_advance() -> None:
    """advance_dialogue: plain pages -> finished, stops at choice, respects budget."""
    import game_harness.dialogue as dlg
    dlg_img = os.path.join(ROOT, "game_harness", "runs", "run_qwen_play", "frames", "step_0090.png")
    choice_img = os.path.join(ROOT, "game_harness", "runs", "run_20261221_011503", "frames", "step_0772.png")
    active_img = os.path.join(ROOT, "game_harness", "runs", "run_longcat_play", "frames", "step_0030.png")
    if not all(os.path.exists(x) for x in (dlg_img, choice_img, active_img)):
        print("[SKIP] dialogue auto-advance: old run frame fixtures are not present")
        return

    class _K:
        def __init__(self) -> None:
            self.taps = 0

        def tap(self, key, hold_ms=90) -> None:
            self.taps += 1

    def run_seq(paths, max_presses=10):
        it = iter(paths)
        k = _K()

        def cap():
            try:
                p = next(it)
            except StopIteration:
                p = paths[-1]
            return Image.open(p).convert("RGB")

        return dlg.advance_dialogue(cap, k, max_presses=max_presses, timeout_s=5.0, wait_ms=1.0), k

    res, k = run_seq([dlg_img, dlg_img, dlg_img, active_img])
    check("dialogue: 3 plain pages then closed", res["presses"] == 3 and res["stopped"] == "finished" and k.taps == 3, str(res))
    res, k = run_seq([dlg_img, dlg_img, choice_img])
    check("dialogue: stops at a real choice without pressing it", res["presses"] == 2 and res["stopped"] == "choice" and k.taps == 2, str(res))
    res, k = run_seq([choice_img])
    check("dialogue: choice right away -> 0 presses", res["presses"] == 0 and res["stopped"] == "choice" and k.taps == 0, str(res))
    res, k = run_seq([active_img])
    check("dialogue: no box open -> 0 presses, finished", res["presses"] == 0 and res["stopped"] == "finished" and k.taps == 0, str(res))
    res, k = run_seq([dlg_img] * 6, max_presses=4)
    check("dialogue: page budget respected", res["presses"] == 4 and res["stopped"] == "max_presses" and k.taps == 4, str(res))


def test_navigation() -> None:
    """go_to skill: floor palette/mask, camera tracking, WalkMap A*, off-road target snap."""
    import game_harness.navigate as nav

    def synth(shift_game_px=0):
        """Synthetic dark-world room: blue floor with a pit, a door on the wall above, a tree in the void."""
        W, H = 2200, 1440
        img = Image.new("RGB", (W, H), (0, 0, 0))
        d = ImageDraw.Draw(img)
        px = 3

        def rect(gx0, gy0, gx1, gy1, color):
            d.rectangle([gx0 * px, gy0 * px, gx1 * px, gy1 * px], fill=color)

        rect(120, 180, 520, 420, (45, 95, 209))       # walkable floor
        rect(280, 260, 380, 340, (0, 0, 0))           # pit (blocked)
        rect(280, 130, 340, 178, (60, 60, 160))       # door on the wall (off the floor)
        rect(600, 60, 640, 110, (230, 60, 120))       # tree far in the void (off the road)
        rect(192, 292, 208, 298, (199, 227, 242))     # Kris's pale head patch -> feet ~ (200, 300)
        sh = shift_game_px * 3
        return img.crop((sh, 0, sh + 1920, 1440))

    imgA = synth(0)
    view = nav.game_view(imgA)
    pl = nav.detect_player(view)
    check("nav: player feet detected (200,300)", pl["found"] and abs(pl["feet"][0] - 200) <= 4 and abs(pl["feet"][1] - 300) <= 4, str(pl))
    pal = nav.sample_floor_palette(view, pl["feet"])
    check("nav: floor palette sampled from under the feet", any(sum(abs(c[k] - o) for k, o in enumerate((45, 95, 209))) < 30 for c in pal), str(pal))
    fm = nav.floor_mask(view, pal)
    check("nav: floor mask covers the room floor but not the door/void", 0.25 < fm.mean() < 0.40 and not fm[150, 310] and not fm[85, 620], f"mean={fm.mean():.2f}")
    cm = nav.coarse_mask(fm)
    vis = nav.connected_from(cm, (200 // nav.CELL, 300 // nav.CELL))
    check("nav: connected floor component seeded at the feet", vis.sum() > 2000 and not vis[280 // nav.CELL, 330 // nav.CELL], f"{vis.sum()} cells")
    check("nav: door & tree are not in the walkable component", not vis[150 // nav.CELL, 310 // nav.CELL] and not vis[85 // nav.CELL, 620 // nav.CELL], "")

    # camera tracking: the view shifts by 8 game px when the camera moves 8 px right
    tr = nav.CameraTracker()
    ok1, _ = tr.update(nav.game_view(synth(0)))
    ok2, err2 = tr.update(nav.game_view(synth(8)))
    check("nav: camera shift estimated", ok1 and ok2 and abs(tr.cam[0] - 8) <= 2 and abs(tr.cam[1]) <= 2, f"cam={tr.cam} err={err2:.1f}")
    tr2 = nav.CameraTracker()
    tr2.update(nav.game_view(synth(0)))
    other = Image.new("RGB", (1920, 1440), (10, 200, 30))
    ok3, _ = tr2.update(nav.game_view(other))
    check("nav: scene change detected", ok3 is False, f"ok={ok3}")

    # map + A*: from the feet to the door (off-floor -> snapped to the floor in front of it)
    wmap = nav.WalkMap()
    wmap.update(vis, (0.0, 0.0))
    path = wmap.plan((200.0, 300.0), (310.0, 160.0))
    check("nav: path to an off-floor door found", path is not None and len(path) >= 3, str(len(path) if path else None))
    if path:
        through_pit = any(280 <= x <= 380 and 260 <= y <= 340 for x, y in path)
        end = path[-1]
        check("nav: path avoids the pit and snaps to the floor in front of the door", not through_pit and abs(end[0] - 310) <= 18 and 178 <= end[1] <= 230, f"end={end} pit={through_pit}")
    far = wmap.plan((200.0, 300.0), (620.0, 85.0))
    check("nav: target deep in the void is unreachable", far is None, str(far and len(far)))
    # A* around the pit is longer than the straight line
    line = ((200.0 - 310.0) ** 2 + (300.0 - 178.0) ** 2) ** 0.5
    check("nav: detour path longer than straight line", path is not None and sum(((path[i + 1][0] - path[i][0]) ** 2 + (path[i + 1][1] - path[i][1]) ** 2) ** 0.5 for i in range(len(path) - 1)) > line, "")

    # dry-run solver: no keys, structured result, terminates
    sent = []

    class _K:
        def set_held(self, keys):
            sent.append(tuple(keys))

        def release_all(self):
            pass

    solver = nav.GoToSolver(lambda: synth(0), _K(), dry_run=True)
    res = solver.run(0.48, 0.33, timeout_s=1.2, use_bridge=False)
    check("nav: dry-run never presses keys", not any(k for k in sent), str(sent[:4]))
    check("nav: dry-run structured result", res["reason"] in ("timeout", "stuck", "no_path") and res["ticks"] >= 1, str({k: res[k] for k in ("reason", "ticks", "elapsed_s")}))


if __name__ == "__main__":
    test_detectors_on_saved_frames()
    test_layouts_and_overworld()
    test_dialogue_choice_detection()
    test_attack_bar_false_positives()
    test_stale_daemon_state_does_not_block()
    test_battle_intents()
    test_puzzle_perception()
    test_puzzle_solver_keys()
    test_dialogue_auto_advance()
    test_navigation()
    test_steering()
    test_daemon_with_injected_capture()
    test_reflex_aware_actions()
    print()
    if FAILURES:
        print(f"{len(FAILURES)} FAILED: {FAILURES}")
        sys.exit(1)
    print("ALL PASSED")
