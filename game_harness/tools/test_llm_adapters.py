"""Offline/standalone tests for the LLM adapters — mainly OpenAI-compatible local endpoints.

No game interaction at all: builds a synthetic Observation + a tiny image, and calls
`OpenAICompatibleAdapter.decide()` against the local endpoint to prove the harness can
actually get a parsed decision out of the reasoning model.

    python game_harness/tools/test_llm_adapters.py            # helper tests only
    python game_harness/tools/test_llm_adapters.py --live     # also calls qwen4-35b-a3b
    python game_harness/tools/test_llm_adapters.py --live --base-url http://127.0.0.1:8080/v1 --model <your-model> --max-tokens 2048

The API key is read from the OPENAI_API_KEY environment variable and never printed.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from game_harness.adapters import extract_decision_from_reasoning  # noqa: E402
from game_harness.schema import Observation  # noqa: E402

CHECKS = 0
FAILS: list[str] = []


def check(cond: bool, msg: str) -> None:
    global CHECKS
    CHECKS += 1
    if not cond:
        FAILS.append(msg)
        print("  FAIL:", msg)


def read_key(name: str = "OPENAI_API_KEY") -> str:
    return os.environ.get(name, "").strip()


def test_reasoning_helper() -> None:
    print("== reasoning_content fallback helper ==")
    # final JSON inside a reasoning trace, with nested braces in the reasoning prose
    trace = (
        "The state looks like a battle menu... {not json} ... I'll output:\n"
        '{"reasoning": "想一下 {x}", "actions": [{"type": "wait", "duration_ms": 500}], "done": false}'
    )
    out = extract_decision_from_reasoning(trace)
    check(bool(out), "extracted some JSON")
    d = json.loads(out) if out else {}
    check(d.get("actions", [{}])[0].get("type") == "wait", "extracted the last decision object")
    check(extract_decision_from_reasoning("no json here") == "", "no JSON -> empty")
    check(extract_decision_from_reasoning("") == "", "empty input -> empty")
    check(extract_decision_from_reasoning('{"foo": 1}') == "", "JSON without actions/reasoning ignored")


def make_obs() -> Observation:
    return Observation(
        step_index=1, timestamp=time.time(), image_path="<synthetic>", width=320, height=240,
        window_title="DELTARUNE", hwnd=0, mean_luma=30.0, motion_score=0.0, is_dark_fade=False,
        screen_hint="dialogue_box", changed_ratio=0.0,
        last_actions=[{"type": "tap", "keys": ["enter"]}],
        extra={
            "battle": {"in_battle": True, "phase": "battle_menu", "tp_pct": 40.0,
                       "spareable_yellow": False, "party": {"kris": {"hp_pct": 100.0, "alive": True}}},
            "puzzle": None,
            "room": {"room": "room_field_example", "player": [100, 100], "objects": []},
            "dialogue": "* 示例对话。", "dialogue_new": True,
        },
    )


def test_live(base_url: str, model: str, max_tokens: int, use_vision: bool) -> None:
    print("== live call: %s @ %s (max_tokens=%d, vision=%s) ==" % (model, base_url, max_tokens, use_vision))
    key = read_key("OPENAI_API_KEY")
    if not key:
        print("  (skip: OPENAI_API_KEY env var not set)")
        return
    from PIL import Image  # noqa: E402
    from game_harness.adapters import OpenAICompatibleAdapter  # noqa: E402

    adapter = OpenAICompatibleAdapter(base_url=base_url, api_key=key, model=model,
                                      use_vision=use_vision, max_tokens=max_tokens, timeout_s=120)
    img = Image.new("RGB", (640, 480), (10, 10, 10))
    mem = "- [test] synthetic observation: battle menu open, tp 40%, enemy example"
    goal = "测试：看 observation，输出一个合法的 JSON 动作（wait 500ms 即可）。"
    t0 = time.time()
    try:
        dec = adapter.decide(make_obs(), img, mem, goal)
    except Exception as e:
        check(False, "live decide() raised: %r" % (e,))
        print("  ERROR:", e)
        return
    el = time.time() - t0
    check(isinstance(dec.actions, list), "decision.actions is a list")
    check(str(dec.reasoning) != "" or bool(dec.actions), "decision has reasoning or actions")
    print("  elapsed %.1fs; actions=%s; reasoning=%s" % (
        el, [a.type for a in dec.actions], (dec.reasoning or "")[:120].replace("\n", " ")))
    check(len(dec.actions) > 0, "live qwen returned at least one action")


def main() -> int:
    args = sys.argv[1:]
    base_url = "http://127.0.0.1:8080/v1"
    model = "qwen4-35b-a3b"
    max_tokens = 2048
    use_vision = True
    live = False
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--live":
            live = True
        elif a == "--base-url" and i + 1 < len(args):
            base_url = args[i + 1]; i += 1
        elif a == "--model" and i + 1 < len(args):
            model = args[i + 1]; i += 1
        elif a == "--max-tokens" and i + 1 < len(args):
            max_tokens = int(args[i + 1]); i += 1
        elif a == "--no-vision":
            use_vision = False
        i += 1
    test_reasoning_helper()
    if live:
        test_live(base_url, model, max_tokens, use_vision)
    print()
    if FAILS:
        print("FAILED %d / %d checks" % (len(FAILS), CHECKS))
        return 1
    print("ALL PASSED (%d checks)" % CHECKS)
    return 0


if __name__ == "__main__":
    sys.exit(main())
