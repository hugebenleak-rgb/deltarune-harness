"""Help signal: the playing model can ask the human/assistant for help when stuck.

Flow
----
1. The model emits ``{"type": "help", "target": "<question>"}`` (the question may also be
   in ``action``/``command``; the reasoning is appended when none is given).
2. The harness writes ``game_harness/runtime/help_request.json`` (pending=true) and waits
   for ``game_harness/runtime/help_answer.txt`` (mtime newer than the request), polling
   every 2 s up to ``timeout_s`` (default 40 min).  The battle daemon keeps dodging in
   its own thread while the main loop waits.
3. The assistant (Lead) answers by writing the guidance into help_answer.txt.  The harness
   appends the reply to memory.md as ``[harness] 求助回复: ...`` and the model reads it in
   the next prompt.  The request is marked pending=false / answered_ts=...

No-op if the files cannot be written (the game loop never crashes because of help).
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Optional

_RT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runtime")
REQUEST_PATH = os.path.join(_RT, "help_request.json")
ANSWER_PATH = os.path.join(_RT, "help_answer.txt")
LOG_PATH = os.path.join(_RT, "help_log.md")


def request_path() -> str:
    return REQUEST_PATH


def answer_path() -> str:
    return ANSWER_PATH


def write_request(question: str, context: Optional[Dict[str, Any]] = None,
                  timeout_s: float = 2400.0) -> Dict[str, Any]:
    os.makedirs(_RT, exist_ok=True)
    req: Dict[str, Any] = {
        "id": "help-" + time.strftime("%Y%m%d-%H%M%S"),
        "ts": time.time(),
        "pending": True,
        "question": (question or "").strip()[:4000],
        "context": context or {},
        "wait_timeout_s": timeout_s,
    }
    tmp = REQUEST_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(req, f, ensure_ascii=False, indent=2)
    os.replace(tmp, REQUEST_PATH)
    # a new request must not consume an old answer: archive the previous answer file
    try:
        if os.path.exists(ANSWER_PATH):
            os.replace(ANSWER_PATH, ANSWER_PATH + ".old")
    except Exception:
        pass
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write("\n## %s  step=%s room=%s\n\n**问**：%s\n\n" % (
                req["id"], req["context"].get("step"), req["context"].get("room"),
                req["question"] or "（无文字）"))
    except Exception:
        pass
    return req


def wait_for_answer(req: Dict[str, Any], timeout_s: float = 2400.0,
                    poll_s: float = 2.0, log_fn=None) -> Optional[str]:
    """Block until help_answer.txt is newer than the request (or timeout)."""
    t0 = time.time()
    ts = float(req.get("ts") or t0)
    last_note = 0.0
    while time.time() - t0 < timeout_s:
        try:
            if os.path.exists(ANSWER_PATH):
                m = os.path.getmtime(ANSWER_PATH)
                if m >= ts - 0.5:
                    with open(ANSWER_PATH, "r", encoding="utf-8", errors="replace") as f:
                        ans = f.read().strip()
                    if ans:
                        return ans[:6000]
        except Exception:
            pass
        if log_fn is not None and time.time() - last_note > 600:
            last_note = time.time()
            try:
                log_fn("[harness] 求助等待中…（已等 %.0fs；把回复写进 game_harness/runtime/help_answer.txt 即可）"
                       % (time.time() - t0))
            except Exception:
                pass
        time.sleep(poll_s)
    return None


def mark_answered(req: Dict[str, Any], answer: Optional[str]) -> None:
    try:
        req = dict(req or {})
        req["pending"] = False
        req["answered_ts"] = time.time()
        req["answer_preview"] = (answer or "")[:500]
        tmp = REQUEST_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(req, f, ensure_ascii=False, indent=2)
        os.replace(tmp, REQUEST_PATH)
    except Exception:
        pass
    try:
        if answer:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write("**答**：%s\n" % (answer or "")[:4000])
    except Exception:
        pass
