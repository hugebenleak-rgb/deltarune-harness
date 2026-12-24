"""Push the playing model's streaming thoughts / answers to the live viewer page.

The viewer (game_harness/control_ui.py, or the older live_viewer.py) runs on the host
and serves an SSE page.  The harness streams the chat completion (stream=true) and calls
emit() for each delta; a daemon thread batches the events and POSTs them to
HARNESS_LIVE_URL (default http://127.0.0.1:8765/push).  Any failure is swallowed: the
game loop never blocks or crashes because the viewer is unreachable.

Disable with HARNESS_LIVE_URL=off.
"""
from __future__ import annotations

import os
import queue
import threading
import time

_URL = os.environ.get("HARNESS_LIVE_URL", "http://127.0.0.1:8765/push").strip()
_DISABLED = _URL.lower() in ("", "off", "0", "false", "no", "none")
_q: "queue.Queue[dict]" = queue.Queue(maxsize=4000)
_started = False
_lock = threading.Lock()


def _worker() -> None:
    import requests
    while True:
        batch = []
        try:
            batch.append(_q.get(timeout=0.20))
            while len(batch) < 80:
                try:
                    batch.append(_q.get_nowait())
                except queue.Empty:
                    break
        except queue.Empty:
            continue
        try:
            requests.post(_URL, json={"events": batch}, timeout=1.2)
        except Exception:
            pass  # viewer down/unreachable: never disturb the game


def _ensure() -> None:
    global _started
    if _started or _DISABLED:
        return
    with _lock:
        if _started:
            return
        _started = True
        threading.Thread(target=_worker, name="live-feed", daemon=True).start()


def emit(step: int, kind: str, text: str = "", meta: dict | None = None) -> None:
    """Queue one event for the viewer: kind in start|reasoning|content|end|info."""
    if _DISABLED:
        return
    try:
        _ensure()
        ev = {"ts": time.time(), "step": int(step), "kind": kind, "text": text or ""}
        if meta:
            ev["meta"] = meta
        _q.put_nowait(ev)
    except Exception:
        pass
