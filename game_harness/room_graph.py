"""Per-run room knowledge: rooms seen (via the game bridge) and the exits that led where.

Stored in runs/<run_id>/rooms.json so the model can consult it across restarts:

    {"room_field_start": {"plot": 33, "size": [640, 1000], "objects": [...],
                          "exits": [{"via": "obj_doorA", "to": "room_field_forest"}]},
     ...}
"""

from __future__ import annotations

import json
import os
import threading
from typing import Dict, List, Optional

_LOCK = threading.Lock()


def _path(run_dir: str) -> str:
    return os.path.join(run_dir, "rooms.json")


def _load(run_dir: str) -> Dict[str, object]:
    try:
        with open(_path(run_dir), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save(run_dir: str, data: Dict[str, object]) -> None:
    try:
        os.makedirs(run_dir, exist_ok=True)
        tmp = _path(run_dir) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(tmp, _path(run_dir))
    except Exception:
        pass


def add_room(run_dir: str, state: Optional[Dict[str, object]]) -> None:
    if not state or not state.get("room"):
        return
    room = str(state["room"])
    with _LOCK:
        data = _load(run_dir)
        entry = data.setdefault(room, {})
        entry["plot"] = state.get("plot")
        entry["size"] = list(state.get("size") or [])
        objs = []
        for o in state.get("objects", []):  # type: ignore[union-attr]
            objs.append({"object": o.get("object"), "x": round(o.get("x", 0)), "y": round(o.get("y", 0))})
        entry["objects"] = objs
        entry.setdefault("exits", [])
        _save(run_dir, data)


def add_edge(run_dir: str, frm: str, via: str, to: str) -> None:
    if not frm or not to or frm == to:
        return
    with _LOCK:
        data = _load(run_dir)
        entry = data.setdefault(frm, {})
        exits: List[Dict[str, object]] = entry.setdefault("exits", [])  # type: ignore[assignment]
        if not any(e.get("via") == via and e.get("to") == to for e in exits):
            exits.append({"via": via, "to": to})
        _save(run_dir, data)


def exits_for(run_dir: str, room: Optional[str]) -> List[Dict[str, object]]:
    if not room:
        return []
    with _LOCK:
        data = _load(run_dir)
    entry = data.get(room) or {}
    return list(entry.get("exits", []) or [])
