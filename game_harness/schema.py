from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class ActionStep:
    """One atomic input action in the game harness.

    Supported types:
      - tap: press and release a key (default hold_ms=90)
      - hold: hold a single key for duration_ms
      - combo: hold multiple keys simultaneously for duration_ms (e.g. ["x", "right"])
      - wait: wait duration_ms without pressing keys
      - confirm_text: tap z/enter `repeat` times with spacing
      - dialogue: harness keeps pressing enter through plain dialogue until the box closes or a
        real choice appears (stops immediately at choice_prompt); `repeat` = max presses
        (default 24)
      - go_to: walk to a point on screen (x, y normalised 0-1, current screenshot); the harness
        plans over the walkable floor (A*) and stops at the nearest floor spot in front of an
        off-floor object (door / sign / NPC)
      - battle: high-level battle intent (actor + command [+ target] [+ action]); validated and
        executed by the harness. Commands: fight, act, magic, item, mercy, defend. ACT needs
        command + target + action (three layers); spells need enough TP.
      - help: ask the human/Lead for help: target = the question. The harness pauses (the
        battle daemon keeps dodging), writes game_harness/runtime/help_request.json and
        waits for game_harness/runtime/help_answer.txt (up to ~40 min); the reply is
        appended to memory.md as "[harness] 求助回复: ...". Use when truly stuck.
    """

    type: str = "wait"
    keys: List[str] = field(default_factory=list)
    duration_ms: int = 120
    wait_after_ms: int = 180
    repeat: int = 1
    # battle intent fields (type == "battle");
    # go_to: x / y = normalised screen target (0-1)
    actor: str = ""
    command: str = ""
    target: str = ""
    action: str = ""
    x: Optional[float] = None
    y: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ActionStep":
        keys = data.get("keys") or []
        if isinstance(keys, str):
            keys = [keys]
        if not keys and "key" in data and data["key"]:
            keys = [str(data["key"])]
        return cls(
            type=str(data.get("type", "wait")).lower(),
            keys=[str(k).lower() for k in keys],
            duration_ms=int(data.get("duration_ms", 120)),
            wait_after_ms=int(data.get("wait_after_ms", 180)),
            repeat=max(1, int(data.get("repeat", 1))),
            actor=str(data.get("actor") or ""),
            command=str(data.get("command") or ""),
            target=str(data.get("target") or ""),
            action=str(data.get("action") or ""),
            x=(float(data["x"]) if data.get("x") is not None else None),
            y=(float(data["y"]) if data.get("y") is not None else None),
        )


@dataclass
class Observation:
    step_index: int
    timestamp: float
    image_path: str
    width: int
    height: int
    window_title: str
    hwnd: int
    mean_luma: float
    motion_score: float
    is_dark_fade: bool
    screen_hint: str
    changed_ratio: float
    changed_bbox: Optional[List[int]] = None
    ocr_text: Optional[str] = None
    last_actions: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentDecision:
    """Structured output returned by any LLM / DSH subagent adapter."""

    actions: List[ActionStep] = field(default_factory=list)
    reasoning: str = ""
    hypothesis: str = ""
    memory_update: Optional[str] = None
    done: bool = False
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "actions": [a.to_dict() for a in self.actions],
            "reasoning": self.reasoning,
            "hypothesis": self.hypothesis,
            "memory_update": self.memory_update,
            "done": self.done,
            "raw_response": self.raw_response[:1000] if self.raw_response else "",
        }
