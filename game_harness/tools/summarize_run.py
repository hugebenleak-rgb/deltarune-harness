from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def summarize_run(run_dir: Path, last_n: int = 12, since_step: int = 0) -> str:
    log_path = run_dir / "steps.jsonl"
    frames_dir = run_dir / "frames"
    mem_path = run_dir / "memory.md"

    if not log_path.exists():
        return f"No steps.jsonl found in {run_dir}"

    entries = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                step_idx = int((obj.get("obs") or {}).get("step_index", 0))
                if step_idx >= since_step:
                    entries.append(obj)
            except Exception:
                continue

    if not entries:
        return f"No entries with step_index >= {since_step} in {log_path}"

    hints = Counter()
    saved_count = 0
    mem_only_count = 0
    max_stuck = 0
    parse_failures = 0

    for e in entries:
        obs = e.get("obs") or {}
        dec = e.get("decision") or {}
        ext = e.get("extra") or {}
        hints[str(obs.get("screen_hint", "?"))] += 1
        img_p = str(obs.get("image_path", ""))
        if img_p.startswith("<memory:") or not img_p:
            mem_only_count += 1
        else:
            saved_count += 1
        max_stuck = max(max_stuck, int(ext.get("stuck_streak", 0)))
        if "Failed to parse JSON" in str(dec.get("reasoning", "")):
            parse_failures += 1

    total_pngs = len(list(frames_dir.glob("*.png"))) if frames_dir.exists() else 0
    first_step = int((entries[0].get("obs") or {}).get("step_index", 0))
    last_step = int((entries[-1].get("obs") or {}).get("step_index", 0))

    lines = [
        f"=== Run Summary: {run_dir.name} ===",
        f"Entries analyzed: {len(entries)} (steps {first_step} -> {last_step})",
        f"Disk PNGs in frames/: {total_pngs} | In this slice: saved={saved_count}, memory_only={mem_only_count}",
        f"screen_hint counts: {dict(hints)}",
        f"Max stuck streak: {max_stuck} | JSON parse failures: {parse_failures}",
        "",
        f"--- Last {min(last_n, len(entries))} steps ---",
    ]

    for e in entries[-last_n:]:
        obs = e.get("obs") or {}
        dec = e.get("decision") or {}
        ext = e.get("extra") or {}
        step = obs.get("step_index")
        hint = obs.get("screen_hint")
        motion = obs.get("motion_score")
        luma = obs.get("mean_luma")
        saved_flag = "DISK" if ext.get("frame_saved", not str(obs.get("image_path", "")).startswith("<memory:")) else "MEM"
        reasoning = str(dec.get("reasoning", "")).replace("\n", " ")[:180]
        acts = dec.get("actions") or []
        act_str = ", ".join(
            f"{a.get('type')}({','.join(a.get('keys') or [])}:{a.get('duration_ms')}ms)"
            for a in acts
        )
        lines.append(f"[step {step} | {hint} | m={motion} | l={luma} | {saved_flag}]")
        if reasoning:
            lines.append(f"  why: {reasoning}")
        if act_str:
            lines.append(f"  act: {act_str}")

    if mem_path.exists():
        mem_lines = mem_path.read_text(encoding="utf-8").splitlines()
        if mem_lines:
            lines.append("")
            lines.append("--- memory.md (tail 6) ---")
            lines.extend(mem_lines[-6:])

    return "\n".join(lines)


def main() -> int:
    p = argparse.ArgumentParser(description="Text-only digest generator for game_harness runs")
    p.add_argument("--run-dir", default="")
    p.add_argument("--last", type=int, default=12)
    p.add_argument("--since-step", type=int, default=0)
    args = p.parse_args()
    if not args.run_dir:
        p.error("--run-dir is required")
    print(summarize_run(Path(args.run_dir), last_n=args.last, since_step=args.since_step))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
