# DELTARUNE Harness — a text-only LLM plays DELTARUNE

An autonomous agent that plays **DELTARUNE Chapter 1** (PC, Chinese UI) from start to finish:
a capable text-only LLM reads a compact structured observation of the game, writes a JSON
action plan, and the harness executes it with real keyboard input — while a **fast local reflex
layer** handles the parts that need frame-level reactions (attack-bar timing and bullet-hell
dodging) completely outside the LLM's turn.

It also ships a **single-file web control UI** for setting up the model endpoint, starting and
stopping the harness and game, watching the model's reasoning/answer stream live, and viewing
the latest screenshot and logs.

> In the recorded run used to build this project, the harness played Chapter 1 from the
> opening to the ending (King defeated, epilogue reached) with a local 30B-class text-only
> model — no vision, no manual gameplay after the start. That is a single playthrough of a
> 2D RPG; treat it as a demo, not a benchmark.

**中文说明见 [README.zh-CN.md](README.zh-CN.md).**

---

## Highlights

- **LLM plays, reflex layer survives.** Per-frame things are handled by a daemon process
  thread in the harness: the attack bar is timed from the game's own bar state, and bullets are
  dodged by a planner that models the exact hitboxes (soul, damaging bullets, box frame hazards,
  moving boxes, clamp margins, i-frames) with a 14-frame lookahead. The LLM only decides
  battles' commands (FIGHT / ACT / MAGIC / ITEM / MERCY / DEFEND), exploration and dialogue.
- **GML bridge instead of OCR.** A small GML patch appended to the game's `obj_time` step
  exports state to text files every frame/every 8 frames: room, plot, interact flag, party
  HP/TP, battle menu state, every bullet's position/velocity/hitbox, the attack-bar state,
  dialogue text, interactable object positions, save-point markers. The harness reads those files.
- **Story-aware loop.** Auto-advance dialogue (hold the confirm key), wait out cutscenes,
  interrupt (and discard) an in-flight LLM call when a cutscene starts, skip battle text, choose
  battle targets from the live menu, and avoid fighting the story.
- **Optional learned dodge policy.** `dodge_model/` contains a small CNN policy (115,882
  parameters, 6×43×43 grid input, 9 actions) trained with BC + DAgger + PPO + a graze reward on
  a simulator that mirrors the bridge bullet data. It is used for the forest enemies; the King
  fight uses the planner. CPU inference is fast enough (the V100 in the original setup was
  reserved for the LLM).
- **One-page web UI** (`game_harness/control_ui.py`): model endpoint / key / model / run options
  (saved to `game_harness/runtime/ui_config.json`), **Start / Stop** for the harness and game
  (including automatic save loading), **live** streaming of reasoning and answer (SSE),
  latest game screenshot, harness/memory tails, and the README itself.
- **Offline tests** for bridge parsing, dodge planner against recorded states, dialogue,
  puzzles, adapters, etc.

---

## Repository layout

```
run_play.py                     launcher equivalent to `python -m game_harness` (for Pythons that ignore cwd/PYTHONPATH)
game_harness/
  cli.py                        CLI: launch / status / step / seq / sweep / hold / run-agent / ...
  harness.py                    GameHarness: capture, memory, action execution, dialogue, state
  battle.py                     battle reflex daemon + bullet-dodge planner (+ attack-bar timing)
  battle_direct.py              executing battle commands in the menu (FIGHT/ACT/MAGIC/ITEM/MERCY)
  battle_feedback.py            reading battle results back from the bridge
  bridge.py                     parsing the bridge's runtime/*.txt files
  adapters.py                   LLM adapters: OpenAI-compatible HTTP + DeepSeek Harness (dsh)
  dialogue.py                   dialogue auto-advance (hold confirm)
  navigate.py                   go_to: bridge-guided path walking
  perception.py                 screen analysis (CV fallback: dark fade, hints, puzzle tiles)
  policy_dodge.py               bridge state -> policy obs -> action (with planner fallback)
  overworld_dodge.py            overworld bullet avoidance
  puzzles.py / puzzle_suits.py  glow-tile puzzle / card-suit puzzle helpers
  room_graph.py                 remembers rooms/exits/costs between steps
  control_ui.py                 ★ unified web control UI (port 8765)
  load_save.py                  launcher chapter-select -> 游玩 -> file select -> load
  live_feed.py                  pushes model reasoning/answer to the UI (SSE)
  live_viewer.py                the older standalone live viewer (kept for reference)
  win_backend.py                Win32 input (SendInput scan codes) + window capture (GDI)
  schema.py                     Observation / ActionStep dataclasses
  tools/                        tests (test_*.py), evaluation scripts, bridge build helpers
    gml_patch/bridge_append.gml the bridge GML (appended to obj_time's Step)
    gml_patch/inject_bridge.csx UndertaleModTool script that appends it to data.win
    gml_patch/build_bridge.py   -- helper: substitute runtime root, build the patched data.win
    send_keys.py                send keys to the game window from a shell
dodge_model/                    dodge-policy training/eval/inference code + weights (out/)
  out/policy_graze.pt           115,882-param policy (torch)
  out/policy_npz.npz etc.       numpy fallbacks / old checkpoints
docs/ARCHITECTURE.md            how the pieces fit together
docs/DEVLOG.md                  development log: what was added/changed and which bugs were fixed (2026-12-21 → 12-24)
docs/BRIDGE.md                  build the bridge `data.win` + runtime file format
examples/GOAL.example.zh.txt    the --goal prompt used in the recorded run
```

You supply your own game files: copy your DELTARUNE installation to `DELTARUNE/` in the repo
root (the default exe path is `<repo>\DELTARUNE\DELTARUNE.exe`) — or pass `--exe` to `launch`.
**No game files, `data.win`, saves, extracted assets, or recorded dialogue are included here.**

---

## Requirements

- **Windows 10/11** (x64). The harness sends keyboard input with Win32 `SendInput` and captures
  the game window with GDI; there is no Linux/macOS port.
- **Python 3.10+** (tested with 3.11 / 3.12): `pip install -r requirements.txt`
  (`numpy`, `pillow`, `requests`; `torch` is optional and only needed for the learned policy —
  inference falls back to the numpy weights).
- **DELTARUNE** (PC). The save-loader assumes the 1.41-style launcher (chapter select →
  "游玩" → in-game file select); adapt `load_save.py` if your build differs.
- **UndertaleModTool** CLI, *only* to build the bridge `data.win` (not bundled).
- A model endpoint: any OpenAI-compatible HTTP server (llama.cpp, vLLM, Ollama, a hosted
  endpoint, ...) or the DeepSeek Harness (dsh) sub-agent bridge.
- Optional: a CUDA GPU for `torch` inference; CPU is fine for the small policy.

---

## Quick start

```powershell
git clone https://github.com/<you>/deltarune-harness.git
cd deltarune-harness
python -m venv .venv; .\.venv\Scripts\activate
pip install -r requirements.txt

# 1) Put your game here (or adjust DEFAULT_EXE in game_harness/harness.py):
#    .\DELTARUNE\DELTARUNE.exe  and  .\DELTARUNE\chapter1_windows\data.win
#    (copy your whole DELTARUNE installation folder to .\DELTARUNE\)

# 2) Build the bridge data.win (see docs/BRIDGE.md for the details):
#    - export chapter-1 code with UndertaleModTool's ExportAllCode.csx
#    - then:
python game_harness/tools/gml_patch/build_bridge.py `
    --umt "C:\path\to\UndertaleModCli.exe" `
    --source "C:\path\to\a\clean\chapter1\data.win"
#    -> writes game_harness/tools/gml_patch/ch1_data_harness_build.win
#    - back up your original and copy the build over DELTARUNE\chapter1_windows\data.win

# 3) Start the web control UI and open http://127.0.0.1:8765/
python game_harness/control_ui.py --port 8765
```

In the UI: **设置** → adapter `openai`, Base URL (e.g. `http://127.0.0.1:8080/v1`), API key,
model → **保存设置** → **测试模型连接** → **▶ 开始（启动游戏+读档 + harness）** → watch
**实时输出**. Stop with **■ 停止 harness**; the game keeps running.

### Manual CLI (no UI)

```powershell
# launch the game if it is not running
python run_play.py --run-id run_play launch --wait 30 --exe "C:\path\to\DELTARUNE\DELTARUNE.exe"
# load a save (Deltarune 1.41 launcher layout)
python game_harness/load_save.py run_play

# run the agent loop (OpenAI-compatible endpoint)
$env:HARNESS_LIVE_URL = "http://127.0.0.1:8765/push"   # optional: stream to the UI
$env:HARNESS_DODGE_DEVICE = "cpu"
python run_play.py --run-id run_play run-agent `
    --adapter openai --base-url http://127.0.0.1:8080/v1 --api-key <key> --model <model> `
    --no-vision --steps 300 --llm-timeout 240 --save-frames review --save-every 30 `
    --goal "Play DELTARUNE Chapter 1 from a new save."
```

`--adapter dsh` uses the DeepSeek Harness sub-agent bridge instead of HTTP (see
`game_harness/adapters.py`). `examples/GOAL.example.zh.txt` is the prompt used in the recorded
Chinese run.

---

## How it works (short version)

1. **Bridge → state.** The patched `obj_time` Step writes `room_state.txt` (~8 Hz) and, while
   relevant, `bullets.txt` / `attack.txt` / `overworld.txt` (every game frame) into
   `game_harness/runtime/`. They contain the room name, plot flag, `global.interact`,
   player/party, battle phase, menu state, all damaging bullets with their hitboxes and
   velocities, the attack-bar state, dialogue text and interactable objects.
2. **Harness loop.** Capture/read state → refine the hint (dialogue / battle / menu /
   cutscene / free) → auto-advance story text or wait out cutscenes → if the LLM is thinking
   and a cutscene/dialogue starts, cancel the call (its answer is discarded, not remembered) →
   otherwise ask the model for a JSON plan, validate and execute it (hold/tap keys, `go_to`,
   battle commands, dialogue action, puzzle macros, ...) → append results to `memory.md`.
3. **Battle reflex.** When the bridge reports a battle, a background daemon takes over the
   frame-level control: attack-bar timing and dodging. The LLM is only asked for battle-menu
   decisions between enemy turns.
4. **Memory.** `runs/<run_id>/memory.md` is the model's notebook (last 20 lines included in
   each prompt; full dialogue logged to `dialogue.md`), `steps.jsonl` records every step's
   observation/decision.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/BRIDGE.md](docs/BRIDGE.md).

---

## Tests

The test scripts are plain Python (no pytest needed) and mostly offline:

```powershell
python game_harness/tools/test_bullet_bridge.py
python game_harness/tools/test_battle_direct.py
python game_harness/tools/test_dialogue.py
python game_harness/tools/test_policy_dodge.py
python game_harness/tools/test_room_summary.py
python game_harness/tools/test_battle_feedback.py
python game_harness/tools/test_suits_puzzle.py
python game_harness/tools/test_overworld_dodge.py
python game_harness/tools/test_death_rescue.py
# ... plus: eval_king_dodge_strict.py (offline King-fight dodge evaluation),
# compare_dodge_debug.py (compare daemon keys vs. the offline planner on a recorded debug log)
```

Some checks need recorded game frames (screenshots) or a `runs/<run>/` directory; they print
`[SKIP]` and continue when those private recordings are absent.

---

## Configuration / environment variables

| Variable | Meaning |
|---|---|
| `OPENAI_BASE_URL`, `OPENAI_API_KEY` | defaults for `--base-url` / `--api-key` |
| `HARNESS_LIVE_URL` | URL the harness pushes reasoning/answer events to (default `http://127.0.0.1:8765/push`; `off` disables) |
| `HARNESS_LLM_STREAM` / `HARNESS_LLM_STREAM_STRICT` | stream the chat completion (`0` disables; strict errors on stream problems) |
| `HARNESS_DODGE_POLICY` | `0`/`off` → force the max-min planner; default auto (policy for known forest fights, planner for King) |
| `HARNESS_DODGE_DEVICE` | `auto` (default) or `cpu` for the learned policy |
| `HARNESS_DODGE_ORDER` | `auto` / `policy` / `planner` |
| `HARNESS_DODGE_DEBUG`, `HARNESS_ATTACK_DEBUG` | write `runtime/dodge_debug.jsonl` / `attack_debug.jsonl` |
| `HARNESS_OW_DODGE` | overworld bullet avoidance toggle |
| `HARNESS_ROOT` | root directory used by `game_harness/tools/gml_patch/*.csx` scripts (defaults to the current directory) |

---

## Legal / fair use

- This is an unofficial, non-commercial fan research project. **DELTARUNE** and all related
  assets are © Toby Fox. Not affiliated with or endorsed by Toby Fox or the DELTARUNE team.
- **No game content is distributed in this repository**: no `data.win`, no game binaries or
  assets, no save files, no extracted code/dialogue, no screenshots of the game, no recorded
  playthrough logs. `dodge_model/out/*.pt` are model weights trained by this project's own
  simulator.
- Building the bridge modifies **your own local copy** of `chapter1_windows\data.win` so that
  the harness can read the game state while you play single-player offline. Do not distribute
  the patched file or any extracted game data. Check the game's terms for your jurisdiction and
  use case; use at your own risk.
- The web UI has **no authentication** and is meant for a local or trusted LAN machine.

## Acknowledgements

- Toby Fox — DELTARUNE.
- krzys-h and contributors — UndertaleModTool (GML export/recompile and `data.win` handling).
- The DeepSeek Harness team — DSH, used as one of the two LLM adapters.
- The local model servers (llama.cpp/vLLM compatible) used during development.

## License

MIT — see [LICENSE](LICENSE). (Your copy of DELTARUNE is not covered by this license.)
