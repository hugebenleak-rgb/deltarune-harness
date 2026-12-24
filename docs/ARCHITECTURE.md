# Architecture

```
                 ┌──────────────────────────── control_ui.py (web UI, :8765) ─────────────────────────┐
                 │  settings (LLM/run)            start/stop harness & game        live SSE + /shot   │
                 └───────────┬───────────────────────────────┬──────────────────────────────▲─────────┘
                             │ writes ui_config.json          │ spawns run_play.py            │ /push (live_feed)
                             ▼                               ▼                               │
   DELTARUNE.exe  ◄──SendInput/GDI──  game_harness (run-agent)  ──HTTP──►  LLM endpoint (OpenAI-compat / dsh)
        │                                    │  ▲                              │
        │ GML bridge (data.win) writes       │  │ JSON decisions (actions)     │
        ▼                                    ▼  │
   game_harness/runtime/*.txt  ──reads──►  bridge.py / battle.py (reflex daemon) / perception.py
   (room_state, bullets, attack,     │
    overworld, battle_cmd)           └─► harness.py: capture → story pass → decide → execute → memory
```

## 1. Observation

`harness.capture()` grabs the game window (GDI), computes a small CV summary (mean luma, motion,
dark-fade), and reads the bridge state. `bridge.refine_hint()` turns the combination of the CV
hint and the bridge flags into one of: `dialogue_box`, `menu_open`, `cutscene`, `active`,
`battle_menu`, `battle_dodge`, ... The observation handed to the model contains:

- step number, window, hint, motion, party HP/TP, battle phase/actor/menu options,
- a `room` summary: room name, plot flag, player position, nearby interactables with
  coordinates, exits remembered from previous visits (`room_graph.py`),
- new dialogue text and the last `memory.md` lines.

The raw screenshot can be given to the model too (`--save-frames`), but the main path is
**text-only** (`--no-vision`): the bridge exports everything the model needs.

## 2. The LLM loop (`cli.py` `run-agent`, `harness.py`)

1. capture + build observation;
2. **story pass** (`story_pass`): auto-advance dialogue (`dialogue.advance_dialogue_hold` holds
   the confirm key and stops when the box closes / a choice appears / a timeout), wait out
   cutscenes, skip battle intro text; stop at a choice prompt, free roam, menu or battle;
3. if the LLM is thinking and a dialogue/cutscene starts, **interrupt**: set
   `adapter.cancel_event` (the streaming call closes its response and raises `LLMCancelled`),
   discard the decision (it is not written to memory) and go back to step 1;
4. otherwise `adapter.decide(obs, img)`: the model returns JSON
   `{"reasoning": "...", "memory_update": "...", "actions": [...], "done": false}`;
   `adapters.py` streams reasoning/content and pushes them to the UI via `live_feed.py`;
5. `memory_update` is appended to `runs/<run_id>/memory.md`; actions are validated and executed
   (`_run_action`): key holds/taps, `go_to` (bridge-guided path walking in `navigate.py`),
   `battle` (FIGHT/ACT/MAGIC/ITEM/MERCY/DEFEND → `battle_cmd.txt`), `dialogue`, `puzzle`,
   `wait`, ...
6. capture again; results/errors are fed into the next prompt.

Story state: the harness is not a blind key-masher — `story_pass` and the interrupt rule let the
model skip cutscenes/dialogue without wasting tokens, and the prompt/observation tell it where
it is (room, plot, save points, puzzle hints).

## 3. Battle reflex (`battle.py`)

A background daemon thread (`BattleReflexDaemon`) polls the bridge at ~18 Hz while a battle is
live and acts at frame level:

- **Attack bar**: when `attack.txt` shows a live bolt, press the confirm key so the press lands
  in the game's scoring window (`-5 < close < 15`); the attack damage is then read back from the
  battle feedback.
- **Dodge**: when a dodge soul exists, `compute_dodge_keys_bridge()` picks the held direction(s)
  for the next frame:
  - hazards = bullets with `dmg` truthy, minus harmless/whitelisted objects; box-frame hazards
    become strips; moving boxes are tracked with their velocity (`box_v`) and clamped
    (game-accurate clamp margins); the planner does a 14-frame rollout over the candidate
    directions (4 axis + diagonals) with the game's movement rules, scores survival/clearance
    and adds hysteresis to avoid jitter.
  - The **learned policy** (`policy_dodge.py` → `dodge_model/out/policy_graze.pt`) is used when
    `_policy_preferred(state)` says this is a known forest fight (room + bullet-object whitelist);
    King and unknown fights use the planner. `HARNESS_DODGE_POLICY=off` forces the planner.
- Debug: `HARNESS_DODGE_DEBUG=1` / `HARNESS_ATTACK_DEBUG=1` write `runtime/*_debug.jsonl`;
  `tools/compare_dodge_debug.py` replays a debug log through the offline planner;
  `tools/eval_king_dodge_strict.py` evaluates the planner against recorded King segments with
  game-accurate rules (diagonal speed, clamp, spike reach, i-frames, box motion).

The LLM only decides battle-menu moves: `battle_direct.py` translates a validated order
(actor, command, spell/act/item, target, TP cost) into the direct command file; afterward the
harness reads the result back (`battle_feedback.py`).

## 4. Memory and runs

`game_harness/runs/<run_id>/`:

- `memory.md` — the model's notebook (`- [HH:MM:SS step N] ...`), last 20 lines are in each prompt;
  harness notes (auto-advance, go_to results, battle results, puzzle results, dialogue text)
  are appended by the harness;
- `dialogue.md` — every distinct dialogue text seen;
- `steps.jsonl` — per-step observation/decision/result records;
- `state.json` — current step index, last actions, last frame;
- `frames/` — screenshots according to `--save-frames all|review|none` (+ `--save-every N`);
- `ui_harness.log`, `ui_game.log` — output of processes spawned by the web UI.

## 5. Web control UI (`control_ui.py`)

A stdlib `ThreadingHTTPServer` (default `0.0.0.0:8765`) serving one HTML page with four tabs:

- **Console**: status pills (game / harness / phase / room / step / model), buttons
  *开始* (game + save + harness), *只启动游戏并读档*, *只启动 harness*, *停止 harness*,
  *停止游戏*; live game screenshot (`/shot` ← `runtime/latest.png`, refreshed ~1.5 s); tails of
  the harness log and `memory.md`.
- **Settings**: adapter (`openai` / `dsh`), base URL, API key, model, provider/reasoning_effort/
  max_tokens (dsh), timeout, steps, run id, save-frames policy, dodge device (`cpu`/`auto`),
  no-vision, battle reflex, auto load save, goal, extra args → `runtime/ui_config.json`;
  "test connection" calls `{base_url}/models`.
- **Live output**: SSE stream of the model's reasoning/content (`/events`, fed by
  `POST /push` from `live_feed.py`).
- **Guide**: serves `README.md` (`/readme`).

Other endpoints: `GET /api/state`, `GET/POST /api/config`, `POST /api/test`, `POST /api/start`,
`POST /api/stop`, `POST /api/game/start`, `POST /api/game/stop`, `GET /shot`,
`GET /log?which=harness|game`, `GET /memory`. On Windows it checks processes with PowerShell
(`Get-CimInstance Win32_Process`) and stops them with `taskkill`.

`load_save.py` drives the Deltarune 1.41-style launcher (chapter select → 游玩 → in-game file
select) using the bridge state as feedback, and `start_ui`/`start_ui.bat`-style scripts are
trivial wrappers around `python game_harness/control_ui.py`.

## 6. Input & display (`win_backend.py`)

- Keyboard: `SendInput` with scan codes (hold/tap); the game window must be foreground —
  `GameHarness.focus()` activates it.
- Capture: GDI `BitBlt` of the window's client area (the game does not need to be visible on
  screen, but its session/desktop must exist and the window must not be minimized).
- The harness is Windows-only.

## 7. Adapters (`adapters.py`)

- `OpenAICompatibleAdapter`: stateless HTTP chat completion with streaming
  (`HARNESS_LLM_STREAM`), tolerant JSON extraction (including JSON inside `reasoning_content`),
  cancellation via `cancel_event`, configurable timeout / max_tokens / reasoning_effort.
- `DSHSubagentAdapter`: talks to a DeepSeek Harness sub-agent session through its local bridge
  file (`~/.dsh/antigravity-tool-bridge.json`).

## 8. Tests

Offline scripts under `game_harness/tools/test_*.py` cover: bridge parsing, bullet-bridge
parsing, battle command validation, battle feedback, dodge policy & planner, room summaries,
dialogue handling, puzzles, overworld dodge, death rescue, goto simulation. Recorded game frames
are optional; when absent the relevant checks print `[SKIP]`.

## 9. Known limitations

- Chapter 1 only; Chinese-UI-specific text prompts (the harness logic itself is language
  agnostic).
- Windows only; one game window; single harness instance per run id.
- The game window must stay foreground for input (the harness focuses it before acting).
- The launcher/save flow assumes the 1.41 layout (`load_save.py`).
- A weak or slow model will stall; a 30B-class text model with ~240 s timeout was used in the
  recorded run.
- The web UI has no authentication.
