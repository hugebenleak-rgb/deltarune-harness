# The GML bridge (state export)

The harness never has to eyeball the game in order to play it: a small piece of our own GML is
appended to the game's `obj_time` Step (`gml_Object_obj_time_Step_1`), and every frame / every 8
frames it writes text files describing the live game state. `game_harness/bridge.py` reads them.

The sources live in `game_harness/tools/gml_patch/`:

| File | Purpose |
|---|---|
| `bridge_append.gml` | the bridge GML (appended to `obj_time`'s Step). Contains the placeholder `__HARNESS_ROOT__` for the runtime directory. |
| `inject_bridge.csx` | UndertaleModTool script: reads the exported GML of `gml_Object_obj_time_Step_1`, appends `bridge_append.gml`, recompiles it back into `data.win`. |
| `build_bridge.py` | helper: substitutes `__HARNESS_ROOT__` with your absolute repo root, writes `bridge_append_build.gml` + `inject_bridge_build.csx`, runs the UndertaleModTool CLI. |
| `inject_ow_nodmg.csx` | **optional** gameplay tweak: makes overworld bullets deal 0 damage (used in the recorded run; not required). |
| `dump_*.csx` | small inspection scripts (object parents, sprites, room layout). |
| `bridge_append_build.gml`, `inject_bridge_build.csx`, `*.win` | generated; git-ignored (never commit game binaries). |

## Building the patched `data.win`

You need your own clean copy of `DELTARUNE\chapter1_windows\data.win` and the **UndertaleModTool
CLI** (`UndertaleModCli.exe`, from the UndertaleModTool releases — not bundled).

1. **Export the chapter-1 code** with UndertaleModTool: open your clean chapter-1 `data.win` and run
   the bundled script `ExportAllCode.csx`, choosing the directory
   `<repo>\exported_data\chapter1\code\CodeEntries`. (This folder must contain
   `gml_Object_obj_time_Step_1.gml`.) This is decompiled game code — keep it local, it is
   git-ignored and must not be redistributed.
2. **Build:**

   ```powershell
   python game_harness/tools/gml_patch/build_bridge.py `
       --umt "C:\path\to\UndertaleModCli.exe" `
       --source "C:\path\to\clean\chapter1_windows\data.win"
   ```

   The script bakes your absolute repo root into the bridge (the game writes its runtime files to
   `<repo>\game_harness\runtime\` — GameMaker's `file_text_open_write` needs an absolute path), then
   runs `UndertaleModCli load <source> -s inject_bridge_build.csx -o ch1_data_harness_build.win`.
   (`--root` overrides the root, `--output` the output path, `--force` overwrites.)
3. **Install:** back up `chapter1_windows\data.win`, then copy `ch1_data_harness_build.win` over it.
   Restart the game.

The inject script checks for the marker `harness bridge` in the source so it cannot double-append;
start from the *clean* (unpatched) `data.win` if you rebuild.

## Runtime files (`<repo>\game_harness\runtime\`)

All files are plain UTF-8 text, rewritten in place. The harness tolerates torn reads (retries on
missing trailing lines).

### `room_state.txt` — overworld & general state (~8 Hz)

```
room=room_cc_throneroom          room_get_name(room)
plot=175                         global.plot
size=640,480                     room_width, room_height
facing=0                         global.facing
player=440,492                   obj_mainchara x,y
grid=20,640,480                  grid step, width, height
<rows of '#'/'.'>                walkability grid sampled every 20 px against obj_solidblock
obj=<object>,<x>,<y>,<l>,<t>,<r>,<b>   one line per obj_interactable (doors, save points, NPCs)
marker=...                       save-point / room markers
flags=...                        relevant story flags
mhp=..., mmax=..., mat=...       party HP max / current / ...
boss=..., bossid=...             boss state
battle=..., enem=..., act=..., spell=..., item=...
interact=<global.interact>,<global.menuno>,<instance_number(obj_writer)>
dlg=<text>                       current dialogue text (single line, if any)
```

`interact` drives the story state machine: `0` free roam, `1` talking/dialogue, `2` encounter,
`3` cutscene, `5` pause menu, `6` item use; `menuno = 5` is the pause menu; `instance_number(obj_writer) > 0`
means a textbox is live even when `interact` is still 2 (post-battle dialogue).

`bullets.txt`, `attack.txt` and `overworld.txt` are rewritten **every game frame** only while
relevant (a dodge soul exists / the attack bar is active / overworld bullets exist).

### `bullets.txt` — bullet hell data (v4+, fields added over versions)

```
soul=<x>,<y>,<bbox_l>,<bbox_t>,<bbox_r>,<bbox_b>[,<invuln>...]
wall=<...>                       playfield walls of the current battle
box=<l>,<t>,<r>,<b>              the bullet box (moves in some attacks)
bl=<...>                         one line per bullet, 12 fields:
                                 object name, x, y, w, h, hspeed, vspeed, bbox…, mdx, mdy, dmg
```

Key facts the dodge planner relies on:

- **`dmg`** (last field) marks whether a bullet is harmful. Only `obj_collidebullet` descendants
  hurt: `obj_regularbullet`, `obj_regularbullet_permanent`, `obj_skychain`, `obj_fadechain`,
  `obj_growtangle_bouncer`. `obj_chainpiece`, `obj_wavechain`, `obj_finalchain`, `obj_chainking`
  are cosmetic/harmless and are filtered out.
- **`mdx/mdy`** is the bullet's *actual displacement* since the previous frame (v16). Some
  hazards (King's chain pieces) are moved by rewriting their x/y each frame while
  `hspeed=vspeed=0`; the planner uses `mdx/mdy` to extrapolate them.
- **Box-frame hazards**: `obj_growtangle_bouncer` and the big `obj_regularbullet_permanent`
  (`spr_battlebg_spikes`) are the box's frame; the soul is clamped *inside* the box. The planner
  treats the frame as four strips (`BORDER_THICKNESS=20`, `FRAME_THICKNESS=12`) and uses the
  game's clamp margins (solid bbox L/T=6, R/B=5; chain L/T=7, R/B=5; plus the soul half-size).
- **Moving boxes**: a `wavechain` box (`106×66`) moves vertically; the box velocity is taken
  from the box/bouncer bullet's `hspeed/vspeed` or `mdx/mdy`, else estimated by the daemon from
  consecutive `box=` reads. Clamping against the *moved* box and pulling toward its center fixes
  the corner-hug deaths seen with a static clamp.

### `attack.txt` — attack-bar timing (v15)

State of `obj_attackpress`: per-bolt position / `boltspeed` / the press spot / `boltchar` (party
slot) / `flag13` (one button for all vs. per-slot) and the acceptance window
(`-5 < close < 15`, scored 100..150 by `close`). The daemon presses the confirm key so the press
lands inside the window (read in Draw before `boltx += 1`). `HARNESS_ATTACK_DEBUG=1` dumps
sampled state to `runtime/attack_debug.jsonl`.

### `overworld.txt` — overworld bullets (v5)

Player bbox / battle-mode flag + every `obj_overworldbulletparent` (active, damage). Used by
`overworld_dodge.py` (the optional `inject_ow_nodmg.csx` patch disables overworld bullet damage
entirely — that was a deliberate choice for one room in the recorded run, not a requirement).

### `battle_cmd.txt` — harness → game (input)

The harness validates the model's battle order (actor / command / spell / target / total TP cost)
and writes **one direct command** for the current actor:

```
seq|actor_char_id|charaction|faceaction|charspecial|chartarget|tp_delta|heal_delta[|act_enemy|act_slot|item_id]
```

At the command menu (`myfight==0 && bmenuno==0`) with the right actor, the bridge writes the
game's own action variables and calls `scr_nexthero()` — no cursor movement, so the model's
choice cannot be derailed by menu state. Values mirror the game's confirm paths: FIGHT
`ca=1 fa=1`; MAGIC `ca=2 fa=2 cs=spell_id tp=-cost`; SPARE `ca=2 fa=10 cs=100`; DEFEND
`ca=10 fa=4 heal=40`; ACT / ITEM have their own extended fields.

## Reading side

`game_harness/bridge.py`:

- `read_state()` — `room_state.txt` → dict (+ freshness check `max_age_s`),
- `read_bullets()` — `bullets.txt` → `{soul, walls, box, bullets:[{name,x,y,w,h,hs,vs,mdx,mdy,dmg,...}]}`,
- `read_attack()`, `read_overworld()`,
- `refine_hint(cv_hint, state, in_battle, battle_phase)` — combines the bridge state with the CV
  hint (dialogue / menu_open / cutscene / active) so narrative boxes and menus are recognised
  even when the screen looks ambiguous,
- `room_summary(state, ...)` — compact text for the LLM prompt.

## Notes & caveats

- The bridge is **chapter 1 only** in this project (the `obj_time` Step and the object names are
  chapter-1 specific). Porting means re-checking object names / variables for another chapter.
- The runtime directory is baked into the GML at build time; if you move the repo, rebuild.
- `HARNESS_ROOT` is read by the `.csx` scripts (they default to the current directory).
- Writes are unconditional every 8 frames / every frame while relevant — this costs a little
  I/O; it has been fine in practice. Torn reads are handled on the harness side.
