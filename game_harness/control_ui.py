"""DELTARUNE harness — unified web control UI (served from the harness host).

One page for: LLM 接入设置 (endpoint / key / model / run options), 启动 / 停止 harness
(and the game + save loading), 实时模型输出 (SSE streamed from live_feed), the latest game
screenshot, harness status (room / plot / step), logs and the README guide.

    python control_ui.py --host 0.0.0.0 --port 8765

Routes
    GET  /                  the page
    GET  /events            SSE: history + live events (same protocol as live_viewer.py)
    POST /push              {"events":[...]} from game_harness/live_feed.py
    GET  /status            compact live-viewer status (legacy)
    GET  /api/state         full state (game/harness running, room/plot/step, log tails)
    GET  /api/config        LLM / run settings
    POST /api/config        save settings (JSON body)
    POST /api/test          test the LLM endpoint ({base_url, api_key})
    POST /api/start         start game (if needed) + harness
    POST /api/stop          stop the harness (Play process only; game keeps running)
    POST /api/game/start    launch the game + load the latest save
    POST /api/game/stop     kill DELTARUNE.exe
    GET  /shot              latest screenshot (runtime/latest.png)
    GET  /log?which=harness|game   tail of the UI-spawned process output
    GET  /memory            tail of runs/<run_id>/memory.md
    GET  /readme            README.md text
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUNTIME = os.path.join(HERE, "runtime")
RUNS = os.path.join(HERE, "runs")
CONFIG_PATH = os.path.join(RUNTIME, "ui_config.json")
UISTATE_PATH = os.path.join(RUNTIME, "ui_state.json")
README_PATH = os.path.join(ROOT, "README.md")

MAX_EVENTS = 8000
_events = []
_lock = threading.Condition()
_version = 0
_seq = 0

_ui_lock = threading.Lock()
_ui_state = {"phase": "idle", "msg": "", "harness_pid": None, "game_started_at": 0, "harness_started_at": 0}


def _default_config() -> dict:
    goal = ""
    try:
        gp = os.path.join(RUNS, "run_play", "GOAL.txt")
        if os.path.exists(gp):
            goal = open(gp, encoding="utf-8").read().strip()
    except Exception:
        pass
    return {
        "adapter": "openai",
        "base_url": "http://127.0.0.1:8080/v1",
        "api_key": "",
        "model": "muse-glimmer-1.5-30b",
        "provider": "deepseek-official",
        "reasoning_effort": "",
        "max_tokens": "",
        "no_vision": True,
        "steps": 300,
        "llm_timeout": 240,
        "save_frames": "review",
        "save_every": 30,
        "battle_reflex": True,
        "dodge_device": "cpu",
        "run_id": "run_play",
        "auto_load_save": True,
        "goal": goal or "Play DELTARUNE Chapter 1 from a new save.",
        "extra_args": "",
    }


def load_config() -> dict:
    cfg = _default_config()
    try:
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, encoding="utf-8") as f:
                cfg.update(json.load(f) or {})
    except Exception:
        pass
    return cfg


def save_config(cfg: dict) -> dict:
    cur = _default_config()
    for k in cur:
        if k in cfg:
            cur[k] = cfg[k]
    os.makedirs(RUNTIME, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cur, f, ensure_ascii=False, indent=2)
    return cur


def _read_json(path: str, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def _tail(path: str, n: int = 30, max_chars: int = 4000) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 65536))
            data = f.read().decode("utf-8", errors="replace")
        lines = data.splitlines()
        return "\n".join(lines[-n:])[-max_chars:]
    except Exception:
        return ""


def _ps_ids(name: str, like: str):
    """Process ids on this Windows box: name == name and command line like `like`."""
    ps = ("Get-CimInstance Win32_Process | Where-Object { $_.Name -eq '%s' -and $_.CommandLine -like '%s' } "
          "| ForEach-Object { $_.ProcessId }" % (name, like))
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=25).stdout
    except Exception:
        return []
    return [int(x) for x in out.split() if x.strip().isdigit()]


def game_running() -> bool:
    return bool(_ps_ids("DELTARUNE.exe", "*"))


def harness_pids(run_id: str):
    # command line: python ... run_play.py --run-id <run> run-agent ... (--run-id BEFORE run-agent)
    return _ps_ids("python.exe", "*--run-id %s*run-agent*" % run_id) + \
        _ps_ids("python.exe", "*--run-id=%s*run-agent*" % run_id)


def _save_ui_state() -> None:
    try:
        os.makedirs(RUNTIME, exist_ok=True)
        with open(UISTATE_PATH, "w", encoding="utf-8") as f:
            json.dump(_ui_state, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _set_phase(phase: str, msg: str = "") -> None:
    with _ui_lock:
        _ui_state["phase"] = phase
        _ui_state["msg"] = msg
        _ui_state["updated_at"] = time.time()
        _save_ui_state()


def _harness_env(cfg: dict) -> dict:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    # Some embedded/portable Pythons (pythonXY._pth) do not put the cwd on sys.path, so
    # `python -m game_harness` can fail with "No module named game_harness" unless
    # PYTHONPATH carries the tree root (run_play.py is the runner used here).
    env["PYTHONPATH"] = ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["HARNESS_LIVE_URL"] = "http://127.0.0.1:%d/push" % PORT
    env["HARNESS_ATTACK_DEBUG"] = "1"
    env["HARNESS_DODGE_DEBUG"] = "1"
    env["HARNESS_DODGE_DEVICE"] = str(cfg.get("dodge_device") or "cpu")
    return env


def _harness_cmd(cfg: dict) -> list:
    run_id = str(cfg.get("run_id") or "run_play")
    cmd = [sys.executable, os.path.join(ROOT, "run_play.py"), "--run-id", run_id, "run-agent"]
    adapter = str(cfg.get("adapter") or "openai")
    cmd += ["--adapter", adapter]
    if adapter == "openai":
        cmd += ["--base-url", str(cfg.get("base_url") or ""), "--api-key", str(cfg.get("api_key") or ""),
                "--model", str(cfg.get("model") or "")]
    else:
        cmd += ["--provider", str(cfg.get("provider") or "deepseek-official"),
                "--model", str(cfg.get("model") or "deepseek-flash")]
        if cfg.get("reasoning_effort"):
            cmd += ["--reasoning-effort", str(cfg["reasoning_effort"])]
    if cfg.get("no_vision"):
        cmd.append("--no-vision")
    if cfg.get("max_tokens"):
        cmd += ["--max-tokens", str(cfg["max_tokens"])]
    cmd += ["--steps", str(int(cfg.get("steps") or 300)), "--llm-timeout", str(int(cfg.get("llm_timeout") or 240)),
            "--save-frames", str(cfg.get("save_frames") or "review"),
            "--save-every", str(int(cfg.get("save_every") or 30))]
    if cfg.get("battle_reflex", True):
        cmd.append("--battle-reflex")
    else:
        cmd.append("--no-battle-reflex")
    g = str(cfg.get("goal") or "").strip()
    if g:
        cmd += ["--goal", g]
    extra = str(cfg.get("extra_args") or "").strip()
    if extra:
        import shlex
        cmd += shlex.split(extra, posix=False)
    return cmd


def _log_path(kind: str, cfg: dict) -> str:
    run_id = str(cfg.get("run_id") or "run_play")
    d = os.path.join(RUNS, run_id)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "ui_%s.log" % kind)


def start_harness(cfg: dict) -> int:
    """Spawn the Play process detached; returns its PID."""
    logp = _log_path("harness", cfg)
    env = _harness_env(cfg)
    cmd = _harness_cmd(cfg)
    with open(logp, "a", encoding="utf-8", errors="replace") as lf:
        lf.write("\n===== %s start: %s =====\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(cmd)))
        lf.flush()
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT,
                             creationflags=0x00000008 | 0x00000200)  # DETACHED_PROCESS|NEW_PROCESS_GROUP
    with _ui_lock:
        _ui_state["harness_pid"] = p.pid
        _ui_state["harness_started_at"] = time.time()
    return p.pid


def start_game(cfg: dict) -> None:
    logp = _log_path("game", cfg)
    run_id = str(cfg.get("run_id") or "run_play")
    env = _harness_env(cfg)
    with open(logp, "a", encoding="utf-8", errors="replace") as lf:
        lf.write("\n===== %s game launch =====\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
        lf.flush()
        subprocess.run([sys.executable, os.path.join(ROOT, "run_play.py"), "--run-id", run_id, "launch", "--wait", "30"],
                       cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=90)
        if cfg.get("auto_load_save", True):
            lf.write("===== load save =====\n")
            lf.flush()
            subprocess.run([sys.executable, os.path.join(HERE, "load_save.py"), run_id],
                           cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, timeout=260)


def _thread_start(kind: str) -> bool:
    with _ui_lock:
        if _ui_state.get("phase") in ("starting_game", "loading_save", "starting_harness"):
            return False
        _ui_state["phase"] = "starting_game" if kind == "all" else "starting_game"
        _ui_state["msg"] = "正在启动…"
        _ui_state["updated_at"] = time.time()
        _save_ui_state()

    def _work():
        cfg = load_config()
        try:
            if not game_running():
                _set_phase("loading_save", "启动游戏并读取存档…")
                start_game(cfg)
            if not game_running():
                _set_phase("error", "游戏没有启动成功，看 /log?which=game")
                return
            if kind == "all":
                _set_phase("starting_harness", "启动 harness…")
                if not harness_pids(str(cfg.get("run_id") or "run_play")):
                    start_harness(cfg)
                _set_phase("running", "运行中")
            else:
                _set_phase("ready", "游戏已就绪，可点『启动 harness』")
        except Exception as exc:
            _set_phase("error", "%s: %s" % (type(exc).__name__, str(exc)[:160]))

    threading.Thread(target=_work, daemon=True).start()
    return True


def stop_harness():
    cfg = load_config()
    run_id = str(cfg.get("run_id") or "run_play")
    pids = harness_pids(run_id)
    for pid in pids:
        try:
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, timeout=15)
        except Exception:
            pass
    with _ui_lock:
        if _ui_state.get("phase") in ("running", "starting_harness"):
            _ui_state["phase"] = "ready" if game_running() else "idle"
        _ui_state["msg"] = "已停止 harness" if pids else "harness 本来就没在跑"
        _ui_state["harness_pid"] = None
        _save_ui_state()
    return pids


def stop_game():
    try:
        subprocess.run(["taskkill", "/IM", "DELTARUNE.exe", "/F"], capture_output=True, timeout=15)
    except Exception:
        pass
    with _ui_lock:
        _ui_state["phase"] = "idle"
        _ui_state["msg"] = "已停止游戏"
        _save_ui_state()


def full_state() -> dict:
    cfg = load_config()
    run_id = str(cfg.get("run_id") or "run_play")
    pids = harness_pids(run_id)
    g = game_running()
    st = _read_json(os.path.join(RUNS, run_id, "state.json"), {}) or {}
    room_state = {}
    try:
        sys.path.insert(0, ROOT)
        from game_harness import bridge
        bs = bridge.read_state()
        if bs:
            bs2 = bs.get("battle") or {}
            room_state = {"room": bs.get("room"), "plot": bs.get("plot"), "interact": bs.get("interact"),
                          "menuno": bs.get("menuno"), "txt": bs.get("txt"),
                          "player": bs.get("player"), "myfight": bs2.get("myfight"),
                          "age_s": bs.get("age_s")}
    except Exception:
        room_state = {}
    try:
        latest = _read_json(os.path.join(RUNTIME, "latest.json"), {}) or {}
    except Exception:
        latest = {}
    with _ui_lock:
        us = dict(_ui_state)
    with _lock:
        evn = len(_events)
        model = next((e.get("meta", {}).get("model") for e in reversed(_events) if e.get("meta", {}).get("model")), None)
    if not g:
        phase = "idle" if us.get("phase") not in ("starting_game", "loading_save") else us.get("phase")
    else:
        phase = us.get("phase") if pids else ("ready" if us.get("phase") in ("running", "ready") else us.get("phase"))
    return {"ts": time.time(), "game_running": g, "harness_running": bool(pids), "harness_pid": pids[0] if pids else None,
            "harness_pids": pids, "run_id": run_id, "step": st.get("step_index"), "step_updated": st.get("updated_at"),
            "room": room_state, "latest": latest, "phase": phase, "msg": us.get("msg") or "",
            "ui_state": us, "events": evn, "model": model,
            "harness_log_tail": _tail(_log_path("harness", cfg), 8, 1200),
            "game_log_tail": _tail(_log_path("game", cfg), 8, 1200),
            "memory_tail": _tail(os.path.join(RUNS, run_id, "memory.md"), 8, 2000)}


# --------------------------------------------------------------------------- #
PAGE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DELTARUNE Harness 控制台</title>
<style>
  :root { --bg:#0e1016; --panel:#161a24; --line:#2a3140; --dim:#8b93a7; --txt:#e6e9f2;
          --think:#7fd1a8; --ans:#e8c46a; --accent:#6fa8ff; --ok:#4fd18b; --bad:#e8696f; --warn:#e8b56a; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--txt); font:14px/1.55 "Segoe UI","Microsoft YaHei",system-ui,sans-serif; }
  header { position:sticky; top:0; z-index:9; display:flex; align-items:center; gap:12px; padding:10px 18px;
           background:#0b0d12ee; border-bottom:1px solid var(--line); flex-wrap:wrap; }
  header h1 { font-size:15px; margin:0; font-weight:600; }
  .pill { font-size:12px; padding:2px 9px; border-radius:999px; border:1px solid var(--line); color:var(--dim); }
  .pill.ok { color:var(--ok); border-color:#2d5a45; } .pill.bad { color:var(--bad); border-color:#5a2d33; }
  nav { display:flex; gap:4px; padding:8px 18px 0; border-bottom:1px solid var(--line); background:#0b0d12; }
  nav button { background:none; border:1px solid transparent; border-bottom:none; color:var(--dim); padding:7px 14px;
               font:inherit; cursor:pointer; border-radius:8px 8px 0 0; }
  nav button.on { color:var(--txt); background:var(--panel); border-color:var(--line); }
  main { max-width:1300px; margin:0 auto; padding:14px 18px 60px; }
  section { display:none; } section.on { display:block; }
  .row { display:grid; grid-template-columns: 1.1fr 1fr; gap:14px; }
  @media (max-width: 1000px) { .row { grid-template-columns: 1fr; } }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; margin-bottom:12px; }
  .card h3 { margin:0 0 8px; font-size:13px; color:#cfd5e6; font-weight:600; }
  button.act { font:inherit; padding:8px 14px; border-radius:8px; border:1px solid var(--line); background:#1d2331;
               color:var(--txt); cursor:pointer; margin:0 6px 6px 0; }
  button.act:hover { background:#26304a; }
  button.go { background:#1f4d3a; border-color:#2d6a4f; }
  button.stop { background:#5a2d33; border-color:#7a3a41; }
  button.act:disabled { opacity:.45; cursor:default; }
  label { display:block; font-size:12px; color:var(--dim); margin:8px 0 2px; }
  input[type=text], input[type=password], input[type=number], textarea, select {
    width:100%; background:#0f1219; color:var(--txt); border:1px solid var(--line); border-radius:6px;
    padding:6px 8px; font:13px/1.4 "Cascadia Code","Consolas","Microsoft YaHei",monospace; }
  textarea { min-height:64px; }
  .grid2 { display:grid; grid-template-columns: 1fr 1fr; gap:0 12px; }
  .grid3 { display:grid; grid-template-columns: 1fr 1fr 1fr; gap:0 12px; }
  .muted { color:var(--dim); font-size:12px; }
  #shot { width:100%; border-radius:8px; border:1px solid var(--line); background:#000; display:block; }
  #msg { font-size:12px; color:var(--warn); }
  .turns { max-height: 70vh; overflow:auto; }
  .turn { border:1px solid var(--line); border-radius:8px; margin:8px 0; background:#12151d; overflow:hidden; }
  .turn h2 { margin:0; padding:5px 10px; font-size:12px; font-weight:600; color:#cfd5e6; background:#11141c;
             border-bottom:1px solid var(--line); display:flex; gap:10px; }
  .turn h2 .t { margin-left:auto; color:var(--dim); font-weight:400; }
  .turn .cols { display:grid; grid-template-columns: 1fr 1fr; }
  .turn .col { padding:7px 10px; min-width:0; } .turn .col + .col { border-left:1px solid var(--line); }
  .turn pre { margin:0; white-space:pre-wrap; word-break:break-word; font:12.5px/1.5 "Cascadia Code","Consolas","Microsoft YaHei",monospace; }
  .turn .think pre { color:var(--think); } .turn .ans pre { color:var(--ans); }
  .turn .lab { font-size:11px; color:var(--dim); margin-bottom:3px; }
  .empty { color:var(--dim); font-style:italic; }
  pre.txt { background:#0f1219; border:1px solid var(--line); border-radius:8px; padding:10px; overflow:auto;
            max-height:60vh; white-space:pre-wrap; font:12.5px/1.55 "Cascadia Code","Consolas","Microsoft YaHei",monospace; }
  #toast { position:fixed; right:18px; bottom:18px; background:#1d2331; border:1px solid var(--accent);
           padding:8px 14px; border-radius:8px; font-size:13px; display:none; z-index:99; }
</style>
</head>
<body>
<header>
  <h1>DELTARUNE Harness 控制台</h1>
  <span id="p-game" class="pill">游戏 ?</span>
  <span id="p-harness" class="pill">harness ?</span>
  <span id="p-phase" class="pill">?</span>
  <span id="p-room" class="pill">房间 ?</span>
  <span id="p-step" class="pill">step ?</span>
  <span id="p-model" class="pill">模型 ?</span>
  <span id="msg"></span>
</header>
<nav>
  <button data-tab="ctl" class="on">控制台</button>
  <button data-tab="cfg">设置</button>
  <button data-tab="live">实时输出</button>
  <button data-tab="help">使用指南</button>
</nav>
<main>
  <section id="tab-ctl" class="on">
    <div class="row">
      <div>
        <div class="card">
          <h3>控制</h3>
          <button class="act go" id="b-start">▶ 开始（启动游戏+读档 + harness）</button>
          <button class="act" id="b-game">🎮 只启动游戏并读档</button>
          <button class="act" id="b-harness">▶ 只启动 harness</button>
          <button class="act stop" id="b-stop">■ 停止 harness</button>
          <button class="act stop" id="b-gstop">⏹ 停止游戏</button>
          <div class="muted" id="ctl-note">「开始」= 游戏没开就启动并读取存档，再启动 harness；harness 停止不会关闭游戏。</div>
        </div>
        <div class="card">
          <h3>运行信息</h3>
          <div class="muted" id="info"></div>
        </div>
        <div class="card">
          <h3>harness 日志（最近）</h3>
          <pre class="txt" id="hlog"></pre>
        </div>
        <div class="card">
          <h3>记忆 / 最近事件（memory.md 尾部）</h3>
          <pre class="txt" id="mem"></pre>
        </div>
      </div>
      <div>
        <div class="card">
          <h3>游戏画面（约 1.5s 刷新）</h3>
          <img id="shot" alt="latest screenshot">
        </div>
      </div>
    </div>
  </section>

  <section id="tab-cfg">
    <div class="card">
      <h3>大模型接入设置</h3>
      <div class="grid2">
        <div><label>适配器 adapter</label>
          <select id="c_adapter">
            <option value="openai">openai（本地/OpenAI 兼容，如 8080 的 muse）</option>
            <option value="dsh">dsh（DeepSeek Harness 子会话）</option>
          </select></div>
        <div><label>模型 model</label><input type="text" id="c_model"></div>
        <div><label>Base URL（openai 适配器）</label><input type="text" id="c_base_url" placeholder="http://127.0.0.1:8080/v1"></div>
        <div><label>API Key（openai 适配器）</label><input type="password" id="c_api_key"></div>
        <div><label>DSH provider（dsh 适配器）</label><input type="text" id="c_provider" placeholder="deepseek-official"></div>
        <div><label>reasoning_effort（可空 / low / medium / high）</label><input type="text" id="c_reasoning_effort"></div>
        <div><label>max_tokens（可空）</label><input type="number" id="c_max_tokens"></div>
        <div><label>llm_timeout（秒）</label><input type="number" id="c_llm_timeout"></div>
        <div><label>steps（本轮最多步数）</label><input type="number" id="c_steps"></div>
        <div><label>run_id（runs/ 下的目录名）</label><input type="text" id="c_run_id"></div>
      </div>
      <div class="grid3">
        <div><label>save_frames</label>
          <select id="c_save_frames"><option value="review">review</option><option value="all">all</option><option value="none">none</option></select></div>
        <div><label>save_every</label><input type="number" id="c_save_every"></div>
        <div><label>dodge 模型设备</label>
          <select id="c_dodge_device"><option value="cpu">cpu（服务器默认，不占 GPU）</option><option value="auto">auto（有 CUDA 就用 GPU）</option></select></div>
      </div>
      <div class="grid2">
        <div><label><input type="checkbox" id="c_no_vision" style="width:auto"> 关闭视觉（--no-vision，文本模型用）</label></div>
        <div><label><input type="checkbox" id="c_battle_reflex" style="width:auto"> 启用战斗反射层（攻击条 + 躲避）</label></div>
        <div><label><input type="checkbox" id="c_auto_load_save" style="width:auto"> 启动游戏后自动读档（load_save.py）</label></div>
      </div>
      <label>目标 goal（传给 harness 的 --goal）</label>
      <textarea id="c_goal"></textarea>
      <label>额外参数 extra_args（原样追加到 run-agent，例：--loop-delay 0.2）</label>
      <input type="text" id="c_extra_args">
      <div style="margin-top:12px">
        <button class="act go" id="b-save">💾 保存设置</button>
        <button class="act" id="b-test">🔌 测试模型连接</button>
        <span class="muted" id="test-note"></span>
      </div>
    </div>
  </section>

  <section id="tab-live">
    <div class="card">
      <h3>模型实时输出（思考 / 回答；由 harness 的 live_feed 推送）</h3>
      <div class="turn cols" style="margin-bottom:8px;background:#12151d">
        <div class="col think"><div class="lab">思考 reasoning</div></div>
        <div class="col ans"><div class="lab">回答 answer</div></div>
      </div>
      <div class="turns" id="turns"></div>
    </div>
  </section>

  <section id="tab-help">
    <div class="card">
      <h3>README 使用指南</h3>
      <pre class="txt" id="readme">加载中…</pre>
    </div>
  </section>
</main>
<div id="toast"></div>
<script>
const $ = (id) => document.getElementById(id);
const tabs = document.querySelectorAll('nav button');
tabs.forEach(b => b.onclick = () => {
  tabs.forEach(x => x.classList.remove('on')); b.classList.add('on');
  document.querySelectorAll('section').forEach(s => s.classList.remove('on'));
  $('tab-' + b.dataset.tab).classList.add('on');
  if (b.dataset.tab === 'help') loadReadme();
});
function toast(t, ms) { const el = $('toast'); el.textContent = t; el.style.display = 'block';
  clearTimeout(window._tt); window._tt = setTimeout(() => el.style.display = 'none', ms || 4000); }
async function post(url, body) {
  try {
    const r = await fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(body || {})});
    const j = await r.json(); return j;
  } catch (e) { toast('请求失败: ' + e); return null; }
}
function pill(el, ok, text) { el.textContent = text; el.className = 'pill ' + (ok === true ? 'ok' : ok === false ? 'bad' : ''); }
let lastState = null;
async function refresh() {
  let s; try { s = await (await fetch('/api/state')).json(); } catch (e) { return; }
  lastState = s;
  pill($('p-game'), s.game_running, '游戏 ' + (s.game_running ? '运行中' : '未运行'));
  pill($('p-harness'), s.harness_running, 'harness ' + (s.harness_running ? ('运行中 pid ' + s.harness_pid) : '未运行'));
  pill($('p-phase'), s.phase === 'running' ? true : (s.phase === 'error' ? false : null), '阶段 ' + (s.phase || '?'));
  const rm = s.room || {};
  pill($('p-room'), null, '房间 ' + (rm.room || '?') + (rm.plot != null ? ' · plot ' + rm.plot : ''));
  pill($('p-step'), null, 'step ' + (s.step != null ? s.step : '?'));
  pill($('p-model'), null, '模型 ' + (s.model || '?'));
  $('msg').textContent = s.msg || '';
  $('info').textContent = 'run_id=' + s.run_id + ' · game=' + (s.game_running ? 'on' : 'off') +
    (s.harness_running ? (' · harness pid ' + s.harness_pid) : '') +
    ' · room=' + (rm.room || '?') + ' · plot=' + (rm.plot != null ? rm.plot : '?') +
    ' · interact=' + (rm.interact != null ? rm.interact : '?') + ' · 事件数 ' + s.events +
    ' · step ' + (s.step != null ? s.step : '?') + ' @ ' + (s.step_updated || '');
  $('hlog').textContent = s.harness_log_tail || '（暂无）';
  $('mem').textContent = s.memory_tail || '（暂无）';
  const img = $('shot'); const ts = (s.latest && s.latest.ts) || 0;
  if (window._shotTs !== ts) { window._shotTs = ts; img.src = '/shot?t=' + ts + '&r=' + Date.now(); }
}
refresh(); setInterval(refresh, 1500);

$('b-start').onclick = async () => { const j = await post('/api/start'); toast(j && j.ok ? '已开始：' + (j.msg || '') : '启动请求被拒绝/失败'); refresh(); };
$('b-game').onclick = async () => { const j = await post('/api/game/start'); toast(j && j.ok ? '开始启动游戏并读档…' : '失败'); refresh(); };
$('b-harness').onclick = async () => { const j = await post('/api/start', {game: false}); toast(j && j.ok ? '启动 harness…' : '失败'); refresh(); };
$('b-stop').onclick = async () => { const j = await post('/api/stop'); toast(j && j.ok ? (j.msg || '已停止 harness') : '失败'); refresh(); };
$('b-gstop').onclick = async () => { const j = await post('/api/game/stop'); toast(j && j.ok ? '已停止游戏' : '失败'); refresh(); };

const CFG_KEYS = ['adapter','base_url','api_key','model','provider','reasoning_effort','max_tokens','no_vision','steps',
  'llm_timeout','save_frames','save_every','battle_reflex','dodge_device','run_id','auto_load_save','goal','extra_args'];
async function loadCfg() {
  const c = await (await fetch('/api/config')).json();
  for (const k of CFG_KEYS) {
    const el = $('c_' + k); if (!el) continue;
    if (el.type === 'checkbox') el.checked = !!c[k]; else el.value = (c[k] === true || c[k] === false) ? (c[k] ? 'true' : '') : (c[k] == null ? '' : c[k]);
  }
}
function readCfg() {
  const c = {};
  for (const k of CFG_KEYS) {
    const el = $('c_' + k); if (!el) continue;
    if (el.type === 'checkbox') c[k] = el.checked;
    else if (el.type === 'number') c[k] = el.value === '' ? null : Number(el.value);
    else c[k] = el.value;
  }
  return c;
}
loadCfg();
$('b-save').onclick = async () => { const j = await post('/api/config', readCfg()); toast(j && j.ok ? '设置已保存' : '保存失败'); };
$('b-test').onclick = async () => {
  const c = readCfg(); $('test-note').textContent = '测试中…';
  const j = await post('/api/test', {base_url: c.base_url, api_key: c.api_key, 'model': c.model, adapter: c.adapter});
  $('test-note').textContent = (j && j.ok ? '✅ ' : '❌ ') + ((j && j.msg) || '');
};

async function loadReadme() {
  try { $('readme').textContent = await (await fetch('/readme')).text(); } catch (e) { $('readme').textContent = '读取失败: ' + e; }
}

// ---- live output (SSE) ----
const blocks = new Map(); let lastStep = -1;
const turnsEl = $('turns');
function fmtTime(ts) { try { return new Date((ts || Date.now()/1000) * 1000).toLocaleTimeString('zh-CN', {hour12:false}); } catch (e) { return ''; } }
function ensure(step, meta) {
  if (blocks.has(step)) return blocks.get(step);
  const el = document.createElement('div'); el.className = 'turn live';
  const h = document.createElement('h2');
  h.innerHTML = '<span style="color:var(--accent)">step ' + step + '</span><span style="color:var(--dim);font-weight:400">' +
    ((meta && ((meta.hint || '') + (meta.room ? ' · ' + meta.room : ''))) || '') + '</span><span class="t">' + fmtTime() + '</span>';
  const cols = document.createElement('div'); cols.className = 'cols';
  const tc = document.createElement('div'); tc.className = 'col think'; tc.innerHTML = '<div class="lab">思考 reasoning</div><pre></pre>';
  const ac = document.createElement('div'); ac.className = 'col ans'; ac.innerHTML = '<div class="lab">回答 answer</div><pre></pre>';
  cols.appendChild(tc); cols.appendChild(ac); el.appendChild(h); el.appendChild(cols);
  turnsEl.appendChild(el); turnsEl.scrollTop = turnsEl.scrollHeight;
  const tEl = tc.querySelector('pre'), aEl = ac.querySelector('pre');
  tEl.innerHTML = '<span class="empty">…</span>';
  blocks.set(step, {el, tEl, aEl, tText: '', aText: '', live: true});
  lastStep = Math.max(lastStep, step);
  while (turnsEl.querySelectorAll('.turn').length > 40) turnsEl.querySelector('.turn').remove();
  return blocks.get(step);
}
function append(step, which, text) {
  const b = blocks.get(step) || ensure(step, null);
  if (which === 'think') { b.tText += text; b.tEl.textContent = b.tText; } else { b.aText += text; b.aEl.textContent = b.aText; }
  turnsEl.scrollTop = turnsEl.scrollHeight;
}
function endTurn(step) { const b = blocks.get(step); if (!b) return; b.live = false; b.el.classList.remove('live');
  if (!b.tText) b.tEl.innerHTML = '<span class="empty">（无思考输出）</span>';
  if (!b.aText) b.aEl.innerHTML = '<span class="empty">（无回答输出）</span>'; }
function handle(ev) {
  if (!ev || ev.step === undefined) return;
  if (ev.kind === 'start') ensure(ev.step, ev.meta || null);
  else if (ev.kind === 'reasoning') append(ev.step, 'think', ev.text || '');
  else if (ev.kind === 'content') append(ev.step, 'answer', ev.text || '');
  else if (ev.kind === 'end') endTurn(ev.step);
}
const es = new EventSource('/events');
es.onmessage = (e) => {
  let ev; try { ev = JSON.parse(e.data); } catch (_) { return; }
  if (ev.kind === 'history') { (ev.events || []).forEach(handle); (ev.done_steps || []).forEach(endTurn); return; }
  handle(ev);
};
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(n, 2_000_000))
            return json.loads(raw.decode("utf-8", "replace")) if raw else {}
        except Exception:
            return {}

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/events":
            self._sse()
        elif path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif path == "/status":
            with _lock:
                done = sorted({e.get("step") for e in _events if e.get("kind") == "end"})
                model = next((e.get("meta", {}).get("model") for e in reversed(_events) if e.get("meta", {}).get("model")), None)
                out = {"events": len(_events), "version": _version, "done_steps": done[-20:], "model": model}
            self._json(out)
        elif path == "/api/state":
            self._json(full_state())
        elif path == "/api/config":
            self._json(load_config())
        elif path == "/shot":
            p = os.path.join(RUNTIME, "latest.png")
            try:
                with open(p, "rb") as f:
                    data = f.read()
                self._send(200, data, "image/png")
            except Exception:
                self._send(404, b"no screenshot", "text/plain")
        elif path == "/log":
            which = "harness"
            q = self.path.split("?", 1)[1] if "?" in self.path else ""
            for kv in q.split("&"):
                if kv.startswith("which="):
                    which = kv[6:] or "harness"
            cfg = load_config()
            self._send(200, _tail(_log_path(which, cfg), 120, 30000), "text/plain; charset=utf-8")
        elif path == "/memory":
            cfg = load_config()
            self._send(200, _tail(os.path.join(RUNS, str(cfg.get("run_id") or "run_play"), "memory.md"), 40, 20000),
                       "text/plain; charset=utf-8")
        elif path == "/readme":
            try:
                with open(README_PATH, encoding="utf-8") as f:
                    self._send(200, f.read(), "text/plain; charset=utf-8")
            except Exception:
                self._send(200, "README.md 不存在", "text/plain; charset=utf-8")
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/push":
            self._push()
            return
        body = self._body()
        if path == "/api/config":
            self._json({"ok": True, "config": save_config(body)})
        elif path == "/api/test":
            self._json(self._test_llm(body))
        elif path == "/api/start":
            with _ui_lock:
                run_id = str(load_config().get("run_id") or "run_play")
                already = bool(harness_pids(run_id))
            if already:
                self._json({"ok": True, "msg": "harness 已在运行"})
            elif body.get("game") is False:
                cfg = load_config()
                try:
                    if not game_running():
                        self._json({"ok": False, "msg": "游戏未运行，先点『只启动游戏并读档』或『开始』"})
                        return
                    _set_phase("starting_harness", "启动 harness…")
                    pid = start_harness(cfg)
                    _set_phase("running", "运行中")
                    self._json({"ok": True, "pid": pid, "msg": "harness 已启动"})
                except Exception as exc:
                    _set_phase("error", str(exc)[:160])
                    self._json({"ok": False, "msg": str(exc)[:200]}, 500)
            else:
                ok = _thread_start("all")
                self._json({"ok": ok, "msg": "开始启动游戏并读档 + harness…" if ok else "已有启动流程在进行"})
        elif path == "/api/stop":
            pids = stop_harness()
            self._json({"ok": True, "pids": pids, "msg": ("已停止 harness (pid %s)" % pids) if pids else "harness 本来就没在跑"})
        elif path == "/api/game/start":
            with _ui_lock:
                busy = _ui_state.get("phase") in ("starting_game", "loading_save", "starting_harness")
            if game_running():
                self._json({"ok": True, "msg": "游戏已在运行"})
            elif busy:
                self._json({"ok": False, "msg": "已有启动流程在进行"})
            else:
                ok = _thread_start("game")
                self._json({"ok": ok, "msg": "开始启动游戏并读档…"})
        elif path == "/api/game/stop":
            stop_game()
            self._json({"ok": True, "msg": "已停止游戏"})
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def _test_llm(self, body):
        adapter = str(body.get("adapter") or "openai")
        if adapter != "openai":
            return {"ok": False, "msg": "dsh 适配器由服务器上的 DSH 会话提供，这里只能测 openai 兼容端点"}
        base = str(body.get("base_url") or "").rstrip("/")
        key = str(body.get("api_key") or "")
        if not base:
            return {"ok": False, "msg": "base_url 为空"}
        req = urllib.request.Request(base + "/models", headers={"Authorization": "Bearer " + key})
        try:
            with urllib.request.urlopen(req, timeout=8) as r:
                data = json.loads(r.read().decode("utf-8", "replace"))
            ids = [m.get("id") for m in (data.get("data") or []) if isinstance(m, dict)]
            m = str(body.get("model") or "")
            hit = [i for i in ids if i and (i == m or m in i)]
            return {"ok": True, "msg": "端点可达，%d 个模型%s" % (len(ids), ("；匹配: " + ", ".join(hit[:3])) if hit else "")}
        except Exception as exc:
            return {"ok": False, "msg": "%s: %s" % (type(exc).__name__, str(exc)[:160])}

    def _push(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(n, 4_000_000))
            msg = json.loads(raw.decode("utf-8", "replace"))
            evs = msg.get("events") or []
            with _lock:
                global _version, _seq
                for e in evs[:500]:
                    if isinstance(e, dict):
                        _seq += 1
                        e["_seq"] = _seq
                        _events.append(e)
                if len(_events) > MAX_EVENTS:
                    del _events[: len(_events) - MAX_EVENTS]
                _version += 1
                _lock.notify_all()
            self._send(200, '{"ok":true}')
        except Exception as ex:
            self._send(400, json.dumps({"ok": False, "err": str(ex)}))

    def _sse(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def send(obj):
            data = json.dumps(obj, ensure_ascii=False)
            self.wfile.write(("data: " + data + "\n\n").encode("utf-8"))
            self.wfile.flush()

        with _lock:
            hist = list(_events[-500:])
            ver = _version
            done = sorted({e.get("step") for e in _events if e.get("kind") == "end"})
        try:
            send({"kind": "history", "events": hist, "done_steps": done})
            self._last_seq = hist[-1].get("_seq", 0) if hist else 0
            last_ping = time.time()
            while True:
                with _lock:
                    _lock.wait(timeout=0.5)
                    if _version != ver:
                        ver = _version
                        new = list(_events[-500:])
                for e in new:
                    if e.get("_seq", 0) > getattr(self, "_last_seq", 0):
                        self._last_seq = e.get("_seq", 0)
                        send(e)
                if time.time() - last_ping > 15:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    last_ping = time.time()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
            pass


PORT = 8765


def main():
    global PORT
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    PORT = args.port
    os.makedirs(RUNTIME, exist_ok=True)
    if not os.path.exists(CONFIG_PATH):
        save_config({"goal": load_config().get("goal", "")})
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print("control UI on http://%s:%d/  root=%s" % (args.host, args.port, ROOT), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
