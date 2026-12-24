"""Live viewer for the playing model's thinking/answers (runs on the user's server).

Standalone stdlib-only HTTP server (Python 3.8+):

    python live_viewer.py --host 0.0.0.0 --port 8765

    GET  /         -> HTML page (auto-updating via SSE)
    GET  /events   -> text/event-stream: history + live events pushed by the harness
    POST /push     -> {"events": [{step, kind, text, ts, meta}, ...]} from game_harness/live_feed.py
    GET  /status   -> tiny JSON summary

Event kinds: "start" (new LLM turn; meta = {hint, room, model}), "reasoning" (thinking
delta), "content" (answer delta), "end" (turn finished), "info" (one-off note).
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_EVENTS = 8000
_events = []
_lock = threading.Condition()
_version = 0
_seq = 0

PAGE = r"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DELTARUNE 游玩模型 · 实时思考</title>
<style>
  :root { --bg:#0e1016; --panel:#161a24; --line:#2a3140; --dim:#8b93a7; --txt:#e6e9f2;
          --think:#7fd1a8; --ans:#e8c46a; --accent:#6fa8ff; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--txt);
         font:14px/1.55 "Segoe UI", "Microsoft YaHei", system-ui, sans-serif; }
  header { position:sticky; top:0; z-index:5; display:flex; align-items:center; gap:12px;
           padding:10px 18px; background:#0b0d12ee; border-bottom:1px solid var(--line); }
  header h1 { font-size:15px; margin:0; font-weight:600; letter-spacing:.3px; }
  #state { color:var(--dim); font-size:12px; }
  #state.live { color:var(--think); }
  #meta { color:var(--dim); font-size:12px; margin-left:auto; text-align:right; }
  main { max-width:1200px; margin:0 auto; padding:14px 18px 40vh; }
  .turn { border:1px solid var(--line); border-radius:10px; margin:12px 0; overflow:hidden;
          background:var(--panel); }
  .turn.live { border-color:var(--accent); box-shadow:0 0 0 1px #6fa8ff33; }
  .turn h2 { margin:0; padding:7px 12px; font-size:12px; font-weight:600; color:#cfd5e6;
             background:#11141c; border-bottom:1px solid var(--line); display:flex; gap:10px; }
  .turn h2 .step { color:var(--accent); }
  .turn h2 .hint { color:var(--dim); font-weight:400; }
  .turn h2 .t { margin-left:auto; color:var(--dim); font-weight:400; }
  .cols { display:grid; grid-template-columns: 1fr 1fr; gap:0; }
  .col { padding:9px 12px; min-width:0; }
  .col + .col { border-left:1px solid var(--line); }
  .col .lab { font-size:11px; letter-spacing:.5px; color:var(--dim); margin-bottom:4px; }
  .col pre { margin:0; white-space:pre-wrap; word-break:break-word; font:13px/1.55
             "Cascadia Code", "Consolas", "Microsoft YaHei", monospace; }
  .think pre { color:var(--think); }
  .ans pre { color:var(--ans); }
  .empty { color:var(--dim); font-style:italic; }
  @media (max-width: 900px) { .cols { grid-template-columns: 1fr; }
    .col + .col { border-left:none; border-top:1px solid var(--line); } }
</style>
</head>
<body>
<header>
  <h1>DELTARUNE · 实时思考 / 回答</h1>
  <span id="state">连接中…</span>
  <span id="meta"></span>
</header>
<main id="turns"></main>
<script>
const turnsEl = document.getElementById('turns');
const stateEl = document.getElementById('state');
const metaEl = document.getElementById('meta');
const blocks = new Map();   // step -> {el, think, ans, live}
let lastStep = -1;
function fmtTime(ts) { const d = new Date((ts || Date.now()/1000) * 1000);
  return d.toLocaleTimeString('zh-CN', {hour12:false}); }
function ensure(step, meta) {
  if (blocks.has(step)) return blocks.get(step);
  const el = document.createElement('div'); el.className = 'turn live';
  const h = document.createElement('div'); h.className = 'h2';
  h.innerHTML = '<span class="step">step ' + step + '</span><span class="hint">' +
     ((meta && (meta.hint || '') + (meta.room ? ' · ' + meta.room : '')) || '') +
     '</span><span class="t">' + fmtTime() + '</span>';
  const cols = document.createElement('div'); cols.className = 'cols';
  const thinkCol = document.createElement('div'); thinkCol.className = 'col think';
  thinkCol.innerHTML = '<div class="lab">思考 reasoning</div><pre></pre>';
  const ansCol = document.createElement('div'); ansCol.className = 'col ans';
  ansCol.innerHTML = '<div class="lab">回答 answer</div><pre></pre>';
  cols.appendChild(thinkCol); cols.appendChild(ansCol); el.appendChild(h); el.appendChild(cols);
  turnsEl.appendChild(el);
  const tEl = thinkCol.querySelector('pre'), aEl = ansCol.querySelector('pre');
  tEl.innerHTML = '<span class="empty">…</span>';
  blocks.set(step, {el, tEl, aEl, tText: '', aText: '', live: true});
  lastStep = Math.max(lastStep, step);
  // keep only the newest 30 turns in the DOM
  const all = turnsEl.querySelectorAll('.turn');
  if (all.length > 30) all[0].remove();
  return blocks.get(step);
}
function append(step, which, text) {
  const b = blocks.get(step) || ensure(step, null);
  if (which === 'think') { b.tText += text; b.tEl.textContent = b.tText; }
  else { b.aText += text; b.aEl.textContent = b.aText; }
}
function endTurn(step) {
  const b = blocks.get(step); if (!b) return;
  b.live = false; b.el.classList.remove('live');
  if (!b.tText) b.tEl.innerHTML = '<span class="empty">（无思考输出）</span>';
  if (!b.aText) b.aEl.innerHTML = '<span class="empty">（无回答输出）</span>';
}
function handle(ev) {
  if (!ev || ev.step === undefined) return;
  if (ev.kind === 'start') { ensure(ev.step, ev.meta || null); }
  else if (ev.kind === 'reasoning') { append(ev.step, 'think', ev.text || ''); }
  else if (ev.kind === 'content') { append(ev.step, 'answer', ev.text || ''); }
  else if (ev.kind === 'end') { endTurn(ev.step); }
  if (ev.step >= lastStep) {
    stateEl.textContent = '流式接收中…'; stateEl.className = 'live';
    if (window.scrollY + window.innerHeight > document.body.scrollHeight - 400) window.scrollTo(0, document.body.scrollHeight);
  }
}
function markIdle() { stateEl.textContent = '等待下一步（模型思考中或游戏进行中）'; stateEl.className = ''; }
const es = new EventSource('/events');
es.onmessage = (e) => {
  let ev; try { ev = JSON.parse(e.data); } catch (_) { return; }
  if (ev.kind === 'history') {
    (ev.events || []).forEach(handle);
    (ev.done_steps || []).forEach(endTurn);
    markIdle();
    return;
  }
  handle(ev);
};
es.onerror = () => { stateEl.textContent = '连接断开，重连中…'; stateEl.className = ''; };
fetch('/status').then(r => r.json()).then(s => {
  metaEl.textContent = 'model ' + (s.model || '?') + ' · 事件 ' + s.events;
}).catch(() => {});
setInterval(markIdle, 15000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # quiet
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/events"):
            self._sse()
        elif self.path.startswith("/status"):
            with _lock:
                done = sorted({e.get("step") for e in _events if e.get("kind") == "end"})
                model = next((e.get("meta", {}).get("model") for e in reversed(_events) if e.get("meta", {}).get("model")), None)
                out = {"events": len(_events), "version": _version, "done_steps": done[-20:], "model": model}
            self._send(200, json.dumps(out))
        elif self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self):
        if not self.path.startswith("/push"):
            self._send(404, "not found", "text/plain; charset=utf-8")
            return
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
                        # cursor is an index into the (possibly trimmed) list; recompute from tail
                        new = list(_events[-500:])
                # send events we have not sent yet: track by object of the last sent event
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print("live viewer on http://%s:%d/" % (args.host, args.port), flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
