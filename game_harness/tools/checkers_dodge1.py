import os
import sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from game_harness.harness import GameHarness
from game_harness import bridge
from game_harness.win_backend import capture_window_client
from game_harness.navigate import game_view
h = GameHarness(run_id="_checkers")
win = h.focus(); time.sleep(0.6)
h.kbd.release_all(); time.sleep(0.2)

def pos():
    s = bridge.read_state(); return s["player"], s["room"]

def observe():
    img = capture_window_client(win.hwnd)
    v = game_view(img)
    a = v[212:370]
    white = (a[:,:,0] > 190) & (a[:,:,1] > 190) & (a[:,:,2] > 190)
    rows = white.mean(axis=1)
    ys = np.nonzero(rows > 0.05)[0]
    if len(ys) == 0: return None, 0.0
    y1 = int(ys.max()) + 212
    y0 = max(212, y1 - 30)
    g = v[y0:y1+1, :, 1].astype(float)
    sel = g[g > 80]
    return y1 - 40, (float(sel.mean()) if len(sel) else 0.0)

def snap(b):
    if b is None: return None
    for r in (240, 280, 320):
        if abs(b - r) <= 18: return r
    return None

p, room = pos(); print("start", p, flush=True)
for i in range(30):
    p, room = pos()
    if p[1] <= 197: break
    h.kbd.set_held(["up"]); time.sleep(0.05); h.kbd.set_held([]); time.sleep(0.1)
lane = "top"; t0 = time.time(); alpha_prev = 0.0; act_start = None; act_row = None; last_switch = 0.0; last_print = 0.0
h.kbd.set_held(["x", "right"])
while time.time() - t0 < 80 and room == "room_field_checkers1":
    brow, alpha = observe()
    now = time.time()
    row = snap(brow)
    if alpha >= 225 and alpha_prev < 210:
        act_start = now; act_row = row
    if act_start is not None and now - act_start >= 0.30:
        # active window just ending
        if act_row == 320 and lane == "top" and now - last_switch > 0.4:
            h.kbd.set_held(["down", "x", "right"]); ts = time.time()
            while time.time() - ts < 0.8:
                pp, rr = pos()
                if pp[1] >= 233: break
                time.sleep(0.02)
            h.kbd.set_held(["x", "right"]); lane = "mid"; last_switch = time.time()
            print(f"  switch top->mid x={pp[0]:.0f} y={pp[1]:.0f} t={now-t0:.1f}", flush=True)
        elif act_row == 240 and lane == "mid" and now - last_switch > 0.4:
            h.kbd.set_held(["up", "x", "right"]); ts = time.time()
            while time.time() - ts < 0.8:
                pp, rr = pos()
                if pp[1] <= 197: break
                time.sleep(0.02)
            h.kbd.set_held(["x", "right"]); lane = "top"; last_switch = time.time()
            print(f"  switch mid->top x={pp[0]:.0f} y={pp[1]:.0f} t={now-t0:.1f}", flush=True)
        act_start = None
    if now - last_print > 2.5:
        last_print = now
        p, room = pos()
        print(f"t={now-t0:.1f} pos=({p[0]:.0f},{p[1]:.0f}) lane={lane} row={row} alpha={alpha:.0f}", flush=True)
        if room != "room_field_checkers1":
            print("ROOM CHANGED ->", room, p, flush=True); break
    alpha_prev = alpha
    time.sleep(0.02)
h.kbd.set_held([]); time.sleep(0.3)
p, room = pos(); print("END", p, room, flush=True)

