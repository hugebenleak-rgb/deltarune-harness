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
    a = v[225:335]
    white = (a[:,:,0] > 190) & (a[:,:,1] > 190) & (a[:,:,2] > 190)
    rows = white.mean(axis=1)
    ys = np.nonzero(rows > 0.05)[0]
    if len(ys) == 0: return None, 0.0
    y1 = int(ys.max()) + 225
    y0 = max(225, y1 - 30)
    g = v[y0:y1+1, :, 1].astype(float)
    sel = g[g > 80]
    return y1 - 40, (float(sel.mean()) if len(sel) else 0.0)
def snap(b):
    if b is None: return None
    for r in (240, 280):
        if abs(b - r) <= 18: return r
    return None
p, room = pos(); print("start", p, flush=True)
# initial lane from first band observation
lane = None
t0 = time.time(); alpha_prev = 0.0; act_start = None; act_row = None; last_print = 0.0; last_switch = 0.0
h.kbd.set_held(["x", "right"])
while time.time() - t0 < 45 and room == "room_field_checkers6":
    brow, alpha = observe(); now = time.time()
    row = snap(brow)
    if lane is None and row is not None:
        # go to safe lane for this row
        tgt = "bot" if row == 240 else "top"
        key = "down" if tgt == "bot" else "up"
        h.kbd.set_held([key, "x", "right"]); ts = time.time()
        target_y = 238 if tgt == "bot" else 192
        while time.time() - ts < 0.9:
            pp, rr = pos()
            if (tgt == "bot" and pp[1] >= target_y) or (tgt == "top" and pp[1] <= target_y): break
            time.sleep(0.02)
        h.kbd.set_held(["x", "right"]); lane = tgt
        print(f"initial lane={lane} at {pp}", flush=True)
    if alpha >= 225 and alpha_prev < 210:
        act_start = now; act_row = row
    if act_start is not None and now - act_start >= 0.30:
        if act_row == 240 and lane == "bot" and now - last_switch > 0.4:
            h.kbd.set_held(["up", "x", "right"]); ts = time.time()
            while time.time() - ts < 0.8:
                pp, rr = pos()
                if pp[1] <= 193: break
                time.sleep(0.02)
            h.kbd.set_held(["x", "right"]); lane = "top"; last_switch = time.time()
            print(f"  switch bot->top x={pp[0]:.0f} y={pp[1]:.0f} t={now-t0:.1f}", flush=True)
        elif act_row == 280 and lane == "top" and now - last_switch > 0.4:
            h.kbd.set_held(["down", "x", "right"]); ts = time.time()
            while time.time() - ts < 0.8:
                pp, rr = pos()
                if pp[1] >= 237: break
                time.sleep(0.02)
            h.kbd.set_held(["x", "right"]); lane = "bot"; last_switch = time.time()
            print(f"  switch top->bot x={pp[0]:.0f} y={pp[1]:.0f} t={now-t0:.1f}", flush=True)
        act_start = None
    if now - last_print > 2.5:
        last_print = now
        p, room = pos()
        print(f"t={now-t0:.1f} pos=({p[0]:.0f},{p[1]:.0f}) lane={lane} row={row} alpha={alpha:.0f}", flush=True)
        if room != "room_field_checkers6":
            print("ROOM CHANGED ->", room, p, flush=True); break
    alpha_prev = alpha
    time.sleep(0.02)
h.kbd.set_held([]); time.sleep(0.3)
p, room = pos(); print("END", p, room, flush=True)
