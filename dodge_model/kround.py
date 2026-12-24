"""K.Round (the King checker piece) bullet patterns for the dodge sim.

Source: exported ch1 GML (obj_dbulletcontroller / obj_dbullet_maker / obj_dbullet_vert):
  * obj_dbullet_maker  (spr_diamondbullet_form): appears ABOVE the box, fades in and
    tracks the heart (futuredir = point_direction(x, y, heart.x, heart.y)), then fires a
    fast diamond (obj_regularbullet + spr_diamondbullet, speed 6 in the real game)
    straight at the heart's position at the fire moment.
  * obj_dbullet_vert   (spr_diamondbullet_vert): diamonds entering vertically from
    above/below the box at the heart's column (+-spread) and crossing the box.
  * checkerboard tiles (spr_checkertile_bullet): patterns.CheckerSweep (K.Round-like
    checkerboard sweep).

Sim reconstruction: speeds/periods are scaled for the 86x87 K.Round battle box at
30 fps; the maker is a telegraph "marker" above the box (exposed as `markers`, drawn by
the renderer — not a damaging bullet), and the shot is a 3.6-4.2 px/f diamond aimed at
the soul's position at the fire moment.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from dodge_model.patterns import CheckerSweep, Pattern


class KRoundDiamonds(Pattern):
    """King-piece diamonds: telegraphed aimed shots + vertical diamond drops."""

    name = "kround_diamonds"
    max_live = 40

    def configure(self) -> None:
        r = self.rng
        self.drop_period = int(r.integers(32, 42))        # vertical drop cadence (frames)
        self.shot_period = int(r.integers(80, 100))        # maker cadence (frames)
        self.drop_speed = float(r.uniform(1.9, 2.3))      # px/frame
        self.shot_speed = float(r.uniform(2.5, 2.9))      # px/frame
        self.marker_frames = int(r.integers(20, 24))      # telegraph length
        self.size = 8.0                                   # half hitbox of a diamond (16x16)
        self._next_drop = int(r.integers(30, 40))
        self._next_shot = int(r.integers(44, 56))
        self.markers: List[Dict[str, Any]] = []           # telegraphs for the renderer

    def _diamond(self, cx: float, cy: float, hs: float, vs: float) -> Dict[str, Any]:
        s = self.size
        return {"bbox": [cx - s, cy - s, cx + s, cy + s], "hs": hs, "vs": vs, "kind": "diamond"}

    def spawn(self, state: Dict[str, Any], frame: int) -> List[Dict[str, Any]]:
        r = self.rng
        soul = state["soul"]
        scx, scy = float(soul["cx"]), float(soul["cy"])
        out: List[Dict[str, Any]] = []

        # advance live markers; a marker fires when its telegraph ends
        keep: List[Dict[str, Any]] = []
        for m in self.markers:
            m["age"] += 1
            m["aim"] = math.atan2(scy - m["y"], scx - m["x"])
            if m["age"] >= self.marker_frames:
                vx, vy = scx - m["x"], scy - m["y"]
                d = math.hypot(vx, vy) or 1.0
                out.append(self._diamond(m["x"], m["y"], vx / d * self.shot_speed, vy / d * self.shot_speed))
            else:
                keep.append(m)
        self.markers = keep

        if frame >= self._next_drop:
            self._next_drop = frame + self.drop_period
            from_top = r.random() < 0.5
            x = float(r.uniform(8.0, self.W - 8.0))
            if from_top:
                out.append(self._diamond(x, -10.0, 0.0, self.drop_speed))
            else:
                out.append(self._diamond(x, self.H + 10.0, 0.0, -self.drop_speed))
        if frame >= self._next_shot:
            self._next_shot = frame + self.shot_period
            x = float(r.uniform(14.0, self.W - 14.0))
            self.markers.append({"x": x, "y": -6.0, "age": 0,
                                 "aim": math.atan2(scy + 6.0, scx - x)})
        return out

    def update(self, state: Dict[str, Any], frame: int) -> None:
        pass


class KRoundJump(Pattern):
    """K.Round's leap (obj_checkers_enemy -> obj_checkers_leap): the king checker jumps.

    GML: the checkers enemy hides (visible = 0) and spawns obj_checkers_leap at its
    position; the leap picks targetx = obj_heart.x (+8) - half its width, gives itself
    hspeed = (targetx - x) / 28 (homing on the soul's column at jump start) and
    vspeed = -17 / gravity = 1 (amnt -> 4 leaps, then a harmless return jump).  It
    lands at the bottom of the battle area, crouches (jumpmax 10 when amt >= 1), then
    leaps again.  obj_checkers_leap's Other_15: active == 1 -> scr_damage().

    Sim reconstruction: the king checker comes down from above the box, aimed at the
    soul's column, lands at the bottom (killing/crouching on the soul if it is there),
    crouches, and leaps again (3-4 times per series).
    """

    name = "kround_jump"
    max_live = 12

    def configure(self) -> None:
        r = self.rng
        # Sim-scale piece: the real sprites are 43x77 at 2x (the king checker is 86x154,
        # mostly outside the 86x87 box); the sim's hitbox for the falling piece is a
        # narrow 11-13 x 18-24 checker so the myopic planner (14.6 px look-ahead) can
        # still sidestep it, matching the "leap lands on the soul's column" mechanic.
        self.size_w = float(r.uniform(11.0, 13.0))
        self.size_h = float(r.uniform(18.0, 24.0))
        self.fall_speed = float(r.uniform(2.8, 3.4))      # px/frame
        self.crouch_frames = int(r.integers(12, 18))      # stay at the bottom (active)
        self.series = int(r.integers(3, 5))               # leaps per series (amt 1..4)
        self.first = int(r.integers(30, 44))
        self.pause = int(r.integers(64, 84))              # pause between series
        self._left = 0
        self._next = self.first
        self._fall_frames = int(round((self.H + self.size_h + 4.0) / self.fall_speed))

    def spawn(self, state: Dict[str, Any], frame: int) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        if self._left <= 0:
            if frame < self._next:
                return out
            self._left = self.series
            self._next = frame
        if frame >= self._next:
            soul = state["soul"]
            scx = float(soul["cx"])
            hw = self.size_w * 0.5
            x = min(max(scx, hw + 2.0), self.W - hw - 2.0)
            out.append({"bbox": [x - hw, -self.size_h - 2.0, x + hw, -2.0],
                        "hs": (scx - x) / 28.0, "vs": self.fall_speed, "kind": "leap"})
            self._left -= 1
            if self._left > 0:
                self._next = frame + self._fall_frames + self.crouch_frames + 4
            else:
                self._next = frame + self.pause
        return out

    def update(self, state: Dict[str, Any], frame: int) -> None:
        for b in state["bullets"]:
            if b.get("kind") != "leap" or b.get("dead"):
                continue
            bb = [float(v) for v in b["bbox"]]
            if bb[3] >= self.H - 1e-6:
                h = max(1.0, bb[3] - bb[1])
                b["bbox"] = [bb[0], self.H - h, bb[2], self.H]
                b["hs"] = 0.0
                b["vs"] = 0.0
                n = int(b.get("_crouch", 0)) + 1
                b["_crouch"] = n
                if n > self.crouch_frames:
                    b["dead"] = True


class KRoundMix(Pattern):
    """K.Round mix: checkerboard sweep (CheckerSweep) + diamonds (KRoundDiamonds)."""

    name = "kround_mix"
    max_live = 90

    def configure(self) -> None:
        self.sweep = CheckerSweep(rng=self.rng, box_size=self.box_size)
        self.diamonds = KRoundDiamonds(rng=self.rng, box_size=self.box_size)
        self.jump = KRoundJump(rng=self.rng, box_size=self.box_size)
        # the checkerboard corridor is already demanding: slow the diamonds down a bit
        d = self.diamonds
        d.drop_period = int(d.drop_period * 1.7)
        d.shot_period = int(d.shot_period * 1.6)
        d._next_drop = int(d._next_drop * 1.5) + 10
        d._next_shot = int(d._next_shot * 1.5) + 20
        d.marker_frames = max(d.marker_frames, 24)
        # the leap also pauses a bit longer in the mix
        j = self.jump
        j._next = j.first + 18
        j.pause = int(j.pause * 1.2) + 10
        self.max_live = (self.sweep.max_live or 40) + 20

    @property
    def markers(self) -> List[Dict[str, Any]]:
        return getattr(self.diamonds, "markers", [])

    def spawn(self, state: Dict[str, Any], frame: int) -> List[Dict[str, Any]]:
        bullets = self.sweep.spawn(state, frame)
        bullets.extend(self.diamonds.spawn(state, frame))
        bullets.extend(self.jump.spawn(state, frame))
        return bullets

    def update(self, state: Dict[str, Any], frame: int) -> None:
        self.sweep.update(state, frame)
        self.jump.update(state, frame)
