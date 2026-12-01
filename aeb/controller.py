"""Time-to-collision based AEB state machine.

States (escalating):  OFF -> WARNING (FCW) -> PARTIAL -> FULL

* Target selection: confirmed tracks whose closing speed is known well enough
  (filter sigma below ``max_rate_sigma`` or a fraction of the closing speed) and which are inside the ego corridor now,
  or predicted to be inside it at the time of collision (crossing pedestrians),
  where a crossing is only predicted from a lateral speed clearly above noise.
* Escalation: TTC thresholds, plus a required-deceleration check
  a_req = v_rel^2 / (2 * (gap - standstill_gap - v_rel * system_delay)),
  which triggers full braking at high closing speeds where a pure TTC threshold
  reacts too late. Partial braking escalates to full as soon as the partial
  deceleration is no longer enough.
* A lead vehicle that is itself braking (target acceleration clearly below zero)
  is handled with an "enhanced" TTC and required deceleration that account for
  its deceleration until it stops.
* Once braking, the brake is latched until the relative motion has (almost)
  stopped. TTC grows while the car slows down, so releasing on TTC would make the
  car creep back towards the obstacle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional, Sequence

from .config import AEBConfig
from .tracker import Track

OBJECT_HALF_WIDTH = {
    "person": 0.3, "bicycle": 0.4, "motorcycle": 0.5,
    "car": 0.9, "bus": 1.3, "truck": 1.3,
}


class AEBState(IntEnum):
    OFF = 0
    WARNING = 1
    PARTIAL = 2
    FULL = 3


@dataclass
class AEBOutput:
    state: AEBState
    brake: float                 # normalized brake request [0, 1]
    ttc: float                   # s, inf if not closing
    gap: float                   # m, bumper-to-target, inf if no target
    required_decel: float        # m/s^2
    target_id: Optional[int]
    target_label: Optional[str]

    @property
    def warning(self) -> bool:
        return self.state >= AEBState.WARNING


class AEBController:
    def __init__(self, cfg: AEBConfig, bumper_offset: float = 0.0):
        self.cfg = cfg
        self.bumper_offset = bumper_offset
        self.state = AEBState.OFF
        self._standstill_time = 0.0

    def reset(self) -> None:
        self.state = AEBState.OFF
        self._standstill_time = 0.0

    # ------------------------------------------------------------------ helpers
    def corridor_half_width(self, label: str) -> float:
        return self.cfg.ego_half_width + self.cfg.path_margin + OBJECT_HALF_WIDTH.get(label, 0.5)

    def in_path(self, t: Track, ttc: float) -> bool:
        half = self.corridor_half_width(t.label)
        if abs(t.lateral_m) < half:
            return True
        min_v = max(self.cfg.min_crossing_speed, 2.0 * t.lateral_rate_sigma)
        if math.isfinite(ttc) and abs(t.lateral_rate) > min_v:
            # Will the object be inside the corridor when we arrive?
            lat_at_ttc = t.lateral_m + t.lateral_rate * ttc
            crosses = (t.lateral_m > half > lat_at_ttc) or (t.lateral_m < -half < lat_at_ttc)
            return abs(lat_at_ttc) < half or crosses
        return False

    def _lead_decel(self, t: Track) -> float:
        """Deceleration of the target (>0) if it is clearly braking, else 0."""
        if t.target_accel < -max(self.cfg.min_lead_decel, 2.0 * t.target_accel_sigma):
            return -t.target_accel
        return 0.0

    def _ttc(self, gap: float, closing: float, v_ego: float = 0.0, lead_decel: float = 0.0) -> float:
        gap = max(gap, 0.0)
        if lead_decel <= 0.0:
            return gap / closing if closing > 0.1 else math.inf
        # Enhanced TTC: the target keeps braking at lead_decel until it stops,
        # the ego keeps its current speed.
        A, v_t = lead_decel, max(v_ego - closing, 0.0)
        t_hit = (-closing + math.sqrt(closing * closing + 2.0 * A * gap)) / A
        t_stop = v_t / A
        if t_hit <= t_stop:
            return t_hit
        gap_s = gap - closing * t_stop - 0.5 * A * t_stop * t_stop
        return t_stop + gap_s / v_ego if v_ego > 0.1 else math.inf

    def _required_decel(self, gap: float, closing: float, v_ego: float = 0.0,
                        lead_decel: float = 0.0) -> float:
        room = max(gap - self.cfg.standstill_gap - max(closing, 0.0) * self.cfg.system_delay, 0.1)
        if lead_decel <= 0.0:
            return closing ** 2 / (2.0 * room) if closing > 0.0 else 0.0
        v_t = max(v_ego - closing, 0.0)
        # Case A: relative speed is cancelled while the lead is still moving.
        if closing > 0.0:
            a_rel = lead_decel + closing ** 2 / (2.0 * room)
            t_match = closing / (a_rel - lead_decel)
            if t_match <= v_t / lead_decel:
                return a_rel
        # Case B: the lead stops first; ego must stop within gap + lead stopping distance.
        return v_ego ** 2 / (2.0 * (room + v_t ** 2 / (2.0 * lead_decel)))

    def _requested_level(self, ttc: float, a_req: float) -> AEBState:
        c = self.cfg
        if ttc < c.ttc_full or a_req > c.decel_full_ratio * c.max_decel:
            return AEBState.FULL
        if self.state >= AEBState.PARTIAL and a_req > c.partial_brake * c.max_decel:
            return AEBState.FULL  # partial braking is not enough any more
        if ttc < c.ttc_partial:
            return AEBState.PARTIAL
        if ttc < c.ttc_warning:
            return AEBState.WARNING
        return AEBState.OFF

    # --------------------------------------------------------------------- step
    def step(self, tracks: Sequence[Track], ego_speed: float, dt: float) -> AEBOutput:
        c = self.cfg

        # Most critical in-path target = smallest TTC (ties broken by gap).
        best = None
        for t in tracks:
            if t.range_rate_sigma > max(c.max_rate_sigma, c.max_rate_sigma_rel * t.closing_speed):
                continue  # closing speed not yet known well enough to act on
            gap = t.range_m - self.bumper_offset
            ttc = self._ttc(gap, t.closing_speed, ego_speed, self._lead_decel(t))
            if not self.in_path(t, ttc):
                continue
            key = (ttc, gap)
            if best is None or key < best[0]:
                best = (key, t, gap, ttc)

        if best is None:
            ttc, gap, a_req, target = math.inf, math.inf, 0.0, None
        else:
            _, target, gap, ttc = best
            a_req = self._required_decel(gap, target.closing_speed, ego_speed,
                                         self._lead_decel(target))

        braking = self.state >= AEBState.PARTIAL

        # Standstill: hold the brake for a moment, then hand back to the driver.
        if braking and ego_speed < 0.1:
            self._standstill_time += dt
            if self._standstill_time >= c.standstill_hold:
                self.state = AEBState.OFF
                self._standstill_time = 0.0
            return self._output(ttc, gap, a_req, target)
        self._standstill_time = 0.0

        if ego_speed < c.min_speed and not braking:
            self.state = AEBState.OFF
            return self._output(ttc, gap, a_req, target)

        requested = self._requested_level(ttc, a_req)
        closing = target.closing_speed if target is not None else 0.0
        if target is not None and self._lead_decel(target) > 0.0 and ego_speed > 0.5:
            closing = max(closing, c.release_closing_speed + 0.1)  # lead still braking: hold
        if requested >= self.state:
            self.state = requested
        elif braking and target is not None and closing > c.release_closing_speed:
            pass  # latched: keep braking until relative motion is stopped
        else:
            self.state = requested
        return self._output(ttc, gap, a_req, target)

    def _output(self, ttc, gap, a_req, target) -> AEBOutput:
        brake = {AEBState.PARTIAL: self.cfg.partial_brake,
                 AEBState.FULL: self.cfg.full_brake}.get(self.state, 0.0)
        return AEBOutput(self.state, brake, ttc, gap, a_req,
                         target.track_id if target else None,
                         target.label if target else None)
