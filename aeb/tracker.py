"""Multi-object tracker with one Kalman filter per object and axis.

Monocular range is noisy (several metres at 60 m), and TTC needs the *rate* of range
change. Differentiating raw measurements would turn that noise into phantom
closing speeds, so each object gets a Kalman filter whose measurement noise is
the per-detection sigma propagated from camera geometry (see perception.py).

Two details matter for AEB:

* Ego acceleration is a known input. When the AEB brakes at 9 m/s^2 the relative
  velocity changes by exactly that amount; feeding it in keeps the filter from
  lagging behind its own braking.
* The range filter also estimates the target's own acceleration (constant-
  acceleration model with the ego acceleration as known input), so a lead car
  that brakes hard is recognised within a few frames (Euro NCAP CCRb).
* New tracks start with the prior "object is stationary" (range rate = -ego speed)
  with a wide variance. Tracks need ``min_hits`` consecutive hits to be confirmed,
  which suppresses single-frame clutter from the detector.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

from .config import TrackerConfig
from .perception import Measurement


@dataclass
class _KF1D:
    """Constant-velocity Kalman filter for one axis: state [position, velocity]."""
    x: np.ndarray
    P: np.ndarray

    def predict(self, dt: float, accel_sigma: float, accel_input: float = 0.0) -> None:
        F = np.array([[1.0, dt], [0.0, 1.0]])
        G = np.array([0.5 * dt * dt, dt])
        self.x = F @ self.x + G * accel_input
        self.P = F @ self.P @ F.T + np.outer(G, G) * accel_sigma ** 2

    def innovation(self, z: float, r_sigma: float):
        y = z - self.x[0]
        s = self.P[0, 0] + r_sigma ** 2
        return y, s

    def update(self, z: float, r_sigma: float) -> None:
        y, s = self.innovation(z, r_sigma)
        k = self.P[:, 0] / s
        self.x = self.x + k * y
        self.P = self.P - np.outer(k, self.P[0, :])


@dataclass
class _KFRange:
    """Range filter, state [range, range_rate, target_accel].

    range'' = target_accel - ego_accel; ego_accel is a known input, target_accel is a
    random walk (jerk noise)."""
    x: np.ndarray
    P: np.ndarray

    def predict(self, dt: float, jerk_sigma: float, accel_sigma: float, ego_accel: float) -> None:
        F = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        B = np.array([-0.5 * dt * dt, -dt, 0.0])
        self.x = F @ self.x + B * ego_accel
        Gj = np.array([dt ** 3 / 6.0, 0.5 * dt * dt, dt])
        Ga = np.array([0.5 * dt * dt, dt, 0.0])
        self.P = F @ self.P @ F.T + np.outer(Gj, Gj) * jerk_sigma ** 2 \
            + np.outer(Ga, Ga) * accel_sigma ** 2

    def innovation(self, z: float, r_sigma: float):
        return z - self.x[0], self.P[0, 0] + r_sigma ** 2

    def update(self, z: float, r_sigma: float) -> None:
        y, s = self.innovation(z, r_sigma)
        k = self.P[:, 0] / s
        self.x = self.x + k * y
        self.P = self.P - np.outer(k, self.P[0, :])


@dataclass
class Track:
    track_id: int
    label: str
    _r: _KFRange = field(repr=False)
    _l: _KF1D = field(repr=False)
    hits: int = 1
    missed: int = 0
    confirmed: bool = False

    @property
    def range_m(self) -> float:
        return float(self._r.x[0])

    @property
    def range_rate(self) -> float:
        """d(range)/dt in m/s, negative when closing."""
        return float(self._r.x[1])

    @property
    def range_rate_sigma(self) -> float:
        return float(math.sqrt(max(self._r.P[1, 1], 0.0)))

    @property
    def target_accel(self) -> float:
        """Estimated absolute longitudinal acceleration of the object (m/s^2)."""
        return float(self._r.x[2])

    @property
    def target_accel_sigma(self) -> float:
        return float(math.sqrt(max(self._r.P[2, 2], 0.0)))

    @property
    def lateral_m(self) -> float:
        return float(self._l.x[0])

    @property
    def lateral_rate(self) -> float:
        return float(self._l.x[1])

    @property
    def lateral_rate_sigma(self) -> float:
        return float(math.sqrt(max(self._l.P[1, 1], 0.0)))

    @property
    def closing_speed(self) -> float:
        return -self.range_rate


class Tracker:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.tracks: List[Track] = []
        self._ids = itertools.count(1)

    def reset(self) -> None:
        self.tracks.clear()

    def _new_track(self, m: Measurement, ego_speed: float) -> Track:
        rate_sigma = max(5.0, 0.7 * ego_speed)
        r = _KFRange(np.array([m.range_m, -ego_speed, 0.0]),
                     np.diag([m.range_sigma ** 2, rate_sigma ** 2, 2.0 ** 2]))
        lat = _KF1D(np.array([m.lateral_m, 0.0]),
                    np.diag([m.lateral_sigma ** 2, 2.0 ** 2]))
        return Track(next(self._ids), m.label, r, lat)

    def update(self, measurements: Sequence[Measurement], dt: float,
               ego_speed: float = 0.0, ego_accel: float = 0.0) -> List[Track]:
        """Advance all tracks by ``dt`` and fuse new measurements. Returns confirmed tracks.

        ``ego_accel`` is the ego longitudinal acceleration (negative when braking); for a
        target ahead it enters the relative motion with the opposite sign.
        """
        for t in self.tracks:
            t._r.predict(dt, self.cfg.jerk_sigma, self.cfg.accel_sigma, ego_accel)
            t._l.predict(dt, self.cfg.lateral_accel_sigma)

        # Greedy nearest-neighbour association on normalised innovation.
        g2 = self.cfg.gate_sigma ** 2
        pairs = []
        for ti, t in enumerate(self.tracks):
            for mi, m in enumerate(measurements):
                if m.label != t.label:
                    continue
                yr, sr = t._r.innovation(m.range_m, m.range_sigma)
                yl, sl = t._l.innovation(m.lateral_m, m.lateral_sigma)
                d2r, d2l = yr * yr / sr, yl * yl / sl
                if d2r < g2 and d2l < g2:
                    pairs.append((d2r + d2l, ti, mi))
        pairs.sort()
        used_t, used_m = set(), set()
        for _, ti, mi in pairs:
            if ti in used_t or mi in used_m:
                continue
            t, m = self.tracks[ti], measurements[mi]
            t._r.update(m.range_m, m.range_sigma)
            t._l.update(m.lateral_m, m.lateral_sigma)
            t.hits += 1
            t.missed = 0
            if t.hits >= self.cfg.min_hits:
                t.confirmed = True
            used_t.add(ti)
            used_m.add(mi)

        survivors = []
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
                if not t.confirmed or t.missed > self.cfg.max_missed:
                    continue  # tentative tracks must be hit on consecutive frames
            survivors.append(t)
        self.tracks = survivors

        for mi, m in enumerate(measurements):
            if mi not in used_m:
                self.tracks.append(self._new_track(m, ego_speed))
        return [t for t in self.tracks if t.confirmed]
