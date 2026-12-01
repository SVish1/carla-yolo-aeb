"""Scenario catalogue, loosely modelled on the Euro NCAP AEB test protocols.

The same definitions drive both the GPU-free kinematic simulation and the CARLA
runner, so results from both can be compared scenario by scenario.

Coordinate convention (ego frame at t=0): x forward, y right. ``gap`` is
front bumper -> nearest face of the target.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List

KMH = 1.0 / 3.6

# Typical true dimensions (length, width, height) per target type
TARGET_DIMS: Dict[str, tuple] = {
    "car": (4.5, 1.8, 1.5),
    "truck": (8.0, 2.5, 3.0),
    "person": (0.3, 0.5, 1.75),
    "bicycle": (1.8, 0.6, 1.7),
}


@dataclass(frozen=True)
class Scenario:
    name: str
    family: str
    description: str
    ego_speed: float                 # m/s
    target: str                      # COCO label of the target
    gap0: float                      # m, initial bumper-to-target gap
    target_speed: float = 0.0        # m/s, longitudinal
    target_decel: float = 0.0        # m/s^2, target braking (CCRb)
    target_brake_time: float = 0.0   # s, when the target starts braking
    lateral0: float = 0.0            # m, initial lateral offset (+ = right)
    lateral_speed: float = 0.0       # m/s (crossing targets)
    expect_brake: bool = True        # False -> false-positive test, AEB must NOT brake
    tags: tuple = field(default_factory=tuple)

    @property
    def dims(self) -> tuple:
        return TARGET_DIMS[self.target]


def _ccr_gap(v_rel: float) -> float:
    """Start ~4.5 s before impact, inside the 80 m perception range."""
    return min(4.5 * v_rel + 5.0, 75.0)


def ccrs(ego_kmh: float) -> Scenario:
    v = ego_kmh * KMH
    return Scenario(f"CCRs_{ego_kmh:.0f}", "CCRs",
                    "Car-to-Car Rear stationary: ego approaches a stopped car.",
                    v, "car", _ccr_gap(v))


def ccrm(ego_kmh: float, target_kmh: float = 20.0) -> Scenario:
    v, vt = ego_kmh * KMH, target_kmh * KMH
    return Scenario(f"CCRm_{ego_kmh:.0f}", "CCRm",
                    f"Car-to-Car Rear moving: slower car ahead at {target_kmh:.0f} km/h.",
                    v, "car", _ccr_gap(v - vt), target_speed=vt)


def ccrb(gap: float, decel: float, kmh: float = 50.0) -> Scenario:
    v = kmh * KMH
    return Scenario(f"CCRb_{decel:.0f}ms2_{gap:.0f}m", "CCRb",
                    f"Car-to-Car Rear braking: lead car at {kmh:.0f} km/h brakes "
                    f"at {decel:.0f} m/s^2 from a {gap:.0f} m gap.",
                    v, "car", gap, target_speed=v, target_decel=decel, target_brake_time=1.0)


def cpna(ego_kmh: float, ped_kmh: float = 5.0, start_lateral: float = 4.0) -> Scenario:
    """Pedestrian from the near (right) side; reaches the ego centreline at the
    moment of impact if the ego does not brake (50 % impact point)."""
    v, vp = ego_kmh * KMH, ped_kmh * KMH
    t_impact = start_lateral / vp
    return Scenario(f"CPNA_{ego_kmh:.0f}", "CPNA",
                    "Pedestrian crossing from the near side, 50 % impact point.",
                    v, "person", v * t_impact, lateral0=start_lateral, lateral_speed=-vp)


def cpfa(ego_kmh: float, ped_kmh: float = 8.0, start_lateral: float = -6.0) -> Scenario:
    v, vp = ego_kmh * KMH, ped_kmh * KMH
    t_impact = abs(start_lateral) / vp
    return Scenario(f"CPFA_{ego_kmh:.0f}", "CPFA",
                    "Pedestrian running from the far side, 50 % impact point.",
                    v, "person", v * t_impact, lateral0=start_lateral, lateral_speed=vp)


def fp_adjacent_car(ego_kmh: float = 50.0) -> Scenario:
    v = ego_kmh * KMH
    return Scenario(f"FP_adjacent_car_{ego_kmh:.0f}", "FP",
                    "False-positive check: stopped car in the adjacent lane (3.5 m offset).",
                    v, "car", 60.0, lateral0=3.5, expect_brake=False)


def fp_parallel_pedestrian(ego_kmh: float = 40.0) -> Scenario:
    v = ego_kmh * KMH
    return Scenario(f"FP_parallel_ped_{ego_kmh:.0f}", "FP",
                    "False-positive check: pedestrian walking along the kerb (2.6 m offset).",
                    v, "person", 45.0, target_speed=1.4, lateral0=2.6, expect_brake=False)


def default_suite() -> List[Scenario]:
    suite: List[Scenario] = []
    suite += [ccrs(k) for k in (20, 30, 40, 50, 60, 70, 80)]
    suite += [ccrm(k) for k in (40, 50, 60, 70, 80)]
    suite += [ccrb(g, d) for g in (12.0, 40.0) for d in (2.0, 6.0)]
    suite += [cpna(k) for k in (20, 30, 40, 50, 60)]
    suite += [cpfa(k) for k in (20, 30, 40, 50, 60)]
    suite += [fp_adjacent_car(50), fp_adjacent_car(80), fp_parallel_pedestrian(30),
              fp_parallel_pedestrian(50)]
    return suite


def by_name(name: str) -> Scenario:
    for s in default_suite():
        if s.name == name:
            return s
    raise KeyError(f"Unknown scenario {name!r}. Use --list to see all scenarios.")


__all__ = ["Scenario", "default_suite", "by_name", "ccrs", "ccrm", "ccrb", "cpna", "cpfa",
           "fp_adjacent_car", "fp_parallel_pedestrian", "replace", "KMH", "TARGET_DIMS"]
