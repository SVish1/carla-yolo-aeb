"""GPU-free closed-loop validation: kinematic vehicles + a synthetic camera.

CARLA needs a strong NVIDIA GPU. To validate the AEB logic on any laptop (and in CI),
this module replaces CARLA + YOLO with:

* point-mass longitudinal dynamics for ego and target,
* a brake actuator with a jerk-limited ramp,
* a synthetic camera that projects the true object into the image through the same
  pinhole model, then corrupts it the way a real detector does: pixel noise on the
  box edges, object-height deviation from the class prior, missed detections,
  single-frame ghost detections, latency, and camera pitch under braking.

The perception -> tracker -> controller chain under test is the *same code* that
runs in CARLA; only the image + YOLO stage is replaced by the synthetic camera.
"""
from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .config import Config
from .controller import AEBState
from .perception import CameraModel, Detection
from .pipeline import AEBPipeline
from .scenarios import Scenario


@dataclass
class RunResult:
    scenario: str
    family: str
    seed: int
    expect_brake: bool
    ego_speed0_kmh: float
    collided: bool
    impact_speed_rel_kmh: float      # relative speed at impact (0 if avoided)
    ego_impact_speed_kmh: float
    speed_reduction_kmh: float       # ego speed lost before impact / end
    min_gap: float
    first_warning_time: Optional[float]
    first_brake_time: Optional[float]
    ttc_at_first_brake: Optional[float]   # ground-truth TTC when braking started
    max_state: int
    max_decel: float
    outcome: str
    trace: Dict[str, List[float]] = field(default_factory=dict, repr=False)


def classify(expect_brake: bool, collided: bool, v_rel0: float, v_rel_impact: float,
             max_state: int) -> str:
    if not expect_brake:
        return "PASS" if max_state < AEBState.PARTIAL else "FALSE_ACTIVATION"
    if not collided:
        return "AVOIDED"
    if v_rel0 > 0 and v_rel_impact <= 0.5 * v_rel0:
        return "MITIGATED"
    return "FAIL"


class _NullDetector:
    def __call__(self, _img):  # pragma: no cover - never called, sim feeds detections directly
        return []


class KinematicSim:
    def __init__(self, cfg: Config, seed: int = 0):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.pipeline = AEBPipeline(cfg, detector=_NullDetector())
        self.true_cam = CameraModel(copy.deepcopy(cfg.camera))

    # ------------------------------------------------------------- synthetic camera
    def _render(self, label: str, range_cam: float, lateral: float, height: float,
                width: float, pitch_rad: float) -> Optional[Detection]:
        c = self.cfg.camera
        if range_cam < 0.5 or abs(lateral) - width / 2 > range_cam * math.tan(math.radians(c.fov_deg) / 2):
            return None
        self.true_cam.pitch = math.radians(c.pitch_deg) + pitch_rad
        d = self.true_cam.project_box(range_cam, lateral, height, width)
        n = self.cfg.sim.bbox_noise_px
        x1, y1, x2, y2 = (v + self.rng.normal(0.0, n) for v in (d.x1, d.y1, d.x2, d.y2))
        x1, x2 = max(0.0, x1), min(float(c.width), x2)
        y1, y2 = max(0.0, y1), min(float(c.height), y2)
        if x2 - x1 < 2 or y2 - y1 < 2:
            return None
        conf = float(np.clip(0.9 - range_cam / 200.0 + self.rng.normal(0, 0.03), 0.36, 0.99))
        return Detection(label, conf, x1, y1, x2, y2)

    def _ghost(self) -> Detection:
        c = self.cfg.camera
        label = self.rng.choice(["car", "person"])
        h = float(self.rng.uniform(20, 160))
        w = h * (1.4 if label == "car" else 0.4)
        u = float(self.rng.uniform(0, c.width - w))
        v = float(self.rng.uniform(c.height * 0.45, c.height - h))
        return Detection(str(label), 0.4, u, v, u + w, v + h)

    # -------------------------------------------------------------------- run
    def run(self, sc: Scenario, keep_trace: bool = False) -> RunResult:
        cfg, s = self.cfg, self.cfg.sim
        self.pipeline.reset()
        dt = s.dt
        length, width, height_nom = sc.dims
        true_height = height_nom * float(np.clip(1.0 + self.rng.normal(0, s.height_spread), 0.8, 1.2))

        ego_x, ego_v = 0.0, sc.ego_speed            # ego_x = front bumper position
        tgt_x, tgt_y, tgt_v = sc.gap0, sc.lateral0, sc.target_speed
        decel = 0.0
        decel_rate = cfg.aeb.max_decel / max(s.brake_rise_time, 1e-3)
        half_ego = cfg.aeb.ego_half_width
        queue: deque = deque([[] for _ in range(s.latency_frames)])

        v_rel0 = sc.ego_speed - sc.target_speed
        collided, v_rel_imp, v_ego_imp = False, 0.0, 0.0
        min_gap = math.inf
        first_warn = first_brake = ttc_first_brake = None
        max_state, max_decel = 0, 0.0
        trace: Dict[str, List[float]] = {k: [] for k in
                                         ("t", "gap", "ego_v", "ttc_true", "ttc_est", "brake", "state", "decel")}

        t = 0.0
        stopped_since = None
        while t < s.max_time:
            # --- perception (synthetic camera, delayed) ---
            gap = tgt_x - ego_x
            range_cam = gap + cfg.camera.bumper_offset
            dets: List[Detection] = []
            if self.rng.random() < s.detection_prob:
                pitch = math.radians(s.pitch_per_decel_deg * decel)
                d = self._render(sc.target, range_cam, tgt_y, true_height, width, pitch)
                if d is not None:
                    dets.append(d)
            if self.rng.random() < s.false_positive_rate:
                dets.append(self._ghost())
            queue.append(dets)
            delayed = queue.popleft()

            res = self.pipeline.step_detections(delayed, ego_v, dt)
            out = res.aeb

            # --- bookkeeping ---
            closing_true = ego_v - tgt_v
            lat_overlap = abs(tgt_y) < half_ego + width / 2
            ttc_true = gap / closing_true if closing_true > 0.1 and lat_overlap else math.inf
            if out.state >= AEBState.WARNING and first_warn is None:
                first_warn = t
            if out.state >= AEBState.PARTIAL and first_brake is None:
                first_brake, ttc_first_brake = t, ttc_true
            max_state = max(max_state, int(out.state))
            if abs(tgt_y) < half_ego + width / 2 + 1.0:
                min_gap = min(min_gap, gap)
            if keep_trace:
                for k, v in (("t", t), ("gap", gap), ("ego_v", ego_v), ("ttc_true", ttc_true),
                             ("ttc_est", out.ttc), ("brake", out.brake),
                             ("state", int(out.state)), ("decel", decel)):
                    trace[k].append(v)

            # --- dynamics ---
            target_decel = cfg.aeb.max_decel * out.brake
            decel += float(np.clip(target_decel - decel, -decel_rate * dt, decel_rate * dt))
            max_decel = max(max_decel, decel)
            ego_v = max(0.0, ego_v - decel * dt)
            ego_x += ego_v * dt
            if sc.target_decel > 0 and t >= sc.target_brake_time:
                tgt_v = max(0.0, tgt_v - sc.target_decel * dt)
            tgt_x += tgt_v * dt
            tgt_y += sc.lateral_speed * dt
            t += dt

            # --- collision / termination ---
            gap = tgt_x - ego_x
            if gap <= 0.0 and gap > -length and abs(tgt_y) < half_ego + width / 2:
                collided = True
                v_rel_imp = max(ego_v - tgt_v, 0.0)
                v_ego_imp = ego_v
                break
            if gap < -length:  # drove past the target
                break
            if ego_v < 0.05:
                stopped_since = t if stopped_since is None else stopped_since
                if t - stopped_since > cfg.aeb.standstill_hold + 0.2:
                    break
            else:
                stopped_since = None
            if sc.lateral_speed and abs(tgt_y) > 8.0 and abs(tgt_y) > abs(sc.lateral0):
                break  # crossing target has left the road

        v_end = v_ego_imp if collided else ego_v
        return RunResult(
            scenario=sc.name, family=sc.family, seed=self.seed, expect_brake=sc.expect_brake,
            ego_speed0_kmh=sc.ego_speed * 3.6, collided=collided,
            impact_speed_rel_kmh=v_rel_imp * 3.6, ego_impact_speed_kmh=v_ego_imp * 3.6,
            speed_reduction_kmh=(sc.ego_speed - v_end) * 3.6,
            min_gap=min_gap if math.isfinite(min_gap) else float("nan"),
            first_warning_time=first_warn, first_brake_time=first_brake,
            ttc_at_first_brake=ttc_first_brake, max_state=max_state, max_decel=max_decel,
            outcome=classify(sc.expect_brake, collided, v_rel0, v_rel_imp, max_state),
            trace=trace if keep_trace else {},
        )
