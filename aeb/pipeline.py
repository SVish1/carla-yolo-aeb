"""Perception -> tracking -> decision, wired together for one camera."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .config import Config
from .controller import AEBController, AEBOutput
from .perception import Detection, Measurement, RangeEstimator
from .tracker import Track, Tracker


@dataclass
class FrameResult:
    detections: List[Detection]
    measurements: List[Measurement]
    tracks: List[Track]
    aeb: AEBOutput


class AEBPipeline:
    def __init__(self, cfg: Config, detector=None):
        """``detector`` is any callable image -> List[Detection]; defaults to YOLO."""
        self.cfg = cfg
        if detector is None:
            from .perception import YoloDetector
            detector = YoloDetector(cfg.perception)
        self.detector = detector
        self.ranger = RangeEstimator(cfg.camera, cfg.perception)
        self.tracker = Tracker(cfg.tracker)
        self.controller = AEBController(cfg.aeb, bumper_offset=cfg.camera.bumper_offset)
        self._last_speed = None

    def reset(self) -> None:
        self.tracker.reset()
        self.controller.reset()
        self._last_speed = None

    def step_detections(self, dets: Sequence[Detection], ego_speed: float,
                        dt: float) -> FrameResult:
        accel = 0.0 if self._last_speed is None else (ego_speed - self._last_speed) / dt
        self._last_speed = ego_speed
        # Braking pitches the car (and camera) nose-down; the flat-road range model
        # would then overestimate distance. Compensate with the measured deceleration.
        self.ranger.set_dynamic_pitch(self.cfg.perception.pitch_comp_deg_per_mps2 * max(-accel, 0.0))
        meas = self.ranger.estimate_all(dets)
        tracks = self.tracker.update(meas, dt, ego_speed=ego_speed, ego_accel=accel)
        out = self.controller.step(tracks, ego_speed, dt)
        return FrameResult(list(dets), meas, tracks, out)

    def step(self, bgr_image: np.ndarray, ego_speed: float, dt: float) -> FrameResult:
        return self.step_detections(self.detector(bgr_image), ego_speed, dt)


def draw_overlay(img: np.ndarray, res: FrameResult, ego_speed: Optional[float] = None) -> np.ndarray:
    """Draw boxes, ranges and AEB state onto a BGR image (in place) and return it."""
    import cv2

    colors = {0: (200, 200, 200), 1: (0, 215, 255), 2: (0, 140, 255), 3: (0, 0, 255)}
    for d in res.detections:
        cv2.rectangle(img, (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2)), (80, 220, 80), 2)
    for m in res.measurements:
        d = m.det
        if d is None:
            continue
        cv2.putText(img, f"{m.label} {m.range_m:.1f}m", (int(d.x1), max(int(d.y1) - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 220, 80), 1, cv2.LINE_AA)
    a = res.aeb
    banner = f"AEB: {a.state.name}"
    if a.target_label:
        ttc = f"{a.ttc:.2f} s" if a.ttc < 99 else "--"
        banner += f" | {a.target_label} gap {a.gap:.1f} m | TTC {ttc}"
    if ego_speed is not None:
        banner += f" | v {ego_speed * 3.6:.0f} km/h"
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), colors[int(a.state)], -1)
    cv2.putText(img, banner, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return img
