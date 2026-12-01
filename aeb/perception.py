"""Camera perception: pretrained YOLO detection + monocular range estimation.

The detector is a thin wrapper around an Ultralytics YOLO model trained on COCO.
Range is estimated from a single camera image with two classic methods:

* ground-plane:   the bottom edge of the box touches the road. With known camera
                  height and pitch, the image row maps to a distance on a flat road.
* known-height:   d = f * H_real / h_pixels, using a typical height per class.

Each estimate comes with a standard deviation propagated from pixel noise, pitch
uncertainty and object-height spread. ``fused`` combines both by inverse-variance
weighting: ground-plane dominates up close, known-height at long range (where a
fraction of a degree of pitch moves the ground-plane estimate by metres). If the
box is cut off by the image border, the invalid method is dropped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .config import CameraConfig, PerceptionConfig


@dataclass
class Detection:
    """One 2D detection in pixel coordinates."""
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def u_center(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def height_px(self) -> float:
        return max(self.y2 - self.y1, 1e-6)


@dataclass
class Measurement:
    """A detection converted into vehicle-frame quantities (relative to the camera)."""
    label: str
    confidence: float
    range_m: float      # longitudinal distance camera -> object (m)
    lateral_m: float    # lateral offset, + = right of camera axis (m)
    method: str
    range_sigma: float = 1.0
    lateral_sigma: float = 0.3
    det: Optional[Detection] = None


class CameraModel:
    """Pinhole camera with horizontal FOV, mounted at a height with a pitch."""

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.cx = cfg.width / 2.0
        self.cy = cfg.height / 2.0
        # Square pixels: same focal length in x and y (this is how CARLA's camera is defined)
        self.f = cfg.width / (2.0 * math.tan(math.radians(cfg.fov_deg) / 2.0))
        self.pitch = math.radians(cfg.pitch_deg)  # positive = looking down

    # ---- forward projection (used by tests and the kinematic sim) -------------
    def project_box(self, range_m: float, lateral_m: float, obj_height: float,
                    obj_width: float) -> Detection:
        """Project an upright object standing on a flat road into the image (pitch ~ 0)."""
        h = self.cfg.mount_height
        v_bottom = self.cy + self.f * math.tan(math.atan2(h, range_m) - self.pitch)
        v_top = self.cy + self.f * math.tan(math.atan2(h - obj_height, range_m) - self.pitch)
        u_c = self.cx + self.f * lateral_m / range_m
        half_w = 0.5 * self.f * obj_width / range_m
        return Detection("obj", 1.0, u_c - half_w, v_top, u_c + half_w, v_bottom)

    # ---- inverse: pixels -> metres ------------------------------------------
    def range_ground_plane(self, det: Detection) -> Optional[float]:
        angle = self.pitch + math.atan2(det.y2 - self.cy, self.f)
        if angle <= math.radians(0.3):  # at/above horizon -> no ground intersection
            return None
        return self.cfg.mount_height / math.tan(angle)

    def range_known_height(self, det: Detection, real_height: float) -> float:
        return self.f * real_height / det.height_px

    def lateral(self, det: Detection, range_m: float) -> float:
        return (det.u_center - self.cx) * range_m / self.f


class RangeEstimator:
    def __init__(self, cam_cfg: CameraConfig, perc_cfg: PerceptionConfig):
        self.cam = CameraModel(cam_cfg)
        self.cfg = perc_cfg
        self.edge_px = 2.0

    def set_dynamic_pitch(self, pitch_deg: float) -> None:
        """Extra nose-down pitch on top of the static mounting pitch (degrees)."""
        self.cam.pitch = math.radians(self.cam.cfg.pitch_deg + pitch_deg)

    def _clipped_bottom(self, d: Detection) -> bool:
        return d.y2 >= self.cam.cfg.height - self.edge_px

    def _clipped_top(self, d: Detection) -> bool:
        return d.y1 <= self.edge_px

    def _sigma_ground_plane(self, r: float) -> float:
        c = self.cfg
        h = self.cam.cfg.mount_height
        ang_sigma = math.hypot(c.pixel_sigma / self.cam.f, math.radians(c.pitch_sigma_deg))
        return (h * h + r * r) / h * ang_sigma          # |dr/dtheta| * sigma_theta

    def _sigma_known_height(self, r: float, det: Detection) -> float:
        c = self.cfg
        rel_px = math.sqrt(2.0) * c.pixel_sigma / det.height_px
        return r * math.hypot(c.height_rel_sigma, rel_px)

    def estimate(self, det: Detection) -> Optional[Measurement]:
        if det.label not in self.cfg.classes:
            return None
        method = self.cfg.range_method
        r_gp = None if self._clipped_bottom(det) else self.cam.range_ground_plane(det)
        r_kh = None if self._clipped_top(det) else self.cam.range_known_height(
            det, self.cfg.classes[det.label])
        cand = []
        if r_gp is not None and method in ("ground_plane", "fused"):
            cand.append(("ground_plane", r_gp, self._sigma_ground_plane(r_gp)))
        if r_kh is not None and method in ("known_height", "fused"):
            cand.append(("known_height", r_kh, self._sigma_known_height(r_kh, det)))
        if not cand:
            return None
        if len(cand) == 1:
            used, rng, sig = cand[0]
        else:
            w = [1.0 / (c[2] ** 2) for c in cand]
            rng = sum(wi * c[1] for wi, c in zip(w, cand)) / sum(w)
            sig = 1.0 / math.sqrt(sum(w))
            used = "fused"

        if not (0.5 < rng < self.cfg.max_range):
            return None
        lat = self.cam.lateral(det, rng)
        lat_sig = math.hypot(rng * self.cfg.pixel_sigma / self.cam.f, abs(lat) * sig / rng)
        return Measurement(det.label, det.confidence, rng, lat, used, max(sig, 0.05),
                           max(lat_sig, 0.05), det)

    def estimate_all(self, dets: Sequence[Detection]) -> List[Measurement]:
        out = []
        for d in dets:
            m = self.estimate(d)
            if m is not None:
                out.append(m)
        return out


class YoloDetector:
    """Pretrained YOLO (Ultralytics) restricted to AEB-relevant COCO classes."""

    def __init__(self, cfg: PerceptionConfig):
        from ultralytics import YOLO  # imported lazily so the rest of the package runs without it

        self.cfg = cfg
        self.model = YOLO(cfg.model)
        names = self.model.names  # {id: name}
        self.class_ids = [i for i, n in names.items() if n in cfg.classes]

    def __call__(self, bgr_image: np.ndarray) -> List[Detection]:
        res = self.model.predict(
            bgr_image, conf=self.cfg.confidence, iou=self.cfg.iou,
            classes=self.class_ids, device=self.cfg.device, verbose=False,
        )[0]
        dets = []
        names = res.names
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            dets.append(Detection(names[int(box.cls)], float(box.conf), x1, y1, x2, y2))
        return dets
