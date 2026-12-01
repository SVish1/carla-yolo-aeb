"""Load the YAML configuration into plain dataclasses."""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Dict

import yaml

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "aeb.yaml"


@dataclass
class CameraConfig:
    width: int = 1280
    height: int = 720
    fov_deg: float = 90.0
    mount_x: float = 1.6
    mount_height: float = 1.4
    pitch_deg: float = 0.0
    bumper_offset: float = 0.8


@dataclass
class PerceptionConfig:
    model: str = "yolov8n.pt"
    confidence: float = 0.35
    iou: float = 0.5
    device: str = "cpu"
    classes: Dict[str, float] = field(default_factory=lambda: {
        "person": 1.70, "bicycle": 1.60, "car": 1.50,
        "motorcycle": 1.50, "bus": 3.20, "truck": 3.00,
    })
    range_method: str = "fused"
    pixel_sigma: float = 1.5
    height_rel_sigma: float = 0.08
    pitch_sigma_deg: float = 0.3
    pitch_comp_deg_per_mps2: float = 0.13
    max_range: float = 80.0


@dataclass
class TrackerConfig:
    accel_sigma: float = 0.5
    jerk_sigma: float = 6.0
    lateral_accel_sigma: float = 1.5
    gate_sigma: float = 4.0
    max_missed: int = 5
    min_hits: int = 3


@dataclass
class AEBConfig:
    ego_half_width: float = 0.95
    path_margin: float = 0.40
    ttc_warning: float = 2.6
    ttc_partial: float = 1.6
    ttc_full: float = 0.9
    partial_brake: float = 0.4
    full_brake: float = 1.0
    min_speed: float = 2.0
    release_closing_speed: float = 0.5
    standstill_hold: float = 1.0
    max_decel: float = 9.0
    decel_full_ratio: float = 0.8
    standstill_gap: float = 1.0
    system_delay: float = 0.25
    max_rate_sigma: float = 2.5
    max_rate_sigma_rel: float = 0.15
    min_crossing_speed: float = 0.4
    min_lead_decel: float = 1.0


@dataclass
class SimConfig:
    dt: float = 0.05
    latency_frames: int = 2
    brake_rise_time: float = 0.25
    bbox_noise_px: float = 1.5
    height_spread: float = 0.08
    pitch_per_decel_deg: float = 0.15
    detection_prob: float = 0.92
    false_positive_rate: float = 0.02
    max_time: float = 12.0


@dataclass
class Config:
    camera: CameraConfig = field(default_factory=CameraConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    aeb: AEBConfig = field(default_factory=AEBConfig)
    sim: SimConfig = field(default_factory=SimConfig)


def _fill(cls, data: dict):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config(
        camera=_fill(CameraConfig, raw.get("camera", {})),
        perception=_fill(PerceptionConfig, raw.get("perception", {})),
        tracker=_fill(TrackerConfig, raw.get("tracker", {})),
        aeb=_fill(AEBConfig, raw.get("aeb", {})),
        sim=_fill(SimConfig, raw.get("sim", {})),
    )
