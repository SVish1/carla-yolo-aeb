import math

import pytest

from aeb.config import load_config
from aeb.perception import CameraModel, RangeEstimator


@pytest.fixture
def cfg():
    return load_config()


@pytest.mark.parametrize("r", [5.0, 15.0, 30.0, 60.0])
@pytest.mark.parametrize("method", ["ground_plane", "known_height", "fused"])
def test_noise_free_round_trip(cfg, r, method):
    """Projecting a car into the image and back recovers its range and lateral offset."""
    cfg.perception.range_method = method
    cam = CameraModel(cfg.camera)
    det = cam.project_box(r, 1.2, 1.5, 1.8)
    det.label = "car"
    m = RangeEstimator(cfg.camera, cfg.perception).estimate(det)
    assert m is not None
    assert m.range_m == pytest.approx(r, rel=1e-3)
    assert m.lateral_m == pytest.approx(1.2, rel=1e-3)


def test_focal_length_from_fov(cfg):
    cam = CameraModel(cfg.camera)
    # 90 deg FOV on 1280 px -> f = 640 px
    assert cam.f == pytest.approx(640.0)


def test_unknown_class_ignored(cfg):
    cam = CameraModel(cfg.camera)
    det = cam.project_box(20.0, 0.0, 1.5, 1.8)
    det.label = "traffic light"
    assert RangeEstimator(cfg.camera, cfg.perception).estimate(det) is None


def test_clipped_bottom_falls_back_to_known_height(cfg):
    cam = CameraModel(cfg.camera)
    det = cam.project_box(2.0, 0.0, 1.5, 1.8)  # very close: bottom edge below the image
    det.label = "car"
    det.y2 = cfg.camera.height
    m = RangeEstimator(cfg.camera, cfg.perception).estimate(det)
    assert m is not None and m.method == "known_height"


def test_sigma_grows_with_range(cfg):
    est = RangeEstimator(cfg.camera, cfg.perception)
    cam = CameraModel(cfg.camera)
    sig = []
    for r in (10.0, 30.0, 60.0):
        d = cam.project_box(r, 0.0, 1.5, 1.8)
        d.label = "car"
        sig.append(est.estimate(d).range_sigma)
    assert sig[0] < sig[1] < sig[2]


def test_pitch_compensation_removes_bias(cfg):
    """Nose-down pitch makes the flat-road model overestimate range; compensation fixes it."""
    cfg.perception.range_method = "ground_plane"
    true_cam = CameraModel(cfg.camera)
    true_cam.pitch = math.radians(1.2)
    det = true_cam.project_box(20.0, 0.0, 1.5, 1.8)
    det.label = "car"
    est = RangeEstimator(cfg.camera, cfg.perception)
    biased = est.estimate(det).range_m
    est.set_dynamic_pitch(1.2)
    fixed = est.estimate(det).range_m
    assert biased > 22.0
    assert fixed == pytest.approx(20.0, rel=1e-3)
