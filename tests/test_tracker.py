import numpy as np

from aeb.config import load_config
from aeb.perception import Measurement
from aeb.tracker import Tracker


def meas(r, lat=0.0, sr=0.5, sl=0.1):
    return Measurement("car", 0.9, r, lat, "test", sr, sl)


def test_confirmation_needs_consecutive_hits():
    cfg = load_config().tracker
    tr = Tracker(cfg)
    assert tr.update([meas(30.0)], 0.05, ego_speed=10.0) == []
    assert tr.update([meas(29.5)], 0.05, ego_speed=10.0) == []
    assert len(tr.update([meas(29.0)], 0.05, ego_speed=10.0)) == 1


def test_single_frame_ghost_never_confirmed():
    tr = Tracker(load_config().tracker)
    tr.update([meas(15.0, 2.0)], 0.05, ego_speed=10.0)
    for _ in range(10):
        assert tr.update([], 0.05, ego_speed=10.0) == []
    assert tr.tracks == []


def test_closing_speed_converges():
    rng = np.random.default_rng(0)
    tr = Tracker(load_config().tracker)
    r, v = 50.0, 12.0  # stationary object, ego at 12 m/s
    for _ in range(40):
        r -= v * 0.05
        tracks = tr.update([meas(r + rng.normal(0, 0.5))], 0.05, ego_speed=v)
    assert abs(tracks[0].closing_speed - v) < 1.0


def test_braking_lead_acceleration_estimated():
    tr = Tracker(load_config().tracker)
    gap, v_ego, v_lead, a_lead = 20.0, 14.0, 14.0, -6.0
    for _ in range(30):
        v_lead = max(0.0, v_lead + a_lead * 0.05)
        gap += (v_lead - v_ego) * 0.05
        tracks = tr.update([meas(gap)], 0.05, ego_speed=v_ego)
    assert tracks[0].target_accel < -3.0
