import math

import numpy as np

from aeb.config import load_config
from aeb.controller import AEBController, AEBState
from aeb.tracker import Track, _KF1D, _KFRange


def track(r, rate, lat=0.0, lat_rate=0.0, label="car", acc=0.0, var=0.01):
    return Track(1, label,
                 _KFRange(np.array([r, rate, acc]), np.diag([var, var, var])),
                 _KF1D(np.array([lat, lat_rate]), np.diag([var, var])), confirmed=True)


def ctrl():
    return AEBController(load_config().aeb, bumper_offset=0.0)


def test_no_target_no_brake():
    out = ctrl().step([], 15.0, 0.05)
    assert out.state == AEBState.OFF and out.brake == 0.0


def test_escalation_by_ttc():
    c = ctrl()
    # 10 m/s closing: TTC = gap / 10
    assert c.step([track(40.0, -10.0)], 10.0, 0.05).state == AEBState.OFF
    assert c.step([track(24.0, -10.0)], 10.0, 0.05).state == AEBState.WARNING
    assert c.step([track(14.0, -10.0)], 10.0, 0.05).state == AEBState.PARTIAL
    assert c.step([track(8.0, -10.0)], 10.0, 0.05).state == AEBState.FULL


def test_required_decel_triggers_full_brake_at_high_speed():
    # 25 m/s closing, 40 m gap: TTC 1.6 s, but a_req ~ 9.6 m/s^2 > 0.8 * 9
    out = ctrl().step([track(40.0, -25.0)], 25.0, 0.05)
    assert out.state == AEBState.FULL


def test_adjacent_lane_ignored():
    out = ctrl().step([track(10.0, -15.0, lat=3.5)], 15.0, 0.05)
    assert out.state == AEBState.OFF and math.isinf(out.ttc)


def test_crossing_pedestrian_predicted_in_path():
    # Pedestrian 3.5 m right, walking left at 1.5 m/s, 20 m ahead, ego at 10 m/s -> TTC 2 s
    out = ctrl().step([track(20.0, -10.0, lat=3.5, lat_rate=-1.5, label="person")], 10.0, 0.05)
    assert out.target_label == "person" and out.ttc < 2.1


def test_uncertain_track_cannot_trigger():
    out = ctrl().step([track(8.0, -10.0, var=25.0)], 10.0, 0.05)  # rate sigma 5 m/s
    assert out.state == AEBState.OFF


def test_brake_latched_until_relative_motion_stops():
    c = ctrl()
    c.step([track(8.0, -10.0)], 10.0, 0.05)
    # Ego slowed down a lot -> TTC is large again, but still closing: keep braking
    out = c.step([track(5.0, -2.0)], 2.0, 0.05)
    assert out.state >= AEBState.PARTIAL
    out = c.step([track(5.0, -0.1)], 0.3, 0.05)
    assert out.brake == 0.0


def test_braking_lead_enhanced_ttc():
    c = ctrl()
    const = c._ttc(20.0, 2.0)
    enhanced = c._ttc(20.0, 2.0, v_ego=14.0, lead_decel=6.0)
    assert enhanced < const
