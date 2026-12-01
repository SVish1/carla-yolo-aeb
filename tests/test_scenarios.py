"""System-level regression: closed-loop runs of the kinematic sim."""
import pytest

from aeb.config import load_config
from aeb.scenarios import by_name, default_suite
from aeb.sim import KinematicSim, classify


def test_suite_names_unique():
    names = [s.name for s in default_suite()]
    assert len(names) == len(set(names))


def test_classify():
    assert classify(True, False, 10, 0, 3) == "AVOIDED"
    assert classify(True, True, 10, 4, 3) == "MITIGATED"
    assert classify(True, True, 10, 8, 3) == "FAIL"
    assert classify(False, False, 0, 0, 1) == "PASS"
    assert classify(False, False, 0, 0, 2) == "FALSE_ACTIVATION"


@pytest.mark.parametrize("name", ["CCRs_30", "CCRs_50", "CCRm_60", "CCRb_6ms2_12m",
                                  "CPNA_40", "CPFA_30"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_collision_avoided(name, seed):
    r = KinematicSim(load_config(), seed).run(by_name(name))
    assert r.outcome == "AVOIDED", r


@pytest.mark.parametrize("name", ["FP_adjacent_car_50", "FP_adjacent_car_80",
                                  "FP_parallel_ped_30", "FP_parallel_ped_50"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_false_activation(name, seed):
    r = KinematicSim(load_config(), seed).run(by_name(name))
    assert r.outcome == "PASS", r


def test_without_aeb_it_would_crash():
    """Sanity check of the scenario geometry: disable braking -> collision."""
    cfg = load_config()
    cfg.aeb.partial_brake = 0.0
    cfg.aeb.full_brake = 0.0
    r = KinematicSim(cfg, 0).run(by_name("CCRs_50"))
    assert r.collided and r.impact_speed_rel_kmh == pytest.approx(50.0, abs=0.5)
