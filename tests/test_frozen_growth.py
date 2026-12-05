from cqscale.policies.cost_calibrated_reactive import CostCalibratedReactive


def test_frozen_growth_survives_reset_and_test_observations():
    p = CostCalibratedReactive(tau_star=.5)
    p.calibrate([100, 200, 400], 1)
    p.reset()
    for d in [100, 1000, 100]:
        assert p.decide({"current_demand": d, "mu": 100}, None) == d // 50
    assert not p._growth_history


def test_zero_delay_growth():
    p = CostCalibratedReactive()
    p.calibrate([100, 200], 0)
    assert p.decide({"current_demand": 200}, None) == 2
