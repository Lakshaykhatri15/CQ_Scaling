import pandas as pd
import numpy as np
from cqscale.simulation.simulator import Simulator
from cqscale.simulation.config import SimConfig
from cqscale.policies.cq_scale import CQScalePolicy
from cqscale.policies.cost_calibrated_reactive import CostCalibratedReactive


def test_second_resampling_conserves_requests():
    df = pd.DataFrame({"timestamp": pd.date_range("2020-01-01", periods=20, freq="s"), "requests": np.arange(20)})
    demand, ts = Simulator(SimConfig(step_s=10))._resample_trace(df)
    assert len(ts) == 2
    assert sum(demand) * 10 == df.requests.sum()
    assert (ts[1]-ts[0]).total_seconds() == 10


def test_aci_waits_for_completed_target_minute():
    p = CQScalePolicy(gamma=.01)
    t = pd.Timestamp("2020-01-01")
    f = {"quantiles": {k: 100 for k in ("q05","q10","q25","q50","q75","q90","q95")}, "target_timestamp": t+pd.Timedelta(minutes=1)}
    for i in range(12):
        p.decide({"timestamp": t+pd.Timedelta(seconds=10*i), "current_demand": 200}, f)
        assert p.aci._total_updates == 0
    p.decide({"timestamp": t+pd.Timedelta(minutes=2), "current_demand": 200}, None)
    assert p.aci._total_updates == 1
    assert p.aci.miss_rate == 1


def test_reactive_delay_steps():
    p = CostCalibratedReactive()
    for d in [100,200,300]:
        p.decide({"current_demand":d,"delay_steps":3},None)
    assert not p._growth_history
    p.decide({"current_demand":400,"delay_steps":3},None)
    assert p._growth_history == [4.0]
