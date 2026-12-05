"""Workload-specific minute forecasts; train only on the training split."""
from pathlib import Path
import pandas as pd
from cqscale.forecasting.lgbm_model import LightGBMQuantile
from cqscale.forecasting.seasonal_naive import SeasonalNaive


def prepare_minute_workloads(series_dict, split_cfg, split, forecaster_name="lightgbm", interval_s=60):
    series, models = {}, {}
    for name in series_dict:
        path = Path("data/processed") / f"{name}.parquet"
        full = pd.read_parquet(path).sort_values("timestamp")
        full["timestamp"] = pd.to_datetime(full["timestamp"])
        if name.startswith("synth_"):
            total = full["requests"].sum()
            full = full.set_index("timestamp")[["requests"]].resample(f"{interval_s}s").sum().reset_index()
            if full["requests"].sum() != total:
                raise ValueError(f"Request volume changed: {name}")
        if not full["timestamp"].diff().dropna().eq(pd.Timedelta(seconds=interval_s)).all():
            raise ValueError(f"Non-minute traffic: {name}")
        train = split_cfg.slice(full, "train")
        evaluation = split_cfg.slice(full, split)
        if train.empty or evaluation.empty or train.timestamp.max() >= evaluation.timestamp.min():
            raise ValueError(f"Invalid chronological split: {name}")
        model = LightGBMQuantile(n_estimators=100, max_depth=5, interval_s=interval_s) if forecaster_name == "lightgbm" else SeasonalNaive()
        model.fit(train)
        model._validation_calibration = split_cfg.slice(full, "validation").tail(3*86400//interval_s).copy()
        if split == "test" and (model._validation_calibration.empty or model._validation_calibration.timestamp.max() >= evaluation.timestamp.min()):
            raise ValueError(f"Invalid validation calibration: {name}")
        model._data = full.loc[full.timestamp <= evaluation.timestamp.max()].copy()
        series[name], models[name] = evaluation, model
    return series, models
