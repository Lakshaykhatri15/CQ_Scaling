"""
Read configs/splits.yaml and expose train, validation and test slices.

The split config defines time ranges in minutes from the start of the
14-day trace. This module converts them to timestamp ranges and provides
helpers to slice a per-app DataFrame.

Usage:
    from cqscale.data.splits import SplitConfig
    cfg = SplitConfig.load()
    train_df = cfg.slice(app_df, "train")
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

DEFAULT_CONFIG_PATH = Path("configs/splits.yaml")

EPOCH = datetime(2019, 7, 15, 0, 0, 0, tzinfo=timezone.utc)


@dataclass
class SplitRange:
    start_minute: int
    end_minute: int

    @property
    def start_ts(self) -> datetime:
        return EPOCH + timedelta(minutes=self.start_minute)

    @property
    def end_ts(self) -> datetime:
        return EPOCH + timedelta(minutes=self.end_minute)

    @property
    def duration_minutes(self) -> int:
        return self.end_minute - self.start_minute


@dataclass
class SplitConfig:
    train: SplitRange
    validation: SplitRange
    test: SplitRange
    confirmation_apps: list[str]

    @classmethod
    def load(cls, path: Path | str = DEFAULT_CONFIG_PATH) -> SplitConfig:
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls(
            train=SplitRange(**raw["train"]),
            validation=SplitRange(**raw["validation"]),
            test=SplitRange(**raw["test"]),
            confirmation_apps=raw.get("confirmation_apps", []),
        )

    def slice(self, df: pd.DataFrame, split: str) -> pd.DataFrame:
        """
        Slice a DataFrame by timestamp for the given split.

        Parameters
        ----------
        df : pd.DataFrame
            Must have a 'timestamp' column (datetime64[s]).
        split : str
            One of 'train', 'validation', 'test'.

        Returns
        -------
        pd.DataFrame
            Rows whose timestamp falls within the split range.
        """
        r = getattr(self, split)
        start = pd.Timestamp(r.start_ts).tz_localize(None)
        end = pd.Timestamp(r.end_ts).tz_localize(None)
        mask = (df["timestamp"] >= start) & (df["timestamp"] < end)
        return df[mask].reset_index(drop=True)

    def ranges_disjoint(self) -> bool:
        """Check that train, validation and test do not overlap."""
        return (
            self.train.end_minute <= self.validation.start_minute
            and self.validation.end_minute <= self.test.start_minute
        )
