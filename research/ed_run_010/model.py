"""ED006 fixed V0/V1 and 2023 candidate identity."""

import numpy as np
import pyarrow.parquet as pq

from research.ed_run_001.data import sha256
from research.ed_run_009.data import read
from research.ed_run_009.model import LEVELS, OLD, replay


def fixed_models(year=2023, expected_count=70669):
    models = {}
    for side in (0, 1):
        unit = replay(year, side)
        folder = OLD / "US100" / ("BUY", "SELL")[side] / str(year)
        path = folder / "probability.parquet"
        if sha256(path) != read(folder / "complete.json")["artifacts"][path.name]:
            raise ValueError("ED006 prediction input changed")
        for level in LEVELS:
            table = pq.read_table(
                path,
                filters=[
                    ("model", "=", "V0"),
                    ("minutes", "=", 60),
                    ("level", "=", level),
                ],
                columns=["decision_time", "candidate_id", "forecast", "observed"],
            )
            if not np.array_equal(
                table["decision_time"].to_numpy(), unit["at"]
            ) or not np.array_equal(table["candidate_id"].to_numpy(), unit["id"]):
                raise ValueError("V0/V1 candidate mismatch")
            values = table["forecast"].to_numpy()
            if len(values) != expected_count or not np.all(values == values[0]):
                raise ValueError("Fixed V0 changed")
            if level == 1:
                if not np.array_equal(
                    table["observed"].to_numpy(), unit["observed"], equal_nan=True
                ):
                    raise ValueError("V0/V1 legacy labels differ")
                unit["v0"] = float(values[0])
        models[side] = unit
    return models
