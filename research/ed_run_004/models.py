"""Preregistered estimators and fold-local preprocessing."""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNet, Ridge

from research.ed_run_001.analysis import year_start
from research.ed_run_001.data import OOS

from .data import SETS, STRINGS

SEED = 104729
STRATEGIES = ("B3", "B3-no-position", "K2", "R2")
RANKS = ("F02", "F19", "F08", "F22_3m", "F16")
FIXED = ("ridge", 0.01)
GRIDS = {
    **{
        f"Ridge_{s}": (s, [("ridge", a) for a in (0.1, 0.01, 0.0001)])
        for s in ("X1", "X2", "X3", "X4")
    },
    **{
        f"Elastic_{s}": (
            s,
            [("elastic", a, l) for a in (0.001, 0.0001) for l in (0.2, 0.8)],
        )
        for s in ("X1", "X3")
    },
    **{f"HGB_{s}": (s, [("hgb", n) for n in (7, 15)]) for s in ("X1", "X3")},
}
PRIMARY = (*GRIDS, "M1", "M2", "M3")
FIXED_SPECS = {
    f"Fixed_{s}": (s, FIXED)
    for s in ("X1", "X2", "X3", "X4", "score", "points", "X1_points", "X1_score")
}
FIXED_SPECS.update(
    Constant=("X1", ("constant",)),
    M0=("score", ("m0",)),
    M1=("X1", ("m1",)),
    M2=("X3", FIXED),
    M3=("X3", ("strategy",)),
    M0_raw=("score", ("raw",)),
)


def period(at, start, end, horizon=60):
    if end > OOS or np.any(at >= OOS):
        raise ValueError("2026 final OOS is sealed")
    return (at >= start) & (at < end) & (at + horizon * 60 <= end)


def folds(at, year):
    start, mid, split, end = [
        year_start(y) for y in (year - 2, year - 1, year, year + 1)
    ]
    from datetime import UTC, datetime

    july = int(datetime(year - 1, 7, 1, tzinfo=UTC).timestamp())
    return [
        (period(at, start, mid), period(at, mid, july)),
        (period(at, start, july), period(at, july, split)),
        (period(at, start, split), period(at, split, end)),
    ]


def ridge_alpha(n, strength):
    return n * strength


def gate(x):
    return (x["feasible"] == 1) & np.any(
        [x[n] == 1 for n in ("B3-no-position", "K2", "R2")], axis=0
    )


def choose(errors):
    best = 0
    for i in range(1, len(errors)):
        if errors[i] < errors[best] - 1e-12:
            best = i
    return best


def top(pred, threshold):
    return np.isfinite(pred) & (pred >= threshold)


@dataclass
class Transform:
    columns: tuple
    specs: list
    names: list

    @classmethod
    def fit(cls, x, subset, columns):
        allowed = set().union(*SETS.values())
        if set(columns) - allowed:
            raise ValueError("Unregistered or prohibited feature")
        specs, names = [], []
        for name in columns:
            values = x[name][subset]
            if name in STRINGS:
                cats = np.unique(values)
                specs.append(("category", cats))
                names.extend(f"{name}={v}" for v in cats)
                names.append(f"{name}=__unseen__")
            else:
                finite = np.isfinite(values)
                if name in (
                    "B1",
                    "B2",
                    "B3",
                    "B3-no-position",
                    "K1",
                    "K2",
                    "K3",
                    "R1",
                    "R2",
                    "R3",
                    "B4",
                    "K4",
                    "R4",
                    "feasible",
                    "K2-no-market",
                ):
                    finite &= values >= 0
                clean = values[finite]
                med = float(np.median(clean)) if len(clean) else 0.0
                filled = np.where(finite, values, med)
                specs.append(
                    (
                        "numeric",
                        med,
                        float(filled.mean()),
                        float(filled.std()) or 1.0,
                        name,
                    )
                )
                names.extend((name, name + "__missing"))
        return cls(columns, specs, names)

    def apply(self, x):
        output = []
        for name, spec in zip(self.columns, self.specs, strict=True):
            a = x[name]
            if spec[0] == "category":
                known = np.isin(a, spec[1])
                output.extend(a == cat for cat in spec[1])
                output.append(~known)
            else:
                _, med, mean, scale, _ = spec
                ok = np.isfinite(a)
                if name in (
                    "B1",
                    "B2",
                    "B3",
                    "B3-no-position",
                    "K1",
                    "K2",
                    "K3",
                    "R1",
                    "R2",
                    "R3",
                    "B4",
                    "K4",
                    "R4",
                    "feasible",
                    "K2-no-market",
                ):
                    ok &= a >= 0
                output.extend(((np.where(ok, a, med) - mean) / scale, ~ok))
        return np.column_stack(output).astype(np.float32)


def subset(x, mask):
    return {n: v[mask] for n, v in x.items()}


@dataclass
class Fit:
    kind: str
    average: float
    model: object = None
    transform: Transform | None = None
    extra: object = None

    def predict(self, x):
        if self.kind == "constant":
            return np.full(len(x["at"]), self.average)
        if self.kind in ("m0", "raw", "m1"):
            raw = score_values(x, self.kind, self.extra)
            if self.kind == "raw":
                return raw
            intercept, slope = self.model
            return np.where(np.isfinite(raw), intercept + slope * raw, self.average)
        z = self.transform.apply(x)
        raw = self.model.predict(z)
        if self.kind == "strategy":
            predictions = np.zeros(len(raw))
            count = np.zeros(len(raw), dtype=int)
            for n, est in self.extra.items():
                if est is not None:
                    selected = x[n] == 1
                    if selected.any():
                        predictions[selected] += est.predict(z[selected])
                    count[selected] += 1
            return np.divide(predictions, count, out=raw, where=count > 0)
        return raw


def score_values(x, kind, ref=None):
    if kind != "m1":
        return x["score"]
    ranks = []
    for n, observed in zip(RANKS, ref, strict=True):
        v = x[n]
        if n == "F19":
            v = -np.abs(v)
        elif n == "F16":
            v = -v
        rank = (
            np.searchsorted(observed, v, "left") + np.searchsorted(observed, v, "right")
        ) / max(1, 2 * len(observed))
        ranks.append(np.where(np.isfinite(v) & (len(observed) > 0), rank, 0.5))
    return np.mean(ranks, axis=0)


def fit(x, y, train, columns, params):
    good = train & np.isfinite(y)
    if not good.any():
        raise ValueError("No observed training labels")
    average = float(y[good].mean())
    kind = params[0]
    if kind == "constant":
        return Fit(kind, average)
    if kind in ("m0", "raw", "m1"):
        ref = None
        if kind == "m1":
            ref = []
            for n in RANKS:
                v = x[n][train]
                v = v[np.isfinite(v)]
                ref.append(
                    np.sort(-np.abs(v) if n == "F19" else -v if n == "F16" else v)
                )
        raw = score_values(x, kind, ref)
        known = good & np.isfinite(raw)
        if known.any() and raw[known].std() > 0:
            v, r = raw[known], y[known]
            slope = max(0.0, float(np.mean((v - v.mean()) * (r - r.mean())) / v.var()))
            model = float(r.mean() - slope * v.mean()), slope
        else:
            model = average, 0.0
        return Fit(kind, average, model, extra=ref)
    transform = Transform.fit(x, train, columns)
    z = transform.apply(subset(x, good))
    r = y[good]
    if kind == "hgb":
        model = HistGradientBoostingRegressor(
            max_leaf_nodes=params[1],
            max_iter=150,
            learning_rate=0.05,
            min_samples_leaf=200,
            early_stopping=False,
            random_state=SEED,
        )
    elif kind == "elastic":
        model = ElasticNet(alpha=params[1], l1_ratio=params[2], max_iter=3000, tol=1e-4)
    else:
        model = Ridge(
            alpha=ridge_alpha(len(r), params[1] if kind == "ridge" else 0.01),
            solver="cholesky",
        )
    model.fit(z, r)
    extra = None
    if kind == "strategy":
        extra = {}
        for n in STRATEGIES:
            mask = x[n][good] == 1
            weeks = len(np.unique((x["at"][good][mask] + 3 * 86400) // 604800))
            extra[n] = (
                Ridge(alpha=ridge_alpha(mask.sum(), 0.01), solver="cholesky").fit(
                    z[mask], r[mask]
                )
                if mask.sum() >= 500 and weeks >= 20
                else None
            )
    return Fit(kind, average, model, transform, extra)
