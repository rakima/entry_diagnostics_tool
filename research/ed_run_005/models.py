"""Small fold-local estimators with structured solver evidence."""

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from research.ed_run_004.data import SETS
from research.ed_run_004.models import Transform

from .statistics import losses, splits


@dataclass
class Forecast:
    prep: object
    model: object
    baseline: object
    classes: int
    reason: str
    median: float | None

    def predict(self, x, kind):
        if kind == "model" and self.model is not None:
            z = self.prep.apply(x)
            return (
                self.model.predict_proba(z) if self.classes else self.model.predict(z)
            )
        ref = self.median if kind == "median" else self.baseline
        return np.repeat(np.array(ref)[None, ...], len(x["at"]), axis=0)


def take(x, mask, columns):
    return {n: x[n][mask] for n in ("at", *columns)}


def fit(x, y, mask, columns, lam, classes):
    usable = mask & np.isfinite(y)
    t = y[usable]
    if not len(t):
        return (
            Forecast(
                None,
                None,
                np.full(classes, 1 / classes) if classes else np.nan,
                classes,
                "no_observations",
                None,
            ),
            [],
            0,
        )
    missing = False
    if classes:
        count = np.bincount(t.astype(int), minlength=classes)
        baseline = (count + 1) / (len(t) + classes)
        missing = np.any(count == 0)
        if missing:
            return (
                Forecast(None, None, baseline, classes, "missing_classes", None),
                [],
                0,
            )
        estimator = LogisticRegression(
            C=1 / (len(t) * lam), solver="lbfgs", max_iter=1000, tol=1e-6
        )
    else:
        baseline = float(t.mean())
        estimator = Ridge(alpha=len(t) * lam, solver="cholesky")
    prep = Transform.fit(x, mask, columns)
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        estimator.fit(
            prep.apply(take(x, usable, columns)), t.astype(int) if classes else t
        )
    iterations = int(np.max(estimator.n_iter_)) if estimator.n_iter_ is not None else 0
    return (
        Forecast(
            prep,
            estimator,
            baseline,
            classes,
            "",
            None if classes else float(np.median(t)),
        ),
        [f"{w.category.__name__}: {w.message}" for w in captured],
        iterations,
    )


def score_models(x, y, year, h, columns, classes, variant, external=None):
    ss = splits(x["at"], year, h)
    fit_x, fit_y = (x, y) if external is None else external
    fit_ss = ss if external is None else splits(fit_x["at"], year, h)
    stats = []
    candidates = []
    for lam in (0.01, 0.001) if variant == "X1" else (0.01,):
        forecasts = []
        sse = n = 0
        for i, (m, v) in enumerate(ss[:2]):
            model, warnings0, iterations = fit(
                fit_x, fit_y, fit_ss[i][0], columns, lam, classes
            )
            p = model.predict(take(x, v, columns), "model")
            truth = y[v]
            good = np.isfinite(truth) & (
                np.isfinite(p).all(axis=1) if classes else np.isfinite(p)
            )
            n += int(good.sum())
            subtotal = losses(truth[good], p[good], "log" if classes else "rmse").sum()
            sse += subtotal
            forecasts.append(p)
            stats.append(
                {
                    "split": i + 1,
                    "lambda": lam,
                    "iterations": iterations,
                    "warning": " | ".join(warnings0),
                    "fallback": model.reason,
                    "observed": int(good.sum()),
                    "sum_loss": float(subtotal),
                }
            )
        candidates.append((sse / n if n else np.inf, lam, np.concatenate(forecasts)))
    best = candidates[0]
    for candidate in candidates[1:]:
        if candidate[0] < best[0] - 1e-12:
            best = candidate
    tr, te = ss[-1]
    final, warnings0, iterations = fit(
        fit_x, fit_y, fit_ss[-1][0], columns, best[1], classes
    )
    stats.append(
        {
            "split": "outer_refit",
            "lambda": best[1],
            "iterations": iterations,
            "warning": " | ".join(warnings0),
            "fallback": final.reason,
            "observed": int((fit_ss[-1][0] & np.isfinite(fit_y)).sum()),
            "sum_loss": None,
        }
    )
    rows = take(x, te, columns)
    return (
        final,
        final.predict(rows, "model"),
        final.predict(rows, "baseline"),
        best[2],
        te,
        tr,
        stats,
    )


VARIANT_COLUMNS = {**SETS, "Vol": ("F15", "F16")}
