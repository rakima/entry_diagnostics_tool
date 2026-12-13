"""Annual and stratified pooled diagnostics for fixed ED006 forecasts."""

import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from research.ed_run_001.data import sha256
from research.ed_run_007.evidence import identification
from research.ed_run_007.run import peak_memory, write_csv
from research.ed_run_009.data import read, write
from research.ed_run_011.__main__ import DATA, EXPECTED, month_bounds, months, utc_year

COLUMNS = (
    "decision_time",
    "side",
    "month",
    "v0",
    "p_old",
    "p",
    "D_hit",
    "max_gap_ms",
    "D_entry_flip_possible",
    "entry_ms",
    "atr",
    "F15",
    "F16",
    "outside",
)


def load(out):
    blocks = []
    for year in EXPECTED:
        for month in months(year):
            f = pq.read_table(
                out / str(year) / month / "labels.parquet", columns=list(COLUMNS)
            )
            blocks.append(
                {k: f[k].to_numpy(zero_copy_only=False) for k in COLUMNS}
                | {"year": np.full(len(f), year)}
            )
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def mean(x):
    return float(np.mean(x)) if len(x) else None


def stratified_ci(y, at, loss):
    rng = np.random.default_rng(104729)
    s = np.zeros(2000)
    n = np.zeros(2000)
    weeks = {}
    for year in np.unique(y):
        mask = y == year
        _, block = np.unique((at[mask] // 86400 + 3) // 7, return_inverse=True)
        cnt = np.bincount(block)
        weights = np.bincount(block, weights=loss[mask])
        weeks[str(year)] = len(cnt)
        if len(cnt) < 20:
            return weeks, None, None
        ix = rng.integers(len(cnt), size=(2000, len(cnt)))
        s += weights[ix].sum(axis=1)
        n += cnt[ix].sum(axis=1)
    return weeks, *map(float, np.quantile(s / n, [0.025, 0.975]))


def collect(data, edges, side, year_filter):
    years = data["year"]
    times = data["decision_time"]
    base = (data["side"] == side) & ((years == year_filter) if year_filter else True)
    y = data["D_hit"].astype(float)
    gap = data["max_gap_ms"].astype(float)
    p0 = data["v0"]
    old = data["p_old"]
    new = data["p"]
    cover = base & np.isfinite(p0) & np.isfinite(old) & np.isfinite(new)
    strict = base & (gap <= 60000) & np.isfinite(y)
    additional = base & ~strict & (y == 1)
    known = strict | additional
    bins = np.repeat(-1, len(base))
    cohorts = {
        "strict": strict,
        "additional": additional,
        "combined": known,
        "unknown": base & ~known,
    }
    thresholds = {}
    for year in EXPECTED:
        entry = edges[year][side]
        thresholds[year] = entry
        use = base & (years == year) & np.isfinite(new)
        bins[use] = np.where(
            new[use] <= entry["lo"], 0, np.where(new[use] >= entry["hi"], 2, 1)
        )
    scale = {
        "F15": np.digitize(data["F15"], [0.6, 1, 1.5]),
        "F16": np.digitize(data["F16"], [1, 2.5]),
        "ATR": np.digitize(data["atr"], [10, 20, 40]),
        "UTC_hour": times // 3600 % 24,
        "support": data["outside"].astype(int),
    }
    rows = []
    composition = []
    bounds = []
    summary = []
    calibration = []
    reference = []
    for cohort, mask in cohorts.items():
        for axis, values in {
            "all": np.zeros(len(base), dtype=int),
            "risk": bins,
            **scale,
        }.items():
            for level in np.unique(values[mask]):
                a = mask & (values == level)
                scored = a & cover
                composition.append(
                    {
                        "cohort": cohort,
                        "axis": axis,
                        "band": int(level),
                        "n": int(a.sum()),
                        "predictable": int(scored.sum()),
                        "v1_probability_below_v0": mean(new[scored] < p0[scored]),
                    }
                )
                for model, p in (("V1_old", old), ("V1_official", new)):
                    v = p[scored]
                    losses = (v - y[scored]) ** 2 if cohort != "unknown" else None
                    baseline = (
                        (p0[scored] - y[scored]) ** 2 if losses is not None else None
                    )
                    rows.append(
                        {
                            "cohort": cohort,
                            "axis": axis,
                            "band": int(level),
                            "model": model,
                            "n": int(a.sum()),
                            "share_of_all_confirmed": int(a.sum()) / known.sum()
                            if cohort != "unknown"
                            else None,
                            "n_scored": len(v),
                            "p10": float(np.quantile(v, 0.1)) if len(v) else None,
                            "median": float(np.median(v)) if len(v) else None,
                            "p90": float(np.quantile(v, 0.9)) if len(v) else None,
                            "v1_sum": float(losses.sum())
                            if losses is not None
                            else None,
                            "v0_sum": float(baseline.sum())
                            if baseline is not None
                            else None,
                            "difference_sum": float((losses - baseline).sum())
                            if losses is not None
                            else None,
                        }
                    )
    cohort_audit = []
    for cohort, mask in cohorts.items():
        for group, membership in (
            ("all", base),
            ("low", bins == 0),
            ("middle", bins == 1),
            ("high", bins == 2),
        ):
            selected = mask & membership
            scored = selected & cover
            for model, p in (("V0", p0), ("V1_old", old), ("V1_official", new)):
                q, prediction = y[scored], p[scored]
                observed = cohort != "unknown" and len(q) > 0
                ece = 0.0
                if observed:
                    for year in np.unique(years[scored]):
                        a = scored & (years == year)
                        bins_year = np.searchsorted(
                            thresholds[year]["edges"], p[a], side="right"
                        )
                        for k in np.unique(bins_year):
                            ece += abs(
                                float(
                                    (p[a][bins_year == k] - y[a][bins_year == k]).sum()
                                )
                            )
                cohort_audit.append(
                    {
                        "cohort": cohort,
                        "group": group,
                        "model": model,
                        "n": int(selected.sum()),
                        "common_predictions": int(scored.sum()),
                        "mean_probability": mean(prediction),
                        "observed_hit_rate": mean(q) if observed else None,
                        "brier": mean((prediction - q) ** 2) if observed else None,
                        "bias": mean(prediction - q) if observed else None,
                        "ece": ece / len(q) if observed else None,
                    }
                )
    shared = []
    # Stratify by year as well, so pooled support cannot arise solely
    # because a stratum contains low candidates in one year and high in another.
    strata = (
        (years - 2023) * 10000
        + scale["UTC_hour"] * 100
        + scale["F15"] * 10
        + scale["F16"]
    )
    cells = []
    for s in np.unique(strata[base]):
        a = base & (strata == s)
        lo, hi = a & (bins == 0), a & (bins == 2)
        nl, nh = int(lo.sum()), int(hi.sum())
        cells.append((nl, nh, int((lo & strict).sum()), int((hi & strict).sum())))
        shared.append(
            {
                "stratum": int(s),
                "low_n": nl,
                "high_n": nh,
                "low_observed": int((lo & strict).sum()),
                "high_observed": int((hi & strict).sum()),
                "common_support": bool(nl and nh),
            }
        )
    overlap = [c for c in cells if c[0] and c[1]]
    a_count, b_count = sum(c[0] for c in overlap), sum(c[1] for c in overlap)
    if overlap:
        mix = within = 0.0
        for a, b, o, p in overlap:
            wa, wb = a / a_count, b / b_count
            ra, rb = o / a, p / b
            mix += (wb - wa) * (ra + rb) / 2
            within += (wa + wb) * (rb - ra) / 2
        decomposition = [
            {
                "low_shared": a_count,
                "high_shared": b_count,
                "low_total": sum(c[0] for c in cells),
                "high_total": sum(c[1] for c in cells),
                "composition_difference": mix,
                "within_difference": within,
            }
        ]
    else:
        decomposition = [
            {
                "low_shared": 0,
                "high_shared": 0,
                "low_total": sum(c[0] for c in cells),
                "high_total": sum(c[1] for c in cells),
                "composition_difference": None,
                "within_difference": None,
            }
        ]
    for mode, mask in (
        ("15", base & (gap <= 15000) & np.isfinite(y)),
        ("60", strict),
        ("300", base & (gap <= 300000) & np.isfinite(y)),
        ("evidence", known),
        ("conservative", strict & (data["D_entry_flip_possible"].astype(float) != 1)),
    ):
        observable = np.where(mask, y, np.nan)
        for group, subset in (
            ("all", base),
            ("low", base & (bins == 0)),
            ("high", base & (bins == 2)),
        ):
            lo, hi = identification(observable[subset])
            bounds.append(
                {
                    "mode": mode,
                    "group": group,
                    "kind": "exceedance",
                    "n": int(subset.sum()),
                    "observed": int((mask & subset).sum()),
                    "lower": lo,
                    "upper": hi,
                }
            )
        lo, hi = identification(observable[base & (bins == 0)])
        hlo, hhi = identification(observable[base & (bins == 2)])
        bounds.append(
            {
                "mode": mode,
                "group": "high_minus_low",
                "kind": "exceedance",
                "n": int((base & np.isin(bins, [0, 2])).sum()),
                "observed": int((mask & np.isin(bins, [0, 2])).sum()),
                "lower": hlo - hi,
                "upper": hhi - lo,
            }
        )
        selection = mask & cover
        q = y[selection]
        v0_loss = (p0[selection] - q) ** 2
        for model, p in (("V0", p0), ("V1_old", old), ("V1_official", new)):
            pred = p[selection]
            uncertainty = identification(observable[cover], p[cover], p0[cover])
            loss = (pred - q) ** 2
            delta = loss - v0_loss
            weeks, lower, upper = stratified_ci(
                years[selection], times[selection], delta
            )
            abs_sum = ece_sum = 0.0
            for year in sorted(set(years[selection])):
                indices = selection & (years == year)
                pp, yy = p[indices], y[indices]
                bin_id = np.searchsorted(thresholds[year]["edges"], pp, side="right")
                abs_sum += abs(float((pp - yy).sum()))
                for k in np.unique(bin_id):
                    z = bin_id == k
                    ece_sum += abs(float((pp[z] - yy[z]).sum()))
                    calibration.append(
                        {
                            "mode": mode,
                            "model": model,
                            "fold_year": int(year),
                            "bin": int(k),
                            "n": int(z.sum()),
                            "mean_p": mean(pp[z]),
                            "hit_rate": mean(yy[z]),
                        }
                    )
            bias = mean(pred - q)
            ece = ece_sum / len(q) if len(q) else None
            ref = mean(q)
            months_improved = 0
            for mo in np.unique(data["month"][selection]):
                v = data["month"][selection] == mo
                months_improved += int(delta[v].sum() < 0)
            summary.append(
                {
                    "mode": mode,
                    "model": model,
                    "all": int(base.sum()),
                    "predictable": int(cover.sum()),
                    "predictable_unknown": int((cover & ~mask).sum()),
                    "prediction_unavailable": int((base & ~cover).sum()),
                    "observed": int(mask.sum()),
                    "n_scored": len(q),
                    "brier": mean(loss),
                    "baseline_brier": mean(v0_loss),
                    "loss_difference": mean(delta),
                    "relative_improvement": -delta.sum() / v0_loss.sum(),
                    "ci_low": lower,
                    "ci_high": upper,
                    "weeks": str(weeks),
                    "missing_lower": uncertainty[0],
                    "missing_upper": uncertainty[1],
                    "mean_prediction": mean(pred),
                    "observed_rate": ref,
                    "bias": bias,
                    "weighted_abs_year_bias": abs_sum / len(q),
                    "weighted_ece": ece,
                    "retrospective_brier": ref * (1 - ref),
                    "months_improved": months_improved,
                    "months_evaluated": len(np.unique(data["month"][selection])),
                }
            )
    for model in ("V1_old", "V1_official"):
        m = next(r for r in summary if (r["mode"], r["model"]) == ("60", model))
        v = next(
            r for r in summary if (r["mode"], r["model"]) == ("conservative", model)
        )
        risk = np.full(len(base), -1)
        pred = old if model == "V1_old" else new
        for year in EXPECTED:
            z = base & (years == year) & np.isfinite(pred)
            risk[z] = np.where(
                pred[z] <= thresholds[year]["lo"],
                0,
                np.where(pred[z] >= thresholds[year]["hi"], 2, 1),
            )
        high = mean(y[strict & (risk == 2)])
        low = mean(y[strict & (risk == 0)])
        sep = high - low if high is not None and low is not None else None
        reference.append(
            {
                "model": model,
                "relative_ge_half_percent": m["relative_improvement"] >= 0.005,
                "ci_upper_negative": m["ci_high"] < 0
                if m["ci_high"] is not None
                else None,
                "majority_months": 2 * m["months_improved"] > m["months_evaluated"],
                "risk_gap_ge_10pp": sep >= 0.1 if sep is not None else None,
                "calibration_within_5pp": m["weighted_abs_year_bias"] <= 0.05
                and m["weighted_ece"] <= 0.05,
                "missing_upper_negative": m["missing_upper"] < 0,
                "conservative_no_reversal": (m["loss_difference"] < 0)
                == (v["loss_difference"] < 0),
            }
        )
        for axis in ("all",):
            a, b, c = [
                next(
                    r
                    for r in rows
                    if (r["cohort"], r["axis"], r["model"]) == (name, axis, model)
                )
                for name in ("strict", "additional", "combined")
            ]
            for field in ("n_scored", "v0_sum", "v1_sum", "difference_sum"):
                if not np.isclose(
                    a[field] + b[field], c[field], rtol=1e-12, atol=1e-11
                ):
                    raise ValueError("Partial evidence loss-sum reconciliation failed")
    return {
        "cohort_contributions": rows,
        "cohort_calibration": cohort_audit,
        "observation_strata": shared,
        "observation_decomposition": decomposition,
        "cohort_composition": composition,
        "identification": bounds,
        "integrated_metrics": summary,
        "integrated_calibration": calibration,
        "continuation_criteria": reference,
    }


def report(out, verified, key, started):
    data = load(out)
    edges = {y: read(out / str(y) / "replay.json") for y in EXPECTED}
    tables = {}
    for y in (*EXPECTED, None):
        for side in (0, 1):
            for name, rows in collect(data, edges, side, y).items():
                tables.setdefault(name, []).extend(
                    {"year": y or "pooled", "side": side, **r} for r in rows
                )
    for name, rows in tables.items():
        if not (out / f"{name}.csv").exists():
            write_csv(out / f"{name}.csv", rows)
    from datetime import UTC, datetime, timedelta, timezone

    jst = timezone(timedelta(hours=9))
    ledger = []
    for date, url in (
        ("2024-02-20T03:00:00", "https://www.oanda.jp/info/1136"),
        ("2025-05-27T02:00:00", "https://www.oanda.jp/info/1286"),
        ("2024-11-29T03:00:00", "https://www.oanda.jp/info/1220"),
        ("2024-11-30T03:15:00", "https://www.oanda.jp/info/1220"),
        (
            "2025-01-21T03:00:00",
            "https://help.oanda.jp/oanda/info_and_news/show/56?site_domain=default",
        ),
    ):
        close = datetime.fromisoformat(date).replace(tzinfo=jst)
        e = int(close.timestamp())
        at = data["decision_time"][data["side"] == 0]
        ledger.append(
            {
                "symbol": "US100",
                "type": "shortened_close_only",
                "JST": close.isoformat(),
                "UTC": close.astimezone(UTC).isoformat(),
                "source": url,
                "expiry_touches_or_crosses_each_direction": int(
                    ((at < e) & (at + 3600 >= e)).sum()
                ),
                "restart": None,
                "applied_to_main": False,
            }
        )
    for stamp, source in (
        (
            "2024-03-10T07:00:00+00:00",
            "https://help.oanda.jp/oanda/faq/show/2190?site_domain=default",
        ),
        ("2024-11-03T06:00:00+00:00", "https://www.oanda.jp/info/1214"),
        (
            "2025-03-09T07:00:00+00:00",
            "https://help.oanda.jp/oanda/faq/show/2190?site_domain=default",
        ),
        ("2025-11-02T06:00:00+00:00", "https://www.oanda.jp/info/1332"),
    ):
        utc = datetime.fromisoformat(stamp)
        ledger.append(
            {
                "symbol": "US100",
                "type": "clock_transition_only",
                "JST": utc.astimezone(jst).isoformat(),
                "UTC": stamp,
                "source": source,
                "expiry_touches_or_crosses_each_direction": None,
                "restart": None,
                "applied_to_main": False,
            }
        )
    write_csv(out / "closure_evidence_2024_2025.csv", ledger)
    from shutil import copyfile

    copyfile(
        Path("research/results/ed-run-010/closure_evidence.csv"),
        out / "closure_evidence_2023.csv",
    )
    write(out / "input_manifest.json", {m: v["audit"] for m, v in verified.items()})
    boundary = []
    for a, b in zip(sorted(verified), sorted(verified)[1:]):
        x, z = verified[a]["audit"], verified[b]["audit"]
        gap = z["first_utc_ms"] - x["last_utc_ms"]
        if gap <= 0:
            raise ValueError("Cross-month quote overlap")
        boundary.append(
            {
                "left": a,
                "right": b,
                "boundary_ms": month_bounds(a)[1],
                "last_left": x["last_utc_ms"],
                "first_right": z["first_utc_ms"],
                "gap_ms": gap,
            }
        )
    write_csv(out / "month_boundaries.csv", boundary)
    end = month_bounds("2025-12")[1]
    nominal = data["decision_time"] * 1000 + 3600000
    sel = (data["year"] == 2025) & (data["side"] == 0)
    purge = []
    for side in (0, 1):
        with np.load(
            Path("research/results/ed-run-005/projection") / f"US100-{side}-P-2025.npz"
        ) as old:
            at = old["at"] * 1000
        cutoff = utc_year(2025)[1]
        purge.append(
            {
                "side": side,
                "year_candidates_before_maturity_purge": len(at),
                "fold_expiry_beyond_utc_year": int((at + 3600000 > cutoff).sum()),
                "fold_expiry_equal_utc_year": int((at + 3600000 == cutoff).sum()),
            }
        )
    write(
        out / "end_boundary.json",
        {
            "nominal_end_ms": end,
            "fold_purge": purge,
            "last_tick_ms": verified["2025-12"]["audit"]["last_utc_ms"],
            "expiry_equal": int((sel & (nominal == end)).sum()),
            "expiry_after": int((sel & (nominal > end)).sum()),
            "expiry_after_last_record": int(
                (sel & (nominal > verified["2025-12"]["audit"]["last_utc_ms"])).sum()
            ),
            "candidate_scope": "ED006 saved validation after original UTC Fold purge",
        },
    )
    write(
        out / "manifest.json",
        {
            "run": key,
            "report_sha256": sha256(Path(__file__)),
            "candidates": len(data["year"]),
            "sealed_2026": True,
            "price_output_bytes": sum(
                p.stat().st_size for p in DATA.rglob("*.parquet")
            ),
            "seconds": time.perf_counter() - started,
            "peak_working_set_bytes": peak_memory(),
            "partitions": {
                p.relative_to(out).as_posix(): sha256(p)
                for p in out.rglob("complete.json")
            },
            "outputs": {
                p.relative_to(out).as_posix(): sha256(p)
                for p in out.rglob("*")
                if p.is_file() and p.suffix in (".csv", ".json")
            },
        },
    )
