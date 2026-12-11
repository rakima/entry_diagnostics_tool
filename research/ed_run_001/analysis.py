import calendar
import hashlib
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import combinations, pairwise

import numpy as np

from .data import OOS
from .features import FEATURE_IDS
from .labels import KEYS

SCORE_BANDS = (0, 40, 50, 55, 65, 75, 100)
PRIMARY = ("C2", 60, 2)
FEATURES = (*FEATURE_IDS, "F22_1m", "F22_3m", "F21_high", "F21_low", "f12_before_cost")
WEEK = 7 * 86400


def year_start(year):
    return calendar.timegm((year, 1, 1, 0, 0, 0))


@dataclass(frozen=True)
class Fold:
    name: str
    start: int
    split: int
    end: int

    def role(self, at, label_end):
        if not self.start <= at < self.end or label_end > OOS:
            return None
        if at < self.split:
            return "train" if label_end <= self.split else "purged"
        return "validation" if label_end <= self.end else "purged"


FOLDS = tuple(
    Fold(
        f"FOLD{year - 2022}",
        year_start(year - 2),
        year_start(year),
        year_start(year + 1),
    )
    for year in range(2023, 2026)
)


def score_bucket(value):
    if value is None:
        return "missing"
    for low, high in pairwise(SCORE_BANDS):
        if low <= value < high or high == 100 == value:
            return f"{low}-{high}"
    raise ValueError("Partial score out of range")


def bucket(value, edges):
    if value is None or not math.isfinite(value):
        return "missing"
    if not edges:
        return "unbinned"
    return f"Q{int(np.searchsorted(edges, value, side='right')) + 1}"


def rank(values):
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if len(unique) < 2:
        return np.zeros(len(values))
    ends = np.cumsum(counts)
    return (ends - (counts - 1) / 2)[inverse]


def correlation(left, right):
    mask = np.isfinite(left) & np.isfinite(right)
    a, b = left[mask], right[mask]
    count = len(a)
    if count < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return count, None, None
    return (
        count,
        float(np.corrcoef(a, b)[0, 1]),
        float(np.corrcoef(rank(a), rank(b))[0, 1]),
    )


def interval(weeks, draws, seed, minimum):
    if len(weeks) < minimum:
        return (None,) * 4
    blocks = np.array([weeks[key] for key in sorted(weeks)], dtype=float)
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(draws):
        count, total, wins = blocks[rng.integers(0, len(blocks), len(blocks))].sum(
            axis=0
        )
        scores.append((total / count, wins / count))
    low, high = np.quantile(scores, [0.025, 0.975], axis=0)
    return float(low[0]), float(high[0]), float(low[1]), float(high[1])


@dataclass
class Metrics:
    candidates: int = 0
    valid: int = 0
    realized: int = 0
    wins: int = 0
    losses: int = 0
    positive: float = 0
    negative: float = 0
    alternative_r: float = 0
    tp: int = 0
    sl: int = 0
    timeout: int = 0
    ties: int = 0
    gap: int = 0
    forward_count: int = 0
    ret: float = 0
    mfe: float = 0
    mae: float = 0
    weeks: dict = field(default_factory=lambda: defaultdict(lambda: [0, 0.0, 0]))
    days: set = field(default_factory=set)
    median_samples: list = field(default_factory=list)

    def add(self, trade, forward=None, *, median=False):
        self.candidates += 1
        self.valid += bool(trade["label_valid"])
        r = trade.get("realized_r")
        if r is not None:
            self.realized += 1
            self.wins += r > 0
            self.losses += r < 0
            self.positive += max(r, 0)
            self.negative += min(r, 0)
            self.alternative_r += trade["tp_first_realized_r"]
            self.tp += trade["exit_reason"] == "tp"
            self.sl += trade["exit_reason"] == "sl"
            self.timeout += trade["exit_reason"] == "timeout"
            self.ties += bool(trade["both_hit"])
            self.gap += bool(trade["gap_exit"])
            date = trade["decision_time"] // 86400
            self.days.add(date)
            week = self.weeks[(trade["decision_time"] + 3 * 86400) // WEEK]
            week[0] += 1
            week[1] += r
            week[2] += r > 0
            if median:
                self.median_samples.append(r)
        if forward is not None and forward["label_valid"]:
            self.forward_count += 1
            self.ret += forward["directional_return"]
            self.mfe += forward["mfe"]
            self.mae += forward["mae"]

    def summary(self, draws, seed, minimum):
        r_low, r_high, w_low, w_high = interval(self.weeks, draws, seed, minimum)
        n, f = self.realized, self.forward_count
        return {
            "candidates": self.candidates,
            "valid": self.valid,
            "days": len(self.days),
            "weeks": len(self.weeks),
            "insufficient_blocks": len(self.weeks) < minimum,
            "bootstrap_block_days": 7,
            "bootstrap_draws": draws,
            "bootstrap_seed": seed,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": self.wins / n if n else None,
            "mean_win_r": self.positive / self.wins if self.wins else None,
            "mean_loss_r": self.negative / self.losses if self.losses else None,
            "mean_r": (self.positive + self.negative) / n if n else None,
            "median_r": float(np.median(self.median_samples))
            if self.median_samples
            else None,
            "pf": -self.positive / self.negative if self.negative else None,
            "mean_r_tp_first": self.alternative_r / n if n else None,
            "tp_rate": self.tp / n if n else None,
            "sl_rate": self.sl / n if n else None,
            "timeout_rate": self.timeout / n if n else None,
            "both_hit": self.ties,
            "both_hit_rate": self.ties / n if n else None,
            "gap_exits": self.gap,
            "mean_return": self.ret / f if f else None,
            "mean_mfe": self.mfe / f if f else None,
            "mean_mae": self.mae / f if f else None,
            "forward_count": f,
            "mean_r_ci_low": r_low,
            "mean_r_ci_high": r_high,
            "win_rate_ci_low": w_low,
            "win_rate_ci_high": w_high,
        }


def analyze(pairs, training_features, config):
    tables = defaultdict(lambda: defaultdict(Metrics))
    audits = defaultdict(int)
    last_exit = {}
    population_hashes = defaultdict(hashlib.sha256)
    score_pairs = defaultdict(list)
    vectors = defaultdict(list)
    edges = {}
    for row in training_features:
        if row["scenario"] != PRIMARY[0] or row.get("exclusion"):
            continue
        at = row["decision_time"]
        for fold in FOLDS:
            if fold.role(at, at + 60 * 60) == "train":
                key = (fold.name, row["symbol"], row["direction"], row["population"])
                vectors[key].append([row.get(name) for name in FEATURES])
    for key, rows in vectors.items():
        matrix = np.asarray(rows, dtype=float)
        for index, name in enumerate(FEATURES):
            finite = matrix[:, index][np.isfinite(matrix[:, index])]
            edges[(*key, name)] = (
                tuple(np.unique(np.quantile(finite, [0.2, 0.4, 0.6, 0.8])))
                if len(finite) >= 5
                else ()
            )
    vectors.clear()

    def add(table, key, trade, forward=None, median=False):
        tables[table][tuple(key.items())].add(trade, forward, median=median)

    for feature, labels in pairs:
        at = feature["decision_time"]
        symbol = feature["symbol"]
        direction = feature["direction"]
        population = feature["population"]
        scenario = feature["scenario"]
        raw = feature.get("m0_partial_score_normalized")
        monthly = datetime.fromtimestamp(at, UTC).strftime("%Y-%m")
        forward = {row["horizon"]: row for row in labels if row["method"] == "forward"}
        structures = {
            row["horizon"]: row for row in labels if row["method"] == "structure"
        }
        for label in labels:
            for fold in FOLDS:
                role = fold.role(at, label["label_end"])
                if role is None:
                    continue
                group = {
                    "symbol": symbol,
                    "direction": direction,
                    "population": population,
                    "scenario": scenario,
                    "fold": fold.name,
                    "role": role,
                }
                reason = (
                    "purged"
                    if role == "purged"
                    else (label.get("invalid_reason") or "valid")
                )
                audits[
                    (*group.values(), label["method"], label["horizon"], reason)
                ] += 1
                if role != "validation":
                    continue
                horizon = label["horizon"]
                method = label["method"]
                target = label.get("target_atr")
                if method == "forward":
                    add("forward_summary", {**group, "horizon": horizon}, label, label)
                    continue
                result_group = {
                    **group,
                    "method": method,
                    "horizon": horizon,
                    "target_atr": target,
                }
                if method == "fixed_atr":
                    control = structures[horizon]
                    matched = label["label_valid"] and control["label_valid"]
                    for item in (label, control):
                        key = {
                            **group,
                            "horizon": horizon,
                            "fixed_target_atr": target,
                            "method": item["method"],
                        }
                        add(
                            "structure_comparison_summary",
                            {**key, "cohort": "all"},
                            item,
                        )
                        if matched:
                            add(
                                "structure_comparison_summary",
                                {**key, "cohort": "common"},
                                item,
                            )
                add("cost_sensitivity_summary", result_group, label)
                primary = (
                    scenario,
                    horizon,
                    target,
                ) == PRIMARY and method == "fixed_atr"
                primary_structure = (scenario, horizon, method) == (
                    PRIMARY[0],
                    PRIMARY[1],
                    "structure",
                )
                if primary_structure:
                    add(
                        "feature_conditional_summary",
                        {
                            **group,
                            "hypothesis": "H07",
                            "stratum": "structure",
                            "bucket": "missing"
                            if feature.get("F13") is None
                            else "strong"
                            if feature["F13"] >= 0.65
                            else "weak",
                        },
                        label,
                    )
                if not primary:
                    continue
                add(
                    "m0_score_summary",
                    {**group, "score_available": raw is not None},
                    label,
                )
                add(
                    "score_bucket_summary",
                    {**group, "bucket": score_bucket(raw)},
                    label,
                    median=True,
                )
                add(
                    "symbol_side_summary",
                    {k: v for k, v in group.items() if k != "fold"},
                    label,
                )
                add("monthly_summary", {**group, "month": monthly}, label)
                add("fold_summary", group, label)
                key = (fold.name, symbol, direction, population)
                vectors[key].append([feature.get(name) for name in FEATURES])
                if raw is not None and label["label_valid"]:
                    population_hashes[key].update(
                        (feature["candidate_id"] + "\n").encode()
                    )
                    score_pairs[key].append((raw, label["realized_r"]))
                for name in FEATURES:
                    value = feature.get(name)
                    cutoffs = edges.get((*key, name), ())
                    add(
                        "feature_bucket_summary",
                        {**group, "feature": name, "bucket": bucket(value, cutoffs)},
                        label,
                        forward[horizon],
                        median=True,
                    )
                strength = bucket(feature.get("F02"), edges.get((*key, "F02"), ()))
                trend = feature.get("F01")
                for name in ("F06", "F07", "F19", "F20"):
                    add(
                        "feature_conditional_summary",
                        {
                            **group,
                            "hypothesis": "H03",
                            "feature": name,
                            "stratum": f"EMA={trend},slope={strength}",
                            "bucket": bucket(
                                feature.get(name), edges.get((*key, name), ())
                            ),
                        },
                        label,
                    )
                depth = feature.get("F06")
                reversal = feature.get("F08")
                upper = [feature.get("F03"), feature.get("F04")]
                checks = {
                    "H04": "missing"
                    if depth is None
                    else "inside"
                    if 0.25 <= depth <= 0.75
                    else "outside",
                    "H05": str(reversal),
                    "H09": "missing"
                    if None in upper
                    else str(sum(value > 0 for value in upper)),
                }
                for hypothesis, name in checks.items():
                    add(
                        "feature_conditional_summary",
                        {
                            **group,
                            "hypothesis": hypothesis,
                            "stratum": f"EMA={trend},slope={strength}",
                            "bucket": name,
                        },
                        label,
                    )
                add("sample_overlap_summary", {**group, "selection": "all"}, label)
                if label["label_valid"]:
                    for selection, next_allowed in (
                        ("nonoverlap_60m", label["label_end"]),
                        ("one_open_per_symbol_side", label["exit_time"]),
                    ):
                        identity = (*key, selection)
                        if at >= last_exit.get(identity, 0):
                            add(
                                "sample_overlap_summary",
                                {**group, "selection": selection},
                                label,
                            )
                            last_exit[identity] = next_allowed

    draws, seed, minimum = (
        config[name] for name in ("bootstrap_draws", "seed", "minimum_blocks")
    )
    result = {
        name: [
            {**dict(key), **metrics.summary(draws, seed, minimum)}
            for key, metrics in groups.items()
        ]
        for name, groups in tables.items()
    }
    result["label_quality_summary"] = [
        {
            **dict(
                zip(
                    (
                        "symbol",
                        "direction",
                        "population",
                        "scenario",
                        "fold",
                        "role",
                        "method",
                        "horizon",
                        "reason",
                    ),
                    key,
                    strict=True,
                )
            ),
            "count": count,
        }
        for key, count in audits.items()
    ]
    result["feature_correlation"] = []
    for (fold, symbol, side, population), rows in vectors.items():
        matrix = np.asarray(rows, dtype=float)
        for a, b in combinations(range(len(FEATURES)), 2):
            count, pearson, spearman = correlation(matrix[:, a], matrix[:, b])
            result["feature_correlation"].append(
                {
                    "fold": fold,
                    "symbol": symbol,
                    "direction": side,
                    "population": population,
                    "left": FEATURES[a],
                    "right": FEATURES[b],
                    "valid": count,
                    "pearson": pearson,
                    "spearman": spearman,
                }
            )
    result["training_quantiles"] = [
        {
            **dict(
                zip(
                    ("fold", "symbol", "direction", "population", "feature"),
                    key,
                    strict=True,
                )
            ),
            "edges": "|".join(map(str, values)),
        }
        for key, values in edges.items()
    ]
    result["score_correlation"] = []
    for (fold, symbol, direction, population), samples in sorted(score_pairs.items()):
        scores, realized = np.asarray(samples, dtype=float).T
        count, pearson, spearman = correlation(scores, realized)
        result["score_correlation"].append(
            {
                "fold": fold,
                "symbol": symbol,
                "direction": direction,
                "population": population,
                "valid": count,
                "mean_score": float(scores.mean()),
                "pearson": pearson,
                "spearman": spearman,
            }
        )
    hashes = {
        "|".join(key): digest.hexdigest() for key, digest in population_hashes.items()
    }
    return result, hashes


def match_labels(features, groups):
    for feature, (key, labels) in zip(features, groups, strict=True):
        if tuple(feature[name] for name in KEYS) != key:
            raise ValueError("Feature and label populations differ")
        yield feature, tuple(labels)
