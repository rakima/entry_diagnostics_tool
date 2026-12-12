"""Exploratory hypothesis register and human-readable ED-RUN-001-B report."""

import math
from collections import Counter, defaultdict

from .__main__ import write_csv

HYPOTHESES = {
    "H01": ("Score monotonicity", "Explore gated validity before any recalibration."),
    "H02": (
        "EMA order and slope direction",
        "Compare direction estimates against price-location features.",
    ),
    "H03": (
        "Entry location within trend",
        "Test incremental value by ablation on matched candidates.",
    ),
    "H04": (
        "Existing retracement band",
        "Keep the existing band frozen for replication.",
    ),
    "H05": (
        "Closed reversal as additional information",
        "Compare ablation within stable trend strata.",
    ),
    "H06": (
        "Structural versus ATR exit",
        "Isolate SL with paired labels holding TP fixed.",
    ),
    "H07": ("Obstacle strength and TP first", "Replicate on adopted geometry only."),
    "H08": (
        "RSI and direction",
        "Confirm direction interaction on matched market conditions.",
    ),
    "H09": (
        "Higher timeframe agreement",
        "Separate short and long timeframe contributions.",
    ),
    "H10": (
        "Instrument heterogeneity",
        "Retain instrument-specific sampling and overlap disclosures.",
    ),
    "H11": (
        "Correlated trend terms",
        "Ablate correlated terms before changing component weights.",
    ),
    "H12": (
        "Delayed entries",
        "Record causal trend onset timestamp in a separate study.",
    ),
    "H13": (
        "Theoretical RR and observed payoff",
        "Compare payoff feasibility in the common execution population.",
    ),
    "H14": (
        "Zero components compensated by total",
        "Test preregistered gates without retuning current scores.",
    ),
    "H15": (
        "Mixed strategy proxies",
        "Define strategy identity before separate evaluation.",
    ),
    "H16": (
        "BUY/SELL heterogeneity",
        "Keep side-specific validation and report support.",
    ),
}
INDIRECT = {
    "H06": "SL and TP both change; current labels identify effects of the exit policy.",
    "H12": "Trend onset timestamp is absent; excursion and position are proxies.",
    "H15": "Strategy identity is absent; reversal/trend/retracement classes are proxies.",
}
H11_PAIRS = {
    frozenset(pair)
    for pair in (
        ("F01", "F02"),
        ("F02", "F03"),
        ("F02", "F04"),
        ("F03", "F04"),
        ("F02", "F05"),
        ("trend", "pullback"),
        ("trend", "market"),
    )
}


def number(row, name):
    value = row.get(name, "")
    return float(value) if value not in ("", None) else math.nan


def expected(hypothesis):
    if hypothesis == "H07":
        return "tp_rate_diff_pp", -1
    if hypothesis == "H13":
        return "mean_r_diff", -1
    return "mean_r_diff", 1


def assessment(hypothesis, rows):
    metric, direction = expected(hypothesis)
    candidates = defaultdict(list)
    valid = []
    for row in rows:
        # Stratified comparisons are repeated across folds only under the same predeclared contrast.
        key = tuple(
            row.get(name, "")
            for name in (
                "symbol",
                "side",
                "comparison",
                "trend_layer",
                "atr_group",
                "score_band",
            )
        )
        if number(row, "observed_common_weeks") >= 20 and math.isfinite(
            number(row, metric)
        ):
            candidates[key].append(row)
            valid.append(row)
    favorable = adverse = limited = 0
    for repeated in candidates.values():
        pos = [r for r in repeated if direction * number(r, metric) > 0]
        neg = [r for r in repeated if direction * number(r, metric) < 0]

        def significant(r, forward):
            sign = direction if forward else -direction
            return sign * number(r, f"{metric}_{'low' if sign > 0 else 'high'}") > 0

        ps = sum(significant(r, True) for r in pos)
        ns = sum(significant(r, False) for r in neg)
        favorable += ps >= 2 and ns == 0
        adverse += ns >= 2 and ps == 0
        limited += (len(pos) >= 2 or len(neg) >= 2) and ps < 2 and ns < 2
    if hypothesis in INDIRECT or hypothesis in {"H08", "H10", "H16"}:
        decision = "追加研究が必要" if valid or hypothesis in INDIRECT else "データ不足"
    elif not valid:
        decision = "データ不足"
    elif favorable and adverse:
        decision = "限定的な証拠あり"
    elif favorable:
        decision = "支持する証拠あり"
    elif adverse:
        decision = "反対の証拠あり"
    elif limited:
        decision = "限定的な証拠あり"
    else:
        decision = "支持する証拠なし"
    finite = [number(r, metric) for r in valid]
    return {
        "decision": decision,
        "metric": metric,
        "comparisons": len(rows),
        "adequate_cells": len(valid),
        "repeated_support": favorable,
        "repeated_opposition": adverse,
        "limited_repetition": limited,
        "effect_min": min(finite, default=None),
        "effect_max": max(finite, default=None),
        "observations_left": sum(int(float(r["left_observed"])) for r in valid),
        "observations_right": sum(int(float(r["right_observed"])) for r in valid),
    }


def create_report(out, root, comparisons):
    from .detail_analysis import read_csv

    effects = list(read_csv(out / "effect_sizes.csv"))
    correlations = list(read_csv(out / "feature_correlation_spearman.csv"))
    records = []
    for h, (question, next_step) in HYPOTHESES.items():
        selected = [r for r in [*effects, *comparisons] if r.get("hypothesis") == h]
        row = assessment(h, selected)
        if h == "H11":
            repeated = defaultdict(set)
            valid = [
                r
                for r in correlations
                if frozenset((r["left"], r["right"])) in H11_PAIRS
                and math.isfinite(number(r, "correlation"))
            ]
            for r in valid:
                if abs(number(r, "correlation")) >= 0.7:
                    repeated[r["symbol"], r["side"], r["left"], r["right"]].add(
                        r["fold"]
                    )
            row.update(
                decision="限定的な証拠あり"
                if any(len(v) >= 2 for v in repeated.values())
                else "支持する証拠なし"
                if valid
                else "データ不足",
                metric="abs(Spearman rho), descriptive cutoff .7",
                adequate_cells=len(valid),
                repeated_support=sum(len(v) >= 2 for v in repeated.values()),
                effect_min=min((number(r, "correlation") for r in valid), default=None),
                effect_max=max((number(r, "correlation") for r in valid), default=None),
            )
        if h == "H15":
            row["comparisons"] = sum(
                r["axis"] == "H15_strategy_proxy"
                for r in read_csv(out / "feature_conditional_summary.csv")
            )
        records.append(
            {
                "hypothesis": h,
                "question": question,
                **row,
                "scope_limit": INDIRECT.get(
                    h, "Exploratory. Coverage and multiplicity affect interpretation."
                ),
                "support_and_opposition_detail": "effect_sizes.csv"
                if h not in ("H10", "H11", "H15", "H16")
                else {
                    "H10": "cross_population_effects.csv",
                    "H11": "feature_correlation_spearman.csv",
                    "H15": "feature_conditional_summary.csv",
                    "H16": "cross_population_effects.csv",
                }[h],
                "common_cohort_file": "structure_fixed_comparison.csv"
                if h == "H06"
                else "selection_bias_summary.csv",
                "follow_up": next_step,
            }
        )
    write_csv(out / "hypothesis_assessment.csv", records)
    write_csv(
        out / "follow_up_candidates.csv",
        [
            {
                "hypothesis": r["hypothesis"],
                "decision": r["decision"],
                "candidate": r["follow_up"],
                "label_needed": r["hypothesis"] == "H06",
                "current_scope_limit": r["scope_limit"],
            }
            for r in records
        ],
    )

    summary = list(read_csv(out / "m0_score_summary.csv"))
    totals = defaultdict(lambda: [0, 0, 0.0])
    model_cells = Counter()
    for r in summary:
        key = (r["symbol"], r["side"], r["score_band"])
        cell = totals[key]
        cell[0] += int(r["candidates"])
        cell[1] += int(r["observed"])
        cell[2] += float(r["sum_r"])
        if number(r, "mean_r_ci_low") > 0:
            model_cells[key[:2]] += 1
    lines = [
        "# ED-RUN-001-B 現行採点モデルの詳細基礎統計",
        "",
        "ED-RUN-001-AのParquetを使用。2026年OOS、特徴量・ラベル再生成、最適化を実施していない。",
        "主比較はP、C2、D3、固定SL 1 ATR／TP 2 ATR／60分のFold検証側。",
        "",
        "## 現行モデル総合点",
        "",
        "観測件数で加重した平均Rと、purge後の候補に占める観測率。信頼区間はセル別CSVを参照。",
        "",
    ]
    for symbol, side in sorted({k[:2] for k in totals}):
        lines += [
            f"### {symbol} {side}",
            "",
            "| 帯 | 候補 | 観測 | 観測率 | 観測平均R |",
            "|---|---:|---:|---:|---:|",
        ]
        for band in ("missing", "0-40", "40-50", "50-55", "55-65", "65-75", "75-100"):
            n, o, r = totals[symbol, side, band]
            rate = f"{o / n:.2%}" if n else "—"
            mean = f"{r / o:.4f}" if o else "—"
            lines.append(f"| {band} | {n:,} | {o:,} | {rate} | {mean} |")
        lines += [
            "",
            f"95%区間の下限が正の主比較セルは{model_cells[symbol, side]}件。",
            "",
        ]
    lines += [
        "## 採点項目と生特徴量",
        "",
        "score_component_summary.csv は0点率・満点率・項目点分布と結果を掲載。",
        "score_information_loss.csv は得点帯内の生値散布と生値・点の相関を掲載。",
        "feature_bucket_summary.csv、effect_sizes.csv は単独区分、feature_conditional_summary.csv はトレンド条件内の比較。",
        "相関による情報重複の候補はアブレーションで検証する。飽和や離散化は採点過程の観察である。",
        "",
        "## 中間帯・構造候補・選択バイアス",
        "",
        "mid_high_score_comparison.csv の構成比と共通層内効果を比較する。共通観測週が少ない層は限定的。",
        "構造と固定ATRの共通比較にはSLとTPの双方の変更が含まれる。障害強度の先着率は採用TPに限定。",
        "研究専用・棄却候補は構造分布に限定した。固定期間MFE/MAEから先着順を推定していない。",
        "観測群の平均Rは全候補の期待値を示さない。結果不明にゼロ損益を割り当てていない。",
        "取引継続やポートフォリオを再現していないためDD・運用収益率は算出していない。",
        "",
        "## 仮説と後続研究",
        "",
        "| 仮説 | 判定 | 支持反復 | 逆方向反復 |",
        "|---|---|---:|---:|",
    ]
    for r in records:
        lines.append(
            f"| {r['hypothesis']} | {r['decision']} | {r['repeated_support']} | {r['repeated_opposition']} |"
        )
    lines += [
        "",
        "H03・H11は位置情報とトレンド採点の重複を次のアブレーション候補とする。",
        "H12・H15は代理変数に限られ、直接検証には成立時刻や戦略定義の追加が必要。",
        "いずれも固定ルール化や新しい配点の確定を目的としない。",
        "",
    ]
    (out / "research_report.md").write_text("\n".join(lines), encoding="utf-8")
