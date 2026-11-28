"""
Statistical Evaluation and Hypothesis Testing for AFON Tabular Study.

Strictly tabular-only: reads cross-validation results and performs:
1. Corrected resampled t-test (Nadeau & Bengio, 2003).
2. Wilcoxon signed-rank test.
3. Holm step-down procedure for family-wise error rate control.
4. Two One-Sided Tests (TOST) for equivalence within (-delta, +delta).

Mandatory pre-condition:
    This script strictly refuses to run while 'equivalence_margin.delta' in
    config.yaml is set to 'TO_SET'. The researcher/supervisor must set an
    authoritative pre-registered numeric delta before execution.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import yaml
import numpy as np
import pandas as pd
from scipy import stats


def check_delta_configured(config_path: str = "config.yaml") -> float:
    """
    Checks that the equivalence margin delta is configured with a numeric value.
    Refuses to execute if delta is 'TO_SET' or non-numeric.
    """
    if not Path(config_path).exists():
        sys.stderr.write(f"Error: Configuration file '{config_path}' not found.\n")
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    delta = cfg.get("equivalence_margin", {}).get("delta", "TO_SET")
    if delta == "TO_SET" or not isinstance(delta, (int, float)):
        msg = (
            "\n"
            + "=" * 70
            + "\nCRITICAL PRE-CONDITION ERROR: Equivalence margin delta is 'TO_SET'.\n"
            + "As specified in the AFON protocol, evaluate.py strictly refuses to run\n"
            + "until the supervisor or researcher defines an explicit numeric equivalence\n"
            + "margin (e.g., delta: 0.015) in config.yaml.\n"
            + "=" * 70
            + "\n\n"
        )
        sys.stderr.write(msg)
        sys.exit(1)

    return float(delta)


def corrected_resampled_ttest(
    d: np.ndarray,
    n_train: int,
    n_test: int,
) -> Tuple[float, float, float]:
    """
    Computes Nadeau and Bengio (2003) corrected resampled paired t-test.
    t = d_bar / sqrt((1/K + n_test/n_train) * s^2)
    """
    K = len(d)
    if K < 2:
        return 0.0, 1.0, 0.0

    d_bar = float(np.mean(d))
    s2 = float(np.var(d, ddof=1))
    correction_factor = (1.0 / K) + (float(n_test) / float(n_train))
    denom = np.sqrt(correction_factor * s2)

    if denom < 1e-12:
        return 0.0, 1.0, 0.0

    t_stat = d_bar / denom
    df = K - 1
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_stat), df=df)))
    return t_stat, p_val, denom


def wilcoxon_test(d: np.ndarray) -> Tuple[float, float]:
    """Computes Wilcoxon signed-rank test on paired differences."""
    d_nonzero = d[d != 0]
    if len(d_nonzero) < 5:
        return 0.0, 1.0
    try:
        res = stats.wilcoxon(d_nonzero, alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except Exception:
        return 0.0, 1.0


def tost_equivalence(
    d_bar: float,
    se_corrected: float,
    df: int,
    delta: float,
) -> Tuple[float, float, float]:
    """
    Computes Two One-Sided Tests (TOST) for equivalence within (-delta, +delta):
        H0_1: d_bar <= -delta  vs  H1_1: d_bar > -delta
        H0_2: d_bar >= +delta  vs  H1_2: d_bar < +delta
    p_tost = max(p1, p2)
    """
    if se_corrected < 1e-12:
        return 0.0, 0.0, 0.0

    t1 = (d_bar - (-delta)) / se_corrected
    t2 = (d_bar - delta) / se_corrected

    p1 = float(1.0 - stats.t.cdf(t1, df=df))
    p2 = float(stats.t.cdf(t2, df=df))
    p_tost = max(p1, p2)
    return t1, t2, p_tost


def holm_step_down(p_values: List[float], alpha: float = 0.05) -> List[bool]:
    """
    Performs Holm step-down procedure on a list of p-values.
    Returns boolean list indicating which null hypotheses are rejected.
    """
    m = len(p_values)
    order = np.argsort(p_values)
    rejections = [False] * m

    for rank, idx in enumerate(order):
        threshold = alpha / (m - rank)
        if p_values[idx] <= threshold:
            rejections[idx] = True
        else:
            break

    return rejections


def run_evaluation(
    results_csv: str = "results/cv_results.csv",
    config_path: str = "config.yaml",
    metric: str = "roc_auc",
    alpha: float = 0.05,
    output_dir: str = "results",
) -> pd.DataFrame:
    """Runs complete statistical hypothesis testing on results CSV."""
    delta = check_delta_configured(config_path)

    csv_path = Path(results_csv)
    if not csv_path.exists():
        sys.stderr.write(f"Error: Results CSV '{results_csv}' does not exist. Run train.py first.\n")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print("\n" + "=" * 70)
    print("AFON TABULAR STUDY: STATISTICAL EVALUATION")
    print(f"Metric: {metric} | Equivalence Delta: {delta} | Alpha: {alpha}")
    print("=" * 70)

    # Standard paired comparisons defined in study protocol
    comparisons = [
        ("H1: External AFON > Baseline", "transformer_afon_external", "transformer_baseline"),
        ("H2: Internal AFON > Baseline", "transformer_afon_internal", "transformer_baseline"),
        ("H3: External AFON vs Internal AFON", "transformer_afon_external", "transformer_afon_internal"),
        ("H4: External AFON > Matched MLP Control", "transformer_afon_external", "matched_mlp"),
        ("H5: External AFON vs GBDT Reference", "transformer_afon_external", "gbdt"),
    ]

    summary_records = []
    p_values_for_holm = []

    # Outer fold samples ratio (typically 4:1 train:test for 5-fold CV)
    n_train = 400
    n_test = 100

    for label, model_a, model_b in comparisons:
        df_a = df[df["config"] == model_a].sort_values(by=["dataset", "seed", "fold"])
        df_b = df[df["config"] == model_b].sort_values(by=["dataset", "seed", "fold"])

        if len(df_a) == 0 or len(df_b) == 0:
            print(f"Skipping {label}: missing records for {model_a} or {model_b}")
            continue

        scores_a = df_a[metric].to_numpy()
        scores_b = df_b[metric].to_numpy()
        n_pairs = min(len(scores_a), len(scores_b))
        scores_a, scores_b = scores_a[:n_pairs], scores_b[:n_pairs]

        diff = scores_a - scores_b
        d_bar = float(np.mean(diff))

        t_stat, p_resampled, se_corr = corrected_resampled_ttest(diff, n_train, n_test)
        _, p_wilcoxon = wilcoxon_test(diff)
        _, _, p_tost = tost_equivalence(d_bar, se_corr, df=n_pairs - 1, delta=delta)

        p_values_for_holm.append(p_resampled)
        summary_records.append({
            "hypothesis": label,
            "model_A": model_a,
            "model_B": model_b,
            "mean_A": round(float(np.mean(scores_a)), 4),
            "mean_B": round(float(np.mean(scores_b)), 4),
            "diff_bar": round(d_bar, 4),
            "t_stat_corrected": round(t_stat, 3),
            "p_val_corrected": round(p_resampled, 4),
            "p_val_wilcoxon": round(p_wilcoxon, 4),
            "p_val_tost": round(p_tost, 4),
            "equivalent_at_delta": p_tost < alpha,
        })

    # Apply Holm step-down correction
    if summary_records:
        rejections = holm_step_down(p_values_for_holm, alpha=alpha)
        for rec, rej in zip(summary_records, rejections):
            rec["significant_after_holm"] = rej

    eval_df = pd.DataFrame(summary_records)
    print("\nSummary of Hypothesis Tests:")
    print(eval_df.to_string(index=False))

    out_file = Path(output_dir) / "evaluation_summary.csv"
    eval_df.to_csv(out_file, index=False)
    print(f"\nStatistical summary saved to: {out_file}\n")
    return eval_df


def main():
    parser = argparse.ArgumentParser(description="AFON Statistical Evaluation and Hypothesis Testing")
    parser.add_argument("--results", type=str, default="results/cv_results.csv", help="Path to cv_results.csv")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--metric", type=str, default="roc_auc", help="Evaluation metric to analyze")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level alpha")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for evaluation summary")

    args = parser.parse_args()
    run_evaluation(
        results_csv=args.results,
        config_path=args.config,
        metric=args.metric,
        alpha=args.alpha,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
