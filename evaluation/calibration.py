"""
Calibration Analysis and Reliability Diagrams for AFON-TAB.

Core Architectural Principles:
-------------------------------
1. Shared Mathematical Foundation:
   - Uses the central compute_calibration_error() from evaluation.metrics as the single
     source of truth for binning, sample counts, ECE, and MCE.
   - Eliminates redundant, incompatible binning logic (such as sklearn's calibration_curve).
   - Reliability diagrams, ECE, and MCE share the exact same bin boundaries and empirical values.

2. Rigorous Input Validation:
   - Validates non-empty arrays, matching lengths, binary labels ({0, 1}), finite values,
     probabilities in [0.0, 1.0], and integer n_bins >= 1.
   - Rejects invalid inputs with informative ValueError exceptions.

3. Representation of Populated vs Empty Bins:
   - Empty bins have undefined empirical accuracy and confidence (np.nan).
   - Empty bins are never plotted with artificial coordinates (e.g. 0.0 or midpoint).
   - Connecting lines between populated bins are broken across unpopulated intervals to
     prevent misleading interpolation.

4. Statistical Uncertainty Support:
   - Outputs a structured machine-readable format with explicit placeholders for future
     analytical uncertainty intervals (e.g. Wilson score, Clopper-Pearson) without
     fabricating unjustified confidence intervals.

5. Comprehensive Reporting:
   - Exports JSON and high-resolution figures containing model name, ECE, MCE, Brier score,
     bin edges, confidences, accuracies, counts, and empty-bin indicators.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import brier_score_loss

try:
    from .metrics import (
        compute_calibration_error,
        CalibrationResult,
        _validate_binary_inputs,
        _validate_n_bins,
    )
except ImportError:
    from evaluation.metrics import (
        compute_calibration_error,
        CalibrationResult,
        _validate_binary_inputs,
        _validate_n_bins,
    )

logger = logging.getLogger(__name__)

Tuple_Prob_True = Union[Tuple[Any, Any], List[Any], Dict[str, Any]]


def analyze_model_calibration(
    y_true: Any,
    y_prob: Any,
    n_bins: int = 10,
    model_name: str = "model",
) -> Dict[str, Any]:
    """
    Performs comprehensive calibration analysis for a single model using the
    centralized AFON binning and metric formulation.

    Parameters:
        y_true: True binary targets ({0, 1}).
        y_prob: Predicted positive-class probabilities in [0.0, 1.0].
        n_bins: Number of equal-width calibration bins (default: 10).
        model_name: Identifier for the model being evaluated.

    Returns:
        Machine-readable dictionary containing ECE, MCE, Brier score, bin boundaries,
        mean confidence, observed accuracy, sample counts, empty bin indicators,
        and an extensible uncertainty interval container.
    """
    # 1. Rigorous validation via centralized metrics validator
    y_true_clean, y_prob_clean, _ = _validate_binary_inputs(y_true, y_prob)
    num_bins = _validate_n_bins(n_bins)

    # 2. Centralized calibration error computation
    cal_res: CalibrationResult = compute_calibration_error(
        y_true=y_true_clean,
        y_prob=y_prob_clean,
        n_bins=num_bins,
    )

    # 3. Brier score calculation
    brier = float(brier_score_loss(y_true_clean, y_prob_clean))

    # 4. Detailed per-bin breakdown
    bins_detail: List[Dict[str, Any]] = []
    for i in range(num_bins):
        is_empty = bool(cal_res.empty_bins[i])
        count = int(cal_res.bin_counts[i])
        low_edge = float(cal_res.bin_edges[i])
        high_edge = float(cal_res.bin_edges[i + 1])

        conf = None if is_empty else float(cal_res.bin_confs[i])
        acc = None if is_empty else float(cal_res.bin_accs[i])
        gap = None if is_empty else float(abs(cal_res.bin_accs[i] - cal_res.bin_confs[i]))

        bins_detail.append({
            "bin_index": i,
            "bin_lower": low_edge,
            "bin_upper": high_edge,
            "is_empty": is_empty,
            "sample_count": count,
            "mean_confidence": conf,
            "observed_accuracy": acc,
            "calibration_gap": gap,
            # Extensible placeholder for future statistical uncertainty (Wilson, Clopper-Pearson)
            "uncertainty_interval": {
                "status": "not_computed",
                "method": None,
                "ci_lower": None,
                "ci_upper": None,
                "confidence_level": None,
                "note": "Uncertainty intervals are not computed by default to avoid unsupported statistical assumptions.",
            },
        })

    return {
        "model_name": model_name,
        "n_samples": len(y_true_clean),
        "n_bins": num_bins,
        "binning_strategy": "uniform_fixed_width",
        "ece": float(cal_res.ece),
        "mce": float(cal_res.mce),
        "brier_score": brier,
        "bin_edges": [float(e) for e in cal_res.bin_edges],
        "bin_confs": [None if cal_res.empty_bins[i] else float(cal_res.bin_confs[i]) for i in range(num_bins)],
        "bin_accs": [None if cal_res.empty_bins[i] else float(cal_res.bin_accs[i]) for i in range(num_bins)],
        "bin_counts": [int(c) for c in cal_res.bin_counts],
        "empty_bins": [bool(e) for e in cal_res.empty_bins],
        "bins_detail": bins_detail,
    }


def plot_reliability_diagrams(
    models_predictions: Dict[str, Tuple_Prob_True],
    save_path: str = "outputs/figures/reliability_diagram.png",
    n_bins: int = 10,
    export_json: bool = True,
    json_path: Optional[str] = None,
    title: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Plots multi-model calibration reliability curves against the diagonal perfect calibration line.

    Methodological Guarantees:
    - Shares exact bin boundaries with compute_calibration_error().
    - Empty bins are omitted from points and do not produce artificial coordinates.
    - Lines are NOT interpolated across empty intervals: only contiguous populated bins are joined.
    - Legend reports model name, ECE, Brier score, and supplementary MCE.
    - Saves machine-readable calibration data to JSON compatible with reporting pipelines.
    - Always closes figures upon saving.

    Parameters:
        models_predictions: Dictionary of {model_name: (y_prob, y_true)} or {model_name: (y_true, y_prob)}.
        save_path: Filepath for the generated PNG reliability diagram.
        n_bins: Number of uniform bins (default: 10).
        export_json: Whether to export machine-readable calibration metrics to JSON.
        json_path: Optional destination path for JSON export (defaults to save_path with .json).
        title: Optional custom figure title.

    Returns:
        Dictionary mapping model_name -> full calibration analysis dictionary.
    """
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=300)
    sns.set_theme(style="whitegrid")

    # 1. Plot Ideal Diagonal (Perfect Calibration: Accuracy == Confidence)
    ax.plot([0, 1], [0, 1], "k--", label="Perfect Calibration", linewidth=1.5, zorder=2)

    palette = [
        "#2b5c8f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a",
        "#66a61e", "#e6ab02", "#a6761d", "#1f78b4", "#33a02c",
    ]

    calibration_results: Dict[str, Any] = {}

    # Handle empty model collection gracefully
    if not models_predictions:
        ax.text(
            0.5,
            0.5,
            "No models provided for calibration analysis.",
            ha="center",
            va="center",
            fontsize=11,
            color="#666666",
            style="italic",
        )
        ax.set_xlabel("Mean Predicted Confidence", fontsize=11)
        ax.set_ylabel("Empirical Accuracy (Fraction of Positives)", fontsize=11)
        ax.set_title(title or "Reliability Calibration Curves (Empty)", fontsize=12, weight="bold", pad=12)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="lower right", frameon=True)
        plt.tight_layout()
        fig.savefig(path)
        plt.close(fig)
        return {}

    # 2. Process and plot each model
    for idx, (model_name, pred_data) in enumerate(models_predictions.items()):
        # Handle unpacking: support (y_prob, y_true) or (y_true, y_prob) or dict
        if isinstance(pred_data, dict):
            y_prob = pred_data.get("y_prob")
            y_true = pred_data.get("y_true")
        elif isinstance(pred_data, (tuple, list)) and len(pred_data) >= 2:
            first, second = pred_data[0], pred_data[1]
            # Disambiguate if ordering is (y_prob, y_true) vs (y_true, y_prob):
            # If first is binary {0, 1} and second is continuous floats in [0, 1],
            # then first is y_true and second is y_prob.
            first_arr = np.asarray(first).flatten()
            second_arr = np.asarray(second).flatten()
            first_is_binary = set(np.unique(first_arr)).issubset({0, 1, 0.0, 1.0, False, True})
            second_is_binary = set(np.unique(second_arr)).issubset({0, 1, 0.0, 1.0, False, True})

            if first_is_binary and not second_is_binary:
                y_true, y_prob = first, second
            else:
                # Default convention in existing codebase: (y_prob, y_true)
                y_prob, y_true = first, second
        else:
            raise ValueError(f"Invalid prediction format for model '{model_name}'. Expected (y_prob, y_true).")

        # Compute calibration analysis using unified metrics module
        analysis = analyze_model_calibration(
            y_true=y_true,
            y_prob=y_prob,
            n_bins=n_bins,
            model_name=model_name,
        )
        calibration_results[model_name] = analysis

        c = palette[idx % len(palette)]
        ece = analysis["ece"]
        mce = analysis["mce"]
        brier = analysis["brier_score"]

        confs = analysis["bin_confs"]
        accs = analysis["bin_accs"]
        empty = analysis["empty_bins"]
        num_b = analysis["n_bins"]

        # Connect only contiguous populated bins to prevent misleading interpolation across empty bins
        # Find contiguous populated segments:
        segments: List[List[int]] = []
        current_segment: List[int] = []
        for b_idx in range(num_b):
            if not empty[b_idx]:
                current_segment.append(b_idx)
            else:
                if current_segment:
                    segments.append(current_segment)
                    current_segment = []
        if current_segment:
            segments.append(current_segment)

        # Plot contiguous segments
        for seg in segments:
            if len(seg) >= 2:
                seg_x = [confs[i] for i in seg]
                seg_y = [accs[i] for i in seg]
                ax.plot(seg_x, seg_y, color=c, linewidth=2, linestyle="-", zorder=3)

        # Scatter plot populated points with markers
        pop_indices = [i for i in range(num_b) if not empty[i]]
        if pop_indices:
            pop_x = [confs[i] for i in pop_indices]
            pop_y = [accs[i] for i in pop_indices]
            ax.scatter(pop_x, pop_y, color=c, s=45, edgecolor="black", linewidth=0.7, zorder=4)

        # Legend entry with complete metrics: ECE, Brier, MCE
        legend_str = f"{model_name} (ECE: {ece:.3f}, Brier: {brier:.3f}, MCE: {mce:.3f})"
        ax.plot([], [], color=c, marker="o", linewidth=2, label=legend_str)

    # 3. Format axes and annotations
    ax.set_xlabel("Mean Predicted Confidence", fontsize=11)
    ax.set_ylabel("Empirical Accuracy (Fraction of Positives)", fontsize=11)
    ax.set_title(title or "Reliability Calibration Curves (Test Set)", fontsize=13, weight="bold", pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    plt.tight_layout()
    fig.savefig(path)
    plt.close(fig)

    # 4. Export machine-readable JSON if requested
    if export_json:
        target_json = Path(json_path) if json_path else path.with_suffix(".json")
        target_json.parent.mkdir(parents=True, exist_ok=True)
        with open(target_json, "w", encoding="utf-8") as f:
            json.dump(calibration_results, f, indent=2)

    return calibration_results


__all__ = [
    "plot_reliability_diagrams",
    "analyze_model_calibration",
    "compute_calibration_error",
]
