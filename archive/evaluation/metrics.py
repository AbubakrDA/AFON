"""
Comprehensive, Scientifically Reliable Evaluation Metrics for Binary Tabular Classification.

Mathematical Formulations & Methodology:
----------------------------------------
1. Classification Metrics (Accuracy, Precision, Recall/Sensitivity, Specificity, F1, Per-Class F1):
   - Evaluated at a decision threshold theta in [0, 1] (default 0.5):
     y_pred = 1 if y_prob >= theta else 0
   - Confusion matrix: TN, FP, FN, TP.
   - Accuracy = (TP + TN) / (TP + TN + FP + FN)
   - Precision (Class 1) = TP / (TP + FP) if (TP + FP) > 0 else 0.0
   - Recall / Sensitivity (Class 1) = TP / (TP + FN) if (TP + FN) > 0 else 0.0
   - Specificity (Class 0 Recall) = TN / (TN + FP) if (TN + FP) > 0 else 0.0
   - Precision (Class 0) = TN / (TN + FN) if (TN + FN) > 0 else 0.0
   - F1 (Class 1) = 2 * (Prec_1 * Rec_1) / (Prec_1 + Rec_1) if (Prec_1 + Rec_1) > 0 else 0.0
   - F1 (Class 0) = 2 * (Prec_0 * Rec_0) / (Prec_0 + Rec_0) if (Prec_0 + Rec_0) > 0 else 0.0
   - Macro F1 = (F1_0 + F1_1) / 2.0

2. Ranking & Discrimination Metrics (ROC-AUC, PR-AUC):
   - ROC-AUC: Area under the Receiver Operating Characteristic curve.
   - PR-AUC: Average Precision (Area under the Precision-Recall curve).
   - Single-Class Target Handling:
     If y_true contains only a single class (all 0s or all 1s), ROC-AUC and PR-AUC
     are mathematically undefined. They return None (not artificial constants like 0.5 or 0.0)
     with an explicit explanation recorded in result metadata.

3. Probability Calibration Metrics (ECE, MCE):
   - Probability interval [0, 1] is partitioned into M fixed-width bins B_1, ..., B_M:
     B_m = [ (m-1)/M, m/M ) for m < M, and B_M = [ (M-1)/M, 1.0 ].
   - Bin Sample Count: |B_m| = sum_{i=1}^N 1(p_i in B_m).
   - Empty Bin Indicator: empty_bins[m] = True if |B_m| == 0 else False.
   - For non-empty bins (|B_m| > 0):
     acc(B_m) = (1 / |B_m|) * sum_{i in B_m} y_i
     conf(B_m) = (1 / |B_m|) * sum_{i in B_m} p_i
     gap(B_m) = |acc(B_m) - conf(B_m)|
   - For empty bins (|B_m| == 0):
     acc(B_m) and conf(B_m) are undefined (represented as np.nan).
     Empty bins do not represent empirical observations and have 0 sample weight.
   - Expected Calibration Error (ECE):
     ECE = sum_{m: |B_m| > 0} (|B_m| / N) * |acc(B_m) - conf(B_m)|
   - Maximum Calibration Error (MCE):
     MCE = max_{m: |B_m| > 0} |acc(B_m) - conf(B_m)| (0.0 if all bins are empty).

4. Brier Score:
   - Mean squared error between predicted probabilities and binary outcomes:
     Brier = (1 / N) * sum_{i=1}^N (y_i - p_i)^2 in [0, 1].
"""

from typing import Dict, Any, Tuple, Optional, List, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    brier_score_loss,
)


class CalibrationResult(tuple):
    """
    Structured container for calibration error metrics.

    Unpacks as a 5-tuple (ece, mce, bin_confs, bin_accs, bin_counts) for 100% backward
    compatibility with legacy code:
        ece, mce, bin_confs, bin_accs, bin_counts = compute_calibration_error(...)

    Also provides named attributes and empty bin indicators:
        result.ece
        result.mce
        result.bin_confs      # np.ndarray of shape (n_bins,), np.nan for empty bins
        result.bin_accs       # np.ndarray of shape (n_bins,), np.nan for empty bins
        result.bin_counts     # np.ndarray of shape (n_bins,), int
        result.empty_bins     # np.ndarray of shape (n_bins,), bool (True if count == 0)
        result.bin_edges      # np.ndarray of shape (n_bins + 1,), float
    """

    def __new__(
        cls,
        ece: float,
        mce: float,
        bin_confs: np.ndarray,
        bin_accs: np.ndarray,
        bin_counts: np.ndarray,
        empty_bins: np.ndarray,
        bin_edges: Optional[np.ndarray] = None,
    ):
        obj = super().__new__(cls, (ece, mce, bin_confs, bin_accs, bin_counts))
        obj.ece = float(ece)
        obj.mce = float(mce)
        obj.bin_confs = np.asarray(bin_confs, dtype=float)
        obj.bin_accs = np.asarray(bin_accs, dtype=float)
        obj.bin_counts = np.asarray(bin_counts, dtype=int)
        obj.empty_bins = np.asarray(empty_bins, dtype=bool)
        if bin_edges is not None:
            obj.bin_edges = np.asarray(bin_edges, dtype=float)
        else:
            obj.bin_edges = np.linspace(0.0, 1.0, len(bin_counts) + 1)
        return obj

    def to_dict(self) -> Dict[str, Any]:
        """Converts calibration result to JSON-serializable dictionary."""
        return {
            "ece": self.ece,
            "mce": self.mce,
            "confidences": [None if self.empty_bins[i] else float(self.bin_confs[i]) for i in range(len(self.bin_confs))],
            "accuracies": [None if self.empty_bins[i] else float(self.bin_accs[i]) for i in range(len(self.bin_accs))],
            "counts": [int(c) for c in self.bin_counts],
            "empty_bins": [bool(e) for e in self.empty_bins],
            "bin_edges": [float(e) for e in self.bin_edges],
        }


def _validate_binary_inputs(
    y_true: Any,
    y_prob: Any,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Validates input arrays for binary classification evaluation.

    Raises:
        ValueError: If lengths mismatch, inputs are empty, targets are non-binary,
                    probabilities or thresholds are non-finite or outside [0, 1].
    """
    # 1. Null / None checks
    if y_true is None:
        raise ValueError("y_true cannot be None.")
    if y_prob is None:
        raise ValueError("y_prob cannot be None.")

    # 2. Conversion and shape validation
    try:
        y_true_arr = np.asarray(y_true)
        y_prob_arr = np.asarray(y_prob)
    except Exception as exc:
        raise ValueError(f"Failed to convert inputs to numpy arrays: {exc}") from exc

    # 3. Non-empty check
    if y_true_arr.size == 0 or y_prob_arr.size == 0:
        raise ValueError(f"Input arrays must be non-empty. Received y_true size {y_true_arr.size}, y_prob size {y_prob_arr.size}.")

    # 4. Flatten arrays
    y_true_flat = y_true_arr.flatten()
    y_prob_flat = y_prob_arr.flatten()

    # 5. Length equality check
    if len(y_true_flat) != len(y_prob_flat):
        raise ValueError(f"Length mismatch: y_true has {len(y_true_flat)} samples, but y_prob has {len(y_prob_flat)} samples.")

    # 6. Finite values check
    if not np.all(np.isfinite(y_true_flat)):
        raise ValueError("y_true contains NaN, infinity, or non-finite values.")
    if not np.all(np.isfinite(y_prob_flat)):
        raise ValueError("y_prob contains NaN, infinity, or non-finite values.")

    # 7. Binary targets check (must only contain 0 and 1)
    unique_targets = set(np.unique(y_true_flat))
    valid_binary_set = {0, 1, 0.0, 1.0, False, True}
    if not unique_targets.issubset(valid_binary_set):
        raise ValueError(
            f"y_true must contain only binary labels (0 and 1). "
            f"Found invalid target values: {sorted(list(unique_targets))}"
        )
    y_true_clean = y_true_flat.astype(int)

    # 8. Probability range check: [0.0, 1.0]
    min_prob = float(np.min(y_prob_flat))
    max_prob = float(np.max(y_prob_flat))
    if min_prob < 0.0 or max_prob > 1.0:
        raise ValueError(
            f"y_prob values must fall within the closed interval [0.0, 1.0]. "
            f"Found probabilities in range [{min_prob}, {max_prob}]."
        )
    y_prob_clean = y_prob_flat.astype(float)

    # 9. Threshold validation
    if threshold is None or isinstance(threshold, bool):
        raise ValueError(f"threshold must be a numeric float, got {threshold}.")
    try:
        thresh_float = float(threshold)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid threshold '{threshold}': must be a finite float.") from exc

    if not np.isfinite(thresh_float) or thresh_float < 0.0 or thresh_float > 1.0:
        raise ValueError(f"threshold must be a finite float in [0.0, 1.0], got {thresh_float}.")

    return y_true_clean, y_prob_clean, thresh_float


def _validate_n_bins(n_bins: Any) -> int:
    """Validates that n_bins is a strictly positive integer >= 1."""
    if n_bins is None or isinstance(n_bins, bool):
        raise ValueError(f"n_bins must be an integer >= 1, got {n_bins}.")
    if not isinstance(n_bins, (int, np.integer)):
        raise ValueError(f"n_bins must be an integer >= 1, got type '{type(n_bins).__name__}'.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be at least 1, got {n_bins}.")
    return int(n_bins)


def compute_calibration_error(
    y_true: Any,
    y_prob: Any,
    n_bins: int = 10,
) -> CalibrationResult:
    """
    Computes Expected Calibration Error (ECE) and Maximum Calibration Error (MCE).

    Mathematical Formulation:
    -------------------------
    Divides [0, 1] into M fixed-width bins:
    B_m = [(m-1)/M, m/M) for m < M, and B_M = [(M-1)/M, 1.0].

    ECE = sum_{m: |B_m| > 0} (|B_m| / N) * |acc(B_m) - conf(B_m)|
    MCE = max_{m: |B_m| > 0} |acc(B_m) - conf(B_m)|

    Empty Bins:
    - Bins with 0 samples are marked in `empty_bins` boolean array.
    - Empty bins do NOT use arbitrary midpoint confidence or 0.0 accuracy;
      their entries in bin_confs and bin_accs are np.nan.
    - Empty bins contribute 0 weight to ECE and are excluded from MCE.

    Returns:
        CalibrationResult (tuple subclass): Unpacks as (ece, mce, bin_confs, bin_accs, bin_counts)
        with named attributes .empty_bins, .bin_edges, .ece, .mce, .bin_confs, .bin_accs, .bin_counts.
    """
    y_true_clean, y_prob_clean, _ = _validate_binary_inputs(y_true, y_prob)
    num_bins = _validate_n_bins(n_bins)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    bin_accs = np.full(num_bins, np.nan, dtype=float)
    bin_confs = np.full(num_bins, np.nan, dtype=float)
    bin_counts = np.zeros(num_bins, dtype=int)
    empty_bins = np.ones(num_bins, dtype=bool)

    total_samples = len(y_true_clean)
    ece = 0.0
    mce = 0.0

    for i in range(num_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        # Last bin includes the upper boundary 1.0
        if i == num_bins - 1:
            mask = (y_prob_clean >= low) & (y_prob_clean <= high)
        else:
            mask = (y_prob_clean >= low) & (y_prob_clean < high)

        count = int(np.sum(mask))
        bin_counts[i] = count

        if count > 0:
            empty_bins[i] = False
            acc = float(np.mean(y_true_clean[mask]))
            conf = float(np.mean(y_prob_clean[mask]))
            bin_accs[i] = acc
            bin_confs[i] = conf

            gap = abs(acc - conf)
            ece += (count / total_samples) * gap
            if gap > mce:
                mce = gap

    return CalibrationResult(
        ece=float(ece),
        mce=float(mce),
        bin_confs=bin_confs,
        bin_accs=bin_accs,
        bin_counts=bin_counts,
        empty_bins=empty_bins,
        bin_edges=bin_edges,
    )


def compute_all_metrics(
    y_true: Any,
    y_prob: Any,
    threshold: float = 0.5,
    round_digits: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Computes all standard scientific evaluation metrics for binary classification.

    Parameters:
        y_true: True binary target array or list (labels in {0, 1}).
        y_prob: Predicted positive-class probability array or list (values in [0, 1]).
        threshold: Decision threshold in [0, 1] for binary assignment (default: 0.5).
        round_digits: Optional integer decimal places for presentation rounding.
                      If None (default), full precision floats are preserved.

    Returns:
        Dictionary of validated evaluation metrics, confusion matrix, per-class F1,
        calibration binning, and metadata documenting single-class status.
    """
    # 1. Rigorous input validation
    y_true_clean, y_prob_clean, thresh = _validate_binary_inputs(y_true, y_prob, threshold=threshold)
    y_pred = (y_prob_clean >= thresh).astype(int)

    # 2. Confusion matrix elements
    cm = confusion_matrix(y_true_clean, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # 3. Core classification metrics
    total_samples = len(y_true_clean)
    acc = float((tp + tn) / total_samples)

    # Positive class (class 1)
    prec_1 = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec_1 = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0  # Sensitivity
    f1_1 = float(2 * prec_1 * rec_1 / (prec_1 + rec_1)) if (prec_1 + rec_1) > 0 else 0.0

    # Negative class (class 0)
    prec_0 = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
    rec_0 = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0  # Specificity
    f1_0 = float(2 * prec_0 * rec_0 / (prec_0 + rec_0)) if (prec_0 + rec_0) > 0 else 0.0

    # Macro & Weighted F1
    support_0 = int(tn + fp)
    support_1 = int(fn + tp)
    macro_f1 = float((f1_0 + f1_1) / 2.0)
    weighted_f1 = float((f1_0 * support_0 + f1_1 * support_1) / total_samples) if total_samples > 0 else 0.0

    # 4. Discrimination metrics (ROC-AUC & PR-AUC)
    # Undefined when y_true contains only a single class
    unique_classes = np.unique(y_true_clean)
    single_class_target = bool(len(unique_classes) < 2)
    roc_auc_note: Optional[str] = None
    pr_auc_note: Optional[str] = None

    if single_class_target:
        roc_auc: Optional[float] = None
        pr_auc: Optional[float] = None
        present_class = int(unique_classes[0])
        roc_auc_note = f"ROC-AUC is mathematically undefined because y_true contains only a single class ({present_class})."
        pr_auc_note = f"PR-AUC is mathematically undefined because y_true contains only a single class ({present_class})."
    else:
        try:
            roc_auc = float(roc_auc_score(y_true_clean, y_prob_clean))
        except ValueError as exc:
            roc_auc = None
            roc_auc_note = str(exc)

        try:
            pr_auc = float(average_precision_score(y_true_clean, y_prob_clean))
        except ValueError as exc:
            pr_auc = None
            pr_auc_note = str(exc)

    # 5. Brier Score
    brier = float(brier_score_loss(y_true_clean, y_prob_clean))

    # 6. Probability Calibration (ECE, MCE, Reliability Bins)
    cal_res = compute_calibration_error(y_true_clean, y_prob_clean, n_bins=10)

    # Helper for precision rounding if requested
    def _opt_round(val: Optional[float]) -> Optional[float]:
        if val is None or round_digits is None:
            return val
        return round(float(val), round_digits)

    # Construct final metrics dictionary
    metrics = {
        # Core Classification Metrics
        "accuracy": _opt_round(acc),
        "precision": _opt_round(prec_1),
        "recall": _opt_round(rec_1),
        "recall_sensitivity": _opt_round(rec_1),  # Backward compatibility alias
        "specificity": _opt_round(rec_0),
        "f1_score": _opt_round(f1_1),            # Positive class F1
        "f1_macro": _opt_round(macro_f1),
        "f1_weighted": _opt_round(weighted_f1),
        "f1_per_class": {
            "class_0": _opt_round(f1_0),
            "class_1": _opt_round(f1_1),
        },
        # Discrimination Metrics (None if single class)
        "roc_auc": _opt_round(roc_auc),
        "pr_auc": _opt_round(pr_auc),
        # Probability & Calibration Metrics
        "brier_score": _opt_round(brier),
        "ece": _opt_round(cal_res.ece),
        "expected_calibration_error": _opt_round(cal_res.ece),  # Backward compatibility alias
        "maximum_calibration_error": _opt_round(cal_res.mce),
        # Confusion Matrix Elements
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        # Per-Class Granular Performance
        "per_class": {
            "class_0_negative": {
                "precision": _opt_round(prec_0),
                "recall": _opt_round(rec_0),
                "f1_score": _opt_round(f1_0),
                "support": support_0,
            },
            "class_1_positive": {
                "precision": _opt_round(prec_1),
                "recall": _opt_round(rec_1),
                "f1_score": _opt_round(f1_1),
                "support": support_1,
            },
        },
        # Reliability Diagram Calibration Bins
        "calibration_bins": {
            "confidences": [
                None if cal_res.empty_bins[i] else _opt_round(cal_res.bin_confs[i])
                for i in range(len(cal_res.bin_confs))
            ],
            "accuracies": [
                None if cal_res.empty_bins[i] else _opt_round(cal_res.bin_accs[i])
                for i in range(len(cal_res.bin_accs))
            ],
            "counts": [int(c) for c in cal_res.bin_counts],
            "empty_bins": [bool(e) for e in cal_res.empty_bins],
            "bin_edges": [_opt_round(e) for e in cal_res.bin_edges],
        },
        # Metadata on inputs and validity
        "metadata": {
            "total_samples": total_samples,
            "threshold": thresh,
            "classes_present": [int(c) for c in unique_classes],
            "single_class_target": single_class_target,
            "roc_auc_status": "defined" if roc_auc is not None else "undefined_single_class_target",
            "pr_auc_status": "defined" if pr_auc is not None else "undefined_single_class_target",
            "notes": [n for n in [roc_auc_note, pr_auc_note] if n is not None],
        },
    }

    return metrics
