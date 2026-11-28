"""
Robustness Evaluation Framework for AFON-TAB.

Scientific Experimental Principles:
-----------------------------------
1. Perturbation Modalities:
   - Gaussian Noise: Monotonic additive Gaussian perturbation.
   - Uniform Numerical Jitter: Monotonic additive bounded uniform jitter.
   - Mean-Value Replacement: Controlled replacement of feature entries with the
     empirical column mean, cleanly differentiated from missingness.
   - Explicit Simulated Missingness: Controlled replacement of feature entries with an
     unobserved measurement indicator (default 0.0 in standardized space).
   - Targeted Measurement Noise: High-variance noise concentrated on labile,
     sensor-dependent clinical biomarkers resolved by feature name.

2. Severity Control & Monotonicity:
   - Common underlying random draws: Continuous noise scales a single base draw Z.
   - Nested corruption masks: Missingness and mean replacement use a single uniform draw U
     such that M_low <= M_medium <= M_high. High severity is strictly superset-nested.
   - Configurable parameters and explicit parameter logging.

3. Feature Metadata & Name Resolution:
   - Dynamic resolution of column indices via dataset metadata and feature names.
   - Explicit validation and error raising for invalid feature names.

4. Repeated Perturbation Replicates:
   - Multi-seed corruption evaluations with identical corrupted inputs fed to all models
     within each replicate.
   - Aggregation with sample mean, standard deviation, and Student-t 95% confidence intervals.
   - Formal separation of model training seed from corruption trial seeds.

5. Metrics & Degradation Tracking:
   - Evaluates full suite (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC,
     Brier score, ECE, MCE) using compute_all_metrics() as single source of truth.
   - Reports absolute delta (M_corr - M_clean) and relative performance degradation.

6. AFON Adaptation Profiling:
   - Extracts internal S/W/R/T gate responses on clean vs corrupted inputs.
   - Analyzes layer-wise shifts across Scenario B Transformer blocks and Scenario A feature tokens.
   - Disclaims that gate shifts alone do not prove successful adaptation unless accompanied
     by predictive and calibration resilience.

7. Reproducibility & Output Isolation:
   - Isolated experiment directories with non-overwriting naming.
   - Preservation and strict restoration of model device and training/evaluation modes.
"""

from datetime import datetime
import json
import logging
from pathlib import Path
import sys
from typing import Dict, Any, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .metrics import compute_all_metrics
    from .afon_diagnostics import extract_afon_diagnostics, SCIENTIFIC_DISCLAIMER
except ImportError:
    from evaluation.metrics import compute_all_metrics
    from evaluation.afon_diagnostics import extract_afon_diagnostics, SCIENTIFIC_DISCLAIMER

logger = logging.getLogger(__name__)

DEFAULT_FEATURE_NAMES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

DEFAULT_TARGETED_BIOMARKERS = ["Glucose", "Insulin", "BMI"]


def _validate_inputs(X: np.ndarray, y: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Validates input feature and target arrays for non-emptiness, finiteness, and matching lengths."""
    if X is None:
        raise ValueError("X cannot be None.")
    X_arr = np.asarray(X, dtype=np.float32)
    if X_arr.size == 0 or X_arr.ndim != 2:
        raise ValueError(f"X must be a non-empty 2D array of shape [N, D], got shape {X_arr.shape}.")
    if not np.all(np.isfinite(X_arr)):
        raise ValueError("X contains non-finite values (NaN or Inf).")

    y_clean = None
    if y is not None:
        y_arr = np.asarray(y).flatten()
        if len(y_arr) != len(X_arr):
            raise ValueError(f"Length mismatch: X has {len(X_arr)} samples, but y has {len(y_arr)} labels.")
        if not np.all(np.isfinite(y_arr)):
            raise ValueError("y contains non-finite values (NaN or Inf).")
        y_clean = y_arr

    return X_arr, y_clean


def resolve_robustness_dir(base_dir: Union[str, Path] = "outputs", experiment_id: Optional[str] = None) -> Path:
    """Creates a unique, non-overwriting experiment directory for robustness outputs."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    if experiment_id:
        folder_name = experiment_id
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"robustness_{timestamp}"

    exp_dir = base / folder_name
    counter = 1
    while exp_dir.exists() and any(exp_dir.iterdir()):
        exp_dir = base / f"{folder_name}_{counter}"
        counter += 1

    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "figures").mkdir(parents=True, exist_ok=True)
    (exp_dir / "reports").mkdir(parents=True, exist_ok=True)
    return exp_dir


def corrupt_features(
    X: np.ndarray,
    perturbation_type: str = "gaussian_noise",
    severity: str = "medium",
    random_seed: int = 42,
    feature_names: Optional[List[str]] = None,
    targeted_features: Optional[List[str]] = None,
    config: Optional[Dict[str, Any]] = None,
    empirical_column_means: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Applies controlled mathematical perturbations to normalized test features.

    Methodological Guarantees:
    - Uses common underlying random draws across severities for strict monotonicity.
    - Missingness and mean replacement use nested indicator masks: M_low <= M_medium <= M_high.
    - Clearly differentiates empirical mean replacement from simulated missingness.
    - Dynamically resolves targeted feature columns by name without hardcoded indices.
    """
    X_clean, _ = _validate_inputs(X)
    n_samples, n_features = X_clean.shape

    valid_severities = ["low", "medium", "high"]
    if severity not in valid_severities:
        raise ValueError(f"Invalid severity '{severity}'. Expected one of: {valid_severities}")

    # Default perturbation parameter configurations
    default_config = {
        "gaussian_scales": {"low": 0.05, "medium": 0.15, "high": 0.30},
        "jitter_scales": {"low": 0.05, "medium": 0.15, "high": 0.30},
        "missing_rates": {"low": 0.10, "medium": 0.25, "high": 0.50},
        "mean_replace_rates": {"low": 0.10, "medium": 0.25, "high": 0.50},
        "targeted_noise_multiplier": 1.5,
        "missing_fill_value": 0.0,  # 0.0 corresponds to normalized center in standardized data
    }
    cfg = {**default_config, **(config or {})}

    rng = np.random.default_rng(random_seed)
    X_corr = X_clean.copy()

    # 1. Gaussian Noise (Monotonic scaling of base normal draw Z)
    if perturbation_type == "gaussian_noise":
        scale = cfg["gaussian_scales"][severity]
        base_Z = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features))
        X_corr = X_clean + (scale * base_Z).astype(np.float32)

    # 2. Numerical Jitter (Monotonic scaling of base uniform draw U)
    elif perturbation_type == "numerical_jitter":
        scale = cfg["jitter_scales"][severity]
        base_U = rng.uniform(low=-1.0, high=1.0, size=(n_samples, n_features))
        X_corr = X_clean + (scale * base_U).astype(np.float32)

    # 3. Explicit Simulated Missingness (Nested boolean masks)
    elif perturbation_type == "simulated_missingness":
        rate = cfg["missing_rates"][severity]
        # Common uniform draw ensures M_low <= M_medium <= M_high
        base_rand = rng.uniform(0.0, 1.0, size=(n_samples, n_features))
        mask = base_rand < rate
        X_corr[mask] = cfg["missing_fill_value"]

    # 4. Mean-Value Replacement (Empirical mean substitution, distinct from missingness)
    elif perturbation_type == "mean_value_replacement":
        rate = cfg["mean_replace_rates"][severity]
        base_rand = rng.uniform(0.0, 1.0, size=(n_samples, n_features))
        mask = base_rand < rate

        if empirical_column_means is not None:
            col_means = np.asarray(empirical_column_means, dtype=np.float32)
            if len(col_means) != n_features:
                raise ValueError(f"empirical_column_means length {len(col_means)} != n_features {n_features}")
        else:
            col_means = np.mean(X_clean, axis=0)

        for col_idx in range(n_features):
            col_mask = mask[:, col_idx]
            X_corr[col_mask, col_idx] = col_means[col_idx]

    # 5. Targeted Measurement Noise (Resolved dynamically by feature name)
    elif perturbation_type == "targeted_measurement_noise":
        f_names = feature_names or DEFAULT_FEATURE_NAMES
        targets = targeted_features or DEFAULT_TARGETED_BIOMARKERS

        target_indices = []
        for t_name in targets:
            if t_name not in f_names:
                raise ValueError(
                    f"Target feature '{t_name}' not found in feature_names: {f_names}. "
                    f"Cannot target unrecognised feature."
                )
            target_indices.append(f_names.index(t_name))

        scale = cfg["gaussian_scales"][severity] * cfg["targeted_noise_multiplier"]
        base_Z = rng.normal(loc=0.0, scale=1.0, size=(n_samples, len(target_indices)))

        for i, col_idx in enumerate(target_indices):
            X_corr[:, col_idx] += (scale * base_Z[:, i]).astype(np.float32)

    else:
        raise ValueError(
            f"Unknown perturbation type '{perturbation_type}'. Supported types: "
            f"['gaussian_noise', 'numerical_jitter', 'simulated_missingness', "
            f"'mean_value_replacement', 'targeted_measurement_noise']"
        )

    return X_corr.astype(np.float32)


def _compute_replicate_statistics(values: List[Optional[float]], confidence: float = 0.95) -> Dict[str, Optional[float]]:
    """Calculates mean, std, and two-tailed Student-t confidence interval across replicates."""
    clean_vals = [v for v in values if v is not None and np.isfinite(v)]
    n = len(clean_vals)
    if n == 0:
        return {"mean": None, "std": None, "ci_lower": None, "ci_upper": None}
    mean = float(np.mean(clean_vals))
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci_lower": mean, "ci_upper": mean}

    std = float(np.std(clean_vals, ddof=1))
    t_crit = stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1)
    margin = float(t_crit * (std / np.sqrt(n)))
    return {
        "mean": mean,
        "std": std,
        "ci_lower": mean - margin,
        "ci_upper": mean + margin,
    }


def evaluate_model_robustness(
    models: Dict[str, nn.Module],
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: Optional[List[str]] = None,
    perturbation_types: Optional[List[str]] = None,
    severities: Optional[List[str]] = None,
    corruption_seeds: Optional[List[int]] = None,
    targeted_features: Optional[List[str]] = None,
    device: str = "cpu",
    output_dir: str = "outputs",
    experiment_id: Optional[str] = None,
    model_training_seed: int = 42,
    extract_gate_adaptation: bool = True,
) -> Dict[str, Any]:
    """
    Executes a comprehensive, reproducible robustness audit comparing model degradation
    under controlled perturbations across multiple corruption seeds.

    Guarantees:
    - Competing models receive identical corrupted tensors within each seed replicate.
    - Evaluates full metric suite (Acc, F1, ROC-AUC, PR-AUC, ECE, MCE, Brier) via compute_all_metrics().
    - Computes absolute and relative performance degradations with replicate confidence intervals.
    - Analyzes AFON internal gate shifts (S, W, R, T) where supported.
    - Preserves and restores model device and training modes.
    - Saves machine-readable JSON reports and un-clipped publication figures.
    """
    X_arr, y_arr = _validate_inputs(X_test, y_test)
    f_names = feature_names or DEFAULT_FEATURE_NAMES
    t_features = targeted_features or DEFAULT_TARGETED_BIOMARKERS

    # Validate feature names length
    if len(f_names) != X_arr.shape[1]:
        raise ValueError(f"feature_names length {len(f_names)} does not match X dimension {X_arr.shape[1]}.")

    p_types = perturbation_types or [
        "gaussian_noise",
        "numerical_jitter",
        "simulated_missingness",
        "mean_value_replacement",
        "targeted_measurement_noise",
    ]
    sevs = severities or ["low", "medium", "high"]
    c_seeds = corruption_seeds or [42, 123, 456]

    # Save original model states
    dev = torch.device(device)
    orig_modes: Dict[str, bool] = {}
    orig_devices: Dict[str, torch.device] = {}

    for name, m in models.items():
        orig_modes[name] = m.training
        params = list(m.parameters())
        orig_devices[name] = params[0].device if params else dev
        m.to(dev)
        m.eval()

    try:
        exp_dir = resolve_robustness_dir(base_dir=output_dir, experiment_id=experiment_id)
        fig_dir = exp_dir / "figures"
        rep_dir = exp_dir / "reports"

        results: Dict[str, Any] = {
            "metadata": {
                "experiment_id": exp_dir.name,
                "timestamp": datetime.now().isoformat(),
                "model_training_seed": model_training_seed,
                "corruption_seeds": c_seeds,
                "perturbation_types": p_types,
                "severities": sevs,
                "feature_names": f_names,
                "targeted_features": t_features,
                "total_test_samples": len(X_arr),
                "device": str(dev),
            },
            "clean_baseline": {},
            "replicate_results": {},
            "aggregated_results": {},
            "gate_adaptation_analysis": {},
            "scientific_disclaimer": SCIENTIFIC_DISCLAIMER,
        }

        # 1. Clean Baseline Evaluation
        clean_ds = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
        clean_loader = DataLoader(clean_ds, batch_size=32, shuffle=False)

        clean_metrics: Dict[str, Dict[str, Any]] = {}
        clean_diagnostics: Dict[str, Any] = {}

        with torch.no_grad():
            for m_name, model in models.items():
                probs_list = []
                for X_b, _ in clean_loader:
                    X_b = X_b.to(dev)
                    out = model(X_b)
                    if isinstance(out, tuple):
                        out = out[0]
                    probs_list.extend(torch.sigmoid(out).cpu().numpy().flatten())
                y_prob = np.array(probs_list)
                clean_metrics[m_name] = compute_all_metrics(y_arr, y_prob, round_digits=None)

                # Extract clean AFON gate diagnostics if supported
                if extract_gate_adaptation:
                    try:
                        clean_diagnostics[m_name] = extract_afon_diagnostics(model, clean_loader, device=device)
                    except Exception as exc:
                        logger.debug("Model %s does not support diagnostic extraction: %s", m_name, exc)

        results["clean_baseline"] = clean_metrics

        # 2. Perturbation Experiments across Multiple Seeds
        # Structure: p_type -> sev -> model -> {metric -> [values across seeds]}
        metric_accumulators: Dict[str, Dict[str, Dict[str, Dict[str, List[Any]]]]] = {
            pt: {
                sv: {
                    mn: {
                        "accuracy": [],
                        "f1_score": [],
                        "roc_auc": [],
                        "pr_auc": [],
                        "ece": [],
                        "brier_score": [],
                        "f1_delta": [],
                        "auc_delta": [],
                        "relative_f1_degradation": [],
                        "relative_auc_degradation": [],
                    }
                    for mn in models.keys()
                }
                for sv in sevs
            }
            for pt in p_types
        }

        records_for_plotting: List[Dict[str, Any]] = []

        # Iterate over corruption seeds
        for c_seed in c_seeds:
            seed_key = f"seed_{c_seed}"
            results["replicate_results"][seed_key] = {}

            for p_type in p_types:
                results["replicate_results"][seed_key][p_type] = {}

                for sev in sevs:
                    # Generate identical corrupted input shared across all models
                    X_corr = corrupt_features(
                        X=X_arr,
                        perturbation_type=p_type,
                        severity=sev,
                        random_seed=c_seed,
                        feature_names=f_names,
                        targeted_features=t_features,
                    )

                    pert_ds = TensorDataset(torch.from_numpy(X_corr), torch.from_numpy(y_arr))
                    pert_loader = DataLoader(pert_ds, batch_size=32, shuffle=False)

                    results["replicate_results"][seed_key][p_type][sev] = {}

                    with torch.no_grad():
                        for m_name, model in models.items():
                            probs_list = []
                            for X_b, _ in pert_loader:
                                X_b = X_b.to(dev)
                                out = model(X_b)
                                if isinstance(out, tuple):
                                    out = out[0]
                                probs_list.extend(torch.sigmoid(out).cpu().numpy().flatten())

                            y_prob_corr = np.array(probs_list)
                            m_pert = compute_all_metrics(y_arr, y_prob_corr, round_digits=None)

                            c_f1 = clean_metrics[m_name]["f1_score"]
                            c_auc = clean_metrics[m_name]["roc_auc"]

                            f1_delta = m_pert["f1_score"] - c_f1
                            auc_delta = (m_pert["roc_auc"] - c_auc) if (m_pert["roc_auc"] is not None and c_auc is not None) else None

                            rel_f1_deg = (c_f1 - m_pert["f1_score"]) / c_f1 if c_f1 > 1e-6 else 0.0
                            rel_auc_deg = ((c_auc - m_pert["roc_auc"]) / c_auc) if (c_auc is not None and m_pert["roc_auc"] is not None and c_auc > 1e-6) else None

                            # Store replicate result
                            results["replicate_results"][seed_key][p_type][sev][m_name] = {
                                "metrics": m_pert,
                                "f1_delta": f1_delta,
                                "auc_delta": auc_delta,
                                "relative_f1_degradation": rel_f1_deg,
                                "relative_auc_degradation": rel_auc_deg,
                            }

                            # Accumulate across seeds
                            accs = metric_accumulators[p_type][sev][m_name]
                            accs["accuracy"].append(m_pert["accuracy"])
                            accs["f1_score"].append(m_pert["f1_score"])
                            accs["roc_auc"].append(m_pert["roc_auc"])
                            accs["pr_auc"].append(m_pert["pr_auc"])
                            accs["ece"].append(m_pert["ece"])
                            accs["brier_score"].append(m_pert["brier_score"])
                            accs["f1_delta"].append(f1_delta)
                            accs["auc_delta"].append(auc_delta)
                            accs["relative_f1_degradation"].append(rel_f1_deg)
                            accs["relative_auc_degradation"].append(rel_auc_deg)

                            records_for_plotting.append({
                                "Model": m_name,
                                "Perturbation": p_type.replace("_", " ").title(),
                                "Severity": sev.capitalize(),
                                "Corruption Seed": c_seed,
                                "F1-Score": m_pert["f1_score"],
                                "ROC-AUC": m_pert["roc_auc"],
                                "ECE": m_pert["ece"],
                                "Brier Score": m_pert["brier_score"],
                                "F1 Degradation": f1_delta,
                                "AUC Degradation": auc_delta,
                            })

        # 3. Calculate Aggregate Statistics across Corruption Seeds
        for p_type in p_types:
            results["aggregated_results"][p_type] = {}
            for sev in sevs:
                results["aggregated_results"][p_type][sev] = {}
                for m_name in models.keys():
                    accs = metric_accumulators[p_type][sev][m_name]
                    results["aggregated_results"][p_type][sev][m_name] = {
                        metric: _compute_replicate_statistics(vals)
                        for metric, vals in accs.items()
                    }

        # 4. AFON Gate Adaptation Profiling under Corruption
        if extract_gate_adaptation and clean_diagnostics:
            gate_shift_results: Dict[str, Any] = {}
            # Evaluate gate shift under High severity Gaussian noise using the first corruption seed
            ref_seed = c_seeds[0]
            X_high_gauss = corrupt_features(
                X=X_arr,
                perturbation_type="gaussian_noise",
                severity="high",
                random_seed=ref_seed,
                feature_names=f_names,
            )
            high_pert_loader = DataLoader(
                TensorDataset(torch.from_numpy(X_high_gauss), torch.from_numpy(y_arr)),
                batch_size=32,
                shuffle=False,
            )

            for m_name in clean_diagnostics.keys():
                try:
                    c_diag = clean_diagnostics[m_name]
                    p_diag = extract_afon_diagnostics(models[m_name], high_pert_loader, device=device)

                    s_clean = c_diag.get("selection_gates")
                    s_pert = p_diag.get("selection_gates")

                    if s_clean is not None and s_pert is not None:
                        # Mean across samples
                        mean_s_clean = np.mean(s_clean, axis=0)
                        mean_s_pert = np.mean(s_pert, axis=0)
                        delta_s = mean_s_pert - mean_s_clean

                        # If 3D [T, D], average over tokens or channels
                        if delta_s.ndim == 2:
                            token_delta = delta_s.mean(axis=1)    # [T]
                            channel_delta = delta_s.mean(axis=0)  # [D]
                            shift_info = {
                                "token_level_shift": [float(v) for v in token_delta],
                                "channel_level_shift": [float(v) for v in channel_delta],
                                "mean_absolute_shift": float(np.mean(np.abs(delta_s))),
                            }
                        else:
                            shift_info = {
                                "channel_level_shift": [float(v) for v in delta_s],
                                "mean_absolute_shift": float(np.mean(np.abs(delta_s))),
                            }

                        gate_shift_results[m_name] = shift_info
                except Exception as exc:
                    logger.debug("Failed to extract gate adaptation for %s: %s", m_name, exc)

            results["gate_adaptation_analysis"] = {
                "evaluation_condition": "gaussian_noise_high_severity",
                "reference_seed": ref_seed,
                "model_gate_shifts": gate_shift_results,
                "adaptation_disclaimer": (
                    "A shift in gate activations under corruption indicates gradient sensitivity to perturbed inputs. "
                    "However, gate shift alone does not constitute evidence of successful adaptation unless accompanied "
                    "by demonstrable resilience in predictive F1/ROC-AUC and well-calibrated probabilities."
                ),
            }

        # 5. Export JSON Report
        report_file = rep_dir / "robustness_report.json"
        with open(report_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

        # 6. Generate Publication-Quality Visualizations
        df_all = pd.DataFrame(records_for_plotting)
        sns.set_theme(style="whitegrid")
        palette = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e"]

        # Append Clean baseline to plot dataframe for complete trajectory (Clean -> Low -> Medium -> High)
        clean_plot_rows: List[Dict[str, Any]] = []
        for m_name, c_m in clean_metrics.items():
            for p_type in p_types:
                clean_plot_rows.append({
                    "Model": m_name,
                    "Perturbation": p_type.replace("_", " ").title(),
                    "Severity": "Clean",
                    "Corruption Seed": c_seeds[0],
                    "F1-Score": c_m["f1_score"],
                    "ROC-AUC": c_m["roc_auc"],
                    "ECE": c_m["ece"],
                    "Brier Score": c_m["brier_score"],
                    "F1 Degradation": 0.0,
                    "AUC Degradation": 0.0,
                })

        df_trajectory = pd.concat([pd.DataFrame(clean_plot_rows), df_all], ignore_index=True)
        severity_order = ["Clean", "Low", "Medium", "High"]
        df_trajectory["Severity"] = pd.Categorical(df_trajectory["Severity"], categories=severity_order, ordered=True)

        # Figure 1: Performance Trajectory across Noise Severities (Gaussian Noise)
        df_gauss = df_trajectory[df_trajectory["Perturbation"] == "Gaussian Noise"].sort_values("Severity")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)

        # F1 Trajectory
        sns.lineplot(
            data=df_gauss,
            x="Severity",
            y="F1-Score",
            hue="Model",
            marker="o",
            linewidth=2,
            palette=palette[:len(models)],
            errorbar="sd",
            ax=axes[0],
        )
        axes[0].set_title("F1-Score Trajectory under Gaussian Noise", fontsize=11, weight="bold")
        axes[0].set_ylabel("F1-Score", fontsize=10)
        axes[0].set_xlabel("Severity Level", fontsize=10)
        # Dynamic un-clipped limits
        f1_vals = df_gauss["F1-Score"].dropna()
        if not f1_vals.empty:
            axes[0].set_ylim(max(0.0, float(f1_vals.min()) - 0.08), min(1.05, float(f1_vals.max()) + 0.08))

        # ROC-AUC Trajectory
        df_gauss_auc = df_gauss.dropna(subset=["ROC-AUC"])
        if not df_gauss_auc.empty:
            sns.lineplot(
                data=df_gauss_auc,
                x="Severity",
                y="ROC-AUC",
                hue="Model",
                marker="s",
                linewidth=2,
                palette=palette[:len(models)],
                errorbar="sd",
                ax=axes[1],
            )
            axes[1].set_title("ROC-AUC Trajectory under Gaussian Noise", fontsize=11, weight="bold")
            axes[1].set_ylabel("ROC-AUC", fontsize=10)
            axes[1].set_xlabel("Severity Level", fontsize=10)
            auc_vals = df_gauss_auc["ROC-AUC"]
            axes[1].set_ylim(max(0.4, float(auc_vals.min()) - 0.08), min(1.05, float(auc_vals.max()) + 0.08))

        plt.suptitle("Model Performance Degradation Trajectories (Mean +/- Seed Std)", fontsize=13, weight="bold", y=1.02)
        plt.tight_layout()
        fig.savefig(fig_dir / "robustness_performance_trajectories.png", bbox_inches="tight")
        plt.close(fig)

        # Figure 2: F1 Degradation Bar Chart at High Severity across all Perturbations
        df_high = df_all[df_all["Severity"] == "High"]
        fig, ax = plt.subplots(figsize=(11, 5), dpi=300)
        sns.barplot(
            data=df_high,
            x="Perturbation",
            y="F1 Degradation",
            hue="Model",
            palette=palette[:len(models)],
            edgecolor="black",
            linewidth=1.1,
            errorbar="sd",
            capsize=0.1,
            ax=ax,
        )
        ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
        ax.set_title("Performance Degradation (Delta F1) under High Severity Perturbations", fontsize=12, weight="bold", pad=12)
        ax.set_ylabel("Delta F1 (Corrupted - Clean)", fontsize=10)
        ax.set_xlabel("Perturbation Modality", fontsize=10)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        # Dynamic limits
        deg_vals = df_high["F1 Degradation"].dropna()
        if not deg_vals.empty:
            ax.set_ylim(float(deg_vals.min()) - 0.08, max(0.05, float(deg_vals.max()) + 0.08))
        plt.tight_layout()
        fig.savefig(fig_dir / "robustness_f1_degradation.png", bbox_inches="tight")
        plt.close(fig)

        # Figure 3: Calibration Stability (ECE) under Corruption
        fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
        sns.lineplot(
            data=df_trajectory[df_trajectory["Perturbation"] == "Gaussian Noise"],
            x="Severity",
            y="ECE",
            hue="Model",
            marker="^",
            linewidth=2,
            palette=palette[:len(models)],
            errorbar="sd",
            ax=ax,
        )
        ax.set_title("Probability Calibration (ECE) Degradation under Gaussian Noise", fontsize=12, weight="bold", pad=12)
        ax.set_ylabel("Expected Calibration Error (ECE)", fontsize=10)
        ax.set_xlabel("Severity Level", fontsize=10)
        plt.tight_layout()
        fig.savefig(fig_dir / "robustness_calibration_under_corruption.png")
        plt.close(fig)

        # Figure 4: AFON Gate Adaptation Shifts (if available)
        if extract_gate_adaptation and results.get("gate_adaptation_analysis", {}).get("model_gate_shifts"):
            shifts_data = results["gate_adaptation_analysis"]["model_gate_shifts"]
            shift_rows = []
            for m_name, s_info in shifts_data.items():
                ch_shifts = s_info.get("channel_level_shift", [])
                for idx_ch, val in enumerate(ch_shifts[:16]):
                    shift_rows.append({
                        "Model": m_name,
                        "Channel": f"Ch_{idx_ch+1}",
                        "Delta Selection Gate": val,
                    })

            if shift_rows:
                df_shift = pd.DataFrame(shift_rows)
                fig, ax = plt.subplots(figsize=(11, 4.8), dpi=300)
                sns.barplot(
                    data=df_shift,
                    x="Channel",
                    y="Delta Selection Gate",
                    hue="Model",
                    palette=palette[:len(shifts_data)],
                    edgecolor="black",
                    linewidth=0.8,
                    ax=ax,
                )
                ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
                ax.set_title("AFON Internal Gate Adaptation Shifts (Corrupted - Clean)", fontsize=12, weight="bold", pad=12)
                ax.set_ylabel("Delta Selection (S) Activation", fontsize=10)
                plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
                plt.tight_layout()
                fig.savefig(fig_dir / "afon_gate_adaptation_under_corruption.png", bbox_inches="tight")
                plt.close(fig)

        logger.info("Robustness evaluation complete. Results saved to %s", exp_dir)
        return results

    finally:
        # Strictly restore original model states and devices
        for name, m in models.items():
            m.to(orig_devices[name])
            m.train(orig_modes[name])


__all__ = [
    "corrupt_features",
    "evaluate_model_robustness",
    "resolve_robustness_dir",
    "DEFAULT_FEATURE_NAMES",
    "DEFAULT_TARGETED_BIOMARKERS",
]
