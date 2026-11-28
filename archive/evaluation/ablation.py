"""
Ablation Study Module for AFON-TAB.

Scientific Methodology & Investigation:
----------------------------------------
Systematically evaluates the marginal contribution of each internal AFON mechanism:
1. Full AFON (All mechanisms enabled: S=1, W=1, T=1, R=1)
2. Without Feature Selection (S)
3. Without Feature Weighting (W)
4. Without Reliability Modulation (R)
5. Without Feature Transformation (T)
6. Standard Un-augmented Baseline

Scientific Principles:
- Marginal Contribution Analysis: Quantifies empirical performance drop when each
  component is individually excised (Delta_drop = Full - Ablated).
- Complexity vs. Performance Trade-off: Quantifies parameter count and model size
  reduction (e.g. excising Transformation T removes the non-linear MLP branch).
- Architectural Universality: Supports MLP AFON, Scenario A (External AFON), and
  Scenario B (Internal Transformer AFON).
- Multi-Seed Statistical Rigor: Supports single-seed and multi-seed evaluations with
  Student-t 95% confidence intervals and standard deviations.
- Strict Data Integrity: Validates non-shuffled test loaders, verifies label alignment,
  and rejects empty datasets.
- Reproducibility & Output Isolation: Saves isolated experiment directories preventing
  silent overwriting of historical results.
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
from torch.utils.data import DataLoader, RandomSampler

from models.mlp_afon import MLPAFON
from models.mlp_baseline import MLPBaseline
from models.tabular_transformer import TabularTransformer
from models.transformer_afon import TransformerAFON
from models.scenario_a_transformer import ExternalAFONTransformer
from training.trainer import Trainer

try:
    from .metrics import compute_all_metrics
except ImportError:
    from evaluation.metrics import compute_all_metrics

logger = logging.getLogger(__name__)

SCIENTIFIC_DISCLAIMER = (
    "Ablation performance deltas quantify empirical mechanism contribution on the tested dataset partition "
    "under specified hyperparameters. They do not constitute axiomatic proof of universal component necessity "
    "across all tabular domains or unobserved tasks."
)


def _safe_to_markdown(df: pd.DataFrame, filepath: Path) -> None:
    """Safely exports a pandas DataFrame to Markdown format."""
    try:
        df.to_markdown(str(filepath), index=False)
    except Exception:
        headers = list(df.columns)
        lines = ["| " + " | ".join(str(h) for h in headers) + " |"]
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def resolve_ablation_dir(base_dir: Union[str, Path] = "outputs", experiment_id: Optional[str] = None) -> Path:
    """Creates a unique, non-overwriting directory for ablation outputs."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    if experiment_id:
        folder_name = experiment_id
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"ablation_{timestamp}"

    exp_dir = base / folder_name
    counter = 1
    while exp_dir.exists() and any(exp_dir.iterdir()):
        exp_dir = base / f"{folder_name}_{counter}"
        counter += 1

    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "figures").mkdir(parents=True, exist_ok=True)
    (exp_dir / "reports").mkdir(parents=True, exist_ok=True)
    return exp_dir


def validate_ablation_dataloaders(
    test_loader: DataLoader,
    y_test: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Validates DataLoader configurations and extracts ground-truth test labels.
    Rejects shuffled test DataLoaders, empty datasets, and mismatched label arrays.
    """
    if test_loader is None:
        raise ValueError("test_loader cannot be None.")

    sampler = getattr(test_loader, "sampler", None)
    if isinstance(sampler, RandomSampler):
        raise ValueError(
            "Data integrity violation: test_loader has shuffle=True (RandomSampler detected). "
            "Ablation evaluation requires a deterministic, un-shuffled DataLoader (shuffle=False)."
        )

    if hasattr(test_loader, "dataset") and test_loader.dataset is not None:
        if len(test_loader.dataset) == 0:
            raise ValueError("Test dataset is empty. Cannot evaluate ablation models.")

    collected_labels: List[np.ndarray] = []
    for batch_idx, batch in enumerate(test_loader):
        if not isinstance(batch, (list, tuple)) or len(batch) < 2:
            raise ValueError(f"Batch {batch_idx} does not contain a (features, targets) pair.")
        _, y_b = batch[0], batch[1]
        collected_labels.append(y_b.cpu().numpy().flatten())

    if not collected_labels:
        raise ValueError("Test DataLoader yielded 0 samples.")

    y_collected = np.concatenate(collected_labels).astype(int)

    if y_test is not None:
        y_test_arr = np.asarray(y_test).flatten().astype(int)
        if len(y_test_arr) != len(y_collected):
            raise ValueError(
                f"Data integrity mismatch: Separately supplied y_test has length {len(y_test_arr)}, "
                f"but test_loader yielded {len(y_collected)} samples."
            )
        if not np.array_equal(y_collected, y_test_arr):
            raise ValueError("Data integrity mismatch: test_loader labels do not match supplied y_test array.")

    return y_collected


def build_ablation_model(
    architecture_type: str,
    cfg: Dict[str, Any],
    input_dim: int = 8,
    hidden_dim_1: int = 32,
    hidden_dim_2: int = 16,
    embed_dim: int = 32,
    num_heads: int = 4,
    depth: int = 2,
    ffn_multiplier: int = 2,
    dropout: float = 0.2,
    afon_dropout: float = 0.1,
) -> nn.Module:
    """
    Factory function to instantiate models corresponding to specific ablation configurations.
    """
    is_baseline = cfg.get("is_baseline", False)
    arch = architecture_type.lower()

    if arch == "mlp":
        if is_baseline:
            return MLPBaseline(
                input_dim=input_dim,
                hidden_dim_1=hidden_dim_1,
                hidden_dim_2=hidden_dim_2,
                dropout=dropout,
            )
        else:
            return MLPAFON(
                input_dim=input_dim,
                hidden_dim_1=hidden_dim_1,
                hidden_dim_2=hidden_dim_2,
                dropout=dropout,
                afon_dropout=afon_dropout,
                use_selection=cfg["use_selection"],
                use_weighting=cfg["use_weighting"],
                use_transformation=cfg["use_transformation"],
                use_reliability=cfg["use_reliability"],
            )

    elif arch in ("scenario_a", "external_transformer"):
        if is_baseline:
            return TabularTransformer(
                input_dim=input_dim,
                embed_dim=embed_dim,
                num_heads=num_heads,
                depth=depth,
                ffn_multiplier=ffn_multiplier,
                dropout=dropout,
            )
        else:
            return ExternalAFONTransformer(
                input_dim=input_dim,
                embed_dim=embed_dim,
                num_heads=num_heads,
                depth=depth,
                ffn_multiplier=ffn_multiplier,
                dropout=dropout,
                afon_dropout=afon_dropout,
                use_selection=cfg["use_selection"],
                use_weighting=cfg["use_weighting"],
                use_transformation=cfg["use_transformation"],
                use_reliability=cfg["use_reliability"],
            )

    elif arch in ("scenario_b", "internal_transformer"):
        if is_baseline:
            return TabularTransformer(
                input_dim=input_dim,
                embed_dim=embed_dim,
                num_heads=num_heads,
                depth=depth,
                ffn_multiplier=ffn_multiplier,
                dropout=dropout,
            )
        else:
            return TransformerAFON(
                input_dim=input_dim,
                embed_dim=embed_dim,
                num_heads=num_heads,
                depth=depth,
                ffn_multiplier=ffn_multiplier,
                dropout=dropout,
                afon_dropout=afon_dropout,
                use_selection=cfg["use_selection"],
                use_weighting=cfg["use_weighting"],
                use_transformation=cfg["use_transformation"],
                use_reliability=cfg["use_reliability"],
            )
    else:
        raise ValueError(f"Unknown architecture_type '{architecture_type}'. Expected 'mlp', 'scenario_a', or 'scenario_b'.")


def _compute_replicate_ci(values: List[Optional[float]], confidence: float = 0.95) -> Dict[str, Optional[float]]:
    """Calculates mean, standard deviation, and Student-t 95% confidence intervals across seeds."""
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


def run_ablation_study(
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    y_test: Optional[np.ndarray] = None,
    random_seed: int = 42,
    seeds: Optional[List[int]] = None,
    architecture_type: str = "mlp",
    input_dim: int = 8,
    hidden_dim_1: int = 32,
    hidden_dim_2: int = 16,
    embed_dim: int = 32,
    num_heads: int = 4,
    depth: int = 2,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-4,
    max_epochs: int = 100,
    patience: int = 15,
    device: str = "cpu",
    output_dir: str = "outputs",
    experiment_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Trains and evaluates all 6 ablation configurations under identical hyperparameter conditions.

    Evaluated Configurations:
    1. Full AFON (All mechanisms enabled: S, W, T, R)
    2. w/o Selection (S)
    3. w/o Weighting (W)
    4. w/o Reliability (R)
    5. w/o Transformation (T)
    6. Baseline (Un-augmented baseline architecture)

    Returns:
        Structured dictionary containing:
        - clean baseline & variant metrics (full precision)
        - marginal contribution deltas (Delta_drop for S, W, R, T)
        - complexity metrics (parameters, model size)
        - multi-seed confidence intervals (if multiple seeds provided)
        - publication-quality figures and markdown summary tables
    """
    dev = torch.device(device)
    y_clean = validate_ablation_dataloaders(test_loader=test_loader, y_test=y_test)
    eval_seeds = seeds if seeds is not None else [random_seed]

    exp_dir = resolve_ablation_dir(base_dir=output_dir, experiment_id=experiment_id)
    fig_dir = exp_dir / "figures"
    rep_dir = exp_dir / "reports"

    ablation_configs = [
        {
            "name": "Full AFON",
            "is_baseline": False,
            "use_selection": True,
            "use_weighting": True,
            "use_transformation": True,
            "use_reliability": True,
        },
        {
            "name": "w/o Selection (S)",
            "is_baseline": False,
            "use_selection": False,
            "use_weighting": True,
            "use_transformation": True,
            "use_reliability": True,
        },
        {
            "name": "w/o Weighting (W)",
            "is_baseline": False,
            "use_selection": True,
            "use_weighting": False,
            "use_transformation": True,
            "use_reliability": True,
        },
        {
            "name": "w/o Reliability (R)",
            "is_baseline": False,
            "use_selection": True,
            "use_weighting": True,
            "use_transformation": True,
            "use_reliability": False,
        },
        {
            "name": "w/o Transformation (T)",
            "is_baseline": False,
            "use_selection": True,
            "use_weighting": True,
            "use_transformation": False,
            "use_reliability": True,
        },
        {
            "name": "Baseline",
            "is_baseline": True,
        },
    ]

    results: Dict[str, Any] = {
        "metadata": {
            "experiment_id": exp_dir.name,
            "timestamp": datetime.now().isoformat(),
            "architecture_type": architecture_type,
            "seeds_evaluated": eval_seeds,
            "input_dim": input_dim,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
            "device": str(dev),
        },
        "variant_results": {},
        "marginal_contributions": {},
        "complexity_metrics": {},
        "scientific_disclaimer": SCIENTIFIC_DISCLAIMER,
    }

    # Tracking across seeds
    # variant -> metric -> [seed_0_val, seed_1_val, ...]
    variant_seed_metrics: Dict[str, Dict[str, List[Any]]] = {
        cfg["name"]: {
            "accuracy": [],
            "precision": [],
            "recall": [],
            "specificity": [],
            "f1_score": [],
            "roc_auc": [],
            "pr_auc": [],
            "brier_score": [],
            "ece": [],
            "mce": [],
        }
        for cfg in ablation_configs
    }

    complexity_records: Dict[str, Dict[str, Any]] = {}
    summary_table_rows: List[Dict[str, Any]] = []

    for seed_idx, current_seed in enumerate(eval_seeds):
        logger.info("=== Running Ablation Seed %d (%d/%d) ===", current_seed, seed_idx + 1, len(eval_seeds))
        torch.manual_seed(current_seed)
        np.random.seed(current_seed)

        for cfg in ablation_configs:
            name = cfg["name"]
            logger.info("Training Ablation Variant: %s (Seed %d)", name, current_seed)

            model = build_ablation_model(
                architecture_type=architecture_type,
                cfg=cfg,
                input_dim=input_dim,
                hidden_dim_1=hidden_dim_1,
                hidden_dim_2=hidden_dim_2,
                embed_dim=embed_dim,
                num_heads=num_heads,
                depth=depth,
            )

            # Record complexity once
            if name not in complexity_records:
                trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
                total_p = sum(p.numel() for p in model.parameters())
                param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
                complexity_records[name] = {
                    "trainable_parameters": trainable_p,
                    "total_parameters": total_p,
                    "model_size_bytes": param_bytes,
                    "model_size_kb": round(param_bytes / 1024.0, 2),
                }

            trainer = Trainer(
                model=model,
                device=device,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                model_name=f"ablation_{name.replace(' ', '_').replace('/', '_')}_s{current_seed}",
            )

            trainer.fit(
                train_loader=train_loader,
                val_loader=val_loader,
                max_epochs=max_epochs,
                early_stopping_patience=patience,
            )

            test_probs = trainer.predict_proba(test_loader)
            metrics = compute_all_metrics(y_clean, test_probs, round_digits=None)

            # Accumulate metrics
            variant_seed_metrics[name]["accuracy"].append(metrics["accuracy"])
            variant_seed_metrics[name]["precision"].append(metrics["precision"])
            variant_seed_metrics[name]["recall"].append(metrics["recall"])
            variant_seed_metrics[name]["specificity"].append(metrics["specificity"])
            variant_seed_metrics[name]["f1_score"].append(metrics["f1_score"])
            variant_seed_metrics[name]["roc_auc"].append(metrics["roc_auc"])
            variant_seed_metrics[name]["pr_auc"].append(metrics["pr_auc"])
            variant_seed_metrics[name]["brier_score"].append(metrics["brier_score"])
            variant_seed_metrics[name]["ece"].append(metrics["ece"])
            variant_seed_metrics[name]["mce"].append(metrics["maximum_calibration_error"])

            # Store first seed as canonical reference in results
            if seed_idx == 0:
                results["variant_results"][name] = metrics

    results["complexity_metrics"] = complexity_records

    # 1. Synthesize multi-seed summary statistics
    for cfg in ablation_configs:
        name = cfg["name"]
        seed_m = variant_seed_metrics[name]
        f1_stats = _compute_replicate_ci(seed_m["f1_score"])
        auc_stats = _compute_replicate_ci(seed_m["roc_auc"])
        ece_stats = _compute_replicate_ci(seed_m["ece"])
        acc_stats = _compute_replicate_ci(seed_m["accuracy"])

        comp = complexity_records[name]

        summary_table_rows.append({
            "Variant": name,
            "Accuracy": acc_stats["mean"],
            "Accuracy Std": acc_stats["std"],
            "F1-Score": f1_stats["mean"],
            "F1 Std": f1_stats["std"],
            "ROC-AUC": auc_stats["mean"],
            "ROC-AUC Std": auc_stats["std"],
            "ECE": ece_stats["mean"],
            "Trainable Params": comp["trainable_parameters"],
            "Size (KB)": comp["model_size_kb"],
        })

    df_summary = pd.DataFrame(summary_table_rows)

    # 2. Compute Marginal Contribution of each component (Full AFON - w/o Component)
    # Delta_drop > 0 indicates that removing the component caused performance degradation (i.e. component contributed positively)
    full_f1 = df_summary.loc[df_summary["Variant"] == "Full AFON", "F1-Score"].values[0]
    full_auc = df_summary.loc[df_summary["Variant"] == "Full AFON", "ROC-AUC"].values[0]
    full_ece = df_summary.loc[df_summary["Variant"] == "Full AFON", "ECE"].values[0]

    base_f1 = df_summary.loc[df_summary["Variant"] == "Baseline", "F1-Score"].values[0]
    base_auc = df_summary.loc[df_summary["Variant"] == "Baseline", "ROC-AUC"].values[0]
    base_ece = df_summary.loc[df_summary["Variant"] == "Baseline", "ECE"].values[0]

    marginal_drops = {}
    components = [
        ("Selection (S)", "w/o Selection (S)"),
        ("Weighting (W)", "w/o Weighting (W)"),
        ("Reliability (R)", "w/o Reliability (R)"),
        ("Transformation (T)", "w/o Transformation (T)"),
    ]

    for comp_label, variant_name in components:
        row = df_summary[df_summary["Variant"] == variant_name]
        if not row.empty:
            v_f1 = row["F1-Score"].values[0]
            v_auc = row["ROC-AUC"].values[0]
            v_ece = row["ECE"].values[0]

            f1_drop = full_f1 - v_f1 if (full_f1 is not None and v_f1 is not None) else None
            auc_drop = full_auc - v_auc if (full_auc is not None and v_auc is not None) else None
            ece_delta = v_ece - full_ece if (v_ece is not None and full_ece is not None) else None  # Positive = calibration worsened when removed

            marginal_drops[comp_label] = {
                "f1_drop": f1_drop,
                "auc_drop": auc_drop,
                "ece_delta": ece_delta,
                "interpretation": (
                    f"Removing {comp_label} produced a Delta F1 of {f1_drop:+.4f}."
                    if f1_drop is not None else "Metric undefined."
                ),
            }

    # Gain of Full AFON over baseline
    results["overall_gain_over_baseline"] = {
        "f1_gain": full_f1 - base_f1 if (full_f1 is not None and base_f1 is not None) else None,
        "auc_gain": full_auc - base_auc if (full_auc is not None and base_auc is not None) else None,
        "ece_reduction": base_ece - full_ece if (base_ece is not None and full_ece is not None) else None,
    }
    results["marginal_contributions"] = marginal_drops
    results["aggregated_summary"] = df_summary.to_dict(orient="records")

    # 3. Save JSON and Markdown Reports
    report_file = rep_dir / "ablation_study_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    md_file = rep_dir / "ablation_study_table.md"
    _safe_to_markdown(df_summary, md_file)

    # 4. Generate Publication-Quality Visualizations
    sns.set_theme(style="whitegrid")
    palette = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e"]

    # Figure 1: Multi-Metric Comparison across Variants (F1 & ROC-AUC)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # F1 Bar plot
    sns.barplot(
        data=df_summary,
        x="Variant",
        y="F1-Score",
        palette=palette[:len(ablation_configs)],
        edgecolor="black",
        linewidth=1.1,
        ax=axes[0],
    )
    for p in axes[0].patches:
        h = p.get_height()
        if np.isfinite(h):
            axes[0].annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2.0, h + 0.01), ha="center", va="bottom", fontsize=8, weight="bold")
    f1_min = df_summary["F1-Score"].dropna().min()
    axes[0].set_ylim(max(0.0, float(f1_min) - 0.15) if np.isfinite(f1_min) else 0.0, 1.05)
    axes[0].set_title("Ablation Study: F1-Score Comparison", fontsize=11, weight="bold")
    plt.setp(axes[0].get_xticklabels(), rotation=25, ha="right")

    # ROC-AUC Bar plot
    df_auc = df_summary.dropna(subset=["ROC-AUC"])
    if not df_auc.empty:
        sns.barplot(
            data=df_auc,
            x="Variant",
            y="ROC-AUC",
            palette=palette[:len(ablation_configs)],
            edgecolor="black",
            linewidth=1.1,
            ax=axes[1],
        )
        for p in axes[1].patches:
            h = p.get_height()
            if np.isfinite(h):
                axes[1].annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2.0, h + 0.01), ha="center", va="bottom", fontsize=8, weight="bold")
        auc_min = df_auc["ROC-AUC"].min()
        axes[1].set_ylim(max(0.4, float(auc_min) - 0.1) if np.isfinite(auc_min) else 0.5, 1.05)
        axes[1].set_title("Ablation Study: ROC-AUC Comparison", fontsize=11, weight="bold")
        plt.setp(axes[1].get_xticklabels(), rotation=25, ha="right")

    plt.suptitle(f"AFON Mechanism Ablation Study ({architecture_type.upper()})", fontsize=13, weight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "ablation_study_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Marginal Performance Loss when Removing Each Component (Delta Drop)
    marginal_rows = []
    for c_label, c_info in marginal_drops.items():
        if c_info["f1_drop"] is not None:
            marginal_rows.append({"Component Excised": c_label, "Metric": "Delta F1 Drop", "Performance Loss": c_info["f1_drop"]})
        if c_info["auc_drop"] is not None:
            marginal_rows.append({"Component Excised": c_label, "Metric": "Delta AUC Drop", "Performance Loss": c_info["auc_drop"]})

    if marginal_rows:
        df_marg = pd.DataFrame(marginal_rows)
        fig, ax = plt.subplots(figsize=(9, 4.8), dpi=300)
        sns.barplot(
            data=df_marg,
            x="Component Excised",
            y="Performance Loss",
            hue="Metric",
            palette=["#2b5c8f", "#d95f02"],
            edgecolor="black",
            linewidth=1.0,
            ax=ax,
        )
        ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
        ax.set_title("Marginal Performance Loss upon Excising AFON Mechanisms (Full - Ablated)", fontsize=11, weight="bold", pad=12)
        ax.set_ylabel("Performance Loss (Higher = Component was more critical)", fontsize=10)
        ax.legend(title="Metric", frameon=True)
        plt.tight_layout()
        fig.savefig(fig_dir / "ablation_marginal_contributions.png", bbox_inches="tight")
        plt.close(fig)

    # Figure 3: Parameter Complexity vs. F1 Performance Trade-off
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    for idx, row in df_summary.iterrows():
        p_count = row["Trainable Params"]
        f1_val = row["F1-Score"]
        v_name = row["Variant"]
        c = palette[idx % len(palette)]
        ax.scatter(p_count, f1_val, s=120, color=c, edgecolor="black", linewidth=1.2, label=v_name, zorder=3)
        ax.annotate(v_name, (p_count + 15, f1_val), fontsize=8, weight="bold")

    ax.set_xlabel("Trainable Parameters", fontsize=10)
    ax.set_ylabel("F1-Score", fontsize=10)
    ax.set_title("Architectural Complexity vs. F1-Score Trade-off", fontsize=11, weight="bold", pad=12)
    plt.tight_layout()
    fig.savefig(fig_dir / "ablation_complexity_tradeoff.png", bbox_inches="tight")
    plt.close(fig)

    logger.info("Ablation study complete. Results saved to: %s", exp_dir)
    return results


__all__ = [
    "run_ablation_study",
    "build_ablation_model",
    "validate_ablation_dataloaders",
    "resolve_ablation_dir",
    "SCIENTIFIC_DISCLAIMER",
]
