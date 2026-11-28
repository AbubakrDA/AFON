"""
[LEGACY / DEPRECATED] Repeated Experiments and Statistical Significance Module.

NOTICE: This script is maintained for backward-compatibility with early-stage
multi-seed MLP and Tabular Transformer experiments. The authoritative five-model
pilot benchmark for AFON-TAB is 'experiments/run_cross_validation.py', which includes
complete pre-flight dataset integrity audits, leak-free preprocessing, and structural
controls (Transformer Baseline, Scenario A Control, Scenario A External AFON,
Scenario B Control, Scenario B Internal AFON).
"""

import sys
from pathlib import Path
import warnings

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import logging
from typing import Dict, Any, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import torch
import yaml
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from datasets.load_data import load_raw_dataset, EXPECTED_FEATURES, EXPECTED_TARGET
from datasets.preprocess import PreprocessingPipeline
from datasets.dataset_loader import TabularDataset, get_dataloaders
from models.mlp_baseline import MLPBaseline
from models.mlp_afon import MLPAFON
from models.tabular_transformer import TabularTransformer
from models.transformer_afon import TransformerAFON
from training.trainer import Trainer
from evaluation.metrics import compute_all_metrics

logger = logging.getLogger(__name__)


def _safe_to_markdown(df: pd.DataFrame, filepath: Path):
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


def compute_confidence_interval(data: List[float], confidence: float = 0.95) -> Dict[str, float]:
    """
    Computes mean, sample std, and two-tailed Student-t confidence interval.
    """
    arr = np.array(data)
    n = len(arr)
    mean = float(np.mean(arr))
    if n <= 1:
        return {"mean": mean, "std": 0.0, "ci_lower": mean, "ci_upper": mean, "half_width": 0.0}

    std = float(np.std(arr, ddof=1))
    t_crit = stats.t.ppf((1 + confidence) / 2.0, df=n - 1)
    half_width = float(t_crit * (std / np.sqrt(n)))
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci_lower": round(mean - half_width, 4),
        "ci_upper": round(mean + half_width, 4),
        "half_width": round(half_width, 4),
    }


def run_repeated_experiments(
    seeds: List[int] = [42, 123, 456, 789, 2024],
    max_epochs: int = 100,
    patience: int = 15,
    device: str = "cpu",
    output_dir: str = "outputs",
) -> Dict[str, Any]:
    """
    Executes identical training across 5 random seeds for all 4 models.
    """
    legacy_warning = (
        "DEPRECATION / LEGACY NOTICE: 'experiments/run_repeated.py' is a legacy script. "
        "The authoritative five-model pilot benchmark for AFON-TAB is 'experiments/run_cross_validation.py'."
    )
    warnings.warn(legacy_warning, category=DeprecationWarning, stacklevel=2)
    logger.warning(legacy_warning)

    logger.info(f"Starting repeated multi-seed experiments across {len(seeds)} seeds: {seeds}")

    models_to_test = ["MLP Baseline", "MLP + AFON", "Tabular Transformer", "Transformer + AFON"]
    raw_results = {m: [] for m in models_to_test}

    for seed in seeds:
        logger.info(f"--- Running Seed {seed} ---")
        train_loader, val_loader, test_loader, meta = get_dataloaders(
            batch_size=32,
            random_seed=seed,
        )
        y_test = np.load(f"data/processed/y_test_seed_{seed}.npy")

        # 1. MLP Baseline
        m_base = MLPBaseline(input_dim=8, hidden_dim_1=32, hidden_dim_2=16, dropout=0.2)
        t_base = Trainer(model=m_base, device=device, model_name=f"rep_base_s{seed}")
        t_base.fit(train_loader, val_loader, max_epochs=max_epochs, early_stopping_patience=patience)
        p_base = t_base.predict_proba(test_loader)
        raw_results["MLP Baseline"].append(compute_all_metrics(y_test, p_base))

        # 2. MLP + AFON
        m_afon = MLPAFON(input_dim=8, hidden_dim_1=32, hidden_dim_2=16, dropout=0.2, afon_dropout=0.1)
        t_afon = Trainer(model=m_afon, device=device, model_name=f"rep_afon_s{seed}")
        t_afon.fit(train_loader, val_loader, max_epochs=max_epochs, early_stopping_patience=patience)
        p_afon = t_afon.predict_proba(test_loader)
        raw_results["MLP + AFON"].append(compute_all_metrics(y_test, p_afon))

        # 3. Tabular Transformer
        m_tt = TabularTransformer(input_dim=8, embed_dim=32, num_heads=4, depth=2, ffn_multiplier=2, dropout=0.1)
        t_tt = Trainer(model=m_tt, device=device, model_name=f"rep_tt_s{seed}")
        t_tt.fit(train_loader, val_loader, max_epochs=max_epochs, early_stopping_patience=patience)
        p_tt = t_tt.predict_proba(test_loader)
        raw_results["Tabular Transformer"].append(compute_all_metrics(y_test, p_tt))

        # 4. Transformer + AFON
        m_ta = TransformerAFON(input_dim=8, embed_dim=32, num_heads=4, depth=2, ffn_multiplier=2, dropout=0.1, afon_dropout=0.1)
        t_ta = Trainer(model=m_ta, device=device, model_name=f"rep_ta_s{seed}")
        t_ta.fit(train_loader, val_loader, max_epochs=max_epochs, early_stopping_patience=patience)
        p_ta = t_ta.predict_proba(test_loader)
        raw_results["Transformer + AFON"].append(compute_all_metrics(y_test, p_ta))

    # Aggregate Statistics
    aggregated = {}
    summary_table_rows = []
    plot_records = []

    metrics_keys = ["accuracy", "precision", "recall_sensitivity", "specificity", "f1_score", "roc_auc", "brier_score", "expected_calibration_error"]

    for m_name in models_to_test:
        aggregated[m_name] = {}
        row = {"Model": m_name}
        for k in metrics_keys:
            vals = [res[k] for res in raw_results[m_name]]
            ci_info = compute_confidence_interval(vals)
            aggregated[m_name][k] = ci_info
            row[k.title().replace("_", " ")] = f"{ci_info['mean']:.3f} ± {ci_info['std']:.3f}"

        summary_table_rows.append(row)

        for seed_idx, s in enumerate(seeds):
            res = raw_results[m_name][seed_idx]
            plot_records.append({
                "Model": m_name,
                "Seed": s,
                "Accuracy": res["accuracy"],
                "F1-Score": res["f1_score"],
                "ROC-AUC": res["roc_auc"],
                "Specificity": res["specificity"],
                "Recall/Sensitivity": res["recall_sensitivity"],
            })

    # Save reports
    rep_dir = Path(output_dir) / "reports"
    fig_dir = Path(output_dir) / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    with open(rep_dir / "repeated_experiments_raw.json", "w", encoding="utf-8") as f:
        json.dump(raw_results, f, indent=2)

    with open(rep_dir / "repeated_experiments_aggregated.json", "w", encoding="utf-8") as f:
        json.dump(aggregated, f, indent=2)

    df_summary = pd.DataFrame(summary_table_rows)
    _safe_to_markdown(df_summary, rep_dir / "repeated_experiments_summary.md")

    # Plot Multi-Seed Boxplots (F1 and ROC-AUC)
    plot_multi_seed_comparison(plot_records, fig_dir=fig_dir, seeds_count=len(seeds))

    logger.info("Repeated experiments completed and statistical reports generated.")
    return aggregated


def plot_multi_seed_comparison(plot_records_or_df, fig_dir="outputs/figures", seeds_count=5):
    """
    Plots multi-seed comparison boxplots and stripplots without Matplotlib tick warnings.
    """
    fig_path = Path(fig_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    df_plot = pd.DataFrame(plot_records_or_df) if not isinstance(plot_records_or_df, pd.DataFrame) else plot_records_or_df

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), dpi=300)
    sns.set_theme(style="whitegrid")

    palette = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77"]

    sns.boxplot(data=df_plot, x="Model", y="F1-Score", palette=palette, ax=axes[0], width=0.45)
    sns.stripplot(data=df_plot, x="Model", y="F1-Score", color="black", size=6, jitter=0.2, ax=axes[0])
    axes[0].set_title(f"Repeated Experiments: F1-Score (N={seeds_count} Seeds)", fontsize=12, weight="bold")
    axes[0].set_ylim(0.4, 0.9)
    plt.setp(axes[0].get_xticklabels(), rotation=20, ha="right")

    sns.boxplot(data=df_plot, x="Model", y="ROC-AUC", palette=palette, ax=axes[1], width=0.45)
    sns.stripplot(data=df_plot, x="Model", y="ROC-AUC", color="black", size=6, jitter=0.2, ax=axes[1])
    axes[1].set_title(f"Repeated Experiments: ROC-AUC (N={seeds_count} Seeds)", fontsize=12, weight="bold")
    axes[1].set_ylim(0.65, 0.92)
    plt.setp(axes[1].get_xticklabels(), rotation=20, ha="right")

    plt.tight_layout()
    fig.savefig(fig_path / "multi_seed_comparison.png")
    plt.close(fig)


def replot_existing_results(output_dir: str = "outputs"):
    """
    Regenerates the multi-seed comparison figure from existing JSON reports
    without retraining models or modifying existing numbers.
    """
    raw_path = Path(output_dir) / "reports" / "repeated_experiments_raw.json"
    if not raw_path.exists():
        logger.error(f"Cannot replot: {raw_path} does not exist.")
        return

    with open(raw_path, "r", encoding="utf-8") as f:
        raw_results = json.load(f)

    plot_records = []
    seeds = [42, 123, 456, 789, 2024]
    for m_name, seed_results in raw_results.items():
        for seed_idx, res in enumerate(seed_results):
            s = seeds[seed_idx] if seed_idx < len(seeds) else seed_idx
            plot_records.append({
                "Model": m_name,
                "Seed": s,
                "Accuracy": res["accuracy"],
                "F1-Score": res["f1_score"],
                "ROC-AUC": res["roc_auc"],
                "Specificity": res["specificity"],
                "Recall/Sensitivity": res["recall_sensitivity"],
            })

    plot_multi_seed_comparison(plot_records, fig_dir=Path(output_dir) / "figures", seeds_count=len(seeds))
    logger.info("Successfully regenerated multi_seed_comparison.png from existing results with zero warnings.")


if __name__ == "__main__":
    replot_existing_results()

