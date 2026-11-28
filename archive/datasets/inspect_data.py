"""
Dataset Inspection and Profiling Module for AFON-TAB.
Generates comprehensive statistical profiles, zero-placeholder audits,
and publication-quality exploratory figures.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    from .load_data import load_raw_dataset, EXPECTED_FEATURES, EXPECTED_TARGET
except ImportError:
    from datasets.load_data import load_raw_dataset, EXPECTED_FEATURES, EXPECTED_TARGET

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Zero-value placeholders investigated as missing physiological measurements
ZERO_PLACEHOLDER_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


def inspect_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Performs comprehensive statistical and biological placeholder inspection.
    """
    logger.info("Performing detailed dataset inspection...")

    inspection = {}
    inspection["dimensions"] = {"rows": int(df.shape[0]), "columns": int(df.shape[1])}
    inspection["feature_names"] = list(df.columns)
    inspection["data_types"] = {col: str(dtype) for col, dtype in df.dtypes.items()}
    inspection["duplicate_rows"] = int(df.duplicated().sum())

    # Standard NaN missing values
    standard_missing = df.isna().sum().to_dict()
    inspection["standard_missing_values"] = {k: int(v) for k, v in standard_missing.items()}

    # Zero-value audit
    zero_counts = (df == 0).sum().to_dict()
    zero_pcts = ((df == 0).mean() * 100).round(2).to_dict()
    
    inspection["zero_value_audit"] = {
        col: {
            "zero_count": int(zero_counts[col]),
            "zero_percentage": float(zero_pcts[col]),
            "is_missing_placeholder": col in ZERO_PLACEHOLDER_COLS,
            "biological_interpretation": (
                "Biologically valid discrete parity count (0 = nulliparous female)"
                if col == "Pregnancies"
                else (
                    "Physiologically invalid zero measurement; missing clinical placeholder"
                    if col in ZERO_PLACEHOLDER_COLS
                    else "Binary outcome target" if col == EXPECTED_TARGET else "Continuous value"
                )
            ),
        }
        for col in df.columns
    }

    # Class distribution
    target_counts = df[EXPECTED_TARGET].value_counts().to_dict()
    target_pcts = (df[EXPECTED_TARGET].value_counts(normalize=True) * 100).round(2).to_dict()
    inspection["class_distribution"] = {
        "negative_class_0": {
            "count": int(target_counts.get(0, 0)),
            "percentage": float(target_pcts.get(0, 0.0)),
            "label": "Non-diabetic",
        },
        "positive_class_1": {
            "count": int(target_counts.get(1, 0)),
            "percentage": float(target_pcts.get(1, 0.0)),
            "label": "Diabetic",
        },
        "imbalance_ratio": round(float(target_counts.get(0, 1) / max(target_counts.get(1, 1), 1)), 2),
    }

    # Summary statistics
    summary_df = df.describe().round(3)
    inspection["summary_statistics"] = summary_df.to_dict()

    # Correlation matrix
    corr_matrix = df.corr().round(3).to_dict()
    inspection["correlation_matrix"] = corr_matrix

    # First 10 records
    inspection["first_10_records"] = df.head(10).to_dict(orient="records")

    return inspection


def generate_inspection_reports(
    df: pd.DataFrame,
    report_dir: str = "outputs/reports",
    figure_dir: str = "outputs/figures",
) -> Dict[str, Any]:
    """
    Executes inspection, saves markdown & JSON reports, and produces publication-ready charts.
    """
    report_path = Path(report_dir)
    fig_path = Path(figure_dir)
    report_path.mkdir(parents=True, exist_ok=True)
    fig_path.mkdir(parents=True, exist_ok=True)

    inspection = inspect_dataset(df)

    # 1. Save JSON Report
    json_path = report_path / "dataset_inspection_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(inspection, f, indent=2)
    logger.info(f"Saved JSON inspection report to {json_path}")

    # 2. Save Missing Value Report JSON
    missing_report = {
        "standard_missing": inspection["standard_missing_values"],
        "zero_placeholders": {
            col: info
            for col, info in inspection["zero_value_audit"].items()
            if info["is_missing_placeholder"]
        },
        "valid_zero_columns": ["Pregnancies"],
        "recommendation": (
            "Replace zero values with NaN strictly for [Glucose, BloodPressure, SkinThickness, Insulin, BMI]. "
            "Impute using median fitted strictly on training data to prevent data leakage."
        ),
    }
    missing_json_path = report_path / "missing_value_report.json"
    with open(missing_json_path, "w", encoding="utf-8") as f:
        json.dump(missing_report, f, indent=2)

    # 3. Save Markdown Inspection Report
    md_path = report_path / "dataset_inspection_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Pima Indians Diabetes Dataset: Comprehensive Inspection Report\n\n")
        f.write("## 1. Dataset Dimensions & Basic Metadata\n")
        f.write(f"- **Total Samples:** {inspection['dimensions']['rows']}\n")
        f.write(f"- **Total Columns:** {inspection['dimensions']['columns']}\n")
        f.write(f"- **Duplicate Rows:** {inspection['duplicate_rows']}\n\n")
        
        f.write("## 2. Target Class Distribution\n")
        cd = inspection["class_distribution"]
        f.write(f"- **Class 0 (Non-diabetic):** {cd['negative_class_0']['count']} ({cd['negative_class_0']['percentage']}%)\n")
        f.write(f"- **Class 1 (Diabetic):** {cd['positive_class_1']['count']} ({cd['positive_class_1']['percentage']}%)\n")
        f.write(f"- **Imbalance Ratio (0:1):** {cd['imbalance_ratio']}:1\n\n")

        f.write("## 3. Zero-Value Placeholder Audit\n")
        f.write("| Feature | Zero Count | Zero % | Missing Placeholder? | Clinical & Biological Meaning |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- |\n")
        for col, info in inspection["zero_value_audit"].items():
            f.write(f"| `{col}` | {info['zero_count']} | {info['zero_percentage']}% | {'**YES**' if info['is_missing_placeholder'] else 'No'} | {info['biological_interpretation']} |\n")
        f.write("\n")

        f.write("## 4. Summary Statistics (Raw Data)\n\n")
        f.write("| Feature | Mean | Std | Min | 25% | Median | 75% | Max |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        stats = inspection["summary_statistics"]
        for col in EXPECTED_FEATURES:
            f.write(f"| `{col}` | {stats[col]['mean']:.2f} | {stats[col]['std']:.2f} | {stats[col]['min']:.2f} | {stats[col]['25%']:.2f} | {stats[col]['50%']:.2f} | {stats[col]['75%']:.2f} | {stats[col]['max']:.2f} |\n")
        f.write("\n")

        f.write("## 5. Dataset Limitations & Population Caveats\n")
        f.write("- **Homogeneous Demographic:** Collected strictly from adult females of Pima Indian heritage living near Phoenix, Arizona.\n")
        f.write("- **Small Sample Size:** 768 samples require rigorous k-fold cross-validation and multiple random seeds to ensure statistical significance.\n")
        f.write("- **High Missingness in Biomarkers:** Insulin (48.7%) and SkinThickness (29.6%) exhibit substantial missing measurement placeholders requiring sound imputation.\n")

    logger.info(f"Saved Markdown inspection report to {md_path}")

    # Set aesthetic style
    sns.set_theme(style="whitegrid", font="sans-serif")

    # 4. Figure: Class Distribution
    fig, ax = plt.subplots(figsize=(6, 4), dpi=300)
    palette = ["#2b5c8f", "#d95f02"]
    counts = [cd["negative_class_0"]["count"], cd["positive_class_1"]["count"]]
    labels = ["Non-diabetic (0)", "Diabetic (1)"]
    bars = ax.bar(labels, counts, color=palette, width=0.5, edgecolor="black", linewidth=1.2)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 8, f"{int(h)} ({h/len(df)*100:.1f}%)", ha="center", fontsize=10, weight="bold")
    ax.set_ylim(0, max(counts) + 50)
    ax.set_title("Target Class Distribution (Pima Indians Diabetes)", fontsize=12, pad=12, weight="bold")
    ax.set_ylabel("Patient Count", fontsize=11)
    plt.tight_layout()
    fig.savefig(fig_path / "class_distribution.png")
    plt.close(fig)

    # 5. Figure: Zero Placeholder Audit Chart
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    placeholder_df = pd.DataFrame([
        {
            "Feature": col,
            "Zero Percentage": info["zero_percentage"],
            "Category": "Missing Placeholder" if info["is_missing_placeholder"] else "Valid Biological Value",
        }
        for col, info in inspection["zero_value_audit"].items() if col != EXPECTED_TARGET
    ])
    colors = {"Missing Placeholder": "#d95f02", "Valid Biological Value": "#2b5c8f"}
    sns.barplot(
        data=placeholder_df,
        x="Feature",
        y="Zero Percentage",
        hue="Category",
        palette=colors,
        edgecolor="black",
        linewidth=1.1,
        ax=ax,
    )
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{h:.1f}%", (p.get_x() + p.get_width() / 2.0, h + 1.0), ha="center", va="bottom", fontsize=9, weight="bold")
    ax.set_ylim(0, 55)
    ax.set_title("Zero-Value Analysis: Valid Physiological Counts vs. Missing Placeholders", fontsize=12, pad=12, weight="bold")
    ax.set_ylabel("Zero Value Frequency (%)", fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    plt.tight_layout()
    fig.savefig(fig_path / "zero_placeholder_analysis.png")
    plt.close(fig)

    # 6. Figure: Feature Distributions (Histogram + KDE)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), dpi=300)
    axes = axes.flatten()
    for idx, feature in enumerate(EXPECTED_FEATURES):
        ax = axes[idx]
        sns.histplot(
            data=df,
            x=feature,
            hue=EXPECTED_TARGET,
            kde=True,
            palette=["#2b5c8f", "#d95f02"],
            bins=20,
            ax=ax,
            alpha=0.5,
            edgecolor="none",
        )
        ax.set_title(feature, fontsize=11, weight="bold")
        ax.set_xlabel("")
        if idx % 4 != 0:
            ax.set_ylabel("")
    fig.suptitle("Feature Distributions Stratified by Diabetes Outcome (Raw Data)", fontsize=14, weight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_path / "feature_distributions.png", bbox_inches="tight")
    plt.close(fig)

    # 7. Figure: Correlation Heatmap
    fig, ax = plt.subplots(figsize=(9, 7), dpi=300)
    corr = df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-0.2,
        vmax=0.8,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pairwise Pearson Correlation Heatmap (Raw Data)", fontsize=13, pad=12, weight="bold")
    plt.tight_layout()
    fig.savefig(fig_path / "correlation_heatmap.png")
    plt.close(fig)

    logger.info("All inspection reports and figures generated successfully.")
    return inspection


if __name__ == "__main__":
    df = load_raw_dataset()
    generate_inspection_reports(df)

