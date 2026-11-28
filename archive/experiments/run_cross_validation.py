"""
Stratified cross-validation for AFON-TAB.

Design:
- Outer StratifiedKFold evaluates generalisation.
- An inner stratified split provides validation data for early stopping.
- Imputation and scaling are fitted on the inner training partition only.
- All models use identical outer folds and identical inner splits.
- Each model receives the same shuffled minibatch order within a fold.
- The outer test fold is evaluated once after training.

Execution:
    From project root:
        python -m experiments.run_cross_validation
    Or directly:
        python experiments/run_cross_validation.py

The Scenario A class is resolved from models.scenario_a_transformer using
several common class names. If your class has another name, add it to
SCENARIO_A_CLASS_CANDIDATES below.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

# Ensure project root is in sys.path for direct execution (python experiments/run_cross_validation.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from datasets.load_data import (
    load_raw_dataset,
    EXPECTED_FEATURES,
    EXPECTED_TARGET,
    ZERO_AS_MISSING,
)
from models.tabular_transformer import TabularTransformer
from models.transformer_afon import TransformerAFON
from training.trainer import Trainer
from evaluation.metrics import compute_all_metrics

try:
    from training.losses import get_loss_function
except ImportError:
    get_loss_function = None

try:
    from models import scenario_a_transformer as scenario_a_module
except ImportError:
    scenario_a_module = None

try:
    from models.scenario_a_control import ScenarioAControlTransformer
except ImportError:
    ScenarioAControlTransformer = None

try:
    from models.scenario_b_control import ScenarioBControlTransformer
except ImportError:
    ScenarioBControlTransformer = None





LOGGER = logging.getLogger("afon_cross_validation")

SCENARIO_A_CLASS_CANDIDATES = (
    "ScenarioATransformer",
    "ScenarioATabularTransformer",
    "ExternalAFONTransformer",
    "ScenarioATransformerModel",
)

METRIC_KEYS = (
    "accuracy",
    "precision",
    "recall_sensitivity",
    "specificity",
    "f1_score",
    "roc_auc",
    "brier_score",
    "expected_calibration_error",
)


def slugify(name: str) -> str:
    """Generate a clean filesystem-friendly slug for model and fold names."""
    return (
        name.lower()
        .replace(" - ", "_")
        .replace("-", "_")
        .replace(" ", "_")
        .replace("+", "plus")
    )


# Canonical registry mapping display model names to unique filenames & identifiers
MODEL_SLUGS = {
    "Transformer Baseline": "transformer_baseline",
    "Scenario A Control": "scenario_a_control",
    "Scenario A - External AFON": "scenario_a_external_afon",
    "Scenario B Control": "scenario_b_control",
    "Scenario B - Internal AFON": "scenario_b_internal_afon",
}


def get_model_slug(name: str) -> str:
    """Retrieve canonical model identifier, falling back to slugify if unmapped."""
    return MODEL_SLUGS.get(name, slugify(name))



def set_reproducible_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def json_safe(value: Any) -> Any:
    """Convert NumPy/PyTorch values, Paths, and undefined metrics to JSON-safe values."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().tolist())
    return value


def _safe_to_markdown(df: pd.DataFrame, filepath: Path) -> None:
    """Export DataFrame to a GitHub-flavored markdown table without requiring tabulate."""
    try:
        df.to_markdown(str(filepath), index=False)
    except Exception:
        headers = list(df.columns)
        lines = [
            "| " + " | ".join(str(h) for h in headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        for _, row in df.iterrows():
            lines.append("| " + " | ".join(str(v) for v in row.values) + " |")
        with open(filepath, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration YAML, searching both relative to cwd and project root."""
    path = Path(config_path)
    if not path.is_absolute() and not path.exists():
        candidate = PROJECT_ROOT / path
        if candidate.exists():
            path = candidate
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError("config.yaml must contain a YAML mapping.")
    return config


def compute_dataset_fingerprint(df: pd.DataFrame) -> dict:
    """
    Compute cryptographic and structural fingerprints of the dataset.
    Ensures dataset provenance and detects any upstream tampering or drift.

    Note: The hash represents the canonical serialized form of the normalized
    DataFrame (using explicit LF '\\n' line terminators), ensuring platform independence.
    It certifies the in-memory dataset state, not arbitrary external file formatting.
    """
    canonical_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    sha256_hash = hashlib.sha256(canonical_bytes).hexdigest()
    md5_hash = hashlib.md5(canonical_bytes).hexdigest()
    return {
        "sha256": sha256_hash,
        "md5": md5_hash,
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "columns": list(df.columns),
        "canonicalization_notes": (
            "Cryptographic hash is computed over the normalized DataFrame serialized with "
            "canonical column ordering and LF ('\\n') line terminators. It certifies the "
            "in-memory dataset state, not arbitrary external file formatting."
        ),
    }


def audit_dataset_integrity(df_raw: pd.DataFrame) -> dict:
    """
    Conducts a rigorous dataset integrity and leakage audit on the dataset.

    Audits:
    1. Exact duplicate rows (evaluated across canonical features + target).
    2. Duplicate feature vectors (evaluated across canonical features).
    3. Conflicting-label duplicates (NaN-safe grouping with contradictory targets).
    4. Missing value profiles (raw NaN and biological zero-as-missing).
    5. Infinite value detection (+inf/-inf).
    6. Class distribution and imbalance ratio.
    7. Patient identifier assessment and group-aware splitting recommendation.
    8. Cryptographic dataset fingerprint.
    """
    total_rows = len(df_raw)
    feature_cols = [c for c in EXPECTED_FEATURES if c in df_raw.columns]
    target_col = EXPECTED_TARGET if EXPECTED_TARGET in df_raw.columns else None

    # 1. Exact Duplicate Rows (evaluated strictly on canonical features + target)
    exact_subset = feature_cols + ([target_col] if target_col else [])
    exact_dup_mask = df_raw.duplicated(subset=exact_subset, keep=False)
    exact_dup_first_mask = df_raw.duplicated(subset=exact_subset, keep="first")
    exact_duplicate_rows_total = int(exact_dup_mask.sum())
    exact_duplicate_rows_excess = int(exact_dup_first_mask.sum())
    exact_dup_indices = df_raw.index[exact_dup_mask].tolist()

    # 2. Duplicate Feature Vectors (evaluated strictly on canonical features, ignoring target and IDs)
    feat_dup_mask = df_raw.duplicated(subset=feature_cols, keep=False)
    feat_dup_first_mask = df_raw.duplicated(subset=feature_cols, keep="first")
    duplicate_feature_vectors_total = int(feat_dup_mask.sum())
    duplicate_feature_vectors_excess = int(feat_dup_first_mask.sum())
    feat_dup_indices = df_raw.index[feat_dup_mask].tolist()

    # 3. NaN-Safe Conflicting-Label Duplicate Detection
    conflicting_groups = []
    conflicting_row_indices = []
    if target_col is not None and len(feature_cols) > 0:
        # Group by canonical features, treating NaN as equivalent (dropna=False)
        grouped = df_raw.groupby(feature_cols, dropna=False, sort=False)
        for _, group_indices in grouped.groups.items():
            group_idx_list = list(group_indices)
            if len(group_idx_list) > 1:
                target_values = df_raw.loc[group_idx_list, target_col].tolist()
                unique_targets = list(dict.fromkeys(target_values))
                if len(unique_targets) > 1:
                    conflicting_row_indices.extend(group_idx_list)
                    feat_vals = {}
                    first_row = df_raw.loc[group_idx_list[0]]
                    for c in feature_cols:
                        v = first_row[c]
                        feat_vals[c] = None if pd.isna(v) else v
                    conflicting_groups.append({
                        "row_indices": group_idx_list,
                        "feature_values": feat_vals,
                        "targets": target_values,
                    })
    conflicting_row_count = len(conflicting_row_indices)

    # 4. Missing Values per Feature and Aggregate Incomplete Row Calculation
    raw_missing = {}
    zero_missing = {}
    zero_missing_pct = {}
    for col in df_raw.columns:
        raw_missing[col] = int(df_raw[col].isna().sum())
        if col in ZERO_AS_MISSING:
            is_zero = (df_raw[col] == 0) | (df_raw[col] == "0")
            count_zero = int(is_zero.sum())
            zero_missing[col] = count_zero
            zero_missing_pct[col] = float((count_zero / total_rows) * 100) if total_rows > 0 else 0.0

    # Distinct row count where any of the zero-as-missing clinical variables contains 0
    # or any feature contains a genuine NaN. 'Pregnancies' zero count is preserved as biologically valid.
    zero_clinical_cols = [c for c in ZERO_AS_MISSING if c in df_raw.columns]
    incomplete_row_mask = pd.Series(False, index=df_raw.index)
    if zero_clinical_cols:
        is_zero_any = pd.Series(False, index=df_raw.index)
        for zc in zero_clinical_cols:
            is_zero_any = is_zero_any | (df_raw[zc] == 0) | (df_raw[zc] == "0")
        incomplete_row_mask = incomplete_row_mask | is_zero_any
    if feature_cols:
        incomplete_row_mask = incomplete_row_mask | df_raw[feature_cols].isna().any(axis=1)

    distinct_incomplete_rows_count = int(incomplete_row_mask.sum())
    distinct_incomplete_rows_pct = (
        float((distinct_incomplete_rows_count / total_rows) * 100) if total_rows > 0 else 0.0
    )
    distinct_incomplete_row_indices = df_raw.index[incomplete_row_mask].tolist()

    # 5. Infinite Values per Feature (+inf/-inf)
    infinite_values = {}
    for col in df_raw.columns:
        if pd.api.types.is_numeric_dtype(df_raw[col]):
            inf_count = int(np.isinf(df_raw[col]).sum())
            infinite_values[col] = inf_count

    # 6. Class Distribution
    if target_col is not None:
        target_series = pd.to_numeric(df_raw[target_col], errors="coerce").dropna()
        counts = target_series.value_counts().to_dict()
        class_dist = {str(int(k) if isinstance(k, (int, float, np.integer, np.floating)) else k): int(v) for k, v in counts.items()}
        class_0 = class_dist.get("0", 0)
        class_1 = class_dist.get("1", 0)
        pos_prevalence = float(class_1 / total_rows) if total_rows > 0 else 0.0
        imbalance_ratio = float(class_0 / class_1) if class_1 > 0 else float("inf")
    else:
        class_dist = {}
        pos_prevalence = 0.0
        imbalance_ratio = 1.0

    # 7. Patient Identifier Audit
    patient_id_candidates = [
        "patient_id", "patientid", "id", "subject_id", "subject",
        "mrn", "visit_id", "encounter_id", "record_id"
    ]
    present_id_cols = [
        c for c in df_raw.columns
        if c.lower() in patient_id_candidates or c.lower().endswith("_id")
    ]
    patient_identifiers_present = len(present_id_cols) > 0
    group_aware_recommended = patient_identifiers_present

    # 8. Cryptographic Fingerprint
    fingerprint = compute_dataset_fingerprint(df_raw)

    return {
        "fingerprint": fingerprint,
        "total_rows": total_rows,
        "total_features": len(feature_cols),
        "feature_names": feature_cols,
        "target_name": target_col,
        "class_distribution": {
            "counts": class_dist,
            "positive_prevalence": pos_prevalence,
            "negative_to_positive_ratio": imbalance_ratio,
        },
        "exact_duplicates": {
            "definition": "Identical values across all canonical features and target label.",
            "columns_evaluated": exact_subset,
            "total_rows_involved": exact_duplicate_rows_total,
            "excess_rows": exact_duplicate_rows_excess,
            "row_indices": exact_dup_indices,
        },
        "feature_duplicates": {
            "definition": "Identical values across canonical features, ignoring target and metadata/identifiers.",
            "columns_evaluated": feature_cols,
            "total_rows_involved": duplicate_feature_vectors_total,
            "excess_rows": duplicate_feature_vectors_excess,
            "row_indices": feat_dup_indices,
        },
        "conflicting_label_duplicates": {
            "conflicting_groups_count": len(conflicting_groups),
            "total_rows_involved": conflicting_row_count,
            "row_indices": conflicting_row_indices,
            "groups": conflicting_groups,
        },
        "missing_values": {
            "raw_nan_count": raw_missing,
            "zero_as_missing_count": zero_missing,
            "zero_as_missing_percentage": zero_missing_pct,
            "distinct_incomplete_rows": {
                "count": distinct_incomplete_rows_count,
                "percentage": distinct_incomplete_rows_pct,
                "row_indices": distinct_incomplete_row_indices,
                "zero_as_missing_features_evaluated": zero_clinical_cols,
                "note": "Pregnancies (0 is biologically valid) is strictly excluded from zero-as-missing.",
            },
        },
        "infinite_values": infinite_values,
        "patient_identifier_audit": {
            "patient_identifiers_present": patient_identifiers_present,
            "identified_id_columns": present_id_cols,
            "group_aware_splitting_recommended": group_aware_recommended,
            "implication": (
                f"Patient identifier columns detected: {present_id_cols}. "
                "Identifier presence does NOT establish patient independence; rather, it indicates "
                "potential repeated visits or clustered patient data. Group-aware splitting (e.g., "
                "GroupKFold or StratifiedGroupKFold) should be considered to prevent cross-fold data leakage."
                if patient_identifiers_present else
                "No patient identifiers exist in the dataset. Consequently, patient-level "
                "independence cannot be established; multiple records could conceivably "
                "originate from repeated visits of the same individuals."
            ),
        },
        "deduplication_policy": {
            "policy": "RETAIN_ALL_RECORDS",
            "justification": (
                "Automated deletion of duplicate records is strictly prohibited without explicit policy. "
                "In clinical datasets without patient IDs, identical feature vectors can represent "
                "natural discretization of continuous measurements or separate clinic visits. Deletion "
                "would alter standard benchmark comparability and introduce selection bias."
            ),
        },
    }


def format_dataset_integrity_markdown(report: dict) -> str:
    """Format dataset integrity report into a clean GitHub-flavored markdown document."""
    lines = [
        "# AFON Dataset Integrity & Leakage Audit Report",
        "",
        f"**Audit Timestamp:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Dataset SHA-256 Fingerprint:** `{report['fingerprint']['sha256']}`",
        f"**Dataset MD5 Fingerprint:** `{report['fingerprint']['md5']}`",
        "",
        "## 1. Summary Statistics",
        "",
        f"- **Total Rows:** {report['total_rows']}",
        f"- **Total Features:** {report['total_features']}",
        f"- **Target Column:** `{report['target_name']}`",
        f"- **Class Distribution:** 0: {report['class_distribution']['counts'].get('0', 0)} | 1: {report['class_distribution']['counts'].get('1', 0)}",
        f"- **Positive Class Prevalence:** {report['class_distribution']['positive_prevalence']:.4f}",
        f"- **Imbalance Ratio (0:1):** {report['class_distribution']['negative_to_positive_ratio']:.2f}:1",
        "",
        "## 2. Duplicate Row Analysis",
        "",
        f"- **Exact Duplicate Rows (Features + Target):** {report['exact_duplicates']['total_rows_involved']} rows ({report['exact_duplicates']['excess_rows']} redundant)",
        f"- **Duplicate Feature Vectors (Ignoring Target):** {report['feature_duplicates']['total_rows_involved']} rows ({report['feature_duplicates']['excess_rows']} redundant)",
        f"- **Conflicting-Label Duplicate Count:** {report['conflicting_label_duplicates']['total_rows_involved']} rows ({report['conflicting_label_duplicates']['conflicting_groups_count']} conflict groups)",
        "",
        "## 3. Data Quality & Missingness",
        "",
        f"- **Distinct Incomplete Rows (Any Clinical Zero or NaN):** {report['missing_values'].get('distinct_incomplete_rows', {}).get('count', 'N/A')} rows ({report['missing_values'].get('distinct_incomplete_rows', {}).get('percentage', 0.0):.2f}%)",
        "- **Note on Pregnancies:** Zero count (nulliparous) is preserved as biologically valid and is not counted as missing.",
        "",
        "| Feature | Raw NaNs | Zero-As-Missing | Zero-As-Missing (%) | Infinite Values (+/- Inf) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for feat in report["feature_names"]:
        raw_nan = report["missing_values"]["raw_nan_count"].get(feat, 0)
        zero_mis = report["missing_values"]["zero_as_missing_count"].get(feat, "-")
        zero_pct = report["missing_values"]["zero_as_missing_percentage"].get(feat, None)
        zero_pct_str = f"{zero_pct:.2f}%" if zero_pct is not None else "-"
        inf_val = report["infinite_values"].get(feat, 0)
        lines.append(f"| `{feat}` | {raw_nan} | {zero_mis} | {zero_pct_str} | {inf_val} |")

    lines.extend([
        "",
        "## 4. Patient Identifier & Independence Audit",
        "",
        f"- **Patient Identifiers Present:** `{report['patient_identifier_audit']['patient_identifiers_present']}`",
        f"- **Identified ID Columns:** `{report['patient_identifier_audit'].get('identified_id_columns', [])}`",
        f"- **Group-Aware Splitting Recommended:** `{report['patient_identifier_audit'].get('group_aware_splitting_recommended', False)}`",
        f"- **Assessment:** {report['patient_identifier_audit']['implication']}",
        "",
        "## 5. Deduplication Policy",
        "",
        f"- **Active Policy:** `{report['deduplication_policy']['policy']}`",
        f"- **Rationale:** {report['deduplication_policy']['justification']}",
    ])
    return "\n".join(lines) + "\n"


def save_dataset_integrity_reports(
    integrity_report: dict,
    root: Path,
    reports_dir: Optional[Path] = None,
) -> Tuple[Path, Path, Path, Path]:
    """
    Persist dataset integrity report artifacts (JSON and Markdown) immediately
    after output directory creation, before any model training begins.

    Writes:
    - <root>/dataset_integrity_report.json
    - <root>/dataset_integrity_report.md
    - <reports_dir>/dataset_integrity_report.json
    - <reports_dir>/dataset_integrity_report.md
    """
    if reports_dir is None:
        reports_dir = root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)

    root_json = root / "dataset_integrity_report.json"
    rep_json = reports_dir / "dataset_integrity_report.json"
    root_md = root / "dataset_integrity_report.md"
    rep_md = reports_dir / "dataset_integrity_report.md"

    # Serialize JSON with allow_nan=False for strict JSON compliance
    safe_report = json_safe(integrity_report)
    with root_json.open("w", encoding="utf-8") as f:
        json.dump(safe_report, f, indent=2, allow_nan=False)
    with rep_json.open("w", encoding="utf-8") as f:
        json.dump(safe_report, f, indent=2, allow_nan=False)

    # Format and save Markdown report
    integrity_md = format_dataset_integrity_markdown(integrity_report)
    with root_md.open("w", encoding="utf-8") as f:
        f.write(integrity_md)
    with rep_md.open("w", encoding="utf-8") as f:
        f.write(integrity_md)

    LOGGER.info(
        "Persisted pre-flight dataset integrity reports to %s and %s",
        root_json.resolve(),
        rep_json.resolve(),
    )
    return root_json, rep_json, root_md, rep_md


def load_dataframe(
    return_integrity_report: bool = False,
    raw_df: Optional[pd.DataFrame] = None,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, dict]]:
    """
    Load the project's raw dataset, validate expected schema, check for malformed
    non-numeric values, check for infinite values, and audit dataset integrity
    prior to zero-as-missing transformation.

    Separates:
    - Raw dataset metadata and identifier columns (audited for patient linkage).
    - Canonical model features (EXPECTED_FEATURES).
    - Target column (EXPECTED_TARGET).
    Guarantees patient identifiers never enter model training.

    Args:
        return_integrity_report: If True, returns a tuple (df_clean, integrity_report).
                                  If False, returns df_clean (preserves backward compatibility).
        raw_df: Optional raw DataFrame to use instead of reading from disk. Useful for testing.
    """
    if raw_df is not None:
        if isinstance(raw_df, pd.DataFrame):
            df_raw = raw_df.copy()
        else:
            raise TypeError(f"raw_df must be a pandas DataFrame, got {type(raw_df)}.")
    else:
        raw = load_raw_dataset()
        if isinstance(raw, pd.DataFrame):
            df_raw = raw.copy()
        else:
            raise TypeError(
                "load_raw_dataset() did not return a pandas DataFrame. "
                "Adapt load_dataframe() to the actual return type of your loader."
            )

    if df_raw.empty:
        raise ValueError("Dataset is empty.")

    # 1. Schema Validation for Required Features and Target
    required = list(EXPECTED_FEATURES) + [EXPECTED_TARGET]
    missing = [c for c in required if c not in df_raw.columns]
    if missing:
        raise ValueError(
            f"Raw dataset is missing expected columns: {missing}. "
            f"Available columns: {list(df_raw.columns)}"
        )

    # 2. Malformed Non-Numeric Value Detection on Canonical Features
    for col in EXPECTED_FEATURES:
        feat_series = df_raw[col]
        # Distinguish existing missing values from malformed non-numeric values
        na_mask = feat_series.isna()
        numeric_coerced = pd.to_numeric(feat_series, errors="coerce")
        malformed_mask = (~na_mask) & numeric_coerced.isna()
        if malformed_mask.any():
            bad_indices = df_raw.index[malformed_mask].tolist()
            bad_values = feat_series.loc[malformed_mask].tolist()
            raise ValueError(
                f"Feature '{col}' contains {len(bad_indices)} malformed non-numeric value(s) "
                f"at row index/indices {bad_indices}: {bad_values[:5]}. "
                "Invalid non-numeric values must not be silently coerced to NaN."
            )

    # 3. Target Column Validation
    target_series = df_raw[EXPECTED_TARGET]
    target_na = target_series.isna()
    target_coerced = pd.to_numeric(target_series, errors="coerce")
    target_malformed = (~target_na) & target_coerced.isna()
    if target_malformed.any():
        bad_indices = df_raw.index[target_malformed].tolist()
        bad_values = target_series.loc[target_malformed].tolist()
        raise ValueError(
            f"Target column '{EXPECTED_TARGET}' contains {len(bad_indices)} malformed non-numeric "
            f"value(s) at row index/indices {bad_indices}: {bad_values[:5]}."
        )
    if target_na.any():
        raise ValueError("Target contains missing or NaN values.")

    # 4. Infinite Value Validation (+inf/-inf)
    for col in EXPECTED_FEATURES:
        numeric_col = pd.to_numeric(df_raw[col], errors="coerce")
        inf_count = int(np.isinf(numeric_col).sum())
        if inf_count > 0:
            raise ValueError(
                f"Feature '{col}' contains {inf_count} infinite values (+inf/-inf). "
                "Infinite values must be addressed before preprocessing."
            )
    if np.isinf(target_coerced).any():
        raise ValueError("Target contains infinite values.")

    labels = set(target_coerced.unique().tolist())
    if labels != {0, 1}:
        raise ValueError(f"Expected binary target labels {{0, 1}}, got {labels}.")

    # 5. Check Usable Numeric Values
    for col in EXPECTED_FEATURES:
        if df_raw[col].isna().all():
            raise ValueError(f"Feature '{col}' contains no usable numeric values.")

    # 6. Audit Full Raw Dataset (Preserving Metadata & Patient Identifiers)
    # The full raw dataframe is passed to audit_dataset_integrity to detect any patient IDs or metadata
    integrity_report = audit_dataset_integrity(df_raw)

    LOGGER.info(
        "Dataset integrity audit: %d rows, %d canonical features, SHA-256=%s... "
        "(exact duplicates: %d, feature duplicates: %d, conflicting labels: %d, patient IDs present: %s)",
        integrity_report["total_rows"],
        integrity_report["total_features"],
        integrity_report["fingerprint"]["sha256"][:12],
        integrity_report["exact_duplicates"]["total_rows_involved"],
        integrity_report["feature_duplicates"]["total_rows_involved"],
        integrity_report["conflicting_label_duplicates"]["total_rows_involved"],
        integrity_report["patient_identifier_audit"]["patient_identifiers_present"],
    )

    # 7. Strictly Separate Modeling Features and Target from Non-Modeling Metadata
    # Patient identifiers, subject IDs, or unstructured metadata are excluded here
    df_clean = pd.DataFrame(index=df_raw.index)
    for col in EXPECTED_FEATURES:
        df_clean[col] = pd.to_numeric(df_raw[col], errors="coerce")
    df_clean[EXPECTED_TARGET] = pd.to_numeric(df_raw[EXPECTED_TARGET], errors="coerce")

    # 8. Apply documented Pima zero-as-missing convention on canonical features
    for col in set(ZERO_AS_MISSING).intersection(df_clean.columns):
        df_clean.loc[df_clean[col] == 0, col] = np.nan

    if return_integrity_report:
        return df_clean, integrity_report
    return df_clean


def build_model_factories(config: dict) -> dict[str, Callable[[], torch.nn.Module]]:
    """
    Create architecture factories for Baseline Transformer, Scenario A, and Scenario B.

    Binds configuration settings correctly:
    - Tabular Transformer: Reads 'models.tabular_transformer' (with backward-compatible
      fallback to 'models.transformer').
    - AFON Dropout: Reads 'models.transformer_afon.afon.dropout' (with fallback to
      'models.transformer_afon.afon_dropout').
    - AFON Mechanisms: Reads selection, weighting, transformation, reliability flags.
    """
    model_cfg = config.get("models", {})

    # 1. Baseline Transformer Configuration Binding
    transformer_cfg = model_cfg.get("tabular_transformer")
    if transformer_cfg is None:
        transformer_cfg = model_cfg.get("transformer", {})
        if transformer_cfg:
            LOGGER.info("Resolved baseline Transformer config via legacy key 'models.transformer'.")
        else:
            LOGGER.warning(
                "Neither 'models.tabular_transformer' nor 'models.transformer' found in config. "
                "Using standard baseline transformer defaults."
            )
    else:
        LOGGER.info("Resolved baseline Transformer config from 'models.tabular_transformer'.")

    # 2. AFON Configuration Binding (Internal & External)
    transformer_afon_cfg = model_cfg.get("transformer_afon", {})
    afon_block_cfg = transformer_afon_cfg.get("afon", {})
    if not isinstance(afon_block_cfg, dict):
        afon_block_cfg = {}

    # Extract architectural hyperparameters
    input_dim = int(transformer_cfg.get("input_dim", len(EXPECTED_FEATURES)))
    embed_dim = int(transformer_cfg.get("embed_dim", 32))
    num_heads = int(transformer_cfg.get("num_heads", 4))
    depth = int(transformer_cfg.get("depth", 2))
    ffn_multiplier = int(transformer_cfg.get("ffn_multiplier", 2))
    dropout = float(transformer_cfg.get("dropout", 0.1))

    # Read AFON dropout from nested afon.dropout first, fallback to afon_dropout
    if "dropout" in afon_block_cfg:
        afon_dropout = float(afon_block_cfg["dropout"])
    elif "afon_dropout" in transformer_afon_cfg:
        afon_dropout = float(transformer_afon_cfg["afon_dropout"])
    else:
        afon_dropout = 0.1

    # Read AFON mechanism ablation flags
    use_selection = bool(afon_block_cfg.get("use_selection", True))
    use_weighting = bool(afon_block_cfg.get("use_weighting", True))
    use_transformation = bool(afon_block_cfg.get("use_transformation", True))
    use_reliability = bool(afon_block_cfg.get("use_reliability", True))

    LOGGER.info(
        "Model factory configuration: embed_dim=%d, num_heads=%d, depth=%d, "
        "ffn_multiplier=%d, dropout=%.3f, afon_dropout=%.3f",
        embed_dim, num_heads, depth, ffn_multiplier, dropout, afon_dropout,
    )

    if scenario_a_module is None:
        raise ImportError(
            "Could not import models.scenario_a_transformer. "
            "Scenario A is required for this research comparison."
        )

    scenario_a_class = next(
        (
            getattr(scenario_a_module, name)
            for name in SCENARIO_A_CLASS_CANDIDATES
            if hasattr(scenario_a_module, name)
        ),
        None,
    )
    if scenario_a_class is None:
        available = [
            name for name in dir(scenario_a_module)
            if not name.startswith("_") and isinstance(
                getattr(scenario_a_module, name), type
            )
        ]
        raise ImportError(
            "Could not identify the Scenario A model class in "
            "models/scenario_a_transformer.py. "
            f"Available classes: {available}. Add the correct class name to "
            "SCENARIO_A_CLASS_CANDIDATES."
        )

    common = dict(
        input_dim=input_dim,
        embed_dim=embed_dim,
        num_heads=num_heads,
        depth=depth,
        ffn_multiplier=ffn_multiplier,
        dropout=dropout,
    )
    afon_common = dict(
        afon_dropout=afon_dropout,
        use_selection=use_selection,
        use_weighting=use_weighting,
        use_transformation=use_transformation,
        use_reliability=use_reliability,
    )

    if ScenarioAControlTransformer is None:
        raise ImportError(
            "Could not import models.scenario_a_control.ScenarioAControlTransformer. "
            "Scenario A Control is required for the 5-way cross-validation benchmark."
        )

    if ScenarioBControlTransformer is None:
        raise ImportError(
            "Could not import models.scenario_b_control.ScenarioBControlTransformer. "
            "Scenario B Control is required for the 5-way cross-validation benchmark."
        )

    return {
        "Transformer Baseline": lambda: TabularTransformer(**common),
        "Scenario A Control": lambda: ScenarioAControlTransformer(
            **common, control_dropout=afon_dropout
        ),
        "Scenario A - External AFON": lambda: scenario_a_class(
            **common, **afon_common
        ),
        "Scenario B Control": lambda: ScenarioBControlTransformer(
            **common, control_dropout=afon_dropout
        ),
        "Scenario B - Internal AFON": lambda: TransformerAFON(
            **common, **afon_common
        ),
    }


def prepare_fold_data(
    X: Union[np.ndarray, pd.DataFrame],
    y: Union[np.ndarray, pd.Series],
    outer_train_idx: np.ndarray,
    outer_test_idx: np.ndarray,
    inner_validation_fraction: float,
    split_seed: int,
    feature_names: Optional[List[str]] = None,
) -> dict:
    """
    Make an inner train/validation split from the outer training fold.
    Fit imputer and scaler strictly on inner training data, then transform validation
    and outer test data with those fitted objects.

    Enforces canonical feature identity and ordering:
    - Passes named pandas DataFrames to SimpleImputer and StandardScaler.
    - Explicitly validates that imputer and scaler record feature_names_in_ matching
      the canonical EXPECTED_FEATURES sequence.
    - Converts transformed data to float32 NumPy arrays for model training compatibility.
    - Note: n_features_in_ validates feature dimensionality, whereas feature_names_in_
      verifies exact feature identity and order.
    """
    canonical_features = list(EXPECTED_FEATURES) if feature_names is None else list(feature_names)

    # 1. Normalize X to a pandas DataFrame with validated canonical feature columns
    if isinstance(X, pd.DataFrame):
        actual_cols = list(X.columns)
        if actual_cols != canonical_features:
            raise ValueError(
                f"DataFrame columns or ordering do not match expected canonical features.\n"
                f"Expected: {canonical_features}\n"
                f"Found:    {actual_cols}"
            )
        df_X = X.copy()
    elif isinstance(X, np.ndarray):
        if X.shape[1] != len(canonical_features):
            raise ValueError(
                f"NumPy array feature dimension {X.shape[1]} does not match "
                f"expected feature count {len(canonical_features)}."
            )
        df_X = pd.DataFrame(X, columns=canonical_features)
    else:
        raise TypeError(f"X must be a pandas DataFrame or numpy ndarray, got {type(X)}.")

    # 2. Normalize y to 1D NumPy array
    y_arr = y.to_numpy() if isinstance(y, (pd.Series, pd.DataFrame)) else np.asarray(y)

    outer_y = y_arr[outer_train_idx]
    inner_train_idx, inner_val_idx = train_test_split(
        outer_train_idx,
        test_size=inner_validation_fraction,
        random_state=split_seed,
        stratify=outer_y,
    )

    df_inner_train = df_X.iloc[inner_train_idx].copy()
    df_inner_val = df_X.iloc[inner_val_idx].copy()
    df_outer_test = df_X.iloc[outer_test_idx].copy()

    # Assert exact feature names and order before fitting
    if list(df_inner_train.columns) != canonical_features:
        raise ValueError("Inner train DataFrame columns do not match canonical feature order.")

    # 3. Fit SimpleImputer on named DataFrame
    imputer = SimpleImputer(strategy="median")
    X_inner_train_imp = imputer.fit_transform(df_inner_train)
    X_inner_val_imp = imputer.transform(df_inner_val)
    X_outer_test_imp = imputer.transform(df_outer_test)

    # Validate fitted feature names on imputer
    if hasattr(imputer, "feature_names_in_"):
        fitted_imputer_features = list(imputer.feature_names_in_)
        if fitted_imputer_features != canonical_features:
            raise ValueError(
                f"SimpleImputer fitted feature names do not match canonical order.\n"
                f"Expected: {canonical_features}\n"
                f"Fitted:   {fitted_imputer_features}"
            )

    # Wrap imputed numpy arrays back into DataFrames preserving exact column names and order
    df_inner_train_imp = pd.DataFrame(X_inner_train_imp, columns=canonical_features)
    df_inner_val_imp = pd.DataFrame(X_inner_val_imp, columns=canonical_features)
    df_outer_test_imp = pd.DataFrame(X_outer_test_imp, columns=canonical_features)

    # 4. Fit StandardScaler on named DataFrame
    scaler = StandardScaler()
    X_inner_train_scaled = scaler.fit_transform(df_inner_train_imp)
    X_inner_val_scaled = scaler.transform(df_inner_val_imp)
    X_outer_test_scaled = scaler.transform(df_outer_test_imp)

    # Validate fitted feature names on scaler
    if hasattr(scaler, "feature_names_in_"):
        fitted_scaler_features = list(scaler.feature_names_in_)
        if fitted_scaler_features != canonical_features:
            raise ValueError(
                f"StandardScaler fitted feature names do not match canonical order.\n"
                f"Expected: {canonical_features}\n"
                f"Fitted:   {fitted_scaler_features}"
            )

    # Explicit dimensionality check
    expected_dim = len(canonical_features)
    for partition_name, arr in [
        ("X_inner_train_scaled", X_inner_train_scaled),
        ("X_inner_val_scaled", X_inner_val_scaled),
        ("X_outer_test_scaled", X_outer_test_scaled),
    ]:
        if arr.shape[1] != expected_dim:
            raise ValueError(
                f"Preprocessing altered feature dimension in {partition_name}: "
                f"expected {expected_dim}, got {arr.shape[1]}."
            )

    return {
        "X_train": X_inner_train_scaled.astype(np.float32),
        "y_train": y_arr[inner_train_idx].astype(np.float32),
        "X_val": X_inner_val_scaled.astype(np.float32),
        "y_val": y_arr[inner_val_idx].astype(np.float32),
        "X_test": X_outer_test_scaled.astype(np.float32),
        "y_test": y_arr[outer_test_idx].astype(np.float32),
        "feature_names": canonical_features,
        "inner_train_indices": inner_train_idx,
        "inner_val_indices": inner_val_idx,
        "outer_test_indices": outer_test_idx,
        "imputer_statistics": imputer.statistics_.tolist(),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
    }


def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    """Construct a PyTorch DataLoader with reproducible Generator seeding for shuffle."""
    dataset = TensorDataset(
        torch.from_numpy(X.astype(np.float32)),
        torch.from_numpy(y.astype(np.float32)).reshape(-1, 1),
    )
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        drop_last=False,
    )


def mean_ci(values: list[float], confidence: float = 0.95) -> dict:
    """Student-t interval across fold-level values; interpret cautiously."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci_lower": None, "ci_upper": None}
    mean = float(np.mean(arr))
    if n == 1:
        return {
            "n": 1, "mean": mean, "std": None,
            "ci_lower": None, "ci_upper": None,
        }
    std = float(np.std(arr, ddof=1))
    half = float(stats.t.ppf((1 + confidence) / 2, n - 1) * std / np.sqrt(n))
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci_lower": mean - half,
        "ci_upper": mean + half,
    }


def paired_fold_comparison(
    baseline_values: list[float],
    afon_values: list[float],
) -> dict:
    """
    Descriptive paired fold comparison. Fold scores are dependent because
    training sets overlap, so p-values must not be treated as definitive.
    """
    a = np.asarray(baseline_values, dtype=float)
    b = np.asarray(afon_values, dtype=float)
    valid = np.isfinite(a) & np.isfinite(b)
    differences = b[valid] - a[valid]
    result = {"n_folds": int(len(differences)), "differences": differences.tolist()}
    result["mean_difference_ci"] = mean_ci(differences.tolist())

    if len(differences) >= 2 and not np.allclose(differences, differences[0]):
        try:
            result["paired_t_test"] = {
                "statistic": float(stats.ttest_rel(b[valid], a[valid]).statistic),
                "p_value": float(stats.ttest_rel(b[valid], a[valid]).pvalue),
            }
        except Exception:
            result["paired_t_test"] = None
        try:
            w = stats.wilcoxon(differences)
            result["wilcoxon"] = {
                "statistic": float(w.statistic),
                "p_value": float(w.pvalue),
            }
        except Exception:
            result["wilcoxon"] = None
    else:
        result["paired_t_test"] = None
        result["wilcoxon"] = None

    result["interpretation_warning"] = (
        "Outer-fold training sets overlap. Conventional paired-test p-values "
        "are exploratory and should not be interpreted as definitive evidence."
    )
    return result


def resolve_output_dir(
    output_dir: str | Path,
    unique_dir: bool = True,
    run_id: Optional[str] = None,
) -> Tuple[Path, Path]:
    """
    Establish structured, non-destructive output paths.

    Returns:
        (base_output_dir, active_run_dir)
    """
    base = Path(output_dir)
    if not base.is_absolute():
        base = PROJECT_ROOT / base

    if run_id:
        active = base / run_id
    elif unique_dir:
        timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        active = base / timestamp
    else:
        active = base

    return base, active


def run_cross_validation(
    config_path: str = "config.yaml",
    n_splits: Optional[int] = None,
    base_seed: int = 42,
    output_dir: str = "outputs/cross_validation",
    device: Optional[str] = None,
    unique_dir: bool = True,
    run_id: Optional[str] = None,
    df_raw: Optional[pd.DataFrame] = None,
) -> dict:
    """
    Execute 5-fold stratified cross-validation comparing Tabular Transformer,
    Scenario A, and Scenario B under identical partitions and training conditions.
    """
    config = load_config(config_path)

    # 1. Training Hyperparameter Bindings from config.yaml
    cv_cfg = config.get("cross_validation", {})
    training_cfg = config.get("training", {})

    batch_size = int(cv_cfg.get("batch_size", training_cfg.get("batch_size", 32)))
    max_epochs = int(cv_cfg.get("max_epochs", training_cfg.get("max_epochs", 100)))
    patience = int(
        cv_cfg.get(
            "early_stopping_patience",
            cv_cfg.get(
                "patience",
                training_cfg.get("early_stopping_patience", training_cfg.get("patience", 15)),
            ),
        )
    )
    learning_rate = float(
        cv_cfg.get("learning_rate", cv_cfg.get("lr", training_cfg.get("learning_rate", training_cfg.get("lr", 0.001))))
    )
    weight_decay = float(cv_cfg.get("weight_decay", training_cfg.get("weight_decay", 1e-4)))
    min_delta = float(cv_cfg.get("min_delta", training_cfg.get("min_delta", 1e-4)))
    gradient_clip_norm = cv_cfg.get("gradient_clip_norm", training_cfg.get("gradient_clip_norm", 1.0))
    if gradient_clip_norm is not None:
        gradient_clip_norm = float(gradient_clip_norm)

    scheduler_type = str(cv_cfg.get("scheduler", training_cfg.get("scheduler", "none"))).lower().strip()
    use_class_weights = bool(cv_cfg.get("use_class_weights", training_cfg.get("use_class_weights", False)))

    inner_val_fraction = float(
        cv_cfg.get("inner_validation_fraction", training_cfg.get("cv_inner_validation_fraction", 0.15))
    )
    if not 0.05 <= inner_val_fraction <= 0.4:
        raise ValueError("inner_validation_fraction must be between 0.05 and 0.40.")

    # Number of folds: explicit argument overrides config cross_validation.n_splits overrides repeated_experiments.cv_folds
    if n_splits is None:
        n_splits = int(
            cv_cfg.get("n_splits", config.get("repeated_experiments", {}).get("cv_folds", 5))
        )

    selected_device = device or config.get("project", {}).get("device", "cpu")

    LOGGER.info(
        "Hyperparameters bound: lr=%.6f, weight_decay=%.6f, max_epochs=%d, "
        "patience=%d, min_delta=%.6f, scheduler='%s', use_class_weights=%s, device='%s'",
        learning_rate, weight_decay, max_epochs, patience, min_delta,
        scheduler_type, use_class_weights, selected_device,
    )

    df, integrity_report = load_dataframe(return_integrity_report=True, raw_df=df_raw)
    df_features = df[list(EXPECTED_FEATURES)].copy()
    X = df_features.to_numpy(dtype=np.float64)
    y = df[EXPECTED_TARGET].to_numpy(dtype=np.int64)

    class_counts = np.bincount(y, minlength=2)
    if class_counts.min() < n_splits:
        raise ValueError(
            f"Each class needs at least {n_splits} observations; "
            f"class counts are {class_counts.tolist()}."
        )

    # 2. Output Directory Isolation & Pre-flight Report Persistence
    # Placed immediately after dataset audit, before model factory construction,
    # ensuring report preservation even if subsequent architecture initialization fails.
    base_dir, root = resolve_output_dir(
        output_dir=output_dir, unique_dir=unique_dir, run_id=run_id
    )
    checkpoints_dir = root / "checkpoints"
    logs_dir = root / "logs"
    folds_dir = root / "folds"
    predictions_dir = root / "predictions"
    figures_dir = root / "figures"
    reports_dir = root / "reports"

    for d in (root, checkpoints_dir, logs_dir, folds_dir, predictions_dir, figures_dir, reports_dir):
        d.mkdir(parents=True, exist_ok=True)

    save_dataset_integrity_reports(
        integrity_report=integrity_report,
        root=root,
        reports_dir=reports_dir,
    )

    # 3. Model Factory Construction & Dynamic Trainable Parameter Inspection
    factories = build_model_factories(config)

    model_param_counts = {}
    for name, factory in factories.items():
        sample_model = factory()
        count = sum(p.numel() for p in sample_model.parameters() if p.requires_grad)
        model_param_counts[name] = count
        LOGGER.info("Architecture '%s': %d trainable parameters", name, count)
        del sample_model

    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=base_seed,
    )

    all_results: dict[str, list[dict]] = {name: [] for name in factories}
    fold_metadata = []

    LOGGER.info(
        "Starting %d-fold stratified CV: n=%d, class counts=%s, models=%s",
        n_splits, len(y), class_counts.tolist(), list(factories),
    )
    LOGGER.info("Active experiment outputs scoped to: %s", root.resolve())

    for fold_number, (outer_train_idx, outer_test_idx) in enumerate(
        splitter.split(X, y), start=1
    ):
        fold_seed = base_seed + fold_number * 1000
        LOGGER.info("Starting fold %d/%d", fold_number, n_splits)

        fold_data = prepare_fold_data(
            X=df_features,
            y=y,
            outer_train_idx=outer_train_idx,
            outer_test_idx=outer_test_idx,
            inner_validation_fraction=inner_val_fraction,
            split_seed=fold_seed,
            feature_names=list(EXPECTED_FEATURES),
        )

        fold_metadata.append({
            "fold": fold_number,
            "outer_train_indices": outer_train_idx.tolist(),
            "outer_test_indices": outer_test_idx.tolist(),
            "inner_train_indices": fold_data["inner_train_indices"].tolist(),
            "inner_validation_indices": fold_data["inner_val_indices"].tolist(),
            "imputer_statistics": fold_data["imputer_statistics"],
            "scaler_mean": fold_data["scaler_mean"],
            "scaler_scale": fold_data["scaler_scale"],
            "outer_test_class_counts": np.bincount(
                fold_data["y_test"].astype(int), minlength=2
            ).tolist(),
        })

        # Recreate loaders for every model with the same generator seed.
        # This guarantees identical mini-batch sequence across competing models within this fold.
        for model_name, model_factory in factories.items():
            model_seed = fold_seed
            set_reproducible_seed(model_seed)

            train_loader = make_loader(
                fold_data["X_train"], fold_data["y_train"],
                batch_size, True, seed=fold_seed,
            )
            val_loader = make_loader(
                fold_data["X_val"], fold_data["y_val"],
                batch_size, False, seed=fold_seed,
            )
            test_loader = make_loader(
                fold_data["X_test"], fold_data["y_test"],
                batch_size, False, seed=fold_seed,
            )

            model = model_factory()
            model_slug = f"{get_model_slug(model_name)}_fold{fold_number}"

            # 3. Optimizer & Scheduler Construction
            if scheduler_type == "cosine":
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=learning_rate,
                    weight_decay=weight_decay,
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=max_epochs
                )
            elif scheduler_type == "plateau":
                optimizer = torch.optim.AdamW(
                    model.parameters(),
                    lr=learning_rate,
                    weight_decay=weight_decay,
                )
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode="min"
                )
            else:
                # Default: Trainer instantiates AdamW with learning_rate and weight_decay
                optimizer = None
                scheduler = None

            # 4. Configurable Loss Function & Positive Class Weighting
            if use_class_weights:
                pos_count = int(np.sum(fold_data["y_train"] == 1))
                neg_count = int(np.sum(fold_data["y_train"] == 0))
                pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0
                if get_loss_function is not None:
                    loss_fn = get_loss_function(pos_weight=pos_weight, device=str(selected_device))
                else:
                    weight_tensor = torch.tensor([pos_weight], dtype=torch.float32, device=selected_device)
                    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight_tensor)
            else:
                if get_loss_function is not None:
                    loss_fn = get_loss_function(pos_weight=None, device=str(selected_device))
                else:
                    loss_fn = torch.nn.BCEWithLogitsLoss()

            trainer = Trainer(
                model=model,
                optimizer=optimizer,
                loss_fn=loss_fn,
                scheduler=scheduler,
                device=str(selected_device),
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                gradient_clip_norm=gradient_clip_norm,
                checkpoint_dir=str(checkpoints_dir),
                model_name=model_slug,
                save_history=False,
            )

            history = trainer.fit(
                train_loader,
                val_loader,
                max_epochs=max_epochs,
                early_stopping_patience=patience,
                min_delta=min_delta,
            )

            # Save fold-specific history log directly to isolated logs directory
            history_path = logs_dir / f"{model_slug}_history.json"
            with history_path.open("w", encoding="utf-8") as f:
                json.dump(json_safe(history), f, indent=2)

            probabilities = np.asarray(
                trainer.predict_proba(test_loader)
            ).reshape(-1)
            y_true = fold_data["y_test"].astype(int)

            if len(probabilities) != len(y_true):
                raise RuntimeError(
                    f"{model_name}, fold {fold_number}: prediction count "
                    f"{len(probabilities)} does not match labels {len(y_true)}."
                )
            if not np.isfinite(probabilities).all():
                raise RuntimeError(
                    f"{model_name}, fold {fold_number}: non-finite predictions."
                )
            if ((probabilities < 0) | (probabilities > 1)).any():
                raise RuntimeError(
                    f"{model_name}, fold {fold_number}: predict_proba returned "
                    "values outside [0, 1]. Check Trainer.predict_proba()."
                )

            metrics = compute_all_metrics(y_true, probabilities)
            record = {
                "fold": fold_number,
                "seed": model_seed,
                "n_train": int(len(fold_data["y_train"])),
                "n_validation": int(len(fold_data["y_val"])),
                "n_test": int(len(y_true)),
                "metrics": json_safe(metrics),
            }
            all_results[model_name].append(record)

            # Save predictions with exact row_index mapping
            prediction_path = predictions_dir / f"{model_slug}.csv"
            pd.DataFrame({
                "row_index": outer_test_idx,
                "y_true": y_true,
                "probability": probabilities,
            }).to_csv(prediction_path, index=False)

            LOGGER.info(
                "%s | fold %d | F1=%s | AUC=%s",
                model_name,
                fold_number,
                metrics.get("f1_score"),
                metrics.get("roc_auc"),
            )

            del trainer, model, train_loader, val_loader, test_loader
            if torch.cuda.is_available() and str(selected_device).startswith("cuda"):
                torch.cuda.empty_cache()

    summaries = {}
    for model_name, fold_records in all_results.items():
        summaries[model_name] = {}
        for metric in METRIC_KEYS:
            values = [
                rec["metrics"].get(metric)
                for rec in fold_records
                if rec["metrics"].get(metric) is not None
            ]
            summaries[model_name][metric] = mean_ci(values)

    # 1. Comparative Analysis vs Reference Baseline (Tabular Transformer)
    # Evaluates the net change of each architectural variant relative to the baseline.
    comparisons = {}
    baseline_name = "Transformer Baseline"
    for comp_name in (
        "Scenario A Control",
        "Scenario A - External AFON",
        "Scenario B Control",
        "Scenario B - Internal AFON",
    ):
        if comp_name in all_results and baseline_name in all_results:
            comparisons[comp_name] = {}
            for metric in METRIC_KEYS:
                baseline_values = [
                    rec["metrics"].get(metric, np.nan)
                    for rec in all_results[baseline_name]
                ]
                comp_values = [
                    rec["metrics"].get(metric, np.nan)
                    for rec in all_results[comp_name]
                ]
                comparisons[comp_name][metric] = paired_fold_comparison(
                    baseline_values, comp_values
                )

    # 2. Structural & Modulation Scientific Controls
    # Isolates adaptive gating mechanisms (S/W/R) from residual/norm depth capacity.
    scientific_comparisons = {}
    control_a_name = "Scenario A Control"
    scenario_a_name = "Scenario A - External AFON"
    control_b_name = "Scenario B Control"
    scenario_b_name = "Scenario B - Internal AFON"

    # Comparison B: Scenario A vs Scenario A Control (isolates external adaptive gating S/W/R)
    if control_a_name in all_results and scenario_a_name in all_results:
        scientific_comparisons["Scenario A vs Scenario A Control"] = {}
        for metric in METRIC_KEYS:
            ctrl_values = [
                rec["metrics"].get(metric, np.nan)
                for rec in all_results[control_a_name]
            ]
            scen_a_values = [
                rec["metrics"].get(metric, np.nan)
                for rec in all_results[scenario_a_name]
            ]
            scientific_comparisons["Scenario A vs Scenario A Control"][metric] = paired_fold_comparison(
                ctrl_values, scen_a_values
            )

    # Comparison D: Scenario B vs Scenario B Control (isolates internal adaptive gating S/W/R)
    if control_b_name in all_results and scenario_b_name in all_results:
        scientific_comparisons["Scenario B vs Scenario B Control"] = {}
        for metric in METRIC_KEYS:
            ctrl_values = [
                rec["metrics"].get(metric, np.nan)
                for rec in all_results[control_b_name]
            ]
            scen_b_values = [
                rec["metrics"].get(metric, np.nan)
                for rec in all_results[scenario_b_name]
            ]
            scientific_comparisons["Scenario B vs Scenario B Control"][metric] = paired_fold_comparison(
                ctrl_values, scen_b_values
            )

    # Comparison E: Scenario B vs Scenario A (internal vs external AFON placement)
    if scenario_a_name in all_results and scenario_b_name in all_results:
        scientific_comparisons["Scenario B vs Scenario A"] = {}
        for metric in METRIC_KEYS:
            scen_a_values = [
                rec["metrics"].get(metric, np.nan)
                for rec in all_results[scenario_a_name]
            ]
            scen_b_values = [
                rec["metrics"].get(metric, np.nan)
                for rec in all_results[scenario_b_name]
            ]
            scientific_comparisons["Scenario B vs Scenario A"][metric] = paired_fold_comparison(
                scen_a_values, scen_b_values
            )

    # Comparison F: Scenario B Control vs Scenario A Control (internal vs external unmodulated capacity)
    if control_a_name in all_results and control_b_name in all_results:
        scientific_comparisons["Scenario B Control vs Scenario A Control"] = {}
        for metric in METRIC_KEYS:
            ctrl_a_values = [
                rec["metrics"].get(metric, np.nan)
                for rec in all_results[control_a_name]
            ]
            ctrl_b_values = [
                rec["metrics"].get(metric, np.nan)
                for rec in all_results[control_b_name]
            ]
            scientific_comparisons["Scenario B Control vs Scenario A Control"][metric] = paired_fold_comparison(
                ctrl_a_values, ctrl_b_values
            )

    result = {
        "experiment": "AFON-TAB Stratified Cross-Validation",
        "n_splits": n_splits,
        "base_seed": base_seed,
        "dataset_rows": int(len(df)),
        "features": list(EXPECTED_FEATURES),
        "target": EXPECTED_TARGET,
        "class_counts": {
            "0": int(class_counts[0]),
            "1": int(class_counts[1]),
        },
        "device": str(selected_device),
        "models": list(factories),
        "model_parameter_counts": model_param_counts,
        "parameter_differences": {
            "scenario_a_control_minus_baseline": (
                model_param_counts.get("Scenario A Control", 20129)
                - model_param_counts.get("Transformer Baseline", 17953)
            ),
            "scenario_a_minus_scenario_a_control": (
                model_param_counts.get("Scenario A - External AFON", 23297)
                - model_param_counts.get("Scenario A Control", 20129)
            ),
            "scenario_a_minus_baseline": (
                model_param_counts.get("Scenario A - External AFON", 23297)
                - model_param_counts.get("Transformer Baseline", 17953)
            ),
            "scenario_b_control_minus_baseline": (
                model_param_counts.get("Scenario B Control", 22305)
                - model_param_counts.get("Transformer Baseline", 17953)
            ),
            "scenario_b_minus_scenario_b_control": (
                model_param_counts.get("Scenario B - Internal AFON", 28641)
                - model_param_counts.get("Scenario B Control", 22305)
            ),
            "scenario_b_minus_baseline": (
                model_param_counts.get("Scenario B - Internal AFON", 28641)
                - model_param_counts.get("Transformer Baseline", 17953)
            ),
            "scenario_b_minus_scenario_a": (
                model_param_counts.get("Scenario B - Internal AFON", 28641)
                - model_param_counts.get("Scenario A - External AFON", 23297)
            ),
            "scenario_b_control_minus_scenario_a_control": (
                model_param_counts.get("Scenario B Control", 22305)
                - model_param_counts.get("Scenario A Control", 20129)
            ),
        },
        "scientific_interpretation_guide": {
            "comparison_A_baseline_to_scenario_a_control": (
                "Evaluates the performance impact of adding an external unmodulated transformation-residual "
                "block and LayerNorm (+2,176 parameters) without adaptive feature modulation."
            ),
            "comparison_B_scenario_a_control_to_scenario_a": (
                "Evaluates the marginal contribution of external adaptive S/W/R modulation (+3,168 parameters) "
                "relative to an unmodulated transformation-residual block of identical topology."
            ),
            "comparison_C_baseline_to_scenario_b_control": (
                "Evaluates the performance impact of inserting internal unmodulated transformation-residual "
                "blocks and LayerNorm across all depth layers (+4,352 parameters) without adaptive modulation."
            ),
            "comparison_D_scenario_b_control_to_scenario_b": (
                "Evaluates the marginal contribution of internal adaptive S/W/R modulation (+6,336 parameters) "
                "relative to internal unmodulated transformation-residual blocks of identical topology."
            ),
            "comparison_E_scenario_a_to_scenario_b": (
                "Compares external (input token level) versus internal (block level) AFON placement, "
                "noting that Scenario B has higher architectural capacity (+5,344 parameters over Scenario A)."
            ),
            "comparison_F_scenario_a_control_to_scenario_b_control": (
                "Compares external versus internal unmodulated transformation capacity (+2,176 parameters) "
                "independent of any gating mechanisms."
            ),
        },
        "hyperparameters": {
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "max_epochs": max_epochs,
            "early_stopping_patience": patience,
            "min_delta": min_delta,
            "scheduler": scheduler_type,
            "use_class_weights": use_class_weights,
            "batch_size": batch_size,
            "inner_validation_fraction": inner_val_fraction,
            "n_splits": n_splits,
            "base_seed": base_seed,
            "gradient_clip_norm": gradient_clip_norm,
        },
        "output_directory": str(root),
        "fold_results": all_results,
        "summary": summaries,
        "paired_comparisons_vs_transformer_baseline": comparisons,
        "paired_comparisons_scientific_controls": scientific_comparisons,
        "dataset_integrity": integrity_report,
        "statistical_caveat": (
            "Fold-level observations are dependent because training folds overlap. "
            "Confidence intervals and paired tests are exploratory summaries, "
            "not definitive independent-sample inference."
        ),
    }

    # Save full machine-readable results
    with (root / "cross_validation_results.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(result), f, indent=2, allow_nan=False)
    with (reports_dir / "cross_validation_results.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(result), f, indent=2, allow_nan=False)

    # Save fold metadata
    with (root / "fold_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(fold_metadata), f, indent=2, allow_nan=False)
    with (folds_dir / "fold_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(json_safe(fold_metadata), f, indent=2, allow_nan=False)

    # Generate and save formatted summary tables (CSV and Markdown)
    summary_rows = []
    for model_name, metric_summaries in summaries.items():
        row = {"Model": model_name}
        for metric, stats_dict in metric_summaries.items():
            mean = stats_dict["mean"]
            std = stats_dict["std"]
            row[metric] = (
                f"{mean:.4f} ± {std:.4f}"
                if mean is not None and std is not None
                else "undefined"
            )
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(root / "cross_validation_summary.csv", index=False)
    df_summary.to_csv(reports_dir / "cross_validation_summary.csv", index=False)
    _safe_to_markdown(df_summary, root / "cross_validation_summary.md")
    _safe_to_markdown(df_summary, reports_dir / "cross_validation_summary.md")

    # Record latest run pointer if unique directory was created
    if unique_dir:
        try:
            with (base_dir / "latest_run.txt").open("w", encoding="utf-8") as f:
                f.write(f"{root.resolve()}\n")
        except Exception as e:
            LOGGER.debug("Could not write latest_run.txt: %s", e)

    LOGGER.info("Cross-validation completed successfully. Results saved to %s", root.resolve())
    return result


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    run_cross_validation()
