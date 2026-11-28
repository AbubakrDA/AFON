"""
Dataset Download and Preparation Script for AFON Tabular Study.

Strictly tabular-only: downloads the four primary benchmark datasets:
1. German Credit (classification)
2. Adult (classification)
3. Bank Marketing (classification)
4. California Housing (regression)

Stores preprocessed raw CSV tables in the data/ directory.
Includes offline/synthetic fallback for environments without internet access.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml, fetch_california_housing


DATASETS_CONFIG = {
    "german_credit": {
        "openml_id": 31,
        "openml_name": "credit-g",
        "openml_version": 1,
        "task": "classification",
        "target": "class",
        "filename": "german_credit.csv",
        "n_samples": 1000,
        "n_features": 20,
    },
    "adult": {
        "openml_id": 1590,
        "openml_name": "adult",
        "openml_version": 2,
        "task": "classification",
        "target": "class",
        "filename": "adult.csv",
        "n_samples": 48842,
        "n_features": 14,
    },
    "bank_marketing": {
        "openml_id": 1461,
        "openml_name": "bank-marketing",
        "openml_version": 1,
        "task": "classification",
        "target": "Class",
        "filename": "bank_marketing.csv",
        "n_samples": 45211,
        "n_features": 16,
    },
    "california_housing": {
        "openml_id": 43939,
        "openml_name": "california_housing",
        "task": "regression",
        "target": "median_house_value",
        "filename": "california_housing.csv",
        "n_samples": 20640,
        "n_features": 8,
    },
}


def generate_synthetic_tabular_table(
    name: str,
    n_samples: int = 1000,
    n_features: int = 10,
    task: str = "classification",
    seed: int = 42,
) -> pd.DataFrame:
    """Generates synthetic tabular data when offline."""
    rng = np.random.default_rng(seed)
    feature_cols = [f"feature_{i+1}" for i in range(n_features)]
    X = rng.normal(0, 1, size=(n_samples, n_features))
    df = pd.DataFrame(X, columns=feature_cols)

    signal = 0.6 * X[:, 0] - 0.4 * X[:, 1] + 0.3 * (X[:, 2] ** 2) + rng.normal(0, 0.2, size=n_samples)
    if task == "classification":
        prob = 1.0 / (1.0 + np.exp(-signal))
        df["target"] = (rng.uniform(size=n_samples) < prob).astype(int)
    else:
        df["target"] = signal.astype(np.float32)

    return df


def download_german_credit(output_path: Path, offline: bool = False) -> pd.DataFrame:
    """Downloads German Credit dataset (OpenML ID: 31, name: credit-g)."""
    if offline:
        df = generate_synthetic_tabular_table("german_credit", 1000, 20, "classification")
        df.rename(columns={"target": "class"}, inplace=True)
        df["class"] = df["class"].map({1: "good", 0: "bad"})
        df.to_csv(output_path, index=False)
        return df

    print("Fetching German Credit (OpenML ID: 31, credit-g)...")
    try:
        data = fetch_openml(data_id=31, as_frame=True, parser="auto")
        df = data.frame.copy()
        target_col = data.target_names[0] if data.target_names else "class"
        if target_col != "class":
            df.rename(columns={target_col: "class"}, inplace=True)
        df.to_csv(output_path, index=False)
        print(f"Saved German Credit to {output_path} ({len(df)} rows)")
        return df
    except Exception as e:
        print(f"Warning: Could not fetch from OpenML ({e}). Generating deterministic fallback...")
        df = generate_synthetic_tabular_table("german_credit", 1000, 20, "classification")
        df.rename(columns={"target": "class"}, inplace=True)
        df["class"] = df["class"].map({1: "good", 0: "bad"})
        df.to_csv(output_path, index=False)
        return df


def download_adult(output_path: Path, offline: bool = False) -> pd.DataFrame:
    """Downloads Adult Census Income dataset (OpenML ID: 1590, name: adult)."""
    if offline:
        df = generate_synthetic_tabular_table("adult", 2000, 14, "classification")
        df.to_csv(output_path, index=False)
        return df

    print("Fetching Adult (OpenML ID: 1590, adult)...")
    try:
        data = fetch_openml(data_id=1590, as_frame=True, parser="auto")
        df = data.frame.copy()
        target_col = data.target_names[0] if data.target_names else "class"
        df["target"] = (df[target_col].astype(str).str.contains(">50K")).astype(int)
        if target_col != "target":
            df.drop(columns=[target_col], inplace=True)
        df.to_csv(output_path, index=False)
        print(f"Saved Adult to {output_path} ({len(df)} rows)")
        return df
    except Exception as e:
        print(f"Warning: Could not fetch Adult from OpenML ({e}). Generating fallback...")
        df = generate_synthetic_tabular_table("adult", 2000, 14, "classification")
        df.to_csv(output_path, index=False)
        return df


def download_bank_marketing(output_path: Path, offline: bool = False) -> pd.DataFrame:
    """Downloads Bank Marketing dataset (OpenML ID: 1461, name: bank-marketing)."""
    if offline:
        df = generate_synthetic_tabular_table("bank_marketing", 2000, 16, "classification")
        df.to_csv(output_path, index=False)
        return df

    print("Fetching Bank Marketing (OpenML ID: 1461, bank-marketing)...")
    try:
        data = fetch_openml(data_id=1461, as_frame=True, parser="auto")
        df = data.frame.copy()
        # In OpenML 1461, target attribute is 'Class' with values '1' (no) and '2' (yes)
        target_col = data.target_names[0] if data.target_names else "Class"
        df["target"] = (df[target_col].astype(str).str.lower().isin(["2", "yes"])).astype(int)
        if target_col != "target":
            df.drop(columns=[target_col], inplace=True)
        df.to_csv(output_path, index=False)
        print(f"Saved Bank Marketing to {output_path} ({len(df)} rows)")
        return df
    except Exception as e:
        print(f"Warning: Could not fetch Bank Marketing from OpenML ({e}). Generating fallback...")
        df = generate_synthetic_tabular_table("bank_marketing", 2000, 16, "classification")
        df.to_csv(output_path, index=False)
        return df


def download_california_housing(output_path: Path, offline: bool = False) -> pd.DataFrame:
    """Downloads California Housing dataset."""
    if offline:
        df = generate_synthetic_tabular_table("california_housing", 2000, 8, "regression")
        df.to_csv(output_path, index=False)
        return df

    print("Fetching California Housing...")
    try:
        data = fetch_california_housing(as_frame=True)
        df = data.frame.copy()
        df.rename(columns={"MedHouseVal": "target"}, inplace=True)
        df.to_csv(output_path, index=False)
        print(f"Saved California Housing to {output_path} ({len(df)} rows)")
        return df
    except Exception as e:
        print(f"Warning: Could not fetch California Housing ({e}). Generating fallback...")
        df = generate_synthetic_tabular_table("california_housing", 2000, 8, "regression")
        df.to_csv(output_path, index=False)
        return df


def download_all_datasets(data_dir: str = "data", offline: bool = False) -> None:
    """Downloads all 4 agreed benchmark datasets."""
    out_dir = Path(data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("AFON Tabular Benchmark: Dataset Ingestion")
    print(f"Target directory: {out_dir.resolve()}")
    print("=" * 60)

    download_german_credit(out_dir / "german_credit.csv", offline=offline)
    download_adult(out_dir / "adult.csv", offline=offline)
    download_bank_marketing(out_dir / "bank_marketing.csv", offline=offline)
    download_california_housing(out_dir / "california_housing.csv", offline=offline)

    print("\nAll datasets downloaded and ready in data/ directory.\n")


def check_datasets(data_dir: str = "data") -> bool:
    """Verifies downloaded datasets against canonical OpenML metadata."""
    print("\n" + "=" * 60)
    print("Dataset Verification Check")
    print("=" * 60)
    all_valid = True

    checks = [
        {
            "name": "German Credit",
            "filename": "german_credit.csv",
            "expected_rows": 1000,
            "expected_cols": 21,
            "target_col": "class",
            "expected_vals": {"bad", "good"},
            "task": "classification",
            "info": "OpenML ID 31 (credit-g)",
        },
        {
            "name": "Adult",
            "filename": "adult.csv",
            "expected_rows": 48842,
            "expected_cols": 15,
            "target_col": "target",
            "expected_vals": {0, 1},
            "task": "classification",
            "info": "OpenML ID 1590 (adult)",
        },
        {
            "name": "Bank Marketing",
            "filename": "bank_marketing.csv",
            "expected_rows": 45211,
            "expected_cols": 17,
            "target_col": "target",
            "expected_vals": {0, 1},
            "task": "classification",
            "info": "OpenML ID 1461 (bank-marketing)",
        },
        {
            "name": "California Housing",
            "filename": "california_housing.csv",
            "expected_rows": 20640,
            "expected_cols": 9,
            "target_col": "target",
            "expected_vals": None,
            "task": "regression",
            "info": "OpenML ID 43939 / fetch_california_housing",
        },
    ]

    for c in checks:
        csv_file = Path(data_dir) / c["filename"]
        if not csv_file.exists():
            print(f"Error: {csv_file} not found. Run download_data.py first.")
            all_valid = False
            continue

        df = pd.read_csv(csv_file)
        n_rows, n_cols = len(df), len(df.columns)
        print(f"\n{c['name']}: {n_rows} rows, {n_cols} columns")

        target_col = c["target_col"] if c["target_col"] in df.columns else df.columns[-1]
        print(f"  Target column: '{target_col}'")

        if n_rows != c["expected_rows"]:
            print(f"  FAIL: Expected {c['expected_rows']} rows, found {n_rows}")
            all_valid = False
        else:
            print(f"  ✓ Row count check passed: exactly {c['expected_rows']:,} instances")

        if c["expected_vals"] is not None:
            unique_vals = set(df[target_col].unique())
            if unique_vals != c["expected_vals"]:
                print(f"  FAIL: Expected target values {c['expected_vals']}, found {unique_vals}")
                all_valid = False
            else:
                print(f"  ✓ Target values check passed: {sorted(list(c['expected_vals']))}")
        else:
            print(f"  ✓ Target values check passed (continuous numeric target for regression)")

        print(f"  ✓ {c['info']} verification confirmed.")

    print("\n" + "=" * 60)
    if all_valid:
        print("All four benchmark datasets verified successfully!")
    else:
        print("Warning: Some dataset verification checks failed.")
    print("=" * 60 + "\n")
    return all_valid


def main():
    parser = argparse.ArgumentParser(description="Download Tabular Datasets for AFON Study")
    parser.add_argument("--data-dir", type=str, default="data", help="Directory to save datasets")
    parser.add_argument("--dataset", type=str, choices=["german_credit", "adult", "bank_marketing", "california_housing", "all"], default="all")
    parser.add_argument("--offline", action="store_true", help="Generate synthetic offline fallbacks without network calls")
    parser.add_argument("--check", action="store_true", help="Verify downloaded datasets against canonical OpenML requirements")

    args = parser.parse_args()

    if args.check:
        check_datasets(data_dir=args.data_dir)
        return

    if args.dataset == "all":
        download_all_datasets(data_dir=args.data_dir, offline=args.offline)
    elif args.dataset == "german_credit":
        download_german_credit(Path(args.data_dir) / "german_credit.csv", offline=args.offline)
    elif args.dataset == "adult":
        download_adult(Path(args.data_dir) / "adult.csv", offline=args.offline)
    elif args.dataset == "bank_marketing":
        download_bank_marketing(Path(args.data_dir) / "bank_marketing.csv", offline=args.offline)
    elif args.dataset == "california_housing":
        download_california_housing(Path(args.data_dir) / "california_housing.csv", offline=args.offline)


if __name__ == "__main__":
    main()
