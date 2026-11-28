"""
Reproducible Preprocessing Pipeline for AFON-TAB.
Implements zero-placeholder handling, leak-free stratified splitting,
median imputation fitted strictly on train, and standard scaling.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from .load_data import load_raw_dataset, EXPECTED_FEATURES, EXPECTED_TARGET, ZERO_AS_MISSING
except ImportError:
    from datasets.load_data import load_raw_dataset, EXPECTED_FEATURES, EXPECTED_TARGET, ZERO_AS_MISSING

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Zero-value columns considered as missing physiological measurements (aliased for backward compatibility)
MISSING_PLACEHOLDER_COLS = list(ZERO_AS_MISSING)


class PreprocessingPipeline:
    """
    Leakage-free preprocessing pipeline.
    Fits imputer and scaler strictly on training data, then transforms val and test sets.
    """

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_seed: int = 42,
    ):
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Split ratios must sum to 1.0"
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_seed = random_seed

        self.imputer: SimpleImputer = None
        self.scaler: StandardScaler = None
        self.feature_names = EXPECTED_FEATURES
        self.target_name = EXPECTED_TARGET
        self.fitted_parameters: Dict[str, Any] = {}

    def handle_missing_placeholders(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Replaces 0 with np.nan for physiological placeholder columns.
        Leaves Pregnancies intact (0 is a valid biological count).
        """
        df_clean = df.copy()
        for col in MISSING_PLACEHOLDER_COLS:
            if col in df_clean.columns:
                zero_count = (df_clean[col] == 0).sum()
                df_clean[col] = df_clean[col].replace(0, np.nan)
                logger.info(f"Replaced {zero_count} zero values with NaN in column '{col}'")
        return df_clean

    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, list]]:
        """
        Stratified split into Train (70%), Val (15%), and Test (15%).
        Guarantees no patient overlap across partitions.
        """
        logger.info(f"Performing stratified split: Train={self.train_ratio}, Val={self.val_ratio}, Test={self.test_ratio}")

        indices = np.arange(len(df))
        target = df[self.target_name].values

        # First split: Train vs Temp (Val + Test)
        temp_ratio = self.val_ratio + self.test_ratio
        train_idx, temp_idx = train_test_split(
            indices,
            test_size=temp_ratio,
            stratify=target,
            random_state=self.random_seed,
        )

        # Second split: Val vs Test from Temp
        val_relative_ratio = self.val_ratio / temp_ratio
        temp_target = target[temp_idx]
        val_sub_idx, test_sub_idx = train_test_split(
            np.arange(len(temp_idx)),
            test_size=(1.0 - val_relative_ratio),
            stratify=temp_target,
            random_state=self.random_seed,
        )
        val_idx = temp_idx[val_sub_idx]
        test_idx = temp_idx[test_sub_idx]

        # Verify no overlap between partitions
        train_set = set(train_idx)
        val_set = set(val_idx)
        test_set = set(test_idx)
        assert len(train_set.intersection(val_set)) == 0, "Data leakage: Train and Val overlap!"
        assert len(train_set.intersection(test_set)) == 0, "Data leakage: Train and Test overlap!"
        assert len(val_set.intersection(test_set)) == 0, "Data leakage: Val and Test overlap!"
        assert len(train_idx) + len(val_idx) + len(test_idx) == len(df), "Partition counts do not sum to total!"

        logger.info(f"Split verified without overlap: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}")

        split_dict = {
            "train_indices": [int(i) for i in train_idx],
            "val_indices": [int(i) for i in val_idx],
            "test_indices": [int(i) for i in test_idx],
        }

        train_df = df.iloc[train_idx].copy()
        val_df = df.iloc[val_idx].copy()
        test_df = df.iloc[test_idx].copy()

        return train_df, val_df, test_df, split_dict

    def fit_transform(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Fits median imputer and standard scaler STRICTLY on train_df.
        Transforms train_df, val_df, and test_df using training parameters.
        Returns (X_train, y_train, X_val, y_val, X_test, y_test).
        """
        logger.info("Fitting SimpleImputer(median) and StandardScaler strictly on Training data...")

        X_train_raw = train_df[self.feature_names].values
        y_train = train_df[self.target_name].values.astype(np.float32)

        X_val_raw = val_df[self.feature_names].values
        y_val = val_df[self.target_name].values.astype(np.float32)

        X_test_raw = test_df[self.feature_names].values
        y_test = test_df[self.target_name].values.astype(np.float32)

        # 1. Fit Imputer ONLY on Train
        self.imputer = SimpleImputer(strategy="median")
        X_train_imp = self.imputer.fit_transform(X_train_raw)
        X_val_imp = self.imputer.transform(X_val_raw)
        X_test_imp = self.imputer.transform(X_test_raw)

        # 2. Fit Scaler ONLY on Train
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train_imp).astype(np.float32)
        X_val_scaled = self.scaler.transform(X_val_imp).astype(np.float32)
        X_test_scaled = self.scaler.transform(X_test_imp).astype(np.float32)

        # Check for any remaining NaNs
        assert not np.isnan(X_train_scaled).any(), "NaN found in X_train_scaled!"
        assert not np.isnan(X_val_scaled).any(), "NaN found in X_val_scaled!"
        assert not np.isnan(X_test_scaled).any(), "NaN found in X_test_scaled!"

        # Extract and record fitted parameters for transparency and reproduction
        self.fitted_parameters = {
            "imputer_medians": {
                feat: float(med)
                for feat, med in zip(self.feature_names, self.imputer.statistics_)
            },
            "scaler_means": {
                feat: float(mean)
                for feat, mean in zip(self.feature_names, self.scaler.mean_)
            },
            "scaler_scales": {
                feat: float(scale)
                for feat, scale in zip(self.feature_names, self.scaler.scale_)
            },
            "feature_names": self.feature_names,
            "target_name": self.target_name,
            "target_mapping": {0: "Non-diabetic", 1: "Diabetic"},
            "random_seed": self.random_seed,
            "sample_counts": {
                "train": len(train_df),
                "val": len(val_df),
                "test": len(test_df),
            },
            "class_distribution": {
                "train": {int(k): int(v) for k, v in train_df[self.target_name].value_counts().items()},
                "val": {int(k): int(v) for k, v in val_df[self.target_name].value_counts().items()},
                "test": {int(k): int(v) for k, v in test_df[self.target_name].value_counts().items()},
            },
        }

        return X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test


def preprocess_pipeline(
    raw_path: str = "data/raw/pima_indians_diabetes.csv",
    processed_dir: str = "data/processed",
    splits_dir: str = "data/splits",
    random_seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Complete end-to-end preprocessing workflow.
    Loads raw data, replaces placeholders, performs stratified split,
    fits imputer/scaler strictly on train, and saves arrays, split indices, and metadata.
    """
    proc_path = Path(processed_dir)
    split_path = Path(splits_dir)
    proc_path.mkdir(parents=True, exist_ok=True)
    split_path.mkdir(parents=True, exist_ok=True)

    # 1. Load raw data
    raw_df = load_raw_dataset(raw_path)

    # 2. Handle zero placeholders
    pipeline = PreprocessingPipeline(random_seed=random_seed)
    df_clean = pipeline.handle_missing_placeholders(raw_df)

    # 3. Stratified Split
    train_df, val_df, test_df, split_dict = pipeline.split_data(df_clean)

    # 4. Fit on train, transform all
    X_train, y_train, X_val, y_val, X_test, y_test = pipeline.fit_transform(
        train_df, val_df, test_df
    )

    # 5. Save split indices
    split_file = split_path / f"splits_seed_{random_seed}.json"
    with open(split_file, "w", encoding="utf-8") as f:
        json.dump(split_dict, f, indent=2)

    # 6. Save metadata
    meta_file = proc_path / f"preprocessing_metadata_seed_{random_seed}.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(pipeline.fitted_parameters, f, indent=2)

    # 7. Save processed arrays
    np.save(proc_path / f"X_train_seed_{random_seed}.npy", X_train)
    np.save(proc_path / f"y_train_seed_{random_seed}.npy", y_train)
    np.save(proc_path / f"X_val_seed_{random_seed}.npy", X_val)
    np.save(proc_path / f"y_val_seed_{random_seed}.npy", y_val)
    np.save(proc_path / f"X_test_seed_{random_seed}.npy", X_test)
    np.save(proc_path / f"y_test_seed_{random_seed}.npy", y_test)

    # Also save standard unseeded copies for default runs
    np.save(proc_path / "X_train.npy", X_train)
    np.save(proc_path / "y_train.npy", y_train)
    np.save(proc_path / "X_val.npy", X_val)
    np.save(proc_path / "y_val.npy", y_val)
    np.save(proc_path / "X_test.npy", X_test)
    np.save(proc_path / "y_test.npy", y_test)
    with open(proc_path / "preprocessing_metadata.json", "w", encoding="utf-8") as f:
        json.dump(pipeline.fitted_parameters, f, indent=2)

    logger.info("Preprocessing complete. Processed data and metadata saved successfully.")
    return X_train, y_train, X_val, y_val, X_test, y_test, pipeline.fitted_parameters


if __name__ == "__main__":
    preprocess_pipeline()

