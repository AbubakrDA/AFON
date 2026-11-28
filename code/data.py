"""
Tabular Data Loading and Preprocessing Module for AFON.

Strictly tabular-only: provides a single, leak-free preprocessing path for numerical
and categorical features. Contains no image, vision, audio, or text loaders.
"""

from typing import Tuple, List, Dict, Any, Optional, Union
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.datasets import load_breast_cancer, load_diabetes


class TabularDataset(Dataset):
    """PyTorch Dataset wrapper for tabular features and target."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        if len(X) != len(y):
            raise ValueError(f"X length ({len(X)}) must match y length ({len(y)})")
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class TabularDataPreprocessor:
    """
    Unified, leak-free tabular preprocessor.
    Fits all imputation, scaling, and categorical encoders strictly on the training set,
    preventing data leakage into validation or outer test folds.
    """

    def __init__(self, categorical_columns: Optional[List[str]] = None):
        self.categorical_columns = categorical_columns or []
        self.numerical_columns: List[str] = []
        self.feature_names: List[str] = []

        self.num_imputer = SimpleImputer(strategy="median")
        self.num_scaler = StandardScaler()
        self.cat_imputer = SimpleImputer(strategy="most_frequent")
        self.cat_encoder = OrdinalEncoder(
            handle_unknown="use_encoded_value", unknown_value=-1
        )
        self.fitted = False

    def fit(self, df_train: pd.DataFrame) -> "TabularDataPreprocessor":
        """Fits imputation and scaling parameters strictly on training split."""
        self.feature_names = list(df_train.columns)
        if not self.categorical_columns:
            # Automatically detect categorical columns
            self.categorical_columns = [
                c for c in self.feature_names
                if df_train[c].dtype == object or isinstance(df_train[c].dtype, pd.CategoricalDtype)
            ]
        self.numerical_columns = [
            c for c in self.feature_names if c not in self.categorical_columns
        ]

        if self.numerical_columns:
            num_data = df_train[self.numerical_columns].apply(pd.to_numeric, errors="coerce").to_numpy()
            num_imp = self.num_imputer.fit_transform(num_data)
            self.num_scaler.fit(num_imp)

        if self.categorical_columns:
            cat_data = df_train[self.categorical_columns].astype(str).to_numpy()
            cat_imp = self.cat_imputer.fit_transform(cat_data)
            self.cat_encoder.fit(cat_imp)

        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transforms features using fitted parameters."""
        if not self.fitted:
            raise RuntimeError("Preprocessor must be fitted on training data before transform.")

        transformed_parts = []
        if self.numerical_columns:
            num_data = df[self.numerical_columns].apply(pd.to_numeric, errors="coerce").to_numpy()
            num_imp = self.num_imputer.transform(num_data)
            num_scaled = self.num_scaler.transform(num_imp)
            transformed_parts.append(num_scaled)

        if self.categorical_columns:
            cat_data = df[self.categorical_columns].astype(str).to_numpy()
            cat_imp = self.cat_imputer.transform(cat_data)
            cat_enc = self.cat_encoder.transform(cat_imp)
            transformed_parts.append(cat_enc)

        if not transformed_parts:
            raise ValueError("No features available to transform.")

        return np.concatenate(transformed_parts, axis=1).astype(np.float32)

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        """Fits on training data and returns transformed array."""
        return self.fit(df_train).transform(df_train)


def generate_synthetic_tabular_data(
    n_samples: int = 500,
    n_features: int = 8,
    seed: int = 42,
    task: str = "classification",
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Generates a deterministic synthetic tabular dataset with defined schema and features.
    Provides offline reproducibility for tests and smoke trials.
    """
    rng = np.random.default_rng(seed)
    feature_names = [f"feature_{i+1}" for i in range(n_features)]

    X_raw = rng.normal(loc=0.0, scale=1.0, size=(n_samples, n_features))
    # Inject tabular non-linear interactions
    latent_signal = (
        0.8 * X_raw[:, 0]
        - 0.5 * X_raw[:, 1]
        + 0.4 * (X_raw[:, 2] ** 2)
        + 0.3 * np.sin(X_raw[:, 3])
        + rng.normal(0, 0.2, size=n_samples)
    )

    if task == "classification":
        prob = 1.0 / (1.0 + np.exp(-latent_signal))
        y = (rng.uniform(size=n_samples) < prob).astype(int)
    else:
        y = latent_signal.astype(np.float32)

    df_features = pd.DataFrame(X_raw, columns=feature_names)
    return df_features, y


def load_tabular_dataset(
    name: str = "german_credit",
    csv_path: Optional[Union[str, Path]] = None,
    seed: int = 42,
    task: str = "classification",
) -> Tuple[pd.DataFrame, np.ndarray, str]:
    """
    Loads tabular dataset by name or local CSV path.
    Supported: 'german_credit', 'adult', 'bank_marketing', 'california_housing',
    or local file path.
    """
    if csv_path is not None and Path(csv_path).exists():
        df = pd.read_csv(csv_path)
        target_col = df.columns[-1]
        X = df.drop(columns=[target_col])
        y = df[target_col].to_numpy()
        return X, y, task

    # Check local data/ directory
    local_csv = Path("data") / f"{name}.csv"
    if local_csv.exists():
        df = pd.read_csv(local_csv)
        if "class" in df.columns:
            target_col = "class"
            y = (df["class"].astype(str).str.lower() == "good").astype(int).to_numpy()
        elif "Class" in df.columns:
            target_col = "Class"
            y = (df["Class"].astype(str).str.lower().isin(["2", "yes"])).astype(int).to_numpy()
        elif "target" in df.columns:
            target_col = "target"
            y = df["target"].to_numpy()
        else:
            target_col = df.columns[-1]
            y = df[target_col].to_numpy()
        X = df.drop(columns=[target_col])
        return X, y, task

    # Dataset-specific loaders
    if name == "german_credit":
        from code.download_data import download_german_credit
        df = download_german_credit(local_csv)
        target_col = "class" if "class" in df.columns else ("target" if "target" in df.columns else df.columns[-1])
        y = (df[target_col].astype(str).str.lower() == "good").astype(int).to_numpy()
        return df.drop(columns=[target_col]), y, "classification"
    elif name == "adult":
        from code.download_data import download_adult
        df = download_adult(local_csv, offline=True)
        target_col = "target" if "target" in df.columns else df.columns[-1]
        return df.drop(columns=[target_col]), df[target_col].to_numpy(), "classification"
    elif name == "bank_marketing":
        from code.download_data import download_bank_marketing
        df = download_bank_marketing(local_csv, offline=True)
        target_col = "target" if "target" in df.columns else df.columns[-1]
        return df.drop(columns=[target_col]), df[target_col].to_numpy(), "classification"
    elif name == "california_housing":
        from code.download_data import download_california_housing
        df = download_california_housing(local_csv, offline=True)
        target_col = "target" if "target" in df.columns else df.columns[-1]
        return df.drop(columns=[target_col]), df[target_col].to_numpy(), "regression"
    else:
        # Fallback to deterministic synthetic dataset
        X, y = generate_synthetic_tabular_data(n_samples=500, n_features=8, seed=seed, task=task)
        return X, y, task


def get_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None,
    batch_size: int = 32,
    seed: int = 42,
    eval_batch_size: int = 512,
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    Wraps preprocessed tabular arrays into deterministic PyTorch DataLoaders.
    """
    g = torch.Generator()
    g.manual_seed(seed)

    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=g
    )
    val_loader = DataLoader(
        val_ds, batch_size=eval_batch_size, shuffle=False
    )

    test_loader = None
    if X_test is not None and y_test is not None:
        test_ds = TabularDataset(X_test, y_test)
        test_loader = DataLoader(
            test_ds, batch_size=eval_batch_size, shuffle=False
        )

    return train_loader, val_loader, test_loader
