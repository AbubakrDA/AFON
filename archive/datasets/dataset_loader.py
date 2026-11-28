"""
PyTorch Dataset and DataLoader Wrappers for Tabular Data.
"""

import logging
from typing import Tuple, Dict, Any, Optional
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

try:
    from .preprocess import preprocess_pipeline
except ImportError:
    from datasets.preprocess import preprocess_pipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class TabularDataset(Dataset):
    """
    Standard PyTorch Dataset for tabular features and binary target.
    """

    def __init__(self, features: np.ndarray, targets: np.ndarray):
        assert len(features) == len(targets), "Feature and target lengths must match"
        self.X = torch.as_tensor(features, dtype=torch.float32)
        self.y = torch.as_tensor(targets, dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def get_dataloaders(
    batch_size: int = 32,
    random_seed: int = 42,
    raw_path: str = "data/raw/pima_indians_diabetes.csv",
    processed_dir: str = "data/processed",
    splits_dir: str = "data/splits",
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[str, Any]]:
    """
    Returns (train_loader, val_loader, test_loader, metadata) for a given random seed.
    """
    X_train, y_train, X_val, y_val, X_test, y_test, meta = preprocess_pipeline(
        raw_path=raw_path,
        processed_dir=processed_dir,
        splits_dir=splits_dir,
        random_seed=random_seed,
    )

    train_ds = TabularDataset(X_train, y_train)
    val_ds = TabularDataset(X_val, y_val)
    test_ds = TabularDataset(X_test, y_test)

    # Use generator with fixed seed for DataLoader worker reproducibility
    g = torch.Generator()
    g.manual_seed(random_seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=g,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    logger.info(
        f"DataLoaders created (batch_size={batch_size}): "
        f"Train={len(train_ds)}, Val={len(val_ds)}, Test={len(test_ds)}"
    )

    return train_loader, val_loader, test_loader, meta

