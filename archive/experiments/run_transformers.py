"""
[LEGACY / DEPRECATED] Experiment Script: Train Tabular Transformer vs Transformer + AFON.

NOTICE: This script is maintained for backward-compatibility with early-stage
two-model exploratory comparisons. The authoritative five-model pilot benchmark for
AFON-TAB is 'experiments/run_cross_validation.py', which includes complete pre-flight
dataset integrity audits, leak-free preprocessing, and structural controls (Transformer
Baseline, Scenario A Control, Scenario A External AFON, Scenario B Control, Scenario B Internal AFON).
"""

import sys
from pathlib import Path
import warnings

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging
import yaml
import numpy as np
import torch
from datasets.dataset_loader import get_dataloaders
from models.tabular_transformer import TabularTransformer
from models.transformer_afon import TransformerAFON
from training.trainer import Trainer
from evaluation.metrics import compute_all_metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_transformer_experiments(config_path: str = "config.yaml", seed: int = 42):
    legacy_warning = (
        "DEPRECATION / LEGACY NOTICE: 'experiments/run_transformers.py' is a legacy script. "
        "The authoritative five-model pilot benchmark for AFON-TAB is 'experiments/run_cross_validation.py'."
    )
    warnings.warn(legacy_warning, category=DeprecationWarning, stacklevel=2)
    logger.warning(legacy_warning)

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info("Initializing Tabular Transformer Experiments...")
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader, val_loader, test_loader, meta = get_dataloaders(
        batch_size=config["training"]["batch_size"],
        random_seed=seed,
    )
    y_test = np.load(f"data/processed/y_test_seed_{seed}.npy")

    # 1. Standard Tabular Transformer
    tt_cfg = config["models"]["tabular_transformer"]
    tt_model = TabularTransformer(
        input_dim=tt_cfg["input_dim"],
        embed_dim=tt_cfg["embed_dim"],
        num_heads=tt_cfg["num_heads"],
        depth=tt_cfg["depth"],
        ffn_multiplier=tt_cfg["ffn_multiplier"],
        dropout=tt_cfg["dropout"],
        output_dim=tt_cfg["output_dim"],
    )

    tt_trainer = Trainer(
        model=tt_model,
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        device=config["project"]["device"],
        model_name=f"tabular_transformer_seed_{seed}",
    )
    tt_history = tt_trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        max_epochs=config["training"]["max_epochs"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
    )
    tt_probs = tt_trainer.predict_proba(test_loader)
    tt_metrics = compute_all_metrics(y_test, tt_probs)

    logger.info(f"Tabular Transformer Test Results: Accuracy={tt_metrics['accuracy']:.4f}, "
                f"F1={tt_metrics['f1_score']:.4f}, ROC-AUC={tt_metrics['roc_auc']:.4f}")

    # 2. Tabular Transformer + AFON
    ta_cfg = config["models"]["transformer_afon"]
    ta_afon = ta_cfg["afon"]
    ta_model = TransformerAFON(
        input_dim=ta_cfg["input_dim"],
        embed_dim=ta_cfg["embed_dim"],
        num_heads=ta_cfg["num_heads"],
        depth=ta_cfg["depth"],
        ffn_multiplier=ta_cfg["ffn_multiplier"],
        dropout=ta_cfg["dropout"],
        afon_dropout=ta_afon["dropout"],
        output_dim=ta_cfg["output_dim"],
        use_selection=ta_afon["use_selection"],
        use_weighting=ta_afon["use_weighting"],
        use_transformation=ta_afon["use_transformation"],
        use_reliability=ta_afon["use_reliability"],
    )

    ta_trainer = Trainer(
        model=ta_model,
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        device=config["project"]["device"],
        model_name=f"transformer_afon_seed_{seed}",
    )
    ta_history = ta_trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        max_epochs=config["training"]["max_epochs"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
    )
    ta_probs = ta_trainer.predict_proba(test_loader)
    ta_metrics = compute_all_metrics(y_test, ta_probs)

    logger.info(f"Transformer + AFON Test Results: Accuracy={ta_metrics['accuracy']:.4f}, "
                f"F1={ta_metrics['f1_score']:.4f}, ROC-AUC={ta_metrics['roc_auc']:.4f}")

    return {
        "tabular_transformer": (tt_model, tt_trainer, tt_metrics, tt_history),
        "transformer_afon": (ta_model, ta_trainer, ta_metrics, ta_history),
    }


if __name__ == "__main__":
    run_transformer_experiments()

