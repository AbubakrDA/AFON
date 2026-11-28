"""
Experiment Script: Train MLP + AFON Model and Extract Diagnostics.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging
import yaml
import numpy as np
import torch
from datasets.dataset_loader import get_dataloaders
from models.mlp_afon import MLPAFON
from training.trainer import Trainer
from evaluation.metrics import compute_all_metrics
from evaluation.afon_diagnostics import extract_afon_diagnostics, analyze_and_plot_gates

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_afon_experiment(config_path: str = "config.yaml", seed: int = 42):
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info("Initializing MLP + AFON Experiment...")
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_loader, val_loader, test_loader, meta = get_dataloaders(
        batch_size=config["training"]["batch_size"],
        random_seed=seed,
    )

    model_cfg = config["models"]["mlp_afon"]
    afon_cfg = model_cfg["afon"]

    model = MLPAFON(
        input_dim=model_cfg["input_dim"],
        hidden_dim_1=model_cfg["hidden_dim_1"],
        hidden_dim_2=model_cfg["hidden_dim_2"],
        dropout=model_cfg["dropout"],
        afon_dropout=afon_cfg["dropout"],
        output_dim=model_cfg["output_dim"],
        use_selection=afon_cfg["use_selection"],
        use_weighting=afon_cfg["use_weighting"],
        use_transformation=afon_cfg["use_transformation"],
        use_reliability=afon_cfg["use_reliability"],
    )

    trainer = Trainer(
        model=model,
        learning_rate=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
        device=config["project"]["device"],
        model_name=f"mlp_afon_seed_{seed}",
    )

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        max_epochs=config["training"]["max_epochs"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
    )

    # Evaluate on test set
    y_test = np.load(f"data/processed/y_test_seed_{seed}.npy")
    test_probs = trainer.predict_proba(test_loader)
    test_metrics = compute_all_metrics(y_test, test_probs)

    logger.info(f"MLP + AFON Test Results: Accuracy={test_metrics['accuracy']:.4f}, "
                f"F1={test_metrics['f1_score']:.4f}, ROC-AUC={test_metrics['roc_auc']:.4f}")

    # Extract internal AFON gate diagnostics
    logger.info("Extracting AFON latent gate diagnostics on test set...")
    diagnostics = extract_afon_diagnostics(model, test_loader, device=config["project"]["device"])
    gate_summary = analyze_and_plot_gates(diagnostics, feature_names=meta["feature_names"])

    return model, trainer, test_metrics, history, diagnostics, gate_summary


if __name__ == "__main__":
    run_afon_experiment()

