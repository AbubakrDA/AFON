"""
[LEGACY / DEPRECATED] End-to-End Scientific Orchestration Pipeline for AFON-TAB.

NOTICE: This script is maintained for backward-compatibility with early-stage
4-model exploratory experiments. The authoritative five-model pilot benchmark for
AFON-TAB is 'experiments/run_cross_validation.py', which includes complete pre-flight
dataset integrity audits, leak-free preprocessing, and structural controls (Transformer
Baseline, Scenario A Control, Scenario A External AFON, Scenario B Control, Scenario B Internal AFON).
"""

import sys
from pathlib import Path
import warnings

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import logging
import time
import numpy as np
import pandas as pd
import torch
import yaml

from datasets.load_data import download_dataset, load_raw_dataset
from datasets.inspect_data import generate_inspection_reports
from datasets.preprocess import preprocess_pipeline
from datasets.dataset_loader import get_dataloaders
from models.mlp_baseline import MLPBaseline
from models.mlp_afon import MLPAFON
from models.tabular_transformer import TabularTransformer
from models.transformer_afon import TransformerAFON
from training.trainer import Trainer
from evaluation.evaluate import evaluate_all_models
from evaluation.afon_diagnostics import extract_afon_diagnostics, analyze_and_plot_gates
from evaluation.robustness import evaluate_model_robustness
from evaluation.ablation import run_ablation_study
from experiments.run_repeated import run_repeated_experiments

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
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


def run_full_pipeline(config_path: str = "config.yaml"):
    legacy_warning = (
        "DEPRECATION / LEGACY NOTICE: 'experiments/run_all.py' is a legacy pipeline script. "
        "The authoritative five-model pilot benchmark for AFON-TAB is 'experiments/run_cross_validation.py', "
        "which includes full dataset integrity audits, leak-free preprocessing, and structural controls "
        "(Transformer Baseline, Scenario A Control, Scenario A External AFON, Scenario B Control, Scenario B Internal AFON)."
    )
    warnings.warn(legacy_warning, category=DeprecationWarning, stacklevel=2)
    logger.warning(legacy_warning)

    total_start = time.time()
    logger.info("=================================================================")
    logger.info("  STARTING AFON-TAB SCIENTIFIC EXPERIMENT PIPELINE")
    logger.info("=================================================================")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = config["project"]["device"]
    seed = config["dataset"]["random_seed"]

    # -------------------------------------------------------------
    # PHASE 1 & 2: Dataset Acquisition & Comprehensive Inspection
    # -------------------------------------------------------------
    logger.info("\n>>> PHASE 2: Dataset Acquisition & Statistical Inspection...")
    raw_df = download_dataset(save_path=config["dataset"]["raw_path"])
    inspection = generate_inspection_reports(raw_df)

    # -------------------------------------------------------------
    # PHASE 3: Preprocessing & Leak-Free Splitting
    # -------------------------------------------------------------
    logger.info("\n>>> PHASE 3: Leak-Free Preprocessing & Stratified Splitting...")
    X_train, y_train, X_val, y_val, X_test, y_test, meta = preprocess_pipeline(
        raw_path=config["dataset"]["raw_path"],
        processed_dir=config["dataset"]["processed_dir"],
        splits_dir=config["dataset"]["splits_dir"],
        random_seed=seed,
    )
    train_loader, val_loader, test_loader, _ = get_dataloaders(
        batch_size=config["training"]["batch_size"],
        random_seed=seed,
    )

    # -------------------------------------------------------------
    # PHASE 5, 6, 9: Train Baseline, MLP+AFON, and Transformers
    # -------------------------------------------------------------
    logger.info("\n>>> PHASE 7: Training All Models (AdamW, Early Stopping, Checkpointing)...")
    models = {}
    histories = {}
    inference_latencies = {}

    # Model 1: Standard MLP Baseline
    logger.info("Training Model 1: Standard MLP Baseline...")
    mlp_base = MLPBaseline(input_dim=8, hidden_dim_1=32, hidden_dim_2=16, dropout=0.2)
    trainer_base = Trainer(model=mlp_base, device=device, model_name=f"mlp_baseline_s{seed}")
    histories["MLP Baseline"] = trainer_base.fit(
        train_loader, val_loader,
        max_epochs=config["training"]["max_epochs"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
    )
    models["MLP Baseline"] = mlp_base
    inference_latencies["MLP Baseline"] = trainer_base.measure_inference_latency(test_loader)

    # Model 2: MLP with Internal AFON
    logger.info("Training Model 2: MLP + AFON...")
    mlp_afon = MLPAFON(input_dim=8, hidden_dim_1=32, hidden_dim_2=16, dropout=0.2, afon_dropout=0.1)
    trainer_afon = Trainer(model=mlp_afon, device=device, model_name=f"mlp_afon_s{seed}")
    histories["MLP + AFON"] = trainer_afon.fit(
        train_loader, val_loader,
        max_epochs=config["training"]["max_epochs"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
    )
    models["MLP + AFON"] = mlp_afon
    inference_latencies["MLP + AFON"] = trainer_afon.measure_inference_latency(test_loader)

    # Model 3: Standard Tabular Transformer
    logger.info("Training Model 3: Standard Tabular Transformer...")
    tab_trans = TabularTransformer(input_dim=8, embed_dim=32, num_heads=4, depth=2, ffn_multiplier=2, dropout=0.1)
    trainer_tt = Trainer(model=tab_trans, device=device, model_name=f"tabular_transformer_s{seed}")
    histories["Tabular Transformer"] = trainer_tt.fit(
        train_loader, val_loader,
        max_epochs=config["training"]["max_epochs"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
    )
    models["Tabular Transformer"] = tab_trans
    inference_latencies["Tabular Transformer"] = trainer_tt.measure_inference_latency(test_loader)

    # Model 4: Tabular Transformer + AFON
    logger.info("Training Model 4: Transformer + AFON...")
    trans_afon = TransformerAFON(input_dim=8, embed_dim=32, num_heads=4, depth=2, ffn_multiplier=2, dropout=0.1, afon_dropout=0.1)
    trainer_ta = Trainer(model=trans_afon, device=device, model_name=f"transformer_afon_s{seed}")
    histories["Transformer + AFON"] = trainer_ta.fit(
        train_loader, val_loader,
        max_epochs=config["training"]["max_epochs"],
        early_stopping_patience=config["training"]["early_stopping_patience"],
    )
    models["Transformer + AFON"] = trans_afon
    inference_latencies["Transformer + AFON"] = trainer_ta.measure_inference_latency(test_loader)

    # -------------------------------------------------------------
    # PHASE 8: Holistic Test Set Evaluation
    # -------------------------------------------------------------
    logger.info("\n>>> PHASE 8: Evaluating Models on Untouched Test Set...")
    test_results = evaluate_all_models(
        models=models,
        test_loader=test_loader,
        y_test=y_test,
        training_histories=histories,
        device=device,
    )

    # -------------------------------------------------------------
    # PHASE 9: AFON Internal Diagnostics
    # -------------------------------------------------------------
    logger.info("\n>>> PHASE 9: Extracting and Analyzing AFON Latent Gates...")
    afon_diag = extract_afon_diagnostics(mlp_afon, test_loader, device=device)
    gate_summary = analyze_and_plot_gates(afon_diag, feature_names=meta["feature_names"])

    # -------------------------------------------------------------
    # PHASE 10: Robustness Experiments (Controlled Perturbations)
    # -------------------------------------------------------------
    logger.info("\n>>> PHASE 10: Running Controlled Robustness & Noise Experiments...")
    robustness_results = evaluate_model_robustness(
        models=models,
        X_test=X_test,
        y_test=y_test,
        device=device,
    )

    # -------------------------------------------------------------
    # PHASE 11: Ablation Study
    # -------------------------------------------------------------
    logger.info("\n>>> PHASE 11: Executing Systematic AFON Component Ablation Study...")
    ablation_results = run_ablation_study(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        y_test=y_test,
        random_seed=seed,
        max_epochs=config["training"]["max_epochs"],
        patience=config["training"]["early_stopping_patience"],
        device=device,
    )

    # -------------------------------------------------------------
    # PHASE 13: Repeated Experiments (Multi-Seed Replication)
    # -------------------------------------------------------------
    logger.info("\n>>> PHASE 13: Running Multi-Seed Replication (5 Seeds)...")
    repeated_results = run_repeated_experiments(
        seeds=config["repeated_experiments"]["seeds"],
        max_epochs=config["training"]["max_epochs"],
        patience=config["training"]["early_stopping_patience"],
        device=device,
    )

    # -------------------------------------------------------------
    # Computational Efficiency Analysis
    # -------------------------------------------------------------
    logger.info("\n>>> PHASE 16: Computational Efficiency & Latency Benchmarks...")
    efficiency_records = []
    for m_name, model in models.items():
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        latency = inference_latencies.get(m_name, 0.0)
        efficiency_records.append({
            "Model": m_name,
            "Trainable Parameters": params,
            "Inference Latency (ms/sample)": round(latency, 4),
        })
    df_eff = pd.DataFrame(efficiency_records)
    _safe_to_markdown(df_eff, Path("outputs/reports/computational_efficiency.md"))
    with open("outputs/reports/computational_efficiency.json", "w", encoding="utf-8") as f:
        json.dump(efficiency_records, f, indent=2)

    total_time = time.time() - total_start
    logger.info(f"\n=================================================================")
    logger.info(f"  ALL PHASES COMPLETED SUCCESSFULLY IN {total_time:.2f} SECONDS")
    logger.info(f"=================================================================")

    return {
        "test_results": test_results,
        "robustness_results": robustness_results,
        "ablation_results": ablation_results,
        "repeated_results": repeated_results,
        "gate_summary": gate_summary,
        "efficiency": efficiency_records,
    }


if __name__ == "__main__":
    run_full_pipeline()

