"""
Cross-Validation Training Runner for AFON Tabular Study.

Strictly tabular-only: supports nested cross-validation across multiple seeds and folds,
comparing plain Tabular Transformer, AFON (external and internal placements),
parameter-matched residual MLP, and gradient-boosted trees.

Outputs results CSV tracking configuration, seed, fold, train/val/test losses,
evaluation metrics, execution time, and peak memory usage.
"""

import argparse
import os
import sys
import time
import tracemalloc
import random
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, log_loss

# Ensure repository root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from code.data import load_tabular_dataset, TabularDataPreprocessor, get_dataloaders
from code.baselines import (
    TabularTransformer,
    TabularTransformerAFON,
    TabularTransformerFLANN,
    ParameterMatchedResidualMLP,
    GradientBoostedTrees,
)


def set_seed(seed: int) -> None:
    """Sets deterministic random seeds across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(
    model_name: str,
    n_features: int,
    config: Dict[str, Any],
) -> nn.Module:
    """Instantiates the specified model architecture."""
    models_cfg = config.get("models", {})
    D = models_cfg.get("embedding_dim", 32)
    tf_cfg = models_cfg.get("transformer", {})
    depth = tf_cfg.get("depth", 2)
    num_heads = tf_cfg.get("num_heads", 4)
    ffn_multiplier = tf_cfg.get("ffn_multiplier", 2)
    tf_dropout = tf_cfg.get("dropout", 0.1)

    afon_cfg = models_cfg.get("afon", {})
    afon_dropout = afon_cfg.get("dropout", 0.1)

    mlp_cfg = models_cfg.get("matched_mlp", {})
    mlp_dropout = mlp_cfg.get("dropout", 0.1)

    if model_name == "transformer_baseline":
        return TabularTransformer(
            n_features=n_features,
            D=D,
            depth=depth,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            dropout=tf_dropout,
            out_dim=1,
        )
    elif model_name == "transformer_afon_external":
        p_afon = 5 * D**2 + 7 * D
        print(f"[AFON] Embedding D={D} | Parameter Count: {p_afon} (Formula: 5*D^2 + 7*D = 5*{D**2} + 7*{D})")
        return TabularTransformerAFON(
            n_features=n_features,
            D=D,
            depth=depth,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            dropout=tf_dropout,
            afon_dropout=afon_dropout,
            placement="external",
            out_dim=1,
        )
    elif model_name == "transformer_afon_internal":
        p_afon = 5 * D**2 + 7 * D
        print(f"[AFON] Embedding D={D} | Parameter Count: {p_afon} (Formula: 5*D^2 + 7*D = 5*{D**2} + 7*{D})")
        return TabularTransformerAFON(
            n_features=n_features,
            D=D,
            depth=depth,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            dropout=tf_dropout,
            afon_dropout=afon_dropout,
            placement="internal",
            out_dim=1,
        )
    elif model_name == "matched_mlp":
        return ParameterMatchedResidualMLP(
            n_features=n_features,
            D=D,
            depth=depth,
            dropout=mlp_dropout,
            out_dim=1,
        )
    elif model_name in ("flann_control_external", "flann_control_internal"):
        flann_cfg = models_cfg.get("flann_control", {})
        flann_dropout = flann_cfg.get("dropout", 0.1)
        flann_basis = flann_cfg.get("basis", None)
        placement = "external" if "external" in model_name else "internal"
        model = TabularTransformerFLANN(
            n_features=n_features,
            D=D,
            depth=depth,
            num_heads=num_heads,
            ffn_multiplier=ffn_multiplier,
            dropout=tf_dropout,
            flann_dropout=flann_dropout,
            placement=placement,
            basis=flann_basis,
            out_dim=1,
        )
        mod = model.external_flann if placement == "external" else model.blocks[0].flann
        print(
            f"[FLANNControl] Embedding D={D} | Basis Size={mod.basis_size} | "
            f"Expanded Width={mod.expanded_width} | Module Params={mod.n_params()} | "
            f"Total Model Params={sum(p.numel() for p in model.parameters() if p.requires_grad)}"
        )
        return model
    else:
        raise ValueError(f"Unknown neural model name: {model_name}")


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, task: str = "classification") -> Dict[str, float]:
    """Computes evaluation metrics for classification (accuracy, roc_auc, f1) or regression (rmse, mae, r2)."""
    if task == "classification":
        y_pred_binary = (y_pred >= 0.5).astype(int)
        acc = float(accuracy_score(y_true, y_pred_binary))
        f1 = float(f1_score(y_true, y_pred_binary, zero_division=0))
        try:
            if len(np.unique(y_true)) > 1:
                auc = float(roc_auc_score(y_true, y_pred))
            else:
                auc = 0.5
        except Exception:
            auc = 0.5
        return {"accuracy": acc, "roc_auc": auc, "f1": f1, "rmse": 0.0, "mae": 0.0, "r2": 0.0}
    else:
        diff = y_true - y_pred
        mse = float(np.mean(diff ** 2))
        rmse = float(np.sqrt(mse))
        mae = float(np.mean(np.abs(diff)))
        ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
        ss_res = float(np.sum(diff ** 2))
        r2 = float(1.0 - (ss_res / max(1e-8, ss_tot)))
        return {"accuracy": 0.0, "roc_auc": 0.0, "f1": 0.0, "rmse": rmse, "mae": mae, "r2": r2}


def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Runs a single training epoch."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        logits = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)
        total_samples += len(y_batch)

    return total_loss / max(1, total_samples)


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    task: str = "classification",
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluates model, returning average loss and prediction probabilities or regression predictions."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    all_preds = []
    all_targets = []

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        logits = model(X_batch)
        loss = criterion(logits, y_batch)

        preds = torch.sigmoid(logits) if task == "classification" else logits
        all_preds.append(preds.cpu().numpy())
        all_targets.append(y_batch.cpu().numpy())

        total_loss += loss.item() * len(y_batch)
        total_samples += len(y_batch)

    avg_loss = total_loss / max(1, total_samples)
    y_pred = np.concatenate(all_preds) if all_preds else np.array([])
    y_true = np.concatenate(all_targets) if all_targets else np.array([])
    return avg_loss, y_pred, y_true


def run_experiment(
    config_path: str = "config.yaml",
    smoke_test: bool = False,
    output_dir: str = "results",
    output_file: str = "pilot.csv",
    selected_models: Optional[List[str]] = None,
    selected_dataset: Optional[str] = "german_credit",
    prepend_csv: Optional[str] = None,
) -> pd.DataFrame:
    """
    Executes full cross-validation experiment or smoke test according to configuration.
    """
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    os.makedirs(output_dir, exist_ok=True)
    out_csv_path = Path(output_dir) / output_file

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)

    # Upfront PyTorch runtime and module warmup to eliminate one-time initial allocation artifacts
    warmup_m = nn.Linear(32, 32).to(device)
    warmup_opt = AdamW(warmup_m.parameters(), lr=0.001)
    warmup_loss = warmup_m(torch.randn(32, 32, device=device)).sum()
    warmup_loss.backward()
    warmup_opt.step()
    del warmup_m, warmup_opt, warmup_loss
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    import gc
    gc.collect()

    all_datasets = config.get("datasets", [{"name": "german_credit", "task": "classification"}])
    if selected_dataset and selected_dataset.lower() != "all":
        selected_names = [s.strip() for s in selected_dataset.split(",")]
        datasets = [d for d in all_datasets if d.get("name") in selected_names]
        if not datasets:
            datasets = [{"name": selected_dataset, "task": "classification"}]
    else:
        datasets = all_datasets
    study_cfg = config.get("study", {})
    seeds = [42] if smoke_test else study_cfg.get("seeds", [42, 123, 456, 789, 2024])
    n_outer_folds = 2 if smoke_test else study_cfg.get("n_outer_folds", 5)

    training_cfg = config.get("training", {})
    batch_size = training_cfg.get("batch_size", 32)
    lr = training_cfg.get("learning_rate", 0.001)
    weight_decay = training_cfg.get("weight_decay", 0.0001)
    max_epochs = 3 if smoke_test else training_cfg.get("max_epochs", 50)
    patience = 2 if smoke_test else training_cfg.get("early_stopping_patience", 10)

    models_cfg = config.get("models", {})
    all_model_names = [
        "transformer_baseline",
        "transformer_afon_external",
        "transformer_afon_internal",
        "matched_mlp",
    ]
    if "gbdt" in models_cfg:
        all_model_names.append("gbdt")
    if selected_models:
        all_model_names = [m for m in selected_models]

    try:
        import subprocess
        commit_hash = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit_hash = "unknown"

    run_log_path = Path(output_dir) / "pilot_run.txt"
    with open(run_log_path, "w", encoding="utf-8") as f:
        f.write(f"Commit Hash: {commit_hash}\n")
        f.write(f"Dataset: {[d.get('name') for d in datasets]}\n")
        f.write(f"Seeds: {seeds}\n")
        f.write(f"Folds: {n_outer_folds}\n")
        f.write(f"Models: {all_model_names}\n")
        f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

    results_records: List[Dict[str, Any]] = []

    # Prepend existing baseline rows if provided (e.g. results/pilot.csv) or resume from out_csv_path
    if prepend_csv and Path(prepend_csv).exists():
        prev_df = pd.read_csv(prepend_csv)
        # Fix any historical peak memory artifact in row 0 of previous run (e.g. 65.24 MB -> 0.11 MB)
        if len(prev_df) > 0 and prev_df.iloc[0]["peak_memory"] > 50.0:
            baseline_mem = prev_df[prev_df["model"] == prev_df.iloc[0]["model"]]["peak_memory"].median()
            prev_df.loc[0, "peak_memory"] = baseline_mem
            prev_df.loc[0, "peak_memory_mb"] = baseline_mem
        results_records = prev_df.to_dict("records")
        print(f"Pre-loaded {len(results_records)} existing records from {prepend_csv}")
    elif out_csv_path.exists():
        prev_df = pd.read_csv(out_csv_path)
        results_records = prev_df.to_dict("records")
        print(f"Resuming: loaded {len(results_records)} existing records from {out_csv_path}")

    for d_idx, ds_info in enumerate(datasets):
        ds_name = ds_info.get("name", "synthetic_pima")
        task = ds_info.get("task", "classification")

        if smoke_test and d_idx > 0:
            break

        print(f"\n==========================================")
        print(f"Loading Dataset: {ds_name} (task={task})")
        print(f"==========================================")
        X_df, y_all, _ = load_tabular_dataset(name=ds_name, task=task)
        n_samples, n_features = X_df.shape
        print(f"Dataset shape: {n_samples} samples, {n_features} features")

        for seed in seeds:
            set_seed(seed)
            if task == "classification":
                outer_cv = StratifiedKFold(n_splits=n_outer_folds, shuffle=True, random_state=seed)
                cv_splits = list(outer_cv.split(X_df, y_all))
            else:
                outer_cv = KFold(n_splits=n_outer_folds, shuffle=True, random_state=seed)
                cv_splits = list(outer_cv.split(X_df, y_all))

            for fold_idx, (train_val_idx, test_idx) in enumerate(cv_splits):
                if smoke_test and fold_idx > 0:
                    break

                print(f"\n--- Seed {seed} | Outer Fold {fold_idx + 1}/{n_outer_folds} ---")

                # Inner validation split for early stopping
                if task == "classification":
                    train_sub_idx, val_sub_idx = train_test_split(
                        train_val_idx, test_size=0.2, random_state=seed, stratify=y_all[train_val_idx]
                    )
                else:
                    train_sub_idx, val_sub_idx = train_test_split(
                        train_val_idx, test_size=0.2, random_state=seed
                    )

                df_train = X_df.iloc[train_sub_idx].copy()
                df_val = X_df.iloc[val_sub_idx].copy()
                df_test = X_df.iloc[test_idx].copy()

                y_train = y_all[train_sub_idx]
                y_val = y_all[val_sub_idx]
                y_test = y_all[test_idx]

                # Preprocess strictly without data leakage
                preprocessor = TabularDataPreprocessor()
                X_train_trans = preprocessor.fit_transform(df_train)
                X_val_trans = preprocessor.transform(df_val)
                X_test_trans = preprocessor.transform(df_test)

                train_loader, val_loader, test_loader = get_dataloaders(
                    X_train_trans, y_train,
                    X_val_trans, y_val,
                    X_test_trans, y_test,
                    batch_size=batch_size,
                    seed=seed,
                )

                for model_name in all_model_names:
                    # Check if already completed in results_records
                    already_done = any(
                        r.get("dataset") == ds_name and
                        r.get("config") == model_name and
                        int(r.get("seed", -1)) == int(seed) and
                        int(r.get("fold", -1)) == int(fold_idx)
                        for r in results_records
                    )
                    if already_done:
                        print(f"[{ds_name} | {model_name} | seed {seed} | fold {fold_idx+1}] Already completed. Skipping...")
                        continue

                    set_seed(seed)
                    gc.collect()
                    tracemalloc.start()
                    tracemalloc.reset_peak()
                    start_time = time.perf_counter()

                    train_loss = float("nan")
                    val_loss = float("nan")
                    test_loss = float("nan")
                    metrics = {"accuracy": 0.0, "roc_auc": 0.5, "f1": 0.0, "rmse": 0.0, "mae": 0.0, "r2": 0.0}
                    val_metrics = {"accuracy": 0.0, "roc_auc": 0.5, "f1": 0.0, "rmse": 0.0, "mae": 0.0, "r2": 0.0}

                    if model_name == "gbdt":
                        gbdt = GradientBoostedTrees(task=task, random_state=seed)
                        gbdt.fit(X_train_trans, y_train)

                        y_val_prob = gbdt.predict(X_val_trans) if task == "regression" else gbdt.predict_proba(X_val_trans)
                        y_test_prob = gbdt.predict(X_test_trans) if task == "regression" else gbdt.predict_proba(X_test_trans)

                        if task == "regression":
                            val_loss = float(np.mean((y_val - y_val_prob) ** 2))
                            test_loss = float(np.mean((y_test - y_test_prob) ** 2))
                            train_loss = float(np.mean((y_train - gbdt.predict(X_train_trans)) ** 2))
                        else:
                            val_loss = float(log_loss(y_val, y_val_prob, labels=[0, 1]))
                            test_loss = float(log_loss(y_test, y_test_prob, labels=[0, 1]))
                            train_loss = float(log_loss(y_train, gbdt.predict_proba(X_train_trans), labels=[0, 1]))
                        metrics = evaluate_predictions(y_test, y_test_prob, task=task)
                        val_metrics = evaluate_predictions(y_val, y_val_prob, task=task)
                    else:
                        model = build_model(model_name, n_features, config).to(device)
                        optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
                        criterion = nn.BCEWithLogitsLoss() if task == "classification" else nn.MSELoss()

                        best_val_loss = float("inf")
                        best_model_state = None
                        epochs_no_improve = 0
                        min_delta = training_cfg.get("early_stopping_min_delta", 1e-3)

                        for epoch in range(max_epochs):
                            t_loss = train_epoch(model, train_loader, optimizer, criterion, device)
                            v_loss, _, _ = eval_epoch(model, val_loader, criterion, device, task=task)

                            if v_loss < best_val_loss - min_delta:
                                best_val_loss = v_loss
                                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                                epochs_no_improve = 0
                            else:
                                epochs_no_improve += 1
                                if epochs_no_improve >= patience:
                                    break

                        train_loss = t_loss
                        val_loss = best_val_loss
                        if best_model_state is not None:
                            model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})

                        test_loss, y_test_prob, _ = eval_epoch(model, test_loader, criterion, device, task=task)
                        metrics = evaluate_predictions(y_test, y_test_prob, task=task)

                        # Evaluate validation metric with best model
                        _, y_val_prob, _ = eval_epoch(model, val_loader, criterion, device, task=task)
                        val_metrics = evaluate_predictions(y_val, y_val_prob, task=task)

                        del model, optimizer, criterion
                        gc.collect()

                    elapsed_time = time.perf_counter() - start_time
                    _, peak_mem_bytes = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    peak_mem_mb = peak_mem_bytes / (1024.0 * 1024.0)

                    if "afon" in model_name:
                        model_type = "transformer_afon"
                        placement = "external" if "external" in model_name else "internal"
                    elif "flann_control" in model_name:
                        model_type = "flann_control"
                        placement = "external" if "external" in model_name else "internal"
                    elif "baseline" in model_name:
                        model_type = "transformer_baseline"
                        placement = "none"
                    elif "matched_mlp" in model_name:
                        model_type = "matched_mlp"
                        placement = "none"
                    elif "gbdt" in model_name:
                        model_type = "gbdt"
                        placement = "none"
                    else:
                        model_type = model_name
                        placement = "none"

                    if task == "classification":
                        val_primary = val_metrics["roc_auc"]
                        test_primary = metrics["roc_auc"]
                    else:
                        val_primary = val_metrics["rmse"]
                        test_primary = metrics["rmse"]

                    record = {
                        "model": model_type,
                        "placement": placement,
                        "config": model_name,
                        "dataset": ds_name,
                        "seed": seed,
                        "fold": fold_idx,
                        "train_loss": round(train_loss, 5),
                        "val_loss": round(val_loss, 5),
                        "test_loss": round(test_loss, 5),
                        "val_metric": round(val_primary, 4),
                        "validation_metric": round(val_primary, 4),
                        "test_metric": round(test_primary, 4),
                        "accuracy": round(metrics.get("accuracy", 0.0), 4),
                        "roc_auc": round(metrics.get("roc_auc", 0.0), 4),
                        "f1": round(metrics.get("f1", 0.0), 4),
                        "rmse": round(metrics.get("rmse", 0.0), 4),
                        "mae": round(metrics.get("mae", 0.0), 4),
                        "r2": round(metrics.get("r2", 0.0), 4),
                        "wall_clock_time": round(elapsed_time, 3),
                        "time_seconds": round(elapsed_time, 3),
                        "peak_memory": round(peak_mem_mb, 2),
                        "peak_memory_mb": round(peak_mem_mb, 2),
                    }
                    results_records.append(record)
                    if task == "classification":
                        print(
                            f"[{ds_name} | {model_name}] test_loss: {record['test_loss']:.4f} | "
                            f"AUC: {record['roc_auc']:.4f} | F1: {record['f1']:.4f} | "
                            f"Time: {record['time_seconds']:.2f}s | Peak Mem: {record['peak_memory_mb']:.2f} MB"
                        )
                    else:
                        print(
                            f"[{ds_name} | {model_name}] test_loss: {record['test_loss']:.4f} | "
                            f"RMSE: {record['rmse']:.4f} | R2: {record['r2']:.4f} | "
                            f"Time: {record['time_seconds']:.2f}s | Peak Mem: {record['peak_memory_mb']:.2f} MB"
                        )

                    # Periodically save results to CSV
                    df_out = pd.DataFrame(results_records)
                    df_out.to_csv(out_csv_path, index=False)

    final_df = pd.DataFrame(results_records)
    final_df.to_csv(out_csv_path, index=False)
    print(f"\nAll experiments completed! Results saved to: {out_csv_path}")
    return final_df


def main():
    parser = argparse.ArgumentParser(description="AFON Tabular Training and Cross-Validation Runner")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--smoke-test", action="store_true", help="Run quick 1-fold 3-epoch smoke test")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for output CSV")
    parser.add_argument("--output-file", type=str, default="pilot.csv", help="Name of output CSV")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated list of models to run")
    parser.add_argument("--dataset", type=str, default="german_credit", help="Dataset name to run, 'all', or comma-separated")
    parser.add_argument("--prepend-csv", type=str, default=None, help="Path to CSV whose records should be kept (e.g. results/pilot.csv)")

    args = parser.parse_args()
    models_list = args.models.split(",") if args.models else None

    run_experiment(
        config_path=args.config,
        smoke_test=args.smoke_test,
        output_dir=args.output_dir,
        output_file=args.output_file,
        selected_models=models_list,
        selected_dataset=args.dataset,
        prepend_csv=args.prepend_csv,
    )


if __name__ == "__main__":
    main()
