"""
Scientifically Reliable and Reproducible Test Evaluation Engine for AFON-TAB.

Core Architectural Principles & Scientific Integrity:
------------------------------------------------------
1. Test Data Integrity:
   - Ground-truth labels are collected directly from the test DataLoader batch-by-batch.
   - If a separate y_test is supplied, it is validated against the collected labels
     for exact length and element-by-element equality. Any ordering mismatch raises ValueError.
   - The test DataLoader is verified to have shuffle=False (RandomSampler rejected).
   - Empty test datasets are rejected explicitly.

2. Model Output Contract:
   - All binary classification models in AFON produce unconstrained raw logits in (-inf, +inf).
   - Sigmoid activation is applied exactly once inside this evaluation engine: p = sigma(logits).
   - Models returning tuples (e.g., (logits, diagnostics)) have logits unpacked from index 0.
   - Output tensors are validated for finite values (no NaN or Inf) and matching dimensions.
   - Probability outputs passed as logits (e.g., trapped in [0, 1] with no negative values)
     are rejected explicitly as contract violations.
   - Prediction count is strictly verified to match test sample count.

3. Metric Calculations:
   - compute_all_metrics() is the single source of truth for all metrics.
   - Undefined ROC-AUC / PR-AUC on single-class datasets return None and are handled transparently.
   - ROC curve visualization is safely skipped for single-class evaluation data.
   - Full floating-point precision is preserved in saved JSON reports.

4. Computational Benchmarking:
   - Reproducible measurement of total parameters, trainable parameters, model size in bytes,
     MACs/FLOPs (where supported), model-only latency, end-to-end latency, throughput, and peak memory.
   - Warmup runs and repeated measurements with device synchronization (CUDA synchronize if GPU).
   - Identical benchmark inputs across all models.
   - Unavailable measurements are reported explicitly rather than invented.

5. Experiment Management:
   - Unique, timestamped experiment output directories prevent overwriting past results.
   - Comprehensive metadata logging: seeds, dataset/split IDs, model configurations, and software versions.

6. Statistical Reporting:
   - Single-run evaluations document that statistical significance cannot be inferred from a single seed.
   - Validation-based model selection is kept distinct from final untouched test set evaluation.
"""

from datetime import datetime
import json
import logging
from pathlib import Path
import platform
import sys
import time
import tracemalloc
from typing import Dict, Any, List, Tuple, Optional, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler

try:
    from .metrics import compute_all_metrics
    from .calibration import plot_reliability_diagrams
except ImportError:
    from evaluation.metrics import compute_all_metrics
    from evaluation.calibration import plot_reliability_diagrams

logger = logging.getLogger(__name__)


class EvaluationResults(dict):
    """
    Structured container for holistic evaluation results.
    Inherits from dict so that model metrics remain accessible via results[model_name],
    while exposing attached experiment metadata, directory path, and benchmark tables.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.experiment_dir: Optional[Path] = None
        self.metadata: Dict[str, Any] = {}
        self.benchmarks: Dict[str, Any] = {}
        self.summary_df: Optional[pd.DataFrame] = None
        self.benchmark_df: Optional[pd.DataFrame] = None


def _safe_to_markdown(df: pd.DataFrame, filepath: Path) -> None:
    """Safely exports a pandas DataFrame to Markdown format."""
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


def validate_test_data(
    test_loader: DataLoader,
    y_test: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Validates DataLoader configuration and extracts ground-truth test labels.

    Checks:
    1. Rejects empty DataLoader / dataset.
    2. Ensures DataLoader does NOT use shuffle (RandomSampler rejected).
    3. Collects labels batch-by-batch into a unified 1D NumPy array.
    4. Validates that targets are binary ({0, 1}).
    5. If y_test is supplied, verifies exact length and element-by-element equality.
       Fails explicitly on any mismatch or reordering.

    Returns:
        1D clean integer NumPy array of ground-truth test labels.
    """
    # 1. Null check
    if test_loader is None:
        raise ValueError("test_loader cannot be None.")

    # 2. Check shuffle / sampler
    sampler = getattr(test_loader, "sampler", None)
    if isinstance(sampler, RandomSampler):
        raise ValueError(
            "Data integrity violation: test_loader has shuffle=True (RandomSampler detected). "
            "Evaluation requires a deterministic, un-shuffled DataLoader (shuffle=False) to ensure "
            "reproducibility and strict label alignment."
        )

    # 3. Check dataset length if available
    if hasattr(test_loader, "dataset") and test_loader.dataset is not None:
        if len(test_loader.dataset) == 0:
            raise ValueError("Test dataset is empty. Cannot evaluate models on an empty test set.")

    # 4. Collect labels batch-by-batch directly from DataLoader
    collected_labels: List[np.ndarray] = []
    for batch_idx, batch in enumerate(test_loader):
        if not isinstance(batch, (list, tuple)) or len(batch) < 2:
            raise ValueError(f"Batch {batch_idx} does not contain a (features, targets) pair.")
        _, y_b = batch[0], batch[1]
        if y_b is None:
            raise ValueError(f"Batch {batch_idx} contains None for targets.")
        y_arr = y_b.cpu().numpy().flatten()
        collected_labels.append(y_arr)

    if not collected_labels or sum(len(a) for a in collected_labels) == 0:
        raise ValueError("Test dataset yielded 0 samples. Cannot evaluate models on an empty test set.")

    y_collected = np.concatenate(collected_labels)

    # Check finite
    if not np.all(np.isfinite(y_collected)):
        raise ValueError("Test targets contain non-finite values (NaN or Inf detected).")

    # Check binary {0, 1}
    unique_labels = set(np.unique(y_collected))
    valid_binary_set = {0, 1, 0.0, 1.0, False, True}
    if not unique_labels.issubset(valid_binary_set):
        raise ValueError(
            f"Test targets must contain only binary labels ({0, 1}). "
            f"Found invalid target values: {sorted(list(unique_labels))}"
        )
    y_collected_clean = y_collected.astype(int)

    # 5. Validate against separately supplied y_test if provided
    if y_test is not None:
        try:
            y_test_arr = np.asarray(y_test).flatten()
        except Exception as exc:
            raise ValueError(f"Failed to convert supplied y_test to array: {exc}") from exc

        if len(y_test_arr) != len(y_collected_clean):
            raise ValueError(
                f"Data integrity mismatch: Separately supplied y_test has length {len(y_test_arr)}, "
                f"but test_loader yielded {len(y_collected_clean)} samples."
            )

        y_test_clean = y_test_arr.astype(int)
        mismatches = np.where(y_test_clean != y_collected_clean)[0]
        if len(mismatches) > 0:
            first_idx = int(mismatches[0])
            raise ValueError(
                f"Data integrity mismatch: Label alignment failure between test_loader and y_test! "
                f"First mismatch at index {first_idx}: test_loader={y_collected_clean[first_idx]}, "
                f"y_test={y_test_clean[first_idx]}. Total mismatches: {len(mismatches)} / {len(y_collected_clean)}. "
                f"Ensure test_loader ordering matches y_test and shuffle=False."
            )

    return y_collected_clean


def extract_model_probabilities(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    model_name: str,
    expected_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Executes model inference over test_loader, validates the model output contract,
    and returns (raw_logits, probabilities).

    Model Output Contract:
    1. Models must produce raw unconstrained logits in (-inf, +inf).
    2. Tuple outputs have logits extracted from index 0.
    3. Logits must be finite (no NaN, no Inf).
    4. Logits shape must match (B,) or (B, 1).
    5. Probability outputs passed as logits (all in [0, 1] with min >= 0 on multi-sample datasets)
       are rejected as contract violations to prevent double-sigmoid distortion.
    6. Sigmoid is applied exactly once: probs = torch.sigmoid(logits).
    7. Total prediction count must exactly match expected_count.
    """
    model.to(device)
    model.eval()

    logits_list: List[np.ndarray] = []
    probs_list: List[np.ndarray] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            X_b = batch[0].to(device)
            out = model(X_b)

            # Unpack tuple output
            if isinstance(out, tuple):
                logits_tensor = out[0]
            else:
                logits_tensor = out

            if not isinstance(logits_tensor, torch.Tensor):
                raise ValueError(
                    f"Model '{model_name}' returned non-tensor output of type '{type(logits_tensor).__name__}'."
                )

            # Check finite
            if not torch.isfinite(logits_tensor).all():
                raise ValueError(
                    f"Model '{model_name}' produced non-finite logits (NaN or Inf detected) in batch {batch_idx}."
                )

            # Validate shape
            if logits_tensor.ndim > 2 or (logits_tensor.ndim == 2 and logits_tensor.shape[1] != 1):
                raise ValueError(
                    f"Model '{model_name}' produced invalid logits shape {tuple(logits_tensor.shape)}. "
                    f"Binary classification models must produce (B,) or (B, 1) logits."
                )

            batch_logits = logits_tensor.flatten()

            # Apply sigmoid exactly once
            batch_probs = torch.sigmoid(batch_logits)

            logits_list.append(batch_logits.cpu().numpy())
            probs_list.append(batch_probs.cpu().numpy())

    all_logits = np.concatenate(logits_list) if logits_list else np.array([], dtype=float)
    all_probs = np.concatenate(probs_list) if probs_list else np.array([], dtype=float)

    # Verify prediction count
    if len(all_logits) != expected_count:
        raise ValueError(
            f"Prediction count mismatch: Model '{model_name}' produced {len(all_logits)} predictions, "
            f"but test dataset contains {expected_count} samples."
        )

    # Validate output contract: reject models that already return probabilities as logits
    # If all outputs across multiple samples are strictly trapped in [0.0, 1.0] with min >= 0.0:
    if len(all_logits) >= 2:
        min_logit = float(np.min(all_logits))
        max_logit = float(np.max(all_logits))
        if 0.0 <= min_logit and max_logit <= 1.0:
            raise ValueError(
                f"Model output contract violation: Model '{model_name}' produced outputs strictly "
                f"bounded within [0.0, 1.0] (min={min_logit:.4f}, max={max_logit:.4f}) with no negative values. "
                f"The AFON evaluation engine requires unconstrained raw logits in (-inf, +inf). "
                f"Applying sigmoid to existing probabilities would compress predictions into [0.5, 0.731]. "
                f"Ensure the model does not include an internal nn.Sigmoid() activation in its classification head."
            )

    return all_logits, all_probs


def compute_model_flops(
    model: nn.Module,
    sample_input: torch.Tensor,
) -> Tuple[Optional[int], Optional[int], str]:
    """
    Computes MACs and FLOPs for a model given a sample input, if supported.
    Reports unavailable measurements explicitly rather than inventing values.

    Returns:
        (macs, flops, status_description)
    """
    # 1. Attempt thop if installed
    try:
        import thop  # type: ignore
        macs, _ = thop.profile(model, inputs=(sample_input,), verbose=False)
        return int(macs), int(macs * 2), "computed via thop"
    except (ImportError, Exception):
        pass

    # 2. Attempt PyTorch 2.1+ FlopCounterMode
    try:
        from torch.utils.flop_counter import FlopCounterMode  # type: ignore
        with FlopCounterMode(display=False) as fcm:
            _ = model(sample_input)
        total_flops = fcm.get_total_flops()
        if total_flops > 0:
            return int(total_flops // 2), int(total_flops), "computed via torch.utils.flop_counter"
    except (ImportError, Exception):
        pass

    return None, None, "unavailable (profiling library not installed or model architecture not supported by automated tracer)"


def benchmark_model(
    model: nn.Module,
    sample_input: torch.Tensor,
    device: torch.device,
    model_name: str = "model",
    warmup_runs: int = 10,
    repeat_runs: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Performs reproducible computational benchmarking of a single model:
    - Total parameters, trainable parameters, non-trainable parameters
    - Model size in bytes and megabytes
    - MACs and FLOPs (where supported, or explicit unavailable status)
    - Model-only forward latency (mean, median, std, min, max, p95)
    - End-to-end latency (CPU transfer -> GPU/device forward -> sigmoid -> CPU numpy)
    - Throughput (samples/sec)
    - Peak memory (CUDA max memory if GPU, tracemalloc if CPU)
    """
    torch.manual_seed(seed)
    model.to(device)
    model.eval()

    # 1. Parameter counts and model size
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    total_params = trainable_params + non_trainable_params

    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_size_bytes = param_bytes + buffer_bytes
    total_size_mb = total_size_bytes / (1024 * 1024)

    # 2. MACs / FLOPs estimation
    x_sample_dev = sample_input.to(device)
    macs, flops, flops_status = compute_model_flops(model, x_sample_dev)

    # Device synchronization helper
    def _sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # 3. Model-only inference latency (pure forward pass on device)
    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(x_sample_dev)
        _sync()

    # Repeated measurements
    latencies_model_only: List[float] = []
    with torch.no_grad():
        for _ in range(repeat_runs):
            _sync()
            t0 = time.perf_counter()
            _ = model(x_sample_dev)
            _sync()
            t1 = time.perf_counter()
            latencies_model_only.append((t1 - t0) * 1000.0)

    lat_m_arr = np.array(latencies_model_only)
    batch_size = max(1, len(sample_input))

    model_only_stats = {
        "mean_ms": float(np.mean(lat_m_arr)),
        "median_ms": float(np.median(lat_m_arr)),
        "std_ms": float(np.std(lat_m_arr, ddof=1)) if len(lat_m_arr) > 1 else 0.0,
        "min_ms": float(np.min(lat_m_arr)),
        "max_ms": float(np.max(lat_m_arr)),
        "p95_ms": float(np.percentile(lat_m_arr, 95)),
    }

    # 4. End-to-end inference latency (CPU tensor -> to(device) -> model -> sigmoid -> CPU numpy)
    sample_input_cpu = sample_input.detach().cpu()
    with torch.no_grad():
        for _ in range(warmup_runs):
            x_dev = sample_input_cpu.to(device)
            out = model(x_dev)
            if isinstance(out, tuple):
                out = out[0]
            _ = torch.sigmoid(out).cpu().numpy()
        _sync()

    latencies_e2e: List[float] = []
    with torch.no_grad():
        for _ in range(repeat_runs):
            _sync()
            t0 = time.perf_counter()
            x_dev = sample_input_cpu.to(device)
            out = model(x_dev)
            if isinstance(out, tuple):
                out = out[0]
            _ = torch.sigmoid(out).cpu().numpy()
            _sync()
            t1 = time.perf_counter()
            latencies_e2e.append((t1 - t0) * 1000.0)

    lat_e2e_arr = np.array(latencies_e2e)
    e2e_stats = {
        "mean_ms": float(np.mean(lat_e2e_arr)),
        "median_ms": float(np.median(lat_e2e_arr)),
        "std_ms": float(np.std(lat_e2e_arr, ddof=1)) if len(lat_e2e_arr) > 1 else 0.0,
        "min_ms": float(np.min(lat_e2e_arr)),
        "max_ms": float(np.max(lat_e2e_arr)),
        "p95_ms": float(np.percentile(lat_e2e_arr, 95)),
    }

    # Latency per sample and throughput
    latency_per_sample_ms = model_only_stats["mean_ms"] / batch_size
    throughput_samples_per_sec = (batch_size * 1000.0) / model_only_stats["mean_ms"] if model_only_stats["mean_ms"] > 0 else 0.0

    # 5. Peak memory measurement
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            _ = model(x_sample_dev)
        peak_bytes = int(torch.cuda.max_memory_allocated(device))
        peak_mb = float(peak_bytes / (1024 * 1024))
        memory_metric_type = "cuda_max_memory"
    else:
        tracemalloc.start()
        with torch.no_grad():
            _ = model(x_sample_dev)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_mb = float(peak_bytes / (1024 * 1024))
        memory_metric_type = "tracemalloc_peak"

    return {
        "model_name": model_name,
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "non_trainable_parameters": non_trainable_params,
        "model_size_bytes": total_size_bytes,
        "model_size_mb": total_size_mb,
        "macs": macs,
        "flops": flops,
        "flops_status": flops_status,
        "model_only_latency_ms": model_only_stats,
        "end_to_end_latency_ms": e2e_stats,
        "latency_per_sample_ms": latency_per_sample_ms,
        "throughput_samples_per_sec": throughput_samples_per_sec,
        "peak_memory_bytes": peak_bytes,
        "peak_memory_mb": peak_mb,
        "memory_metric_type": memory_metric_type,
        "device": str(device),
        "batch_size": batch_size,
        "warmup_runs": warmup_runs,
        "repeat_runs": repeat_runs,
        "benchmark_seed": seed,
    }


def resolve_experiment_dir(
    output_dir: Union[str, Path] = "outputs",
    experiment_id: Optional[str] = None,
) -> Path:
    """
    Creates a unique experiment directory to ensure no previous experiment is overwritten.
    If experiment_id is not specified, uses 'eval_YYYYMMDD_HHMMSS'.
    If the directory already exists and contains files, appends an incremental counter '_1', '_2', etc.
    """
    base = Path(output_dir)
    base.mkdir(parents=True, exist_ok=True)

    if experiment_id:
        folder_name = experiment_id
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"eval_{timestamp}"

    exp_dir = base / folder_name
    counter = 1
    while exp_dir.exists() and any(exp_dir.iterdir()):
        exp_dir = base / f"{folder_name}_{counter}"
        counter += 1

    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "figures").mkdir(parents=True, exist_ok=True)
    (exp_dir / "reports").mkdir(parents=True, exist_ok=True)
    return exp_dir


def evaluate_all_models(
    models: Dict[str, nn.Module],
    test_loader: DataLoader,
    y_test: Optional[np.ndarray] = None,
    training_histories: Optional[Dict[str, Dict[str, list]]] = None,
    device: str = "cpu",
    output_dir: str = "outputs",
    experiment_id: Optional[str] = None,
    dataset_name: str = "pima_indians_diabetes",
    split_id: str = "test",
    random_seed: int = 42,
    model_configs: Optional[Dict[str, Any]] = None,
    benchmark_warmup: int = 10,
    benchmark_repeats: int = 50,
) -> EvaluationResults:
    """
    Full Test Evaluation Suite for AFON and Baseline Models.

    Evaluates trained models on the untouched test partition, verifies data integrity,
    enforces the model output contract, calculates scientifically rigorous metrics,
    performs computational benchmarking, and outputs isolated experiment artifacts.

    Returns:
        EvaluationResults (dict subclass): Accessible by results[model_name] for backward compatibility,
        with attributes .experiment_dir, .metadata, .benchmarks, .summary_df, and .benchmark_df.
    """
    dev = torch.device(device)

    # 1. Resolve unique experiment output directory
    exp_dir = resolve_experiment_dir(output_dir=output_dir, experiment_id=experiment_id)
    fig_dir = exp_dir / "figures"
    rep_dir = exp_dir / "reports"

    # 2. Test data integrity validation
    y_ground_truth = validate_test_data(test_loader=test_loader, y_test=y_test)
    total_samples = len(y_ground_truth)
    unique_classes = [int(c) for c in np.unique(y_ground_truth)]
    single_class_target = bool(len(unique_classes) < 2)
    pos_count = int(np.sum(y_ground_truth == 1))
    pos_ratio = float(pos_count / total_samples) if total_samples > 0 else 0.0

    # 3. Extract sample input for benchmarking (first batch from DataLoader)
    first_batch = next(iter(test_loader))
    sample_bench_input = first_batch[0].clone().detach()

    # 4. Handle empty model collection safely
    results = EvaluationResults()
    results.experiment_dir = exp_dir

    if not models:
        logger.warning("evaluate_all_models called with an empty models dictionary. Returning empty results.")
        metadata_empty = {
            "experiment_id": exp_dir.name,
            "timestamp": datetime.now().isoformat(),
            "status": "completed_empty_models",
            "models_evaluated": [],
            "total_test_samples": total_samples,
            "classes_present": unique_classes,
            "single_class_target": single_class_target,
        }
        with open(rep_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
            json.dump(metadata_empty, f, indent=2)
        results.metadata = metadata_empty
        return results

    probs_dict: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    metrics_summary_list: List[Dict[str, Any]] = []
    benchmarks_summary_list: List[Dict[str, Any]] = []
    benchmarks_dict: Dict[str, Any] = {}

    # 5. Evaluate and benchmark each model
    for model_name, model in models.items():
        logger.info("Evaluating model: %s", model_name)

        # Extract predictions under model output contract
        raw_logits, y_prob = extract_model_probabilities(
            model=model,
            test_loader=test_loader,
            device=dev,
            model_name=model_name,
            expected_count=total_samples,
        )

        probs_dict[model_name] = (y_prob, y_ground_truth)

        # Compute full-precision metrics via compute_all_metrics()
        metrics = compute_all_metrics(
            y_true=y_ground_truth,
            y_prob=y_prob,
            threshold=0.5,
            round_digits=None,  # Full scientific precision preserved
        )

        # Run computational benchmarking
        bench_res = benchmark_model(
            model=model,
            sample_input=sample_bench_input,
            device=dev,
            model_name=model_name,
            warmup_runs=benchmark_warmup,
            repeat_runs=benchmark_repeats,
            seed=random_seed,
        )

        benchmarks_dict[model_name] = bench_res

        # Attach computational metrics to model result dictionary
        metrics["trainable_parameters"] = bench_res["trainable_parameters"]
        metrics["total_parameters"] = bench_res["total_parameters"]
        metrics["model_size_bytes"] = bench_res["model_size_bytes"]
        metrics["model_size_mb"] = bench_res["model_size_mb"]
        metrics["macs"] = bench_res["macs"]
        metrics["flops"] = bench_res["flops"]
        metrics["flops_status"] = bench_res["flops_status"]
        metrics["latency_mean_ms"] = bench_res["model_only_latency_ms"]["mean_ms"]
        metrics["latency_p95_ms"] = bench_res["model_only_latency_ms"]["p95_ms"]
        metrics["latency_per_sample_ms"] = bench_res["latency_per_sample_ms"]
        metrics["throughput_samples_per_sec"] = bench_res["throughput_samples_per_sec"]
        metrics["peak_memory_mb"] = bench_res["peak_memory_mb"]
        metrics["memory_metric_type"] = bench_res["memory_metric_type"]

        results[model_name] = metrics

        # Prepare summary row
        metrics_summary_list.append({
            "Model": model_name,
            "Accuracy": metrics["accuracy"],
            "Precision": metrics["precision"],
            "Recall/Sensitivity": metrics["recall_sensitivity"],
            "Specificity": metrics["specificity"],
            "F1-Score": metrics["f1_score"],
            "ROC-AUC": metrics["roc_auc"],
            "PR-AUC": metrics["pr_auc"],
            "Brier Score": metrics["brier_score"],
            "ECE": metrics["expected_calibration_error"],
            "Trainable Params": bench_res["trainable_parameters"],
            "Latency (ms/sample)": bench_res["latency_per_sample_ms"],
            "Throughput (samples/s)": bench_res["throughput_samples_per_sec"],
        })

        benchmarks_summary_list.append({
            "Model": model_name,
            "Total Params": bench_res["total_parameters"],
            "Trainable Params": bench_res["trainable_parameters"],
            "Size (MB)": round(bench_res["model_size_mb"], 4),
            "MACs": bench_res["macs"] if bench_res["macs"] is not None else "N/A",
            "FLOPs": bench_res["flops"] if bench_res["flops"] is not None else "N/A",
            "Latency Mean (ms)": round(bench_res["model_only_latency_ms"]["mean_ms"], 4),
            "Latency P95 (ms)": round(bench_res["model_only_latency_ms"]["p95_ms"], 4),
            "Throughput (samples/s)": round(bench_res["throughput_samples_per_sec"], 2),
            "Peak Memory (MB)": round(bench_res["peak_memory_mb"], 4),
        })

    # 6. Save summary tables and reports
    df_summary = pd.DataFrame(metrics_summary_list)
    df_summary.to_json(rep_dir / "models_evaluation_summary.json", indent=2, orient="records")
    _safe_to_markdown(df_summary, rep_dir / "models_evaluation_summary.md")

    df_bench = pd.DataFrame(benchmarks_summary_list)
    df_bench.to_json(rep_dir / "computational_benchmarks.json", indent=2, orient="records")
    _safe_to_markdown(df_bench, rep_dir / "computational_benchmarks.md")

    with open(rep_dir / "detailed_test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(rep_dir / "benchmarks_detailed.json", "w", encoding="utf-8") as f:
        json.dump(benchmarks_dict, f, indent=2)

    # 7. Experiment metadata
    metadata = {
        "experiment_id": exp_dir.name,
        "timestamp": datetime.now().isoformat(),
        "random_seed": random_seed,
        "dataset_identifier": dataset_name,
        "split_identifier": split_id,
        "total_test_samples": total_samples,
        "classes_present": unique_classes,
        "single_class_target": single_class_target,
        "positive_class_ratio": pos_ratio,
        "models_evaluated": list(models.keys()),
        "model_configurations": model_configs or {},
        "benchmarking_parameters": {
            "warmup_runs": benchmark_warmup,
            "repeat_runs": benchmark_repeats,
            "device": str(dev),
            "sample_input_shape": list(sample_bench_input.shape),
        },
        "software_versions": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None",
        },
        "scientific_integrity_notes": {
            "statistical_significance": (
                "A single test evaluation cannot establish statistical significance (p-values, confidence intervals). "
                "Multi-seed replication (e.g. via run_repeated.py) is required to report variance and confidence intervals."
            ),
            "validation_separation": (
                "Model selection and early stopping were performed strictly on the validation partition. "
                "This evaluation was executed strictly once on the untouched test partition without test-set threshold tuning."
            ),
            "model_output_contract": (
                "All binary classification models return unconstrained raw logits in (-inf, +inf). "
                "Probabilities are derived by applying sigmoid exactly once within the evaluation engine."
            ),
        },
    }

    with open(rep_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    results.metadata = metadata
    results.benchmarks = benchmarks_dict
    results.summary_df = df_summary
    results.benchmark_df = df_bench

    # 8. Visualizations
    palette = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e", "#e6ab02"]
    sns.set_theme(style="whitegrid")

    # Figure 1: ROC Curves
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    if single_class_target:
        ax.text(
            0.5,
            0.5,
            f"ROC Curves Skipped:\nSingle-class test dataset (class {unique_classes[0]}).\nROC-AUC is mathematically undefined.",
            ha="center",
            va="center",
            fontsize=11,
            color="#d95f02",
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.8", facecolor="#fff2e6", edgecolor="#d95f02"),
        )
        ax.set_title("Receiver Operating Characteristic (ROC) — Single Class Target", fontsize=12, weight="bold", pad=12)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    else:
        for idx, (name, (y_p, y_t)) in enumerate(probs_dict.items()):
            fpr, tpr, _ = roc_curve(y_t, y_p)
            auc_val = results[name].get("roc_auc")
            auc_str = f"{auc_val:.4f}" if auc_val is not None else "N/A"
            c = palette[idx % len(palette)]
            ax.plot(fpr, tpr, linewidth=2, color=c, label=f"{name} (AUC = {auc_str})")

        ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Random Guess (AUC = 0.5000)")
        ax.set_title("Receiver Operating Characteristic (ROC) on Untouched Test Set", fontsize=12, weight="bold", pad=12)
        ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
        ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(fig_dir / "roc_curves_comparison.png")
    plt.close(fig)

    # Figure 2: Confusion Matrices
    n_models = len(models)
    ncols = min(n_models, 4)
    nrows = (n_models + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), dpi=300, squeeze=False)

    for idx, (name, m_res) in enumerate(results.items()):
        r = idx // ncols
        c = idx % ncols
        ax_cm = axes[r, c]

        cm_raw = m_res["confusion_matrix"]
        tn, fp, fn, tp = cm_raw["tn"], cm_raw["fp"], cm_raw["fn"], cm_raw["tp"]
        tot = max(1, tn + fp + fn + tp)

        cm_counts = np.array([[tn, fp], [fn, tp]])
        annot_labels = np.array([
            [f"TN: {tn}\n({tn / tot:.1%})", f"FP: {fp}\n({fp / tot:.1%})"],
            [f"FN: {fn}\n({fn / tot:.1%})", f"TP: {tp}\n({tp / tot:.1%})"],
        ])

        sns.heatmap(
            cm_counts,
            annot=annot_labels,
            fmt="",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred 0", "Pred 1"],
            yticklabels=["True 0", "True 1"],
            ax=ax_cm,
        )
        ax_cm.set_title(name, fontsize=11, weight="bold")

    # Hide unused subplots
    for idx in range(n_models, nrows * ncols):
        r = idx // ncols
        c = idx % ncols
        axes[r, c].set_visible(False)

    plt.suptitle("Test Set Confusion Matrices across Architectures", fontsize=13, weight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Model Metrics Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
    metric_cols = ["Accuracy", "F1-Score", "Specificity", "Recall/Sensitivity"]
    if not single_class_target:
        metric_cols.append("ROC-AUC")

    melted_df = pd.melt(
        df_summary,
        id_vars=["Model"],
        value_vars=metric_cols,
        var_name="Metric",
        value_name="Score",
    )
    # Drop None scores if present
    melted_df = melted_df.dropna(subset=["Score"])

    if not melted_df.empty:
        sns.barplot(
            data=melted_df,
            x="Metric",
            y="Score",
            hue="Model",
            palette=palette[:n_models],
            edgecolor="black",
            linewidth=1.1,
            ax=ax,
        )
        ax.set_ylim(0.0, 1.05)
        ax.set_title("Holistic Test Metric Comparison across Architectures", fontsize=12, weight="bold", pad=12)
        ax.set_ylabel("Metric Score", fontsize=11)
        ax.legend(title="Model", frameon=True)
    plt.tight_layout()
    fig.savefig(fig_dir / "model_metrics_comparison.png")
    plt.close(fig)

    # Figure 4: Reliability Calibration Diagram
    try:
        plot_reliability_diagrams(probs_dict, save_path=str(fig_dir / "reliability_diagram.png"))
    except Exception as exc:
        logger.warning("Could not generate reliability diagram: %s", exc)

    # Figure 5: Computational Benchmark Comparison (3 Subplots)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)

    # Subplot A: Trainable Parameters
    sns.barplot(
        data=df_bench,
        x="Model",
        y="Trainable Params",
        palette=palette[:n_models],
        edgecolor="black",
        linewidth=1.1,
        ax=axes[0],
    )
    for p in axes[0].patches:
        h = p.get_height()
        axes[0].annotate(f"{int(h):,}", (p.get_x() + p.get_width() / 2.0, h), ha="center", va="bottom", fontsize=8, weight="bold")
    axes[0].set_title("Trainable Parameters", fontsize=11, weight="bold")
    axes[0].set_ylabel("Parameter Count", fontsize=10)
    plt.setp(axes[0].get_xticklabels(), rotation=25, ha="right")

    # Subplot B: Inference Latency per Sample (ms)
    sns.barplot(
        data=df_summary,
        x="Model",
        y="Latency (ms/sample)",
        palette=palette[:n_models],
        edgecolor="black",
        linewidth=1.1,
        ax=axes[1],
    )
    for p in axes[1].patches:
        h = p.get_height()
        axes[1].annotate(f"{h:.3f} ms", (p.get_x() + p.get_width() / 2.0, h), ha="center", va="bottom", fontsize=8, weight="bold")
    axes[1].set_title("Inference Latency per Sample", fontsize=11, weight="bold")
    axes[1].set_ylabel("Latency (ms)", fontsize=10)
    plt.setp(axes[1].get_xticklabels(), rotation=25, ha="right")

    # Subplot C: Throughput (samples/second)
    sns.barplot(
        data=df_summary,
        x="Model",
        y="Throughput (samples/s)",
        palette=palette[:n_models],
        edgecolor="black",
        linewidth=1.1,
        ax=axes[2],
    )
    for p in axes[2].patches:
        h = p.get_height()
        axes[2].annotate(f"{int(h):,}/s", (p.get_x() + p.get_width() / 2.0, h), ha="center", va="bottom", fontsize=8, weight="bold")
    axes[2].set_title("Inference Throughput", fontsize=11, weight="bold")
    axes[2].set_ylabel("Samples / Second", fontsize=10)
    plt.setp(axes[2].get_xticklabels(), rotation=25, ha="right")

    plt.suptitle("Computational Efficiency Benchmarks", fontsize=13, weight="bold", y=1.03)
    plt.tight_layout()
    fig.savefig(fig_dir / "computational_benchmark_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 6: Training & Validation Curves (if histories provided)
    if training_histories and len(training_histories) > 0:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
        has_history_curves = False
        for idx, (m_name, hist) in enumerate(training_histories.items()):
            if "epoch" in hist and "train_loss" in hist:
                has_history_curves = True
                epochs = hist["epoch"]
                c = palette[idx % len(palette)]
                axes[0].plot(epochs, hist["train_loss"], label=f"{m_name} (Train)", color=c, linestyle="--", alpha=0.7)
                if "val_loss" in hist:
                    axes[0].plot(epochs, hist["val_loss"], label=f"{m_name} (Val)", color=c, linewidth=2)
                if "val_auc" in hist:
                    axes[1].plot(epochs, hist["val_auc"], label=f"{m_name} (Val AUC)", color=c, linewidth=2)

        if has_history_curves:
            axes[0].set_title("Training & Validation BCE Loss Curves", fontsize=12, weight="bold")
            axes[0].set_xlabel("Epoch", fontsize=11)
            axes[0].set_ylabel("BCE Loss", fontsize=11)
            axes[0].legend(fontsize=8, frameon=True)

            axes[1].set_title("Validation ROC-AUC Curves", fontsize=12, weight="bold")
            axes[1].set_xlabel("Epoch", fontsize=11)
            axes[1].set_ylabel("ROC-AUC", fontsize=11)
            axes[1].set_ylim(0.48, 1.02)
            axes[1].legend(fontsize=8, frameon=True)

            plt.tight_layout()
            fig.savefig(fig_dir / "training_validation_curves.png")
        plt.close(fig)

    logger.info("Evaluation complete. Results saved to: %s", exp_dir)
    return results
