"""
AFON Diagnostics: Latent Gate Analysis, Distribution Visualizations,
Transformer Block Profiling, and Cross-Seed Stability Audits.

Scientific Principles & Methodological Grounding:
-------------------------------------------------
1. Architectural Universality:
   - Supports MLP AFON, Scenario A (External AFON), and Scenario B (Internal Transformer AFON).
   - Extracts all AFON mechanisms: Feature Selection (S), Feature Weighting (W),
     Reliability Modulation (R), Feature Transformation (T), and Combined Modulation (M).
   - Captures diagnostics from all Transformer blocks without discarding upper layers.

2. Distinction between Input Features and Latent Channels:
   - In Scenario A, token dimensions correspond 1-to-1 with input features.
   - In MLP AFON and Scenario B, gates operate on learned hidden representations in R^D.
     These channels must NEVER be conflated with or labeled as physical input features.

3. Cross-Seed Stability vs. Sample-Level Variation:
   - Sample-level variation reflects adaptive, instance-dependent modulation across test examples.
   - Seed-level variation reflects sensitivity of the learned representations to initialization
     and stochastic gradient optimization across repeated runs.
   - Stability is rigorously quantified using Spearman rank correlation, cosine similarity,
     and top-k / bottom-k Jaccard set overlap across seeds.

4. Scientific Integrity & Disclaimers:
   - Learned gate values represent mathematical attenuation/amplification learned via gradient
     descent to minimize empirical task loss.
   - Gate values do NOT establish physical sensor accuracy, biological importance, clinical causality,
     or actual computational hardware speedup. Soft gate attenuation is continuous scaling, not physical pruning.

5. Reproducibility & State Invariance:
   - Diagnostic extraction guarantees restoration of the model's original training/evaluation
     mode and device location.
   - Full numerical arrays are archived in compressed .npz archives alongside structured JSON metadata.
"""

from datetime import datetime
import json
import logging
from pathlib import Path
import sys
from typing import Dict, Any, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from datasets.load_data import EXPECTED_FEATURES

logger = logging.getLogger(__name__)

SCIENTIFIC_DISCLAIMER = (
    "Learned gate values reflect mathematical attenuation and amplification learned via gradient descent "
    "to minimize empirical loss on the training distribution. They do NOT establish physical sensor accuracy, "
    "biological importance, clinical causality, or hardware computational savings. Soft gate attenuation is a "
    "continuous scaling factor in [0, 1], NOT physical feature removal."
)


def _validate_finite_array(arr: np.ndarray, name: str) -> None:
    """Validates that a NumPy array contains only finite values (no NaN or Inf)."""
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Diagnostic tensor '{name}' contains non-finite values (NaN or Inf detected).")


def resolve_diagnostics_dir(base_dir: Union[str, Path] = "outputs/diagnostics") -> Path:
    """Resolves an isolated, non-overwriting directory for diagnostic artifacts."""
    base = Path(base_dir)
    base.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    diag_dir = base / f"diag_{timestamp}"
    counter = 1
    while diag_dir.exists() and any(diag_dir.iterdir()):
        diag_dir = base / f"diag_{timestamp}_{counter}"
        counter += 1
    diag_dir.mkdir(parents=True, exist_ok=True)
    return diag_dir


def extract_afon_diagnostics(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cpu",
) -> Dict[str, Any]:
    """
    Extracts internal AFON gate activations, transformations, and representations across a DataLoader.

    Guarantees:
    - Supports MLP AFON, Scenario A, and multi-block Scenario B.
    - Validates that the model supports return_diagnostics=True.
    - Captures S, W, R, T, and modulation across all batches.
    - Preserves full tensor dimensions without flattening.
    - Collects every Transformer block separately.
    - Restores the model's original training state and device upon completion.
    """
    if dataloader is None:
        raise ValueError("DataLoader cannot be None.")
    if hasattr(dataloader, "dataset") and dataloader.dataset is not None:
        if len(dataloader.dataset) == 0:
            raise ValueError("DataLoader dataset is empty. Cannot extract diagnostics.")

    # Save initial model state to guarantee invariance
    was_training = model.training
    model_params = list(model.parameters())
    original_device = model_params[0].device if model_params else torch.device("cpu")

    dev = torch.device(device)
    model.to(dev)
    model.eval()

    try:
        # Containers for extracted tensors
        # Multi-block container: block_idx -> {gate_name: [batch_arrays]}
        multi_block_data: Dict[int, Dict[str, List[np.ndarray]]] = {}
        single_block_data: Dict[str, List[np.ndarray]] = {
            "selection_gate": [],
            "weighting_gate": [],
            "reliability_gate": [],
            "transformation": [],
            "modulation": [],
        }

        scenario_identified: Optional[str] = None
        is_multi_block = False
        batch_count = 0
        total_samples = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if not isinstance(batch, (list, tuple)) or len(batch) < 1:
                    raise ValueError(f"Batch {batch_idx} is malformed. Expected at least features tensor.")
                X_batch = batch[0].to(dev)
                batch_size = len(X_batch)
                total_samples += batch_size

                # Model forward with diagnostics contract
                try:
                    out = model(X_batch, return_diagnostics=True)
                except TypeError as exc:
                    raise ValueError(
                        f"Model '{type(model).__name__}' does not support diagnostic extraction: "
                        f"forward() does not accept 'return_diagnostics=True'."
                    ) from exc

                if not isinstance(out, tuple) or len(out) < 2 or not isinstance(out[1], dict):
                    raise ValueError(
                        f"Model '{type(model).__name__}' violated diagnostic contract. "
                        f"Expected (logits, diagnostics_dict), got {type(out)}."
                    )

                _, diag = out[0], out[1]
                batch_count += 1

                # Detect architecture scenario
                if "block_diagnostics" in diag and len(diag["block_diagnostics"]) > 0:
                    # Scenario B: Multi-Block Transformer
                    is_multi_block = True
                    scenario_identified = diag.get("scenario", "Scenario B (Internal AFON Transformer)")
                    b_diags: List[Dict[str, torch.Tensor]] = diag["block_diagnostics"]

                    for blk_idx, b_dict in enumerate(b_diags):
                        if blk_idx not in multi_block_data:
                            multi_block_data[blk_idx] = {
                                "selection_gate": [],
                                "weighting_gate": [],
                                "reliability_gate": [],
                                "transformation": [],
                                "modulation": [],
                            }
                        for k in multi_block_data[blk_idx]:
                            if k in b_dict and b_dict[k] is not None:
                                multi_block_data[blk_idx][k].append(b_dict[k].detach().cpu().numpy())

                elif "afon_diagnostics" in diag and isinstance(diag["afon_diagnostics"], dict):
                    # Scenario A: External AFON Transformer
                    scenario_identified = diag.get("scenario", "Scenario A (External AFON Transformer)")
                    a_diag = diag["afon_diagnostics"]
                    for k in single_block_data:
                        if k in a_diag and a_diag[k] is not None:
                            single_block_data[k].append(a_diag[k].detach().cpu().numpy())

                elif "selection_gate" in diag:
                    # MLP AFON or direct AFONModule
                    scenario_identified = diag.get("scenario", "MLP AFON (Internal Representation)")
                    for k in single_block_data:
                        if k in diag and diag[k] is not None:
                            single_block_data[k].append(diag[k].detach().cpu().numpy())

                else:
                    raise ValueError(
                        f"Model returned diagnostic dictionary without recognized AFON gates. "
                        f"Keys present: {list(diag.keys())}"
                    )

        if batch_count == 0 or total_samples == 0:
            raise ValueError("DataLoader yielded 0 batches. Cannot extract diagnostics.")

        # Post-process, concatenate, and validate arrays
        results: Dict[str, Any] = {
            "scenario": scenario_identified,
            "total_samples": total_samples,
            "is_multi_block": is_multi_block,
            "scientific_disclaimer": SCIENTIFIC_DISCLAIMER,
        }

        if is_multi_block:
            blocks_dict: Dict[str, Dict[str, np.ndarray]] = {}
            num_blocks = len(multi_block_data)
            results["num_blocks"] = num_blocks

            for blk_idx in sorted(multi_block_data.keys()):
                blk_name = f"block_{blk_idx}"
                blk_arrays: Dict[str, np.ndarray] = {}
                for k, array_list in multi_block_data[blk_idx].items():
                    if array_list:
                        concat_arr = np.concatenate(array_list, axis=0)
                        _validate_finite_array(concat_arr, f"{blk_name}.{k}")
                        blk_arrays[k] = concat_arr
                    else:
                        blk_arrays[k] = np.array([])

                blocks_dict[blk_name] = blk_arrays

            results["blocks"] = blocks_dict

            # Inspect shape from block 0
            b0_s = blocks_dict["block_0"]["selection_gate"]
            results["dimensions"] = {
                "ndim": b0_s.ndim,
                "shape": list(b0_s.shape),
                "space_type": "latent_channels",
                "is_token_level": bool(b0_s.ndim == 3),
            }

            # Backward compatibility aliases referencing block 0
            results["selection_gates"] = blocks_dict["block_0"]["selection_gate"]
            results["weighting_gates"] = blocks_dict["block_0"]["weighting_gate"]
            results["reliability_gates"] = blocks_dict["block_0"]["reliability_gate"]
            results["transformations"] = blocks_dict["block_0"]["transformation"]
            results["modulations"] = blocks_dict["block_0"]["modulation"]

        else:
            single_arrays: Dict[str, np.ndarray] = {}
            for k, array_list in single_block_data.items():
                if array_list:
                    concat_arr = np.concatenate(array_list, axis=0)
                    _validate_finite_array(concat_arr, k)
                    single_arrays[k] = concat_arr
                else:
                    single_arrays[k] = np.array([])

            s_arr = single_arrays["selection_gate"]
            is_scenario_a = "Scenario A" in str(scenario_identified)
            results["dimensions"] = {
                "ndim": s_arr.ndim,
                "shape": list(s_arr.shape),
                "space_type": "input_features" if is_scenario_a else "latent_channels",
                "is_token_level": bool(s_arr.ndim == 3),
            }

            results["selection_gates"] = single_arrays["selection_gate"]
            results["weighting_gates"] = single_arrays["weighting_gate"]
            results["reliability_gates"] = single_arrays["reliability_gate"]
            results["transformations"] = single_arrays["transformation"]
            results["modulations"] = single_arrays["modulation"]

        return results

    finally:
        # Strictly restore original model state and device
        model.to(original_device)
        model.train(was_training)


def compute_gate_statistics(gate_array: np.ndarray) -> Dict[str, Any]:
    """
    Computes rigorous distribution summaries for a gate tensor across samples.
    Validates finite values and calculates mean, std, median, min, max, quantiles,
    and saturation rates.
    """
    if gate_array is None or gate_array.size == 0:
        return {}

    _validate_finite_array(gate_array, "gate_array")

    # If 3D [N, T, D], compute token-level (across D) and channel-level (across T) summaries
    if gate_array.ndim == 3:
        token_level_gates = gate_array.mean(axis=-1)   # [N, T]
        channel_level_gates = gate_array.mean(axis=1)  # [N, D]

        return {
            "tensor_shape": list(gate_array.shape),
            "token_level_summary": _summarize_2d_array(token_level_gates, dim_prefix="Token"),
            "latent_channel_summary": _summarize_2d_array(channel_level_gates, dim_prefix="Channel"),
            "global_statistics": _summarize_1d_flat(gate_array),
        }
    elif gate_array.ndim == 2:
        return {
            "tensor_shape": list(gate_array.shape),
            "channel_summary": _summarize_2d_array(gate_array, dim_prefix="Dim"),
            "global_statistics": _summarize_1d_flat(gate_array),
        }
    else:
        raise ValueError(f"Expected 2D or 3D gate array, got {gate_array.ndim}D.")


def _summarize_1d_flat(arr: np.ndarray) -> Dict[str, float]:
    """Calculates global distribution metrics for flattened tensor values."""
    flat = arr.flatten()
    return {
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "median": float(np.median(flat)),
        "min": float(np.min(flat)),
        "max": float(np.max(flat)),
        "q05": float(np.percentile(flat, 5)),
        "q25": float(np.percentile(flat, 25)),
        "q75": float(np.percentile(flat, 75)),
        "q95": float(np.percentile(flat, 95)),
        "sparsity_rate_below_0_1": float(np.mean(flat < 0.1)),
        "saturation_rate_above_0_9": float(np.mean(flat > 0.9)),
    }


def _summarize_2d_array(arr_2d: np.ndarray, dim_prefix: str = "Dim") -> Dict[str, Dict[str, float]]:
    """Calculates statistics for each column of a 2D array [N, D]."""
    num_cols = arr_2d.shape[1]
    stats_dict: Dict[str, Dict[str, float]] = {}
    for col_idx in range(num_cols):
        col_vals = arr_2d[:, col_idx]
        key = f"{dim_prefix}_{col_idx}"
        stats_dict[key] = {
            "mean": float(np.mean(col_vals)),
            "std": float(np.std(col_vals)),
            "median": float(np.median(col_vals)),
            "min": float(np.min(col_vals)),
            "max": float(np.max(col_vals)),
            "q05": float(np.percentile(col_vals, 5)),
            "q25": float(np.percentile(col_vals, 25)),
            "q75": float(np.percentile(col_vals, 75)),
            "q95": float(np.percentile(col_vals, 95)),
            "sparsity_rate": float(np.mean(col_vals < 0.1)),
            "saturation_rate": float(np.mean(col_vals > 0.9)),
        }
    return stats_dict


def compute_cross_seed_gate_stability(
    seed_diagnostics: Dict[Union[int, str], Dict[str, Any]],
    target_gate: str = "selection_gates",
    top_k_fraction: float = 0.25,
) -> Dict[str, Any]:
    """
    Rigorously evaluates AFON gate stability across repeated experimental seeds.

    Metrics:
    - Mean and standard deviation across seeds (seed-level variation).
    - Pairwise Spearman rank correlation matrix and mean rho.
    - Pairwise cosine similarity matrix and mean cosine similarity.
    - Top-k and bottom-k Jaccard set overlap across seeds.
    - Explicit documentation separating sample-level variation from seed-level variation.
    """
    seeds = sorted(list(seed_diagnostics.keys()), key=lambda s: str(s))
    if len(seeds) < 2:
        raise ValueError(f"Cross-seed stability requires at least 2 seeds, got {len(seeds)}.")

    # Extract sample-mean gate vector for each seed
    mean_vectors: Dict[Union[int, str], np.ndarray] = {}
    for seed in seeds:
        diag = seed_diagnostics[seed]
        gate_arr = diag.get(target_gate)
        if gate_arr is None or gate_arr.size == 0:
            raise ValueError(f"Seed {seed} does not contain '{target_gate}'.")

        _validate_finite_array(gate_arr, f"seed_{seed}_{target_gate}")

        # If 3D [N, T, D], average over tokens and samples to get channel representation [D]
        if gate_arr.ndim == 3:
            mean_vec = gate_arr.mean(axis=(0, 1))
        elif gate_arr.ndim == 2:
            mean_vec = gate_arr.mean(axis=0)
        else:
            raise ValueError(f"Expected 2D or 3D tensor for {target_gate}, got {gate_arr.ndim}D.")

        mean_vectors[seed] = mean_vec

    num_dims = len(next(iter(mean_vectors.values())))
    for s, vec in mean_vectors.items():
        if len(vec) != num_dims:
            raise ValueError(f"Dimensionality mismatch across seeds: seed {s} has dim {len(vec)}, expected {num_dims}.")

    matrix_stack = np.stack([mean_vectors[s] for s in seeds], axis=0)  # [K, D]

    # 1. Seed-level mean and standard deviation
    mean_across_seeds = np.mean(matrix_stack, axis=0)
    std_across_seeds = np.std(matrix_stack, axis=0, ddof=1) if len(seeds) > 1 else np.zeros(num_dims)
    cv_across_seeds = np.where(mean_across_seeds > 1e-6, std_across_seeds / mean_across_seeds, 0.0)

    # 2. Pairwise Spearman rank correlation
    num_seeds = len(seeds)
    spearman_matrix = np.eye(num_seeds, dtype=float)
    spearman_rhos: List[float] = []

    for i in range(num_seeds):
        for j in range(i + 1, num_seeds):
            vec_i = matrix_stack[i]
            vec_j = matrix_stack[j]
            rho, _ = stats.spearmanr(vec_i, vec_j)
            if np.isnan(rho):
                rho = 1.0 if np.allclose(vec_i, vec_j) else 0.0
            spearman_matrix[i, j] = float(rho)
            spearman_matrix[j, i] = float(rho)
            spearman_rhos.append(float(rho))

    mean_spearman_rho = float(np.mean(spearman_rhos)) if spearman_rhos else 1.0

    # 3. Pairwise Cosine Similarity
    cosine_matrix = np.eye(num_seeds, dtype=float)
    cosine_sims: List[float] = []

    for i in range(num_seeds):
        for j in range(i + 1, num_seeds):
            v_i = matrix_stack[i]
            v_j = matrix_stack[j]
            norm_prod = (np.linalg.norm(v_i) * np.linalg.norm(v_j))
            cos = float(np.dot(v_i, v_j) / norm_prod) if norm_prod > 1e-9 else 1.0
            cosine_matrix[i, j] = cos
            cosine_matrix[j, i] = cos
            cosine_sims.append(cos)

    mean_cosine_sim = float(np.mean(cosine_sims)) if cosine_sims else 1.0

    # 4. High-gate and Low-gate Set Overlap (Jaccard Index)
    k = max(1, int(np.ceil(top_k_fraction * num_dims)))
    top_k_jaccards: List[float] = []
    bottom_k_jaccards: List[float] = []

    for i in range(num_seeds):
        top_i = set(np.argsort(matrix_stack[i])[-k:])
        bottom_i = set(np.argsort(matrix_stack[i])[:k])
        for j in range(i + 1, num_seeds):
            top_j = set(np.argsort(matrix_stack[j])[-k:])
            bottom_j = set(np.argsort(matrix_stack[j])[:k])

            jacc_top = len(top_i & top_j) / len(top_i | top_j)
            jacc_bot = len(bottom_i & bottom_j) / len(bottom_i | bottom_j)

            top_k_jaccards.append(jacc_top)
            bottom_k_jaccards.append(jacc_bot)

    mean_top_jaccard = float(np.mean(top_k_jaccards)) if top_k_jaccards else 1.0
    mean_bottom_jaccard = float(np.mean(bottom_k_jaccards)) if bottom_k_jaccards else 1.0

    return {
        "target_gate": target_gate,
        "seeds_evaluated": [str(s) for s in seeds],
        "num_seeds": num_seeds,
        "feature_dim": num_dims,
        "top_k_count": k,
        "stability_metrics": {
            "mean_spearman_rank_correlation": mean_spearman_rho,
            "mean_cosine_similarity": mean_cosine_sim,
            "mean_top_k_jaccard_overlap": mean_top_jaccard,
            "mean_bottom_k_jaccard_overlap": mean_bottom_jaccard,
        },
        "spearman_correlation_matrix": spearman_matrix.tolist(),
        "cosine_similarity_matrix": cosine_matrix.tolist(),
        "per_dimension_seed_mean": [float(v) for v in mean_across_seeds],
        "per_dimension_seed_std": [float(v) for v in std_across_seeds],
        "per_dimension_seed_cv": [float(v) for v in cv_across_seeds],
        "scientific_disclaimer": SCIENTIFIC_DISCLAIMER,
        "variation_distinction_note": (
            "Sample-level variation captures instance-specific gating adaptation across test samples within a fixed seed. "
            "Seed-level variation quantifies the sensitivity of the expected gate pattern to random weight initialization "
            "and stochastic gradient descent trajectory."
        ),
    }


def plot_cross_seed_stability(
    stability_results: Dict[str, Any],
    save_dir: str = "outputs/figures",
    feature_names: Optional[List[str]] = None,
    filename: str = "afon_cross_seed_stability.png",
) -> Path:
    """
    Renders publication-grade cross-seed stability visualizations:
    - Subplot 1: Pairwise Seed Spearman Rank Correlation Heatmap.
    - Subplot 2: Pairwise Seed Cosine Similarity Heatmap.
    - Subplot 3: Cross-Seed Expected Gate Activation Profile (Mean +/- Seed-Level Std).
    """
    fig_path = Path(save_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    out_file = fig_path / filename

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=300)

    seeds = stability_results.get("seeds_evaluated", [])
    spearman_mat = np.array(stability_results.get("spearman_correlation_matrix", []))
    cosine_mat = np.array(stability_results.get("cosine_similarity_matrix", []))
    seed_means = np.array(stability_results.get("per_dimension_seed_mean", []))
    seed_stds = np.array(stability_results.get("per_dimension_seed_std", []))

    seed_labels = [f"Seed {s}" for s in seeds]

    # Subplot 1: Spearman Rank Correlation Heatmap
    sns.heatmap(
        spearman_mat,
        annot=True,
        fmt=".3f",
        cmap="Blues",
        vmin=-0.2,
        vmax=1.0,
        xticklabels=seed_labels,
        yticklabels=seed_labels,
        ax=axes[0],
        cbar_kws={"label": "Spearman Rho"},
    )
    axes[0].set_title("Pairwise Seed Rank Correlation", fontsize=11, weight="bold")
    plt.setp(axes[0].get_xticklabels(), rotation=30, ha="right")

    # Subplot 2: Cosine Similarity Heatmap
    sns.heatmap(
        cosine_mat,
        annot=True,
        fmt=".3f",
        cmap="Purples",
        vmin=0.0,
        vmax=1.0,
        xticklabels=seed_labels,
        yticklabels=seed_labels,
        ax=axes[1],
        cbar_kws={"label": "Cosine Similarity"},
    )
    axes[1].set_title("Pairwise Seed Cosine Similarity", fontsize=11, weight="bold")
    plt.setp(axes[1].get_xticklabels(), rotation=30, ha="right")

    # Subplot 3: Cross-Seed Activation Bar Plot (Mean +/- Std)
    num_dims = len(seed_means)
    dim_labels = (
        feature_names[:num_dims]
        if feature_names and len(feature_names) >= num_dims
        else [f"Dim_{i+1}" for i in range(num_dims)]
    )
    display_k = min(num_dims, 16)

    axes[2].bar(
        range(display_k),
        seed_means[:display_k],
        yerr=seed_stds[:display_k],
        capsize=4,
        color="#2b5c8f",
        edgecolor="black",
        alpha=0.85,
    )
    axes[2].set_xticks(range(display_k))
    axes[2].set_xticklabels(dim_labels[:display_k], rotation=35, ha="right", fontsize=9)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_ylabel("Expected Gate Activation", fontsize=10)
    axes[2].set_title("Cross-Seed Mean Activation +/- Seed Std", fontsize=11, weight="bold")

    plt.suptitle("AFON Cross-Seed Gate Stability and Reproducibility Audit", fontsize=13, weight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_file, bbox_inches="tight")
    plt.close(fig)

    logger.info("Saved cross-seed stability plot to %s", out_file)
    return out_file


def analyze_and_plot_gates(
    diagnostics: Dict[str, Any],
    feature_names: Optional[List[str]] = None,
    save_dir: str = "outputs/figures",
    report_dir: str = "outputs/reports",
    dataset_name: str = "pima_indians_diabetes",
    split_id: str = "test",
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Produces complete scientific visualizations and reports for AFON gate diagnostics.

    Artifacts Generated:
    1. Gate Distribution Plots (S, W, R).
    2. Sample-Wise Gate Heatmap (per-sample gate activations).
    3. Per-Block Comparison (for multi-block Transformer models).
    4. Combined Modulation Distribution Plot.
    5. Quantitative Diagnostic Summary Report (JSON).
    6. Full Numerical Tensor Archive (.npz).
    """
    fig_path = Path(save_dir)
    rep_path = Path(report_dir)
    fig_path.mkdir(parents=True, exist_ok=True)
    rep_path.mkdir(parents=True, exist_ok=True)

    s_gates = diagnostics.get("selection_gates")
    w_gates = diagnostics.get("weighting_gates")
    r_gates = diagnostics.get("reliability_gates")
    m_gates = diagnostics.get("modulations")

    if s_gates is None or s_gates.size == 0:
        logger.warning("No gate data available for plotting.")
        return {}

    is_multi_block = diagnostics.get("is_multi_block", False)
    scenario = diagnostics.get("scenario", "AFON")
    dim_info = diagnostics.get("dimensions", {})
    space_type = dim_info.get("space_type", "latent_channels")

    # If 3D, collapse token dimension for channel plotting, or collapse channel dimension for token plotting
    if s_gates.ndim == 3:
        # [N, T, D]
        n_samples, n_tokens, n_dim = s_gates.shape
        plot_s = s_gates.mean(axis=1)  # channel level [N, D]
        plot_w = w_gates.mean(axis=1) if w_gates is not None and w_gates.size > 0 else np.ones_like(plot_s)
        plot_r = r_gates.mean(axis=1) if r_gates is not None and r_gates.size > 0 else np.ones_like(plot_s)
        num_dims = n_dim
        dim_label_prefix = "Channel"
    else:
        # 2D [N, D]
        plot_s = s_gates
        plot_w = w_gates if w_gates is not None and w_gates.size > 0 else np.ones_like(plot_s)
        plot_r = r_gates if r_gates is not None and r_gates.size > 0 else np.ones_like(plot_s)
        num_dims = plot_s.shape[1]
        dim_label_prefix = "Feature" if space_type == "input_features" else "Latent"

    # Label generation: Never label latent channels as physical input features
    if space_type == "input_features" and feature_names and len(feature_names) == num_dims:
        dim_labels = feature_names
    else:
        dim_labels = [f"{dim_label_prefix}_{i+1}" for i in range(num_dims)]

    display_dims = min(num_dims, 16)
    sub_labels = dim_labels[:display_dims]

    sns.set_theme(style="whitegrid")

    # Figure 1: Gate Distributions (S, W, R)
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), dpi=300, sharex=True)
    gate_data = [
        ("Feature Selection Gate (S)", plot_s[:, :display_dims], axes[0], "#2b5c8f"),
        ("Feature Weighting Gate (W)", plot_w[:, :display_dims], axes[1], "#d95f02"),
        ("Reliability Modulation Gate (R)", plot_r[:, :display_dims], axes[2], "#7570b3"),
    ]

    for title, data, ax, color in gate_data:
        df_plot = pd.DataFrame(data, columns=sub_labels)
        sns.boxplot(data=df_plot, ax=ax, color=color, width=0.5, fliersize=2)
        ax.set_title(title, fontsize=11, weight="bold")
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("Activation [0, 1]", fontsize=10)

    axes[2].set_xticks(range(len(sub_labels)))
    axes[2].set_xticklabels(sub_labels, rotation=35, ha="right", fontsize=9)
    fig.suptitle(f"AFON Gate Distributions — {scenario}", fontsize=13, weight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(fig_path / "afon_gate_distributions.png")
    plt.close(fig)

    # Figure 2: Sample-Wise Gate Heatmap (First 30 samples)
    n_heat_samples = min(30, len(plot_s))
    fig, ax = plt.subplots(figsize=(10, 6.5), dpi=300)
    sns.heatmap(
        plot_s[:n_heat_samples, :display_dims],
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
        xticklabels=sub_labels,
        yticklabels=[f"Sample {i+1}" for i in range(n_heat_samples)],
        cbar_kws={"label": "Selection Gate (S) Activation"},
        ax=ax,
    )
    ax.set_title(f"Instance-Level Gate Modulation ({space_type})", fontsize=12, weight="bold", pad=12)
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    plt.tight_layout()
    fig.savefig(fig_path / "afon_sample_gate_heatmap.png")
    plt.close(fig)

    # Figure 3: Per-Block Transformer Gate Comparison (if multi-block)
    if is_multi_block and "blocks" in diagnostics:
        blocks = diagnostics["blocks"]
        fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
        blk_means: List[Dict[str, Any]] = []

        for blk_name, b_data in blocks.items():
            b_s = b_data["selection_gate"]
            b_w = b_data["weighting_gate"]
            b_r = b_data["reliability_gate"]
            blk_means.append({
                "Block": blk_name,
                "Selection (S)": float(np.mean(b_s)),
                "Weighting (W)": float(np.mean(b_w)),
                "Reliability (R)": float(np.mean(b_r)),
            })

        df_blk = pd.DataFrame(blk_means)
        melted_blk = pd.melt(df_blk, id_vars=["Block"], var_name="Gate", value_name="Mean Activation")
        sns.barplot(data=melted_blk, x="Block", y="Mean Activation", hue="Gate", ax=ax, palette=["#2b5c8f", "#d95f02", "#7570b3"])
        ax.set_ylim(0.0, 1.05)
        ax.set_title("Transformer Layer-Wise Mean AFON Gate Progression", fontsize=12, weight="bold", pad=12)
        plt.tight_layout()
        fig.savefig(fig_path / "afon_transformer_block_comparison.png")
        plt.close(fig)

    # Figure 4: Modulation Distribution Plot
    if m_gates is not None and m_gates.size > 0:
        flat_mod = m_gates.flatten()
        fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
        sns.histplot(flat_mod, bins=40, kde=True, color="#1b9e77", ax=ax)
        ax.set_title("Combined Modulation (M = T * S * W * R) Activation Density", fontsize=11, weight="bold")
        ax.set_xlabel("Modulation Value", fontsize=10)
        ax.set_ylabel("Sample Density", fontsize=10)
        plt.tight_layout()
        fig.savefig(fig_path / "afon_modulation_distribution.png")
        plt.close(fig)

    # Statistical summaries
    summary_report: Dict[str, Any] = {
        "metadata": {
            "scenario": scenario,
            "dataset_identifier": dataset_name,
            "split_identifier": split_id,
            "random_seed": seed,
            "timestamp": datetime.now().isoformat(),
            "blocks_evaluated": list(diagnostics["blocks"].keys()) if is_multi_block else ["block_0"],
        },
        "scenario": scenario,
        "space_type": space_type,
        "num_samples": len(plot_s),
        "total_dimensions": num_dims,
        "selection_gate_statistics": compute_gate_statistics(s_gates),
        "weighting_gate_statistics": compute_gate_statistics(w_gates) if w_gates is not None and w_gates.size > 0 else {},
        "reliability_gate_statistics": compute_gate_statistics(r_gates) if r_gates is not None and r_gates.size > 0 else {},
        "scientific_disclaimer": SCIENTIFIC_DISCLAIMER,
    }

    # Save summary report JSON
    rep_file = rep_path / "afon_diagnostics_report.json"
    with open(rep_file, "w", encoding="utf-8") as f:
        json.dump(summary_report, f, indent=2)

    # Save full numerical array archive (.npz)
    save_arrays: Dict[str, np.ndarray] = {
        "selection_gates": s_gates,
        "weighting_gates": w_gates if w_gates is not None else np.array([]),
        "reliability_gates": r_gates if r_gates is not None else np.array([]),
    }
    if m_gates is not None:
        save_arrays["modulations"] = m_gates

    npz_file = rep_path / "afon_diagnostics_tensors.npz"
    np.savez_compressed(npz_file, **save_arrays)

    logger.info("Saved AFON diagnostics report to %s and tensors to %s", rep_file, npz_file)
    return summary_report


__all__ = [
    "extract_afon_diagnostics",
    "compute_gate_statistics",
    "compute_cross_seed_gate_stability",
    "plot_cross_seed_stability",
    "analyze_and_plot_gates",
    "resolve_diagnostics_dir",
    "SCIENTIFIC_DISCLAIMER",
]
