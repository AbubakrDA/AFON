"""
AFON Live Research Visualiser — Computational Efficiency & Sparsity Analysis Engine.

Computes theoretical and physical resource metrics:
- Parameter counts (trainable vs total)
- Theoretical FLOPs / MACs estimation
- Physical CPU inference latency benchmark (wall-clock milliseconds per sample)
- Memory footprint estimation
- Channel activity & sparsity analysis
- Rigorous scientific disclaimer distinguishing soft weighting vs structured pruning
"""

from typing import Dict, Any, List, Optional, Tuple
import time
import numpy as np
import torch
import torch.nn as nn


def count_model_parameters(model: nn.Module) -> Dict[str, int]:
    """Counts total, trainable, and frozen parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "frozen_parameters": frozen,
    }


def estimate_transformer_macs(
    input_dim: int = 8,
    embed_dim: int = 32,
    depth: int = 2,
    num_heads: int = 4,
    ffn_multiplier: int = 2,
    has_afon: bool = True,
    afon_location: str = "external",  # "external" (Scenario A) or "internal" (Scenario B)
) -> int:
    """
    Computes theoretical Multiply-Accumulate Operations (MACs) per single sample forward pass.
    """
    N = input_dim
    D = embed_dim
    macs = 0

    # 1. Feature Tokenizer: N scalar features projected to D-dim tokens
    macs += N * D

    # 2. AFON Module MACs per call on [N, D] tokens:
    # Selection gate: D * D
    # Weighting gate: D * D
    # Reliability gate: D * D
    # Transformation MLP: 2 * (D * D)
    # Elementwise multiplications: 4 * D
    afon_macs_per_token = (5 * (D * D)) + (4 * D)
    total_afon_macs_per_module = N * afon_macs_per_token

    # 3. Standard Pre-LN Transformer Block MACs:
    # Q, K, V projections: 3 * (D * D) per token -> 3 * N * D^2
    # Attention score QK^T: N * N * D
    # Attention weighted sum (softmax(QK^T)V): N * N * D
    # Output projection: N * (D * D)
    # FFN: N * (D * (D * ffn_multiplier) + (D * ffn_multiplier) * D) = 2 * ffn_multiplier * N * D^2
    block_mha_macs = (4 * N * (D * D)) + (2 * (N * N) * D)
    block_ffn_macs = 2 * ffn_multiplier * N * (D * D)
    standard_block_macs = block_mha_macs + block_ffn_macs

    if has_afon:
        if afon_location == "external":
            # Scenario A: 1 external AFON module, then standard transformer blocks
            macs += total_afon_macs_per_module
            macs += depth * standard_block_macs
        else:
            # Scenario B: AFON module inside each of the depth blocks
            for _ in range(depth):
                macs += block_mha_macs
                macs += total_afon_macs_per_module
                macs += block_ffn_macs
    else:
        # Baseline: standard transformer blocks
        macs += depth * standard_block_macs

    # 4. Pooling & Head: D * output_dim (1)
    macs += D * 1

    return int(macs)


def measure_inference_latency(
    model: nn.Module,
    sample_batch: torch.Tensor,
    warmup_runs: int = 5,
    benchmark_runs: int = 20,
    device: str = "cpu",
) -> float:
    """
    Measures physical wall-clock CPU inference latency in milliseconds per single sample.
    """
    model.eval()
    dev = torch.device(device)
    model = model.to(dev)
    sample_batch = sample_batch.to(dev)
    batch_size = sample_batch.shape[0]

    # Warmup passes
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(sample_batch)

    # Benchmark passes
    times = []
    with torch.no_grad():
        for _ in range(benchmark_runs):
            t0 = time.perf_counter()
            _ = model(sample_batch)
            t1 = time.perf_counter()
            times.append((t1 - t0) * 1000.0)  # ms

    mean_batch_ms = float(np.mean(times))
    latency_per_sample_ms = mean_batch_ms / max(1, batch_size)
    return round(latency_per_sample_ms, 4)


def estimate_memory_mb(model: nn.Module, input_dim: int = 8, embed_dim: int = 32, batch_size: int = 32) -> float:
    """Estimates memory footprint of model parameters and forward activations in MB."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    
    # Estimate activation tensor footprint (rough 4x parameter size for backward + forward cache)
    activation_estimate_bytes = batch_size * input_dim * embed_dim * 4 * 16
    total_bytes = param_bytes + buffer_bytes + activation_estimate_bytes
    return round(total_bytes / (1024 * 1024), 3)


def analyze_feature_sparsity(
    gate_S_vector: List[float],
    gate_W_vector: List[float],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Evaluates channel activity, pruning potential, and sparsity ratios.
    """
    s_arr = np.array(gate_S_vector) if gate_S_vector else np.ones(8)
    w_arr = np.array(gate_W_vector) if gate_W_vector else np.ones(8)
    total_channels = len(s_arr)

    # Channels where selection gate S >= threshold
    active_mask = s_arr >= threshold
    active_count = int(np.sum(active_mask))
    inactive_count = total_channels - active_count
    active_ratio = float(active_count / max(1, total_channels))
    sparsity_pct = float((inactive_count / max(1, total_channels)) * 100.0)

    # Weighting modulation dynamics
    amplified_channels = int(np.sum(w_arr > 0.6))
    dampened_channels = int(np.sum(w_arr < 0.4))
    neutral_channels = total_channels - (amplified_channels + dampened_channels)

    return {
        "total_channels": total_channels,
        "active_channels": active_count,
        "inactive_channels": inactive_count,
        "active_channel_ratio": round(active_ratio, 3),
        "effective_sparsity_pct": round(sparsity_pct, 1),
        "amplified_channels": amplified_channels,
        "dampened_channels": dampened_channels,
        "neutral_channels": neutral_channels,
        "mean_selection": round(float(np.mean(s_arr)), 3),
        "mean_weighting": round(float(np.mean(w_arr)), 3),
    }


SCIENTIFIC_EFFICIENCY_DISCLAIMER = """
**Rigorous Scientific Distinction: Soft Weighting vs. Structural Pruning**
- **Soft Feature Modulation:** Continuous gate outputs $S, W, R \in (0, 1)$ perform differentiable, gradient-guided feature scaling. On standard deep learning hardware (CPU/GPU), dense matrix multiplications still execute for all channels. Computational graph dimensions are preserved.
- **Structural Pruning:** True physical FLOPs/latency reduction only occurs if an explicit threshold $\tau$ (e.g. $S_i < 0.5$) is used to dynamically mask out or skip computations in a sparse inference engine.
- **Reported Savings:** The sparsity metrics shown below indicate *effective information retention* and *pruning potential*, not automatic hardware acceleration in default dense PyTorch mode.
"""

