"""
Tests for exact numerical equivalence between NumPy reference and PyTorch AFON.
Transfers weights from NumPy AFON in code/afon_or_demo.py into PyTorch AFON in code/afon.py
and verifies output match within 1e-5 numerical tolerance.
"""

import math
import numpy as np
import pytest
import torch

from code.afon_or_demo import AFON as NumPyAFON
from code.afon import AFON as PyTorchAFON


def test_numpy_torch_numerical_match():
    D = 32
    seed = 42
    np_rng = np.random.default_rng(seed)

    # 1. Instantiate NumPy AFON
    np_model = NumPyAFON(D=D, seed=seed)

    # 2. Instantiate PyTorch AFON (dropout disabled)
    torch_model = PyTorchAFON(D=D, dropout=0.0)
    torch_model.eval()

    # 3. Transfer weights and biases exactly
    with torch.no_grad():
        torch_model.WS.copy_(torch.from_numpy(np_model.P["WS"].astype(np.float32)))
        torch_model.bS.copy_(torch.from_numpy(np_model.P["bS"].astype(np.float32)))

        torch_model.WW.copy_(torch.from_numpy(np_model.P["WW"].astype(np.float32)))
        torch_model.bW.copy_(torch.from_numpy(np_model.P["bW"].astype(np.float32)))

        torch_model.WR.copy_(torch.from_numpy(np_model.P["WR"].astype(np.float32)))
        torch_model.bR.copy_(torch.from_numpy(np_model.P["bR"].astype(np.float32)))

        torch_model.WT1.copy_(torch.from_numpy(np_model.P["WT1"].astype(np.float32)))
        torch_model.bT1.copy_(torch.from_numpy(np_model.P["bT1"].astype(np.float32)))

        torch_model.WT2.copy_(torch.from_numpy(np_model.P["WT2"].astype(np.float32)))
        torch_model.bT2.copy_(torch.from_numpy(np_model.P["bT2"].astype(np.float32)))

        torch_model.layer_norm.weight.copy_(torch.from_numpy(np_model.P["gamma"].astype(np.float32)))
        torch_model.layer_norm.bias.copy_(torch.from_numpy(np_model.P["beta"].astype(np.float32)))

    # 4. Generate identical test input H
    B, L = 2, 5
    H_np = np_rng.normal(0, 1, size=(B, L, D)).astype(np.float32)
    H_torch = torch.from_numpy(H_np)

    # 5. Forward passes
    out_np = np_model(H_np)
    with torch.no_grad():
        out_torch = torch_model(H_torch).cpu().numpy()

    # 6. Verify numerical match within 1e-5 tolerance
    max_diff = float(np.max(np.abs(out_np - out_torch)))
    assert np.allclose(out_np, out_torch, atol=1e-5), (
        f"NumPy and PyTorch AFON outputs differ by up to {max_diff:.2e} (tolerance is 1e-5)"
    )
