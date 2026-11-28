"""
Tests for residual identity behavior in AFON.
When modulation M = 0, the output must be strictly LayerNorm(H).
"""

import pytest
import torch
import torch.nn as nn
from code.afon import AFON


def test_zero_modulation_identity():
    """
    If the transformation branch output FT is zero (or gates force M=0),
    M = FT * S * W * R = 0.
    Then out = LayerNorm(H + 0) == LayerNorm(H).
    """
    torch.manual_seed(42)
    B, L, D = 4, 8, 32
    afon = AFON(D=D, dropout=0.0)
    afon.eval()

    # Zero out transformation second layer weights and biases: FT = 0
    with torch.no_grad():
        afon.WT2.zero_()
        afon.bT2.zero_()

    H = torch.randn(B, L, D)
    out = afon(H)

    # Compute expected LayerNorm(H) using AFON's own layer_norm layer
    expected = afon.layer_norm(H)

    assert torch.allclose(out, expected, atol=1e-6), (
        "AFON output with zero modulation does not match LayerNorm(H)"
    )


def test_zero_gates_modulation_identity():
    """
    If any gate evaluates to zero everywhere, M = 0 and out = LayerNorm(H).
    We simulate this by forcing selection gate bias bS to a large negative number
    and WS to zero, making S = sigmoid(-1000) ~= 0.
    """
    B, L, D = 4, 8, 32
    afon = AFON(D=D, dropout=0.0)
    afon.eval()

    with torch.no_grad():
        afon.WS.zero_()
        afon.bS.fill_(-1000.0)  # sigmoid(-1000) == 0.0

    H = torch.randn(B, L, D)
    out = afon(H)
    expected = afon.layer_norm(H)

    assert torch.allclose(out, expected, atol=1e-6), (
        "AFON output with saturated zero gate does not match LayerNorm(H)"
    )
