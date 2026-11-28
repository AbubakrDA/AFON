"""
Tests for shape preservation across AFON and baseline tabular models.
Strictly tabular-only: verifying (B, L, D) preservation and (B, n_features) -> (B,).
"""

import pytest
import torch
from code.afon import AFON
from code.baselines import (
    TabularTransformer,
    TabularTransformerAFON,
    ParameterMatchedResidualMLP,
)


@pytest.mark.parametrize("B,L,D", [
    (1, 8, 32),
    (4, 8, 32),
    (16, 12, 16),
    (32, 4, 64),
])
def test_afon_shape_preservation(B: int, L: int, D: int):
    module = AFON(D=D)
    H = torch.randn(B, L, D)
    out = module(H)
    assert out.shape == (B, L, D), f"Expected shape {(B, L, D)}, got {out.shape}"


@pytest.mark.parametrize("placement", ["external", "internal"])
def test_tabular_transformer_afon_shape(placement: str):
    B = 8
    n_features = 6
    D = 32
    model = TabularTransformerAFON(
        n_features=n_features,
        D=D,
        depth=2,
        num_heads=4,
        placement=placement,
        out_dim=1,
    )
    x = torch.randn(B, n_features)
    logits = model(x)
    assert logits.shape == (B,), f"Expected shape {(B,)}, got {logits.shape}"


def test_baseline_and_mlp_shapes():
    B = 10
    n_features = 8
    D = 32

    # Plain Tabular Transformer
    tf = TabularTransformer(n_features=n_features, D=D, depth=2, num_heads=4, out_dim=1)
    x = torch.randn(B, n_features)
    out_tf = tf(x)
    assert out_tf.shape == (B,), f"Expected (B,), got {out_tf.shape}"

    # Matched Residual MLP
    mlp = ParameterMatchedResidualMLP(n_features=n_features, D=D, depth=2, out_dim=1)
    out_mlp = mlp(x)
    assert out_mlp.shape == (B,), f"Expected (B,), got {out_mlp.shape}"
