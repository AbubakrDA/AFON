"""
Unit tests for the FLANN-style control module (code/flann_control.py) and its
integration into code/baselines.py.
"""

import inspect
import torch
import pytest

from code.afon import AFON
from code.flann_control import FLANNControl
from code.baselines import (
    TabularTransformerAFON,
    TabularTransformerFLANN,
    flann_control_external,
    flann_control_internal,
)


@pytest.mark.parametrize("D", [8, 16, 32, 64])
def test_flann_parameter_count_within_1_percent_of_afon(D: int):
    """Parameter count of FLANNControl must be within 1% of AFON (5D^2 + 7D)."""
    afon = AFON(D=D, dropout=0.1, placement="external")
    flann = FLANNControl(D=D, dropout=0.1, placement="external")

    p_afon = afon.n_params()
    p_flann = flann.n_params()
    rel_diff = abs(p_flann - p_afon) / float(p_afon)

    assert p_afon == 5 * D * D + 7 * D
    assert rel_diff <= 0.01, f"D={D}: p_flann={p_flann}, p_afon={p_afon}, rel_diff={rel_diff:.4%}"


@pytest.mark.parametrize("placement", ["external", "internal"])
def test_flann_full_model_parameter_count_matches_afon(placement: str):
    """Full TabularTransformerFLANN total parameter count matches TabularTransformerAFON within 1%."""
    afon_model = TabularTransformerAFON(n_features=20, D=32, depth=2, placement=placement)
    flann_model = TabularTransformerFLANN(n_features=20, D=32, depth=2, placement=placement)

    p_afon = sum(p.numel() for p in afon_model.parameters() if p.requires_grad)
    p_flann = sum(p.numel() for p in flann_model.parameters() if p.requires_grad)
    rel_diff = abs(p_flann - p_afon) / float(p_afon)

    assert rel_diff <= 0.01, f"placement={placement}: p_flann={p_flann}, p_afon={p_afon}"


@pytest.mark.parametrize("placement", ["external", "internal"])
def test_flann_output_shape_equals_input_shape(placement: str):
    """FLANNControl output shape must match input shape (B, T, D)."""
    flann = FLANNControl(D=32, dropout=0.1, placement=placement)
    H = torch.randn(4, 20, 32)
    out = flann(H)
    assert out.shape == H.shape

    model = (
        flann_control_external(n_features=20, D=32)
        if placement == "external"
        else flann_control_internal(n_features=20, D=32)
    )
    x = torch.randn(4, 20)
    y = model(x)
    assert y.shape == (4,)


def test_flann_has_no_sigmoid_and_no_gating_parameters():
    """FLANNControl must contain no sigmoid calls and no gating parameters."""
    flann = FLANNControl(D=32, dropout=0.1, placement="external")

    # Check parameter names for any gating terms
    forbidden_param_tokens = ("ws", "ww", "wr", "gate", "sigmoid")
    for name, _ in flann.named_parameters():
        low = name.lower()
        for tok in forbidden_param_tokens:
            assert tok not in low, f"Unexpected gating parameter '{name}' in FLANNControl"

    # Check submodule types for nn.Sigmoid
    for mod in flann.modules():
        assert not isinstance(mod, torch.nn.Sigmoid), "FLANNControl must not contain nn.Sigmoid"

    # Check forward and expand_basis source code for torch.sigmoid / F.sigmoid
    src = inspect.getsource(FLANNControl.forward) + inspect.getsource(FLANNControl.expand_basis)
    assert "sigmoid" not in src.lower(), "FLANNControl must not call sigmoid"


def test_flann_basis_is_fixed_not_trainable():
    """The basis expansion must be fixed (non-trainable) with deterministic outputs."""
    flann = FLANNControl(D=32, dropout=0.1, placement="external")

    # Only linear and layer_norm parameters exist
    param_names = {name for name, _ in flann.named_parameters()}
    assert param_names == {"linear.weight", "linear.bias", "layer_norm.weight", "layer_norm.bias"}

    # Basis expansion output is invariant to gradient updates on trainable layers
    H = torch.randn(3, 10, 32)
    phi_before = flann.expand_basis(H).detach().clone()

    loss = flann(H).sum()
    loss.backward()
    with torch.no_grad():
        for p in flann.parameters():
            if p.grad is not None:
                p -= 0.1 * p.grad

    phi_after = flann.expand_basis(H).detach()
    assert torch.equal(phi_before, phi_after), "Basis expansion must remain fixed after parameter updates"
