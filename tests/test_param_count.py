"""
Tests for AFON parameter counts.
Formula: P_AFON = 5 * D^2 + 7 * D
At D = 32: 5 * 1024 + 7 * 32 = 5,120 + 224 = 5,344 parameters.
"""

import pytest
import torch
from code.afon import AFON
from code.baselines import ParameterMatchedResidualBlock


@pytest.mark.parametrize("D,expected_count", [
    (16, 5 * 16**2 + 7 * 16),      # 5 * 256 + 112 = 1,392
    (32, 5 * 32**2 + 7 * 32),      # 5 * 1024 + 224 = 5,344
    (64, 5 * 64**2 + 7 * 64),      # 5 * 4096 + 448 = 20,928
    (128, 5 * 128**2 + 7 * 128),   # 5 * 16384 + 896 = 82,816
])
def test_afon_param_count(D: int, expected_count: int):
    module = AFON(D=D)
    actual_count = module.n_params()
    assert actual_count == expected_count, (
        f"AFON(D={D}) param count {actual_count} does not match expected {expected_count} (5D^2 + 7D)"
    )


def test_d32_canonical_count():
    """Explicitly verify canonical D=32 parameter count is exactly 5,344."""
    module = AFON(D=32)
    assert module.n_params() == 5344


def test_parameter_matched_residual_block_within_one_percent():
    """
    Assert that ParameterMatchedResidualBlock has parameter count within 1%
    of AFON's canonical 5D^2 + 7D parameter count.
    At D=32, target is 5,344. Residual block has 5,361 params (diff = 17, 0.318%).
    """
    D = 32
    target_count = 5 * D**2 + 7 * D  # 5,344
    block = ParameterMatchedResidualBlock(D=D)
    actual_count = block.n_params()

    rel_diff = abs(actual_count - target_count) / target_count
    assert rel_diff <= 0.01, (
        f"Block params {actual_count} differs from target {target_count} by {rel_diff:.4%}, "
        f"exceeding 1.0% tolerance"
    )
    assert actual_count == 5361
