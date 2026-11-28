"""
PyTorch implementation of the Adaptive Feature Modulation (AFON) module.
Ported directly from the exact mathematical reference in code/afon_or_demo.py.

Forward pass:
    S = sigmoid(H WS + bS)
    W = sigmoid(H WW + bW)
    R = sigmoid(H WR + bR)
    FT = GELU(H WT1 + bT1) WT2 + bT2
    M = FT * S * W * R
    out = LayerNorm(H + Dropout(M))

Parameter count:
    5 * D^2 + 7 * D  (5,344 parameters when D = 32)
"""

import math
from typing import Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


class AFON(nn.Module):
    """
    Adaptive Feature Modulation (AFON) residual module for tabular representations.

    Parameters:
        D: Embedding dimension (e.g. 32).
        dropout: Dropout rate applied to modulated residual branch M before addition.
        placement: Architectural placement mode ('external' before self-attention,
                   or 'internal' between multi-head self-attention and FFN).
    """

    def __init__(
        self,
        D: int,
        dropout: float = 0.0,
        placement: str = "external",
    ):
        super().__init__()
        if placement not in ("external", "internal"):
            raise ValueError(
                f"AFON placement must be 'external' or 'internal', got '{placement}'"
            )

        self.D = D
        self.dropout_rate = float(dropout)
        self.placement = placement

        # Exact parameters matching 5 * D^2 + 7 * D
        # 1. Selection gate S
        self.WS = nn.Parameter(torch.empty(D, D))
        self.bS = nn.Parameter(torch.empty(D))

        # 2. Weighting gate W
        self.WW = nn.Parameter(torch.empty(D, D))
        self.bW = nn.Parameter(torch.empty(D))

        # 3. Reliability gate R
        self.WR = nn.Parameter(torch.empty(D, D))
        self.bR = nn.Parameter(torch.empty(D))

        # 4. Two-layer non-linear Transformation branch FT
        self.WT1 = nn.Parameter(torch.empty(D, D))
        self.bT1 = nn.Parameter(torch.empty(D))
        self.WT2 = nn.Parameter(torch.empty(D, D))
        self.bT2 = nn.Parameter(torch.empty(D))

        # 5. LayerNorm parameters (gamma and beta)
        self.layer_norm = nn.LayerNorm(D, eps=1e-5)

        # 6. Dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self, seed: Optional[int] = None) -> None:
        """
        Initializes weights using standard normal scaled by 1/sqrt(D) and biases to zero,
        consistent with code/afon_or_demo.py.
        """
        if seed is not None:
            torch.manual_seed(seed)

        s = 1.0 / math.sqrt(self.D)
        for param in (self.WS, self.WW, self.WR, self.WT1, self.WT2):
            nn.init.normal_(param, mean=0.0, std=s)

        for bias in (self.bS, self.bW, self.bR, self.bT1, self.bT2):
            nn.init.zeros_(bias)

        self.layer_norm.reset_parameters()

    def n_params(self) -> int:
        """Returns total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(
        self,
        H: torch.Tensor,
        return_gates: bool = False,
    ) -> torch.Tensor:
        """
        Executes AFON forward pass.

        Input:
            H: Tensor of shape (..., D), typically (B, T, D) where B is batch size,
               T is sequence length / number of feature tokens, and D is embedding width.
            return_gates: If True, also returns intermediate dictionary containing (S, W, R, FT, M).
        Output:
            H_out: Tensor of identical shape (..., D).
        """
        # Exact affine projections + sigmoid gates in (0, 1)
        S = torch.sigmoid(H @ self.WS + self.bS)
        W = torch.sigmoid(H @ self.WW + self.bW)
        R = torch.sigmoid(H @ self.WR + self.bR)

        # Exact two-layer transformation branch with exact GELU: a * Phi(a)
        FT = F.gelu(H @ self.WT1 + self.bT1, approximate="none") @ self.WT2 + self.bT2

        # Elementwise multiplicative modulation
        M = FT * S * W * R

        # Dropout on modulated representation
        M_dropped = self.dropout(M)

        # Residual addition + LayerNorm
        H_out = self.layer_norm(H + M_dropped)

        if return_gates:
            return H_out, {"S": S, "W": W, "R": R, "FT": FT, "M": M}
        return H_out


# Backward compatibility alias
AFONModule = AFON
