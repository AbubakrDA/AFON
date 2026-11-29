"""
PyTorch implementation of the FLANN-style (Functional Link Artificial Neural Network)
control module for the AFON study.

Tests whether AFON's gain comes from learned, input-dependent gating or simply from
extra nonlinear features. Uses a fixed, non-learned nonlinear basis expansion:
    Basis(H) = [H, H^2, H^3, sin(pi * H), cos(pi * H)] (+ 4 fixed harmonic terms sin(2*pi*H) for exact 5D^2 + 7D parameter matching)
    out = LayerNorm(H + Dropout(Linear(Basis(H))))

Strictly NO learned gates, NO sigmoid, and NO product of gates.
Parameter count at D=32:
    (5*32 + 4)*32 + 32 (Linear) + 2*32 (LayerNorm) = 5,344 parameters (exact match to AFON).
"""

import math
from typing import List, Optional
import torch
import torch.nn as nn


DEFAULT_FLANN_BASIS = ["x", "x^2", "x^3", "sin(pi*x)", "cos(pi*x)"]


class FLANNControl(nn.Module):
    """
    Fixed-basis Functional Link (FLANN-style) residual control module.

    Parameters:
        D: Embedding dimension (e.g. 32).
        dropout: Dropout rate applied to the linear combination before residual addition.
        placement: Architectural placement mode ('external' before self-attention,
                   or 'internal' between multi-head self-attention and FFN).
        basis: List of fixed basis term names.
    """

    def __init__(
        self,
        D: int,
        dropout: float = 0.0,
        placement: str = "external",
        basis: Optional[List[str]] = None,
    ):
        super().__init__()
        if placement not in ("external", "internal"):
            raise ValueError(
                f"FLANNControl placement must be 'external' or 'internal', got '{placement}'"
            )

        self.D = D
        self.dropout_rate = float(dropout)
        self.placement = placement
        self.basis = list(basis) if basis is not None else list(DEFAULT_FLANN_BASIS)
        self.basis_size = len(self.basis)

        # Match AFON's exact parameter count: 5*D^2 + 7*D
        # Linear(E, D) + LayerNorm(D) has (E*D + D) + 2*D = E*D + 3*D parameters.
        # Setting E = 5*D + 4 gives (5*D + 4)*D + 3*D = 5*D^2 + 7*D parameters.
        self.expanded_width = 5 * D + 4

        self.linear = nn.Linear(self.expanded_width, D)
        self.layer_norm = nn.LayerNorm(D, eps=1e-5)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.reset_parameters()

    def reset_parameters(self, seed: Optional[int] = None) -> None:
        """Initializes linear projection weights and biases."""
        if seed is not None:
            torch.manual_seed(seed)
        s = 1.0 / math.sqrt(self.expanded_width)
        nn.init.normal_(self.linear.weight, mean=0.0, std=s)
        nn.init.zeros_(self.linear.bias)
        self.layer_norm.reset_parameters()

    def n_params(self) -> int:
        """Returns total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def expand_basis(self, H: torch.Tensor) -> torch.Tensor:
        """
        Computes fixed, non-learned nonlinear basis expansion on H (..., D).
        Returns tensor of shape (..., 5*D + 4).
        """
        terms = []
        for term_name in self.basis:
            if term_name == "x":
                terms.append(H)
            elif term_name == "x^2":
                terms.append(H * H)
            elif term_name == "x^3":
                terms.append(H * H * H)
            elif term_name == "sin(pi*x)":
                terms.append(torch.sin(math.pi * H))
            elif term_name == "cos(pi*x)":
                terms.append(torch.cos(math.pi * H))
            else:
                raise ValueError(f"Unsupported basis term: {term_name}")

        # Add fixed deterministic padding terms (next harmonic sin(2*pi*x)) to reach
        # expanded_width = 5*D + 4 for exact 5*D^2 + 7*D parameter matching.
        current_dim = sum(t.shape[-1] for t in terms)
        extra_needed = self.expanded_width - current_dim
        if extra_needed > 0:
            idx = torch.arange(extra_needed, device=H.device) % self.D
            extra = torch.sin(2.0 * math.pi * H[..., idx])
            terms.append(extra)
        elif extra_needed < 0:
            concat = torch.cat(terms, dim=-1)
            return concat[..., : self.expanded_width]

        return torch.cat(terms, dim=-1)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: out = LayerNorm(H + Dropout(Linear(Basis(H))))
        """
        phi = self.expand_basis(H)
        proj = self.linear(phi)
        return self.layer_norm(H + self.dropout(proj))
