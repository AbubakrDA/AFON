"""
Baseline Architectures for Tabular Data:
1. Plain Tabular Transformer (Vaswani et al. adapted for tabular tokens).
2. Tabular Transformer with AFON (External Scenario A and Internal Scenario B).
3. Parameter-Matched Residual MLP (parameter count strictly within 1% of AFON's 5D^2 + 7D).
4. Gradient-Boosted Decision Trees (HistGradientBoosting baseline reference).

Strictly tabular-only: no image, vision, audio, or multimodal components.
"""

import math
from typing import Optional, Tuple, Dict, Any, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from code.afon import AFON
from code.flann_control import FLANNControl


class TabularFeatureTokenizer(nn.Module):
    """
    Maps d scalar tabular features to d embedding tokens of dimension D.
    Each feature has a dedicated linear projection (weight and bias).
    """

    def __init__(self, n_features: int, D: int):
        super().__init__()
        self.n_features = n_features
        self.D = D
        # Separate weight and bias per feature: x_i * w_i + b_i
        self.weight = nn.Parameter(torch.empty(n_features, D))
        self.bias = nn.Parameter(torch.empty(n_features, D))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight, std=1.0 / math.sqrt(self.D))
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:
            x: Tensor of shape (B, n_features)
        Output:
            H: Tensor of shape (B, n_features, D)
        """
        # x[:, :, None] has shape (B, n_features, 1)
        # self.weight has shape (n_features, D)
        return x.unsqueeze(-1) * self.weight + self.bias


class TransformerBlock(nn.Module):
    """
    Standard Pre-LN Transformer encoder block for tabular tokens.
    """

    def __init__(
        self,
        D: int,
        num_heads: int = 4,
        ffn_multiplier: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.D = D
        self.ln1 = nn.LayerNorm(D, eps=1e-5)
        self.mha = nn.MultiheadAttention(
            embed_dim=D,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ln2 = nn.LayerNorm(D, eps=1e-5)
        ffn_dim = D * ffn_multiplier
        self.ffn = nn.Sequential(
            nn.Linear(D, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, D),
            nn.Dropout(dropout),
        )

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        # Pre-LN Self-Attention
        H_norm = self.ln1(H)
        att_out, _ = self.mha(H_norm, H_norm, H_norm)
        H = H + att_out

        # Pre-LN FFN
        H = H + self.ffn(self.ln2(H))
        return H


class TabularTransformer(nn.Module):
    """
    Plain Tabular Transformer baseline without AFON modulation.
    """

    def __init__(
        self,
        n_features: int,
        D: int = 32,
        depth: int = 2,
        num_heads: int = 4,
        ffn_multiplier: int = 2,
        dropout: float = 0.1,
        out_dim: int = 1,
    ):
        super().__init__()
        self.tokenizer = TabularFeatureTokenizer(n_features, D)
        self.blocks = nn.ModuleList([
            TransformerBlock(
                D=D,
                num_heads=num_heads,
                ffn_multiplier=ffn_multiplier,
                dropout=dropout,
            )
            for _ in range(depth)
        ])
        self.final_ln = nn.LayerNorm(D, eps=1e-5)
        self.head = nn.Linear(D, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = self.tokenizer(x)  # (B, n_features, D)
        for block in self.blocks:
            H = block(H)
        H = self.final_ln(H)
        # Mean pooling across token representations
        pooled = H.mean(dim=1)
        return self.head(pooled).squeeze(-1)


class TabularTransformerAFON(nn.Module):
    """
    Tabular Transformer integrated with AFON.
    Supports Scenario A (external: before attention) and Scenario B (internal: inside blocks).
    """

    def __init__(
        self,
        n_features: int,
        D: int = 32,
        depth: int = 2,
        num_heads: int = 4,
        ffn_multiplier: int = 2,
        dropout: float = 0.1,
        afon_dropout: float = 0.1,
        placement: str = "external",
        out_dim: int = 1,
    ):
        super().__init__()
        if placement not in ("external", "internal"):
            raise ValueError(f"placement must be 'external' or 'internal', got '{placement}'")

        self.placement = placement
        self.tokenizer = TabularFeatureTokenizer(n_features, D)

        if placement == "external":
            self.external_afon = AFON(D=D, dropout=afon_dropout, placement="external")
            self.blocks = nn.ModuleList([
                TransformerBlock(D=D, num_heads=num_heads, ffn_multiplier=ffn_multiplier, dropout=dropout)
                for _ in range(depth)
            ])
        else:
            # Scenario B: Internal AFON placed between MHA and FFN in each block
            self.external_afon = None
            self.blocks = nn.ModuleList()
            for _ in range(depth):
                self.blocks.append(
                    InternalAFONBlock(
                        D=D,
                        num_heads=num_heads,
                        ffn_multiplier=ffn_multiplier,
                        dropout=dropout,
                        afon_dropout=afon_dropout,
                    )
                )

        self.final_ln = nn.LayerNorm(D, eps=1e-5)
        self.head = nn.Linear(D, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = self.tokenizer(x)
        if self.placement == "external":
            H = self.external_afon(H)
            for block in self.blocks:
                H = block(H)
        else:
            for block in self.blocks:
                H = block(H)

        H = self.final_ln(H)
        pooled = H.mean(dim=1)
        return self.head(pooled).squeeze(-1)


class InternalAFONBlock(nn.Module):
    """
    Transformer block with internal AFON inserted between Self-Attention and FFN.
    H_att = LN(H + MHA(H))
    H_mod = AFON(H_att)
    H_next = LN(H_mod + FFN(H_mod))
    """

    def __init__(
        self,
        D: int,
        num_heads: int = 4,
        ffn_multiplier: int = 2,
        dropout: float = 0.1,
        afon_dropout: float = 0.1,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(D, eps=1e-5)
        self.mha = nn.MultiheadAttention(D, num_heads, dropout=dropout, batch_first=True)
        self.afon = AFON(D=D, dropout=afon_dropout, placement="internal")
        self.ln2 = nn.LayerNorm(D, eps=1e-5)
        ffn_dim = D * ffn_multiplier
        self.ffn = nn.Sequential(
            nn.Linear(D, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, D),
            nn.Dropout(dropout),
        )

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        H_norm = self.ln1(H)
        att_out, _ = self.mha(H_norm, H_norm, H_norm)
        H_att = H + att_out

        H_mod = self.afon(H_att)
        H_next = H_mod + self.ffn(self.ln2(H_mod))
        return H_next


class ParameterMatchedResidualBlock(nn.Module):
    """
    Unmodulated residual MLP block whose parameter count matches AFON (5D^2 + 7D)
    within 1% tolerance.

    Parameters formula:
        Linear(D, M) + Linear(M, D) + LayerNorm(D)
        = (D*M + M) + (M*D + D) + 2D = (2D + 1)*M + 3D
        Solving for M to match P_AFON = 5D^2 + 7D:
        M = round((5D^2 + 4D) / (2D + 1))
        At D=32: M = 81 -> (65)*81 + 96 = 5,361 parameters.
        Error = |5361 - 5344| / 5344 = 17 / 5344 = 0.318% <= 1.0%.
    """

    def __init__(self, D: int, dropout: float = 0.1):
        super().__init__()
        self.D = D
        # Compute exact hidden dimension M to match within 1%
        self.M = int(round((5 * D * D + 4 * D) / (2 * D + 1)))

        self.fc1 = nn.Linear(D, self.M)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(self.M, D)
        self.layer_norm = nn.LayerNorm(D, eps=1e-5)

        self._validate_param_count()

    def _validate_param_count(self):
        target = 5 * self.D * self.D + 7 * self.D
        actual = self.n_params()
        rel_diff = abs(actual - target) / target
        if rel_diff > 0.01:
            raise ValueError(
                f"Residual block has {actual} params, target is {target}. "
                f"Relative diff {rel_diff:.4f} exceeds 1% tolerance."
            )

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        residual = self.fc2(self.dropout(self.act(self.fc1(H))))
        return self.layer_norm(H + residual)


class ParameterMatchedResidualMLP(nn.Module):
    """
    Full parameter-matched residual baseline model for tabular data.
    Uses identical Tokenizer, ParameterMatchedResidualBlock (within 1% of AFON), and Head.
    """

    def __init__(
        self,
        n_features: int,
        D: int = 32,
        depth: int = 2,
        dropout: float = 0.1,
        out_dim: int = 1,
    ):
        super().__init__()
        self.tokenizer = TabularFeatureTokenizer(n_features, D)
        self.blocks = nn.ModuleList([
            ParameterMatchedResidualBlock(D=D, dropout=dropout) for _ in range(depth)
        ])
        self.final_ln = nn.LayerNorm(D, eps=1e-5)
        self.head = nn.Linear(D, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = self.tokenizer(x)
        for block in self.blocks:
            H = block(H)
        H = self.final_ln(H)
        pooled = H.mean(dim=1)
        return self.head(pooled).squeeze(-1)


class GradientBoostedTrees:
    """
    Reference Gradient-Boosted Trees baseline wrapping Scikit-Learn's HistGradientBoosting.
    """

    def __init__(self, task: str = "classification", random_state: int = 42):
        self.task = task
        self.random_state = random_state
        if task == "classification":
            self.model = HistGradientBoostingClassifier(
                random_state=random_state, max_iter=100, early_stopping=True
            )
        else:
            self.model = HistGradientBoostingRegressor(
                random_state=random_state, max_iter=100, early_stopping=True
            )

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.model.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.task == "classification":
            return self.model.predict_proba(X)[:, 1]
        return self.model.predict(X)


class InternalFLANNBlock(nn.Module):
    """
    Transformer block with internal FLANNControl inserted between Self-Attention and FFN.
    H_att = H + MHA(LN(H))
    H_mod = FLANNControl(H_att)
    H_next = H_mod + FFN(LN(H_mod))
    """

    def __init__(
        self,
        D: int,
        num_heads: int = 4,
        ffn_multiplier: int = 2,
        dropout: float = 0.1,
        flann_dropout: float = 0.1,
        basis: Optional[List[str]] = None,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(D, eps=1e-5)
        self.mha = nn.MultiheadAttention(D, num_heads, dropout=dropout, batch_first=True)
        self.flann = FLANNControl(D=D, dropout=flann_dropout, placement="internal", basis=basis)
        self.ln2 = nn.LayerNorm(D, eps=1e-5)
        ffn_dim = D * ffn_multiplier
        self.ffn = nn.Sequential(
            nn.Linear(D, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, D),
            nn.Dropout(dropout),
        )

    def forward(self, H: torch.Tensor) -> torch.Tensor:
        H_norm = self.ln1(H)
        att_out, _ = self.mha(H_norm, H_norm, H_norm)
        H_att = H + att_out

        H_mod = self.flann(H_att)
        H_next = H_mod + self.ffn(self.ln2(H_mod))
        return H_next


class TabularTransformerFLANN(nn.Module):
    """
    Tabular Transformer integrated with FLANNControl (fixed nonlinear basis, no learned gates).
    Supports Scenario A (external: before attention) and Scenario B (internal: inside blocks).
    """

    def __init__(
        self,
        n_features: int,
        D: int = 32,
        depth: int = 2,
        num_heads: int = 4,
        ffn_multiplier: int = 2,
        dropout: float = 0.1,
        flann_dropout: float = 0.1,
        placement: str = "external",
        basis: Optional[List[str]] = None,
        out_dim: int = 1,
    ):
        super().__init__()
        if placement not in ("external", "internal"):
            raise ValueError(f"placement must be 'external' or 'internal', got '{placement}'")

        self.placement = placement
        self.tokenizer = TabularFeatureTokenizer(n_features, D)

        if placement == "external":
            self.external_flann = FLANNControl(
                D=D, dropout=flann_dropout, placement="external", basis=basis
            )
            self.blocks = nn.ModuleList([
                TransformerBlock(D=D, num_heads=num_heads, ffn_multiplier=ffn_multiplier, dropout=dropout)
                for _ in range(depth)
            ])
        else:
            self.external_flann = None
            self.blocks = nn.ModuleList([
                InternalFLANNBlock(
                    D=D,
                    num_heads=num_heads,
                    ffn_multiplier=ffn_multiplier,
                    dropout=dropout,
                    flann_dropout=flann_dropout,
                    basis=basis,
                )
                for _ in range(depth)
            ])

        self.final_ln = nn.LayerNorm(D, eps=1e-5)
        self.head = nn.Linear(D, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H = self.tokenizer(x)
        if self.placement == "external":
            H = self.external_flann(H)
        for block in self.blocks:
            H = block(H)

        H = self.final_ln(H)
        pooled = H.mean(dim=1)
        return self.head(pooled).squeeze(-1)


def flann_control_external(
    n_features: int,
    D: int = 32,
    depth: int = 2,
    num_heads: int = 4,
    ffn_multiplier: int = 2,
    dropout: float = 0.1,
    flann_dropout: float = 0.1,
    basis: Optional[List[str]] = None,
    out_dim: int = 1,
) -> TabularTransformerFLANN:
    """Factory for external FLANN-style control model."""
    return TabularTransformerFLANN(
        n_features=n_features,
        D=D,
        depth=depth,
        num_heads=num_heads,
        ffn_multiplier=ffn_multiplier,
        dropout=dropout,
        flann_dropout=flann_dropout,
        placement="external",
        basis=basis,
        out_dim=out_dim,
    )


def flann_control_internal(
    n_features: int,
    D: int = 32,
    depth: int = 2,
    num_heads: int = 4,
    ffn_multiplier: int = 2,
    dropout: float = 0.1,
    flann_dropout: float = 0.1,
    basis: Optional[List[str]] = None,
    out_dim: int = 1,
) -> TabularTransformerFLANN:
    """Factory for internal FLANN-style control model."""
    return TabularTransformerFLANN(
        n_features=n_features,
        D=D,
        depth=depth,
        num_heads=num_heads,
        ffn_multiplier=ffn_multiplier,
        dropout=dropout,
        flann_dropout=flann_dropout,
        placement="internal",
        basis=basis,
        out_dim=out_dim,
    )
