# AFON: Adaptive Feature Modulation

Research code and documents for a PhD study of AFON, a residual gating module for tabular Transformers, and a derivative-free / operations research framing of its optimisation.

Status: proposal and study design. No experimental results are reported yet.  
Scope: tabular datasets only; other data modalities are out of scope.

---

## Overview

AFON (Adaptive Feature Modulation) applies multiplicative gating and transformation branches to tabular token representations:

$$S(H) = \sigma(HW_S + b_S), \quad W(H) = \sigma(HW_W + b_W), \quad R(H) = \sigma(HW_R + b_R)$$
$$F_T(H) = W_{T2}\,\text{GELU}(HW_{T1} + b_{T1}) + b_{T2}$$
$$M(H) = F_T(H) \odot S(H) \odot W(H) \odot R(H)$$
$$H_{\text{out}} = \text{LayerNorm}\big(H + \text{Dropout}(M(H))\big)$$

**Parameter count**:
$$P_{\text{AFON}} = 3(D^2 + D) + (2D^2 + 2D) + 2D = 5D^2 + 7D$$
At canonical embedding dimension $D = 32$, $P_{\text{AFON}} = 5(1024) + 7(32) = 5{,}344$ parameters.

---

## Project Structure

```
AFON/
├── README.md                      # Scope, status, architecture, and usage guide
├── config.yaml                    # Datasets, seeds, folds, hyperparameters, equivalence margin delta = TO_SET
├── requirements.txt               # Pinned dependencies (numpy, scipy, torch, pandas, scikit-learn, pyyaml, pytest)
├── .gitignore                     # Ignores results/, __pycache__/, .pytest_cache/, virtual environments
├── code/
│   ├── afon_or_demo.py            # NumPy reference forward pass, Adam/AdamW, LP/knapsack examples, Holm correction
│   ├── afon.py                    # PyTorch AFON module (external and internal placement; dropout support)
│   ├── baselines.py               # Plain tabular Transformer, parameter-matched residual MLP (<1% diff), GBDT
│   ├── data.py                    # Tabular loaders, single leak-free preprocessor for numerical & categorical features
│   ├── train.py                   # Nested cross-validation with AdamW, deterministic seeds, runtime & memory tracking
│   ├── search.py                  # Stage 2 derivative-free search (CMA-ES/PSO) over subset z under evaluation budget
│   └── evaluate.py                # Corrected resampled t-test, Wilcoxon, Holm, TOST (refuses to run if delta="TO_SET")
├── tests/
│   ├── test_param_count.py        # Asserts 5D^2 + 7D formula and 1% parameter-matching for control block
│   ├── test_shapes.py             # Asserts shape preservation across representations and models
│   ├── test_residual_identity.py  # Asserts zero modulation strictly outputs LayerNorm(H)
│   └── test_numpy_torch_match.py  # Asserts NumPy and PyTorch implementations produce identical outputs (<=1e-5)
├── docs/                          # Academic paper draft, chapter text, and statistical analysis plan
└── results/                       # Git-ignored experimental results and logs
```

---

## Installation & Setup

Ensure Python 3.10+ is available. Install pinned dependencies:

```powershell
pip install -r requirements.txt
```

---

## How to Run

### 1. Run the Test Suite

Always execute tests using the Python module runner:

```powershell
python -m pytest tests/test_param_count.py tests/test_shapes.py tests/test_residual_identity.py tests/test_numpy_torch_match.py -v
```

### 2. Run Cross-Validation Training

To run a fast smoke test (1 seed, 1 fold, 3 epochs):

```powershell
python code/train.py --smoke-test
```

To run the full nested cross-validation across all datasets, seeds, and folds:

```powershell
python code/train.py
```

Results are saved to `results/cv_results.csv`, tracking:
- `config` (model name: `transformer_baseline`, `transformer_afon_external`, `transformer_afon_internal`, `matched_mlp`, `gbdt`)
- `seed`, `fold`
- `train_loss`, `val_loss`, `test_loss`
- `accuracy`, `roc_auc`, `f1`
- `time_seconds`, `peak_memory_mb`

### 3. Run Stage 2 Derivative-Free Optimization

Freezes the trained backbone and searches over a reduced representation $z \in \mathbb{R}^{16}$ under a fixed evaluation budget ($N_{\text{eval}} \le 5{,}000$):

Smoke search (quick verification):
```powershell
python code/search.py --smoke-test
```

Full search with CMA-ES or PSO:
```powershell
python code/search.py --method CMA-ES
python code/search.py --method PSO
```

### 4. Run Statistical Evaluation & Hypothesis Testing

Pre-condition: In `config.yaml`, the equivalence margin `equivalence_margin.delta` defaults to `"TO_SET"`. As specified by the protocol, `code/evaluate.py` strictly refuses to run while `delta` is `"TO_SET"`.

Once set to a numeric value (e.g. `delta: 0.015`):

```powershell
python code/evaluate.py --results results/cv_results.csv
```

Performs:
- Nadeau & Bengio (2003) corrected resampled t-test
- Wilcoxon signed-rank test
- Holm step-down correction for multiple testing
- Two One-Sided Tests (TOST) for equivalence within $(-\delta, +\delta)$
