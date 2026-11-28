# AFON: Adaptive Feature Modulation for Tabular Transformers

Research code and documentation for the study of AFON, a residual gating module for tabular Transformers, and an optional derivative-free / operations research framing of its optimization.

**Status**: Proposal and pilot study. No experimental results are reported yet.  
**Scope**: Tabular data only; other data modalities are out of scope. The primary study focuses on architecture comparison first; derivative-free search is optional and disabled by default (operations research framing serves as background only); the equivalence margin delta is pre-registered and not yet set (strictly set to `"TO_SET"`).

---

## Architecture Overview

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
├── README.md                      # Study scope, status, architecture, and pilot execution guide
├── config.yaml                    # Datasets, 3 pilot seeds, folds, hyperparameters, delta = TO_SET, decision rules
├── requirements.txt               # Pinned dependencies (numpy, scipy, torch, pandas, scikit-learn, pyyaml, pytest)
├── .gitignore                     # Ignores data/, results/, __pycache__/, *.pyc, .venv/
├── code/
│   ├── afon_or_demo.py            # NumPy reference implementation for forward pass and OR examples
│   ├── afon.py                    # PyTorch AFON module (external and internal placements; dropout argument)
│   ├── baselines.py               # Plain tabular Transformer, parameter-matched residual MLP (<1% diff), GBDT
│   ├── data.py                    # Tabular loaders, single leak-free preprocessor for numerical and categorical features
│   ├── download_data.py           # Ingestion script for the four benchmark tabular datasets
│   ├── train.py                   # Nested cross-validation with AdamW, deterministic seeds, runtime and memory tracking
│   ├── search.py                  # Optional Stage 2 derivative-free search (CMA-ES/PSO, disabled by default)
│   └── evaluate.py                # Corrected resampled t-test, Wilcoxon, Holm, TOST (refuses to run while delta="TO_SET")
├── tests/
│   ├── test_param_count.py        # Asserts 5D^2 + 7D formula and 1% parameter-matching for control block
│   ├── test_shapes.py             # Asserts shape preservation across representations and models
│   ├── test_residual_identity.py  # Asserts zero modulation strictly outputs LayerNorm(H)
│   └── test_numpy_torch_match.py  # Asserts NumPy and PyTorch implementations produce identical outputs (<=1e-5)
├── docs/                          # Academic paper draft, thesis chapter text, and statistical analysis plan
└── archive/                       # Archived legacy components prior to tabular architecture scope lock
```

---

## Data

The benchmark evaluates four standard tabular datasets:
1. **German Credit** (`credit-g` on OpenML): 1,000 samples, 20 features, binary classification.
2. **Adult** (`adult` on OpenML): 48,842 samples, 14 features, binary classification.
3. **Bank Marketing** (`bank-marketing` on OpenML): 45,211 samples, 16 features, binary classification.
4. **California Housing** (`california_housing`): 20,640 samples, 8 features, continuous regression.

To download all datasets into the git-ignored `data/` directory:

```powershell
python code/download_data.py
```

For quick local testing without network calls, an offline fallback is provided:

```powershell
python code/download_data.py --offline
```

---

## How to Run the Pilot

### 1. Installation

Ensure Python 3.10+ is available:

```powershell
pip install -r requirements.txt
```

### 2. Run the Verification Test Suite

Always execute tests using the Python module runner:

```powershell
python -m pytest tests/ -v
```

### 3. Run Pilot Cross-Validation Training

The pilot runs on the first dataset (German Credit) across 3 seeds (`42, 123, 456`) and 5 outer folds with AdamW:

```powershell
python code/train.py
```

To run an ultra-fast smoke check (1 fold, 3 epochs):

```powershell
python code/train.py --smoke-test
```

Outputs are recorded in `results/cv_results.csv`.

### 4. Optional Stage 2 Search

Derivative-free search (CMA-ES or PSO) is optional, disabled by default in `config.yaml`, and not part of the main architecture comparison. To run with explicit enablement:

```powershell
python code/search.py --enabled --method CMA-ES
```

### 5. Statistical Hypothesis Testing & Equivalence

Pre-condition: In `config.yaml`, `equivalence_margin.delta` defaults to `"TO_SET"`. `code/evaluate.py` strictly refuses to run while delta is `"TO_SET"`.

Once the supervisor or researcher pre-registers a numeric delta (e.g., `0.015`):

```powershell
python code/evaluate.py --results results/cv_results.csv
```
