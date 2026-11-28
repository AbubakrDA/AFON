# AFON Pilot Experiment Summary: German Credit

**Project:** AFON (Adaptive Feature Modulation for Tabular Transformers)  
**Scope:** Tabular datasets only; other data modalities are out of scope.  
**Execution Date:** 2026-11-28  
**Run Log:** `results/pilot_run.txt` (Commit `b82b83f061fc0c880df5ca43a4cd1cbfbebb4516`)  
**Raw Results:** `results/pilot.csv` (60 complete runs, 0 missing values)  
**Environment Record:** `results/versions.txt` (Python 3.12.8, PyTorch 2.15.0+cpu, scikit-learn 1.5.2)

---

## 1. Experimental Protocol and Configuration

- **Dataset:** German Credit (`credit-g`, OpenML ID: 31)
  - Instances: 1,000 (700 good, 300 bad)
  - Features: 20 (7 numerical, 13 categorical)
  - Target: Binary `class`
- **Cross-Validation Scheme:**
  - 5-fold Stratified Outer Cross-Validation
  - 3 Independent Random Seeds: `[42, 123, 456]`
  - 20% Stratified Inner Validation Split for early stopping (patience: 10 epochs, max: 50 epochs)
  - Batch size: 32, Optimizer: AdamW (lr: 0.001, weight decay: 0.0001)
  - Leak-free preprocessing: fitted strictly on training folds
- **Model Architectures ($D = 32$):**
  1. **Plain Tabular Transformer (`transformer_baseline`):** 2 transformer encoder layers, 4 attention heads, embedding dimension 32, FFN multiplier 2.
  2. **External AFON (`transformer_afon_external`):** Scenario A; input-level feature modulation prior to transformer blocks ($P_{\text{AFON}} = 5D^2 + 7D = 5{,}344$ parameters).
  3. **Internal AFON (`transformer_afon_internal`):** Scenario B; latent-level modulation downstream of encoder blocks ($P_{\text{AFON}} = 5{,}344$ parameters).
  4. **Parameter-Matched Residual MLP (`matched_mlp`):** Parameter-matched control ($5{,}361$ parameters, $0.32\%$ difference from AFON).
- **Search Module:** Derivative-free search (CMA-ES/PSO) was disabled (`search.enabled: false`).
- **Equivalence Margin:** $\delta$ was strictly preserved at `"TO_SET"` in `config.yaml`.

---

## 2. Aggregated Pilot Results (15 Runs per Architecture)

Metrics report mean $\pm$ standard deviation across all 15 outer folds (3 seeds $\times$ 5 folds).

| Model Architecture | Placement | Parameters | ROC-AUC (Mean ± SD) | Accuracy (Mean ± SD) | F1-Score (Mean ± SD) | Wall-Clock Time (s) | Peak Memory (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Plain Transformer (Baseline)** | None | Baseline | 0.7266 ± 0.0485 | 0.7080 ± 0.0317 | 0.8044 ± 0.0243 | 9.59 ± 3.27 | 4.45 ± 16.82* |
| **External AFON (Scenario A)** | External | +5,344 | 0.7352 ± 0.0539 | 0.7260 ± 0.0276 | 0.8195 ± 0.0178 | 15.74 ± 4.56 | 0.13 ± 0.01 |
| **Internal AFON (Scenario B)** | Internal | +5,344 | 0.7325 ± 0.0395 | 0.7233 ± 0.0324 | 0.8102 ± 0.0251 | 15.20 ± 3.66 | 0.14 ± 0.01 |
| **Parameter-Matched Residual MLP** | None | +5,361 | 0.7394 ± 0.0407 | 0.7237 ± 0.0303 | 0.8193 ± 0.0201 | 10.51 ± 2.48 | 0.08 ± 0.01 |

*\*Note: Baseline peak memory reflects the initial PyTorch context allocation on the very first fold (65.24 MB); subsequent runs stabilized at ~0.11 MB.*

---

## 3. Seed-Level Breakdown (ROC-AUC Mean ± SD across 5 Folds)

| Architecture | Seed 42 | Seed 123 | Seed 456 |
| :--- | :---: | :---: | :---: |
| **Plain Transformer** | 0.7274 ± 0.0612 | 0.7198 ± 0.0452 | 0.7326 ± 0.0483 |
| **External AFON** | 0.7240 ± 0.0592 | 0.7518 ± 0.0194 | 0.7297 ± 0.0757 |
| **Internal AFON** | 0.7352 ± 0.0491 | 0.7400 ± 0.0194 | 0.7224 ± 0.0496 |
| **Matched Residual MLP** | 0.7479 ± 0.0230 | 0.7558 ± 0.0204 | 0.7145 ± 0.0604 |

---

## 4. Evaluation Gate and Pre-Registration Status

`code/evaluate.py` was executed to verify the statistical evaluation gate:
- **Exit Code:** `1`
- **Diagnostic Message:**
  ```
  CRITICAL PRE-CONDITION ERROR: Equivalence margin delta is 'TO_SET'.
  As specified in the AFON protocol, evaluate.py strictly refuses to run
  until the supervisor or researcher defines an explicit numeric equivalence
  margin (e.g., delta: 0.015) in config.yaml.
  ```
- **Status:** In accordance with the study protocol, confirmatory hypothesis tests (Nadeau & Bengio corrected resampled t-test, Wilcoxon signed-rank, Holm step-down, and TOST equivalence testing) remain gated until the researcher/supervisor pre-registers the numeric equivalence margin $\delta$.

---

## 5. Artifact Verification and Reproducibility

- `results/pilot.csv`: Verified exactly 60 records (4 models $\times$ 3 seeds $\times$ 5 folds). All metrics (train loss, validation metric, test loss, ROC-AUC, accuracy, F1, wall-clock time, peak memory) are fully populated without NaNs.
- Local Isolation: `data/`, `results/`, and `.venv/` are explicitly listed in `.gitignore` and remain untracked in git.
