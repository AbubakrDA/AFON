# AFON Pilot Control Summary: FLANN-Style Fixed Basis vs. AFON on German Credit

**Project:** AFON (Adaptive Feature Modulation for Tabular Transformers)  
**Scope:** Tabular datasets only; other data modalities are out of scope.  
**Dataset:** German Credit (`credit-g`, OpenML ID: 31; 1,000 instances, 20 features, target `class`)  
**Protocol:** 5-fold Stratified Outer CV $\times$ 3 Seeds (`42, 123, 456`) = 15 runs per model (90 total runs)  
**Raw Results:** `results/pilot_flann.csv` (90 rows, 0 missing values)

---

## 1. Control Module Design (`FLANNControl`)

To isolate whether AFON's learned multiplicative sigmoid gating ($S \odot W \odot R$) contributes beyond fixed nonlinear feature expansion at the same parameter budget, `FLANNControl` replaces AFON's three learned sigmoid gates and two-layer GELU branch with:

1. **Fixed Nonlinear Basis Expansion (non-trainable):**  
   $$\Phi(H) = [H,\; H^2,\; H^3,\; \sin(\pi H),\; \cos(\pi H)] \in \mathbb{R}^{B \times T \times 5D}$$
2. **Single Linear Projection:** $W \Phi(H) + b$, with `expanded_width` $= 5D + 4$ ($164$ at $D = 32$, padded deterministically with $4$ fixed sinusoidal basis channels from $\sin(2\pi H)$), yielding $5D^2 + 7D = 5{,}344$ module parameters at $D = 32$ — an **exact 0.00% parameter match** to `AFON(D=32)`.
3. **Dropout + Residual LayerNorm:** $\text{LayerNorm}(H + \text{Dropout}(W \Phi(H) + b))$, matching AFON's residual normalization interface without any `sigmoid` or gating parameters.

---

## 2. Aggregated Results on German Credit (15 Runs per Model)

| Model | Placement | Module Params | Total Model Params | ROC-AUC (Mean ± SD) | Accuracy (Mean ± SD) | F1-Score (Mean ± SD) | Wall-Clock Time (s) | Peak Memory (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`flann_control_external`** | External | 5,344 | 23,809 | **0.7652 ± 0.0274** | **0.7397 ± 0.0233** | **0.8243 ± 0.0167** | 8.60 ± 1.68 | 0.20 ± 0.00 |
| **`flann_control_internal`** | Internal | 5,344 | 29,153 | **0.7507 ± 0.0277** | 0.7333 ± 0.0217 | 0.8183 ± 0.0189 | 9.49 ± 1.69 | 0.21 ± 0.00 |
| **`matched_mlp`** | None | 5,361 | 12,099 | 0.7386 ± 0.0399 | 0.7230 ± 0.0307 | 0.8193 ± 0.0200 | 8.28 ± 2.51 | 0.18 ± 0.01 |
| **`transformer_afon_external`** | External | 5,344 | 23,809 | 0.7337 ± 0.0533 | 0.7253 ± 0.0276 | 0.8191 ± 0.0177 | 13.14 ± 4.78 | 0.21 ± 0.01 |
| **`transformer_afon_internal`** | Internal | 5,344 | 29,153 | 0.7324 ± 0.0396 | 0.7233 ± 0.0324 | 0.8105 ± 0.0248 | 12.36 ± 3.40 | 0.22 ± 0.00 |
| **`transformer_baseline`** | None | 0 | 18,465 | 0.7266 ± 0.0485 | 0.7080 ± 0.0317 | 0.8044 ± 0.0243 | 7.91 ± 2.94 | 0.19 ± 0.01 |

---

## 3. Fold-Level Comparison on German Credit (15 Folds)

- **Best ROC-AUC per fold:** `flann_control_external` (6/15), `matched_mlp` (5/15), `flann_control_internal` (2/15), `transformer_afon_external` (1/15), `transformer_afon_internal` (1/15), `transformer_baseline` (0/15).
- **Pairwise ROC-AUC wins for `flann_control_external`:**
  - vs. `transformer_baseline`: **12 / 15** folds (mean $\Delta\text{AUC} = +0.0386$)
  - vs. `transformer_afon_external`: **12 / 15** folds (mean $\Delta\text{AUC} = +0.0315$)
  - vs. `transformer_afon_internal`: **13 / 15** folds (mean $\Delta\text{AUC} = +0.0328$)
  - vs. `matched_mlp`: **10 / 15** folds (mean $\Delta\text{AUC} = +0.0266$)
- **Pairwise ROC-AUC wins for `flann_control_internal`:**
  - vs. `transformer_baseline`: **12 / 15** folds (mean $\Delta\text{AUC} = +0.0242$)
  - vs. `transformer_afon_external`: **9 / 15** folds (mean $\Delta\text{AUC} = +0.0170$)
  - vs. `transformer_afon_internal`: **13 / 15** folds (mean $\Delta\text{AUC} = +0.0183$)
  - vs. `matched_mlp`: **9 / 15** folds (mean $\Delta\text{AUC} = +0.0122$)

---

## 4. Factual Summary

On German Credit (15 runs per model), both fixed-basis `FLANNControl` models (`0.7652 ± 0.0274` external, `0.7507 ± 0.0277` internal) achieved higher mean ROC-AUC, lower variance across folds, and faster wall-clock training times (`8.60s` and `9.49s` vs. `13.14s` and `12.36s`) than their exact parameter-matched `AFON` counterparts (`0.7337 ± 0.0533` external, `0.7324 ± 0.0396` internal), as well as `transformer_baseline` (`0.7266 ± 0.0485`) and `matched_mlp` (`0.7386 ± 0.0399`). Within-dataset only: on German Credit, fixed polynomial/trigonometric basis expansion with a single linear projection outperformed AFON's learned multiplicative sigmoid gating at identical parameter count (`23,809` external, `29,153` internal). No claims are made beyond German Credit, and `code/evaluate.py` was not run (`equivalence_margin.delta` remains `"TO_SET"`).
