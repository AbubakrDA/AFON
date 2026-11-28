---
title: "AFON: summary for supervisor"
---

**Status:** proposal and study design. No experimental results are reported yet.  
**Scope:** tabular datasets only; other data modalities are out of scope.

# What AFON is

AFON (Adaptive Feature Modulation) is a module that sits inside a Transformer for tabular data. It takes the token representations of the input features and rescales them using learned gates before they are passed on. The module has three sigmoid gates (S, W, R), and a transformation branch. Their output is added back to the input through a residual connection, then normalised.

The design question is whether this learned modulation improves generalisation over a standard tabular Transformer, and whether any gain survives fair controls.

# What the proposal asks

1. **Architecture.** Does AFON improve outer-fold performance? Does placing it before attention (external) or inside the Transformer block (internal) change the result? Does it beat a parameter-matched residual MLP, and do the individual gates each contribute?
2. **Optimisation.** After gradient training with AdamW, can a derivative-free search (CMA-ES or PSO) over a small subset of AFON parameters improve validation performance under the same evaluation budget? The budget is fixed at about λG = 5,000 evaluations for every method.

# How it will be tested

- Five hypotheses (H1 to H5), each with a falsifiable test. For example, H3 says AFON must beat a parameter-matched control, not just a weaker baseline.
- Nested cross-validation, so tuning never sees the outer test fold.
- Statistics: a corrected resampled t-test (Nadeau and Bengio, 2003) across datasets, a Wilcoxon test for paired comparisons, Holm correction across the confirmatory family, and equivalence testing (TOST) where the claim is "no worse than".
- Complexity: AFON has 5,344 parameters at embedding width 32. Efficiency claims need measured latency and memory, not gate counts.

# What is settled and what is not

- **Settled:** the formulation, the parameter count, the validation protocol, the budget rule, and the statistical plan.
- **Open:** whether AFON improves results, which datasets to use, and whether CMA-ES or PSO beats the gradient baseline.
- **Not claimed:** that the gates are sparse feature selectors, that R is a measured reliability score, or that AFON is more efficient.

# Operations research component

The chapter now has a short section (7A) and a video on the OR framing: decision variables, constraints and objective. It explains where OR applies (budgeted black-box search, two-stage design, multiple-comparison control) and what it does not: linear and integer programming are background, not part of the current protocol.

# Decisions I need from you

1. **Canonical name.** The chapter uses "Adaptive Feature Modulation (AFON)". Confirm this before submission.
2. **Datasets.** Which tabular datasets, and how many, for the confirmatory comparison?
3. **Equivalence margin (δ)** for any "no worse than" claim, and the number of seeds.
4. **Budget.** Is λG = 5,000 the right fixed budget for the derivative-free comparison?
5. **Scope.** Keep the derivative-free study in this thesis, or move it to a follow-up paper?

# Deliverables so far

- Proposal chapter with tracked revisions, plus a clean version with Section 7A and seven new references.
- Statistical analysis plan (placeholders to set).
- Five explainer videos, plus a sixth on the OR framing, with a narration script.
