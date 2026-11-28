# AFON: Adaptive Feature Modulation

Research code and documents for a PhD study of AFON, a residual gating module for tabular Transformers, and a derivative-free / operations research framing of its optimisation.

Status: proposal and study design. No experimental results are reported yet.
Scope: tabular datasets only; other data modalities are out of scope.

## Contents
- `code/afon_or_demo.py`: NumPy reference for the AFON forward pass, Adam/AdamW step, the LP and knapsack examples, convex vs non-convex gradient descent, and Holm correction. Run with `python code/afon_or_demo.py` (needs numpy and scipy).
- `docs/AFON_PhD_Chapter_v2_with_OR.docx`: thesis chapter, including Section 7A (operations research perspective).
- `docs/AFON_Statistical_Analysis_Plan.docx`: statistical analysis plan (some placeholders still to be set).
- `docs/AFON_Math_and_OR.md`: equations for the module, optimisers, search methods, statistics and the OR framing.
- `docs/AFON_Supervisor_Summary.md`, `docs/AFON_Academic_Paper_Draft.md`: summary for supervisor and paper draft (study protocol).
- `docs/roadmap_v2.md`: eight-week study roadmap.

Videos and narration files are kept out of this repository because of their size.
