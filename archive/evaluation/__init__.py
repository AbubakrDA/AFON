"""
Evaluation Module for AFON-TAB
"""

from .metrics import compute_all_metrics, compute_calibration_error
from .calibration import plot_reliability_diagrams
from .afon_diagnostics import extract_afon_diagnostics, analyze_and_plot_gates
from .robustness import evaluate_model_robustness, corrupt_features
from .ablation import run_ablation_study
from .evaluate import evaluate_all_models

__all__ = [
    "compute_all_metrics",
    "compute_calibration_error",
    "plot_reliability_diagrams",
    "extract_afon_diagnostics",
    "analyze_and_plot_gates",
    "evaluate_model_robustness",
    "corrupt_features",
    "run_ablation_study",
    "evaluate_all_models",
]

