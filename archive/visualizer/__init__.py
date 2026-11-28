"""
AFON Live Research Visualiser Package.
"""

from .experiment_telemetry import TelemetryFrame, TelemetryRecorder
from .computational_efficiency import (
    count_model_parameters,
    estimate_transformer_macs,
    measure_inference_latency,
    estimate_memory_mb,
    analyze_feature_sparsity,
    SCIENTIFIC_EFFICIENCY_DISCLAIMER,
)
from .live_engine import LiveResearchEngine
from .canvas_renderer import generate_canvas_html
from .panels import (
    render_execution_panel,
    render_live_learning_panel,
    render_feature_processing_panel,
    render_computational_efficiency_panel,
    render_scenario_comparison_panel,
)
from .vision_engine import (
    VisionTelemetryFrame,
    LiveVisionResearchEngine,
    compute_gradcam,
    denormalize_cifar10,
    estimate_cnn_macs,
)
from .vision_canvas_renderer import generate_vision_canvas_html
from .vision_panels import (
    render_vision_sample_and_gradcam,
    render_convolution_feature_maps,
    render_before_after_afon_maps,
    render_channel_gating_panel,
    render_confusion_matrix_panel,
    render_corruption_robustness_panel,
    render_vision_computational_efficiency,
)

__all__ = [
    "TelemetryFrame",
    "TelemetryRecorder",
    "count_model_parameters",
    "estimate_transformer_macs",
    "measure_inference_latency",
    "estimate_memory_mb",
    "analyze_feature_sparsity",
    "SCIENTIFIC_EFFICIENCY_DISCLAIMER",
    "LiveResearchEngine",
    "generate_canvas_html",
    "render_execution_panel",
    "render_live_learning_panel",
    "render_feature_processing_panel",
    "render_computational_efficiency_panel",
    "render_scenario_comparison_panel",
    "VisionTelemetryFrame",
    "LiveVisionResearchEngine",
    "compute_gradcam",
    "denormalize_cifar10",
    "estimate_cnn_macs",
    "generate_vision_canvas_html",
    "render_vision_sample_and_gradcam",
    "render_convolution_feature_maps",
    "render_before_after_afon_maps",
    "render_channel_gating_panel",
    "render_confusion_matrix_panel",
    "render_corruption_robustness_panel",
    "render_vision_computational_efficiency",
]

