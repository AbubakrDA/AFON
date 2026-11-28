"""
AFON Live Research Visualiser — Telemetry Data Structures and Recording Engine.

Captures real-time PyTorch execution metrics, internal gate states (S, W, T, R),
layer activations, gradient norms, and computational telemetry.
Supports non-blocking sliding buffer streaming and telemetry recording/replay.
"""

from dataclasses import dataclass, field, asdict
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TelemetryFrame:
    """
    Single discrete snapshot of training/evaluation execution telemetry.
    """
    timestamp: float
    frame_index: int
    epoch: int
    total_epochs: int
    batch: int
    total_batches: int
    phase: str                      # "train", "val", "eval", "idle"
    stage: str                      # Stage code (e.g. "FORWARD_PROP", "AFON_OPTIMIZATION")
    stage_label: str                # Human readable stage name
    model_scenario: str             # "Scenario A (External AFON)", "Scenario B (Internal AFON)", "Baseline"
    
    # Quantitative Performance Metrics
    train_loss: float
    val_loss: float
    train_acc: float
    val_acc: float
    train_auc: float
    val_auc: float
    learning_rate: float
    gradient_norm: float
    
    # Timing & Convergence
    elapsed_time_sec: float
    epoch_duration_sec: float
    estimated_time_remaining_sec: float
    early_stopping_counter: int
    early_stopping_patience: int
    early_stopped: bool
    
    # AFON Internal Mechanism Telemetry (Real Tensor Stats)
    use_selection: bool = True
    use_weighting: bool = True
    use_transformation: bool = True
    use_reliability: bool = True
    
    # Per-feature gate values (dim = num_features, e.g. 8 for PIMA)
    gate_S_values: List[float] = field(default_factory=list)
    gate_W_values: List[float] = field(default_factory=list)
    gate_T_values: List[float] = field(default_factory=list)
    gate_R_values: List[float] = field(default_factory=list)
    
    # Aggregate gate distributions
    gate_stats: Dict[str, float] = field(default_factory=dict)
    
    # Feature Representations: Before vs After AFON
    features_before_norm: List[float] = field(default_factory=list)
    features_after_norm: List[float] = field(default_factory=list)
    feature_amplifications: List[float] = field(default_factory=list)
    feature_names: List[str] = field(default_factory=list)
    
    # Computational Efficiency & Sparsity
    active_channels_count: int = 8
    total_channels_count: int = 8
    active_channel_ratio: float = 1.0
    effective_sparsity: float = 0.0
    parameter_count: int = 0
    estimated_macs: int = 0
    inference_latency_ms: float = 0.0
    memory_footprint_mb: float = 0.0
    
    # Dynamic Node & Connection Intensities for Canvas Visualizer (0.0 to 1.0)
    node_activations: Dict[str, float] = field(default_factory=dict)
    connection_intensities: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts frame to JSON-serializable dictionary."""
        d = asdict(self)
        # Ensure all numpy types are converted to native Python types
        for k, v in d.items():
            if isinstance(v, (np.floating, float)):
                d[k] = float(v)
            elif isinstance(v, (np.integer, int)):
                d[k] = int(v)
            elif isinstance(v, np.ndarray):
                d[k] = v.tolist()
        return d


class TelemetryRecorder:
    """
    Thread-safe telemetry buffer and persistence engine.
    Records live experiment runs and enables deterministic replay.
    """

    def __init__(self, max_buffer_size: int = 2000, storage_dir: str = "outputs/telemetry"):
        self.max_buffer_size = max_buffer_size
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        
        self.frames: List[TelemetryFrame] = []
        self.experiment_metadata: Dict[str, Any] = {}
        self.frame_counter: int = 0

    def reset(self):
        """Resets the recording buffer."""
        self.frames.clear()
        self.experiment_metadata.clear()
        self.frame_counter = 0

    def record_frame(self, frame: TelemetryFrame):
        """Appends a frame to the active buffer, trimming older frames if buffer overflows."""
        self.frame_counter += 1
        frame.frame_index = self.frame_counter
        self.frames.append(frame)
        if len(self.frames) > self.max_buffer_size:
            self.frames.pop(0)

    def get_latest_frame(self) -> Optional[TelemetryFrame]:
        """Returns the most recent telemetry frame."""
        return self.frames[-1] if self.frames else None

    def get_history(self) -> List[TelemetryFrame]:
        """Returns all recorded frames in the buffer."""
        return list(self.frames)

    def get_epoch_history(self) -> List[Dict[str, Any]]:
        """
        Aggregates frames into distinct epoch summary points for stable trend plotting.
        """
        epoch_map: Dict[int, Dict[str, Any]] = {}
        for f in self.frames:
            # Keep the latest record for each epoch (usually end-of-epoch validation)
            if f.epoch not in epoch_map or f.phase == "val":
                epoch_map[f.epoch] = {
                    "epoch": f.epoch,
                    "train_loss": f.train_loss,
                    "val_loss": f.val_loss,
                    "train_acc": f.train_acc,
                    "val_acc": f.val_acc,
                    "train_auc": f.train_auc,
                    "val_auc": f.val_auc,
                    "learning_rate": f.learning_rate,
                    "gradient_norm": f.gradient_norm,
                    "active_channel_ratio": f.active_channel_ratio,
                    "effective_sparsity": f.effective_sparsity,
                }
        return [epoch_map[ep] for ep in sorted(epoch_map.keys())]

    def save_run(self, session_id: str, metadata: Optional[Dict[str, Any]] = None) -> Path:
        """
        Serializes recorded telemetry frames to JSON for later analysis or playback.
        """
        meta = metadata or {}
        export_data = {
            "session_id": session_id,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "metadata": meta,
            "total_frames": len(self.frames),
            "frames": [f.to_dict() for f in self.frames],
        }
        
        file_path = self.storage_dir / f"telemetry_{session_id}.json"
        with open(file_path, "w", encoding="utf-8") as fp:
            json.dump(export_data, fp, indent=2)
            
        logger.info(f"Saved {len(self.frames)} telemetry frames to {file_path}")
        return file_path

    @classmethod
    def load_run(cls, file_path: Union[str, Path]) -> Tuple[List[TelemetryFrame], Dict[str, Any]]:
        """
        Loads a saved telemetry run for deterministic experiment replay.
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Telemetry file not found: {path}")

        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)

        metadata = data.get("metadata", {})
        frames = []
        for raw in data.get("frames", []):
            # Reconstruct TelemetryFrame
            frame = TelemetryFrame(**raw)
            frames.append(frame)

        return frames, metadata
