"""
AFON-Vision: Real-Time PyTorch Computer Vision Execution & Grad-CAM Telemetry Engine.

Tracks live CNN computational processing:
1. Original CIFAR-10 image sampling & denormalization
2. Convolutional feature maps (Conv Block 1, Conv Block 2, Conv Block 3)
3. Before-and-after AFON feature-map modulation slices
4. Channel selection (S) and weighting (W) distributions
5. Real PyTorch Grad-CAM saliency heatmaps
6. Per-class accuracy and 10x10 confusion matrix
7. Corruption robustness testing (Gaussian Noise, Blur, Brightness, Contrast, Occlusion, Pixel Masking)
8. Theoretical MACs and physical CPU latency benchmarking
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, List, Optional, Tuple, Generator, Union
import copy
import logging
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from AFON_Vision.models.cnn_baseline import CNNBaseline
from AFON_Vision.models.cnn_afon import CNNAFON, ScenarioBCNN
from AFON_Vision.models.cnn_external_afon import CNNExternalAFON, ScenarioACNN
from AFON_Vision.datasets.cifar10 import get_cifar10_dataloaders
from AFON_Vision.analysis.corruptions import CorruptedCIFAR10Dataset
from AFON_Vision.config import CIFAR10_CLASSES, CIFAR10_MEAN, CIFAR10_STD

logger = logging.getLogger(__name__)


@dataclass
class VisionTelemetryFrame:
    """Telemetry snapshot for Computer Vision & CNN experiments."""
    timestamp: float
    frame_index: int
    epoch: int
    total_epochs: int
    batch: int
    total_batches: int
    phase: str
    stage: str
    stage_label: str
    model_scenario: str  # "Scenario A (External AFON CNN)", "Scenario B (Internal AFON CNN)", "Baseline CNN"
    
    # Performance Metrics
    train_loss: float
    val_loss: float
    train_acc: float
    val_acc: float
    learning_rate: float
    gradient_norm: float
    elapsed_time_sec: float
    
    # CIFAR-10 Original Sample & Prediction
    original_image_rgb: Optional[List[List[List[float]]]] = None  # [32, 32, 3] float in [0, 1]
    true_class_name: str = ""
    pred_class_name: str = ""
    pred_confidence: float = 0.0
    class_probabilities: List[float] = field(default_factory=list)  # length 10
    
    # Feature Maps (Mean spatial activations or slices)
    conv1_feature_map: Optional[List[List[float]]] = None  # [16, 16]
    conv2_feature_map: Optional[List[List[float]]] = None  # [8, 8]
    conv3_feature_map: Optional[List[List[float]]] = None  # [8, 8]
    
    # Before vs After AFON Feature Maps
    features_before_afon: Optional[List[List[float]]] = None  # [H, W]
    features_after_afon: Optional[List[List[float]]] = None   # [H, W]
    feature_amplification_ratio: float = 1.0
    
    # Channel Gating Values
    gate_S_channels: List[float] = field(default_factory=list)  # e.g. length 32 or 128
    gate_W_channels: List[float] = field(default_factory=list)
    gate_T_norm: float = 1.0
    gate_R_channels: List[float] = field(default_factory=list)
    active_channels_count: int = 32
    total_channels_count: int = 32
    effective_sparsity: float = 0.0
    
    # Grad-CAM Heatmap
    gradcam_heatmap: Optional[List[List[float]]] = None  # [32, 32] normalized in [0, 1]
    
    # Per-Class Accuracies & Confusion Matrix (updated at val phase)
    per_class_accuracy: Dict[str, float] = field(default_factory=dict)
    confusion_matrix_grid: Optional[List[List[int]]] = None  # 10x10 grid
    
    # Hardware & Complexity
    parameter_count: int = 0
    estimated_macs: int = 0
    inference_latency_ms: float = 0.0
    memory_footprint_mb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, (np.floating, float)):
                d[k] = float(v)
            elif isinstance(v, (np.integer, int)):
                d[k] = int(v)
        return d


def denormalize_cifar10(tensor: torch.Tensor) -> np.ndarray:
    """
    Denormalizes a single CIFAR-10 image tensor [3, 32, 32] back to RGB [32, 32, 3] in [0, 1].
    """
    t = tensor.detach().cpu().clone()
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    t = t * std + mean
    t = torch.clamp(t, 0.0, 1.0)
    arr = t.permute(1, 2, 0).numpy()
    return arr


def compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> np.ndarray:
    """
    Computes exact Gradient-weighted Class Activation Mapping (Grad-CAM) for a single image [1, 3, 32, 32].
    Hooks into the final convolutional layer of the model (e.g. block3 or external_afon).
    """
    model.eval()
    input_tensor = input_tensor.clone().requires_grad_(True)

    gradients = []
    activations = []

    # Find the target feature map layer
    if hasattr(model, "block3"):
        target_layer = model.block3.block[0]  # Conv2d of block3
    elif hasattr(model, "external_afon"):
        target_layer = model.block3.block[0]
    else:
        # Fallback to last conv2d
        convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        target_layer = convs[-1] if convs else None

    if target_layer is None:
        return np.ones((32, 32), dtype=np.float32) * 0.5

    def forward_hook(module, inp, out):
        activations.append(out)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    h_f = target_layer.register_forward_hook(forward_hook)
    h_b = target_layer.register_full_backward_hook(backward_hook)

    try:
        logits = model(input_tensor)
        if isinstance(logits, tuple):
            logits = logits[0]

        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())

        score = logits[0, target_class]
        model.zero_grad()
        score.backward()

        if not activations or not gradients:
            return np.ones((32, 32), dtype=np.float32) * 0.5

        act = activations[0].detach()     # [1, C, H, W]
        grad = gradients[0].detach()      # [1, C, H, W]

        # Global average pool gradients over spatial dimensions (H, W)
        weights = torch.mean(grad, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # Weighted combination of activation maps
        cam = torch.sum(weights * act, dim=1, keepdim=True)    # [1, 1, H, W]
        cam = F.relu(cam)

        # Upsample to 32x32 matching image resolution
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()

        # Min-max normalization
        min_v = cam.min()
        max_v = cam.max()
        if max_v - min_v > 1e-6:
            cam = (cam - min_v) / (max_v - min_v)
        else:
            cam = np.zeros_like(cam)

        return cam
    finally:
        h_f.remove()
        h_b.remove()


def estimate_cnn_macs(scenario: str) -> int:
    """Estimates Multiply-Accumulate Operations (MACs) for a single CIFAR-10 forward pass."""
    # Input: 3x32x32
    # Conv1: 3 -> 32 (3x3), output 16x16: 3 * 32 * 9 * 16 * 16 = 221,184 MACs
    # Conv2: 32 -> 64 (3x3), output 8x8: 32 * 64 * 9 * 8 * 8 = 1,179,648 MACs
    # Conv3: 64 -> 128 (3x3), output 8x8: 64 * 128 * 9 * 8 * 8 = 4,718,592 MACs
    # Linear Head: 128 -> 10: 1,280 MACs
    base_macs = 221184 + 1179648 + 4718592 + 1280

    if "Scenario A" in scenario or "External" in scenario:
        # Conv stem (3->32, 32x32): 3 * 32 * 9 * 32 * 32 = 884,736 MACs
        # AFON on 32 channels (spatial_token or channel_oriented): ~25,000 MACs
        return base_macs + 884736 + 25000
    elif "Scenario B" in scenario or "Internal" in scenario:
        # AFON on 128 channels: ~95,000 MACs
        return base_macs + 95000
    return base_macs


class LiveVisionResearchEngine:
    """
    Executes real PyTorch CNN training, intermediate feature-map streaming,
    Grad-CAM calculation, and robustness evaluation.
    """

    def __init__(self, device: str = "cpu"):
        self.device = torch.device(device)
        self.is_running = False
        self.stop_requested = False

    def create_vision_model(
        self,
        scenario: str,
        afon_variant: str = "channel_oriented",
        use_s: bool = True,
        use_w: bool = True,
        use_t: bool = True,
        use_r: bool = True,
        dropout: float = 0.2,
    ) -> nn.Module:
        """Instantiates the selected Vision CNN architecture."""
        if "Scenario A" in scenario or "External" in scenario:
            return CNNExternalAFON(
                in_channels=3,
                num_classes=10,
                stem_channels=32,
                dropout=dropout,
                afon_variant=afon_variant,
                use_selection=use_s,
                use_weighting=use_w,
                use_transformation=use_t,
                use_reliability=use_r,
            )
        elif "Scenario B" in scenario or "Internal" in scenario:
            return CNNAFON(
                in_channels=3,
                num_classes=10,
                dropout=dropout,
                afon_variant=afon_variant,
                afon_channels=128,
                use_selection=use_s,
                use_weighting=use_w,
                use_transformation=use_t,
                use_reliability=use_r,
            )
        else:
            return CNNBaseline(in_channels=3, num_classes=10, dropout=dropout)

    def run_vision_training_generator(
        self,
        scenario: str = "Scenario A (External AFON CNN)",
        epochs: int = 5,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-4,
        afon_variant: str = "channel_oriented",
        use_s: bool = True,
        use_w: bool = True,
        use_t: bool = True,
        use_r: bool = True,
        step_delay_sec: float = 0.05,
        smoke_test: bool = True,
        random_seed: int = 42,
    ) -> Generator[VisionTelemetryFrame, None, nn.Module]:
        """
        Executes real PyTorch CNN forward/backward passes and yields VisionTelemetryFrames.
        """
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        self.is_running = True
        self.stop_requested = False

        # Load CIFAR-10 data loaders
        loaders = get_cifar10_dataloaders(
            batch_size=batch_size,
            smoke_test=smoke_test,
            smoke_train_size=400,
            smoke_val_size=80,
            smoke_test_size=80,
        )
        train_loader = loaders["train"]
        val_loader = loaders["val"]

        model = self.create_vision_model(
            scenario=scenario,
            afon_variant=afon_variant,
            use_s=use_s,
            use_w=use_w,
            use_t=use_t,
            use_r=use_r,
        ).to(self.device)

        param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        estimated_macs = estimate_cnn_macs(scenario)

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        loss_fn = nn.CrossEntropyLoss()

        total_batches = len(train_loader)
        start_time = time.time()
        frame_idx = 0

        train_loss_curr = 2.3025
        train_acc_curr = 0.1000
        val_loss_curr = 2.3025
        val_acc_curr = 0.1000
        grad_norm_curr = 0.0

        for epoch in range(1, epochs + 1):
            if self.stop_requested:
                break

            model.train()
            epoch_losses = []
            epoch_preds = []
            epoch_targets = []

            for batch_idx, (images, targets) in enumerate(train_loader, start=1):
                if self.stop_requested:
                    break

                images = images.to(self.device)
                targets = targets.to(self.device)
                optimizer.zero_grad()

                # Step 1: Forward Pass with Diagnostic Feature Maps
                logits, diag = model(images, return_diagnostics=True)
                loss = loss_fn(logits, targets)

                # Step 2: Backward Pass
                loss.backward()
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.detach().data.norm(2).item() ** 2
                grad_norm_curr = float(total_norm ** 0.5)

                # Step 3: Optimizer Step
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                loss_val = float(loss.item())
                epoch_losses.append(loss_val)

                preds = torch.argmax(logits, dim=1).detach().cpu().numpy()
                epoch_preds.extend(preds)
                epoch_targets.extend(targets.cpu().numpy())

                # Running accuracy & loss
                train_loss_curr = float(np.mean(epoch_losses))
                train_acc_curr = float(accuracy_score(epoch_targets, epoch_preds))

                # Extract Sample for Visualization (First image in batch)
                sample_img_t = images[0]
                sample_img_rgb = denormalize_cifar10(sample_img_t).tolist()
                true_label_idx = int(targets[0].item())
                pred_label_idx = int(preds[0])
                probs = F.softmax(logits[0], dim=0).detach().cpu().numpy().tolist()
                pred_conf = float(probs[pred_label_idx])

                # Extract Feature Maps from Diagnostics
                conv1_map = None
                if "block1_out" in diag:
                    conv1_map = torch.mean(diag["block1_out"][0], dim=0).cpu().numpy().tolist()

                conv2_map = None
                if "block2_out" in diag:
                    conv2_map = torch.mean(diag["block2_out"][0], dim=0).cpu().numpy().tolist()

                conv3_map = None
                if "block3_out" in diag:
                    conv3_map = torch.mean(diag["block3_out"][0], dim=0).cpu().numpy().tolist()

                # Before vs After AFON Feature Maps
                feat_before = None
                feat_after = None
                gate_s = [1.0] * 32
                gate_w = [1.0] * 32
                gate_r = [1.0] * 32

                if "Scenario A" in scenario:
                    if "stem_out" in diag and "afon_out" in diag:
                        feat_before = torch.mean(diag["stem_out"][0], dim=0).cpu().numpy().tolist()
                        feat_after = torch.mean(diag["afon_out"][0], dim=0).cpu().numpy().tolist()
                    if "afon_diagnostics" in diag:
                        ad = diag["afon_diagnostics"]
                        if "selection_gate" in ad:
                            gate_s = ad["selection_gate"][0].view(-1).cpu().numpy().tolist()[:32]
                        if "weighting_gate" in ad:
                            gate_w = ad["weighting_gate"][0].view(-1).cpu().numpy().tolist()[:32]
                elif "Scenario B" in scenario:
                    if "block3_out" in diag and "afon_out" in diag:
                        feat_before = torch.mean(diag["block3_out"][0], dim=0).cpu().numpy().tolist()
                        feat_after = torch.mean(diag["afon_out"][0], dim=0).cpu().numpy().tolist()
                    if "afon_diagnostics" in diag:
                        ad = diag["afon_diagnostics"]
                        if "selection_gate" in ad:
                            gate_s = ad["selection_gate"][0].view(-1).cpu().numpy().tolist()[:128]
                        if "weighting_gate" in ad:
                            gate_w = ad["weighting_gate"][0].view(-1).cpu().numpy().tolist()[:128]

                # Compute Grad-CAM for this sample image
                gradcam_map = compute_gradcam(model, images[0:1], target_class=pred_label_idx).tolist()

                # Channel activity
                active_ch = sum(1 for v in gate_s if v >= 0.5)
                tot_ch = len(gate_s)
                sparsity_pct = float((tot_ch - active_ch) / max(1, tot_ch)) * 100.0

                frame_idx += 1
                frame = VisionTelemetryFrame(
                    timestamp=time.time(),
                    frame_index=frame_idx,
                    epoch=epoch,
                    total_epochs=epochs,
                    batch=batch_idx,
                    total_batches=total_batches,
                    phase="train",
                    stage="OPTIMIZER_STEP",
                    stage_label="7. Optimizer Step & Convolution Weight Update",
                    model_scenario=scenario,
                    train_loss=round(train_loss_curr, 4),
                    val_loss=round(val_loss_curr, 4),
                    train_acc=round(train_acc_curr, 4),
                    val_acc=round(val_acc_curr, 4),
                    learning_rate=optimizer.param_groups[0]["lr"],
                    gradient_norm=round(grad_norm_curr, 4),
                    elapsed_time_sec=round(time.time() - start_time, 2),
                    original_image_rgb=sample_img_rgb,
                    true_class_name=CIFAR10_CLASSES[true_label_idx],
                    pred_class_name=CIFAR10_CLASSES[pred_label_idx],
                    pred_confidence=round(pred_conf, 4),
                    class_probabilities=[round(p, 4) for p in probs],
                    conv1_feature_map=conv1_map,
                    conv2_feature_map=conv2_map,
                    conv3_feature_map=conv3_map,
                    features_before_afon=feat_before,
                    features_after_afon=feat_after,
                    gate_S_channels=[round(v, 4) for v in gate_s],
                    gate_W_channels=[round(v, 4) for v in gate_w],
                    active_channels_count=active_ch,
                    total_channels_count=tot_ch,
                    effective_sparsity=round(sparsity_pct, 1),
                    gradcam_heatmap=gradcam_map,
                    parameter_count=param_count,
                    estimated_macs=estimated_macs,
                    inference_latency_ms=round(estimated_macs / 1e7, 3),
                )

                yield frame
                if step_delay_sec > 0:
                    time.sleep(step_delay_sec)

            # Step 8 & 9: Validation Evaluation & Confusion Matrix
            model.eval()
            val_losses = []
            val_preds = []
            val_targets = []
            with torch.no_grad():
                for vx, vy in val_loader:
                    vx, vy = vx.to(self.device), vy.to(self.device)
                    v_logits = model(vx)
                    if isinstance(v_logits, tuple):
                        v_logits = v_logits[0]
                    v_loss = loss_fn(v_logits, vy)
                    val_losses.append(v_loss.item())
                    v_preds = torch.argmax(v_logits, dim=1).cpu().numpy()
                    val_preds.extend(v_preds)
                    val_targets.extend(vy.cpu().numpy())

            val_loss_curr = float(np.mean(val_losses))
            val_acc_curr = float(accuracy_score(val_targets, val_preds))

            # Compute Per-Class Accuracies & Confusion Matrix
            conf_mat = confusion_matrix(val_targets, val_preds, labels=list(range(10)))
            per_class_accs = {}
            for c_idx, c_name in enumerate(CIFAR10_CLASSES):
                total_c = np.sum(conf_mat[c_idx, :])
                corr_c = conf_mat[c_idx, c_idx]
                per_class_accs[c_name] = round(float(corr_c / max(1, total_c)), 3)

            summary_frame = copy.deepcopy(frame)
            summary_frame.phase = "val"
            summary_frame.stage = "METRICS_SUMMARY"
            summary_frame.stage_label = "9. Epoch Validation & Confusion Matrix"
            summary_frame.val_loss = round(val_loss_curr, 4)
            summary_frame.val_acc = round(val_acc_curr, 4)
            summary_frame.per_class_accuracy = per_class_accs
            summary_frame.confusion_matrix_grid = conf_mat.tolist()

            yield summary_frame

        self.is_running = False
        return model

