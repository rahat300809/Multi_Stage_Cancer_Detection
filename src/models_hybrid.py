"""Approach B: Vision Transformer & Hybrid CNN-ViT Ensemble Fusion.

This module implements pan-cancer hierarchical classification and spatial-XAI
architectures for 8 organ classes, 26 cancer subtypes (conditioned on organ
predictions), and binary malignancy detection:

1. ``HierSwinTransformer``: Swin-Tiny backbone extracting ``(B, 768, H, W)``
   spatial maps with an upsampled ``1x1`` projection ``(B, 256, 14, 14)`` as
   ``spatial_features`` for seamless Grad-CAM++ / spatial XAI compatibility.
2. ``CrossGatedDualStreamNet``: Dual-stream Hybrid CNN + Vision Transformer
   merging multi-scale local inductive bias (ConvNeXt-Tiny ``14x14`` fused
   features) with global self-attention (Swin-Tiny ``7x7 -> 14x14`` upsampled
   features) via Spatial Cross-Gated Attention Fusion.
3. ``CalibratedMetaEnsemble``: Post-training multi-model temperature scaling
   (L-BFGS minimizing NLL), simplex weight optimization (SLSQP), calibrated
   probability fusion, and 4-view Test-Time Augmentation (Original, H-Flip,
   V-Flip, Rot90).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.metrics import f1_score
import torchvision.models as tv_models


TensorOrArray = Union[torch.Tensor, np.ndarray]


def _num_groups(channels: int, target_groups: int = 16) -> int:
    """Select the largest divisor <= target_groups for GroupNorm stability."""
    for g in range(min(target_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


def _build_swin_backbone(
    vit_backbone: str = "swin_t",
    pretrained: bool = True,
) -> Tuple[nn.Module, nn.Module, int]:
    """Instantiate a torchvision Swin backbone without its classification head.

    Returns:
        Tuple of ``(features_module, norm_module, embed_dim)``.
    """
    specs = {
        "swin_t": (tv_models.swin_t, tv_models.Swin_T_Weights.IMAGENET1K_V1, 768),
        "swin_s": (tv_models.swin_s, tv_models.Swin_S_Weights.IMAGENET1K_V1, 768),
        "swin_b": (tv_models.swin_b, tv_models.Swin_B_Weights.IMAGENET1K_V1, 1024),
    }
    if vit_backbone not in specs:
        raise ValueError(
            f"Unsupported vit_backbone={vit_backbone!r}. Choose from {list(specs.keys())}."
        )
    builder, weight_enum, embed_dim = specs[vit_backbone]
    backbone = builder(weights=weight_enum if pretrained else None)
    return backbone.features, backbone.norm, embed_dim


class _CNNStreamExtractor(nn.Module):
    """Multi-scale CNN feature extractor outputting ``(B, out_channels, 14, 14)``.

    Extracts intermediate ``14x14`` features and deeper ``7x7`` features (for
    ``224x224`` inputs), projects both to ``out_channels``, upsamples the
    deeper map to match ``14x14``, and fuses them with a ``3x3`` residual block.
    """

    def __init__(
        self,
        cnn_backbone: str = "convnext_tiny",
        out_channels: int = 256,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.cnn_backbone = cnn_backbone
        self.out_channels = out_channels

        if cnn_backbone in ("convnext_tiny", "convnext_small"):
            builder, weights, c_mid, c_deep = (
                (
                    tv_models.convnext_tiny,
                    tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
                    384,
                    768,
                )
                if cnn_backbone == "convnext_tiny"
                else (
                    tv_models.convnext_small,
                    tv_models.ConvNeXt_Small_Weights.IMAGENET1K_V1,
                    384,
                    768,
                )
            )
            net = builder(weights=weights if pretrained else None)
            self.stage_mid = nn.Sequential(*list(net.features[:6]))
            self.stage_deep = nn.Sequential(*list(net.features[6:]))
        elif cnn_backbone == "resnet50":
            net = tv_models.resnet50(
                weights=tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            )
            self.stage_mid = nn.Sequential(
                net.conv1, net.bn1, net.relu, net.maxpool,
                net.layer1, net.layer2, net.layer3,
            )
            self.stage_deep = net.layer4
            c_mid, c_deep = 1024, 2048
        elif cnn_backbone == "densenet121":
            net = tv_models.densenet121(
                weights=tv_models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            )
            feats = net.features
            self.stage_mid = nn.Sequential(
                feats.conv0, feats.norm0, feats.relu0, feats.pool0,
                feats.denseblock1, feats.transition1,
                feats.denseblock2, feats.transition2,
                feats.denseblock3,
            )
            self.stage_deep = nn.Sequential(
                feats.transition3, feats.denseblock4, feats.norm5
            )
            c_mid, c_deep = 1024, 1024
        elif cnn_backbone == "efficientnet_v2_s":
            net = tv_models.efficientnet_v2_s(
                weights=(
                    tv_models.EfficientNet_V2_S_Weights.IMAGENET1K_V1
                    if pretrained
                    else None
                )
            )
            self.stage_mid = nn.Sequential(*list(net.features[:6]))
            self.stage_deep = nn.Sequential(*list(net.features[6:]))
            c_mid, c_deep = 160, 1280
        else:
            raise ValueError(
                f"Unsupported cnn_backbone={cnn_backbone!r}. Choose from "
                "['convnext_tiny', 'convnext_small', 'resnet50', 'densenet121', 'efficientnet_v2_s']."
            )

        gn = _num_groups(out_channels)
        self.proj_mid = nn.Sequential(
            nn.Conv2d(c_mid, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(gn, out_channels),
            nn.GELU(),
        )
        self.proj_deep = nn.Sequential(
            nn.Conv2d(c_deep, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(gn, out_channels),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_channels * 2, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract fused multi-scale CNN spatial features ``(B, C, H_mid, W_mid)``."""
        feat_mid = self.stage_mid(x)
        feat_deep = self.stage_deep(feat_mid)

        p_mid = self.proj_mid(feat_mid)
        p_deep = self.proj_deep(feat_deep)
        if p_deep.shape[-2:] != p_mid.shape[-2:]:
            p_deep = F.interpolate(
                p_deep, size=p_mid.shape[-2:], mode="bilinear", align_corners=False
            )
        return self.fuse(torch.cat([p_mid, p_deep], dim=1))


class HierarchicalClassificationHead(nn.Module):
    """Hierarchical pan-cancer head predicting organ, malignancy, and organ-conditioned subtype.

    Conditioning path:
        ``organ_probs = softmax(organ_logits)`` modulates the shared embedding
        via both concatenation and FiLM scaling before predicting ``subtype_logits``.
    """

    def __init__(
        self,
        in_features: int,
        num_organs: int = 8,
        num_subtypes: int = 26,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        hidden_dim = max(in_features // 2, 128)

        self.organ_head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_organs),
        )

        self.malignancy_head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, 1),
        )

        # Organ-conditioned gating + concatenation for fine-grained subtype logits.
        self.organ_film = nn.Linear(num_organs, in_features)
        subtype_in = in_features + num_organs
        self.subtype_head = nn.Sequential(
            nn.LayerNorm(subtype_in),
            nn.Dropout(dropout),
            nn.Linear(subtype_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_subtypes),
        )

    def forward(self, pooled_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute ``organ_logits``, ``malignancy_logits``, and conditioned ``subtype_logits``."""
        organ_logits = self.organ_head(pooled_features)
        malignancy_logits = self.malignancy_head(pooled_features)

        organ_probs = F.softmax(organ_logits, dim=-1)
        film_scale = 1.0 + torch.tanh(self.organ_film(organ_probs))
        conditioned = torch.cat([pooled_features * film_scale, organ_probs], dim=-1)
        subtype_logits = self.subtype_head(conditioned)

        return {
            "organ_logits": organ_logits,
            "subtype_logits": subtype_logits,
            "malignancy_logits": malignancy_logits,
        }


class HierSwinTransformer(nn.Module):
    """Hierarchical Swin-Tiny Vision Transformer for Pan-Cancer Classification & XAI.

    Extracts Swin ``features`` spatial output ``(B, H, W, 768)`` -> normalized and
    permuted to ``(B, 768, H, W)`` (``(B, 768, 7, 7)`` for ``224x224`` inputs),
    applies a ``1x1`` channel projection to ``256`` channels and optional ``2x``
    bilinear upsampling to ``(B, 256, 14, 14)`` as ``spatial_features`` so
    Grad-CAM++ / XAI operates cleanly at ``14x14`` resolution.
    """

    def __init__(
        self,
        num_organs: int = 8,
        num_subtypes: int = 26,
        pretrained: bool = True,
        dropout: float = 0.3,
        upsample_spatial: bool = True,
    ) -> None:
        super().__init__()
        self.num_organs = num_organs
        self.num_subtypes = num_subtypes
        self.upsample_spatial = upsample_spatial

        self.features, self.norm, embed_dim = _build_swin_backbone(
            vit_backbone="swin_t", pretrained=pretrained
        )
        self.embed_dim = embed_dim
        self.spatial_channels = 256

        self.spatial_proj = nn.Sequential(
            nn.Conv2d(embed_dim, self.spatial_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_num_groups(self.spatial_channels), self.spatial_channels),
            nn.GELU(),
        )

        # Concatenate global pooled backbone (768) and spatial_features (256)
        # so Grad-CAM++ gradients flow directly through spatial_features.
        self.head = HierarchicalClassificationHead(
            in_features=embed_dim + self.spatial_channels,
            num_organs=num_organs,
            num_subtypes=num_subtypes,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass returning unified hierarchical logits and spatial features."""
        # Swin features output shape: (B, H, W, 768) -> (B, 7, 7, 768) for 224x224
        feat_hwc = self.norm(self.features(x))
        feat_nchw = feat_hwc.permute(0, 3, 1, 2).contiguous()

        proj = self.spatial_proj(feat_nchw)
        if self.upsample_spatial:
            spatial_features = F.interpolate(
                proj, scale_factor=2, mode="bilinear", align_corners=False
            )
        else:
            spatial_features = proj

        pooled_backbone = feat_nchw.mean(dim=(-2, -1))
        pooled_spatial = spatial_features.mean(dim=(-2, -1))
        pooled = torch.cat([pooled_backbone, pooled_spatial], dim=1)

        outputs = self.head(pooled)
        outputs["spatial_features"] = spatial_features
        return outputs


class CrossGatedDualStreamNet(nn.Module):
    """Hybrid CNN + Vision Transformer with Spatial Cross-Gated Attention Fusion.

    Merges local convolutional inductive bias (``ConvNeXt-Tiny`` ``14x14`` fused
    features) with global self-attention (``Swin-Tiny`` ``7x7 -> 14x14`` upsampled
    features) into a unified ``(B, 256, 14, 14)`` hybrid spatial representation:

        ``G = sigmoid(Conv([F_cnn, F_vit]))``
        ``F_hybrid = G * F_cnn + (1 - G) * F_vit + Residual([F_cnn, F_vit])``
    """

    def __init__(
        self,
        cnn_backbone: str = "convnext_tiny",
        vit_backbone: str = "swin_t",
        num_organs: int = 8,
        num_subtypes: int = 26,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.cnn_backbone_name = cnn_backbone
        self.vit_backbone_name = vit_backbone
        self.num_organs = num_organs
        self.num_subtypes = num_subtypes
        self.fusion_channels = 256

        self.cnn_stream = _CNNStreamExtractor(
            cnn_backbone=cnn_backbone,
            out_channels=self.fusion_channels,
            pretrained=pretrained,
        )
        self.vit_features, self.vit_norm, vit_dim = _build_swin_backbone(
            vit_backbone=vit_backbone, pretrained=pretrained
        )

        gn = _num_groups(self.fusion_channels)
        self.vit_proj = nn.Sequential(
            nn.Conv2d(vit_dim, self.fusion_channels, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.fusion_channels),
            nn.GELU(),
        )

        # Spatial Cross-Gated Attention Fusion modules
        in_cat = self.fusion_channels * 2
        self.gate_conv = nn.Sequential(
            nn.Conv2d(in_cat, 128, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(128, target_groups=8), 128),
            nn.GELU(),
            nn.Conv2d(128, self.fusion_channels, kernel_size=1, bias=True),
        )
        self.res_proj = nn.Sequential(
            nn.Conv2d(in_cat, self.fusion_channels, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.fusion_channels),
        )

        # AvgPool + MaxPool of F_hybrid -> 512-d vector routed directly to heads
        self.head = HierarchicalClassificationHead(
            in_features=self.fusion_channels * 2,
            num_organs=num_organs,
            num_subtypes=num_subtypes,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass computing cross-gated hybrid spatial features and logits."""
        f_cnn = self.cnn_stream(x)  # (B, 256, 14, 14)

        vit_hwc = self.vit_norm(self.vit_features(x))
        vit_nchw = vit_hwc.permute(0, 3, 1, 2).contiguous()
        f_vit = self.vit_proj(vit_nchw)
        if f_vit.shape[-2:] != f_cnn.shape[-2:]:
            f_vit = F.interpolate(
                f_vit, size=f_cnn.shape[-2:], mode="bilinear", align_corners=False
            )

        concat_feats = torch.cat([f_cnn, f_vit], dim=1)
        gate = torch.sigmoid(self.gate_conv(concat_feats))
        residual = self.res_proj(concat_feats)
        f_hybrid = gate * f_cnn + (1.0 - gate) * f_vit + residual

        avg_pool = f_hybrid.mean(dim=(-2, -1))
        max_pool = f_hybrid.amax(dim=(-2, -1))
        pooled = torch.cat([avg_pool, max_pool], dim=1)

        outputs = self.head(pooled)
        outputs["spatial_features"] = f_hybrid
        return outputs


class CalibratedMetaEnsemble:
    """Post-training multi-model calibration, simplex weighting, and 4-view TTA fusion.

    Supports merging predictions from heterogeneous models (e.g.,
    ``HierConvNeXtCBAM``, ``HierSwinTransformer``, ``CrossGatedDualStreamNet``,
    ``EfficientNet-V2-S``, ``DenseNet-121``).
    """

    def __init__(self) -> None:
        self.temperatures: Optional[List[float]] = None
        self.weights: Optional[List[float]] = None
        self.is_binary: bool = False
        self.calibration_stats: Dict[str, Any] = {}

    @staticmethod
    def _to_numpy(arr: TensorOrArray) -> np.ndarray:
        if isinstance(arr, torch.Tensor):
            return arr.detach().cpu().float().numpy()
        return np.asarray(arr, dtype=np.float64)

    @staticmethod
    def _to_tensor(arr: TensorOrArray, device: torch.device) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            return arr.detach().to(device=device, dtype=torch.float32)
        return torch.as_tensor(arr, dtype=torch.float32, device=device)

    @staticmethod
    def _logits_to_probs_torch(logits: torch.Tensor) -> torch.Tensor:
        if logits.ndim == 1 or (logits.ndim == 2 and logits.shape[1] == 1):
            return torch.sigmoid(logits.view(-1, 1))
        return F.softmax(logits, dim=-1)

    @staticmethod
    def _compute_nll_np(probs: np.ndarray, targets: np.ndarray) -> float:
        eps = 1e-7
        if probs.ndim == 1 or probs.shape[1] == 1:
            p = np.clip(probs.reshape(-1), eps, 1.0 - eps)
            y = targets.reshape(-1).astype(np.float64)
            return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        p = np.clip(probs, eps, 1.0)
        p = p / np.sum(p, axis=1, keepdims=True)
        y = targets.reshape(-1).astype(np.int64)
        return float(-np.mean(np.log(p[np.arange(len(y)), y])))

    @staticmethod
    def compute_ece(
        probs: TensorOrArray,
        targets: TensorOrArray,
        n_bins: int = 15,
    ) -> float:
        """Compute Expected Calibration Error (ECE) for multi-class or binary probabilities."""
        p_np = CalibratedMetaEnsemble._to_numpy(probs)
        y_np = CalibratedMetaEnsemble._to_numpy(targets).reshape(-1)

        if p_np.ndim == 1 or p_np.shape[1] == 1:
            p1 = p_np.reshape(-1)
            confidences = np.where(p1 >= 0.5, p1, 1.0 - p1)
            predictions = (p1 >= 0.5).astype(np.int64)
            accuracies = (predictions == y_np.astype(np.int64)).astype(np.float64)
        else:
            confidences = np.max(p_np, axis=1)
            predictions = np.argmax(p_np, axis=1)
            accuracies = (predictions == y_np.astype(np.int64)).astype(np.float64)

        bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
        ece = 0.0
        n = len(confidences)
        if n == 0:
            return 0.0

        for idx in range(n_bins):
            low, high = bin_boundaries[idx], bin_boundaries[idx + 1]
            if idx == 0:
                in_bin = (confidences >= low) & (confidences <= high)
            else:
                in_bin = (confidences > low) & (confidences <= high)
            prop = float(np.mean(in_bin))
            if prop > 0.0:
                acc_bin = float(np.mean(accuracies[in_bin]))
                conf_bin = float(np.mean(confidences[in_bin]))
                ece += abs(acc_bin - conf_bin) * prop
        return float(ece)

    def fit_temperatures(
        self,
        val_logits_list: Sequence[TensorOrArray],
        val_targets: TensorOrArray,
        max_iter: int = 200,
        lr: float = 0.05,
    ) -> Dict[str, Any]:
        """Optimize per-model scalar temperatures ``T_m > 0`` minimizing validation NLL.

        Uses L-BFGS on log-temperature (with Adam fallback) for reliable convergence.
        """
        if not val_logits_list:
            raise ValueError("val_logits_list must be non-empty.")

        first_ref = val_logits_list[0]
        device = (
            first_ref.device
            if isinstance(first_ref, torch.Tensor)
            else torch.device("cpu")
        )

        first_t = self._to_tensor(first_ref, device)
        is_binary = first_t.ndim == 1 or (first_t.ndim == 2 and first_t.shape[1] == 1)
        self.is_binary = is_binary

        if is_binary:
            target_t = self._to_tensor(val_targets, device).view(-1, 1)
        else:
            target_t = torch.as_tensor(
                self._to_numpy(val_targets), dtype=torch.long, device=device
            ).view(-1)

        temperatures: List[float] = []
        nll_before_list: List[float] = []
        nll_after_list: List[float] = []
        ece_before_list: List[float] = []
        ece_after_list: List[float] = []

        for logits_raw in val_logits_list:
            logits_t = self._to_tensor(logits_raw, device)
            if is_binary and logits_t.ndim == 1:
                logits_t = logits_t.view(-1, 1)

            def _nll_loss(scaled_logits: torch.Tensor) -> torch.Tensor:
                if is_binary:
                    return F.binary_cross_entropy_with_logits(scaled_logits, target_t)
                return F.cross_entropy(scaled_logits, target_t)

            with torch.no_grad():
                nll_before = float(_nll_loss(logits_t).item())
                probs_before = self._logits_to_probs_torch(logits_t)
                ece_before = self.compute_ece(probs_before, target_t)

            # Optimize log_T so T = exp(log_T) > 0 strictly.
            log_temp = nn.Parameter(torch.zeros(1, dtype=torch.float32, device=device))
            lbfgs = torch.optim.LBFGS(
                [log_temp], lr=lr, max_iter=max_iter, line_search_fn="strong_wolfe"
            )

            def _closure() -> torch.Tensor:
                lbfgs.zero_grad()
                temp = torch.clamp(torch.exp(log_temp), min=0.05, max=20.0)
                loss = _nll_loss(logits_t / temp)
                loss.backward()
                return loss

            lbfgs.step(_closure)

            with torch.no_grad():
                temp_lbfgs = float(
                    torch.clamp(torch.exp(log_temp), min=0.05, max=20.0).item()
                )
                nll_lbfgs = float(_nll_loss(logits_t / temp_lbfgs).item())

            # Fallback/refinement with Adam if L-BFGS did not improve or hit NaN.
            if not np.isfinite(nll_lbfgs) or nll_lbfgs > nll_before + 1e-6:
                log_temp_adam = nn.Parameter(
                    torch.zeros(1, dtype=torch.float32, device=device)
                )
                adam = torch.optim.Adam([log_temp_adam], lr=lr)
                for _ in range(max_iter):
                    adam.zero_grad()
                    temp = torch.clamp(torch.exp(log_temp_adam), min=0.05, max=20.0)
                    loss = _nll_loss(logits_t / temp)
                    loss.backward()
                    adam.step()
                with torch.no_grad():
                    temp_adam = float(
                        torch.clamp(torch.exp(log_temp_adam), min=0.05, max=20.0).item()
                    )
                    nll_adam = float(_nll_loss(logits_t / temp_adam).item())
                if np.isfinite(nll_adam) and nll_adam < nll_lbfgs:
                    best_temp, best_nll = temp_adam, nll_adam
                else:
                    best_temp, best_nll = temp_lbfgs, nll_lbfgs
            else:
                best_temp, best_nll = temp_lbfgs, nll_lbfgs

            # Guard against degenerate optimization increasing NLL above T=1.0
            if not np.isfinite(best_nll) or best_nll > nll_before:
                best_temp = 1.0
                best_nll = nll_before

            with torch.no_grad():
                probs_after = self._logits_to_probs_torch(logits_t / best_temp)
                ece_after = self.compute_ece(probs_after, target_t)

            temperatures.append(best_temp)
            nll_before_list.append(nll_before)
            nll_after_list.append(best_nll)
            ece_before_list.append(ece_before)
            ece_after_list.append(ece_after)

        self.temperatures = temperatures
        stats = {
            "temperatures": temperatures,
            "nll_before": nll_before_list,
            "nll_after": nll_after_list,
            "ece_before": ece_before_list,
            "ece_after": ece_after_list,
            "mean_nll_before": float(np.mean(nll_before_list)),
            "mean_nll_after": float(np.mean(nll_after_list)),
            "mean_ece_before": float(np.mean(ece_before_list)),
            "mean_ece_after": float(np.mean(ece_after_list)),
        }
        self.calibration_stats["temperature_scaling"] = stats
        return stats

    def fit_weights(
        self,
        val_probs_list: Sequence[TensorOrArray],
        val_targets: TensorOrArray,
        metric: str = "nll",
    ) -> Dict[str, Any]:
        """Learn optimal non-negative simplex weights ``w_m`` summing to 1.0.

        Uses multi-start SLSQP minimization of validation NLL over the probability
        simplex, with optional Macro-F1 simplex refinement when ``metric='macro_f1'``.
        """
        if not val_probs_list:
            raise ValueError("val_probs_list must be non-empty.")

        probs_np = [self._to_numpy(p) for p in val_probs_list]
        y_np = self._to_numpy(val_targets).reshape(-1).astype(np.int64)
        num_models = len(probs_np)
        is_binary = probs_np[0].ndim == 1 or probs_np[0].shape[1] == 1
        self.is_binary = is_binary

        if num_models == 1:
            weights = np.array([1.0], dtype=np.float64)
        else:
            def _combine(w: np.ndarray) -> np.ndarray:
                w_norm = np.maximum(w, 0.0)
                w_sum = np.sum(w_norm)
                w_norm = w_norm / w_sum if w_sum > 0 else np.full(num_models, 1.0 / num_models)
                blended = np.zeros_like(probs_np[0], dtype=np.float64)
                for weight_m, prob_m in zip(w_norm, probs_np):
                    blended += weight_m * prob_m
                return blended

            def _nll_obj(w: np.ndarray) -> float:
                return self._compute_nll_np(_combine(w), y_np)

            bounds = [(0.0, 1.0)] * num_models
            constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

            # Multi-start initializations: uniform + vertices + deterministic Dirichlet
            rng = np.random.default_rng(42)
            inits: List[np.ndarray] = [np.full(num_models, 1.0 / num_models)]
            for idx in range(num_models):
                vertex = np.zeros(num_models, dtype=np.float64)
                vertex[idx] = 1.0
                inits.append(vertex)
            for _ in range(8):
                inits.append(rng.dirichlet(np.ones(num_models)))

            best_w = inits[0]
            best_nll = _nll_obj(best_w)
            for init_w in inits:
                res = minimize(
                    _nll_obj,
                    init_w,
                    method="SLSQP",
                    bounds=bounds,
                    constraints=constraints,
                    options={"ftol": 1e-9, "maxiter": 300},
                )
                if res.success or np.isfinite(res.fun):
                    cand_w = np.maximum(res.x, 0.0)
                    cand_w = cand_w / np.sum(cand_w)
                    cand_nll = _nll_obj(cand_w)
                    if cand_nll < best_nll:
                        best_nll = cand_nll
                        best_w = cand_w

            weights = best_w

            if metric == "macro_f1":
                # Refine over simplex candidates maximizing Macro-F1 (tie-break by NLL)
                candidates = [weights, np.full(num_models, 1.0 / num_models)]
                for idx in range(num_models):
                    vertex = np.zeros(num_models, dtype=np.float64)
                    vertex[idx] = 1.0
                    candidates.append(vertex)
                for _ in range(500):
                    candidates.append(rng.dirichlet(np.ones(num_models)))

                best_score = (-1.0, -np.inf)
                for cand in candidates:
                    blended = _combine(cand)
                    preds = (
                        (blended.reshape(-1) >= 0.5).astype(np.int64)
                        if is_binary
                        else np.argmax(blended, axis=1)
                    )
                    mf1 = float(f1_score(y_np, preds, average="macro", zero_division=0))
                    neg_nll = -self._compute_nll_np(blended, y_np)
                    score = (mf1, neg_nll)
                    if score > best_score:
                        best_score = score
                        weights = cand

        weights = np.maximum(weights, 0.0)
        weights = weights / np.sum(weights)
        self.weights = [float(x) for x in weights]

        ens_probs = np.zeros_like(probs_np[0], dtype=np.float64)
        for weight_m, prob_m in zip(self.weights, probs_np):
            ens_probs += weight_m * prob_m

        preds = (
            (ens_probs.reshape(-1) >= 0.5).astype(np.int64)
            if is_binary
            else np.argmax(ens_probs, axis=1)
        )
        metrics = {
            "weights": self.weights,
            "nll": self._compute_nll_np(ens_probs, y_np),
            "ece": self.compute_ece(ens_probs, y_np),
            "accuracy": float(np.mean(preds == y_np)),
            "macro_f1": float(f1_score(y_np, preds, average="macro", zero_division=0)),
        }
        self.calibration_stats["ensemble_weights"] = metrics
        return metrics

    def predict_proba(
        self,
        logits_list: Sequence[TensorOrArray],
        apply_temperature: bool = True,
    ) -> TensorOrArray:
        """Fuse a list of per-model logits into calibrated ensemble probabilities."""
        if not logits_list:
            raise ValueError("logits_list must be non-empty.")

        num_models = len(logits_list)
        if self.temperatures is not None and len(self.temperatures) != num_models:
            raise ValueError(
                f"Expected {len(self.temperatures)} models matching fitted temperatures, "
                f"got {num_models}."
            )
        if self.weights is not None and len(self.weights) != num_models:
            raise ValueError(
                f"Expected {len(self.weights)} models matching fitted weights, "
                f"got {num_models}."
            )

        temps = (
            self.temperatures
            if (apply_temperature and self.temperatures is not None)
            else [1.0] * num_models
        )
        weights = (
            self.weights
            if self.weights is not None
            else [1.0 / num_models] * num_models
        )

        return_numpy = not isinstance(logits_list[0], torch.Tensor)
        device = (
            logits_list[0].device
            if isinstance(logits_list[0], torch.Tensor)
            else torch.device("cpu")
        )

        ens_probs: Optional[torch.Tensor] = None
        for logits_m, temp_m, weight_m in zip(logits_list, temps, weights):
            t_logits = self._to_tensor(logits_m, device) / float(temp_m)
            probs_m = self._logits_to_probs_torch(t_logits)
            if ens_probs is None:
                ens_probs = float(weight_m) * probs_m
            else:
                ens_probs = ens_probs + float(weight_m) * probs_m

        assert ens_probs is not None
        if ens_probs.ndim == 2 and ens_probs.shape[1] > 1:
            ens_probs = ens_probs / ens_probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

        if return_numpy:
            return ens_probs.cpu().numpy()
        return ens_probs

    @staticmethod
    def generate_4view_tta(image_tensor: torch.Tensor) -> List[torch.Tensor]:
        """Generate 4 clinical TTA views: Original, H-Flip, V-Flip, Rot90."""
        return [
            image_tensor,
            torch.flip(image_tensor, dims=[-1]),
            torch.flip(image_tensor, dims=[-2]),
            torch.rot90(image_tensor, k=1, dims=[-2, -1]),
        ]

    @torch.no_grad()
    def predict_with_tta(
        self,
        models: Union[nn.Module, Sequence[nn.Module]],
        image_tensor: torch.Tensor,
        task_key: str = "subtype_logits",
        apply_temperature: bool = True,
    ) -> torch.Tensor:
        """Run 4-view TTA inference across one or more models and return calibrated probs.

        Views: Original, Horizontal Flip, Vertical Flip, 90-degree Rotation.
        """
        model_list = [models] if isinstance(models, nn.Module) else list(models)
        if not model_list:
            raise ValueError("models must contain at least one nn.Module.")

        views = self.generate_4view_tta(image_tensor)
        prev_modes = [m.training for m in model_list]
        model_avg_logits: List[torch.Tensor] = []

        try:
            for model in model_list:
                model.eval()
                view_logits: List[torch.Tensor] = []
                for view in views:
                    out = model(view)
                    logits = out[task_key] if isinstance(out, dict) else out
                    view_logits.append(logits)
                avg_logits = torch.stack(view_logits, dim=0).mean(dim=0)
                model_avg_logits.append(avg_logits)
        finally:
            for model, was_training in zip(model_list, prev_modes):
                model.train(was_training)

        probs = self.predict_proba(
            model_avg_logits, apply_temperature=apply_temperature
        )
        assert isinstance(probs, torch.Tensor)
        return probs

    @torch.no_grad()
    def predict_all_tasks_with_tta(
        self,
        models: Union[nn.Module, Sequence[nn.Module]],
        image_tensor: torch.Tensor,
        task_keys: Tuple[str, ...] = (
            "organ_logits",
            "subtype_logits",
            "malignancy_logits",
        ),
        apply_temperature: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Run 4-view TTA across models once and return probabilities for all tasks."""
        model_list = [models] if isinstance(models, nn.Module) else list(models)
        if not model_list:
            raise ValueError("models must contain at least one nn.Module.")

        views = self.generate_4view_tta(image_tensor)
        prev_modes = [m.training for m in model_list]
        per_task_model_logits: Dict[str, List[torch.Tensor]] = {k: [] for k in task_keys}

        try:
            for model in model_list:
                model.eval()
                per_task_views: Dict[str, List[torch.Tensor]] = {k: [] for k in task_keys}
                for view in views:
                    out = model(view)
                    if not isinstance(out, dict):
                        raise TypeError(
                            "predict_all_tasks_with_tta requires models returning dict outputs."
                        )
                    for key in task_keys:
                        per_task_views[key].append(out[key])
                for key in task_keys:
                    per_task_model_logits[key].append(
                        torch.stack(per_task_views[key], dim=0).mean(dim=0)
                    )
        finally:
            for model, was_training in zip(model_list, prev_modes):
                model.train(was_training)

        results: Dict[str, torch.Tensor] = {}
        for key in task_keys:
            probs = self.predict_proba(
                per_task_model_logits[key], apply_temperature=apply_temperature
            )
            assert isinstance(probs, torch.Tensor)
            results[key.replace("_logits", "_probs")] = probs
        return results


__all__ = [
    "HierSwinTransformer",
    "CrossGatedDualStreamNet",
    "CalibratedMetaEnsemble",
    "HierarchicalClassificationHead",
]


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Approach B verification on device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    torch.manual_seed(42)
    np.random.seed(42)

    batch_size = 2
    x = torch.randn(batch_size, 3, 224, 224, device=device)

    # 1. Test HierSwinTransformer forward & backward shapes + Grad-CAM gradient flow
    swin_model = HierSwinTransformer(
        num_organs=8, num_subtypes=26, pretrained=True, dropout=0.3
    ).to(device)
    swin_out = swin_model(x)
    swin_out["spatial_features"].retain_grad()

    assert swin_out["organ_logits"].shape == (batch_size, 8), swin_out["organ_logits"].shape
    assert swin_out["subtype_logits"].shape == (batch_size, 26), swin_out["subtype_logits"].shape
    assert swin_out["malignancy_logits"].shape == (batch_size, 1), swin_out["malignancy_logits"].shape
    assert swin_out["spatial_features"].shape == (batch_size, 256, 14, 14), swin_out["spatial_features"].shape

    loss_swin = (
        swin_out["organ_logits"].sum()
        + swin_out["subtype_logits"].sum()
        + swin_out["malignancy_logits"].sum()
    )
    loss_swin.backward()
    assert swin_out["spatial_features"].grad is not None
    swin_grad_norm = float(swin_out["spatial_features"].grad.norm().item())
    assert swin_grad_norm > 0.0
    swin_params = sum(p.numel() for p in swin_model.parameters())
    print(
        f"[PASS] HierSwinTransformer | params={swin_params:,} | "
        f"organ={tuple(swin_out['organ_logits'].shape)}, "
        f"subtype={tuple(swin_out['subtype_logits'].shape)}, "
        f"malignancy={tuple(swin_out['malignancy_logits'].shape)}, "
        f"spatial={tuple(swin_out['spatial_features'].shape)}, "
        f"spatial_grad_norm={swin_grad_norm:.4f}"
    )

    # 2. Test CrossGatedDualStreamNet forward & backward shapes + Grad-CAM gradient flow
    hybrid_model = CrossGatedDualStreamNet(
        cnn_backbone="convnext_tiny",
        vit_backbone="swin_t",
        num_organs=8,
        num_subtypes=26,
        pretrained=True,
    ).to(device)
    hybrid_out = hybrid_model(x)
    hybrid_out["spatial_features"].retain_grad()

    assert hybrid_out["organ_logits"].shape == (batch_size, 8)
    assert hybrid_out["subtype_logits"].shape == (batch_size, 26)
    assert hybrid_out["malignancy_logits"].shape == (batch_size, 1)
    assert hybrid_out["spatial_features"].shape == (batch_size, 256, 14, 14)

    loss_hybrid = (
        hybrid_out["organ_logits"].sum()
        + hybrid_out["subtype_logits"].sum()
        + hybrid_out["malignancy_logits"].sum()
    )
    loss_hybrid.backward()
    assert hybrid_out["spatial_features"].grad is not None
    hybrid_grad_norm = float(hybrid_out["spatial_features"].grad.norm().item())
    assert hybrid_grad_norm > 0.0
    hybrid_params = sum(p.numel() for p in hybrid_model.parameters())
    print(
        f"[PASS] CrossGatedDualStreamNet | params={hybrid_params:,} | "
        f"organ={tuple(hybrid_out['organ_logits'].shape)}, "
        f"subtype={tuple(hybrid_out['subtype_logits'].shape)}, "
        f"malignancy={tuple(hybrid_out['malignancy_logits'].shape)}, "
        f"spatial={tuple(hybrid_out['spatial_features'].shape)}, "
        f"spatial_grad_norm={hybrid_grad_norm:.4f}"
    )

    # 3. Test CalibratedMetaEnsemble: temperature scaling, simplex weights, and 4-view TTA
    num_samples, num_classes = 600, 26
    targets = torch.randint(0, num_classes, (num_samples,), device=device)

    # Simulate 3 complementary overconfident models (uncalibrated T > 1, ~75-85% acc)
    base_signal = F.one_hot(targets, num_classes=num_classes).float()
    logits_m1 = 4.0 * (base_signal + 0.55 * torch.randn(num_samples, num_classes, device=device))
    logits_m2 = 4.5 * (base_signal + 0.48 * torch.randn(num_samples, num_classes, device=device))
    logits_m3 = 3.5 * (base_signal + 0.62 * torch.randn(num_samples, num_classes, device=device))
    val_logits = [logits_m1, logits_m2, logits_m3]

    ensemble = CalibratedMetaEnsemble()
    temp_stats = ensemble.fit_temperatures(val_logits, targets)
    assert temp_stats["mean_nll_after"] < temp_stats["mean_nll_before"], temp_stats
    assert temp_stats["mean_ece_after"] < temp_stats["mean_ece_before"], temp_stats

    # Calibrated per-model probs -> optimize simplex ensemble weights
    val_probs = [
        F.softmax(logits_m / temp_m, dim=-1)
        for logits_m, temp_m in zip(val_logits, ensemble.temperatures)
    ]
    weight_stats = ensemble.fit_weights(val_probs, targets, metric="nll")
    weight_sum = sum(weight_stats["weights"])
    assert abs(weight_sum - 1.0) < 1e-6, f"Weights do not sum to 1.0: {weight_sum}"
    assert all(w >= 0.0 for w in weight_stats["weights"])
    assert weight_stats["nll"] < min(temp_stats["nll_after"]), (
        f"Expected ensemble NLL {weight_stats['nll']} < best single model {min(temp_stats['nll_after'])}"
    )

    ens_probs = ensemble.predict_proba(val_logits)
    assert isinstance(ens_probs, torch.Tensor)
    assert ens_probs.shape == (num_samples, num_classes)
    assert torch.allclose(ens_probs.sum(dim=-1), torch.ones(num_samples, device=device), atol=1e-5)

    # Also verify binary temperature scaling + macro_f1 weight fitting + upsample_spatial=False
    swin_7x7 = HierSwinTransformer(
        num_organs=8, num_subtypes=26, pretrained=False, upsample_spatial=False
    ).to(device)
    assert swin_7x7(x)["spatial_features"].shape == (batch_size, 256, 7, 7)

    bin_targets = torch.randint(0, 2, (300,), device=device).float()
    bin_logits = [
        3.0 * (2.0 * bin_targets - 1.0) + 1.5 * torch.randn(300, device=device),
        2.5 * (2.0 * bin_targets - 1.0) + 1.8 * torch.randn(300, device=device),
    ]
    bin_ens = CalibratedMetaEnsemble()
    bin_temp_stats = bin_ens.fit_temperatures(bin_logits, bin_targets)
    assert bin_temp_stats["mean_nll_after"] <= bin_temp_stats["mean_nll_before"] + 1e-6
    bin_probs = [
        torch.sigmoid(bl.view(-1, 1) / bt)
        for bl, bt in zip(bin_logits, bin_ens.temperatures)
    ]
    bin_w_stats = bin_ens.fit_weights(bin_probs, bin_targets, metric="macro_f1")
    assert abs(sum(bin_w_stats["weights"]) - 1.0) < 1e-6

    print(
        f"[PASS] CalibratedMetaEnsemble | temps={[round(t, 4) for t in temp_stats['temperatures']]} | "
        f"mean_NLL: {temp_stats['mean_nll_before']:.4f} -> {temp_stats['mean_nll_after']:.4f} | "
        f"mean_ECE: {temp_stats['mean_ece_before']:.4f} -> {temp_stats['mean_ece_after']:.4f} | "
        f"weights={[round(w, 4) for w in weight_stats['weights']]} (sum={weight_sum:.6f}) | "
        f"ensemble_NLL={weight_stats['nll']:.4f}, ensemble_ECE={weight_stats['ece']:.4f}, "
        f"acc={weight_stats['accuracy']:.4f}, macro_f1={weight_stats['macro_f1']:.4f}"
    )
    print(
        f"[PASS] Binary + Macro-F1 + Swin-7x7 | bin_temps={[round(t, 4) for t in bin_temp_stats['temperatures']]} | "
        f"bin_NLL: {bin_temp_stats['mean_nll_before']:.4f} -> {bin_temp_stats['mean_nll_after']:.4f} | "
        f"bin_weights={[round(w, 4) for w in bin_w_stats['weights']]}, bin_macro_f1={bin_w_stats['macro_f1']:.4f}"
    )

    # 4. Test 4-view TTA inference across both HierSwinTransformer and CrossGatedDualStreamNet
    tta_ensemble = CalibratedMetaEnsemble()
    tta_ensemble.temperatures = [1.1, 0.95]
    tta_ensemble.weights = [0.4, 0.6]

    tta_subtype_probs = tta_ensemble.predict_with_tta(
        [swin_model, hybrid_model], x, task_key="subtype_logits"
    )
    assert tta_subtype_probs.shape == (batch_size, 26)
    assert torch.allclose(
        tta_subtype_probs.sum(dim=-1), torch.ones(batch_size, device=device), atol=1e-5
    )

    tta_all = tta_ensemble.predict_all_tasks_with_tta([swin_model, hybrid_model], x)
    assert tta_all["organ_probs"].shape == (batch_size, 8)
    assert tta_all["subtype_probs"].shape == (batch_size, 26)
    assert tta_all["malignancy_probs"].shape == (batch_size, 1)
    assert torch.all((tta_all["malignancy_probs"] >= 0.0) & (tta_all["malignancy_probs"] <= 1.0))

    print(
        f"[PASS] 4-View TTA Ensemble | organ={tuple(tta_all['organ_probs'].shape)}, "
        f"subtype={tuple(tta_all['subtype_probs'].shape)}, "
        f"malignancy={tuple(tta_all['malignancy_probs'].shape)}"
    )
    print("All Approach B verification checks PASSED!")
