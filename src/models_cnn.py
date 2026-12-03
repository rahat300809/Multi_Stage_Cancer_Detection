"""
Approach A: CNN Baselines & Proposed Hierarchical Multi-Scale Attention CNN.

This module implements:
1. Attention blocks: `ChannelAttention`, `SpatialAttention`, `CBAM`.
2. Proposed architecture: `HierConvNeXtCBAM` (ConvNeXt-Tiny backbone with Stage-3 + Stage-4
   Multi-Scale Feature Pyramid Fusion, CBAM spatial/channel attention at 14x14 resolution,
   dual pooling, and coarse-to-fine organ-conditioned subtype prediction). Supports full
   ablation toggling via `use_multiscale_cbam` and `use_hierarchy_cond`.
3. Baseline CNN wrapper: `BaselineCNNWrapper` supporting `resnet50`, `densenet121`, and
   `efficientnet_v2_s` under the exact same unified output contract.
4. Multi-task taxonomy loss: `HierarchicalConsistencyLoss` combining focal label-smoothed
   cross-entropy (subtype), cross-entropy (organ), BCEWithLogits (malignancy), and
   taxonomy KL consistency between aggregated subtype probabilities and organ predictions.

Unified output contract (`forward(x, return_dict=True)`):
    - "organ_logits":      (B, num_organs)
    - "subtype_logits":    (B, num_subtypes)
    - "malignancy_logits": (B, 1)
    - "spatial_features":  (B, C, H, W)
If `return_dict=False`, `forward` returns `subtype_logits` directly.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


OrganMapType = Union[Dict[Any, Sequence[int]], Sequence[Sequence[int]]]


def _default_organ_to_subclasses(
    num_organs: int = 8,
    num_subtypes: int = 26,
) -> Dict[int, list[int]]:
    """Build a deterministic contiguous fallback mapping if none is supplied."""
    mapping: Dict[int, list[int]] = {o: [] for o in range(num_organs)}
    base, rem = divmod(num_subtypes, num_organs)
    cursor = 0
    for o in range(num_organs):
        count = base + (1 if o < rem else 0)
        mapping[o] = list(range(cursor, cursor + count))
        cursor += count
    return mapping


def _infer_taxonomy_dims(
    organ_to_subclasses: Optional[OrganMapType],
    num_organs: Optional[int],
    num_subtypes: Optional[int],
) -> Tuple[int, int]:
    """Infer `(num_organs, num_subtypes)` from `organ_to_subclasses` when omitted."""
    if organ_to_subclasses is None:
        return (
            8 if num_organs is None else int(num_organs),
            26 if num_subtypes is None else int(num_subtypes),
        )

    if isinstance(organ_to_subclasses, dict):
        groups = list(organ_to_subclasses.values())
        inferred_organs = len(organ_to_subclasses)
    else:
        groups = list(organ_to_subclasses)
        inferred_organs = len(groups)

    flat_indices = [int(idx) for grp in groups for idx in grp]
    inferred_subtypes = (max(flat_indices) + 1) if flat_indices else 0

    final_organs = inferred_organs if num_organs is None else int(num_organs)
    final_subtypes = inferred_subtypes if num_subtypes is None else int(num_subtypes)
    return final_organs, final_subtypes


def build_organ_subtype_matrix(
    organ_to_subclasses: Optional[OrganMapType],
    num_organs: int = 8,
    num_subtypes: int = 26,
) -> torch.Tensor:
    """
    Convert an `organ_to_subclasses` mapping into a binary `(num_organs, num_subtypes)` matrix.

    Accepts:
        - `dict[int | str, Sequence[int]]`
        - `Sequence[Sequence[int]]`
        - `None` (creates a balanced contiguous fallback partition)
    """
    if organ_to_subclasses is None:
        organ_to_subclasses = _default_organ_to_subclasses(num_organs, num_subtypes)

    matrix = torch.zeros((num_organs, num_subtypes), dtype=torch.float32)

    if isinstance(organ_to_subclasses, dict):
        items = list(organ_to_subclasses.items())
        int_keys = all(isinstance(k, int) for k, _ in items)
        for pos, (key, sub_ids) in enumerate(items):
            organ_idx = int(key) if int_keys else pos
            if not (0 <= organ_idx < num_organs):
                raise ValueError(
                    f"Organ index {organ_idx} out of range [0, {num_organs})."
                )
            for sub_idx in sub_ids:
                s_idx = int(sub_idx)
                if not (0 <= s_idx < num_subtypes):
                    raise ValueError(
                        f"Subtype index {s_idx} out of range [0, {num_subtypes})."
                    )
                matrix[organ_idx, s_idx] = 1.0
    else:
        if len(organ_to_subclasses) != num_organs:
            raise ValueError(
                f"Expected {num_organs} organ groups, got {len(organ_to_subclasses)}."
            )
        for organ_idx, sub_ids in enumerate(organ_to_subclasses):
            for sub_idx in sub_ids:
                s_idx = int(sub_idx)
                if not (0 <= s_idx < num_subtypes):
                    raise ValueError(
                        f"Subtype index {s_idx} out of range [0, {num_subtypes})."
                    )
                matrix[organ_idx, s_idx] = 1.0

    if (matrix.sum(dim=-1) == 0).any():
        empty_organs = torch.nonzero(matrix.sum(dim=-1) == 0, as_tuple=False).flatten().tolist()
        raise ValueError(
            f"Each organ must contain at least one subtype; empty organ indices: {empty_organs}."
        )

    return matrix


class ChannelAttention(nn.Module):
    """CBAM Channel Attention module using dual Avg+Max pooling and a shared MLP."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        scale = self.sigmoid(avg_out + max_out)
        return x * scale


class SpatialAttention(nn.Module):
    """CBAM Spatial Attention module over channel-wise Avg and Max descriptors."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}.")
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        pooled = torch.cat([avg_out, max_out], dim=1)
        scale = self.sigmoid(self.conv(pooled))
        return x * scale


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel Attention -> Spatial Attention)."""

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        kernel_size: int = 7,
    ) -> None:
        super().__init__()
        self.channel_attention = ChannelAttention(channels=channels, reduction=reduction)
        self.spatial_attention = SpatialAttention(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class HierConvNeXtCBAM(nn.Module):
    """
    Proposed Hierarchical Multi-Scale Attention CNN (`HierConvNeXtCBAM`).

    Architecture:
        - ConvNeXt-Tiny backbone extracting Stage 3 (`features[5]`, B x 384 x 14 x 14)
          and Stage 4 (`features[7]`, B x 768 x 7 x 7) for 224x224 inputs.
        - Multi-Scale Feature Pyramid Fusion (`use_multiscale_cbam=True`):
            * `proj3`: 1x1 Conv(384 -> 256) + BatchNorm2d + GELU
            * `proj4`: 1x1 Conv(768 -> 256) + BatchNorm2d + GELU + bilinear upsample to 14x14
            * `fuse`:  3x3 Conv(256 -> 256) + BatchNorm2d + GELU + CBAM(256)
            Produces `spatial_features` at 14x14 resolution (4x finer than 7x7 for Grad-CAM++).
        - Dual Pooling: AdaptiveAvgPool2d(1) + AdaptiveMaxPool2d(1) -> 512-dim vector
          (or 1536-dim when `use_multiscale_cbam=False`).
        - Hierarchical Coarse-to-Fine Conditioning (`use_hierarchy_cond=True`):
            * `organ_head` -> `organ_logits` (B, num_organs)
            * `malignancy_head` -> `malignancy_logits` (B, 1)
            * `organ_cond_proj`: Linear(num_organs -> 64) + GELU on `softmax(organ_logits)`
            * Concatenates `[pooled_feat, organ_context]` -> `subtype_head` -> `subtype_logits`

    Ablation Modes:
        1. Flat ConvNeXt:      `use_multiscale_cbam=False, use_hierarchy_cond=False`
        2. +MultiScale+CBAM:   `use_multiscale_cbam=True,  use_hierarchy_cond=False`
        3. Full Proposed:      `use_multiscale_cbam=True,  use_hierarchy_cond=True`
    """

    def __init__(
        self,
        num_organs: int = 8,
        num_subtypes: int = 26,
        organ_to_subclasses: Optional[OrganMapType] = None,
        pretrained: bool = True,
        dropout: float = 0.3,
        use_multiscale_cbam: bool = True,
        use_hierarchy_cond: bool = True,
    ) -> None:
        super().__init__()
        self.num_organs = int(num_organs)
        self.num_subtypes = int(num_subtypes)
        self.use_multiscale_cbam = bool(use_multiscale_cbam)
        self.use_hierarchy_cond = bool(use_hierarchy_cond)

        organ_mask = build_organ_subtype_matrix(
            organ_to_subclasses, num_organs=self.num_organs, num_subtypes=self.num_subtypes
        )
        self.register_buffer("organ_subtype_mask", organ_mask)

        weights = models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.convnext_tiny(weights=weights)
        self.features = backbone.features

        if self.use_multiscale_cbam:
            self.proj3 = nn.Sequential(
                nn.Conv2d(384, 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.GELU(),
            )
            self.proj4 = nn.Sequential(
                nn.Conv2d(768, 256, kernel_size=1, bias=False),
                nn.BatchNorm2d(256),
                nn.GELU(),
            )
            self.fuse_conv = nn.Sequential(
                nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.GELU(),
            )
            self.cbam = CBAM(256, reduction=16, kernel_size=7)
            self.fuse = nn.Sequential(self.fuse_conv, self.cbam)
            self.last_conv_layer: nn.Module = self.cbam
            spatial_channels = 256
        else:
            self.proj3 = None
            self.proj4 = None
            self.fuse_conv = None
            self.cbam = None
            self.fuse = None
            self.last_conv_layer = self.features[7]
            spatial_channels = 768

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        pooled_dim = spatial_channels * 2
        self.pooled_dim = pooled_dim
        self.feat_norm = nn.LayerNorm(pooled_dim)
        self.drop = nn.Dropout(p=dropout)

        self.organ_head = nn.Sequential(
            nn.Linear(pooled_dim, 256),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, self.num_organs),
        )
        self.malignancy_head = nn.Sequential(
            nn.Linear(pooled_dim, 128),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(128, 1),
        )

        if self.use_hierarchy_cond:
            self.organ_cond_proj = nn.Sequential(
                nn.Linear(self.num_organs, 64),
                nn.GELU(),
            )
            subtype_in_dim = pooled_dim + 64
        else:
            self.organ_cond_proj = None
            subtype_in_dim = pooled_dim

        self.subtype_head = nn.Sequential(
            nn.Linear(subtype_in_dim, 256),
            nn.GELU(),
            nn.Dropout(p=dropout),
            nn.Linear(256, self.num_subtypes),
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract `spatial_features` `(B, C, H, W)` from the backbone + optional FPN/CBAM."""
        feat = x
        feat3: Optional[torch.Tensor] = None
        for idx, stage in enumerate(self.features):
            feat = stage(feat)
            if idx == 5:
                feat3 = feat
        feat4 = feat

        if self.use_multiscale_cbam:
            assert feat3 is not None
            p3 = self.proj3(feat3)
            p4 = self.proj4(feat4)
            p4_up = F.interpolate(
                p4,
                size=p3.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            spatial_features = self.fuse(p3 + p4_up)
        else:
            spatial_features = feat4

        return spatial_features

    def forward(
        self,
        x: torch.Tensor,
        return_dict: bool = True,
    ) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        spatial_features = self.forward_features(x)

        avg_vec = self.avg_pool(spatial_features).flatten(1)
        max_vec = self.max_pool(spatial_features).flatten(1)
        pooled = torch.cat([avg_vec, max_vec], dim=1)
        pooled = self.drop(self.feat_norm(pooled))

        organ_logits = self.organ_head(pooled)
        malignancy_logits = self.malignancy_head(pooled)

        if self.use_hierarchy_cond:
            organ_probs = F.softmax(organ_logits, dim=-1)
            organ_ctx = self.organ_cond_proj(organ_probs)
            subtype_in = torch.cat([pooled, organ_ctx], dim=1)
        else:
            subtype_in = pooled

        subtype_logits = self.subtype_head(subtype_in)

        if not return_dict:
            return subtype_logits

        return {
            "organ_logits": organ_logits,
            "subtype_logits": subtype_logits,
            "malignancy_logits": malignancy_logits,
            "spatial_features": spatial_features,
        }


class BaselineCNNWrapper(nn.Module):
    """
    Unified wrapper for standard CNN backbones (`resnet50`, `densenet121`, `efficientnet_v2_s`).

    Exposes `.last_conv_layer` and returns the exact same dict contract as `HierConvNeXtCBAM`.
    `organ_logits` are derived directly from `subtype_logits` via taxonomy log-sum-exp
    aggregation over `organ_to_subclasses` so flat baselines remain directly comparable.
    """

    SUPPORTED_BACKBONES = ("resnet50", "densenet121", "efficientnet_v2_s")

    def __init__(
        self,
        backbone_name: str,
        num_organs: int = 8,
        num_subtypes: int = 26,
        organ_to_subclasses: Optional[OrganMapType] = None,
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        name = backbone_name.strip().lower()
        if name not in self.SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone_name}'. Choose from {self.SUPPORTED_BACKBONES}."
            )

        self.backbone_name = name
        self.num_organs = int(num_organs)
        self.num_subtypes = int(num_subtypes)

        organ_mask = build_organ_subtype_matrix(
            organ_to_subclasses, num_organs=self.num_organs, num_subtypes=self.num_subtypes
        )
        self.register_buffer("organ_subtype_mask", organ_mask)

        if name == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = models.resnet50(weights=weights)
            feat_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
            self.backbone = backbone
            self.post_act: nn.Module = nn.Identity()
            self.last_conv_layer: nn.Module = self.backbone.layer4
        elif name == "densenet121":
            weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.densenet121(weights=weights)
            feat_dim = backbone.classifier.in_features
            backbone.classifier = nn.Identity()
            self.backbone = backbone
            self.post_act = nn.ReLU(inplace=False)
            self.last_conv_layer = self.post_act
        else:  # efficientnet_v2_s
            weights = models.EfficientNet_V2_S_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = models.efficientnet_v2_s(weights=weights)
            feat_dim = backbone.classifier[-1].in_features
            backbone.classifier = nn.Identity()
            self.backbone = backbone
            self.post_act = nn.Identity()
            self.last_conv_layer = self.backbone.features[-1]

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(p=dropout)
        self.subtype_head = nn.Linear(feat_dim, self.num_subtypes)
        self.malignancy_head = nn.Linear(feat_dim, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract final spatial feature map `(B, C, H, W)` before global pooling."""
        if self.backbone_name == "resnet50":
            x = self.backbone.conv1(x)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            x = self.backbone.layer1(x)
            x = self.backbone.layer2(x)
            x = self.backbone.layer3(x)
            spatial_features = self.backbone.layer4(x)
        elif self.backbone_name == "densenet121":
            spatial_features = self.post_act(self.backbone.features(x))
        else:
            spatial_features = self.backbone.features(x)
        return spatial_features

    def _aggregate_organ_logits(self, subtype_logits: torch.Tensor) -> torch.Tensor:
        """
        Compute log-probabilities per organ: `log(sum_{c in S_o} softmax(subtype_logits)[c])`.
        """
        mask = self.organ_subtype_mask.to(dtype=torch.bool, device=subtype_logits.device)
        masked_logits = subtype_logits.unsqueeze(1).masked_fill(~mask.unsqueeze(0), float("-inf"))
        total_log_z = torch.logsumexp(subtype_logits, dim=-1, keepdim=True)
        organ_logits = torch.logsumexp(masked_logits, dim=-1) - total_log_z
        return organ_logits

    def forward(
        self,
        x: torch.Tensor,
        return_dict: bool = True,
    ) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        spatial_features = self.forward_features(x)
        pooled = self.drop(self.pool(spatial_features).flatten(1))

        subtype_logits = self.subtype_head(pooled)
        malignancy_logits = self.malignancy_head(pooled)
        organ_logits = self._aggregate_organ_logits(subtype_logits)

        if not return_dict:
            return subtype_logits

        return {
            "organ_logits": organ_logits,
            "subtype_logits": subtype_logits,
            "malignancy_logits": malignancy_logits,
            "spatial_features": spatial_features,
        }


class HierarchicalConsistencyLoss(nn.Module):
    """
    Multi-task hierarchical pan-cancer loss with taxonomy KL consistency.

    Components:
        1. Focal Label-Smoothed Cross-Entropy on `subtype_logits`.
        2. Cross-Entropy on `organ_logits`.
        3. Binary Cross-Entropy with Logits on `malignancy_logits`.
        4. Taxonomy KL Consistency Loss: aggregates subtype softmax probabilities per
           organ (`sum_{c in S_o} p_sub(c)`) and minimizes `KL(p_sub_agg || softmax(organ_logits))`.
    """

    def __init__(
        self,
        organ_to_subclasses: Optional[OrganMapType] = None,
        label_smoothing: float = 0.05,
        lambda_organ: float = 0.35,
        lambda_mal: float = 0.20,
        lambda_kl: float = 0.25,
        focal_gamma: float = 1.5,
        num_organs: Optional[int] = None,
        num_subtypes: Optional[int] = None,
    ) -> None:
        super().__init__()
        inferred_organs, inferred_subtypes = _infer_taxonomy_dims(
            organ_to_subclasses, num_organs, num_subtypes
        )
        self.num_organs = inferred_organs
        self.num_subtypes = inferred_subtypes
        self.label_smoothing = float(label_smoothing)
        self.lambda_organ = float(lambda_organ)
        self.lambda_mal = float(lambda_mal)
        self.lambda_kl = float(lambda_kl)
        self.focal_gamma = float(focal_gamma)

        organ_mask = build_organ_subtype_matrix(
            organ_to_subclasses, num_organs=self.num_organs, num_subtypes=self.num_subtypes
        )
        self.register_buffer("organ_subtype_mask", organ_mask)
        self.last_components: Dict[str, float] = {}

    def _focal_label_smoothed_ce(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        one_hot = F.one_hot(targets.long(), num_classes=num_classes).to(dtype=logits.dtype)
        eps = self.label_smoothing
        smoothed_targets = one_hot * (1.0 - eps) + (eps / float(num_classes))

        ce_per_sample = -(smoothed_targets * log_probs).sum(dim=-1)
        p_t = probs.gather(1, targets.long().unsqueeze(1)).squeeze(1)
        focal_weight = (1.0 - p_t).clamp(min=1e-6).pow(self.focal_gamma)
        return (focal_weight * ce_per_sample).mean()

    def _taxonomy_kl_loss(
        self,
        subtype_logits: torch.Tensor,
        organ_logits: torch.Tensor,
    ) -> torch.Tensor:
        p_sub = F.softmax(subtype_logits, dim=-1)
        mask = self.organ_subtype_mask.to(dtype=p_sub.dtype, device=p_sub.device)
        p_sub_agg = torch.matmul(p_sub, mask.t()).clamp(min=1e-7)
        p_sub_agg = p_sub_agg / p_sub_agg.sum(dim=-1, keepdim=True).clamp(min=1e-7)

        log_p_organ = F.log_softmax(organ_logits, dim=-1)
        kl = (p_sub_agg * (torch.log(p_sub_agg) - log_p_organ)).sum(dim=-1).mean()
        return kl

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        subtype_targets: Optional[Union[torch.Tensor, Dict[str, torch.Tensor]]] = None,
        organ_targets: Optional[torch.Tensor] = None,
        malignancy_targets: Optional[torch.Tensor] = None,
        *,
        targets: Optional[Dict[str, torch.Tensor]] = None,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, float]]]:
        """
        Compute the combined hierarchical consistency loss.

        Supports either:
            - `criterion(outputs, subtype_targets, organ_targets, malignancy_targets)`
            - `criterion(outputs, targets_dict)` or `criterion(outputs, targets=targets_dict)`
        """
        if targets is not None:
            target_dict = targets
        elif isinstance(subtype_targets, dict):
            target_dict = subtype_targets
        else:
            target_dict = None

        if target_dict is not None:
            sub_y = target_dict.get("subtype", target_dict.get("subtype_targets", target_dict.get("subtype_label")))
            org_y = target_dict.get("organ", target_dict.get("organ_targets", target_dict.get("organ_label")))
            mal_y = target_dict.get("malignancy", target_dict.get("malignancy_targets", target_dict.get("malignancy_label")))
        else:
            sub_y = subtype_targets
            org_y = organ_targets
            mal_y = malignancy_targets

        if sub_y is None or org_y is None or mal_y is None:
            raise ValueError(
                "subtype_targets, organ_targets, and malignancy_targets must all be provided."
            )

        subtype_logits = outputs["subtype_logits"]
        organ_logits = outputs["organ_logits"]
        malignancy_logits = outputs["malignancy_logits"]

        loss_subtype = self._focal_label_smoothed_ce(subtype_logits, sub_y)
        loss_organ = F.cross_entropy(organ_logits, org_y.long())

        mal_targets = mal_y.to(dtype=malignancy_logits.dtype, device=malignancy_logits.device)
        if mal_targets.ndim == 1:
            mal_targets = mal_targets.unsqueeze(1)
        loss_mal = F.binary_cross_entropy_with_logits(malignancy_logits, mal_targets)

        loss_kl = self._taxonomy_kl_loss(subtype_logits, organ_logits)

        total_loss = (
            loss_subtype
            + self.lambda_organ * loss_organ
            + self.lambda_mal * loss_mal
            + self.lambda_kl * loss_kl
        )

        components = {
            "total": float(total_loss.detach().item()),
            "subtype_focal_ce": float(loss_subtype.detach().item()),
            "organ_ce": float(loss_organ.detach().item()),
            "malignancy_bce": float(loss_mal.detach().item()),
            "taxonomy_kl": float(loss_kl.detach().item()),
        }
        self.last_components = components

        if return_components:
            return total_loss, components
        return total_loss


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA is required for verification on RTX 5060."
    device = torch.device("cuda")
    print(f"Running models_cnn.py verification on {torch.cuda.get_device_name(0)}")

    torch.manual_seed(42)
    dummy_organ_to_subclasses = {
        0: [0, 1, 2],
        1: [3, 4, 5],
        2: [6, 7, 8, 9],
        3: [10, 11, 12],
        4: [13, 14, 15],
        5: [16, 17, 18, 19],
        6: [20, 21, 22],
        7: [23, 24, 25],
    }

    x = torch.randn(2, 3, 224, 224, device=device)
    sub_y = torch.tensor([1, 17], dtype=torch.long, device=device)
    org_y = torch.tensor([0, 5], dtype=torch.long, device=device)
    mal_y = torch.tensor([0.0, 1.0], dtype=torch.float32, device=device)

    criterion = HierarchicalConsistencyLoss(
        organ_to_subclasses=dummy_organ_to_subclasses,
        label_smoothing=0.05,
        lambda_organ=0.35,
        lambda_mal=0.20,
        lambda_kl=0.25,
        focal_gamma=1.5,
    ).to(device)

    ablation_configs = [
        ("FlatConvNeXt", False, False, True, (2, 768, 7, 7)),
        ("MultiScaleCBAM", True, False, False, (2, 256, 14, 14)),
        ("FullHierConvNeXtCBAM", True, True, False, (2, 256, 14, 14)),
    ]

    for name, ms_cbam, hier_cond, use_pretrained, expected_spatial_shape in ablation_configs:
        model = HierConvNeXtCBAM(
            num_organs=8,
            num_subtypes=26,
            organ_to_subclasses=dummy_organ_to_subclasses,
            pretrained=use_pretrained,
            dropout=0.3,
            use_multiscale_cbam=ms_cbam,
            use_hierarchy_cond=hier_cond,
        ).to(device)
        model.train()

        hook_acts = []
        handle = model.last_conv_layer.register_forward_hook(
            lambda _mod, _inp, out: hook_acts.append(out.shape)
        )
        out = model(x, return_dict=True)
        handle.remove()

        assert out["organ_logits"].shape == (2, 8), f"{name}: bad organ_logits shape"
        assert out["subtype_logits"].shape == (2, 26), f"{name}: bad subtype_logits shape"
        assert out["malignancy_logits"].shape == (2, 1), f"{name}: bad malignancy_logits shape"
        assert out["spatial_features"].shape == expected_spatial_shape, (
            f"{name}: expected spatial {expected_spatial_shape}, got {out['spatial_features'].shape}"
        )
        assert hook_acts and tuple(hook_acts[0]) == expected_spatial_shape, (
            f"{name}: hook shape mismatch {hook_acts}"
        )

        raw_sub = model(x, return_dict=False)
        assert raw_sub.shape == (2, 26)

        model.zero_grad(set_to_none=True)
        loss, comps = criterion(out, sub_y, org_y, mal_y, return_components=True)
        loss.backward()

        missing_grads = [
            n for n, p in model.named_parameters() if p.requires_grad and p.grad is None
        ]
        non_finite = [
            n
            for n, p in model.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not missing_grads, f"{name}: missing grads for {missing_grads[:5]}"
        assert not non_finite, f"{name}: non-finite grads for {non_finite[:5]}"

        n_params = sum(p.numel() for p in model.parameters())
        print(
            f"[PASS] {name} (pretrained={use_pretrained}, params={n_params:,}): "
            f"spatial={tuple(out['spatial_features'].shape)}, "
            f"loss={comps['total']:.4f} "
            f"(sub={comps['subtype_focal_ce']:.4f}, org={comps['organ_ce']:.4f}, "
            f"mal={comps['malignancy_bce']:.4f}, kl={comps['taxonomy_kl']:.4f})"
        )

    for backbone_name in BaselineCNNWrapper.SUPPORTED_BACKBONES:
        base_model = BaselineCNNWrapper(
            backbone_name=backbone_name,
            num_organs=8,
            num_subtypes=26,
            organ_to_subclasses=dummy_organ_to_subclasses,
            pretrained=False,
            dropout=0.3,
        ).to(device)
        base_model.train()

        hook_acts = []
        handle = base_model.last_conv_layer.register_forward_hook(
            lambda _mod, _inp, out: hook_acts.append(out.shape)
        )
        out = base_model(x, return_dict=True)
        handle.remove()

        assert out["organ_logits"].shape == (2, 8)
        assert out["subtype_logits"].shape == (2, 26)
        assert out["malignancy_logits"].shape == (2, 1)
        assert out["spatial_features"].ndim == 4
        assert tuple(hook_acts[0]) == tuple(out["spatial_features"].shape)

        base_model.zero_grad(set_to_none=True)
        loss, comps = criterion(out, sub_y, org_y, mal_y, return_components=True)
        loss.backward()

        missing_grads = [
            n for n, p in base_model.named_parameters() if p.requires_grad and p.grad is None
        ]
        non_finite = [
            n
            for n, p in base_model.named_parameters()
            if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        assert not missing_grads, f"{backbone_name}: missing grads for {missing_grads[:5]}"
        assert not non_finite, f"{backbone_name}: non-finite grads for {non_finite[:5]}"

        n_params = sum(p.numel() for p in base_model.parameters())
        print(
            f"[PASS] BaselineCNNWrapper({backbone_name}, params={n_params:,}): "
            f"spatial={tuple(out['spatial_features'].shape)}, "
            f"loss={comps['total']:.4f} (kl={comps['taxonomy_kl']:.6f})"
        )

    print("All models_cnn.py checks passed successfully.")
