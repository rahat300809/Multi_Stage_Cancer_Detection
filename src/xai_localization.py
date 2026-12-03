"""Explainable AI (XAI) cancer localization, ROI marking, and faithfulness metrics.

Pure PyTorch + OpenCV + NumPy + Matplotlib + PIL implementation (no pytorch_grad_cam).
Supports unified multi-task models returning:
    {"subtype_logits", "organ_logits", "malignancy_logits", "spatial_features"}
as well as arbitrary nn.Module target layers via forward/tensor hooks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F


ImageInput = Union[str, Path, Image.Image, np.ndarray]
ModelInput = Union[nn.Module, Sequence[nn.Module]]


def _normalize_cam_batch(cam: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Min-max normalize a 3D CAM tensor (B, H, W) to [0, 1] per sample."""
    b = cam.shape[0]
    flat = cam.view(b, -1)
    c_min = flat.min(dim=1, keepdim=True)[0].view(b, 1, 1)
    c_max = flat.max(dim=1, keepdim=True)[0].view(b, 1, 1)
    denom = c_max - c_min
    norm = torch.where(
        denom > eps,
        (cam - c_min) / (denom + eps),
        torch.zeros_like(cam),
    )
    return norm.clamp(0.0, 1.0)


class MultiScaleCAMFusion:
    """Blends Grad-CAM++ and LayerCAM maps across one or multiple spatial scales.

    Combining second/third-order global channel weighting (Grad-CAM++) with
    spatially localized positive gradient weighting (LayerCAM) yields sharper
    tumor boundaries while preserving global semantic localization.
    """

    def __init__(
        self,
        gradcam_pp_weight: float = 0.60,
        layercam_weight: float = 0.40,
        scale_weights: Optional[Sequence[float]] = None,
    ) -> None:
        total = gradcam_pp_weight + layercam_weight
        if total <= 0:
            raise ValueError("Sum of gradcam_pp_weight and layercam_weight must be positive.")
        self.gradcam_pp_weight = gradcam_pp_weight / total
        self.layercam_weight = layercam_weight / total
        self.scale_weights = list(scale_weights) if scale_weights is not None else None

    def fuse_pair(
        self,
        gradcam_pp: torch.Tensor,
        layercam: torch.Tensor,
    ) -> torch.Tensor:
        """Blend normalized Grad-CAM++ and LayerCAM tensors of shape (B, H, W)."""
        if gradcam_pp.shape != layercam.shape:
            layercam = F.interpolate(
                layercam.unsqueeze(1),
                size=gradcam_pp.shape[-2:],
                mode="bicubic",
                align_corners=False,
            ).squeeze(1)
        blended = (
            self.gradcam_pp_weight * _normalize_cam_batch(gradcam_pp)
            + self.layercam_weight * _normalize_cam_batch(layercam)
        )
        return _normalize_cam_batch(blended)

    def fuse_multiscale(
        self,
        cam_maps: Sequence[torch.Tensor],
        target_size: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        """Upsample and fuse a sequence of (B, H_i, W_i) CAM maps to a common resolution."""
        if not cam_maps:
            raise ValueError("cam_maps must contain at least one CAM tensor.")
        if len(cam_maps) == 1:
            cam = _normalize_cam_batch(cam_maps[0])
            if target_size is not None and cam.shape[-2:] != target_size:
                cam = F.interpolate(
                    cam.unsqueeze(1),
                    size=target_size,
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(1)
                cam = _normalize_cam_batch(cam)
            return cam

        if target_size is None:
            max_h = max(c.shape[-2] for c in cam_maps)
            max_w = max(c.shape[-1] for c in cam_maps)
            target_size = (max_h, max_w)

        if self.scale_weights is not None and len(self.scale_weights) == len(cam_maps):
            w_raw = np.asarray(self.scale_weights, dtype=np.float32)
            weights = (w_raw / max(float(w_raw.sum()), 1e-8)).tolist()
        else:
            weights = [1.0 / len(cam_maps)] * len(cam_maps)

        acc = None
        for cam, w in zip(cam_maps, weights):
            c_norm = _normalize_cam_batch(cam)
            if c_norm.shape[-2:] != target_size:
                c_norm = F.interpolate(
                    c_norm.unsqueeze(1),
                    size=target_size,
                    mode="bicubic",
                    align_corners=False,
                ).squeeze(1)
                c_norm = _normalize_cam_batch(c_norm)
            term = w * c_norm
            acc = term if acc is None else acc + term
        return _normalize_cam_batch(acc)


class MultiLayerGradCAMPlusPlus:
    """Computes Standard Grad-CAM, Grad-CAM++, LayerCAM, and MultiScaleCAMFusion.

    Works seamlessly with:
      1) Models returning the unified dict:
         {"subtype_logits", "organ_logits", "malignancy_logits", "spatial_features"}
         when `target_layer=None` (hooks directly onto `spatial_features`).
      2) Any PyTorch model given an explicit `target_layer` (single `nn.Module` or
         list of `nn.Module`s) via forward hooks + tensor gradient hooks.
    """

    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[Union[nn.Module, Sequence[nn.Module]]] = None,
        head: str = "subtype_logits",
        fusion: Optional[MultiScaleCAMFusion] = None,
    ) -> None:
        self.model = model
        self.head = head
        self.fusion = fusion or MultiScaleCAMFusion()
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._layer_acts: List[Optional[torch.Tensor]] = []
        self._layer_grads: List[Optional[torch.Tensor]] = []
        self._dict_acts: List[torch.Tensor] = []
        self._dict_grads: List[Optional[torch.Tensor]] = []

        if target_layer is None:
            self.target_layers: List[nn.Module] = []
        elif isinstance(target_layer, nn.Module):
            self.target_layers = [target_layer]
        else:
            self.target_layers = list(target_layer)

        self._register_layer_hooks()

    def _register_layer_hooks(self) -> None:
        self.remove_hooks()
        self._layer_acts = [None] * len(self.target_layers)
        self._layer_grads = [None] * len(self.target_layers)

        for idx, layer in enumerate(self.target_layers):
            def _make_fwd_hook(layer_idx: int) -> Callable:
                def _fwd_hook(_module: nn.Module, _inp: Any, out: Any) -> None:
                    tensor = out[0] if isinstance(out, (tuple, list)) else out
                    if not isinstance(tensor, torch.Tensor):
                        return
                    self._layer_acts[layer_idx] = tensor
                    if tensor.requires_grad:
                        def _grad_hook(grad: torch.Tensor) -> None:
                            self._layer_grads[layer_idx] = grad
                        tensor.register_hook(_grad_hook)
                return _fwd_hook

            self._handles.append(layer.register_forward_hook(_make_fwd_hook(idx)))

    def remove_hooks(self) -> None:
        """Detach all registered forward hooks."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "MultiLayerGradCAMPlusPlus":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove_hooks()

    def __del__(self) -> None:
        try:
            self.remove_hooks()
        except Exception:
            pass

    @staticmethod
    def _compute_single_layer_cams(
        acts: torch.Tensor,
        grads: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Standard Grad-CAM, Grad-CAM++, and LayerCAM for one feature tensor."""
        # Standard Grad-CAM: global average pooled gradients
        weights_gc = grads.mean(dim=(2, 3), keepdim=True)
        gradcam = F.relu((weights_gc * acts).sum(dim=1))

        # Grad-CAM++: second/third-order pixel-wise alpha weighting
        grad_2 = grads.pow(2)
        grad_3 = grads.pow(3)
        # Clamp negative activations (e.g., LayerNorm/GELU backbones) in denominator sum
        # so 2*g^2 + sum(A)*g^3 remains positive and exact for ReLU backbones.
        sum_acts = acts.clamp_min(0.0).sum(dim=(2, 3), keepdim=True)
        denom = 2.0 * grad_2 + sum_acts * grad_3
        alpha = torch.where(
            denom > 1e-7,
            grad_2 / (denom + 1e-7),
            torch.zeros_like(grad_2),
        )
        weights_pp = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
        gradcam_pp = F.relu((weights_pp * acts).sum(dim=1))

        # LayerCAM: spatially weighted positive gradients
        layercam = F.relu((F.relu(grads) * acts).sum(dim=1))

        return (
            _normalize_cam_batch(gradcam),
            _normalize_cam_batch(gradcam_pp),
            _normalize_cam_batch(layercam),
        )

    def _extract_logits(
        self,
        outputs: Union[Dict[str, torch.Tensor], torch.Tensor],
        head: str,
    ) -> torch.Tensor:
        if isinstance(outputs, dict):
            if head not in outputs:
                raise KeyError(
                    f"Head '{head}' not found in model outputs: {list(outputs.keys())}"
                )
            return outputs[head]
        if isinstance(outputs, torch.Tensor):
            return outputs
        raise TypeError(f"Unsupported model output type: {type(outputs)}")

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
        head: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate Grad-CAM, Grad-CAM++, LayerCAM, and MultiScale fused CAMs.

        Args:
            input_tensor: Input tensor of shape (B, C, H, W) or (C, H, W).
            target_class: Class index/indices to explain. If None, uses argmax.
            head: Output dict key to explain (defaults to self.head).

        Returns:
            Dict containing numpy CAM arrays of shape (B, H_f, W_f):
            ``gradcam``, ``gradcam_pp``, ``layercam``, ``fused``,
            plus ``logits`` (Tensor detached) and ``target_class`` (Tensor).
        """
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)
        if input_tensor.dim() != 4:
            raise ValueError(f"Expected 4D tensor (B, C, H, W), got {tuple(input_tensor.shape)}")

        active_head = head or self.head
        was_training = self.model.training
        self.model.eval()

        # Ensure gradient flow even if backbone parameters are frozen
        x = input_tensor.detach().clone().requires_grad_(True)
        self._dict_acts.clear()
        self._dict_grads.clear()
        for i in range(len(self._layer_acts)):
            self._layer_acts[i] = None
            self._layer_grads[i] = None

        with torch.enable_grad():
            outputs = self.model(x)
            logits = self._extract_logits(outputs, active_head)

            if not self.target_layers:
                if not isinstance(outputs, dict) or "spatial_features" not in outputs:
                    raise ValueError(
                        "When target_layer is None, model must return a dict containing 'spatial_features'."
                    )
                sf = outputs["spatial_features"]
                sf_list = list(sf) if isinstance(sf, (tuple, list)) else [sf]
                self._dict_acts = sf_list
                self._dict_grads = [None] * len(sf_list)
                for idx, feat in enumerate(sf_list):
                    if not feat.requires_grad:
                        raise RuntimeError(
                            "spatial_features does not require grad; check forward pass."
                        )
                    def _make_sf_hook(sf_idx: int) -> Callable:
                        def _sf_hook(grad: torch.Tensor) -> None:
                            self._dict_grads[sf_idx] = grad
                        return _sf_hook
                    feat.register_hook(_make_sf_hook(idx))

            batch_size = logits.shape[0]
            if target_class is None:
                if logits.shape[1] == 1:
                    target_idx = torch.zeros(batch_size, dtype=torch.long, device=logits.device)
                else:
                    target_idx = logits.argmax(dim=1)
            elif isinstance(target_class, int):
                target_idx = torch.full((batch_size,), target_class, dtype=torch.long, device=logits.device)
            elif isinstance(target_class, torch.Tensor):
                target_idx = target_class.to(device=logits.device, dtype=torch.long).view(-1)
            else:
                target_idx = torch.tensor(list(target_class), dtype=torch.long, device=logits.device)

            if logits.shape[1] == 1:
                score = logits[:, 0].sum()
            else:
                score = logits.gather(1, target_idx.unsqueeze(1)).sum()

            self.model.zero_grad(set_to_none=True)
            score.backward(retain_graph=False)

        if was_training:
            self.model.train()

        acts_list = self._layer_acts if self.target_layers else self._dict_acts
        grads_list = self._layer_grads if self.target_layers else self._dict_grads

        valid_pairs = [
            (a.detach(), g.detach())
            for a, g in zip(acts_list, grads_list)
            if a is not None and g is not None
        ]
        if not valid_pairs:
            raise RuntimeError(
                "No activations/gradients captured. Verify target_layer or spatial_features is in the compute graph."
            )

        gc_maps, pp_maps, lc_maps, fused_maps = [], [], [], []
        for acts, grads in valid_pairs:
            gc, pp, lc = self._compute_single_layer_cams(acts, grads)
            fused = self.fusion.fuse_pair(pp, lc)
            gc_maps.append(gc)
            pp_maps.append(pp)
            lc_maps.append(lc)
            fused_maps.append(fused)

        gc_out = self.fusion.fuse_multiscale(gc_maps)
        pp_out = self.fusion.fuse_multiscale(pp_maps)
        lc_out = self.fusion.fuse_multiscale(lc_maps)
        fused_out = self.fusion.fuse_multiscale(fused_maps)

        return {
            "gradcam": gc_out.cpu().numpy(),
            "gradcam_pp": pp_out.cpu().numpy(),
            "layercam": lc_out.cpu().numpy(),
            "fused": fused_out.cpu().numpy(),
            "logits": logits.detach(),
            "target_class": target_idx.detach(),
        }

    def __call__(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[Union[int, Sequence[int], torch.Tensor]] = None,
        mode: str = "fused",
        head: Optional[str] = None,
    ) -> np.ndarray:
        """Convenience wrapper returning the selected CAM numpy array."""
        result = self.generate(input_tensor, target_class=target_class, head=head)
        if mode not in ("gradcam", "gradcam_pp", "layercam", "fused"):
            raise ValueError(f"Unsupported CAM mode '{mode}'.")
        cam = result[mode]
        return cam[0] if input_tensor.dim() == 3 else cam


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 10,
    gap_len: int = 6,
) -> None:
    """Draw a dashed rectangle with solid corner brackets on an RGB uint8 image."""
    x1, y1 = pt1
    x2, y2 = pt2
    edges = [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]
    stride = max(2, dash_len + gap_len)
    for (sx, sy), (ex, ey) in edges:
        length = int(np.hypot(ex - sx, ey - sy))
        if length == 0:
            continue
        dx = (ex - sx) / length
        dy = (ey - sy) / length
        for dist in range(0, length, stride):
            seg_end = min(dist + dash_len, length)
            p_start = (int(round(sx + dx * dist)), int(round(sy + dy * dist)))
            p_end = (int(round(sx + dx * seg_end)), int(round(sy + dy * seg_end)))
            cv2.line(img, p_start, p_end, color, thickness, lineType=cv2.LINE_AA)


def _draw_label_pill(
    img: np.ndarray,
    text: str,
    anchor_xy: Tuple[int, int],
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.45,
) -> None:
    """Draw a filled rounded-look text pill inside image bounds."""
    h_img, w_img = img.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = max(1, int(round(font_scale * 2.5)))
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 6, 4

    x0 = max(2, min(anchor_xy[0], w_img - tw - 2 * pad_x - 2))
    y_top = anchor_xy[1] - th - 2 * pad_y - 2
    if y_top < 2:
        y_top = min(anchor_xy[1] + 4, h_img - th - 2 * pad_y - 2)
    y_bot = y_top + th + 2 * pad_y

    cv2.rectangle(img, (x0, y_top), (x0 + tw + 2 * pad_x, y_bot), bg_color, -1)
    cv2.putText(
        img,
        text,
        (x0 + pad_x, y_bot - pad_y - baseline // 2 + 1),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def mark_cancer_regions(
    image_rgb_uint8: np.ndarray,
    cam_map: np.ndarray,
    is_malignant_pred: bool,
    conf_threshold: float = 0.55,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Segment high-activation tumor/attention ROIs and render clinical markings.

    Steps:
      1. Bicubic upsampling of `cam_map` to image size `(H, W)` + scaled Gaussian smoothing.
      2. Hybrid Otsu + percentile thresholding + morphological closing/opening.
      3. Contour extraction & noise filtering (`area >= 1%` of total image area).
      4. Clinical annotation overlay:
         - Malignant: bold red/amber contours, translucent lesion highlight,
           dashed bounding box labeled "SUSPECTED CANCER ROI", and peak crosshair.
         - Benign/Normal: subtle green-teal attention contour labeled
           "BENIGN / NORMAL REFERENCE" and peak crosshair.

    Returns:
        (annotated_rgb, roi_dict)
    """
    img = np.asarray(image_rgb_uint8)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.dtype != np.uint8:
        scale = 255.0 if img.max() <= 1.0 else 1.0
        img = np.clip(img * scale, 0, 255).astype(np.uint8)
    annotated = img.copy()
    h, w = annotated.shape[:2]

    cam = np.asarray(cam_map, dtype=np.float32)
    if cam.ndim == 3:
        cam = cam.squeeze()
    c_min, c_max = float(cam.min()), float(cam.max())
    if c_max - c_min > 1e-8:
        cam = (cam - c_min) / (c_max - c_min)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    cam_up = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC)
    cam_up = np.clip(cam_up, 0.0, 1.0)

    sigma = max(1.5, 0.015 * min(h, w))
    ksize = int(2 * round(3.0 * sigma) + 1)
    ksize = max(3, ksize | 1)
    cam_smooth = cv2.GaussianBlur(cam_up, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    s_max = float(cam_smooth.max())
    if s_max > 1e-8:
        cam_smooth = (cam_smooth - float(cam_smooth.min())) / (s_max - float(cam_smooth.min()) + 1e-8)

    # Peak focus coordinates (x, y)
    peak_y, peak_x = np.unravel_index(int(np.argmax(cam_smooth)), cam_smooth.shape)
    peak_xy = (int(peak_x), int(peak_y))
    peak_val = float(cam_smooth[peak_y, peak_x])

    # Hybrid Otsu + Percentile thresholding
    cam_u8 = np.clip(cam_smooth * 255.0, 0, 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(cam_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_norm = float(otsu_val) / 255.0
    perc_q = 80.0 if is_malignant_pred else 84.0
    perc_norm = float(np.percentile(cam_smooth, perc_q))
    hybrid_thr = float(
        np.clip(0.45 * otsu_norm + 0.40 * perc_norm + 0.15 * float(conf_threshold), 0.25, 0.90)
    )

    if s_max <= 1e-6:
        raw_mask = np.zeros((h, w), dtype=np.uint8)
    else:
        raw_mask = (cam_smooth >= hybrid_thr).astype(np.uint8) * 255

    morph_k = max(3, int(round(0.02 * min(h, w))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    closed_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
    clean_mask = cv2.morphologyEx(closed_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.01 * float(h * w)
    kept_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    roi_mask = np.zeros((h, w), dtype=np.uint8)
    if kept_contours:
        cv2.drawContours(roi_mask, kept_contours, -1, 255, thickness=-1)

    bboxes: List[Tuple[int, int, int, int]] = []
    for c in sorted(kept_contours, key=cv2.contourArea, reverse=True):
        bx, by, bw, bh = cv2.boundingRect(c)
        bboxes.append((int(bx), int(by), int(bw), int(bh)))

    roi_pixels = int((roi_mask > 0).sum())
    lesion_area_pct = 100.0 * float(roi_pixels) / float(h * w)
    if roi_pixels > 0:
        mean_cam_intensity = float(cam_smooth[roi_mask > 0].mean())
    else:
        mean_cam_intensity = float(cam_smooth.mean())

    # Render clinical markings
    line_thick = max(2, int(round(min(h, w) / 140.0)))
    font_scale = max(0.32, min(0.60, min(h, w) / 560.0))

    if is_malignant_pred:
        fill_color = np.array([239, 68, 68], dtype=np.float32)    # Crimson highlight
        outer_color = (220, 38, 38)                               # Bold red
        inner_color = (251, 191, 36)                              # Amber accent
        box_color = (245, 158, 11)                                # Amber-gold box
        label_text = "SUSPECTED CANCER ROI"
        alpha = 0.28
    else:
        fill_color = np.array([20, 184, 166], dtype=np.float32)   # Subtle teal
        outer_color = (16, 185, 129)                              # Green-teal contour
        inner_color = (45, 212, 191)                              # Soft teal
        box_color = (16, 185, 129)
        label_text = "BENIGN / NORMAL REFERENCE"
        alpha = 0.14

    if roi_pixels > 0:
        mask_bool = roi_mask > 0
        blended = annotated.astype(np.float32)
        blended[mask_bool] = (1.0 - alpha) * blended[mask_bool] + alpha * fill_color
        annotated = np.clip(blended, 0, 255).astype(np.uint8)

        cv2.drawContours(annotated, kept_contours, -1, outer_color, line_thick + 1, cv2.LINE_AA)
        cv2.drawContours(annotated, kept_contours, -1, inner_color, max(1, line_thick - 1), cv2.LINE_AA)

        for idx, (bx, by, bw, bh) in enumerate(bboxes):
            _draw_dashed_rect(
                annotated,
                (bx, by),
                (bx + bw, by + bh),
                box_color,
                thickness=line_thick,
                dash_len=max(6, min(h, w) // 25),
                gap_len=max(4, min(h, w) // 40),
            )
            if idx == 0:
                _draw_label_pill(
                    annotated,
                    label_text,
                    (bx, by),
                    bg_color=outer_color,
                    font_scale=font_scale,
                )
    else:
        _draw_label_pill(
            annotated,
            label_text,
            (8, 28),
            bg_color=outer_color,
            font_scale=font_scale,
        )

    # Peak activation crosshair
    ch_radius = max(7, int(round(min(h, w) * 0.032)))
    ch_arm = int(round(ch_radius * 1.65))
    cx, cy = peak_xy
    cv2.circle(annotated, (cx, cy), ch_radius, (255, 255, 255), max(1, line_thick), cv2.LINE_AA)
    cv2.circle(annotated, (cx, cy), max(2, ch_radius // 3), outer_color, -1, cv2.LINE_AA)
    cv2.line(annotated, (cx - ch_arm, cy), (cx + ch_arm, cy), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(annotated, (cx, cy - ch_arm), (cx, cy + ch_arm), (255, 255, 255), 1, cv2.LINE_AA)

    roi_dict: Dict[str, Any] = {
        "bboxes": bboxes,
        "lesion_area_pct": round(lesion_area_pct, 3),
        "peak_xy": peak_xy,
        "mean_cam_intensity": round(mean_cam_intensity, 4),
        "peak_cam_intensity": round(peak_val, 4),
        "threshold_used": round(hybrid_thr, 4),
        "num_regions": len(bboxes),
    }
    return annotated, roi_dict


def _load_rgb_image(image_input: ImageInput) -> Tuple[Image.Image, np.ndarray]:
    """Load file path, PIL.Image, or ndarray into (PIL.Image RGB, RGB uint8 ndarray)."""
    if isinstance(image_input, (str, Path)):
        pil_img = Image.open(image_input).convert("RGB")
        arr = np.asarray(pil_img, dtype=np.uint8)
        return pil_img, arr
    if isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
        arr = np.asarray(pil_img, dtype=np.uint8)
        return pil_img, arr
    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = arr[:, :, :3]
        if arr.dtype != np.uint8:
            scale = 255.0 if arr.max() <= 1.0 else 1.0
            arr = np.clip(arr * scale, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")
        return pil_img, arr
    raise TypeError(f"Unsupported image_input type: {type(image_input)}")


def _resolve_temperature(
    temperatures: Optional[Union[float, Sequence[float], Dict[str, float], Sequence[Dict[str, float]]]],
    model_idx: int,
    head: str,
) -> float:
    """Resolve temperature scalar for a given model index and output head."""
    if temperatures is None:
        return 1.0
    if isinstance(temperatures, (int, float)):
        return max(float(temperatures), 1e-4)
    if isinstance(temperatures, dict):
        return max(float(temperatures.get(head, 1.0)), 1e-4)
    item = temperatures[model_idx]
    if isinstance(item, dict):
        return max(float(item.get(head, 1.0)), 1e-4)
    return max(float(item), 1e-4)


def _apply_4view_tta(x: torch.Tensor) -> List[torch.Tensor]:
    """Generate 4 geometric views: original, H-flip, V-flip, HV-flip."""
    return [
        x,
        torch.flip(x, dims=[-1]),
        torch.flip(x, dims=[-2]),
        torch.flip(x, dims=[-2, -1]),
    ]


def _render_diagnostic_panel(
    original_rgb: np.ndarray,
    cam_map: np.ndarray,
    annotated_rgb: np.ndarray,
    report: Dict[str, Any],
    top5_predictions: List[Dict[str, Any]],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Build a 4-panel publication-grade diagnostic figure at 300 DPI."""
    h, w = original_rgb.shape[:2]
    cam_resized = cv2.resize(np.asarray(cam_map, dtype=np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap_rgb = (plt.get_cmap("inferno")(cam_resized)[:, :, :3] * 255.0).astype(np.uint8)
    cam_overlay = np.clip(
        0.48 * original_rgb.astype(np.float32) + 0.52 * heatmap_rgb.astype(np.float32),
        0,
        255,
    ).astype(np.uint8)

    fig = plt.figure(figsize=(14.0, 10.2), dpi=300, facecolor="#FFFFFF")
    outer_gs = gridspec.GridSpec(
        2, 2, figure=fig, width_ratios=[1.0, 1.15], wspace=0.14, hspace=0.24
    )

    # Panel A: Original Image
    ax1 = fig.add_subplot(outer_gs[0, 0])
    ax1.imshow(original_rgb)
    ax1.set_title("(A) Original Clinical / Pathology Image", fontsize=11.5, fontweight="bold", pad=8)
    ax1.axis("off")

    # Panel B: Grad-CAM++ Heatmap
    ax2 = fig.add_subplot(outer_gs[0, 1])
    ax2.imshow(cam_overlay)
    sm = plt.cm.ScalarMappable(cmap="inferno", norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.044, pad=0.03)
    cbar.set_label("Normalized CAM Activation", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    ax2.set_title("(B) Multi-Scale Grad-CAM++ Attention Map", fontsize=11.5, fontweight="bold", pad=8)
    ax2.axis("off")

    # Panel C: Marked Cancer ROI & Bounding Box
    ax3 = fig.add_subplot(outer_gs[1, 0])
    ax3.imshow(annotated_rgb)
    ax3.set_title("(C) Marked Cancer ROI & Bounding Box", fontsize=11.5, fontweight="bold", pad=8)
    ax3.axis("off")

    # Panel D: Clinical AI Report + Top-5 Probabilities Bar Chart
    inner_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer_gs[1, 1], height_ratios=[1.15, 1.0], hspace=0.22
    )
    ax_card = fig.add_subplot(inner_gs[0])
    ax_card.axis("off")
    ax_card.set_title("(D) Clinical AI Report & Top-5 Subclass Probabilities", fontsize=11.5, fontweight="bold", pad=8)

    is_ood = bool(report.get("is_ood", False))
    is_mal = report["clinical_status"].startswith("Malignant")
    if is_ood:
        status_bg = "#FEF3C7"
        status_fg = "#92400E"
        border_col = "#D97706"
    else:
        status_bg = "#FEE2E2" if is_mal else "#CCFBF1"
        status_fg = "#991B1B" if is_mal else "#115E59"
        border_col = "#DC2626" if is_mal else "#0D9488"

    card_box = plt.Rectangle(
        (0.01, 0.04), 0.98, 0.92, transform=ax_card.transAxes,
        facecolor="#F8FAFC", edgecolor=border_col, linewidth=1.6, clip_on=False,
    )
    ax_card.add_patch(card_box)

    ax_card.text(
        0.04, 0.84, f"STATUS: {report['clinical_status'].upper()}",
        transform=ax_card.transAxes, fontsize=10.0 if is_ood else 10.5, fontweight="bold",
        color=status_fg,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=status_bg, edgecolor=border_col, lw=1.0),
    )
    roi = report["roi_info"]
    if is_ood:
        lines = [
            f"OOD Gate Triggered   : Not a supported medical scan",
            f"Organ Confidence     : {report['organ_confidence'] * 100:.1f}% (min 60.0%)",
            f"Top Subclass Conf    : {report['subclass_confidence'] * 100:.1f}% (min 35.0%)",
            f"Normalized Entropy   : {report.get('norm_entropy', 0.0):.3f} (max 0.480)",
            f"Action               : Upload MRI, CT, Blood Smear, or Histology",
        ]
    else:
        lines = [
            f"Predicted Organ      : {report['predicted_organ']} ({report['organ_confidence'] * 100:.1f}%)",
            f"Predicted Subclass   : {report['predicted_subclass']} ({report['subclass_confidence'] * 100:.1f}%)",
            f"Malignancy Triage    : {report['malignancy_score'] * 100:.1f}% probability",
            f"ROI Area / Regions   : {roi['lesion_area_pct']:.2f}% ({roi['num_regions']} region(s))",
            f"Peak Focus (x, y)    : {roi['peak_xy']} | Mean CAM: {roi['mean_cam_intensity']:.3f}",
        ]
    ax_card.text(
        0.04, 0.67, "\n".join(lines),
        transform=ax_card.transAxes, fontsize=8.8, family="monospace",
        color="#0F172A", va="top", linespacing=1.42,
    )

    ax_bar = fig.add_subplot(inner_gs[1])
    labels = [p["subclass"] for p in top5_predictions][::-1]
    probs = [p["confidence"] * 100.0 for p in top5_predictions][::-1]
    colors = ["#CBD5E1"] * (len(labels) - 1) + [border_col]
    bars = ax_bar.barh(range(len(labels)), probs, color=colors, height=0.62, edgecolor="#334155", linewidth=0.5)
    ax_bar.set_yticks(range(len(labels)))
    ax_bar.set_yticklabels(labels, fontsize=8.2)
    ax_bar.set_xlim(0, max(105.0, (max(probs) if probs else 100.0) * 1.18))
    ax_bar.set_xlabel("Calibrated Confidence (%)", fontsize=9)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    for bar, val in zip(bars, probs):
        ax_bar.text(
            val + 1.2, bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#1E293B",
        )

    fig.suptitle(
        "Pan-Cancer AI Diagnostic & Explainable Localization Summary",
        fontsize=14, fontweight="bold", y=0.97, color="#0F172A",
    )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")

    return fig


def diagnose_and_mark_image(
    image_input: ImageInput,
    model_or_models: ModelInput,
    transform: Callable[[Image.Image], torch.Tensor],
    organ_classes: Sequence[str],
    subclass_classes: Sequence[str],
    benign_set: Iterable[str],
    ensemble_weights: Optional[Sequence[float]] = None,
    temperatures: Optional[Union[float, Sequence[float], Dict[str, float], Sequence[Dict[str, float]]]] = None,
    device: str = "cuda",
    save_path: Optional[Union[str, Path]] = None,
    use_tta: bool = True,
    conf_threshold: float = 0.55,
    return_figure: bool = False,
    ood_check: bool = True,
    min_organ_conf: float = 0.60,
    min_subclass_conf: float = 0.35,
    max_norm_entropy: float = 0.48,
) -> Union[Dict[str, Any], Tuple[Dict[str, Any], plt.Figure]]:
    """Run calibrated multi-model inference + 4-view TTA + XAI ROI marking & 4-panel plotting.

    Args:
        image_input: File path, PIL.Image, or RGB uint8 np.ndarray.
        model_or_models: Single nn.Module or sequence of nn.Modules.
        transform: Preprocessing transform mapping PIL.Image -> tensor (C, H, W).
        organ_classes: Ordered list of organ class names.
        subclass_classes: Ordered list of subclass names.
        benign_set: Collection of benign/normal subclass names.
        ensemble_weights: Optional weights per model (auto-normalized).
        temperatures: Optional temperature scaling (float, dict, or per-model sequence).
        device: Target PyTorch device ('cuda' or 'cpu').
        save_path: Optional output path for the 4-panel 300-DPI figure.
        use_tta: Whether to apply 4-view TTA (original, H-flip, V-flip, HV-flip).
        conf_threshold: Confidence threshold passed to `mark_cancer_regions`.
        return_figure: If True, returns `(report_dict, fig)`; otherwise closes fig and returns `report_dict`.
    """
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    pil_img, orig_rgb = _load_rgb_image(image_input)
    tensor_img = transform(pil_img)
    if tensor_img.dim() == 3:
        tensor_img = tensor_img.unsqueeze(0)
    tensor_img = tensor_img.to(dev)

    models = [model_or_models] if isinstance(model_or_models, nn.Module) else list(model_or_models)
    if not models:
        raise ValueError("model_or_models cannot be empty.")

    if ensemble_weights is None:
        weights = [1.0 / len(models)] * len(models)
    else:
        w_arr = np.asarray(ensemble_weights, dtype=np.float64)
        if len(w_arr) != len(models):
            raise ValueError("Length of ensemble_weights must match number of models.")
        weights = (w_arr / max(float(w_arr.sum()), 1e-12)).tolist()

    views = _apply_4view_tta(tensor_img) if use_tta else [tensor_img]
    benign_lookup = set(benign_set)

    sub_probs_ens = torch.zeros(len(subclass_classes), device=dev)
    org_probs_ens = torch.zeros(len(organ_classes), device=dev) if len(organ_classes) > 0 else None
    mal_prob_ens = 0.0
    has_mal_head = False

    with torch.no_grad():
        for m_idx, model in enumerate(models):
            model.eval()
            model.to(dev)
            w_m = weights[m_idx]
            t_sub = _resolve_temperature(temperatures, m_idx, "subtype_logits")
            t_org = _resolve_temperature(temperatures, m_idx, "organ_logits")
            t_mal = _resolve_temperature(temperatures, m_idx, "malignancy_logits")

            sub_acc = torch.zeros(len(subclass_classes), device=dev)
            org_acc = torch.zeros(len(organ_classes), device=dev) if org_probs_ens is not None else None
            mal_acc = 0.0

            for v in views:
                out = model(v)
                if isinstance(out, dict):
                    s_logits = out["subtype_logits"]
                    sub_acc += F.softmax(s_logits / t_sub, dim=1).squeeze(0)
                    if org_acc is not None and "organ_logits" in out:
                        org_acc += F.softmax(out["organ_logits"] / t_org, dim=1).squeeze(0)
                    if "malignancy_logits" in out:
                        has_mal_head = True
                        m_log = out["malignancy_logits"] / t_mal
                        if m_log.shape[1] == 1:
                            mal_acc += float(torch.sigmoid(m_log[0, 0]).item())
                        else:
                            mal_acc += float(F.softmax(m_log, dim=1)[0, 1].item())
                else:
                    sub_acc += F.softmax(out / t_sub, dim=1).squeeze(0)

            n_views = float(len(views))
            sub_probs_ens += w_m * (sub_acc / n_views)
            if org_probs_ens is not None and org_acc is not None:
                org_probs_ens += w_m * (org_acc / n_views)
            if has_mal_head:
                mal_prob_ens += w_m * (mal_acc / n_views)

    sub_probs_np = sub_probs_ens.detach().cpu().numpy()
    top_indices = np.argsort(-sub_probs_np)
    pred_sub_idx = int(top_indices[0])
    pred_subclass = str(subclass_classes[pred_sub_idx])
    sub_conf = float(sub_probs_np[pred_sub_idx])

    if org_probs_ens is not None and float(org_probs_ens.sum().item()) > 0:
        org_probs_np = org_probs_ens.detach().cpu().numpy()
        pred_org_idx = int(np.argmax(org_probs_np))
        pred_organ = str(organ_classes[pred_org_idx])
        org_conf = float(org_probs_np[pred_org_idx])
    else:
        pred_organ = "Unknown"
        org_conf = 0.0

    if not has_mal_head:
        benign_prob = sum(
            float(sub_probs_np[i]) for i, name in enumerate(subclass_classes) if name in benign_lookup
        )
        mal_prob_ens = float(np.clip(1.0 - benign_prob, 0.0, 1.0))

    is_malignant = bool(mal_prob_ens >= 0.5) if has_mal_head else (pred_subclass not in benign_lookup)

    # Out-of-Distribution (OOD) / Non-Medical Image Safety Gate
    n_sub = max(len(subclass_classes), 2)
    norm_entropy = float(
        -np.sum(sub_probs_np * np.log(np.clip(sub_probs_np, 1e-12, 1.0))) / np.log(float(n_sub))
    )
    ood_reasons: List[str] = []
    if ood_check:
        if norm_entropy > max_norm_entropy:
            ood_reasons.append(f"High predictive entropy ({norm_entropy:.3f} > {max_norm_entropy:.2f})")
        if len(organ_classes) > 0 and org_conf < min_organ_conf:
            ood_reasons.append(f"Low organ confidence ({org_conf*100:.1f}% < {min_organ_conf*100:.0f}%)")
        if sub_conf < min_subclass_conf:
            ood_reasons.append(f"Low subclass confidence ({sub_conf*100:.1f}% < {min_subclass_conf*100:.0f}%)")

    is_ood = bool(ood_reasons)
    if is_ood:
        clinical_status = "Out-of-Distribution / Non-Medical Image"
    else:
        clinical_status = "Malignant / Abnormal" if is_malignant else "Benign / Normal"

    # Extract ensemble-weighted MultiScaleCAMFusion map for the winning subclass
    cam_acc: Optional[np.ndarray] = None
    for m_idx, model in enumerate(models):
        extractor = MultiLayerGradCAMPlusPlus(model, head="subtype_logits")
        try:
            cam_m = extractor(tensor_img, target_class=pred_sub_idx, mode="fused")[0]
        finally:
            extractor.remove_hooks()
        if cam_acc is None:
            cam_acc = weights[m_idx] * cam_m
        else:
            if cam_m.shape != cam_acc.shape:
                cam_m = cv2.resize(cam_m, (cam_acc.shape[1], cam_acc.shape[0]), interpolation=cv2.INTER_CUBIC)
            cam_acc = cam_acc + weights[m_idx] * cam_m

    assert cam_acc is not None
    c_min, c_max = float(cam_acc.min()), float(cam_acc.max())
    if c_max - c_min > 1e-8:
        cam_acc = (cam_acc - c_min) / (c_max - c_min)

    if is_ood:
        annotated_rgb = orig_rgb.copy()
        h_img, w_img = annotated_rgb.shape[:2]
        _draw_label_pill(
            annotated_rgb,
            "REJECTED: NON-MEDICAL / OOD IMAGE",
            (max(8, int(w_img * 0.03)), max(28, int(h_img * 0.08))),
            bg_color=(217, 119, 6),
            font_scale=max(0.36, min(0.65, min(h_img, w_img) / 520.0)),
        )
        roi_info = {
            "bboxes": [],
            "lesion_area_pct": 0.0,
            "peak_xy": (w_img // 2, h_img // 2),
            "mean_cam_intensity": round(float(cam_acc.mean()), 4),
            "peak_cam_intensity": round(float(cam_acc.max()), 4),
            "threshold_used": 0.0,
            "num_regions": 0,
        }
    else:
        annotated_rgb, roi_info = mark_cancer_regions(
            orig_rgb, cam_acc, is_malignant_pred=is_malignant, conf_threshold=conf_threshold
        )

    top5_preds = [
        {"subclass": str(subclass_classes[int(idx)]), "confidence": round(float(sub_probs_np[int(idx)]), 6)}
        for idx in top_indices[: min(5, len(top_indices))]
    ]
    top3_preds = top5_preds[: min(3, len(top5_preds))]

    report: Dict[str, Any] = {
        "predicted_organ": pred_organ,
        "organ_confidence": round(org_conf, 6),
        "predicted_subclass": pred_subclass,
        "subclass_confidence": round(sub_conf, 6),
        "clinical_status": clinical_status,
        "is_ood": is_ood,
        "norm_entropy": round(norm_entropy, 4),
        "ood_reasons": ood_reasons,
        "malignancy_score": round(float(mal_prob_ens), 6),
        "top3_predictions": top3_preds,
        "roi_info": roi_info,
    }
    if save_path is not None:
        report["figure_path"] = str(Path(save_path))

    fig = _render_diagnostic_panel(
        original_rgb=orig_rgb,
        cam_map=cam_acc,
        annotated_rgb=annotated_rgb,
        report=report,
        top5_predictions=top5_preds,
        save_path=save_path,
    )

    if return_figure:
        return report, fig
    plt.close(fig)
    return report


def _gaussian_blur_tensor(x: torch.Tensor, kernel_size: int = 15, sigma: float = 5.0) -> torch.Tensor:
    """Apply channel-wise Gaussian blur to a 4D tensor (B, C, H, W) on its current device."""
    coords = torch.arange(kernel_size, dtype=x.dtype, device=x.device) - (kernel_size - 1) / 2.0
    g1d = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g1d = g1d / g1d.sum()
    g2d = torch.outer(g1d, g1d).view(1, 1, kernel_size, kernel_size)
    c = x.shape[1]
    weight = g2d.repeat(c, 1, 1, 1)
    pad = kernel_size // 2
    return F.conv2d(x, weight, padding=pad, groups=c)


def compute_xai_faithfulness(
    model: nn.Module,
    images_tensor: torch.Tensor,
    target_classes: Union[Sequence[int], torch.Tensor],
    cam_extractor: MultiLayerGradCAMPlusPlus,
    device: str = "cuda",
    steps: int = 20,
    cam_mode: str = "fused",
) -> Dict[str, Any]:
    """Quantitatively evaluate XAI faithfulness without ground-truth pixel masks.

    Metrics:
      - Average Drop % (AD, lower is better)
      - Average Increase % (AI, higher is better)
      - Deletion AUC (lower is better)
      - Insertion AUC (higher is better)
    """
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model.eval()
    model.to(dev)

    x = images_tensor.to(dev)
    if x.dim() == 3:
        x = x.unsqueeze(0)
    b, c, h, w = x.shape

    if isinstance(target_classes, torch.Tensor):
        targets = target_classes.to(dev, dtype=torch.long).view(-1)
    else:
        targets = torch.tensor(list(target_classes), dtype=torch.long, device=dev)
    if len(targets) != b:
        raise ValueError(f"Expected {b} target classes, got {len(targets)}.")

    head = cam_extractor.head
    cams_np = cam_extractor(x, target_class=targets, mode=cam_mode, head=head)
    if cams_np.ndim == 2:
        cams_np = cams_np[None, ...]

    cams_t = torch.from_numpy(cams_np).to(device=dev, dtype=x.dtype)
    cams_up = F.interpolate(
        cams_t.unsqueeze(1), size=(h, w), mode="bicubic", align_corners=False
    ).clamp(0.0, 1.0)

    def _get_target_probs(inp: torch.Tensor) -> torch.Tensor:
        out = model(inp)
        logits = out[head] if isinstance(out, dict) else out
        probs = F.softmax(logits, dim=1)
        return probs.gather(1, targets.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        orig_probs = _get_target_probs(x)
        masked_x = x * cams_up
        masked_probs = _get_target_probs(masked_x)

        eps = 1e-8
        drop = torch.clamp(orig_probs - masked_probs, min=0.0) / (orig_probs + eps)
        average_drop_pct = float(drop.mean().item() * 100.0)
        average_increase_pct = float((masked_probs > orig_probs).float().mean().item() * 100.0)

        # Pixel ranking for Deletion & Insertion curves
        n_pixels = h * w
        flat_cams = cams_up.view(b, n_pixels)
        sorted_indices = torch.argsort(flat_cams, dim=1, descending=True)

        del_baseline = torch.zeros_like(x)
        ins_baseline = _gaussian_blur_tensor(x, kernel_size=15, sigma=5.0)

        fractions = np.linspace(0.0, 1.0, steps + 1)
        del_curve = np.zeros((b, steps + 1), dtype=np.float64)
        ins_curve = np.zeros((b, steps + 1), dtype=np.float64)

        for s_idx, frac in enumerate(fractions):
            k = int(round(float(frac) * n_pixels))
            top_mask_flat = torch.zeros((b, n_pixels), device=dev, dtype=x.dtype)
            if k > 0:
                top_idx = sorted_indices[:, :k]
                top_mask_flat.scatter_(1, top_idx, 1.0)
            top_mask = top_mask_flat.view(b, 1, h, w)

            # Deletion: remove top-k important pixels
            x_del = x * (1.0 - top_mask) + del_baseline * top_mask
            del_probs = _get_target_probs(x_del)
            del_curve[:, s_idx] = del_probs.detach().cpu().numpy()

            # Insertion: insert top-k important pixels onto blurred baseline
            x_ins = ins_baseline * (1.0 - top_mask) + x * top_mask
            ins_probs = _get_target_probs(x_ins)
            ins_curve[:, s_idx] = ins_probs.detach().cpu().numpy()

    del_aucs = np.trapezoid(del_curve, x=fractions, axis=1)
    ins_aucs = np.trapezoid(ins_curve, x=fractions, axis=1)

    return {
        "average_drop_pct": round(average_drop_pct, 4),
        "average_increase_pct": round(average_increase_pct, 4),
        "deletion_auc": round(float(del_aucs.mean()), 6),
        "insertion_auc": round(float(ins_aucs.mean()), 6),
        "num_samples": int(b),
    }
