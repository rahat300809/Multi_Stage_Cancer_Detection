"""Stage-2 Cancer Staging, Curability & Survival Prognosis Models.

This module implements multi-model Stage-2 clinical and scan-derived prognosis
modeling bridging Stage-1 ``PanCancer-HierX`` imaging/XAI outputs to:
1. 4-class TNM-style Cancer Stage (``Stage I``, ``Stage II``, ``Stage III``, ``Stage IV``)
2. Binary Curability / Favorable 5-Year Survival Probability
3. Expected Overall Survival (months) under counterfactual treatment scenarios
   (``treatment_received = 1`` vs ``treatment_received = 0``)

Models implemented and benchmarked on ``data_stage2/clinical_{train,val,test}.csv``:
- **Model A**: ``ClinicalStagePrognosisNet`` (PyTorch Multi-Task Residual Tabular
  Neural Network with organ embedding + masked feature-dropout training so it
  excels in both Full-Clinical Mode and ROI-Only Scan Inference Mode).
- **Model B**: Scikit-learn Tabular Ensemble (``HistGradientBoostingClassifier``,
  ``RandomForestClassifier``, ``ExtraTreesClassifier`` + regressors for survival)
  trained for both Full-Clinical and ROI-Only inference.
- **Calibrated Stage-2 Ensemble**: Validation-optimized probability fusion
  combining ``ClinicalStagePrognosisNet`` + ``HistGradientBoosting`` +
  ``ExtraTrees`` (+ ``RandomForest``) with temperature calibration.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

try:
    from src.data_pipeline import BENIGN_SUBCLASSES, ORGAN_CLASSES, ORGAN_NAME_TO_ID
except ImportError:  # pragma: no cover - fallback for direct script execution
    ORGAN_CLASSES = sorted(
        [
            "ALL",
            "Brain Cancer",
            "Breast Cancer",
            "Cervical Cancer",
            "Kidney Cancer",
            "Lung and Colon Cancer",
            "Lymphoma",
            "Oral Cancer",
        ]
    )
    ORGAN_NAME_TO_ID = {name: idx for idx, name in enumerate(ORGAN_CLASSES)}
    BENIGN_SUBCLASSES = {
        "all_benign",
        "breast_benign",
        "cervix_sfi",
        "cervix_pab",
        "cervix_mep",
        "kidney_normal",
        "colon_bnt",
        "lung_bnt",
        "oral_normal",
    }


STAGE_CLASSES: List[str] = ["Stage I", "Stage II", "Stage III", "Stage IV"]
URGENCY_TIERS: Tuple[str, ...] = (
    "Routine",
    "Priority",
    "Urgent",
    "Critical Oncology Referral",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data_stage2"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints_stage2"

# Organ-specific anatomical scale (mm) for converting Stage-1 Grad-CAM++
# roi_area_pct (0-100%) into an estimated tumor diameter in millimeters.
# Calibrated to typical imaging/cytology field-of-view scales per organ.
ORGAN_ANATOMICAL_SCALE_MM: Dict[str, float] = {
    "ALL": 85.0,
    "Brain Cancer": 135.0,
    "Breast Cancer": 110.0,
    "Cervical Cancer": 85.0,
    "Kidney Cancer": 145.0,
    "Lung and Colon Cancer": 125.0,
    "Lymphoma": 120.0,
    "Oral Cancer": 95.0,
}

# Candidate continuous feature columns in priority order; resolved dynamically
# against the actual columns present in clinical_train.csv.
CANDIDATE_CONTINUOUS_FEATURES: List[str] = [
    "tumor_size_mm",
    "roi_area_pct_proxy",
    "malignancy_proxy",
    "grade",
    "lymph_nodes_pos",
    "metastasis_flag",
    "age",
    "treatment_received",
]

# Features derivable directly from Stage-1 scan outputs (+ treatment counterfactual)
ROI_DERIVABLE_FEATURE_SET: set[str] = {
    "tumor_size_mm",
    "roi_area_pct_proxy",
    "malignancy_proxy",
    "treatment_received",
}

# Clinical-only features that may be masked during training / omitted at inference
CLINICAL_ONLY_FEATURE_SET: set[str] = {
    "grade",
    "lymph_nodes_pos",
    "metastasis_flag",
    "age",
}

# Module-level cache for fast repeated inference in estimate_stage_and_curability
_LOADED_BUNDLE_CACHE: Dict[str, Dict[str, Any]] = {}


def set_seed(seed: int = 42) -> None:
    """Set deterministic seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_organ_id(organ_series: pd.Series) -> np.ndarray:
    """Convert organ_id or organ_name column into integer IDs in [0, 7]."""
    if pd.api.types.is_numeric_dtype(organ_series):
        arr = organ_series.fillna(0).astype(int).to_numpy()
        return np.clip(arr, 0, len(ORGAN_CLASSES) - 1)
    mapped = organ_series.astype(str).map(ORGAN_NAME_TO_ID)
    if mapped.isna().any():
        # Attempt case-insensitive / partial match
        lower_map = {k.lower(): v for k, v in ORGAN_NAME_TO_ID.items()}
        mapped = organ_series.astype(str).str.strip().str.lower().map(lower_map).fillna(0)
    return mapped.astype(int).to_numpy()


def _normalize_stage_labels(stage_series: pd.Series) -> np.ndarray:
    """Normalize stage target column into integer labels {0, 1, 2, 3}."""
    if pd.api.types.is_numeric_dtype(stage_series):
        vals = stage_series.to_numpy(dtype=np.int64)
        unique_vals = set(np.unique(vals).tolist())
        if unique_vals.issubset({1, 2, 3, 4}):
            return vals - 1
        return np.clip(vals, 0, 3)

    text_map = {
        "stage i": 0,
        "stage 1": 0,
        "i": 0,
        "1": 0,
        "stage ii": 1,
        "stage 2": 1,
        "ii": 1,
        "2": 1,
        "stage iii": 2,
        "stage 3": 2,
        "iii": 2,
        "3": 2,
        "stage iv": 3,
        "stage 4": 3,
        "iv": 3,
        "4": 3,
    }
    mapped = stage_series.astype(str).str.strip().str.lower().map(text_map)
    if mapped.isna().any():
        raise ValueError(
            f"Unrecognized stage label values: {stage_series[mapped.isna()].unique()[:5]}"
        )
    return mapped.astype(np.int64).to_numpy()


def _resolve_schema(df: pd.DataFrame) -> Dict[str, Any]:
    """Infer exact organ, feature, and target column names from a clinical CSV."""
    cols = set(df.columns)

    # Organ column
    if "organ_id" in cols:
        organ_col = "organ_id"
    elif "cancer_organ" in cols:
        organ_col = "cancer_organ"
    elif "organ_name" in cols:
        organ_col = "organ_name"
    elif "organ" in cols:
        organ_col = "organ"
    else:
        raise KeyError(f"No organ column found in dataframe columns: {sorted(cols)}")

    # Target columns
    stage_col = next(
        (c for c in ("stage", "stage_id", "stage_label", "cancer_stage", "tnm_stage") if c in cols),
        None,
    )
    curability_col = next(
        (
            c
            for c in (
                "curability",
                "curable",
                "curability_label",
                "favorable_outcome",
                "survival_5yr",
                "cured",
            )
            if c in cols
        ),
        None,
    )
    survival_col = next(
        (
            c
            for c in (
                "survival_months",
                "expected_survival_months",
                "os_months",
                "survival_time_months",
            )
            if c in cols
        ),
        None,
    )
    if stage_col is None or curability_col is None or survival_col is None:
        raise KeyError(
            f"Missing required target columns (stage={stage_col}, curability={curability_col}, "
            f"survival={survival_col}) in {sorted(cols)}"
        )

    # Feature columns: keep candidate order first, then any extra numeric non-target columns
    excluded = {
        organ_col,
        "organ_id",
        "cancer_organ",
        "organ_name",
        "organ",
        "subclass_name",
        "subclass",
        "subclass_id",
        "record_id",
        "source_dataset",
        "patient_id",
        "sample_id",
        "split",
        stage_col,
        curability_col,
        survival_col,
        "stage_name",
        "urgency_tier",
        "metastatic_risk",
    }
    cont_features = [c for c in CANDIDATE_CONTINUOUS_FEATURES if c in cols]
    for c in df.columns:
        if c not in excluded and c not in cont_features:
            if pd.api.types.is_numeric_dtype(df[c]):
                cont_features.append(c)

    roi_features = [c for c in cont_features if c in ROI_DERIVABLE_FEATURE_SET]
    if not roi_features:
        roi_features = [c for c in cont_features if c not in CLINICAL_ONLY_FEATURE_SET]
    clinical_only_features = [c for c in cont_features if c not in roi_features]

    return {
        "organ_col": organ_col,
        "stage_col": stage_col,
        "curability_col": curability_col,
        "survival_col": survival_col,
        "cont_features": cont_features,
        "roi_features": roi_features,
        "clinical_only_features": clinical_only_features,
    }


def load_clinical_splits(
    data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Load ``clinical_train.csv``, ``clinical_val.csv``, and ``clinical_test.csv``."""
    data_path = Path(data_dir)
    train_path = data_path / "clinical_train.csv"
    val_path = data_path / "clinical_val.csv"
    test_path = data_path / "clinical_test.csv"
    for p in (train_path, val_path, test_path):
        if not p.exists():
            raise FileNotFoundError(f"Required Stage-2 clinical dataset file missing: {p}")

    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)
    schema = _resolve_schema(df_train)
    return df_train, df_val, df_test, schema


class ResidualTabularBlock(nn.Module):
    """Pre-norm style Residual MLP Block for tabular clinical & ROI features."""

    def __init__(self, dim: int, dropout: float = 0.18) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.act1 = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.act_out = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.act1(self.norm1(self.fc1(x)))
        h = self.drop(h)
        h = self.norm2(self.fc2(h))
        return self.act_out(h + residual)


class ClinicalStagePrognosisNet(nn.Module):
    """Multi-Task Residual Tabular Neural Network for Stage, Curability & Survival.

    Supports both Full-Clinical Mode (all patient & ROI features observed) and
    ROI-Only Mode (clinical-only fields masked via explicit availability mask).

    Outputs a dict containing:
        - ``stage_logits``: shape ``(B, 4)`` for Stage I-IV classification
        - ``curability_logits``: shape ``(B,)`` for binary curability
        - ``survival_months_pred``: shape ``(B,)`` strictly positive via Softplus
    """

    def __init__(
        self,
        num_organs: int = len(ORGAN_CLASSES),
        organ_emb_dim: int = 16,
        num_cont_features: int = 7,
        hidden_dim: int = 192,
        num_blocks: int = 3,
        dropout: float = 0.18,
    ) -> None:
        super().__init__()
        self.num_organs = num_organs
        self.organ_emb_dim = organ_emb_dim
        self.num_cont_features = num_cont_features
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.dropout = dropout

        self.organ_embedding = nn.Embedding(num_organs, organ_emb_dim)
        in_dim = organ_emb_dim + 2 * num_cont_features  # [organ_emb, masked_x, mask]

        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.blocks = nn.ModuleList(
            [ResidualTabularBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)]
        )

        head_mid = max(64, hidden_dim // 2)
        self.stage_head = nn.Sequential(
            nn.Linear(hidden_dim, head_mid),
            nn.LayerNorm(head_mid),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(head_mid, 4),
        )
        self.curability_head = nn.Sequential(
            nn.Linear(hidden_dim, head_mid),
            nn.LayerNorm(head_mid),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(head_mid, 1),
        )
        self.survival_head = nn.Sequential(
            nn.Linear(hidden_dim, head_mid),
            nn.LayerNorm(head_mid),
            nn.SiLU(),
            nn.Linear(head_mid, 1),
        )

    def forward(
        self,
        organ_id: torch.Tensor,
        cont_features: torch.Tensor,
        feature_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if feature_mask is None:
            feature_mask = torch.ones_like(cont_features)

        masked_cont = cont_features * feature_mask
        organ_emb = self.organ_embedding(organ_id.long())
        x = torch.cat([organ_emb, masked_cont, feature_mask], dim=-1)

        h = self.input_proj(x)
        for block in self.blocks:
            h = block(h)

        stage_logits = self.stage_head(h)
        curability_logits = self.curability_head(h).squeeze(-1)
        survival_months_pred = F.softplus(self.survival_head(h)).squeeze(-1) + 0.5

        return {
            "stage_logits": stage_logits,
            "curability_logits": curability_logits,
            "survival_months_pred": survival_months_pred,
        }


def _compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> float:
    """Compute multiclass Expected Calibration Error (ECE)."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == targets).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(targets)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            in_bin = (confidences >= bin_edges[i]) & (confidences <= bin_edges[i + 1])
        else:
            in_bin = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        count = int(in_bin.sum())
        if count > 0:
            ece += (count / n) * abs(float(accuracies[in_bin].mean()) - float(confidences[in_bin].mean()))
    return float(ece)


def _evaluate_predictions(
    stage_probs: np.ndarray,
    curability_probs: np.ndarray,
    survival_pred: np.ndarray,
    y_stage: np.ndarray,
    y_curability: np.ndarray,
    y_survival: np.ndarray,
) -> Dict[str, float]:
    """Compute Stage, Curability, and Survival evaluation metrics."""
    stage_probs = np.clip(stage_probs, 1e-7, 1.0 - 1e-7)
    stage_probs = stage_probs / stage_probs.sum(axis=1, keepdims=True)
    stage_pred = np.argmax(stage_probs, axis=1)

    curability_probs = np.clip(curability_probs, 1e-7, 1.0 - 1e-7)
    curability_pred = (curability_probs >= 0.5).astype(int)

    metrics: Dict[str, float] = {
        "stage_accuracy": float(accuracy_score(y_stage, stage_pred)),
        "stage_macro_f1": float(f1_score(y_stage, stage_pred, average="macro", zero_division=0)),
        "stage_weighted_f1": float(f1_score(y_stage, stage_pred, average="weighted", zero_division=0)),
        "stage_log_loss": float(log_loss(y_stage, stage_probs, labels=[0, 1, 2, 3])),
        "stage_ece": _compute_ece(stage_probs, y_stage, n_bins=10),
        "curability_accuracy": float(accuracy_score(y_curability, curability_pred)),
        "curability_f1": float(f1_score(y_curability, curability_pred, zero_division=0)),
        "curability_roc_auc": (
            float(roc_auc_score(y_curability, curability_probs))
            if len(np.unique(y_curability)) > 1
            else 0.5
        ),
        "curability_log_loss": float(log_loss(y_curability, curability_probs, labels=[0, 1])),
        "survival_mae_months": float(mean_absolute_error(y_survival, survival_pred)),
        "survival_rmse_months": float(np.sqrt(mean_squared_error(y_survival, survival_pred))),
        "survival_r2": float(r2_score(y_survival, survival_pred)),
    }
    return metrics


def _build_feature_matrices(
    df: pd.DataFrame,
    schema: Dict[str, Any],
    scaler: Optional[StandardScaler] = None,
    fit_scaler: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Extract organ IDs, raw continuous array, standardized array, and targets."""
    organ_ids = _normalize_organ_id(df[schema["organ_col"]])
    cont_df = df[schema["cont_features"]].copy()
    # Fill any sporadic NaNs with column medians for NN standardization; mask tracks availability
    nan_mask = (~cont_df.isna()).to_numpy(dtype=np.float32)
    medians = cont_df.median(numeric_only=True)
    cont_filled = cont_df.fillna(medians).to_numpy(dtype=np.float32)

    if fit_scaler or scaler is None:
        scaler = StandardScaler()
        cont_scaled = scaler.fit_transform(cont_filled).astype(np.float32)
    else:
        cont_scaled = scaler.transform(cont_filled).astype(np.float32)

    # Where original values were NaN, zero out scaled value
    cont_scaled = cont_scaled * nan_mask

    y_stage = _normalize_stage_labels(df[schema["stage_col"]])
    y_curability = df[schema["curability_col"]].to_numpy(dtype=np.float32)
    y_survival = df[schema["survival_col"]].to_numpy(dtype=np.float32)

    return organ_ids, cont_filled, cont_scaled, nan_mask, y_stage, y_curability, y_survival, scaler


def _sample_training_feature_mask(
    base_mask: torch.Tensor,
    clinical_only_indices: Sequence[int],
    rng: torch.Generator,
) -> torch.Tensor:
    """Apply structured feature-dropout to clinical-only columns during NN training.

    Per sample in batch:
      - 25%: keep all features (Full-Clinical Mode)
      - 35%: drop ALL clinical-only features (ROI-Only Mode)
      - 40%: drop each clinical-only feature independently with p=0.50
    """
    mask = base_mask.clone()
    if not clinical_only_indices:
        return mask

    bsz = mask.shape[0]
    device = mask.device
    mode_u = torch.rand(bsz, device=device, generator=rng)
    roi_only_rows = (mode_u >= 0.25) & (mode_u < 0.60)
    partial_rows = mode_u >= 0.60

    idx_t = torch.tensor(list(clinical_only_indices), dtype=torch.long, device=device)

    if roi_only_rows.any():
        mask[roi_only_rows.unsqueeze(1) & _col_mask(mask.shape[1], idx_t, device)] = 0.0

    if partial_rows.any():
        bern = (
            torch.rand((int(partial_rows.sum()), len(clinical_only_indices)), device=device, generator=rng)
            >= 0.50
        ).to(mask.dtype)
        # Ensure at least partial diversity; assign cleanly
        partial_idx = torch.nonzero(partial_rows, as_tuple=False).squeeze(1)
        mask[partial_idx[:, None], idx_t[None, :]] *= bern

    return mask


def _col_mask(num_cols: int, idx_t: torch.Tensor, device: torch.device) -> torch.Tensor:
    row = torch.zeros(num_cols, dtype=torch.bool, device=device)
    row[idx_t] = True
    return row.unsqueeze(0)


@torch.no_grad()
def predict_nn(
    model: ClinicalStagePrognosisNet,
    organ_ids: np.ndarray,
    cont_scaled: np.ndarray,
    feature_mask: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
    stage_temperature: float = 1.0,
    curability_temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run batched inference for ``ClinicalStagePrognosisNet``."""
    model.eval()
    n = len(organ_ids)
    stage_probs_list: List[np.ndarray] = []
    curability_probs_list: List[np.ndarray] = []
    survival_list: List[np.ndarray] = []

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        org_t = torch.from_numpy(np.array(organ_ids[start:end], dtype=np.int64, copy=True)).to(device)
        x_t = torch.from_numpy(np.array(cont_scaled[start:end], dtype=np.float32, copy=True)).to(device)
        m_t = torch.from_numpy(np.array(feature_mask[start:end], dtype=np.float32, copy=True)).to(device)

        out = model(org_t, x_t, m_t)
        s_probs = F.softmax(out["stage_logits"] / max(stage_temperature, 1e-3), dim=-1)
        c_probs = torch.sigmoid(out["curability_logits"] / max(curability_temperature, 1e-3))
        surv = out["survival_months_pred"]

        stage_probs_list.append(s_probs.cpu().numpy())
        curability_probs_list.append(c_probs.cpu().numpy())
        survival_list.append(surv.cpu().numpy())

    return (
        np.concatenate(stage_probs_list, axis=0),
        np.concatenate(curability_probs_list, axis=0),
        np.concatenate(survival_list, axis=0),
    )


def _train_neural_net(
    organ_train: np.ndarray,
    x_train_scaled: np.ndarray,
    mask_train: np.ndarray,
    y_stage_train: np.ndarray,
    y_cur_train: np.ndarray,
    y_surv_train: np.ndarray,
    organ_val: np.ndarray,
    x_val_scaled: np.ndarray,
    mask_val_full: np.ndarray,
    mask_val_roi: np.ndarray,
    y_stage_val: np.ndarray,
    y_cur_val: np.ndarray,
    y_surv_val: np.ndarray,
    clinical_only_indices: Sequence[int],
    device: torch.device,
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Tuple[ClinicalStagePrognosisNet, Dict[str, Any]]:
    """Train ``ClinicalStagePrognosisNet`` with dual-mode feature-dropout."""
    set_seed(seed)
    num_cont = x_train_scaled.shape[1]
    model = ClinicalStagePrognosisNet(
        num_organs=len(ORGAN_CLASSES),
        organ_emb_dim=16,
        num_cont_features=num_cont,
        hidden_dim=192,
        num_blocks=3,
        dropout=0.18,
    ).to(device)

    dataset = TensorDataset(
        torch.from_numpy(organ_train.astype(np.int64)),
        torch.from_numpy(x_train_scaled.astype(np.float32)),
        torch.from_numpy(mask_train.astype(np.float32)),
        torch.from_numpy(y_stage_train.astype(np.int64)),
        torch.from_numpy(y_cur_train.astype(np.float32)),
        torch.from_numpy(y_surv_train.astype(np.float32)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    # Mild inverse-frequency class weights for balanced 4-stage learning
    counts = np.bincount(y_stage_train, minlength=4).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    class_weights = (counts.sum() / (4.0 * counts)) ** 0.5
    class_weights = class_weights / class_weights.mean()
    stage_criterion = nn.CrossEntropyLoss(
        weight=torch.from_numpy(class_weights).to(device),
        label_smoothing=0.02,
    )
    cur_criterion = nn.BCEWithLogitsLoss()
    surv_criterion = nn.SmoothL1Loss(beta=4.0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    rng_gen = torch.Generator(device=device)
    rng_gen.manual_seed(seed)

    best_score = -float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    best_epoch = 0
    history: List[Dict[str, float]] = []

    surv_scale = max(float(np.std(y_surv_train)), 12.0)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_samples = 0

        for org_b, x_b, m_b, ys_b, yc_b, yv_b in loader:
            org_b = org_b.to(device)
            x_b = x_b.to(device)
            m_b = m_b.to(device)
            ys_b = ys_b.to(device)
            yc_b = yc_b.to(device)
            yv_b = yv_b.to(device)

            dropped_mask = _sample_training_feature_mask(m_b, clinical_only_indices, rng_gen)

            optimizer.zero_grad(set_to_none=True)
            out = model(org_b, x_b, dropped_mask)

            loss_stage = stage_criterion(out["stage_logits"], ys_b)
            loss_cur = cur_criterion(out["curability_logits"], yc_b)
            loss_surv = surv_criterion(out["survival_months_pred"], yv_b) / surv_scale
            loss = 1.25 * loss_stage + 1.0 * loss_cur + 0.85 * loss_surv

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = org_b.size(0)
            total_loss += float(loss.item()) * bs
            n_samples += bs

        scheduler.step()

        # Validate on BOTH Full-Clinical and ROI-Only modes so best checkpoint excels at both
        sp_full, cp_full, sv_full = predict_nn(
            model, organ_val, x_val_scaled, mask_val_full, device
        )
        sp_roi, cp_roi, sv_roi = predict_nn(
            model, organ_val, x_val_scaled, mask_val_roi, device
        )

        m_full = _evaluate_predictions(sp_full, cp_full, sv_full, y_stage_val, y_cur_val, y_surv_val)
        m_roi = _evaluate_predictions(sp_roi, cp_roi, sv_roi, y_stage_val, y_cur_val, y_surv_val)

        # Composite selection score (higher is better)
        composite = (
            0.55 * (m_full["stage_macro_f1"] + m_full["curability_roc_auc"] - m_full["survival_mae_months"] / surv_scale)
            + 0.45 * (m_roi["stage_macro_f1"] + m_roi["curability_roc_auc"] - m_roi["survival_mae_months"] / surv_scale)
        )
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": total_loss / max(n_samples, 1),
                "val_full_macro_f1": m_full["stage_macro_f1"],
                "val_full_auc": m_full["curability_roc_auc"],
                "val_full_surv_mae": m_full["survival_mae_months"],
                "val_roi_macro_f1": m_roi["stage_macro_f1"],
                "val_roi_auc": m_roi["curability_roc_auc"],
                "val_roi_surv_mae": m_roi["survival_mae_months"],
                "composite_score": composite,
            }
        )

        if composite > best_score:
            best_score = composite
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Transfer mean learned organ embedding to any unseen organ IDs so pan-cancer
    # Stage-1 -> Stage-2 bridge never uses random untrained embeddings.
    seen_organs = sorted(set(int(x) for x in np.unique(organ_train)))
    if seen_organs and len(seen_organs) < model.num_organs:
        with torch.no_grad():
            mean_emb = model.organ_embedding.weight[seen_organs].mean(dim=0, keepdim=True)
            for oid in range(model.num_organs):
                if oid not in seen_organs:
                    model.organ_embedding.weight[oid].copy_(mean_emb.squeeze(0))

    return model, {
        "best_epoch": best_epoch,
        "best_composite_score": best_score,
        "seen_organ_ids": seen_organs,
        "history": history,
    }


def _make_sklearn_matrix(
    organ_ids: np.ndarray,
    cont_raw: np.ndarray,
    feature_indices: Sequence[int],
    keep_nan_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build tabular matrix `[organ_id, selected_cont_features]` for sklearn models."""
    sub = cont_raw[:, feature_indices].astype(np.float64)
    if keep_nan_mask is not None:
        sub_mask = keep_nan_mask[:, feature_indices]
        sub = np.where(sub_mask > 0.5, sub, np.nan)
    return np.column_stack([organ_ids.astype(np.float64), sub])


def _fit_sklearn_suite(
    X_train: np.ndarray,
    y_stage_train: np.ndarray,
    y_cur_train: np.ndarray,
    y_surv_train: np.ndarray,
    categorical_mask: List[bool],
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit HistGradientBoosting, RandomForest, and ExtraTrees for Stage, Curability, Survival."""
    # 1. HistGradientBoosting (supports categorical organ_id & native NaNs)
    hgb_stage = HistGradientBoostingClassifier(
        max_iter=350,
        learning_rate=0.05,
        max_leaf_nodes=47,
        min_samples_leaf=20,
        l2_regularization=0.5,
        categorical_features=categorical_mask,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    hgb_cur = HistGradientBoostingClassifier(
        max_iter=350,
        learning_rate=0.05,
        max_leaf_nodes=47,
        min_samples_leaf=20,
        l2_regularization=0.5,
        categorical_features=categorical_mask,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    hgb_surv = HistGradientBoostingRegressor(
        max_iter=350,
        learning_rate=0.05,
        max_leaf_nodes=47,
        min_samples_leaf=20,
        l2_regularization=0.5,
        categorical_features=categorical_mask,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )

    # 2. RandomForest (with median imputer so partial NaN inputs work safely)
    rf_stage = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=16,
                    min_samples_leaf=5,
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )
    rf_cur = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=16,
                    min_samples_leaf=5,
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )

    # 3. ExtraTrees
    et_stage = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=350,
                    max_depth=18,
                    min_samples_leaf=5,
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )
    et_cur = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=350,
                    max_depth=18,
                    min_samples_leaf=5,
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )
    et_surv = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "reg",
                ExtraTreesRegressor(
                    n_estimators=250,
                    max_depth=18,
                    min_samples_leaf=4,
                    n_jobs=-1,
                    random_state=seed,
                ),
            ),
        ]
    )

    hgb_stage.fit(X_train, y_stage_train)
    hgb_cur.fit(X_train, y_cur_train)
    hgb_surv.fit(X_train, y_surv_train)

    rf_stage.fit(X_train, y_stage_train)
    rf_cur.fit(X_train, y_cur_train)

    et_stage.fit(X_train, y_stage_train)
    et_cur.fit(X_train, y_cur_train)
    et_surv.fit(X_train, y_surv_train)

    return {
        "hgb_stage": hgb_stage,
        "hgb_cur": hgb_cur,
        "hgb_surv": hgb_surv,
        "rf_stage": rf_stage,
        "rf_cur": rf_cur,
        "et_stage": et_stage,
        "et_cur": et_cur,
        "et_surv": et_surv,
    }


def _predict_sklearn_suite(
    suite: Dict[str, Any],
    X: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Return per-model predictions from a fitted sklearn suite."""
    return {
        "hgb_stage_probs": suite["hgb_stage"].predict_proba(X),
        "rf_stage_probs": suite["rf_stage"].predict_proba(X),
        "et_stage_probs": suite["et_stage"].predict_proba(X),
        "hgb_cur_probs": suite["hgb_cur"].predict_proba(X)[:, 1],
        "rf_cur_probs": suite["rf_cur"].predict_proba(X)[:, 1],
        "et_cur_probs": suite["et_cur"].predict_proba(X)[:, 1],
        "hgb_surv_pred": np.maximum(suite["hgb_surv"].predict(X), 0.5),
        "et_surv_pred": np.maximum(suite["et_surv"].predict(X), 0.5),
    }


def _optimize_simplex_weights_multiclass(
    prob_list: List[np.ndarray],
    y_true: np.ndarray,
) -> List[float]:
    """Optimize probability ensemble weights via SLSQP minimizing validation log-loss."""
    k = len(prob_list)
    w0 = np.ones(k, dtype=np.float64) / k

    def obj(w: np.ndarray) -> float:
        blend = np.zeros_like(prob_list[0], dtype=np.float64)
        for wi, p in zip(w, prob_list):
            blend += wi * p
        blend = np.clip(blend, 1e-7, 1.0 - 1e-7)
        blend /= blend.sum(axis=1, keepdims=True)
        return float(log_loss(y_true, blend, labels=[0, 1, 2, 3]))

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w_opt = np.clip(res.x if res.success else w0, 0.0, 1.0)
    w_opt /= max(float(w_opt.sum()), 1e-8)
    return [float(x) for x in w_opt]


def _optimize_simplex_weights_binary(
    prob_list: List[np.ndarray],
    y_true: np.ndarray,
) -> List[float]:
    """Optimize binary curability ensemble weights via SLSQP minimizing log-loss."""
    k = len(prob_list)
    w0 = np.ones(k, dtype=np.float64) / k

    def obj(w: np.ndarray) -> float:
        blend = np.zeros_like(prob_list[0], dtype=np.float64)
        for wi, p in zip(w, prob_list):
            blend += wi * p
        blend = np.clip(blend, 1e-7, 1.0 - 1e-7)
        return float(log_loss(y_true, blend, labels=[0, 1]))

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w_opt = np.clip(res.x if res.success else w0, 0.0, 1.0)
    w_opt /= max(float(w_opt.sum()), 1e-8)
    return [float(x) for x in w_opt]


def _optimize_survival_weights(
    pred_list: List[np.ndarray],
    y_true: np.ndarray,
) -> List[float]:
    """Optimize non-negative survival regression weights minimizing MAE on validation set."""
    k = len(pred_list)
    w0 = np.ones(k, dtype=np.float64) / k

    def obj(w: np.ndarray) -> float:
        blend = np.zeros_like(pred_list[0], dtype=np.float64)
        for wi, p in zip(w, pred_list):
            blend += wi * p
        return float(mean_absolute_error(y_true, blend))

    res = minimize(
        obj,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    w_opt = np.clip(res.x if res.success else w0, 0.0, 1.0)
    w_opt /= max(float(w_opt.sum()), 1e-8)
    return [float(x) for x in w_opt]


def _calibrate_multiclass_temperature(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Fit post-hoc temperature scalar on ensemble probabilities to minimize NLL."""
    logits = np.log(np.clip(probs, 1e-7, 1.0))

    def obj(t_arr: np.ndarray) -> float:
        t = float(max(t_arr[0], 0.2))
        scaled = logits / t
        scaled -= scaled.max(axis=1, keepdims=True)
        exp_s = np.exp(scaled)
        p = exp_s / exp_s.sum(axis=1, keepdims=True)
        return float(log_loss(y_true, np.clip(p, 1e-7, 1.0), labels=[0, 1, 2, 3]))

    res = minimize(obj, np.array([1.0]), method="Nelder-Mead")
    return float(np.clip(res.x[0], 0.4, 2.5)) if res.success else 1.0


def _apply_multiclass_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to a probability matrix."""
    if abs(temperature - 1.0) < 1e-4:
        return probs
    logits = np.log(np.clip(probs, 1e-7, 1.0)) / max(temperature, 1e-3)
    logits -= logits.max(axis=1, keepdims=True)
    exp_s = np.exp(logits)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def _weighted_blend(arrays: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    out = np.zeros_like(arrays[0], dtype=np.float64)
    for arr, w in zip(arrays, weights):
        out += float(w) * arr
    return out


def train_and_evaluate_stage2(
    data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
    checkpoint_dir: Union[str, Path] = DEFAULT_CHECKPOINT_DIR,
    epochs: int = 45,
    batch_size: int = 256,
    lr: float = 2e-3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train, calibrate, benchmark, and save all Stage-2 prognosis models."""
    set_seed(seed)
    t0 = time.time()
    ckpt_path = Path(checkpoint_dir)
    ckpt_path.mkdir(parents=True, exist_ok=True)

    df_train, df_val, df_test, schema = load_clinical_splits(data_dir)
    cont_features: List[str] = schema["cont_features"]
    roi_features: List[str] = schema["roi_features"]
    clinical_only_features: List[str] = schema["clinical_only_features"]

    roi_indices = [cont_features.index(c) for c in roi_features]
    clinical_only_indices = [cont_features.index(c) for c in clinical_only_features]

    (
        org_train,
        x_train_raw,
        x_train_scaled,
        mask_train,
        y_stage_train,
        y_cur_train,
        y_surv_train,
        scaler,
    ) = _build_feature_matrices(df_train, schema, fit_scaler=True)

    (
        org_val,
        x_val_raw,
        x_val_scaled,
        mask_val_full,
        y_stage_val,
        y_cur_val,
        y_surv_val,
        _,
    ) = _build_feature_matrices(df_val, schema, scaler=scaler)

    (
        org_test,
        x_test_raw,
        x_test_scaled,
        mask_test_full,
        y_stage_test,
        y_cur_test,
        y_surv_test,
        _,
    ) = _build_feature_matrices(df_test, schema, scaler=scaler)

    # ROI-only masks (clinical-only fields zeroed out)
    mask_val_roi = mask_val_full.copy()
    mask_test_roi = mask_test_full.copy()
    if clinical_only_indices:
        mask_val_roi[:, clinical_only_indices] = 0.0
        mask_test_roi[:, clinical_only_indices] = 0.0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Stage-2] Training on device={device} | train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")
    print(f"[Stage-2] Continuous features ({len(cont_features)}): {cont_features}")
    print(f"[Stage-2] ROI-derivable features ({len(roi_features)}): {roi_features}")
    print(f"[Stage-2] Clinical-only features ({len(clinical_only_features)}): {clinical_only_features}")

    # ------------------------------------------------------------------
    # Model A: ClinicalStagePrognosisNet (PyTorch Multi-Task Residual MLP)
    # ------------------------------------------------------------------
    nn_model, nn_train_info = _train_neural_net(
        organ_train=org_train,
        x_train_scaled=x_train_scaled,
        mask_train=mask_train,
        y_stage_train=y_stage_train,
        y_cur_train=y_cur_train,
        y_surv_train=y_surv_train,
        organ_val=org_val,
        x_val_scaled=x_val_scaled,
        mask_val_full=mask_val_full,
        mask_val_roi=mask_val_roi,
        y_stage_val=y_stage_val,
        y_cur_val=y_cur_val,
        y_surv_val=y_surv_val,
        clinical_only_indices=clinical_only_indices,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )

    nn_val_full = predict_nn(nn_model, org_val, x_val_scaled, mask_val_full, device)
    nn_val_roi = predict_nn(nn_model, org_val, x_val_scaled, mask_val_roi, device)
    nn_test_full = predict_nn(nn_model, org_test, x_test_scaled, mask_test_full, device)
    nn_test_roi = predict_nn(nn_model, org_test, x_test_scaled, mask_test_roi, device)

    # ------------------------------------------------------------------
    # Model B: Scikit-learn Ensemble (HistGB + RandomForest + ExtraTrees)
    # ------------------------------------------------------------------
    all_indices = list(range(len(cont_features)))
    X_train_full = _make_sklearn_matrix(org_train, x_train_raw, all_indices, mask_train)
    X_val_full = _make_sklearn_matrix(org_val, x_val_raw, all_indices, mask_val_full)
    X_test_full = _make_sklearn_matrix(org_test, x_test_raw, all_indices, mask_test_full)

    cat_mask_full = [True] + [False] * len(all_indices)
    suite_full = _fit_sklearn_suite(
        X_train_full, y_stage_train, y_cur_train.astype(int), y_surv_train, cat_mask_full, seed=seed
    )
    sk_val_full = _predict_sklearn_suite(suite_full, X_val_full)
    sk_test_full = _predict_sklearn_suite(suite_full, X_test_full)

    # ROI-Only sklearn suite (strictly using scan-derivable features)
    X_train_roi = _make_sklearn_matrix(org_train, x_train_raw, roi_indices, mask_train)
    X_val_roi = _make_sklearn_matrix(org_val, x_val_raw, roi_indices, mask_val_roi)
    X_test_roi = _make_sklearn_matrix(org_test, x_test_raw, roi_indices, mask_test_roi)

    cat_mask_roi = [True] + [False] * len(roi_indices)
    suite_roi = _fit_sklearn_suite(
        X_train_roi, y_stage_train, y_cur_train.astype(int), y_surv_train, cat_mask_roi, seed=seed
    )
    sk_val_roi = _predict_sklearn_suite(suite_roi, X_val_roi)
    sk_test_roi = _predict_sklearn_suite(suite_roi, X_test_roi)

    # ------------------------------------------------------------------
    # Calibrated Stage-2 Ensemble Optimization on Validation Set
    # Order: [ClinicalStagePrognosisNet, HistGradientBoosting, ExtraTrees, RandomForest]
    # ------------------------------------------------------------------
    def _calibrate_mode(
        nn_val: Tuple[np.ndarray, np.ndarray, np.ndarray],
        sk_val: Dict[str, np.ndarray],
        nn_test: Tuple[np.ndarray, np.ndarray, np.ndarray],
        sk_test: Dict[str, np.ndarray],
    ) -> Tuple[Dict[str, Any], Dict[str, Dict[str, float]]]:
        w_stage = _optimize_simplex_weights_multiclass(
            [nn_val[0], sk_val["hgb_stage_probs"], sk_val["et_stage_probs"], sk_val["rf_stage_probs"]],
            y_stage_val,
        )
        w_cur = _optimize_simplex_weights_binary(
            [nn_val[1], sk_val["hgb_cur_probs"], sk_val["et_cur_probs"], sk_val["rf_cur_probs"]],
            y_cur_val.astype(int),
        )
        w_surv = _optimize_survival_weights(
            [nn_val[2], sk_val["hgb_surv_pred"], sk_val["et_surv_pred"]],
            y_surv_val,
        )

        val_stage_blend = _weighted_blend(
            [nn_val[0], sk_val["hgb_stage_probs"], sk_val["et_stage_probs"], sk_val["rf_stage_probs"]],
            w_stage,
        )
        stage_temp = _calibrate_multiclass_temperature(val_stage_blend, y_stage_val)

        # Evaluate every individual model + Calibrated Ensemble on test set
        test_stage_ens_raw = _weighted_blend(
            [nn_test[0], sk_test["hgb_stage_probs"], sk_test["et_stage_probs"], sk_test["rf_stage_probs"]],
            w_stage,
        )
        test_stage_ens = _apply_multiclass_temperature(test_stage_ens_raw, stage_temp)
        test_cur_ens = _weighted_blend(
            [nn_test[1], sk_test["hgb_cur_probs"], sk_test["et_cur_probs"], sk_test["rf_cur_probs"]],
            w_cur,
        )
        test_surv_ens = _weighted_blend(
            [nn_test[2], sk_test["hgb_surv_pred"], sk_test["et_surv_pred"]],
            w_surv,
        )

        # Also evaluate HistGB + ExtraTrees/RF sklearn-only blend
        sk_stage_blend = (
            0.50 * sk_test["hgb_stage_probs"]
            + 0.30 * sk_test["et_stage_probs"]
            + 0.20 * sk_test["rf_stage_probs"]
        )
        sk_cur_blend = (
            0.50 * sk_test["hgb_cur_probs"]
            + 0.30 * sk_test["et_cur_probs"]
            + 0.20 * sk_test["rf_cur_probs"]
        )
        sk_surv_blend = 0.65 * sk_test["hgb_surv_pred"] + 0.35 * sk_test["et_surv_pred"]

        test_metrics = {
            "ClinicalStagePrognosisNet": _evaluate_predictions(
                nn_test[0], nn_test[1], nn_test[2], y_stage_test, y_cur_test, y_surv_test
            ),
            "HistGradientBoosting": _evaluate_predictions(
                sk_test["hgb_stage_probs"],
                sk_test["hgb_cur_probs"],
                sk_test["hgb_surv_pred"],
                y_stage_test,
                y_cur_test,
                y_surv_test,
            ),
            "ExtraTrees": _evaluate_predictions(
                sk_test["et_stage_probs"],
                sk_test["et_cur_probs"],
                sk_test["et_surv_pred"],
                y_stage_test,
                y_cur_test,
                y_surv_test,
            ),
            "RandomForest": _evaluate_predictions(
                sk_test["rf_stage_probs"],
                sk_test["rf_cur_probs"],
                sk_test["et_surv_pred"],
                y_stage_test,
                y_cur_test,
                y_surv_test,
            ),
            "Sklearn_Ensemble": _evaluate_predictions(
                sk_stage_blend, sk_cur_blend, sk_surv_blend, y_stage_test, y_cur_test, y_surv_test
            ),
            "Calibrated_Stage2_Ensemble": _evaluate_predictions(
                test_stage_ens, test_cur_ens, test_surv_ens, y_stage_test, y_cur_test, y_surv_test
            ),
        }
        calib = {
            "stage_weights": w_stage,
            "curability_weights": w_cur,
            "survival_weights": w_surv,
            "stage_temperature": stage_temp,
        }
        return calib, test_metrics

    calib_full, metrics_full = _calibrate_mode(nn_val_full, sk_val_full, nn_test_full, sk_test_full)
    calib_roi, metrics_roi = _calibrate_mode(nn_val_roi, sk_val_roi, nn_test_roi, sk_test_roi)

    # Save organ-wise anatomical ROI-to-size calibration stats from train split if available
    organ_roi_stats: Dict[str, Dict[str, float]] = {}
    if "tumor_size_mm" in cont_features and "roi_area_pct_proxy" in cont_features:
        for oid, oname in enumerate(ORGAN_CLASSES):
            sub = df_train[org_train == oid]
            if len(sub) > 10:
                ratios = sub["tumor_size_mm"].to_numpy(dtype=np.float64) / np.maximum(
                    np.sqrt(np.clip(sub["roi_area_pct_proxy"].to_numpy(dtype=np.float64), 0.1, 100.0) / 100.0),
                    0.03,
                )
                organ_roi_stats[oname] = {
                    "scale_mm_median": float(np.median(ratios)),
                    "tumor_size_p10": float(np.percentile(sub["tumor_size_mm"], 10)),
                    "tumor_size_p90": float(np.percentile(sub["tumor_size_mm"], 90)),
                }

    # Compute training feature medians for graceful partial-input imputation
    feature_medians = {
        col: float(np.nanmedian(x_train_raw[:, i])) for i, col in enumerate(cont_features)
    }
    seen_organ_ids = nn_train_info.get("seen_organ_ids", sorted(set(int(x) for x in np.unique(org_train))))

    # 1. Save PyTorch checkpoint
    nn_ckpt_path = ckpt_path / "clinical_stage_net.pt"
    torch.save(
        {
            "model_state_dict": nn_model.state_dict(),
            "model_config": {
                "num_organs": nn_model.num_organs,
                "organ_emb_dim": nn_model.organ_emb_dim,
                "num_cont_features": nn_model.num_cont_features,
                "hidden_dim": nn_model.hidden_dim,
                "num_blocks": nn_model.num_blocks,
                "dropout": nn_model.dropout,
            },
            "schema": schema,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
            "feature_medians": feature_medians,
            "seen_organ_ids": seen_organ_ids,
            "organ_classes": ORGAN_CLASSES,
            "stage_classes": STAGE_CLASSES,
            "nn_train_info": nn_train_info,
        },
        nn_ckpt_path,
    )

    # 2. Save sklearn ensemble + calibration artifact
    sk_ckpt_path = ckpt_path / "sklearn_stage_ensemble.pkl"
    with open(sk_ckpt_path, "wb") as f:
        pickle.dump(
            {
                "suite_full": suite_full,
                "suite_roi": suite_roi,
                "schema": schema,
                "roi_indices": roi_indices,
                "all_indices": all_indices,
                "calibration_full": calib_full,
                "calibration_roi": calib_roi,
                "organ_roi_stats": organ_roi_stats,
                "feature_medians": feature_medians,
                "seen_organ_ids": seen_organ_ids,
            },
            f,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    # 3. Save evaluation metrics JSON
    elapsed_sec = time.time() - t0
    report_payload: Dict[str, Any] = {
        "schema": schema,
        "split_sizes": {
            "train": int(len(df_train)),
            "val": int(len(df_val)),
            "test": int(len(df_test)),
        },
        "training_seconds": round(elapsed_sec, 2),
        "nn_best_epoch": int(nn_train_info["best_epoch"]),
        "calibration_full": calib_full,
        "calibration_roi": calib_roi,
        "organ_roi_stats": organ_roi_stats,
        "test_metrics_full_clinical": metrics_full,
        "test_metrics_roi_only": metrics_roi,
    }
    metrics_path = ckpt_path / "stage2_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2)

    # Clear module cache so subsequent inference loads fresh checkpoints
    _LOADED_BUNDLE_CACHE.clear()

    return report_payload


def _load_stage2_bundle(
    checkpoint_dir: Union[str, Path] = DEFAULT_CHECKPOINT_DIR,
) -> Dict[str, Any]:
    """Load and cache trained Stage-2 PyTorch + sklearn models and calibration."""
    ckpt_path = Path(checkpoint_dir).resolve()
    cache_key = str(ckpt_path)
    if cache_key in _LOADED_BUNDLE_CACHE:
        return _LOADED_BUNDLE_CACHE[cache_key]

    nn_file = ckpt_path / "clinical_stage_net.pt"
    sk_file = ckpt_path / "sklearn_stage_ensemble.pkl"
    if not nn_file.exists() or not sk_file.exists():
        raise FileNotFoundError(
            f"Stage-2 checkpoints not found in {ckpt_path}. Run train_and_evaluate_stage2() first."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nn_ckpt = torch.load(nn_file, map_location=device, weights_only=False)
    cfg = nn_ckpt["model_config"]
    nn_model = ClinicalStagePrognosisNet(**cfg).to(device)
    nn_model.load_state_dict(nn_ckpt["model_state_dict"])
    nn_model.eval()

    scaler = StandardScaler()
    scaler.mean_ = np.asarray(nn_ckpt["scaler_mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(nn_ckpt["scaler_scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = len(scaler.mean_)

    with open(sk_file, "rb") as f:
        sk_bundle = pickle.load(f)

    bundle = {
        "device": device,
        "nn_model": nn_model,
        "scaler": scaler,
        "schema": nn_ckpt["schema"],
        "feature_medians": nn_ckpt["feature_medians"],
        "suite_full": sk_bundle["suite_full"],
        "suite_roi": sk_bundle["suite_roi"],
        "roi_indices": sk_bundle["roi_indices"],
        "all_indices": sk_bundle["all_indices"],
        "calibration_full": sk_bundle["calibration_full"],
        "calibration_roi": sk_bundle["calibration_roi"],
        "organ_roi_stats": sk_bundle.get("organ_roi_stats", {}),
        "seen_organ_ids": sk_bundle.get("seen_organ_ids", list(range(len(ORGAN_CLASSES)))),
    }
    _LOADED_BUNDLE_CACHE[cache_key] = bundle
    return bundle


def estimate_tumor_size_mm_from_roi(
    organ_name: str,
    roi_area_pct: float,
    malignancy_score: float = 0.5,
    num_regions: int = 1,
    mean_cam_intensity: float = 0.5,
    organ_roi_stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> float:
    """Convert Stage-1 Grad-CAM++ ``roi_area_pct`` and organ into estimated tumor size (mm)."""
    area = float(np.clip(roi_area_pct, 0.0, 100.0))
    if area <= 0.05 and malignancy_score < 0.25:
        return 0.0

    scale = ORGAN_ANATOMICAL_SCALE_MM.get(organ_name, 115.0)
    if organ_roi_stats and organ_name in organ_roi_stats:
        # Blend anatomical prior with empirical dataset median scale
        emp_scale = float(organ_roi_stats[organ_name].get("scale_mm_median", scale))
        scale = 0.5 * scale + 0.5 * float(np.clip(emp_scale, 50.0, 220.0))

    effective_area = max(area, 0.4)
    base_mm = scale * float(np.sqrt(effective_area / 100.0))
    # Subtle modulation for multifocal burden and high CAM intensity
    region_factor = 1.0 + 0.04 * min(max(int(num_regions) - 1, 0), 4)
    intensity_factor = 0.90 + 0.20 * float(np.clip(mean_cam_intensity, 0.0, 1.0))
    mal_factor = 0.85 + 0.30 * float(np.clip(malignancy_score, 0.0, 1.0))

    est_mm = base_mm * region_factor * intensity_factor * mal_factor * 0.45
    return round(float(np.clip(est_mm, 2.0, 120.0)), 2)


def _assign_urgency_tier(
    predicted_stage: str,
    metastatic_risk_score: float,
    malignancy_score: float,
    is_benign_subclass: bool,
) -> str:
    """Map staging, metastatic risk, and Stage-1 malignancy into 4 clinical urgency tiers."""
    if is_benign_subclass and malignancy_score < 0.35:
        return "Routine"
    if predicted_stage == "Stage IV" or metastatic_risk_score >= 0.65:
        return "Critical Oncology Referral"
    if predicted_stage == "Stage III" or metastatic_risk_score >= 0.38 or malignancy_score >= 0.85:
        return "Urgent"
    if predicted_stage == "Stage II" or malignancy_score >= 0.50:
        return "Priority"
    return "Routine"


def estimate_stage_and_curability(
    organ_name: str,
    subclass_name: str,
    malignancy_score: float,
    roi_area_pct: float,
    num_regions: int = 1,
    mean_cam_intensity: float = 0.5,
    age: Optional[float] = None,
    tumor_size_mm: Optional[float] = None,
    grade: Optional[float] = None,
    lymph_nodes_pos: Optional[float] = None,
    metastasis_flag: Optional[float] = None,
    checkpoint_dir: Union[str, Path] = DEFAULT_CHECKPOINT_DIR,
) -> Dict[str, Any]:
    """Bridge Stage-1 ``PanCancer-HierX`` outputs to Stage-2 Staging & Prognosis.

    Runs counterfactual inference twice (``treatment_received = 1`` vs ``0``)
    using the calibrated ensemble of ``ClinicalStagePrognosisNet`` +
    ``HistGradientBoosting`` + ``ExtraTrees`` + ``RandomForest``.
    """
    bundle = _load_stage2_bundle(checkpoint_dir)
    schema = bundle["schema"]
    cont_features: List[str] = schema["cont_features"]
    roi_indices: List[int] = bundle["roi_indices"]
    all_indices: List[int] = bundle["all_indices"]
    scaler: StandardScaler = bundle["scaler"]
    medians: Dict[str, float] = bundle["feature_medians"]
    organ_roi_stats: Dict[str, Dict[str, float]] = bundle["organ_roi_stats"]

    organ_id = ORGAN_NAME_TO_ID.get(organ_name)
    if organ_id is None:
        lower_map = {k.lower(): v for k, v in ORGAN_NAME_TO_ID.items()}
        organ_id = lower_map.get(str(organ_name).strip().lower(), 0)

    is_benign = str(subclass_name).strip().lower() in BENIGN_SUBCLASSES
    if is_benign and float(malignancy_score) < 0.50 and tumor_size_mm is None:
        return {
            "organ_name": organ_name,
            "subclass_name": subclass_name,
            "inference_mode": "benign_bypass",
            "predicted_stage": "Non-Malignant / Benign",
            "stage_probabilities": [1.0, 0.0, 0.0, 0.0],
            "estimated_tumor_size_mm": 0.0,
            "curability_with_treatment": 0.98,
            "curability_without_treatment": 0.98,
            "expected_survival_months_treated": 120.0,
            "expected_survival_months_untreated": 120.0,
            "metastatic_risk_score": 0.01,
            "urgency_tier": "Routine",
        }
    est_size_mm = (
        float(tumor_size_mm)
        if tumor_size_mm is not None
        else estimate_tumor_size_mm_from_roi(
            organ_name=organ_name,
            roi_area_pct=roi_area_pct,
            malignancy_score=malignancy_score,
            num_regions=num_regions,
            mean_cam_intensity=mean_cam_intensity,
            organ_roi_stats=organ_roi_stats,
        )
    )

    # Map provided clinical inputs & Stage-1 scan biomarkers
    clinical_inputs: Dict[str, Optional[float]] = {
        "tumor_size_mm": est_size_mm,
        "roi_area_pct_proxy": float(np.clip(roi_area_pct, 0.0, 100.0)),
        "malignancy_proxy": float(np.clip(malignancy_score, 0.0, 1.0)),
        "grade": float(grade) if grade is not None else None,
        "lymph_nodes_pos": float(lymph_nodes_pos) if lymph_nodes_pos is not None else None,
        "metastasis_flag": float(metastasis_flag) if metastasis_flag is not None else None,
        "age": float(age) if age is not None else None,
    }

    has_any_clinical = any(
        clinical_inputs.get(c) is not None for c in schema["clinical_only_features"]
    )
    has_all_clinical = all(
        clinical_inputs.get(c) is not None for c in schema["clinical_only_features"]
    )

    def _run_counterfactual(treatment_val: float) -> Tuple[np.ndarray, float, float]:
        raw_vec = np.zeros(len(cont_features), dtype=np.float32)
        mask_vec = np.zeros(len(cont_features), dtype=np.float32)
        nan_raw_vec = np.full(len(cont_features), np.nan, dtype=np.float64)

        for idx, col in enumerate(cont_features):
            if col == "treatment_received":
                raw_vec[idx] = treatment_val
                nan_raw_vec[idx] = treatment_val
                mask_vec[idx] = 1.0
            else:
                val = clinical_inputs.get(col)
                if val is not None:
                    raw_vec[idx] = float(val)
                    nan_raw_vec[idx] = float(val)
                    mask_vec[idx] = 1.0
                else:
                    raw_vec[idx] = float(medians.get(col, 0.0))
                    nan_raw_vec[idx] = np.nan
                    mask_vec[idx] = 0.0

        scaled_vec = scaler.transform(raw_vec.reshape(1, -1)).astype(np.float32) * mask_vec.reshape(1, -1)
        org_arr = np.array([organ_id], dtype=np.int64)

        nn_stage, nn_cur, nn_surv = predict_nn(
            bundle["nn_model"],
            org_arr,
            scaled_vec,
            mask_vec.reshape(1, -1),
            bundle["device"],
        )

        # Use Full sklearn suite if clinical features were provided (HGB handles partial NaNs),
        # otherwise use the dedicated ROI-Only sklearn suite.
        seen_organs: List[int] = bundle["seen_organ_ids"]
        sk_organs = [organ_id] if organ_id in seen_organs else seen_organs

        def _predict_sk_pan_cancer(suite: Dict[str, Any], feat_vec: np.ndarray) -> Dict[str, np.ndarray]:
            X_batch = np.column_stack(
                [np.asarray(sk_organs, dtype=np.float64), np.repeat(feat_vec.reshape(1, -1), len(sk_organs), axis=0)]
            )
            raw_out = _predict_sklearn_suite(suite, X_batch)
            return {k: np.mean(v, axis=0, keepdims=True) for k, v in raw_out.items()}

        if has_any_clinical:
            sk_out = _predict_sk_pan_cancer(bundle["suite_full"], nan_raw_vec[all_indices])
            calib = bundle["calibration_full"] if has_all_clinical else bundle["calibration_roi"]
        else:
            sk_out = _predict_sk_pan_cancer(bundle["suite_roi"], nan_raw_vec[roi_indices])
            calib = bundle["calibration_roi"]

        stage_probs = _weighted_blend(
            [
                nn_stage,
                sk_out["hgb_stage_probs"],
                sk_out["et_stage_probs"],
                sk_out["rf_stage_probs"],
            ],
            calib["stage_weights"],
        )
        stage_probs = _apply_multiclass_temperature(stage_probs, calib["stage_temperature"])
        stage_probs = np.clip(stage_probs[0], 1e-6, 1.0)
        stage_probs /= stage_probs.sum()

        cur_prob = float(
            _weighted_blend(
                [
                    nn_cur,
                    sk_out["hgb_cur_probs"],
                    sk_out["et_cur_probs"],
                    sk_out["rf_cur_probs"],
                ],
                calib["curability_weights"],
            )[0]
        )
        cur_prob = float(np.clip(cur_prob, 0.005, 0.995))

        surv_months = float(
            _weighted_blend(
                [nn_surv, sk_out["hgb_surv_pred"], sk_out["et_surv_pred"]],
                calib["survival_weights"],
            )[0]
        )
        surv_months = float(max(surv_months, 0.5))
        return stage_probs, cur_prob, surv_months

    stage_probs_t, cur_treated, surv_treated = _run_counterfactual(1.0)
    _, cur_untreated, surv_untreated = _run_counterfactual(0.0)

    # Ensure clinical consistency if untreated slightly exceeds treated due to small noise
    if cur_untreated > cur_treated:
        cur_untreated = max(0.005, cur_treated - 0.02)
    if surv_untreated > surv_treated:
        surv_untreated = max(0.5, surv_treated - 1.5)

    stage_idx = int(np.argmax(stage_probs_t))
    predicted_stage = STAGE_CLASSES[stage_idx]

    # Metastatic risk score integrates Stage IV/III probability, malignancy, and metastasis flag
    metastatic_risk = float(stage_probs_t[3] + 0.40 * stage_probs_t[2])
    if metastasis_flag is not None and float(metastasis_flag) >= 0.5:
        metastatic_risk = max(metastatic_risk, 0.85)
    if is_benign and malignancy_score < 0.35:
        metastatic_risk = min(metastatic_risk, 0.05)
    else:
        metastatic_risk = float(np.clip(0.75 * metastatic_risk + 0.25 * malignancy_score, 0.01, 0.99))

    urgency_tier = _assign_urgency_tier(
        predicted_stage=predicted_stage,
        metastatic_risk_score=metastatic_risk,
        malignancy_score=float(malignancy_score),
        is_benign_subclass=is_benign,
    )

    inference_mode = (
        "full_clinical"
        if has_all_clinical
        else ("partial_clinical_plus_roi" if has_any_clinical else "roi_only")
    )

    return {
        "organ_name": organ_name,
        "subclass_name": subclass_name,
        "inference_mode": inference_mode,
        "predicted_stage": predicted_stage,
        "stage_probabilities": [round(float(p), 4) for p in stage_probs_t.tolist()],
        "estimated_tumor_size_mm": round(float(est_size_mm), 2),
        "curability_with_treatment": round(float(cur_treated), 4),
        "curability_without_treatment": round(float(cur_untreated), 4),
        "expected_survival_months_treated": round(float(surv_treated), 1),
        "expected_survival_months_untreated": round(float(surv_untreated), 1),
        "metastatic_risk_score": round(float(metastatic_risk), 4),
        "urgency_tier": urgency_tier,
    }


def _print_benchmark_summary(report: Dict[str, Any]) -> None:
    """Pretty-print Stage-2 benchmark results to stdout."""
    for mode_key, label in (
        ("test_metrics_full_clinical", "FULL-CLINICAL TEST BENCHMARK"),
        ("test_metrics_roi_only", "ROI-ONLY (SCAN-DERIVED) TEST BENCHMARK"),
    ):
        print(f"\n=== {label} ===")
        header = (
            f"{'Model':<28} {'Stage Acc':>10} {'Macro-F1':>10} "
            f"{'Cur AUC':>10} {'Surv MAE':>10} {'ECE':>8}"
        )
        print(header)
        print("-" * len(header))
        for model_name, m in report[mode_key].items():
            print(
                f"{model_name:<28} "
                f"{m['stage_accuracy']:>10.4f} "
                f"{m['stage_macro_f1']:>10.4f} "
                f"{m['curability_roc_auc']:>10.4f} "
                f"{m['survival_mae_months']:>10.2f} "
                f"{m['stage_ece']:>8.4f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate Stage-2 Prognosis Models.")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--checkpoint-dir", type=str, default=str(DEFAULT_CHECKPOINT_DIR))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    report = train_and_evaluate_stage2(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    _print_benchmark_summary(report)

    print("\n=== BRIDGE INFERENCE SMOKE TEST (Stage-1 -> Stage-2) ===")
    sample_roi = estimate_stage_and_curability(
        organ_name="Brain Cancer",
        subclass_name="brain_glioma",
        malignancy_score=0.94,
        roi_area_pct=14.5,
        num_regions=2,
        mean_cam_intensity=0.72,
        checkpoint_dir=args.checkpoint_dir,
    )
    print("ROI-Only Brain Glioma:", json.dumps(sample_roi, indent=2))

    sample_clin = estimate_stage_and_curability(
        organ_name="Lung and Colon Cancer",
        subclass_name="lung_aca",
        malignancy_score=0.89,
        roi_area_pct=9.0,
        num_regions=1,
        mean_cam_intensity=0.65,
        age=64,
        tumor_size_mm=34.0,
        grade=2,
        lymph_nodes_pos=1,
        metastasis_flag=0,
        checkpoint_dir=args.checkpoint_dir,
    )
    print("Full-Clinical Lung ACA:", json.dumps(sample_clin, indent=2))


if __name__ == "__main__":
    main()
