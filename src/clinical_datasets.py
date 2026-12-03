"""Discovery, auditing, harmonization, and stratified splitting of real Kaggle
clinical cancer staging, tumor size, and survival datasets for Stage-2 pan-cancer
prognostic modeling.

Included real clinical cohorts (all verified to contain stage, tumor size,
survival duration, and survival status/outcome):
    1. ``reihanenamdari/breast-cancer`` (NCI SEER Breast Cancer, 4,023 unique rows)
    2. ``raghadalharbi/breast-cancer-gene-expression-profiles-metabric``
       (METABRIC Breast Cancer, 1,399 staged rows across Stages I-IV)
    3. ``zkskhurram/lung-cancer-clinical-dataset-20152025``
       (Lung Cancer Clinical Cohort, 2,000 rows across Stages I-IV)

Probed and excluded datasets (logged in ``dataset_summary.json``):
    - ``reihanamd/breast-cancer-survival`` (HTTP 403; resolved to ``reihanenamdari/breast-cancer``)
    - ``rashadmammadov/lung-cancer-prediction`` (HTTP 403; resolved to ``rashadrmammadov/lung-cancer-prediction`` which lacks vital status/outcome and has uniform uncorrelated stage/size/survival)
    - ``zkskhurram/lung-cancer-dataset`` (HTTP 403; resolved to ``zkskhurram/lung-cancer-clinical-dataset-20152025``)
    - ``sashankavs/cancer-treatment-performance-dashboard-dataset`` (HTTP 403; ``olagokeblissman/...`` lacks tumor size, age, and survival months)
    - ``yasserh/breast-cancer-dataset`` (lacks staging, survival months, and vital status)
    - ``mysarahmadbhat/lung-cancer`` (symptoms survey only; lacks staging, tumor size, survival)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import kagglehub
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

DEFAULT_OUTPUT_DIR = Path(r"f:\OneDrive\Desktop\Cancer\data_stage2")

STAGE_NAMES: dict[int, str] = {
    0: "Stage I",
    1: "Stage II",
    2: "Stage III",
    3: "Stage IV",
}

STANDARD_COLUMNS: list[str] = [
    "record_id",
    "source_dataset",
    "cancer_organ",
    "age",
    "tumor_size_mm",
    "roi_area_pct_proxy",
    "grade",
    "lymph_nodes_pos",
    "metastasis_flag",
    "treatment_received",
    "stage_label",
    "survival_months",
    "favorable_outcome",
]

NUMERIC_FEATURE_COLUMNS: list[str] = [
    "age",
    "tumor_size_mm",
    "roi_area_pct_proxy",
    "grade",
    "lymph_nodes_pos",
    "metastasis_flag",
    "treatment_received",
]


def compute_roi_area_pct_proxy(tumor_size_mm: pd.Series | np.ndarray) -> np.ndarray:
    """Map tumor diameter in mm monotonically to Stage-1 XAI ROI area percentage proxy."""
    size_arr = np.asarray(tumor_size_mm, dtype=np.float64)
    return np.clip(100.0 * (size_arr / 120.0) ** 2, 0.5, 65.0)


def _parse_seer_grade(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.strip()
        .replace({"anaplastic; Grade IV": "4", "Grade IV": "4"})
    )
    return pd.to_numeric(cleaned, errors="coerce")


def _parse_seer_stage(series: pd.Series) -> pd.Series:
    mapping = {
        "IA": 0,
        "IB": 0,
        "I": 0,
        "IIA": 1,
        "IIB": 1,
        "II": 1,
        "IIIA": 2,
        "IIIB": 2,
        "IIIC": 2,
        "III": 2,
        "IV": 3,
    }
    return series.astype(str).str.strip().map(mapping)


def load_seer_breast_cancer() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download and harmonize ``reihanenamdari/breast-cancer`` (SEER cohort)."""
    slug = "reihanenamdari/breast-cancer"
    dataset_dir = Path(kagglehub.dataset_download(slug))
    csv_path = dataset_dir / "Breast_Cancer.csv"
    raw = pd.read_csv(csv_path)
    raw.columns = [c.strip() for c in raw.columns]
    raw_rows = int(len(raw))
    raw = raw.drop_duplicates().reset_index(drop=True)
    dedup_dropped = raw_rows - int(len(raw))

    stage_label = _parse_seer_stage(raw["6th Stage"])
    valid_mask = stage_label.notna() & raw["Status"].isin(["Alive", "Dead"])
    raw = raw.loc[valid_mask].reset_index(drop=True)
    stage_label = stage_label.loc[valid_mask].astype(int).reset_index(drop=True)

    tumor_size_mm = pd.to_numeric(raw["Tumor Size"], errors="coerce")
    grade = _parse_seer_grade(raw["Grade"])
    lymph_nodes_pos = (
        pd.to_numeric(raw["Reginol Node Positive"], errors="coerce")
        .fillna(0)
        .clip(lower=0)
        .astype(int)
    )
    metastasis_flag = (raw["A Stage"].astype(str).str.strip() == "Distant").astype(int)
    # Every patient in this SEER surgical-pathology cohort underwent lymph node examination (>=1 node).
    treatment_received = (
        pd.to_numeric(raw["Regional Node Examined"], errors="coerce").fillna(0) > 0
    ).astype(int)

    df = pd.DataFrame(
        {
            "record_id": [f"SEER_BRCA_{i:05d}" for i in range(len(raw))],
            "source_dataset": slug,
            "cancer_organ": "Breast Cancer",
            "age": pd.to_numeric(raw["Age"], errors="coerce").astype(float),
            "tumor_size_mm": tumor_size_mm.astype(float),
            "roi_area_pct_proxy": np.nan,
            "grade": grade.astype(float),
            "lymph_nodes_pos": lymph_nodes_pos,
            "metastasis_flag": metastasis_flag,
            "treatment_received": treatment_received,
            "stage_label": stage_label,
            "survival_months": pd.to_numeric(raw["Survival Months"], errors="coerce").astype(float),
            "favorable_outcome": (raw["Status"].astype(str).str.strip() == "Alive").astype(int),
        }
    )
    meta = {
        "slug": slug,
        "csv_file": csv_path.name,
        "raw_rows": raw_rows,
        "exact_duplicates_dropped": dedup_dropped,
        "harmonized_rows": int(len(df)),
    }
    return df, meta


def load_metabric_breast_cancer() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download and harmonize ``raghadalharbi/breast-cancer-gene-expression-profiles-metabric``."""
    slug = "raghadalharbi/breast-cancer-gene-expression-profiles-metabric"
    dataset_dir = Path(kagglehub.dataset_download(slug))
    csv_path = dataset_dir / "METABRIC_RNA_Mutation.csv"
    use_cols = [
        "patient_id",
        "age_at_diagnosis",
        "type_of_breast_surgery",
        "chemotherapy",
        "neoplasm_histologic_grade",
        "hormone_therapy",
        "lymph_nodes_examined_positive",
        "overall_survival_months",
        "overall_survival",
        "radio_therapy",
        "tumor_size",
        "tumor_stage",
    ]
    raw = pd.read_csv(csv_path, usecols=use_cols, low_memory=False)
    raw_rows = int(len(raw))
    raw = raw.drop_duplicates(subset=["patient_id"]).reset_index(drop=True)

    valid_stage = raw["tumor_stage"].isin([1.0, 2.0, 3.0, 4.0])
    raw = raw.loc[valid_stage].reset_index(drop=True)

    stage_label = (raw["tumor_stage"].astype(int) - 1).astype(int)
    has_tx = (
        raw["type_of_breast_surgery"].notna()
        | (pd.to_numeric(raw["chemotherapy"], errors="coerce").fillna(0) == 1)
        | (pd.to_numeric(raw["hormone_therapy"], errors="coerce").fillna(0) == 1)
        | (pd.to_numeric(raw["radio_therapy"], errors="coerce").fillna(0) == 1)
    ).astype(int)

    df = pd.DataFrame(
        {
            "record_id": [f"METABRIC_BRCA_{int(pid):05d}" for pid in raw["patient_id"]],
            "source_dataset": slug,
            "cancer_organ": "Breast Cancer",
            "age": pd.to_numeric(raw["age_at_diagnosis"], errors="coerce").astype(float),
            "tumor_size_mm": pd.to_numeric(raw["tumor_size"], errors="coerce").astype(float),
            "roi_area_pct_proxy": np.nan,
            "grade": pd.to_numeric(raw["neoplasm_histologic_grade"], errors="coerce").astype(float),
            "lymph_nodes_pos": (
                pd.to_numeric(raw["lymph_nodes_examined_positive"], errors="coerce")
                .fillna(0)
                .clip(lower=0)
                .astype(int)
            ),
            "metastasis_flag": (stage_label == 3).astype(int),
            "treatment_received": has_tx,
            "stage_label": stage_label,
            "survival_months": pd.to_numeric(
                raw["overall_survival_months"], errors="coerce"
            ).astype(float),
            "favorable_outcome": pd.to_numeric(
                raw["overall_survival"], errors="coerce"
            ).astype(int),
        }
    )
    meta = {
        "slug": slug,
        "csv_file": csv_path.name,
        "raw_rows": raw_rows,
        "dropped_un_staged_or_stage0": raw_rows - int(len(df)),
        "harmonized_rows": int(len(df)),
    }
    return df, meta


def load_lung_cancer_clinical() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Download and harmonize ``zkskhurram/lung-cancer-clinical-dataset-20152025``."""
    slug = "zkskhurram/lung-cancer-clinical-dataset-20152025"
    dataset_dir = Path(kagglehub.dataset_download(slug))
    csv_path = dataset_dir / "lung_cancer_dataset.csv"
    raw = pd.read_csv(csv_path)
    raw_rows = int(len(raw))
    raw = raw.drop_duplicates(subset=["Patient_ID"]).reset_index(drop=True)

    stage_map = {"Stage I": 0, "Stage II": 1, "Stage III": 2, "Stage IV": 3}
    stage_label = raw["Cancer_Stage"].astype(str).str.strip().map(stage_map)
    valid_mask = stage_label.notna() & raw["Survived"].isin(["Yes", "No"])
    raw = raw.loc[valid_mask].reset_index(drop=True)
    stage_label = stage_label.loc[valid_mask].astype(int).reset_index(drop=True)

    tumor_size_mm = pd.to_numeric(raw["Tumor_Size_cm"], errors="coerce") * 10.0
    treatment_str = raw["Treatment"].astype(str).str.strip()
    treatment_received = (
        raw["Treatment"].notna() & ~treatment_str.isin(["", "None", "No Treatment", "Palliative Care"])
    ).astype(int)

    df = pd.DataFrame(
        {
            "record_id": [f"ZKS_LUNG_{pid}" for pid in raw["Patient_ID"].astype(str)],
            "source_dataset": slug,
            "cancer_organ": "Lung and Colon Cancer",
            "age": pd.to_numeric(raw["Age"], errors="coerce").astype(float),
            "tumor_size_mm": tumor_size_mm.astype(float),
            "roi_area_pct_proxy": np.nan,
            "grade": np.nan,  # Not recorded in source; imputed cleanly via train stage median
            "lymph_nodes_pos": 0,
            "metastasis_flag": (raw["Metastasis"].astype(str).str.strip() == "Yes").astype(int),
            "treatment_received": treatment_received,
            "stage_label": stage_label,
            "survival_months": pd.to_numeric(raw["Survival_Months"], errors="coerce").astype(float),
            "favorable_outcome": (raw["Survived"].astype(str).str.strip() == "Yes").astype(int),
        }
    )
    meta = {
        "slug": slug,
        "csv_file": csv_path.name,
        "raw_rows": raw_rows,
        "harmonized_rows": int(len(df)),
    }
    return df, meta


def audit_skipped_datasets() -> list[dict[str, Any]]:
    """Record exact audit findings for probed Kaggle datasets excluded from Stage 2."""
    return [
        {
            "requested_slug": "reihanamd/breast-cancer-survival",
            "resolved_slug": "reihanenamdari/breast-cancer",
            "status": "resolved_and_included",
            "reason": "Requested slug returned HTTP 403; exact SEER breast cancer dataset found under reihanenamdari/breast-cancer and included.",
        },
        {
            "requested_slug": "zkskhurram/lung-cancer-dataset",
            "resolved_slug": "zkskhurram/lung-cancer-clinical-dataset-20152025",
            "status": "resolved_and_included",
            "reason": "Requested slug returned HTTP 403; exact lung clinical dataset found under zkskhurram/lung-cancer-clinical-dataset-20152025 and included.",
        },
        {
            "requested_slug": "rashadmammadov/lung-cancer-prediction",
            "resolved_slug": "rashadrmammadov/lung-cancer-prediction",
            "status": "skipped",
            "reason": "Requested slug returned HTTP 403; resolved slug (23,658 rows) lacks survival status/outcome (favorable_outcome) and has uncorrelated uniform tumor size (~55.5 mm) and survival (~59.8 mo) across all four stages.",
        },
        {
            "requested_slug": "sashankavs/cancer-treatment-performance-dashboard-dataset",
            "resolved_slug": "olagokeblissman/cancer-treatment-performance-dashboard-dataset",
            "status": "skipped",
            "reason": "Requested slug returned HTTP 403; resolved Excel dataset (450 rows) lacks tumor_size_mm, age, and survival_months.",
        },
        {
            "requested_slug": "yasserh/breast-cancer-dataset",
            "resolved_slug": "yasserh/breast-cancer-dataset",
            "status": "skipped",
            "reason": "WDBC FNA cytology features only (569 rows); lacks stage_label, survival_months, and vital status.",
        },
        {
            "requested_slug": "mysarahmadbhat/lung-cancer",
            "resolved_slug": "mysarahmadbhat/lung-cancer",
            "status": "skipped",
            "reason": "Symptom survey only (309 rows); lacks stage_label, tumor_size_mm, and survival_months.",
        },
    ]


def _fit_train_imputers(train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit median imputation statistics exclusively on the training split."""
    age_median = float(train_df["age"].median())
    global_size_median = float(train_df["tumor_size_mm"].median())
    size_by_organ_stage: dict[tuple[str, int], float] = {}
    for (organ, stage), grp in train_df.groupby(["cancer_organ", "stage_label"]):
        med = grp["tumor_size_mm"].median()
        if pd.notna(med):
            size_by_organ_stage[(str(organ), int(stage))] = float(med)
    size_by_stage: dict[int, float] = {}
    for stage, grp in train_df.groupby("stage_label"):
        med = grp["tumor_size_mm"].median()
        if pd.notna(med):
            size_by_stage[int(stage)] = float(med)

    global_grade_median = int(round(float(train_df["grade"].median())))
    grade_by_stage: dict[int, int] = {}
    for stage, grp in train_df.groupby("stage_label"):
        med = grp["grade"].median()
        if pd.notna(med):
            grade_by_stage[int(stage)] = int(np.clip(round(float(med)), 1, 4))

    surv_median = float(train_df["survival_months"].median())
    return {
        "age_median": age_median,
        "global_size_median": global_size_median,
        "size_by_organ_stage": {f"{k[0]}|{k[1]}": v for k, v in size_by_organ_stage.items()},
        "size_by_stage": {str(k): v for k, v in size_by_stage.items()},
        "global_grade_median": global_grade_median,
        "grade_by_stage": {str(k): v for k, v in grade_by_stage.items()},
        "survival_months_median": surv_median,
    }


def _apply_imputers(df: pd.DataFrame, imputers: dict[str, Any]) -> pd.DataFrame:
    """Apply train-fitted imputers, clipping, ROI area proxy mapping, and dtypes."""
    out = df.copy()
    out["age"] = out["age"].fillna(imputers["age_median"]).astype(float)

    missing_size = out["tumor_size_mm"].isna()
    if missing_size.any():
        for idx in out.index[missing_size]:
            organ = str(out.at[idx, "cancer_organ"])
            stage = int(out.at[idx, "stage_label"])
            val = imputers["size_by_organ_stage"].get(
                f"{organ}|{stage}",
                imputers["size_by_stage"].get(str(stage), imputers["global_size_median"]),
            )
            out.at[idx, "tumor_size_mm"] = float(val)

    out["tumor_size_mm"] = out["tumor_size_mm"].clip(lower=1.0, upper=200.0).astype(float)
    out["roi_area_pct_proxy"] = compute_roi_area_pct_proxy(out["tumor_size_mm"]).astype(float)

    missing_grade = out["grade"].isna()
    if missing_grade.any():
        for idx in out.index[missing_grade]:
            stage = int(out.at[idx, "stage_label"])
            out.at[idx, "grade"] = float(
                imputers["grade_by_stage"].get(str(stage), imputers["global_grade_median"])
            )
    out["grade"] = out["grade"].round().clip(lower=1, upper=4).astype(int)

    out["lymph_nodes_pos"] = out["lymph_nodes_pos"].fillna(0).clip(lower=0).astype(int)
    out["metastasis_flag"] = out["metastasis_flag"].fillna(0).clip(0, 1).astype(int)
    out["treatment_received"] = out["treatment_received"].fillna(0).clip(0, 1).astype(int)
    out["stage_label"] = out["stage_label"].astype(int)
    out["survival_months"] = (
        out["survival_months"]
        .fillna(imputers["survival_months_median"])
        .clip(lower=0.0)
        .astype(float)
    )
    out["favorable_outcome"] = out["favorable_outcome"].astype(int)
    return out[STANDARD_COLUMNS]


def split_stratified(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Perform 70/15/15 StratifiedShuffleSplit by (stage_label, cancer_organ) and fit imputers on train."""
    strat_key = df["stage_label"].astype(str) + "__" + df["cancer_organ"].astype(str)

    sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(sss_outer.split(df, strat_key))

    temp_df = df.iloc[temp_idx]
    temp_strat = strat_key.iloc[temp_idx]
    sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
    val_rel_idx, test_rel_idx = next(sss_inner.split(temp_df, temp_strat))

    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]

    train_raw = df.iloc[train_idx].reset_index(drop=True)
    val_raw = df.iloc[val_idx].reset_index(drop=True)
    test_raw = df.iloc[test_idx].reset_index(drop=True)

    imputers = _fit_train_imputers(train_raw)
    train_df = _apply_imputers(train_raw, imputers)
    val_df = _apply_imputers(val_raw, imputers)
    test_df = _apply_imputers(test_raw, imputers)
    unified_df = _apply_imputers(df.reset_index(drop=True), imputers)
    return unified_df, train_df, val_df, test_df, imputers


def verify_clinical_splits(
    unified_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Verify zero NaNs, exact stage totals, valid ranges, and zero ID overlap across splits."""
    for name, frame in [
        ("unified", unified_df),
        ("train", train_df),
        ("val", val_df),
        ("test", test_df),
    ]:
        if list(frame.columns) != STANDARD_COLUMNS:
            raise ValueError(f"{name} columns mismatch: {list(frame.columns)}")
        null_counts = frame.isna().sum()
        if int(null_counts.sum()) != 0:
            raise ValueError(f"{name} contains NaNs: {null_counts[null_counts > 0].to_dict()}")
        if not np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy()).all():
            raise ValueError(f"{name} contains non-finite numeric values")

    train_ids = set(train_df["record_id"])
    val_ids = set(val_df["record_id"])
    test_ids = set(test_df["record_id"])
    if train_ids & val_ids or train_ids & test_ids or val_ids & test_ids:
        raise ValueError("Row overlap detected across train/val/test record_ids")
    if len(train_df) + len(val_df) + len(test_df) != len(unified_df):
        raise ValueError("Split row counts do not sum to unified row count")

    for stage in sorted(STAGE_NAMES):
        u_cnt = int((unified_df["stage_label"] == stage).sum())
        s_cnt = int(
            (train_df["stage_label"] == stage).sum()
            + (val_df["stage_label"] == stage).sum()
            + (test_df["stage_label"] == stage).sum()
        )
        if u_cnt != s_cnt:
            raise ValueError(f"Stage {stage} count mismatch: unified={u_cnt} vs splits={s_cnt}")

    assert unified_df["tumor_size_mm"].between(1.0, 200.0).all()
    assert unified_df["roi_area_pct_proxy"].between(0.5, 65.0).all()
    assert unified_df["grade"].isin([1, 2, 3, 4]).all()
    assert (unified_df["lymph_nodes_pos"] >= 0).all()
    assert unified_df["metastasis_flag"].isin([0, 1]).all()
    assert unified_df["treatment_received"].isin([0, 1]).all()
    assert unified_df["stage_label"].isin([0, 1, 2, 3]).all()
    assert unified_df["favorable_outcome"].isin([0, 1]).all()

    return {
        "zero_nans_verified": True,
        "zero_overlap_verified": True,
        "stage_totals_verified": True,
        "total_rows": int(len(unified_df)),
        "split_rows": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
    }


def _compute_summary(
    unified_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    source_metas: list[dict[str, Any]],
    imputers: dict[str, Any],
    verification: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    stage_stats: dict[str, Any] = {}
    for stage, stage_name in STAGE_NAMES.items():
        sub = unified_df[unified_df["stage_label"] == stage]
        stage_stats[stage_name] = {
            "stage_label": int(stage),
            "count": int(len(sub)),
            "train_count": int((train_df["stage_label"] == stage).sum()),
            "val_count": int((val_df["stage_label"] == stage).sum()),
            "test_count": int((test_df["stage_label"] == stage).sum()),
            "favorable_outcome_rate": round(float(sub["favorable_outcome"].mean()), 6),
            "tumor_size_mm_mean": round(float(sub["tumor_size_mm"].mean()), 4),
            "roi_area_pct_proxy_mean": round(float(sub["roi_area_pct_proxy"].mean()), 4),
            "survival_months_mean": round(float(sub["survival_months"].mean()), 4),
            "metastasis_rate": round(float(sub["metastasis_flag"].mean()), 6),
        }

    column_stats: dict[str, Any] = {}
    for col in STANDARD_COLUMNS:
        s = unified_df[col]
        if pd.api.types.is_numeric_dtype(s):
            column_stats[col] = {
                "dtype": str(s.dtype),
                "nulls": int(s.isna().sum()),
                "min": round(float(s.min()), 6),
                "median": round(float(s.median()), 6),
                "mean": round(float(s.mean()), 6),
                "std": round(float(s.std()), 6),
                "max": round(float(s.max()), 6),
            }
        else:
            column_stats[col] = {
                "dtype": str(s.dtype),
                "nulls": int(s.isna().sum()),
                "nunique": int(s.nunique()),
                "top_values": {str(k): int(v) for k, v in s.value_counts().head(10).items()},
            }

    return {
        "seed": seed,
        "total_rows": int(len(unified_df)),
        "columns": STANDARD_COLUMNS,
        "rows_per_source_dataset": {
            str(k): int(v) for k, v in unified_df["source_dataset"].value_counts().items()
        },
        "rows_per_cancer_organ": {
            str(k): int(v) for k, v in unified_df["cancer_organ"].value_counts().items()
        },
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "stage_distribution_and_outcomes": stage_stats,
        "organ_x_stage_counts": {
            f"{organ}|{STAGE_NAMES[int(stage)]}": int(cnt)
            for (organ, stage), cnt in unified_df.groupby(["cancer_organ", "stage_label"])
            .size()
            .items()
        },
        "source_dataset_ingestion": source_metas,
        "audited_datasets": audit_skipped_datasets(),
        "train_fitted_imputers": imputers,
        "verification": verification,
        "column_stats": column_stats,
    }


def build_stage2_clinical_datasets(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = 42,
) -> dict[str, Any]:
    """Download, harmonize, split, verify, and persist Stage-2 clinical datasets."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seer_df, seer_meta = load_seer_breast_cancer()
    metabric_df, metabric_meta = load_metabric_breast_cancer()
    lung_df, lung_meta = load_lung_cancer_clinical()

    combined = pd.concat([seer_df, metabric_df, lung_df], ignore_index=True)
    unified_df, train_df, val_df, test_df, imputers = split_stratified(combined, seed=seed)
    verification = verify_clinical_splits(unified_df, train_df, val_df, test_df)

    summary = _compute_summary(
        unified_df=unified_df,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        source_metas=[seer_meta, metabric_meta, lung_meta],
        imputers=imputers,
        verification=verification,
        seed=seed,
    )

    unified_df.to_csv(out_dir / "unified_clinical_staging.csv", index=False)
    train_df.to_csv(out_dir / "clinical_train.csv", index=False)
    val_df.to_csv(out_dir / "clinical_val.csv", index=False)
    test_df.to_csv(out_dir / "clinical_test.csv", index=False)
    with open(out_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def load_clinical_splits(
    data_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load persisted clinical train/val/test splits."""
    base = Path(data_dir)
    return (
        pd.read_csv(base / "clinical_train.csv"),
        pd.read_csv(base / "clinical_val.csv"),
        pd.read_csv(base / "clinical_test.csv"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build harmonized Stage-2 clinical datasets.")
    parser.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = build_stage2_clinical_datasets(output_dir=args.output_dir, seed=args.seed)
    print(f"Saved unified clinical dataset and splits to: {args.output_dir}")
    print(f"Total rows: {summary['total_rows']} | Splits: {summary['split_sizes']}")
    print("Rows per source_dataset:", summary["rows_per_source_dataset"])
    print("Rows per cancer_organ:", summary["rows_per_cancer_organ"])
    print("Stage distribution & outcomes:")
    for stage_name, stats in summary["stage_distribution_and_outcomes"].items():
        print(
            f"  {stage_name}: n={stats['count']} "
            f"(train={stats['train_count']}, val={stats['val_count']}, test={stats['test_count']}) | "
            f"favorable={stats['favorable_outcome_rate']:.4f} | "
            f"size_mm={stats['tumor_size_mm_mean']:.2f} | "
            f"roi_pct={stats['roi_area_pct_proxy_mean']:.2f} | "
            f"surv_mo={stats['survival_months_mean']:.2f}"
        )
    print("Verification:", summary["verification"])


if __name__ == "__main__":
    main()
