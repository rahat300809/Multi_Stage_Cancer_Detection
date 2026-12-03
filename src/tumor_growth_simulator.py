"""Biophysical Tumor Growth ODE Simulator, Untreated Progression Estimator,
and Visual Future Size-Projection Overlay for Pan-Cancer Multi-Organ Analysis.

Models literature-grounded Gompertzian tumor growth kinetics across all 26
subclasses in `obulisainaren/multi-cancer`, projects untreated volumetric /
diameter / area progression with uncertainty bounds, estimates critical
intervention windows, and renders 300-DPI 4-panel clinical projection reports.

All outputs are computational research simulations and are NOT a substitute
for clinical staging, pathology review, or oncologist evaluation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


CLINICAL_DISCLAIMER: str = (
    "RESEARCH SIMULATION DISCLAIMER: Projected tumor kinetics, Gompertz growth "
    "trajectories, curability decay curves, and critical intervention windows are "
    "computational estimates derived from published subtype volume-doubling-time "
    "(VDT) literature and image-derived ROI burden. This tool is for academic "
    "research only and MUST NOT replace histopathological staging, radiological "
    "measurement, or licensed oncologist clinical decision-making."
)

DEFAULT_HORIZONS_DAYS: Tuple[int, ...] = (0, 30, 60, 90, 180, 365)
_MAX_SIM_DAYS: int = 3650  # 10-year horizon for slow-growing / indolent tumors


# ---------------------------------------------------------------------------
# 1. Literature-Grounded Subtype Tumor Kinetics Table (All 26 Subclasses)
# ---------------------------------------------------------------------------
# References informing VDT and staging thresholds:
# - Brain Glioma (GBM/HGG): Stensjoen et al., Neuro-Oncology 2015 (median VDT ~30-50d)
# - Brain Meningioma: Nakamura et al., Neurosurgery 2003; Lee et al. (VDT ~350-600d)
# - Brain Pituitary Tumor: Honegger et al. (VDT ~300-450d)
# - Lung ACA / SCC: Hasegawa et al., Br J Radiol 2000; Mackintosh et al. (ACA ~180d, SCC ~95d)
# - Colon ACA: Bolin et al., Cancer; Burke et al. (VDT ~130-150d)
# - Breast Malignant: Peer et al., Cancer 1993; Weedon-Fekjaer et al. (VDT ~100-150d)
# - Kidney Tumor (RCC): Bosniak et al., Radiology; Chawla et al., J Urol 2006 (VDT ~220d)
# - Oral SCC: Jensen et al., Oral Oncol; Nishimura et al. (VDT ~60-90d)
# - Lymphomas (MCL/FL/CLL) & ALL Blasts: Tubiana; Steel; hematologic blast doubling kinetics
# - Cervical Dysplasia (HSIL/LSIL): Ostor 1993; FIGO 2018 cervical lesion thresholds

SUBTYPE_GROWTH_KINETICS: Dict[str, Dict[str, Any]] = {
    # --- Acute Lymphoblastic Leukemia (ALL) ---
    "all_benign": {
        "organ": "ALL",
        "clinical_entity": "Normal / Benign Hematogone Lymphocyte Profile",
        "is_benign": True,
        "growth_mode": "indolent_benign",
        "vdt_days_median": None,
        "vdt_days_low": None,
        "vdt_days_high": None,
        "max_diameter_mm": 40.0,
        "max_area_pct": 50.0,
        "critical_diameter_mm": 35.0,
        "critical_area_pct": 40.0,
        "stage_boundaries_mm": (15.0, 25.0, 35.0),
        "stage_boundaries_area_pct": (12.0, 22.0, 35.0),
        "literature_source": "Benign physiological marrow/blood lymphocytes (non-proliferative).",
    },
    "all_early": {
        "organ": "ALL",
        "clinical_entity": "Acute Lymphoblastic Leukemia — Early Precursor (L1)",
        "is_benign": False,
        "growth_mode": "hematologic_cellular",
        "vdt_days_median": 24.0,
        "vdt_days_low": 14.0,
        "vdt_days_high": 36.0,
        "max_diameter_mm": 95.0,
        "max_area_pct": 85.0,
        "critical_diameter_mm": 45.0,
        "critical_area_pct": 38.0,
        "stage_boundaries_mm": (18.0, 30.0, 45.0),
        "stage_boundaries_area_pct": (14.0, 25.0, 38.0),
        "literature_source": "Acute leukemic blast cellular doubling kinetics (14-36d marrow/smear burden).",
    },
    "all_pre": {
        "organ": "ALL",
        "clinical_entity": "Acute Lymphoblastic Leukemia — Pre-B / Pre-T Blast (L2)",
        "is_benign": False,
        "growth_mode": "hematologic_cellular",
        "vdt_days_median": 18.0,
        "vdt_days_low": 12.0,
        "vdt_days_high": 28.0,
        "max_diameter_mm": 95.0,
        "max_area_pct": 88.0,
        "critical_diameter_mm": 42.0,
        "critical_area_pct": 36.0,
        "stage_boundaries_mm": (16.0, 28.0, 42.0),
        "stage_boundaries_area_pct": (12.0, 24.0, 36.0),
        "literature_source": "Precursor ALL rapid cellular blast proliferation (12-28d doubling).",
    },
    "all_pro": {
        "organ": "ALL",
        "clinical_entity": "Acute Lymphoblastic Leukemia — Pro-Lymphoblast (L3/Aggressive)",
        "is_benign": False,
        "growth_mode": "hematologic_cellular",
        "vdt_days_median": 14.0,
        "vdt_days_low": 9.0,
        "vdt_days_high": 22.0,
        "max_diameter_mm": 100.0,
        "max_area_pct": 90.0,
        "critical_diameter_mm": 40.0,
        "critical_area_pct": 35.0,
        "stage_boundaries_mm": (15.0, 26.0, 40.0),
        "stage_boundaries_area_pct": (12.0, 22.0, 35.0),
        "literature_source": "High-proliferative-fraction lymphoblast kinetics (~14d doubling).",
    },

    # --- Brain Cancer ---
    "brain_glioma": {
        "organ": "Brain Cancer",
        "clinical_entity": "Glioma (High-Grade / Glioblastoma-Spectrum)",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 45.0,
        "vdt_days_low": 24.0,
        "vdt_days_high": 90.0,
        "max_diameter_mm": 90.0,
        "max_area_pct": 68.0,
        "critical_diameter_mm": 45.0,
        "critical_area_pct": 28.0,
        "stage_boundaries_mm": (20.0, 32.0, 45.0),
        "stage_boundaries_area_pct": (10.0, 18.0, 28.0),
        "literature_source": "Stensjoen et al. (2015): untreated HGG/GBM median VDT ~30-50d (24-90d).",
    },
    "brain_menin": {
        "organ": "Brain Cancer",
        "clinical_entity": "Intracranial Meningioma",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 450.0,
        "vdt_days_low": 250.0,
        "vdt_days_high": 800.0,
        "max_diameter_mm": 85.0,
        "max_area_pct": 62.0,
        "critical_diameter_mm": 50.0,
        "critical_area_pct": 32.0,
        "stage_boundaries_mm": (20.0, 35.0, 50.0),
        "stage_boundaries_area_pct": (10.0, 20.0, 32.0),
        "literature_source": "Nakamura et al. (2003): meningioma slow volumetric VDT ~250-800d.",
    },
    "brain_tumor": {
        "organ": "Brain Cancer",
        "clinical_entity": "Pituitary / Sellar Neoplasm",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 380.0,
        "vdt_days_low": 200.0,
        "vdt_days_high": 700.0,
        "max_diameter_mm": 65.0,
        "max_area_pct": 55.0,
        "critical_diameter_mm": 35.0,
        "critical_area_pct": 25.0,
        "stage_boundaries_mm": (10.0, 22.0, 35.0),
        "stage_boundaries_area_pct": (8.0, 16.0, 25.0),
        "literature_source": "Honegger et al.: pituitary adenoma VDT ~380d; macroadenoma chiasm risk >=35mm.",
    },

    # --- Breast Cancer ---
    "breast_benign": {
        "organ": "Breast Cancer",
        "clinical_entity": "Benign Breast Lesion (Fibroadenoma / Normal Parenchyma)",
        "is_benign": True,
        "growth_mode": "indolent_benign",
        "vdt_days_median": None,
        "vdt_days_low": None,
        "vdt_days_high": None,
        "max_diameter_mm": 50.0,
        "max_area_pct": 50.0,
        "critical_diameter_mm": 50.0,
        "critical_area_pct": 40.0,
        "stage_boundaries_mm": (20.0, 35.0, 50.0),
        "stage_boundaries_area_pct": (12.0, 24.0, 40.0),
        "literature_source": "Benign breast tissue / stable fibroadenoma (no malignant progression).",
    },
    "breast_malignant": {
        "organ": "Breast Cancer",
        "clinical_entity": "Invasive Breast Carcinoma",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 120.0,
        "vdt_days_low": 70.0,
        "vdt_days_high": 210.0,
        "max_diameter_mm": 125.0,
        "max_area_pct": 78.0,
        "critical_diameter_mm": 50.0,
        "critical_area_pct": 34.0,
        "stage_boundaries_mm": (20.0, 35.0, 50.0),
        "stage_boundaries_area_pct": (12.0, 22.0, 34.0),
        "literature_source": "Peer et al. / Weedon-Fekjaer et al.: invasive breast cancer VDT ~120d (70-210d).",
    },

    # --- Cervical Cancer ---
    "cervix_dyk": {
        "organ": "Cervical Cancer",
        "clinical_entity": "Cervical Dyskeratosis / High-Grade Squamous Lesion (HSIL)",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 160.0,
        "vdt_days_low": 90.0,
        "vdt_days_high": 260.0,
        "max_diameter_mm": 80.0,
        "max_area_pct": 72.0,
        "critical_diameter_mm": 40.0,
        "critical_area_pct": 32.0,
        "stage_boundaries_mm": (15.0, 28.0, 40.0),
        "stage_boundaries_area_pct": (12.0, 22.0, 32.0),
        "literature_source": "FIGO cervical invasive threshold >=40mm (IB3); HSIL progression kinetics ~160d.",
    },
    "cervix_koc": {
        "organ": "Cervical Cancer",
        "clinical_entity": "Cervical Koilocytosis / HPV-Associated LSIL (CIN1)",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 290.0,
        "vdt_days_low": 160.0,
        "vdt_days_high": 480.0,
        "max_diameter_mm": 70.0,
        "max_area_pct": 65.0,
        "critical_diameter_mm": 40.0,
        "critical_area_pct": 32.0,
        "stage_boundaries_mm": (15.0, 28.0, 40.0),
        "stage_boundaries_area_pct": (12.0, 22.0, 32.0),
        "literature_source": "Ostor (1993): indolent HPV-koilocytotic intraepithelial progression ~290d.",
    },
    "cervix_mep": {
        "organ": "Cervical Cancer",
        "clinical_entity": "Cervical Squamous Metaplastic Epithelium (Benign)",
        "is_benign": True,
        "growth_mode": "indolent_benign",
        "vdt_days_median": None,
        "vdt_days_low": None,
        "vdt_days_high": None,
        "max_diameter_mm": 40.0,
        "max_area_pct": 50.0,
        "critical_diameter_mm": 40.0,
        "critical_area_pct": 35.0,
        "stage_boundaries_mm": (15.0, 25.0, 40.0),
        "stage_boundaries_area_pct": (12.0, 22.0, 35.0),
        "literature_source": "Physiological cervical metaplasia (benign).",
    },
    "cervix_pab": {
        "organ": "Cervical Cancer",
        "clinical_entity": "Cervical Parabasal Epithelial Cells (Benign)",
        "is_benign": True,
        "growth_mode": "indolent_benign",
        "vdt_days_median": None,
        "vdt_days_low": None,
        "vdt_days_high": None,
        "max_diameter_mm": 40.0,
        "max_area_pct": 50.0,
        "critical_diameter_mm": 40.0,
        "critical_area_pct": 35.0,
        "stage_boundaries_mm": (15.0, 25.0, 40.0),
        "stage_boundaries_area_pct": (12.0, 22.0, 35.0),
        "literature_source": "Normal parabasal cervical cytology (benign).",
    },
    "cervix_sfi": {
        "organ": "Cervical Cancer",
        "clinical_entity": "Cervical Superficial-Intermediate Cells (Normal)",
        "is_benign": True,
        "growth_mode": "indolent_benign",
        "vdt_days_median": None,
        "vdt_days_low": None,
        "vdt_days_high": None,
        "max_diameter_mm": 40.0,
        "max_area_pct": 50.0,
        "critical_diameter_mm": 40.0,
        "critical_area_pct": 35.0,
        "stage_boundaries_mm": (15.0, 25.0, 40.0),
        "stage_boundaries_area_pct": (12.0, 22.0, 35.0),
        "literature_source": "Normal superficial-intermediate cervical epithelium (benign).",
    },

    # --- Kidney Cancer ---
    "kidney_normal": {
        "organ": "Kidney Cancer",
        "clinical_entity": "Normal Renal Parenchyma",
        "is_benign": True,
        "growth_mode": "indolent_benign",
        "vdt_days_median": None,
        "vdt_days_low": None,
        "vdt_days_high": None,
        "max_diameter_mm": 70.0,
        "max_area_pct": 50.0,
        "critical_diameter_mm": 70.0,
        "critical_area_pct": 40.0,
        "stage_boundaries_mm": (40.0, 55.0, 70.0),
        "stage_boundaries_area_pct": (15.0, 26.0, 40.0),
        "literature_source": "Normal renal cortex / parenchyma (no neoplasm).",
    },
    "kidney_tumor": {
        "organ": "Kidney Cancer",
        "clinical_entity": "Renal Cell Carcinoma (RCC)",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 220.0,
        "vdt_days_low": 100.0,
        "vdt_days_high": 450.0,
        "max_diameter_mm": 150.0,
        "max_area_pct": 78.0,
        "critical_diameter_mm": 70.0,
        "critical_area_pct": 36.0,
        "stage_boundaries_mm": (40.0, 55.0, 70.0),
        "stage_boundaries_area_pct": (14.0, 24.0, 36.0),
        "literature_source": "Chawla et al. (2006) / Bosniak: renal mass VDT ~220d (100-450d); T2 >=70mm.",
    },

    # --- Lung and Colon Cancer ---
    "colon_aca": {
        "organ": "Lung and Colon Cancer",
        "clinical_entity": "Colon Adenocarcinoma",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 140.0,
        "vdt_days_low": 90.0,
        "vdt_days_high": 220.0,
        "max_diameter_mm": 120.0,
        "max_area_pct": 80.0,
        "critical_diameter_mm": 65.0,
        "critical_area_pct": 35.0,
        "stage_boundaries_mm": (25.0, 45.0, 65.0),
        "stage_boundaries_area_pct": (12.0, 23.0, 35.0),
        "literature_source": "Bolin et al. / Burke et al.: colorectal adenocarcinoma VDT ~140d (90-220d).",
    },
    "colon_bnt": {
        "organ": "Lung and Colon Cancer",
        "clinical_entity": "Benign Colonic Mucosa / Adenoma",
        "is_benign": True,
        "growth_mode": "indolent_benign",
        "vdt_days_median": None,
        "vdt_days_low": None,
        "vdt_days_high": None,
        "max_diameter_mm": 60.0,
        "max_area_pct": 50.0,
        "critical_diameter_mm": 60.0,
        "critical_area_pct": 35.0,
        "stage_boundaries_mm": (25.0, 45.0, 60.0),
        "stage_boundaries_area_pct": (12.0, 23.0, 35.0),
        "literature_source": "Benign colonic tissue (no invasive progression).",
    },
    "lung_aca": {
        "organ": "Lung and Colon Cancer",
        "clinical_entity": "Lung Adenocarcinoma",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 180.0,
        "vdt_days_low": 120.0,
        "vdt_days_high": 300.0,
        "max_diameter_mm": 130.0,
        "max_area_pct": 78.0,
        "critical_diameter_mm": 70.0,
        "critical_area_pct": 35.0,
        "stage_boundaries_mm": (30.0, 50.0, 70.0),
        "stage_boundaries_area_pct": (12.0, 23.0, 35.0),
        "literature_source": "Hasegawa et al. (2000): lung adenocarcinoma VDT ~180d (120-300d); T4 >70mm.",
    },
    "lung_bnt": {
        "organ": "Lung and Colon Cancer",
        "clinical_entity": "Benign Lung Parenchyma",
        "is_benign": True,
        "growth_mode": "indolent_benign",
        "vdt_days_median": None,
        "vdt_days_low": None,
        "vdt_days_high": None,
        "max_diameter_mm": 60.0,
        "max_area_pct": 50.0,
        "critical_diameter_mm": 60.0,
        "critical_area_pct": 35.0,
        "stage_boundaries_mm": (30.0, 50.0, 70.0),
        "stage_boundaries_area_pct": (12.0, 23.0, 35.0),
        "literature_source": "Normal / benign pulmonary alveolar architecture.",
    },
    "lung_scc": {
        "organ": "Lung and Colon Cancer",
        "clinical_entity": "Lung Squamous Cell Carcinoma",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 95.0,
        "vdt_days_low": 65.0,
        "vdt_days_high": 140.0,
        "max_diameter_mm": 135.0,
        "max_area_pct": 80.0,
        "critical_diameter_mm": 70.0,
        "critical_area_pct": 35.0,
        "stage_boundaries_mm": (30.0, 50.0, 70.0),
        "stage_boundaries_area_pct": (12.0, 23.0, 35.0),
        "literature_source": "Mackintosh et al. / Usuda et al.: lung SCC median VDT ~95d (65-140d).",
    },

    # --- Lymphoma ---
    "lymph_cll": {
        "organ": "Lymphoma",
        "clinical_entity": "Chronic Lymphocytic Leukemia / Small Lymphocytic Lymphoma",
        "is_benign": False,
        "growth_mode": "hematologic_cellular",
        "vdt_days_median": 300.0,
        "vdt_days_low": 180.0,
        "vdt_days_high": 540.0,
        "max_diameter_mm": 110.0,
        "max_area_pct": 82.0,
        "critical_diameter_mm": 60.0,
        "critical_area_pct": 40.0,
        "stage_boundaries_mm": (25.0, 42.0, 60.0),
        "stage_boundaries_area_pct": (14.0, 26.0, 40.0),
        "literature_source": "Montserrat et al.: indolent CLL lymphocyte doubling ~300d (180-540d).",
    },
    "lymph_fl": {
        "organ": "Lymphoma",
        "clinical_entity": "Follicular Lymphoma",
        "is_benign": False,
        "growth_mode": "hematologic_cellular",
        "vdt_days_median": 240.0,
        "vdt_days_low": 140.0,
        "vdt_days_high": 400.0,
        "max_diameter_mm": 120.0,
        "max_area_pct": 82.0,
        "critical_diameter_mm": 65.0,
        "critical_area_pct": 40.0,
        "stage_boundaries_mm": (25.0, 45.0, 65.0),
        "stage_boundaries_area_pct": (14.0, 26.0, 40.0),
        "literature_source": "GELF criteria: follicular lymphoma nodal doubling ~240d (bulky >=65-70mm).",
    },
    "lymph_mcl": {
        "organ": "Lymphoma",
        "clinical_entity": "Mantle Cell Lymphoma",
        "is_benign": False,
        "growth_mode": "hematologic_cellular",
        "vdt_days_median": 45.0,
        "vdt_days_low": 25.0,
        "vdt_days_high": 75.0,
        "max_diameter_mm": 120.0,
        "max_area_pct": 85.0,
        "critical_diameter_mm": 60.0,
        "critical_area_pct": 38.0,
        "stage_boundaries_mm": (22.0, 40.0, 60.0),
        "stage_boundaries_area_pct": (14.0, 26.0, 38.0),
        "literature_source": "Aggressive Cyclin-D1+ mantle cell proliferation kinetics (VDT ~45d, 25-75d).",
    },

    # --- Oral Cancer ---
    "oral_normal": {
        "organ": "Oral Cancer",
        "clinical_entity": "Normal Oral Squamous Epithelium",
        "is_benign": True,
        "growth_mode": "indolent_benign",
        "vdt_days_median": None,
        "vdt_days_low": None,
        "vdt_days_high": None,
        "max_diameter_mm": 40.0,
        "max_area_pct": 50.0,
        "critical_diameter_mm": 40.0,
        "critical_area_pct": 35.0,
        "stage_boundaries_mm": (20.0, 30.0, 40.0),
        "stage_boundaries_area_pct": (12.0, 24.0, 35.0),
        "literature_source": "Normal oral mucosal histopathology (benign).",
    },
    "oral_scc": {
        "organ": "Oral Cancer",
        "clinical_entity": "Oral Squamous Cell Carcinoma",
        "is_benign": False,
        "growth_mode": "solid_volumetric",
        "vdt_days_median": 75.0,
        "vdt_days_low": 45.0,
        "vdt_days_high": 110.0,
        "max_diameter_mm": 85.0,
        "max_area_pct": 75.0,
        "critical_diameter_mm": 40.0,
        "critical_area_pct": 32.0,
        "stage_boundaries_mm": (20.0, 30.0, 40.0),
        "stage_boundaries_area_pct": (12.0, 22.0, 32.0),
        "literature_source": "Jensen et al. / Nishimura et al.: oral cavity SCC VDT ~75d (45-110d); T3 >40mm.",
    },
}


# ---------------------------------------------------------------------------
# 2. Biophysical Gompertz ODE Tumor Progression Simulator
# ---------------------------------------------------------------------------

def _normalize_curability_pct(val: float) -> float:
    """Convert curability in [0, 1] or [0, 100] cleanly to percentage [0.0, 100.0]."""
    v = float(val)
    if v < 0.0:
        return 0.0
    return float(np.clip(v, 0.0, 100.0))


def _prepare_curability_pair(
    curability_with_tx: float,
    curability_without_tx: float,
) -> Tuple[float, float]:
    """Normalize (with_tx, without_tx) curability values to consistent [0, 100]% scale."""
    c_with = float(curability_with_tx)
    c_without = float(curability_without_tx)
    if max(c_with, c_without) <= 1.0 and max(c_with, c_without) > 0.0:
        c_with *= 100.0
        c_without *= 100.0
    c_with = _normalize_curability_pct(c_with)
    c_without = _normalize_curability_pct(c_without)
    if c_without > c_with:
        c_without = c_with
    return c_with, c_without


def _compute_gompertz_trajectory(
    days: np.ndarray,
    d0_mm: float,
    a0_pct: float,
    k_diam_mm: float,
    max_area_pct: float,
    vdt_days: float,
) -> Dict[str, np.ndarray]:
    """Integrate the exact analytical Gompertz ODE on a time grid `days`:

        V(t) = K * (V_0 / K)^(exp(-alpha * t))

    where `alpha` is calibrated so the local initial specific growth rate at t=0
    matches the effective doubling time `vdt_days`:

        (1/V) dV/dt |_{t=0} = alpha * ln(K / V_0) = ln(2) / vdt_days
        => alpha = ln(2) / (vdt_days * ln(K / V_0))
    """
    k_diam_eff = max(float(k_diam_mm), d0_mm * 1.15)
    v0_over_k = float(np.clip((d0_mm / k_diam_eff) ** 3, 1e-7, 0.96))
    ln_k_over_v0 = -math.log(v0_over_k)
    alpha = math.log(2.0) / max(float(vdt_days) * ln_k_over_v0, 1e-6)

    t_arr = np.asarray(days, dtype=np.float64)
    exp_term = np.exp(-alpha * t_arr)
    # V(t)/K = (V_0/K)^exp(-alpha * t)
    v_over_k = np.exp(math.log(v0_over_k) * exp_term)
    vol_mult = np.maximum(v_over_k / v0_over_k, 1.0)

    diam_mult = np.power(vol_mult, 1.0 / 3.0)
    area_mult_raw = np.power(vol_mult, 2.0 / 3.0)

    diam_mm = d0_mm * diam_mult
    max_a = max(float(max_area_pct), a0_pct * 1.10)
    area_pct = np.minimum(a0_pct * area_mult_raw, max_a)
    area_mult = np.maximum(area_pct / max(a0_pct, 1e-6), 1.0)

    return {
        "alpha": np.full(1, alpha, dtype=np.float64),
        "volume_multiplier": vol_mult,
        "diameter_mm": diam_mm,
        "area_pct": area_pct,
        "area_multiplier": area_mult,
    }


def _compute_untreated_curability(
    diam_mm: np.ndarray,
    vol_mult: np.ndarray,
    d0_mm: float,
    critical_diam_mm: float,
    c_with_pct: float,
    c_without_pct: float,
    stage_idx: int,
) -> np.ndarray:
    """Compute monotonically decaying curability (%) under untreated burden growth."""
    denom = max(critical_diam_mm - d0_mm, 3.0)
    crit_progress = np.maximum((diam_mm - d0_mm) / denom, 0.0)
    rel_vol_excess = np.maximum(vol_mult - 1.0, 0.0)

    # Higher baseline stage has steeper loss of curative salvageability per unit growth
    stage_decay_boost = 1.0 + 0.12 * max(0, min(3, int(stage_idx)))
    k_decay = 0.85 * stage_decay_boost

    burden_index = 0.65 * np.power(crit_progress, 1.25) + 0.35 * np.power(rel_vol_excess, 0.65)
    psi = np.exp(-k_decay * burden_index)
    curability = c_without_pct + (c_with_pct - c_without_pct) * psi
    # Guarantee strict non-increasing monotonicity against numerical jitter
    curability = np.minimum.accumulate(np.clip(curability, c_without_pct, c_with_pct))
    return curability


def _first_crossing_day(days: np.ndarray, condition: np.ndarray) -> Optional[int]:
    """Return the first day in `days` where `condition` is True, or None."""
    hits = np.flatnonzero(condition)
    if hits.size == 0:
        return None
    return int(days[int(hits[0])])


def _classify_urgency(
    is_benign: bool,
    days_to_critical: Optional[int],
    curability_at_t0: float,
) -> Tuple[str, str]:
    """Return (urgency_tier_label, hex_color) from critical window and baseline curability."""
    if is_benign:
        return "Routine / Surveillance", "#0D9488"
    if days_to_critical == 0 or curability_at_t0 < 50.0:
        return "CRITICAL / IMMEDIATE (Active Breach)", "#B91C1C"
    if days_to_critical is not None and days_to_critical <= 30:
        return "CRITICAL / IMMEDIATE (<= 30 days)", "#DC2626"
    if days_to_critical is not None and days_to_critical <= 90:
        return "HIGH / URGENT (31-90 days)", "#D97706"
    if days_to_critical is not None and days_to_critical <= 180:
        return "MODERATE / PRIORITY (91-180 days)", "#CA8A04"
    return "ELECTIVE / TIMELY (> 180 days)", "#2563EB"


def simulate_tumor_progression(
    subclass_name: str,
    current_area_pct: float,
    current_diameter_mm: float,
    malignancy_score: float = 0.85,
    predicted_stage_idx: int = 1,
    num_regions: int = 1,
    curability_with_tx: float = 78.0,
    curability_without_tx: float = 8.0,
    horizons_days: Sequence[int] = DEFAULT_HORIZONS_DAYS,
) -> Dict[str, Any]:
    """Simulate untreated tumor progression via the Gompertz Growth ODE.

    Args:
        subclass_name: One of the 26 subclasses in `SUBTYPE_GROWTH_KINETICS`.
        current_area_pct: Current ROI area percentage of the scan (0-100).
        current_diameter_mm: Estimated current lesion diameter in millimeters.
        malignancy_score: Model calibrated malignancy probability in [0, 1].
        predicted_stage_idx: Estimated clinical stage index in {0, 1, 2, 3} (I..IV).
        num_regions: Number of distinct suspected tumor regions (multifocality).
        curability_with_tx: Expected curability with timely treatment (% or 0..1).
        curability_without_tx: Expected baseline curability without treatment (% or 0..1).
        horizons_days: Discrete timepoints (days) to report in `trajectory`.

    Returns:
        Dictionary with biophysical kinetics, Gompertz trajectory, uncertainty
        bounds, untreated curability curve, critical clinical intervention
        windows, urgency tier, and research disclaimer.
    """
    if subclass_name not in SUBTYPE_GROWTH_KINETICS:
        raise ValueError(
            f"Unknown subclass_name '{subclass_name}'. "
            f"Expected one of {sorted(SUBTYPE_GROWTH_KINETICS)}."
        )

    kinetics = SUBTYPE_GROWTH_KINETICS[subclass_name]
    stage_idx = int(np.clip(predicted_stage_idx, 0, 3))
    mal_score = float(np.clip(malignancy_score, 0.0, 1.0))
    n_reg = max(1, int(num_regions))
    horizons = [int(d) for d in horizons_days]
    if 0 not in horizons:
        horizons = [0] + horizons
    horizons = sorted(set(horizons))

    is_benign = bool(kinetics["is_benign"])
    c_with_pct, c_without_pct = _prepare_curability_pair(
        curability_with_tx, curability_without_tx
    )

    d0_mm = max(float(current_diameter_mm), 0.5 if is_benign else 2.0)
    a0_pct = max(float(current_area_pct), 0.1 if is_benign else 0.5)

    daily_t = np.arange(0, _MAX_SIM_DAYS + 1, dtype=np.int32)
    plot_days = np.arange(0, max(horizons[-1], 365) + 1, 5, dtype=np.int32)
    if plot_days[-1] != max(horizons[-1], 365):
        plot_days = np.append(plot_days, max(horizons[-1], 365))

    # --- Benign / Normal Pathway ---
    if is_benign or kinetics["growth_mode"] == "indolent_benign":
        c_benign = max(c_with_pct, 95.0)
        trajectory = [
            {
                "day": int(d),
                "projected_diameter_mm": round(d0_mm, 2),
                "diameter_low_mm": round(d0_mm, 2),
                "diameter_high_mm": round(d0_mm, 2),
                "projected_area_pct": round(a0_pct, 3),
                "area_low_pct": round(a0_pct, 3),
                "area_high_pct": round(a0_pct, 3),
                "area_multiplier": 1.0,
                "volume_multiplier": 1.0,
                "volume_multiplier_low": 1.0,
                "volume_multiplier_high": 1.0,
                "untreated_curability_pct": round(c_benign, 2),
                "untreated_curability_low_pct": round(c_benign, 2),
                "untreated_curability_high_pct": round(c_benign, 2),
            }
            for d in horizons
        ]
        urgency_tier, urgency_color = _classify_urgency(True, None, c_benign)
        return {
            "subclass_name": subclass_name,
            "organ_name": kinetics["organ"],
            "clinical_entity": kinetics["clinical_entity"],
            "is_benign": True,
            "growth_mode": "indolent_benign",
            "status_summary": "Stable / Benign — No malignant progression projected",
            "urgency_tier": urgency_tier,
            "urgency_color_hex": urgency_color,
            "predicted_stage_idx": 0,
            "current_diameter_mm": round(d0_mm, 2),
            "current_area_pct": round(a0_pct, 3),
            "malignancy_score": round(mal_score, 4),
            "num_regions": n_reg,
            "vdt_literature_median_days": None,
            "vdt_literature_range_days": None,
            "vdt_eff_days": None,
            "vdt_eff_low_days": None,
            "vdt_eff_high_days": None,
            "gompertz_alpha": None,
            "carrying_capacity_diameter_mm": float(kinetics["max_diameter_mm"]),
            "carrying_capacity_area_pct": float(kinetics["max_area_pct"]),
            "critical_diameter_mm": float(kinetics["critical_diameter_mm"]),
            "critical_area_pct": float(kinetics["critical_area_pct"]),
            "growth_rate_pct_per_day": 0.0,
            "diameter_growth_rate_pct_per_day": 0.0,
            "curability_with_tx_pct": round(c_benign, 2),
            "curability_without_tx_pct": round(c_benign, 2),
            "horizons_days": horizons,
            "trajectory": trajectory,
            "projected_diameter_mm": [t["projected_diameter_mm"] for t in trajectory],
            "projected_diameter_low_mm": [t["diameter_low_mm"] for t in trajectory],
            "projected_diameter_high_mm": [t["diameter_high_mm"] for t in trajectory],
            "projected_area_pct": [t["projected_area_pct"] for t in trajectory],
            "area_multiplier": [1.0 for _ in trajectory],
            "volume_multiplier": [1.0 for _ in trajectory],
            "untreated_curability_curve": [round(c_benign, 2) for _ in trajectory],
            "daily_curve": {
                "days": plot_days.tolist(),
                "diameter_mm": [round(d0_mm, 2)] * len(plot_days),
                "diameter_low_mm": [round(d0_mm, 2)] * len(plot_days),
                "diameter_high_mm": [round(d0_mm, 2)] * len(plot_days),
                "area_pct": [round(a0_pct, 3)] * len(plot_days),
                "volume_multiplier": [1.0] * len(plot_days),
                "untreated_curability_pct": [round(c_benign, 2)] * len(plot_days),
                "untreated_curability_low_pct": [round(c_benign, 2)] * len(plot_days),
                "untreated_curability_high_pct": [round(c_benign, 2)] * len(plot_days),
            },
            "days_to_next_stage": None,
            "next_stage_target_label": "Benign / Non-Malignant",
            "next_stage_boundary_mm": None,
            "days_to_critical_window": None,
            "critical_window_range_days": None,
            "critical_trigger_reason": "No malignant progression expected",
            "days_to_palliative_only": None,
            "palliative_window_range_days": None,
            "literature_source": kinetics["literature_source"],
            "clinical_disclaimer": CLINICAL_DISCLAIMER,
        }

    # --- Malignant / Abnormal Pathway ---
    vdt_med_base = float(kinetics["vdt_days_median"])
    vdt_low_base = float(kinetics["vdt_days_low"])
    vdt_high_base = float(kinetics["vdt_days_high"])

    # Modulate effective doubling time by malignancy score, stage, and multifocality
    mal_factor = float(np.clip(1.0 - 0.15 * (mal_score - 0.5), 0.85, 1.15))
    stage_factor = {0: 1.05, 1: 1.00, 2: 0.90, 3: 0.80}[stage_idx]
    multifocal_factor = float(np.clip(1.0 / (1.0 + 0.06 * max(0, n_reg - 1)), 0.75, 1.0))
    mod_factor = float(np.clip(mal_factor * stage_factor * multifocal_factor, 0.60, 1.25))

    vdt_eff = vdt_med_base * mod_factor
    vdt_eff_low = vdt_low_base * mod_factor    # Faster doubling -> upper size bound
    vdt_eff_high = vdt_high_base * mod_factor  # Slower doubling -> lower size bound

    k_diam_mm = max(float(kinetics["max_diameter_mm"]), d0_mm * 1.15)
    max_area_pct = max(float(kinetics["max_area_pct"]), a0_pct * 1.10)
    crit_diam_mm = float(kinetics["critical_diameter_mm"])
    crit_area_pct = float(kinetics["critical_area_pct"])

    # Integrate Gompertz ODE for median, fast (upper size), and slow (lower size) kinetics
    sim_med = _compute_gompertz_trajectory(daily_t, d0_mm, a0_pct, k_diam_mm, max_area_pct, vdt_eff)
    sim_fast = _compute_gompertz_trajectory(daily_t, d0_mm, a0_pct, k_diam_mm, max_area_pct, vdt_eff_low)
    sim_slow = _compute_gompertz_trajectory(daily_t, d0_mm, a0_pct, k_diam_mm, max_area_pct, vdt_eff_high)

    curab_med = _compute_untreated_curability(
        sim_med["diameter_mm"], sim_med["volume_multiplier"],
        d0_mm, crit_diam_mm, c_with_pct, c_without_pct, stage_idx,
    )
    # Fast growth -> lower curability bound; slow growth -> upper curability bound
    curab_low = _compute_untreated_curability(
        sim_fast["diameter_mm"], sim_fast["volume_multiplier"],
        d0_mm, crit_diam_mm, c_with_pct, c_without_pct, stage_idx,
    )
    curab_high = _compute_untreated_curability(
        sim_slow["diameter_mm"], sim_slow["volume_multiplier"],
        d0_mm, crit_diam_mm, c_with_pct, c_without_pct, stage_idx,
    )

    # Extract discrete horizon table
    trajectory: List[Dict[str, Any]] = []
    for d in horizons:
        idx = min(int(d), _MAX_SIM_DAYS)
        trajectory.append(
            {
                "day": int(d),
                "projected_diameter_mm": round(float(sim_med["diameter_mm"][idx]), 2),
                "diameter_low_mm": round(float(sim_slow["diameter_mm"][idx]), 2),
                "diameter_high_mm": round(float(sim_fast["diameter_mm"][idx]), 2),
                "projected_area_pct": round(float(sim_med["area_pct"][idx]), 3),
                "area_low_pct": round(float(sim_slow["area_pct"][idx]), 3),
                "area_high_pct": round(float(sim_fast["area_pct"][idx]), 3),
                "area_multiplier": round(float(sim_med["area_multiplier"][idx]), 3),
                "volume_multiplier": round(float(sim_med["volume_multiplier"][idx]), 3),
                "volume_multiplier_low": round(float(sim_slow["volume_multiplier"][idx]), 3),
                "volume_multiplier_high": round(float(sim_fast["volume_multiplier"][idx]), 3),
                "untreated_curability_pct": round(float(curab_med[idx]), 2),
                "untreated_curability_low_pct": round(float(curab_low[idx]), 2),
                "untreated_curability_high_pct": round(float(curab_high[idx]), 2),
            }
        )

    # Critical Untreated Clinical Windows
    stage_names = ["Stage I", "Stage II", "Stage III", "Stage IV"]
    stage_bounds_mm = list(kinetics["stage_boundaries_mm"])
    stage_bounds_area = list(kinetics["stage_boundaries_area_pct"])

    if stage_idx >= 3:
        days_to_next_stage: Optional[int] = None
        next_stage_label = "Already Stage IV (Maximal Stage)"
        next_boundary_mm: Optional[float] = None
    else:
        target_stage_idx = stage_idx + 1
        # Find the boundary corresponding to entering next stage (or next uncrossed boundary)
        cand_mm = float(stage_bounds_mm[stage_idx])
        cand_area = float(stage_bounds_area[stage_idx])
        if d0_mm >= cand_mm and a0_pct >= cand_area:
            # Find next higher uncrossed threshold if current ROI already exceeds nominal bound
            uncrossed_mm = [b for b in stage_bounds_mm if b > d0_mm * 1.02]
            cand_mm = float(uncrossed_mm[0]) if uncrossed_mm else min(d0_mm * 1.25, k_diam_mm * 0.96)
            uncrossed_a = [a for a in stage_bounds_area if a > a0_pct * 1.02]
            cand_area = float(uncrossed_a[0]) if uncrossed_a else min(a0_pct * 1.35, max_area_pct * 0.95)
        next_stage_label = stage_names[target_stage_idx]
        next_boundary_mm = round(cand_mm, 2)
        days_to_next_stage = _first_crossing_day(
            daily_t,
            (sim_med["diameter_mm"] >= cand_mm) | (sim_med["area_pct"] >= cand_area),
        )

    def _critical_cond(sim_d: Dict[str, np.ndarray], cur_arr: np.ndarray) -> np.ndarray:
        return (
            (sim_d["diameter_mm"] >= crit_diam_mm)
            | (sim_d["area_pct"] >= crit_area_pct)
            | (cur_arr < 50.0)
        )

    crit_cond_med = _critical_cond(sim_med, curab_med)
    days_to_critical = _first_crossing_day(daily_t, crit_cond_med)
    crit_fast = _first_crossing_day(daily_t, _critical_cond(sim_fast, curab_low))
    crit_slow = _first_crossing_day(daily_t, _critical_cond(sim_slow, curab_high))

    if days_to_critical is None:
        crit_reason = "Critical threshold not reached within 10-year horizon"
    else:
        d_at_c = float(sim_med["diameter_mm"][days_to_critical])
        a_at_c = float(sim_med["area_pct"][days_to_critical])
        c_at_c = float(curab_med[days_to_critical])
        triggers = []
        if d_at_c >= crit_diam_mm:
            triggers.append(f"Diameter >= {crit_diam_mm:.0f}mm")
        if a_at_c >= crit_area_pct:
            triggers.append(f"ROI Area >= {crit_area_pct:.0f}%")
        if c_at_c < 50.0:
            triggers.append("Curability < 50%")
        crit_reason = " & ".join(triggers) if triggers else "Critical burden threshold"

    days_to_pall = _first_crossing_day(daily_t, curab_med < 20.0)
    pall_fast = _first_crossing_day(daily_t, curab_low < 20.0)
    pall_slow = _first_crossing_day(daily_t, curab_high < 20.0)

    # Instantaneous initial growth rates (%/day at t=0)
    vol_rate_pct_day = (math.exp(math.log(2.0) / max(vdt_eff, 1e-3)) - 1.0) * 100.0
    diam_rate_pct_day = (math.exp(math.log(2.0) / (3.0 * max(vdt_eff, 1e-3))) - 1.0) * 100.0

    urgency_tier, urgency_color = _classify_urgency(False, days_to_critical, c_with_pct)

    if days_to_critical is not None:
        status_summary = (
            f"Untreated {kinetics['clinical_entity']} progresses at ~{vol_rate_pct_day:.2f}%/day "
            f"(VDT_eff={vdt_eff:.1f}d); critical window in {days_to_critical} days."
        )
    else:
        status_summary = (
            f"Indolent/slow malignant progression at ~{vol_rate_pct_day:.2f}%/day "
            f"(VDT_eff={vdt_eff:.1f}d)."
        )

    return {
        "subclass_name": subclass_name,
        "organ_name": kinetics["organ"],
        "clinical_entity": kinetics["clinical_entity"],
        "is_benign": False,
        "growth_mode": kinetics["growth_mode"],
        "status_summary": status_summary,
        "urgency_tier": urgency_tier,
        "urgency_color_hex": urgency_color,
        "predicted_stage_idx": stage_idx,
        "current_diameter_mm": round(d0_mm, 2),
        "current_area_pct": round(a0_pct, 3),
        "malignancy_score": round(mal_score, 4),
        "num_regions": n_reg,
        "vdt_literature_median_days": round(vdt_med_base, 1),
        "vdt_literature_range_days": (round(vdt_low_base, 1), round(vdt_high_base, 1)),
        "vdt_eff_days": round(vdt_eff, 2),
        "vdt_eff_low_days": round(vdt_eff_low, 2),
        "vdt_eff_high_days": round(vdt_eff_high, 2),
        "gompertz_alpha": round(float(sim_med["alpha"][0]), 6),
        "carrying_capacity_diameter_mm": round(k_diam_mm, 2),
        "carrying_capacity_area_pct": round(max_area_pct, 2),
        "critical_diameter_mm": round(crit_diam_mm, 2),
        "critical_area_pct": round(crit_area_pct, 2),
        "growth_rate_pct_per_day": round(vol_rate_pct_day, 3),
        "diameter_growth_rate_pct_per_day": round(diam_rate_pct_day, 3),
        "curability_with_tx_pct": round(c_with_pct, 2),
        "curability_without_tx_pct": round(c_without_pct, 2),
        "horizons_days": horizons,
        "trajectory": trajectory,
        "projected_diameter_mm": [t["projected_diameter_mm"] for t in trajectory],
        "projected_diameter_low_mm": [t["diameter_low_mm"] for t in trajectory],
        "projected_diameter_high_mm": [t["diameter_high_mm"] for t in trajectory],
        "projected_area_pct": [t["projected_area_pct"] for t in trajectory],
        "area_multiplier": [t["area_multiplier"] for t in trajectory],
        "volume_multiplier": [t["volume_multiplier"] for t in trajectory],
        "untreated_curability_curve": [t["untreated_curability_pct"] for t in trajectory],
        "daily_curve": {
            "days": plot_days.tolist(),
            "diameter_mm": [round(float(sim_med["diameter_mm"][i]), 2) for i in plot_days],
            "diameter_low_mm": [round(float(sim_slow["diameter_mm"][i]), 2) for i in plot_days],
            "diameter_high_mm": [round(float(sim_fast["diameter_mm"][i]), 2) for i in plot_days],
            "area_pct": [round(float(sim_med["area_pct"][i]), 3) for i in plot_days],
            "volume_multiplier": [round(float(sim_med["volume_multiplier"][i]), 3) for i in plot_days],
            "untreated_curability_pct": [round(float(curab_med[i]), 2) for i in plot_days],
            "untreated_curability_low_pct": [round(float(curab_low[i]), 2) for i in plot_days],
            "untreated_curability_high_pct": [round(float(curab_high[i]), 2) for i in plot_days],
        },
        "days_to_next_stage": days_to_next_stage,
        "next_stage_target_label": next_stage_label,
        "next_stage_boundary_mm": next_boundary_mm,
        "days_to_critical_window": days_to_critical,
        "critical_window_range_days": (crit_fast, crit_slow),
        "critical_trigger_reason": crit_reason,
        "days_to_palliative_only": days_to_pall,
        "palliative_window_range_days": (pall_fast, pall_slow),
        "literature_source": kinetics["literature_source"],
        "clinical_disclaimer": CLINICAL_DISCLAIMER,
    }


# ---------------------------------------------------------------------------
# 3. Visual Future Size-Projection Overlay & 4-Panel Clinical Report
# ---------------------------------------------------------------------------

def _extract_roi_mask_from_cam(
    cam_map: np.ndarray,
    height: int,
    width: int,
    is_benign: bool,
    conf_threshold: float = 0.55,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Extract clean binary ROI mask (0/255 uint8) and peak (x, y) from CAM map."""
    cam = np.asarray(cam_map, dtype=np.float32)
    if cam.ndim == 3:
        cam = cam.squeeze()
    c_min, c_max = float(cam.min()), float(cam.max())
    if c_max - c_min > 1e-8:
        cam = (cam - c_min) / (c_max - c_min)
    else:
        cam = np.zeros_like(cam, dtype=np.float32)

    cam_up = cv2.resize(cam, (width, height), interpolation=cv2.INTER_CUBIC)
    cam_up = np.clip(cam_up, 0.0, 1.0)

    sigma = max(1.5, 0.015 * min(height, width))
    ksize = max(3, int(2 * round(3.0 * sigma) + 1) | 1)
    cam_smooth = cv2.GaussianBlur(cam_up, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)
    s_min, s_max = float(cam_smooth.min()), float(cam_smooth.max())
    if s_max - s_min > 1e-8:
        cam_smooth = (cam_smooth - s_min) / (s_max - s_min)

    peak_y, peak_x = np.unravel_index(int(np.argmax(cam_smooth)), cam_smooth.shape)
    peak_xy = (int(peak_x), int(peak_y))

    cam_u8 = np.clip(cam_smooth * 255.0, 0, 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(cam_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    otsu_norm = float(otsu_val) / 255.0
    perc_q = 84.0 if is_benign else 80.0
    perc_norm = float(np.percentile(cam_smooth, perc_q))
    thr = float(np.clip(0.45 * otsu_norm + 0.40 * perc_norm + 0.15 * conf_threshold, 0.25, 0.90))

    raw_mask = (cam_smooth >= thr).astype(np.uint8) * 255 if s_max > 1e-6 else np.zeros((height, width), dtype=np.uint8)
    morph_k = max(3, int(round(0.02 * min(height, width))) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
    clean_mask = cv2.morphologyEx(cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.008 * float(height * width)
    kept = [c for c in contours if cv2.contourArea(c) >= min_area]

    roi_mask = np.zeros((height, width), dtype=np.uint8)
    if kept:
        cv2.drawContours(roi_mask, kept, -1, 255, thickness=-1)
    elif not is_benign and s_max > 1e-6:
        # Fallback focal seed around peak activation so malignant growth contours can still render
        seed_r = max(6, int(round(0.06 * min(height, width))))
        cv2.circle(roi_mask, peak_xy, seed_r, 255, -1)

    return roi_mask, peak_xy


def _draw_styled_contours(
    canvas: np.ndarray,
    contours: Sequence[np.ndarray],
    color: Tuple[int, int, int],
    thickness: int,
    style: str = "solid",
    dash_px: int = 10,
    gap_px: int = 7,
) -> None:
    """Draw solid, dashed, or dotted contours onto `canvas` in-place."""
    if not contours:
        return
    if style == "solid":
        cv2.drawContours(canvas, list(contours), -1, color, thickness, cv2.LINE_AA)
        return

    for cnt in contours:
        pts = cnt.reshape(-1, 2)
        if len(pts) < 2:
            continue
        # Close loop
        pts_closed = np.vstack([pts, pts[:1]])
        diffs = np.diff(pts_closed.astype(np.float32), axis=0)
        seg_lens = np.linalg.norm(diffs, axis=1)
        cum_len = np.concatenate([[0.0], np.cumsum(seg_lens)])
        total_len = float(cum_len[-1])
        if total_len < 4.0:
            continue

        if style == "dotted":
            step = max(4.0, float(gap_px + thickness))
            s_vals = np.arange(0.0, total_len, step)
            radius = max(1, thickness // 2 + 1)
            for s in s_vals:
                idx = int(np.searchsorted(cum_len, s, side="right") - 1)
                idx = min(max(idx, 0), len(seg_lens) - 1)
                seg_l = max(float(seg_lens[idx]), 1e-6)
                t = (s - cum_len[idx]) / seg_l
                pt = pts_closed[idx] * (1.0 - t) + pts_closed[idx + 1] * t
                cv2.circle(canvas, (int(round(pt[0])), int(round(pt[1]))), radius, color, -1, cv2.LINE_AA)
        else:
            # Dashed contour along arc length
            period = float(dash_px + gap_px)
            s = 0.0
            while s < total_len:
                s_end = min(s + dash_px, total_len)
                # Sample sub-polyline from s to s_end
                sub_pts: List[Tuple[int, int]] = []
                for ss in np.linspace(s, s_end, max(2, int(math.ceil((s_end - s) / 3.0)) + 1)):
                    idx = int(np.searchsorted(cum_len, ss, side="right") - 1)
                    idx = min(max(idx, 0), len(seg_lens) - 1)
                    seg_l = max(float(seg_lens[idx]), 1e-6)
                    t = (ss - cum_len[idx]) / seg_l
                    pt = pts_closed[idx] * (1.0 - t) + pts_closed[idx + 1] * t
                    sub_pts.append((int(round(pt[0])), int(round(pt[1]))))
                if len(sub_pts) >= 2:
                    cv2.polylines(
                        canvas,
                        [np.asarray(sub_pts, dtype=np.int32)],
                        False,
                        color,
                        thickness,
                        cv2.LINE_AA,
                    )
                s += period


def _lookup_area_multiplier(sim_result: Dict[str, Any], target_day: int) -> float:
    """Lookup or interpolate area_multiplier at `target_day` from `sim_result`."""
    traj = sim_result.get("trajectory", [])
    for row in traj:
        if int(row["day"]) == int(target_day):
            return float(row["area_multiplier"])
    # Fallback interpolation across available trajectory days
    if not traj:
        return 1.0
    xs = [float(r["day"]) for r in traj]
    ys = [float(r["area_multiplier"]) for r in traj]
    return float(np.interp(float(target_day), xs, ys))


def render_growth_projection_overlay(
    orig_rgb: np.ndarray,
    cam_map: np.ndarray,
    sim_result: Dict[str, Any],
    return_metadata: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, Dict[str, Any]]]:
    """Render projected future tumor contour rings onto `orig_rgb`.

    Extracts the binary ROI mask from `cam_map`, computes the effective ROI
    radius r_0 = sqrt(A_px / pi), and applies calibrated Euclidean morphological
    dilation matching `radius_growth_px = r_0 * (sqrt(area_multiplier(t)) - 1)`:
      - Solid Red       : Current ROI (t = 0)
      - Dashed Amber    : Estimated +30 Days
      - Dashed Yellow   : Estimated +90 Days
      - Dotted Magenta  : Estimated +180 Days
    """
    img = np.asarray(orig_rgb)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    if img.dtype != np.uint8:
        scale = 255.0 if float(img.max()) <= 1.0 else 1.0
        img = np.clip(img * scale, 0, 255).astype(np.uint8)
    overlay = img.copy()
    h, w = overlay.shape[:2]

    is_benign = bool(sim_result.get("is_benign", False))
    roi_mask, peak_xy = _extract_roi_mask_from_cam(cam_map, h, w, is_benign=is_benign)
    roi_pixels = int((roi_mask > 0).sum())
    r0_px = math.sqrt(float(roi_pixels) / math.pi) if roi_pixels > 0 else 0.0

    line_thick = max(2, int(round(min(h, w) / 145.0)))
    dash_px = max(6, min(h, w) // 26)
    gap_px = max(4, min(h, w) // 42)

    ring_metadata: Dict[str, Any] = {
        "r0_px": round(r0_px, 2),
        "roi_pixels": roi_pixels,
        "rings": {},
    }

    if is_benign:
        contours0, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours0:
            _draw_styled_contours(overlay, contours0, (16, 185, 129), line_thick, style="solid")
        # Compact stable badge
        badge_text = "STABLE / BENIGN (NO PROGRESSION)"
        font_scale = max(0.32, min(0.55, min(h, w) / 560.0))
        (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.rectangle(overlay, (8, 8), (18 + tw, 18 + th), (15, 23, 42), -1)
        cv2.rectangle(overlay, (8, 8), (18 + tw, 18 + th), (16, 185, 129), 1)
        cv2.putText(
            overlay, badge_text, (13, 13 + th), cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (236, 253, 245), 1, cv2.LINE_AA,
        )
        if return_metadata:
            return overlay, ring_metadata
        return overlay

    # Euclidean distance transform from current ROI boundary (in pixels)
    dist_map = cv2.distanceTransform((roi_mask == 0).astype(np.uint8), cv2.DIST_L2, 5)

    # Ring specs in outer-to-inner order so inner contours stay sharp on top
    # (day, label, RGB color, style, extra_alpha_fill)
    ring_specs = [
        (180, "+180d", (217, 70, 239), "dotted", 0.08),   # Dotted Magenta
        (90, "+90d", (250, 235, 35), "dashed", 0.10),     # Dashed Yellow
        (30, "+30d", (249, 115, 22), "dashed", 0.12),     # Dashed Amber-Orange
        (0, "t=0", (220, 38, 38), "solid", 0.22),         # Solid Red
    ]

    # Compute radius growth per horizon; ensure non-degenerate visibility if growth > 1.01x
    growth_px_by_day: Dict[int, float] = {}
    prev_px = 0.0
    for day in (0, 30, 90, 180):
        area_mult = _lookup_area_multiplier(sim_result, day)
        raw_dr = max(0.0, r0_px * (math.sqrt(max(area_mult, 1.0)) - 1.0))
        if day > 0 and area_mult > 1.015:
            eff_dr = max(raw_dr, prev_px + 1.5)
        else:
            eff_dr = raw_dr
        growth_px_by_day[day] = eff_dr
        prev_px = eff_dr
        ring_metadata["rings"][day] = {
            "area_multiplier": round(area_mult, 3),
            "radius_growth_px": round(raw_dr, 2),
            "rendered_dilation_px": round(eff_dr, 2),
        }

    # Soft translucent growth envelope shading + contour drawing
    for day, _lbl, color, style, fill_alpha in ring_specs:
        dr = growth_px_by_day[day]
        mask_t = (roi_mask > 0) if day == 0 else (dist_map <= dr)
        mask_u8 = mask_t.astype(np.uint8) * 255
        contours_t, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if day == 0:
            blend_zone = mask_t
        else:
            prev_day = {30: 0, 90: 30, 180: 90}[day]
            prev_mask = (roi_mask > 0) if prev_day == 0 else (dist_map <= growth_px_by_day[prev_day])
            blend_zone = mask_t & (~prev_mask)

        if np.any(blend_zone):
            blended = overlay.astype(np.float32)
            col_arr = np.array(color, dtype=np.float32)
            blended[blend_zone] = (1.0 - fill_alpha) * blended[blend_zone] + fill_alpha * col_arr
            overlay = np.clip(blended, 0, 255).astype(np.uint8)

        _draw_styled_contours(
            overlay,
            contours_t,
            color=color,
            thickness=line_thick + (1 if day == 0 else 0),
            style=style,
            dash_px=dash_px,
            gap_px=gap_px,
        )

    # Peak crosshair
    cx, cy = peak_xy
    cv2.circle(overlay, (cx, cy), max(3, line_thick + 1), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(overlay, (cx, cy), max(2, line_thick), (220, 38, 38), -1, cv2.LINE_AA)

    # Compact legend pill in top-left corner
    legend_items = [
        ("Current (t=0)", (220, 38, 38), "solid"),
        ("Est. +30d", (249, 115, 22), "dashed"),
        ("Est. +90d", (250, 235, 35), "dashed"),
        ("Est. +180d", (217, 70, 239), "dotted"),
    ]
    font_scale = max(0.30, min(0.46, min(h, w) / 650.0))
    row_h = max(14, int(round(min(h, w) * 0.055)))
    box_w = min(w - 16, max(110, int(round(w * 0.42))))
    box_h = 8 + len(legend_items) * row_h

    # Semi-transparent dark backdrop for crisp readability on any scan modality
    sub_bg = overlay[6 : 6 + box_h, 6 : 6 + box_w].astype(np.float32)
    dark = np.array([15, 23, 42], dtype=np.float32)
    overlay[6 : 6 + box_h, 6 : 6 + box_w] = np.clip(0.25 * sub_bg + 0.75 * dark, 0, 255).astype(np.uint8)
    cv2.rectangle(overlay, (6, 6), (6 + box_w, 6 + box_h), (148, 163, 184), 1)

    for idx, (text_lbl, col, style) in enumerate(legend_items):
        y_mid = 10 + idx * row_h + row_h // 2
        x0, x1 = 12, 32
        if style == "solid":
            cv2.line(overlay, (x0, y_mid), (x1, y_mid), col, 2, cv2.LINE_AA)
        elif style == "dashed":
            cv2.line(overlay, (x0, y_mid), (x0 + 8, y_mid), col, 2, cv2.LINE_AA)
            cv2.line(overlay, (x0 + 12, y_mid), (x1, y_mid), col, 2, cv2.LINE_AA)
        else:
            for xd in range(x0, x1 + 1, 5):
                cv2.circle(overlay, (xd, y_mid), 1, col, -1, cv2.LINE_AA)
        cv2.putText(
            overlay,
            text_lbl,
            (x1 + 6, y_mid + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )

    if return_metadata:
        return overlay, ring_metadata
    return overlay


def _fmt_days(val: Optional[int]) -> str:
    if val is None:
        return "> 10 yrs / N/A"
    if val == 0:
        return "0 days (Active)"
    return f"{val} days (~{val / 30.4:.1f} mo)"


def render_stage_growth_report(
    orig_rgb: np.ndarray,
    cam_map: np.ndarray,
    marked_rgb: Optional[np.ndarray],
    stage1_report: Optional[Dict[str, Any]],
    stage2_report: Optional[Dict[str, Any]],
    sim_result: Dict[str, Any],
    save_path: Optional[Union[str, Path]] = None,
) -> plt.Figure:
    """Render a publication-grade 300-DPI 4-panel Stage & Growth Projection Report.

    Panels:
      (A) Original Scan + Current Marked Cancer ROI
      (B) Projected Future Tumor Growth Contours (t=0, +30d, +90d, +180d)
      (C) Gompertz Tumor Size Growth & Untreated Curability Decay Curves
          (with Critical Treatment Window shaded)
      (D) Stage, Growth Rate (VDT & %/day), Prognosis (With vs Without Treatment),
          and Urgency Report Card
    """
    s1 = stage1_report or {}
    s2 = stage2_report or {}

    img_orig = np.asarray(orig_rgb)
    if img_orig.ndim == 2:
        img_orig = np.stack([img_orig, img_orig, img_orig], axis=-1)
    if img_orig.dtype != np.uint8:
        scale = 255.0 if float(img_orig.max()) <= 1.0 else 1.0
        img_orig = np.clip(img_orig * scale, 0, 255).astype(np.uint8)

    img_marked = np.asarray(marked_rgb) if marked_rgb is not None else img_orig.copy()
    if img_marked.dtype != np.uint8:
        scale = 255.0 if float(img_marked.max()) <= 1.0 else 1.0
        img_marked = np.clip(img_marked * scale, 0, 255).astype(np.uint8)

    proj_overlay = render_growth_projection_overlay(img_orig, cam_map, sim_result)

    fig = plt.figure(figsize=(15.4, 11.2), dpi=300, facecolor="#FFFFFF")
    gs = gridspec.GridSpec(
        2, 2, figure=fig, width_ratios=[1.0, 1.15], height_ratios=[1.0, 1.08],
        wspace=0.18, hspace=0.26,
    )

    # --- Panel (A): Original Scan + Current Marked Cancer ROI ---
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.imshow(img_marked)
    ax_a.set_title("(A) Current Marked Cancer ROI & Localization", fontsize=11.5, fontweight="bold", pad=8, color="#0F172A")
    ax_a.axis("off")

    # --- Panel (B): Projected Future Tumor Growth Contours ---
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.imshow(proj_overlay)
    ax_b.set_title(
        "(B) Projected Future Growth Contours (t=0, +30d, +90d, +180d)",
        fontsize=11.5, fontweight="bold", pad=8, color="#0F172A",
    )
    ax_b.axis("off")

    # --- Panel (C): Gompertz Growth & Untreated Curability Decay Curves ---
    ax_c = fig.add_subplot(gs[1, 0])
    dc = sim_result["daily_curve"]
    days_x = np.asarray(dc["days"], dtype=np.float64)
    diam_y = np.asarray(dc["diameter_mm"], dtype=np.float64)
    diam_lo = np.asarray(dc["diameter_low_mm"], dtype=np.float64)
    diam_hi = np.asarray(dc["diameter_high_mm"], dtype=np.float64)
    curab_y = np.asarray(dc["untreated_curability_pct"], dtype=np.float64)
    curab_lo = np.asarray(dc["untreated_curability_low_pct"], dtype=np.float64)
    curab_hi = np.asarray(dc["untreated_curability_high_pct"], dtype=np.float64)

    is_benign = bool(sim_result["is_benign"])
    days_crit = sim_result.get("days_to_critical_window")
    days_next = sim_result.get("days_to_next_stage")
    crit_diam = float(sim_result["critical_diameter_mm"])

    # Shade Critical Treatment Window [0, days_to_critical_window]
    if not is_benign:
        win_end = float(min(days_crit if days_crit is not None else days_x[-1], days_x[-1]))
        if win_end > 0:
            ax_c.axvspan(
                0.0, win_end, color="#FEF3C7", alpha=0.55, zorder=0,
                label=f"Critical Intervention Window (0-{int(win_end)}d)",
            )
        if days_crit is not None and days_crit <= days_x[-1]:
            ax_c.axvline(
                days_crit, color="#DC2626", linestyle="-.", linewidth=1.3, zorder=2,
                label=f"Critical Threshold ({days_crit}d)",
            )
        if days_next is not None and 0 < days_next <= days_x[-1] and days_next != days_crit:
            ax_c.axvline(
                days_next, color="#D97706", linestyle=":", linewidth=1.3, zorder=2,
                label=f"Next Stage ({days_next}d)",
            )

    # Left axis: Tumor Diameter (mm)
    l1, = ax_c.plot(days_x, diam_y, color="#DC2626", linewidth=2.3, label="Projected Diameter (mm)", zorder=4)
    if not is_benign:
        ax_c.fill_between(days_x, diam_lo, diam_hi, color="#FCA5A5", alpha=0.30, label="VDT Uncertainty Band")
        ax_c.axhline(
            crit_diam, color="#991B1B", linestyle="--", linewidth=1.1, alpha=0.75,
            label=f"Critical Diam ({crit_diam:.0f} mm)",
        )
    ax_c.set_xlabel("Untreated Follow-Up Horizon (Days)", fontsize=9.5, fontweight="bold", color="#1E293B")
    ax_c.set_ylabel("Tumor Diameter (mm)", fontsize=9.5, fontweight="bold", color="#B91C1C")
    ax_c.tick_params(axis="y", labelcolor="#B91C1C", labelsize=8.5)
    ax_c.tick_params(axis="x", labelsize=8.5)
    y_max_d = max(float(diam_hi.max()) * 1.18, crit_diam * 1.12 if not is_benign else float(diam_y.max()) * 1.5, 10.0)
    ax_c.set_ylim(0.0, y_max_d)
    ax_c.set_xlim(0.0, float(days_x[-1]))
    ax_c.grid(True, linestyle="--", alpha=0.30)
    ax_c.spines["top"].set_visible(False)

    # Right axis: Untreated Curability Decay (%)
    ax_c2 = ax_c.twinx()
    l2, = ax_c2.plot(
        days_x, curab_y, color="#0284C7", linewidth=2.2, linestyle="-",
        label="Curability If Treated at Day t (%)", zorder=5,
    )
    if not is_benign:
        ax_c2.fill_between(days_x, curab_lo, curab_hi, color="#7DD3FC", alpha=0.22)
        ax_c2.axhline(50.0, color="#0369A1", linestyle=":", linewidth=1.1, alpha=0.70, label="50% Curability Threshold")
    ax_c2.set_ylabel("Projected Curability (%)", fontsize=9.5, fontweight="bold", color="#0369A1")
    ax_c2.tick_params(axis="y", labelcolor="#0369A1", labelsize=8.5)
    ax_c2.set_ylim(0.0, 105.0)
    ax_c2.spines["top"].set_visible(False)

    # Combined legend
    h1, lbl1 = ax_c.get_legend_handles_labels()
    h2, lbl2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(
        h1 + h2, lbl1 + lbl2, loc="upper center", bbox_to_anchor=(0.5, -0.15),
        ncol=2, fontsize=7.6, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
    )
    ax_c.set_title(
        "(C) Gompertz Size Growth & Untreated Curability Decay",
        fontsize=11.5, fontweight="bold", pad=8, color="#0F172A",
    )

    # --- Panel (D): Stage, Growth Rate, Prognosis & Urgency Report Card ---
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.axis("off")
    ax_d.set_title(
        "(D) Stage, Growth Kinetics, Prognosis & Urgency Card",
        fontsize=11.5, fontweight="bold", pad=8, color="#0F172A",
    )

    urgency_col = sim_result["urgency_color_hex"]
    urgency_bg = "#CCFBF1" if is_benign else ("#FEE2E2" if "CRITICAL" in sim_result["urgency_tier"] else "#FEF3C7")

    card = plt.Rectangle(
        (0.01, 0.02), 0.98, 0.96, transform=ax_d.transAxes,
        facecolor="#F8FAFC", edgecolor=urgency_col, linewidth=1.8, clip_on=False,
    )
    ax_d.add_patch(card)

    # Urgency header pill
    ax_d.text(
        0.04, 0.90, f"URGENCY: {sim_result['urgency_tier']}",
        transform=ax_d.transAxes, fontsize=9.8, fontweight="bold", color=urgency_col,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=urgency_bg, edgecolor=urgency_col, lw=1.1),
    )

    stage_names = ["Stage I", "Stage II", "Stage III", "Stage IV"]
    if is_benign:
        stage_label = "Non-Malignant / Benign"
    else:
        stage_label = (
            s2.get("stage_label")
            or s2.get("predicted_stage")
            or s2.get("clinical_stage")
            or stage_names[sim_result["predicted_stage_idx"]]
        )
    organ_lbl = s1.get("predicted_organ", sim_result["organ_name"])
    sub_lbl = s1.get("predicted_subclass", sim_result["subclass_name"])
    sub_conf = s1.get("subclass_confidence")
    sub_str = f"{sub_lbl} ({sub_conf * 100:.1f}%)" if isinstance(sub_conf, (int, float)) else sub_lbl

    if is_benign:
        vdt_line = "VDT / Growth Rate    : N/A (Stable / Benign — 0.00%/day)"
    else:
        vdt_rng = sim_result["vdt_literature_range_days"]
        vdt_line = (
            f"Effective VDT / Rate : {sim_result['vdt_eff_days']:.1f}d "
            f"(Lit: {vdt_rng[0]:.0f}-{vdt_rng[1]:.0f}d) | +{sim_result['growth_rate_pct_per_day']:.2f}%/day"
        )

    traj_map = {row["day"]: row for row in sim_result["trajectory"]}
    m30 = traj_map.get(30, sim_result["trajectory"][min(1, len(sim_result["trajectory"]) - 1)])
    m90 = traj_map.get(90, sim_result["trajectory"][min(3, len(sim_result["trajectory"]) - 1)])
    m180 = traj_map.get(180, sim_result["trajectory"][min(4, len(sim_result["trajectory"]) - 1)])
    m365 = traj_map.get(365, sim_result["trajectory"][-1])

    report_lines = [
        f"Organ / Subclass     : {organ_lbl} -> {sub_str}",
        f"Clinical Entity      : {sim_result['clinical_entity'][:48]}",
        f"Estimated Stage      : {stage_label} (Regions: {sim_result['num_regions']})",
        f"Current Burden (t=0) : {sim_result['current_diameter_mm']:.1f} mm | ROI Area: {sim_result['current_area_pct']:.2f}%",
        vdt_line,
        f"Prognosis (Tx / NoTx): {sim_result['curability_with_tx_pct']:.1f}% WITH Tx vs {sim_result['curability_without_tx_pct']:.1f}% WITHOUT Tx",
        "-" * 64,
        f"Untreated +30d       : {m30['projected_diameter_mm']:.1f} mm ({m30['volume_multiplier']:.2f}x vol) | Curab: {m30['untreated_curability_pct']:.1f}%",
        f"Untreated +90d       : {m90['projected_diameter_mm']:.1f} mm ({m90['volume_multiplier']:.2f}x vol) | Curab: {m90['untreated_curability_pct']:.1f}%",
        f"Untreated +180d      : {m180['projected_diameter_mm']:.1f} mm ({m180['volume_multiplier']:.2f}x vol) | Curab: {m180['untreated_curability_pct']:.1f}%",
        f"Untreated +365d      : {m365['projected_diameter_mm']:.1f} mm ({m365['volume_multiplier']:.2f}x vol) | Curab: {m365['untreated_curability_pct']:.1f}%",
        "-" * 64,
        f"Days to Next Stage   : {_fmt_days(sim_result.get('days_to_next_stage'))} -> {sim_result.get('next_stage_target_label')}",
        f"Critical (<50% Cur)  : {_fmt_days(sim_result.get('days_to_critical_window'))}",
        f"Palliative (<20% Cur): {_fmt_days(sim_result.get('days_to_palliative_only'))}",
    ]

    ax_d.text(
        0.04, 0.82, "\n".join(report_lines),
        transform=ax_d.transAxes, fontsize=7.9, family="monospace",
        color="#0F172A", va="top", linespacing=1.40,
    )

    # Disclaimer strip wrapped cleanly inside bottom of card
    ax_d.text(
        0.04, 0.045,
        "Research Simulation Only: Estimates derived from published VDT literature;\n"
        "not a substitute for histopathological staging or oncologist evaluation.",
        transform=ax_d.transAxes, fontsize=7.2, style="italic", color="#475569",
        va="bottom", linespacing=1.30,
    )

    fig.suptitle(
        "Pan-Cancer Biophysical Tumor Growth & Critical Intervention Window Report",
        fontsize=14.0, fontweight="bold", y=0.965, color="#0F172A",
    )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#FFFFFF")

    return fig


# ---------------------------------------------------------------------------
# 4. Self-Test Suite (All 26 Subclasses + Gompertz Monotonicity + 4-Panel PNG)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    expected_26 = sorted([
        "all_benign", "all_early", "all_pre", "all_pro",
        "brain_glioma", "brain_menin", "brain_tumor",
        "breast_benign", "breast_malignant",
        "cervix_dyk", "cervix_koc", "cervix_mep", "cervix_pab", "cervix_sfi",
        "kidney_normal", "kidney_tumor",
        "colon_aca", "colon_bnt", "lung_aca", "lung_bnt", "lung_scc",
        "lymph_cll", "lymph_fl", "lymph_mcl",
        "oral_normal", "oral_scc",
    ])
    actual_26 = sorted(SUBTYPE_GROWTH_KINETICS.keys())
    assert actual_26 == expected_26, f"Subclass mismatch: {set(expected_26) ^ set(actual_26)}"
    print(f"[PASS] Verified all {len(actual_26)} subclasses in SUBTYPE_GROWTH_KINETICS.")

    # Verify simulation behavior across all 26 subclasses
    print("\n=== Biophysical Gompertz Simulation Summary Across All 26 Subclasses ===")
    print(f"{'Subclass':<18} {'Mode':<21} {'VDT_eff(d)':<11} {'%/day':<8} {'D(0)->D(180)':<15} {'CritWin':<10} {'PallWin':<10}")
    print("-" * 100)

    for sub in expected_26:
        is_ben = SUBTYPE_GROWTH_KINETICS[sub]["is_benign"]
        res = simulate_tumor_progression(
            subclass_name=sub,
            current_area_pct=6.5,
            current_diameter_mm=22.0,
            malignancy_score=0.08 if is_ben else 0.91,
            predicted_stage_idx=0 if is_ben else 1,
            num_regions=1,
            curability_with_tx=99.0 if is_ben else 80.0,
            curability_without_tx=99.0 if is_ben else 8.0,
        )
        assert res["clinical_disclaimer"] == CLINICAL_DISCLAIMER
        diams = res["projected_diameter_mm"]
        vols = res["volume_multiplier"]
        curabs = res["untreated_curability_curve"]

        if is_ben:
            assert res["growth_rate_pct_per_day"] == 0.0
            assert "Stable / Benign" in res["status_summary"]
            assert all(v == 1.0 for v in vols)
            assert res["days_to_critical_window"] is None
            vdt_str = "N/A"
        else:
            # Strict monotonicity checks
            assert all(diams[i] <= diams[i + 1] for i in range(len(diams) - 1)), f"Non-monotonic diameter in {sub}"
            assert all(vols[i] <= vols[i + 1] for i in range(len(vols) - 1)), f"Non-monotonic volume in {sub}"
            assert all(curabs[i] >= curabs[i + 1] for i in range(len(curabs) - 1)), f"Non-monotonic curability in {sub}"
            assert res["days_to_critical_window"] is not None or sub in {"brain_menin", "brain_tumor", "cervix_koc", "lymph_cll"}
            vdt_str = f"{res['vdt_eff_days']:.1f}"

        d0 = diams[0]
        d180 = diams[4]  # horizon 180d
        cw = str(res["days_to_critical_window"]) + "d" if res["days_to_critical_window"] is not None else ">10yr"
        pw = str(res["days_to_palliative_only"]) + "d" if res["days_to_palliative_only"] is not None else ">10yr"
        print(
            f"{sub:<18} {res['growth_mode']:<21} {vdt_str:<11} {res['growth_rate_pct_per_day']:<8.2f} "
            f"{d0:>5.1f}->{d180:<6.1f}mm {cw:<10} {pw:<10}"
        )

    # Render synthetic MRI-like brain glioma scan + CAM and save 4-panel figure
    rng = np.random.default_rng(42)
    h_img, w_img = 256, 256
    yy, xx = np.ogrid[:h_img, :w_img]
    # Elliptical brain phantom + bright tumor mass at (154, 108)
    brain_dist = ((xx - 128) / 96.0) ** 2 + ((yy - 128) / 110.0) ** 2
    tumor_dist = np.sqrt((xx - 154) ** 2 + (yy - 108) ** 2)
    base_gray = np.where(brain_dist <= 1.0, 95.0 + 18.0 * np.sin(xx * 0.08) * np.cos(yy * 0.08), 14.0)
    tumor_sig = 125.0 * np.exp(-(tumor_dist ** 2) / (2.0 * 17.0 ** 2))
    noise = rng.normal(0.0, 4.5, size=(h_img, w_img))
    scan_u8 = np.clip(base_gray + tumor_sig + noise, 0, 255).astype(np.uint8)
    orig_rgb = np.stack([scan_u8, scan_u8, scan_u8], axis=-1)

    cam_map = np.exp(-(tumor_dist ** 2) / (2.0 * 19.0 ** 2)).astype(np.float32)
    cam_map = (cam_map - cam_map.min()) / (cam_map.max() - cam_map.min())

    # Use existing ROI marker from src.xai_localization if available
    try:
        from xai_localization import mark_cancer_regions
        marked_rgb, roi_info = mark_cancer_regions(orig_rgb, cam_map, is_malignant_pred=True)
        area_pct = float(roi_info["lesion_area_pct"])
        num_reg = int(roi_info["num_regions"])
    except Exception:
        marked_rgb = orig_rgb.copy()
        area_pct = 5.4
        num_reg = 1

    glioma_sim = simulate_tumor_progression(
        subclass_name="brain_glioma",
        current_area_pct=area_pct,
        current_diameter_mm=24.5,
        malignancy_score=0.96,
        predicted_stage_idx=1,
        num_regions=max(1, num_reg),
        curability_with_tx=72.0,
        curability_without_tx=4.0,
    )
    overlay_rgb, overlay_meta = render_growth_projection_overlay(
        orig_rgb, cam_map, glioma_sim, return_metadata=True
    )
    assert overlay_rgb.shape == orig_rgb.shape and overlay_rgb.dtype == np.uint8

    stage1_mock = {
        "predicted_organ": "Brain Cancer",
        "organ_confidence": 0.992,
        "predicted_subclass": "brain_glioma",
        "subclass_confidence": 0.964,
        "malignancy_score": 0.96,
        "clinical_status": "Malignant / Abnormal",
        "roi_info": {"lesion_area_pct": area_pct, "num_regions": max(1, num_reg)},
    }
    stage2_mock = {
        "stage_label": "Stage II (Localized Intracranial Mass)",
        "predicted_stage_idx": 1,
        "curability_with_tx": 72.0,
        "curability_without_tx": 4.0,
    }

    out_png = Path(r"f:\OneDrive\Desktop\Cancer\artifacts\test_growth_projection.png")
    fig = render_stage_growth_report(
        orig_rgb=orig_rgb,
        cam_map=cam_map,
        marked_rgb=marked_rgb,
        stage1_report=stage1_mock,
        stage2_report=stage2_mock,
        sim_result=glioma_sim,
        save_path=out_png,
    )
    plt.close(fig)

    print(f"\n[PASS] Overlay metadata for brain_glioma: {overlay_meta}")
    print(f"[PASS] Saved 4-panel 300-DPI test figure to: {out_png} ({out_png.stat().st_size} bytes)")
