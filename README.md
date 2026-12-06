# PanCancer-HierX: Leakage-Aware Multi-Stage Cancer Detection, Tumor Growth Trajectory & XAI Localization

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.11%2Bcu128-ee4c2c.svg)](https://pytorch.org/)
[![Stage-1 Accuracy](https://img.shields.io/badge/Leakage--Free%20Test%20Acc-98.97%25-10b981.svg)](#step-2-multi-architecture-training--quantitative-benchmark)
[![External BRISC 2025](https://img.shields.io/badge/BRISC%202025%20Zero--Shot-90.00%25%20%2F%2099.53%25%20Organ-0284c7.svg)](#step-5-zero-shot-external-validation-brisc-2025--ood-safety-gate)
[![Stage-2 Clinical Acc](https://img.shields.io/badge/Stage--2%20Clinical%20Acc-89.41%25-f59e0b.svg)](#step-6-stage-2-clinical-staging-curability--survival-modeling)

An end-to-end, research-grade **two-stage pan-cancer AI pipeline** built across **8 organ families** and **26 diagnostic subclasses** (`130,002` medical images + `7,422` real clinical oncology records + `860` external radiologist-masked brain MRIs). Anyone reading this repository can follow the complete visual workflow from **raw scan → leakage-free diagnosis → cancer ROI marking → clinical staging → Gompertz tumor growth trajectory & critical treatment window**.

---

## End-to-End Pipeline Architecture

```mermaid
flowchart TD
    A["Input Medical Scan (MRI / CT / Histology / Cytology / Pap / Oral)"] --> B["Stage-1: PanCancer-HierX Calibrated Ensemble"]
    B --> C{"OOD Safety Gate (Entropy <= 0.48, Organ >= 60%, Sub >= 35%)"}
    C -- "Out-of-Distribution" --> D["Reject Safely: Non-Medical / OOD Image Alert"]
    C -- "Valid Medical Scan" --> E["Organ (8) + Subtype (26) + Malignancy Triage"]
    E --> F["Multi-Layer Grad-CAM++ & LayerCAM ROI Marking"]
    F --> G["Extract Biomarkers: ROI Area %, Regions, Mean CAM"]
    G --> H["Stage-2: ClinicalStagePrognosisNet + Tree Ensemble"]
    I["Optional Patient Clinical Inputs (Age, Grade, Nodes, Size)"] --> H
    H --> J["Stage (I-IV) + Curability (With vs. Without Tx) + Survival (mo)"]
    J --> K["Gompertz Tumor Growth ODE Simulator (26 Subtypes VDT)"]
    K --> L["Future Size Contours (+30d / +90d / +180d) & Critical Window"]
```

---

## Repository Notebooks & Modules

| File | Role |
|---|---|
| [`Multi_Cancer_PanX_Research.ipynb`](Multi_Cancer_PanX_Research.ipynb) | **Stage-1 Notebook (36 cells):** Leakage audit, multi-modality EDA, CNN/ViT/CrossGated training, ablation study, calibrated ensemble + 4-view TTA, XAI faithfulness, and standalone `upload_and_diagnose(open_dialog=True)` |
| [`Multi_Stage_Prognosis_Growth_Pipeline.ipynb`](Multi_Stage_Prognosis_Growth_Pipeline.ipynb) | **Stage-2 Notebook (16 cells):** SEER/METABRIC/Lung clinical cohort harmonization, Stage-2 staging & curability models, 26-subtype Gompertz ODE growth simulation, future contour overlays, and `upload_full_stage_prognosis(open_dialog=True)` |
| [`src/data_pipeline.py`](src/data_pipeline.py) | 64-D rotation/flip-invariant perceptual-radial clustering (`67,740` clusters), `StratifiedGroupKFold` splits, and `FastThreadedBatchLoader` |
| [`src/models_cnn.py`](src/models_cnn.py) | `HierConvNeXtCBAM` (Stage-3/4 FPN + CBAM + Organ-Conditioned Hierarchy), CNN baselines (`ResNet-50`, `DenseNet-121`, `EfficientNet-V2-S`), and `HierarchicalConsistencyLoss` |
| [`src/models_hybrid.py`](src/models_hybrid.py) | `HierSwinTransformer`, `CrossGatedDualStreamNet` (ConvNeXt + Swin cross-gating), and `CalibratedMetaEnsemble` + 4-view TTA |
| [`src/xai_localization.py`](src/xai_localization.py) | Pure-PyTorch `MultiLayerGradCAMPlusPlus`, `mark_cancer_regions`, OOD rejection gate, `diagnose_and_mark_image`, and Insertion/Deletion faithfulness metrics |
| [`src/evaluation_suite.py`](src/evaluation_suite.py) | Bootstrap 95% CIs, McNemar's test, ECE reliability diagrams, confusion matrices, and GPU latency benchmarking |
| [`src/clinical_datasets.py`](src/clinical_datasets.py) | Ingestion, deduplication, and stratified splitting of `7,422` real clinical records (`data_stage2/`) |
| [`src/stage_prognosis_models.py`](src/stage_prognosis_models.py) | `ClinicalStagePrognosisNet` (feature-dropout multi-task net) + calibrated sklearn ensemble (`Full-Clinical` & `ROI-Only`) |
| [`src/tumor_growth_simulator.py`](src/tumor_growth_simulator.py) | 26-subclass literature VDT kinetics, Gompertz ODE integration, untreated critical windows, and 4-panel growth contour reports |

---

## Step-by-Step Visual Walkthrough

### Step 1: Multi-Modality Dataset & Near-Duplicate Leakage Audit (`130,002` Images)

The [`obulisainaren/multi-cancer`](https://www.kaggle.com/datasets/obulisainaren/multi-cancer) dataset spans **8 organ families** and **26 subclasses** across blood smears, brain MRI, histopathology, Pap smears, kidney CT, and oral imaging. Because the dataset was balanced to ~5,000 images per subclass using upstream augmentations, **naive random splitting leaks `53.61%` (`10,454 / 19,501`) of test images** across augmented near-duplicate twins.

We compute **64-D rotation/flip-invariant perceptual-radial fingerprints** across all `130,002` images, group derivatives into **`67,740` unique clusters**, and enforce **0.00% cross-split overlap** (`0` shared filepaths, `0` shared MD5 hashes, `0` shared cluster IDs across `91,002` train / `19,499` val / `19,501` test).

<p align="center">
  <img src="figures/fig2_modality_samples.png" alt="Multi-Modality Samples Across 8 Organ Families" width="96%"/>
</p>
<p align="center">
  <img src="figures/fig1_leakage_audit.png" alt="Near-Duplicate Redundancy and Data Leakage Audit" width="96%"/>
</p>

---

### Step 2: Multi-Architecture Training & Quantitative Benchmark

We train and benchmark **CNN baselines**, our proposed **`HierConvNeXt-CBAM`**, **`HierSwin-Tiny`**, **`CrossGated-DualStream`**, ablation variants, and the **`PanCancer-HierX Ensemble`** on the **exact same `13,000` balanced leakage-free training subset** (`500/subclass`; configurable via `train_max_per_class = None` for all `91,002` images) and evaluate on **all `19,501` leakage-free test images**.

<table>
  <tr>
    <td width="50%"><img src="figures/fig3_hier_convnext_curves.png" alt="HierConvNeXt-CBAM Training Curves"/></td>
    <td width="50%"><img src="figures/fig4_model_comparison.png" alt="Leakage-Free Benchmark Comparison"/></td>
  </tr>
</table>

| Model | Params (M) | Subclass Acc (%) | 95% Bootstrap CI | Macro-F1 (%) | MCC | OvR AUC | ECE (%) ↓ | Organ Acc (%) | Mal AUC | Latency (ms/img) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ResNet-50` | 23.56 | 98.48 | [98.25, 98.68] | 98.48 | 0.9842 | 0.9998 | 4.09 | 100.00 | 0.9992 | 3.97 |
| `DenseNet-121` | 6.98 | 98.28 | [98.05, 98.51] | 98.28 | 0.9821 | 0.9998 | 3.64 | 99.99 | 0.9993 | 9.00 |
| `EfficientNet-V2-S` | 20.21 | 98.72 | [98.52, 98.89] | 98.72 | 0.9866 | 0.9998 | 3.95 | 99.99 | 0.9997 | 9.47 |
| `Ablation-FlatConvNeXt` | 28.81 | 98.33 | [98.10, 98.53] | 98.33 | 0.9826 | 0.9998 | 2.99 | — | 0.9993 | 5.69 |
| `Ablation-MultiScaleCBAM` | 29.05 | 98.39 | [98.18, 98.59] | 98.39 | 0.9833 | 0.9998 | 2.98 | — | 0.9994 | 6.08 |
| `HierConvNeXt-CBAM` (Ours) | 29.07 | 98.55 | [98.35, 98.75] | 98.54 | 0.9849 | 0.9999 | 0.91 | 99.99 | 0.9995 | 6.73 |
| `HierSwin-Tiny` (Ours) | 29.33 | 98.22 | [97.98, 98.43] | 98.21 | 0.9815 | 0.9998 | **0.64** | 100.00 | 0.9992 | 7.49 |
| `CrossGated-DualStream` (Ours) | 58.18 | 98.25 | [98.02, 98.46] | 98.25 | 0.9819 | 0.9998 | 0.90 | 99.99 | 0.9993 | 13.71 |
| **`PanCancer-HierX Ensemble`** | **136.79** | **98.97** | **[98.78, 99.13]** | **98.97** | **0.9893** | **0.9999** | **0.66** | **100.00** | **0.9998** | 37.40 |
| `PanCancer-HierX (+4-View TTA)` | 136.79 | 98.87 | [98.68, 99.05] | 98.87 | 0.9882 | 0.9999 | 0.74 | 100.00 | 0.9998 | 18.92 |

- **Statistical Significance (McNemar's Test):** `PanCancer-HierX (+4-View TTA)` significantly outperforms every individual model (`p = 3.37e-2` vs `EfficientNet-V2-S`, `p = 1.37e-3` vs `HierConvNeXt-CBAM`, `p = 3.19e-4` vs `ResNet-50`, `p = 9.97e-9` vs `CrossGated-DualStream`, `p = 5.32e-10` vs `HierSwin-Tiny`).
- **Leakage Inflation Proof:** On `splits_standard.csv`, leaked test samples scored **99.07%** vs **98.49%** on cluster-disjoint unseen samples (`+0.58%` artificial inflation).

---

### Step 3: Organ & Subclass Confusion Matrices + Calibration

The ensemble achieves **100.00% Organ Accuracy** across all 8 cancer families and **0.66%–0.74% ECE** (roughly **6× better probability calibration** than `ResNet-50` or `EfficientNet-V2-S`).

<table>
  <tr>
    <td width="50%"><img src="figures/fig5_organ_confusion_matrix.png" alt="8-Organ Confusion Matrix"/></td>
    <td width="50%"><img src="figures/fig7_reliability_diagram.png" alt="Reliability Calibration Diagram"/></td>
  </tr>
</table>
<p align="center">
  <img src="figures/fig6_subclass_confusion_matrix.png" alt="26-Subclass Confusion Matrix" width="88%"/>
</p>

---

### Step 4: Explainable AI (XAI) Cancer Region Marking & Faithfulness

Using pure-PyTorch **Grad-CAM++, LayerCAM, and Multi-Scale Fusion**, [`mark_cancer_regions`](src/xai_localization.py) isolates suspected tumor contours via hybrid Otsu + percentile thresholding, renders bounding boxes and peak focus crosshairs on malignant predictions, and displays a calm green reference contour on benign/normal tissues.

<p align="center">
  <img src="figures/fig8_multiorgan_xai_gallery.png" alt="8-Organ Explainable Cancer Localization Gallery" width="98%"/>
</p>

<table>
  <tr>
    <td width="50%"><img src="figures/demo_brain_glioma.png" alt="Malignant Brain Glioma 4-Panel Report"/></td>
    <td width="50%"><img src="figures/demo_kidney_normal.png" alt="Normal Kidney CT 4-Panel Report"/></td>
  </tr>
</table>

**Quantitative XAI Faithfulness (`N = 104` balanced test samples, 4/subclass):**

| XAI Method | Average Drop % (↓ better) | Average Increase % (↑ better) | Deletion AUC (↓ better) | Insertion AUC (↑ better) |
|---|---:|---:|---:|---:|
| `gradcam` (Standard) | 42.70 | 11.54 | 0.6790 | 0.8376 |
| **`gradcam_pp` (Grad-CAM++)** | **3.97** | **16.35** | 0.5260 | **0.8899** |
| `layercam` | 69.70 | 0.96 | **0.4882** | 0.8558 |
| `fused` (Grad-CAM++ + LayerCAM) | 10.52 | 11.54 | 0.5227 | 0.8845 |

---

### Step 5: Zero-Shot External Validation (`BRISC 2025`) & OOD Safety Gate

1. **External Unseen Generalization ([`briscdataset/brisc2025`](https://www.kaggle.com/datasets/briscdataset/brisc2025), `N = 860` tumor MRIs + `860` radiologist masks, `0` MD5 overlap with all `130,002` training/val/test images):**
   - **Organ Accuracy (`Brain Cancer` out of 8 organs):** **`99.53%`**
   - **26-Class Zero-Shot Exact Subtype Accuracy:** **`89.77%`** (`90.00%` within 3 brain classes, `Macro-F1 = 89.93%`, `MCC = 0.8504`)
   - **Malignancy Flagged Rate:** **`99.88%`** (`859 / 860`)
   - **Radiologist Ground-Truth Mask Verification (Ensemble Grad-CAM++):** **`99.88%` (`859 / 860`)** bounding-box overlap with true tumor masks; **`42.44%`** Pointing Game (`24px` CAM stride tolerance; `20.58%` exact pixel hit).
2. **Out-of-Distribution (OOD) Safety Gate:** Automatically rejects non-medical images (documents, charts, natural photos) when `norm_entropy > 0.48`, `organ_confidence < 60%`, or `subclass_confidence < 35%`, preventing false tumor alerts.

<table>
  <tr>
    <td width="58%"><img src="figures/fig9_external_brisc2025_validation.png" alt="BRISC 2025 Radiologist Mask vs Grad-CAM++ Validation"/></td>
    <td width="42%"><img src="figures/test_ood_rejected.png" alt="OOD Non-Medical Document Rejection"/></td>
  </tr>
</table>

---

### Step 6: Stage-2 Clinical Staging, Curability & Survival Modeling

[`src/clinical_datasets.py`](src/clinical_datasets.py) harmonizes **`7,422` real clinical oncology records** (`5,195` train / `1,113` val / `1,114` test) across **SEER Breast Cancer (`4,023`)**, **METABRIC (`1,399`)**, and **Lung Cancer Clinical 2015–2025 (`2,000`)**. [`src/stage_prognosis_models.py`](src/stage_prognosis_models.py) trains a PyTorch **`ClinicalStagePrognosisNet`** (using structured feature-dropout) plus a tree ensemble for both **Full-Clinical** and **ROI-Only** inference:

<p align="center">
  <img src="figures/stage2_fig1_clinical_cohort.png" alt="Harmonized Clinical Staging Cohort Analysis" width="96%"/>
</p>

| Evaluation Mode (`clinical_test.csv`, `n = 1,114`) | Model | Stage Acc (%) | Stage Macro-F1 (%) | Curability ROC-AUC | Survival MAE (months) | Stage ECE (%) ↓ |
|---|---|---:|---:|---:|---:|---:|
| **Full-Clinical** (Size + Grade + Nodes + Metastasis + Age + Organ) | `ClinicalStagePrognosisNet` | 88.51 | 89.07 | 0.8076 | 27.04 | **1.72** |
| **Full-Clinical** | `Sklearn_Ensemble` (HGB+RF+ET) | **89.41** | **89.48** | 0.8107 | 26.06 | 7.56 |
| **Full-Clinical** | `Calibrated_Stage2_Ensemble` | 88.51 | 88.69 | **0.8114** | **25.85** | 2.66 |
| **ROI-Only** (Scan-Derived Biomarkers Only) | `ClinicalStagePrognosisNet` | **67.41** | **62.92** | 0.7002 | 27.50 | 7.46 |
| **ROI-Only** | `Calibrated_Stage2_Ensemble` | 67.06 | 60.70 | **0.7097** | **27.44** | 2.77 |

---

### Step 7: Biophysical Gompertz Tumor Growth Projection & Critical Window

Using published **Volume Doubling Times (`VDT`)** for all 26 subclasses ([`src/tumor_growth_simulator.py`](src/tumor_growth_simulator.py)), Stage-2 integrates the analytical **Gompertz Growth ODE** (`V(t) = K · (V₀/K)^exp(-αt)`), draws **concentric future tumor contours (`t=0`, `+30d`, `+90d`, `+180d`)** directly on the scan, plots untreated curability decay, and estimates **days to next stage** and **critical low-curability thresholds**.

<p align="center">
  <img src="figures/stage2_fig2_subtype_vdt_kinetics.png" alt="Literature Volume Doubling Times Across 17 Malignant Subtypes" width="90%"/>
</p>

<table>
  <tr>
    <td width="50%"><img src="figures/ext_brisc_glioma_stage2_growth.png" alt="External BRISC Glioma Growth & Critical Window Report"/></td>
    <td width="50%"><img src="figures/unseen_breast_mal_stage2_growth.png" alt="Unseen Breast Malignant Growth & Curability Decay"/></td>
  </tr>
</table>
<p align="center">
  <img src="figures/unseen_kidney_normal_stage2_growth.png" alt="Benign Kidney Normal Stability Report" width="60%"/>
</p>

---

## Honest Scientific Validation Scope & Limitations

| Output Component | Validation Basis | Honest Caveat |
|---|---|---|
| **Organ (8) & Subclass (26) Classification** | **Empirically Validated:** `19,501` leakage-free test images (`98.97%`) + `860` unseen `BRISC 2025` MRIs (`90.00%` / `99.53%` organ) | Stage-1 trained on balanced `500/class` (`13k`) subset; full `91,002` run supported via config toggle |
| **Cancer ROI Localization** | **Empirically Validated:** `859/860` (`99.88%`) bounding-box overlap with `BRISC 2025` radiologist masks + XAI faithfulness | Weakly supervised Grad-CAM++ marks coarse tumor zones (`mean box IoU = 0.0556`), not pixel-tight segmentation |
| **Clinical Stage (`I–IV`) & Curability** | **Validated on Tabular Cohorts (`n = 1,114`):** `89.41%` Full-Clinical / `67.41%` ROI-Only | `multi-cancer` images lack AJCC stage labels; image→stage uses calibrated ROI-to-mm proxy; `ROI-Only` lacks lymph-node/metastasis status |
| **Growth Rate, Future Size & Critical Window** | **Biophysical Simulation:** Calibrated from peer-reviewed VDT literature & Gompertz ODEs | **Not longitudinally validated** against untreated serial follow-up scans; decision-support simulation only |

> **Medical Disclaimer:** All predictions, staging outputs, curability curves, and tumor growth projections are strictly for **academic research and computational decision-support experimentation**. They must **never** replace biopsy, DICOM radiological caliper measurement, or licensed oncologist evaluation.

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate Stage-1 leakage-free splits (downloads obulisainaren/multi-cancer via kagglehub)
python src/data_pipeline.py --artifacts-dir artifacts

# 3. (Optional) Re-train Stage-2 clinical staging & curability models on data_stage2/
python src/stage_prognosis_models.py
```

### Interactive Image Upload & Testing in Notebooks
- **Stage-1 Diagnosis, ROI Marking & OOD Rejection:** Open [`Multi_Cancer_PanX_Research.ipynb`](Multi_Cancer_PanX_Research.ipynb), select the GPU kernel, run the **Step 14B** setup cell, then run `upload_and_diagnose(open_dialog=True)` to pick any image via Windows File Dialog.
- **Full Stage-1 + Stage-2 Staging, Future Contours & Growth Window:** Open [`Multi_Stage_Prognosis_Growth_Pipeline.ipynb`](Multi_Stage_Prognosis_Growth_Pipeline.ipynb), run **Step 1** and **Step 5–7**, then run `upload_full_stage_prognosis(open_dialog=True)`.
