# PanCancer-HierX: Leakage-Aware Multi-Stage Cancer Detection, Tumor Growth Trajectory & XAI Localization

An end-to-end, research-grade two-stage pan-cancer AI pipeline combining **leakage-free multi-architecture deep learning (`PanCancer-HierX`)**, **Out-of-Distribution (OOD) clinical safety rejection**, **Grad-CAM++ / LayerCAM cancer region marking**, **real clinical cohort staging & survival prediction**, and **biophysical Gompertz tumor growth trajectory simulation**.

---

## Key Research Contributions

1. **Empirical Data Leakage Audit (`src/data_pipeline.py`)**
   - Audits all **130,002 images** in `obulisainaren/multi-cancer` (8 organ families, 26 subclasses) using 64-D rotation/flip-invariant perceptual-radial fingerprints (`67,740` clusters).
   - Demonstrates that naive random stratified splits leak **53.61%** (`10,454 / 19,501`) of test samples across augmented derivative clusters (`+0.58%` artificial accuracy inflation), and enforces **0.00% cluster overlap** via `StratifiedGroupKFold`.

2. **Stage-1 Pan-Cancer Classification & XAI Localization (`Multi_Cancer_PanX_Research.ipynb`)**
   - Benchmarks CNNs (`ResNet-50`, `DenseNet-121`, `EfficientNet-V2-S`), proposed **`HierConvNeXt-CBAM`** (multi-scale Stage-3/4 FPN + CBAM + organ-conditioned hierarchy + KL consistency loss), **`HierSwin-Tiny`**, and **`CrossGated-DualStream`** (spatial cross-gated CNN+ViT fusion).
   - **`PanCancer-HierX Ensemble`** achieves **98.97% accuracy** (95% CI `[98.78%, 99.13%]`), **0.9893 MCC**, **100.00% Organ Accuracy**, and **0.66% ECE** across all `19,501` leakage-free test images (McNemar significant against all individual models).
   - **External Zero-Shot Validation (`briscdataset/brisc2025`, N=860 unseen MRIs, 0 MD5 overlap)**: **99.53%** Organ Accuracy, **90.00%** 3-class Brain Subtype Accuracy (`89.77%` 26-class zero-shot), and **99.88%** (`859/860`) ROI bounding-box overlap with radiologist tumor masks.
   - **Out-of-Distribution (OOD) Safety Gate (`src/xai_localization.py`)**: Rejects non-medical uploads (documents, natural scenes) using predictive entropy and calibrated confidence thresholds.

3. **Stage-2 Multi-Stage Prognosis, Tumor Growth Rate & Critical Window (`Multi_Stage_Prognosis_Growth_Pipeline.ipynb`)**
   - Harmonizes **7,422 real clinical patient records** (`src/clinical_datasets.py`: SEER Breast Cancer, METABRIC, and Lung Cancer Clinical 2015–2025) into `data_stage2/`.
   - Trains **`ClinicalStagePrognosisNet`** (PyTorch residual tabular net with structured feature-dropout for both Full-Clinical and ROI-Only inference) + calibrated tree ensemble (`src/stage_prognosis_models.py`) reaching **89.41% Stage Accuracy** (Full-Clinical) and **67.41%** (ROI-Only).
   - Simulates untreated progression via subtype-specific **Gompertz Growth ODEs** (`src/tumor_growth_simulator.py`) across all 26 subclasses, outputting Volume Doubling Time (`VDT`), daily growth rate (`%/day`), `+30d/+90d/+180d/+365d` size projections, **concentric future tumor contours**, and estimated **critical untreated intervention windows**.

---

## Repository Structure

```text
├── Multi_Cancer_PanX_Research.ipynb               # Stage-1: Leakage audit, multi-agent CNN/ViT/Fusion training, XAI & upload
├── Multi_Stage_Prognosis_Growth_Pipeline.ipynb    # Stage-2: Clinical staging, curability, Gompertz growth & future contour marking
├── src/
│   ├── data_pipeline.py                           # Rotation-invariant clustering, StratifiedGroupKFold splits, FastThreadedBatchLoader
│   ├── models_cnn.py                              # HierConvNeXtCBAM, CNN baselines, HierarchicalConsistencyLoss
│   ├── models_hybrid.py                           # HierSwinTransformer, CrossGatedDualStreamNet, CalibratedMetaEnsemble + TTA
│   ├── xai_localization.py                        # MultiLayerGradCAMPlusPlus, mark_cancer_regions, OOD gate, faithfulness metrics
│   ├── evaluation_suite.py                        # Bootstrap CIs, McNemar test, ECE, confusion matrices, latency benchmark
│   ├── clinical_datasets.py                       # SEER / METABRIC / Lung clinical dataset ingestion & stratification
│   ├── stage_prognosis_models.py                  # ClinicalStagePrognosisNet + calibrated staging/curability ensemble
│   └── tumor_growth_simulator.py                  # 26-subclass Gompertz ODE simulator & future contour projection overlay
├── data_stage2/                                   # Harmonized clinical train/val/test CSVs (7,422 rows)
├── artifacts/                                     # Calibration JSONs & leakage audit summary
├── reports/                                       # Benchmark CSVs, XAI faithfulness, external BRISC 2025 JSON
└── figures/                                       # 300-DPI research & clinical localization figures
```

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Generate Stage-1 leakage-free splits (downloads obulisainaren/multi-cancer via kagglehub)
python src/data_pipeline.py --artifacts-dir artifacts

# 2. Train Stage-2 staging & curability models on data_stage2/
python src/stage_prognosis_models.py

# 3. Open and run either notebook in Jupyter / VS Code (use GPU-enabled kernel):
#    - Multi_Cancer_PanX_Research.ipynb (Stage-1 training, XAI, upload_and_diagnose)
#    - Multi_Stage_Prognosis_Growth_Pipeline.ipynb (Stage-2 staging, growth rate, critical window, upload_full_stage_prognosis)
```

> **Disclaimer:** All predictions, staging estimates, and tumor growth projections are strictly for **academic research and decision-support experimentation** and must not be used for clinical diagnosis or patient treatment without qualified medical and histopathological review.
