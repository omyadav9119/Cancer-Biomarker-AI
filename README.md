# Cancer-Biomarker-AI

Machine-learning classification of **breast tumour vs healthy breast tissue** from gene-expression data, plus
biomarker discovery and an interactive Streamlit dashboard.

> **Research prototype - not a clinically validated diagnostic tool.**

## 1. Biological problem
Which genes distinguish breast cancer from healthy breast tissue, and can a model trained on expression profiles
classify an unseen sample - without information leaking from test data into training?

## 2. Dataset
NCBI GEO **GSE65194** - Affymetrix HG-U133 Plus 2.0 (**GPL570**), processed log2 GC-RMA values.
178 arrays -> cell lines removed (14) -> technical duplicate arrays **averaged per patient** (so a patient never sits in
both train and test) -> **141 samples: 130 tumours (TNBC 41, Her2 30, Luminal B 30, Luminal A 29) and 11 healthy**.
54,673 probes; no missing values. Healthy samples span array batches B1-B5, so tumour/normal is not confounded with the
batches that contain only tumours (B6-B8).

## 3. Architecture
```
GEO download -> build labeled matrix -> preprocess/QC -> differential expression -> nested-CV ML
   -> biomarker discovery -> Streamlit dashboard            (external validation: TCGA-BRCA, optional)
```
| Module | File |
|---|---|
| Data collection | `src/data_collection/*.py`, `src/build_labeled_matrix.py` |
| Preprocessing & QC | `src/preprocess.py` |
| Feature selection / DE | `src/feature_selection.py` |
| ML engine | `src/train_model.py`, `src/evaluate_model.py` |
| Biomarkers | `src/biomarkers.py` |
| Prediction helper | `src/predict.py` |
| External validation | `src/external_validation.py` |
| Dashboard | `dashboard/app.py` |

## 4. Methodology
* **QC:** per-sample distributions, class-aware correlation outlier check, PCA, heatmap, unsupervised removal of the 20 % lowest-variance features (no labels used).
* **Annotation:** if GPL570 annotation is available, probes are mapped to gene symbols; ambiguous (`///`) and AFFX probes dropped; for multi-probe genes the highest-mean probe is kept.
* **Differential expression:** Mann-Whitney U per feature, Benjamini-Hochberg FDR, log2FC = mean difference (data already log2). *Exploratory, uses all samples.*
* **Models:** Logistic Regression, SVM, Random Forest - all class-weighted. Pipeline = `SelectKBest(ANOVA-F) -> StandardScaler -> classifier`.
* **Validation:** **nested CV** - outer 5-fold x 3-repeat stratified CV estimates performance; inner 3-fold grid search tunes `k` and model hyper-parameters on training data only. Feature selection is refit in every fold. Metrics are pooled per repeat (each sample predicted once), because a single fold holds only ~2 healthy samples.
* **Sanity checks:** stratified 80/20 hold-out; label-permutation test (30 shuffles).
* **Biomarkers:** selection stability (200 subsamples) + logistic-regression weight + permutation importance (log-loss, held-out folds) -> composite rank (SHAP added automatically if `shap` is installed).

## 5. Results

All numbers below come from running `python src/run_pipeline.py` on the full dataset
(141 samples: 130 cancer, 11 healthy; 17,324 genes after annotation and variance filtering).

### 5.1 Model comparison - nested cross-validation (5 folds x 3 repeats)
Hyper-parameters and feature selection were fitted inside each training fold only. Metrics are pooled per repeat (each sample predicted once) and averaged over the 3 repeats. Standard deviations are in `results/model_comparison.csv`.

| Model | Accuracy | Balanced accuracy | Precision | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| SVM | 1.000 | **1.000** | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Logistic Regression | 0.979 | 0.989 | 1.000 | 0.977 | 1.000 | 0.988 | 1.000 |
| Random Forest | 0.993 | 0.955 | 0.992 | 1.000 | 0.909 | 0.996 | 1.000 |

* **SVM** was best by balanced accuracy and made no errors in cross-validation.
* **Logistic Regression** called 2 of 130 cancer samples healthy (TUM095, TUM118).
* **Random Forest** called 1 of 11 healthy samples cancer (H9), which is why its specificity is 0.909.
* ROC-AUC is 1.000 for all three models, so balanced accuracy and the confusion matrices are the more informative comparison.

### 5.2 Stratified 80/20 hold-out (29 test samples, only 2 healthy)
| Model | Balanced accuracy | Sensitivity | Specificity | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 1.000 | 1.000 | 1.000 | 1.000 |
| SVM | 0.981 | 0.963 | 1.000 | 1.000 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 |

With only 2 healthy samples in the test set, this check cannot separate the models; rely on the cross-validation results above.

### 5.3 Leakage check
Real-label AUC = 1.000, versus a mean AUC of **0.479** (maximum 0.631) over 30 label permutations. The near-perfect scores are therefore not caused by information leaking from test data into training.

### 5.4 Differential expression (Cancer vs Healthy)
17,324 genes tested (Mann-Whitney U, Benjamini-Hochberg FDR): **11,041** significant at FDR < 0.05, and **4,235** also with |log2FC| >= 1 (2,724 higher and 1,511 lower in cancer). Strongest examples: SCARA5, SH3GL3 and CFD (much lower in cancer); UBE2T, PNP, SQLE and ECT2 (higher in cancer).

### 5.5 Top-10 biomarkers (composite of selection stability, model weight and permutation importance)
SH3GL3, AC092192.1, ALDH1L1, TUSC5, USHBP1, CCDC144CP, GPIHBP1, TESC, LOC101928896, MEFV - all lower in cancer. The 50-gene panel contains 49 genes lower and 1 higher in cancer; several are adipocyte, lipid-metabolism or stromal genes (e.g. LEP, CIDEC, GPD1, TUSC5, GPIHBP1), which suggests the classifier partly detects **loss of normal fat/stromal tissue** rather than tumour-specific biology. See [`results/biological_interpretation_report.md`](results/biological_interpretation_report.md) for the full discussion and `results/pathway_enrichment.csv` for Enrichr results.

### 5.6 Figures
Generated in `results/figures/` and viewable in the dashboard: `qc_pca.png`, `qc_heatmap_top100.png`, `volcano_plot.png`, `model_comparison.png`, `roc_curves.png`, `confusion_matrices.png`, `biomarker_importance.png`. Add dashboard screenshots to `results/screenshots/` and link them here.

> These are results on a single cohort for a research prototype - not a clinically validated diagnostic tool.

## 6. How to run
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
# Week 1 (needs internet) - skip if data/processed/labeled_expression_matrix.csv exists
python src/data_collection/create_expression_matrix.py && python src/data_collection/create_sample_metadata.py
python src/build_labeled_matrix.py
# Weeks 2-5
python src/run_pipeline.py
# Week 6
streamlit run dashboard/app.py
```
Run scripts from the repository root; they import `config.py` from `src/`, so use `python src/<script>.py`.
For **gene symbols** (instead of probe IDs) keep internet on once so `GEOparse` can read the GPL570 table, or place a
GPL570 annotation file at `data/raw/GPL570_annotation.csv` (columns `ID`, `Gene Symbol`, `Gene Title`).

## 7. External validation (TCGA-BRCA)
Download TCGA-BRCA STAR-counts/TPM from the GDC portal; keep *Primary Tumor* vs *Solid Tissue Normal*; log2(TPM+1);
**never merge it with the microarray matrix**. Then `python src/external_validation.py tcga_expression.csv tcga_labels.csv`
reports, for the top GEO candidate genes, the direction agreement, TCGA FDR and a sign test. (The module was smoke-tested on synthetic data only.)

## 8. Limitations
* Single cohort; 11 healthy samples -> wide uncertainty on specificity.
* Tumour vs normal differs massively (tissue composition: epithelial tumour vs fat/stroma-rich normal), so near-perfect accuracy is expected and top genes may reflect cell-type composition rather than tumour-specific biology.
* The biomarker panel is selected on all samples - importances are interpretive, not performance estimates.
* No clinical validation, no batch-correction beyond GC-RMA, no subtype-level classification yet.

## 9. Future work
TCGA-BRCA validation run; subtype classification (multi-class); pathway enrichment (Enrichr); batch-effect modelling; SHAP dashboards.