# Data quality report - GSE65194 (GPL570, log2 GC-RMA)

* Samples (patient level, technical replicates averaged): **141**
* Classes: {'Cancer': 130, 'Healthy': 11}
* Subtypes: {'TNBC': 41, 'Her2': 30, 'Luminal B': 30, 'Luminal A': 29, 'Healthy': 11}
* Raw probes: 54,673; missing values: 0; duplicate probe IDs: 0; duplicate sample IDs: 0
* Value range: -1.11 - 20.00 (consistent with a log2 scale)
* Per-sample median expression: 3.16 - 3.71
* Low-correlation outlier samples (z < -3): ['TUM013']
* Annotation: GPL570 gene symbols (max-mean probe per gene)
* Features kept after unsupervised variance filter: **17,324**
* PCA explained variance PC1-5: [0.1729, 0.1072, 0.0631, 0.0437, 0.0373]

Figures: `results/figures/qc_*.png`. Outliers are flagged, not removed automatically.