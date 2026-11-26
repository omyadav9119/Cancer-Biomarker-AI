"""Week 2 - preprocessing, annotation and data-quality report.

Input : data/processed/labeled_expression_matrix.csv  (samples x probes + metadata)
Output: data/processed/clean_matrix.pkl, feature_annotation.csv,
        results/data_quality_report.md, results/figures/qc_*.png
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from config import (CLEAN_MATRIX, FEATURE_ANNOTATION, FIG_DIR, LABELED_MATRIX,
                    META_COLS, RAW_DIR, RESULTS_DIR)

PALETTE = {"Healthy": "#2a9d8f", "Her2": "#e76f51", "Luminal A": "#457b9d",
           "Luminal B": "#8d6cab", "TNBC": "#e9c46a"}


def load_labeled():
    df = pd.read_csv(LABELED_MATRIX)
    meta = df[META_COLS].copy().set_index("sample_id")
    X = df.drop(columns=META_COLS).set_index(df["sample_id"])
    return X.astype("float32"), meta


# ------------------------------------------------------------------ annotation
def load_gpl570_annotation():
    """Return DataFrame[ID, gene_symbol, gene_title] or None if unavailable.

    Order tried: (1) a local file data/raw/GPL570_annotation.csv/.tsv,
                 (2) the platform table inside the GEOparse SOFT file (needs the GEO
                     family file in data/raw, created by download_geo.py).
    """
    for name in ("GPL570_annotation.csv", "GPL570_annotation.tsv"):
        p = RAW_DIR / name
        if p.exists():
            sep = "\t" if p.suffix == ".tsv" else ","
            t = pd.read_csv(p, sep=sep, comment="#", low_memory=False)
            return _standardise_annotation(t)
    try:
        import GEOparse
        gse = GEOparse.get_GEO(geo="GSE65194", destdir=str(RAW_DIR), silent=True)
        return _standardise_annotation(gse.gpls["GPL570"].table)
    except Exception as exc:  # no network / GEOparse missing
        warnings.warn(f"GPL570 annotation unavailable ({exc}); staying at probe level.")
        return None


def _standardise_annotation(t):
    cols = {c.lower().replace(" ", "_"): c for c in t.columns}
    id_col = cols.get("id") or cols.get("id_ref")
    sym = cols.get("gene_symbol") or cols.get("symbol")
    title = cols.get("gene_title") or cols.get("title")
    out = pd.DataFrame({"ID": t[id_col].astype(str),
                        "gene_symbol": t[sym].astype(str) if sym else "",
                        "gene_title": t[title].astype(str) if title else ""})
    return out.replace({"nan": ""})


def collapse_probes_to_genes(X, ann):
    """One feature per gene symbol.

    * drops probes with no symbol, Affymetrix controls (AFFX) and ambiguous probes that map
      to several genes ('///').
    * for genes with several probes keeps the probe with the highest mean expression
      (the common 'maxMean' rule, which avoids averaging good and bad probes).
    """
    a = ann.drop_duplicates("ID").set_index("ID").reindex(X.columns)
    sym = a.gene_symbol.fillna("")
    ok = (sym != "") & (~sym.str.contains("///")) & (~pd.Series(X.columns, index=X.columns).str.startswith("AFFX"))
    keep = X.columns[ok.values]
    means = X[keep].mean()
    best = (pd.DataFrame({"probe": keep, "gene": a.loc[keep, "gene_symbol"].values,
                          "mean": means.values})
            .sort_values("mean", ascending=False).drop_duplicates("gene"))
    Xg = X[best.probe.values].copy()
    Xg.columns = best.gene.values
    info = pd.DataFrame({"feature_id": best.gene.values, "probe_id": best.probe.values,
                         "gene_symbol": best.gene.values,
                         "gene_title": a.loc[best.probe.values, "gene_title"].values})
    return Xg, info


# ------------------------------------------------------------------ main
def main(collapse_genes=True):
    X, meta = load_labeled()
    print("Loaded", X.shape)
    report = {"n_samples": int(X.shape[0]), "n_probes_raw": int(X.shape[1]),
              "missing_values": int(X.isna().sum().sum()),
              "duplicate_probe_ids": int(X.columns.duplicated().sum()),
              "duplicate_sample_ids": int(X.index.duplicated().sum()),
              "value_min": float(X.values.min()), "value_max": float(X.values.max()),
              "class_counts": meta["class"].value_counts().to_dict(),
              "subtype_counts": meta["subtype"].value_counts().to_dict()}

    # sample-level quality: median / IQR per sample and correlation to the median profile
    med = X.median(axis=1)
    iqr = X.quantile(.75, axis=1) - X.quantile(.25, axis=1)
    # correlation of every sample with the median profile of ITS OWN class, so healthy tissue
    # (a minority with genuinely different biology) is not flagged just for being different.
    A = X.values.astype("float64")
    corr = pd.Series(index=X.index, dtype=float)
    for cls in meta["class"].unique():
        idx = np.where((meta.loc[X.index, "class"] == cls).values)[0]
        cm = np.median(A[idx], axis=0)
        a0 = A[idx] - A[idx].mean(1, keepdims=True); c0 = cm - cm.mean()
        corr.iloc[idx] = (a0 @ c0) / (np.linalg.norm(a0, axis=1) * np.linalg.norm(c0))
    z = corr.groupby(meta.loc[X.index, 'class']).transform(lambda v: (v - v.mean()) / v.std())
    outliers = corr.index[z < -3].tolist()
    qc = pd.DataFrame({"median": med, "iqr": iqr, "corr_to_median_profile": corr,
                       "z_corr": z}).join(meta)
    qc.to_csv(RESULTS_DIR / "sample_qc.csv")
    report["sample_median_range"] = [float(med.min()), float(med.max())]
    report["low_correlation_outliers_z_below_-3"] = outliers

    # probe annotation + collapse
    ann = load_gpl570_annotation() if collapse_genes else None
    if ann is not None:
        X_clean, info = collapse_probes_to_genes(X, ann)
        report["annotation"] = "GPL570 gene symbols (max-mean probe per gene)"
        report["n_genes_after_collapse"] = int(X_clean.shape[1])
    else:
        report["annotation"] = "NOT AVAILABLE - features are Affymetrix probe IDs"
        X_clean = X
        info = pd.DataFrame({"feature_id": X.columns, "probe_id": X.columns,
                             "gene_symbol": X.columns, "gene_title": ""})
    info.to_csv(FEATURE_ANNOTATION, index=False)

    # unsupervised low-information filter (no labels used -> no leakage)
    var = X_clean.var()
    keep = var[var > var.quantile(0.20)].index
    X_clean = X_clean[keep]
    report["n_features_after_variance_filter"] = int(X_clean.shape[1])
    joblib.dump({"X": X_clean, "meta": meta}, CLEAN_MATRIX)

    # ---------------- plots
    sns.set_theme(style="whitegrid")
    order = qc.sort_values(["subtype", "median"]).index
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.boxplot([X.loc[i].values for i in order], showfliers=False, widths=.7,
               medianprops=dict(color="k", lw=.8))
    ax.set_xticks([]); ax.set_xlabel(f"{len(order)} samples (grouped by subtype)")
    ax.set_ylabel("log2 expression"); ax.set_title("Per-sample expression distributions")
    fig.tight_layout(); fig.savefig(FIG_DIR / "qc_sample_boxplot.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for cls, col in (("Healthy", "#2a9d8f"), ("Cancer", "#e76f51")):
        for sid in meta.index[meta["class"] == cls]:
            sns.kdeplot(X.loc[sid].values, ax=ax, color=col, alpha=.25, lw=.8)
    ax.plot([], [], color="#2a9d8f", label="Healthy"); ax.plot([], [], color="#e76f51", label="Cancer")
    ax.legend(); ax.set_xlabel("log2 expression"); ax.set_title("Density per sample")
    fig.tight_layout(); fig.savefig(FIG_DIR / "qc_density.png", dpi=150); plt.close(fig)

    top = X_clean.var().nlargest(5000).index
    Z = (X_clean[top] - X_clean[top].mean()) / X_clean[top].std().replace(0, 1)
    pca = PCA(n_components=5, random_state=42).fit(Z)
    pcs = pd.DataFrame(pca.transform(Z), index=Z.index, columns=[f"PC{i+1}" for i in range(5)]).join(meta)
    pcs.to_csv(RESULTS_DIR / "pca_coordinates.csv")
    ev = pca.explained_variance_ratio_
    report["pca_explained_variance_PC1_to_PC5"] = [round(float(v), 4) for v in ev]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, hue in zip(axes, ["class", "subtype"]):
        sns.scatterplot(data=pcs, x="PC1", y="PC2", hue=hue, palette=None if hue == "class" else PALETTE,
                        s=45, ax=ax, edgecolor="white")
        ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)")
        ax.set_title(f"PCA coloured by {hue}")
    fig.tight_layout(); fig.savefig(FIG_DIR / "qc_pca.png", dpi=150); plt.close(fig)

    top100 = X_clean.var().nlargest(100).index
    lut = meta["subtype"].map(PALETTE)
    g = sns.clustermap(X_clean[top100].T, col_colors=lut.values, z_score=0, cmap="vlag",
                       xticklabels=False, yticklabels=False, figsize=(10, 8), center=0, vmin=-3, vmax=3)
    g.fig.suptitle("Top-100 most variable features (z-scored); colour bar = subtype", y=1.01)
    g.savefig(FIG_DIR / "qc_heatmap_top100.png", dpi=130); plt.close("all")

    (RESULTS_DIR / "data_quality_report.json").write_text(json.dumps(report, indent=2))
    md = ["# Data quality report - GSE65194 (GPL570, log2 GC-RMA)\n",
          f"* Samples (patient level, technical replicates averaged): **{report['n_samples']}**",
          f"* Classes: {report['class_counts']}", f"* Subtypes: {report['subtype_counts']}",
          f"* Raw probes: {report['n_probes_raw']:,}; missing values: {report['missing_values']}; "
          f"duplicate probe IDs: {report['duplicate_probe_ids']}; duplicate sample IDs: {report['duplicate_sample_ids']}",
          f"* Value range: {report['value_min']:.2f} - {report['value_max']:.2f} (consistent with a log2 scale)",
          f"* Per-sample median expression: {report['sample_median_range'][0]:.2f} - {report['sample_median_range'][1]:.2f}",
          f"* Low-correlation outlier samples (z < -3): {outliers or 'none'}",
          f"* Annotation: {report['annotation']}",
          f"* Features kept after unsupervised variance filter: **{report['n_features_after_variance_filter']:,}**",
          f"* PCA explained variance PC1-5: {report['pca_explained_variance_PC1_to_PC5']}",
          "\nFigures: `results/figures/qc_*.png`. Outliers are flagged, not removed automatically."]
    (RESULTS_DIR / "data_quality_report.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
