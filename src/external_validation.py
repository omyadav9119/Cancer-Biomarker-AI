"""Advanced extension - independent validation on TCGA-BRCA (GDC).

Do NOT merge TCGA RNA-seq with the GEO microarray matrix. Each dataset is analysed on its own;
we then ask whether candidate GENES show the same direction of change in both.

Usage:
  python src/external_validation.py tcga_expression.csv tcga_labels.csv
    tcga_expression.csv : genes (HGNC symbols) x samples, log2(TPM+1) or log2(FPKM+1)
    tcga_labels.csv     : columns sample_id, sample_type  ('Primary Tumor' / 'Solid Tissue Normal')
Requires gene-level GEO results, i.e. preprocessing must have been run WITH GPL570 annotation
(otherwise features are probe IDs and cannot be matched to TCGA symbols).
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

from config import RESULTS_DIR
from feature_selection import benjamini_hochberg


def validate(expr, labels, top_n=50):
    geo = pd.read_csv(RESULTS_DIR / "differential_expression_all.csv")
    geo = geo[geo.gene_symbol.notna() & (geo.gene_symbol.astype(str) != "") & (geo.gene_symbol != geo.feature_id)]
    if geo.empty:
        raise SystemExit("GEO results are probe-level; re-run preprocessing with GPL570 annotation first.")
    cand = geo[(geo.fdr_bh < .05) & (geo.log2FC.abs() >= 1)].head(top_n)
    lab = labels.set_index("sample_id").sample_type
    tum = lab.index[lab == "Primary Tumor"].intersection(expr.columns)
    nor = lab.index[lab == "Solid Tissue Normal"].intersection(expr.columns)
    rows = []
    for _, r in cand.iterrows():
        g = r.gene_symbol
        if g not in expr.index:
            continue
        a, b = expr.loc[g, tum].astype(float).values, expr.loc[g, nor].astype(float).values
        p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        rows.append({"gene": g, "geo_log2FC": r.log2FC, "tcga_log2FC": a.mean() - b.mean(), "tcga_p": p,
                     "same_direction": np.sign(r.log2FC) == np.sign(a.mean() - b.mean())})
    out = pd.DataFrame(rows)
    out["tcga_fdr"] = benjamini_hochberg(out.tcga_p)
    out["replicated"] = out.same_direction & (out.tcga_fdr < .05)
    n, k = len(out), int(out.same_direction.sum())
    summary = {"genes_tested": n, "same_direction": k, "replicated_fdr<0.05": int(out.replicated.sum()),
               "sign_test_p": float(stats.binomtest(k, n, 0.5).pvalue) if n else None,
               "spearman_logFC": float(stats.spearmanr(out.geo_log2FC, out.tcga_log2FC).statistic) if n > 2 else None}
    out.to_csv(RESULTS_DIR / "external_validation_tcga.csv", index=False)
    return out, summary


if __name__ == "__main__":
    e = pd.read_csv(sys.argv[1], index_col=0)
    l = pd.read_csv(sys.argv[2])
    _, s = validate(e, l)
    print(s)
