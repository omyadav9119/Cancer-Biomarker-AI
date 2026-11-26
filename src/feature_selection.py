"""Week 3 - differential expression (Cancer vs Healthy) and candidate genes.

Mann-Whitney U per feature, Benjamini-Hochberg FDR, log2 fold change (data are already
log2, so FC = difference of group means), volcano plot, top candidates.

NOTE: this analysis uses ALL samples and is for biological exploration only. Model
evaluation (train_model.py) performs feature selection inside each training fold.
"""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import CLEAN_MATRIX, FEATURE_ANNOTATION, FIG_DIR, RESULTS_DIR


def benjamini_hochberg(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(ranked, 0, 1)
    return out


def differential_expression(X, y):
    A = X.values.astype("float64")
    c, h = A[y == 1], A[y == 0]
    u = stats.mannwhitneyu(c, h, axis=0, alternative="two-sided", method="asymptotic")
    t = stats.ttest_ind(c, h, axis=0, equal_var=False)
    res = pd.DataFrame({"feature_id": X.columns,
                        "mean_cancer": c.mean(0), "mean_healthy": h.mean(0),
                        "log2FC": c.mean(0) - h.mean(0),
                        "U_stat": u.statistic, "p_value": u.pvalue,
                        "welch_t_p": t.pvalue})
    res["fdr_bh"] = benjamini_hochberg(res.p_value.fillna(1))
    # effect size: AUC = U / (n1*n2)  (probability cancer > healthy)
    res["auc_cancer_gt_healthy"] = res.U_stat / (len(c) * len(h))
    return res.sort_values("fdr_bh")


def volcano(res, fdr=0.05, lfc=1.0, path=None, labels=None):
    r = res.copy()
    r["nlp"] = -np.log10(r.p_value.clip(lower=1e-300))
    sig = (r.fdr_bh < fdr) & (r.log2FC.abs() >= lfc)
    up, down = sig & (r.log2FC > 0), sig & (r.log2FC < 0)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(r.log2FC[~sig], r.nlp[~sig], s=4, c="#bbbbbb", alpha=.5, label="n.s.")
    ax.scatter(r.log2FC[up], r.nlp[up], s=7, c="#e76f51", label=f"Up in cancer ({up.sum()})")
    ax.scatter(r.log2FC[down], r.nlp[down], s=7, c="#457b9d", label=f"Down in cancer ({down.sum()})")
    ax.axvline(lfc, ls="--", c="k", lw=.6); ax.axvline(-lfc, ls="--", c="k", lw=.6)
    # p-values saturate at the Mann-Whitney minimum (n_healthy=11), so label by effect size instead
    top = r[sig].reindex(r[sig].log2FC.abs().nlargest(8).index)
    for k, (_, row) in enumerate(top.iterrows()):
        ax.annotate(str(row.label_name) if "label_name" in r else row.feature_id, (row.log2FC, row.nlp),
                    xytext=(0, 12 + 9 * (k % 3)), textcoords="offset points", fontsize=7, ha="center",
                    arrowprops=dict(arrowstyle="-", lw=.4))
    ax.set_xlabel("log2 fold change (cancer - healthy)")
    ax.set_ylabel("-log10 p (Mann-Whitney)")
    ax.set_title(f"Volcano plot - FDR<{fdr}, |log2FC|>={lfc}")
    ax.legend(markerscale=3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return int(up.sum()), int(down.sum())


def main():
    d = joblib.load(CLEAN_MATRIX)
    X, meta = d["X"], d["meta"]
    y = meta.loc[X.index, "label"].values
    res = differential_expression(X, y)
    ann = pd.read_csv(FEATURE_ANNOTATION).drop_duplicates("feature_id").set_index("feature_id")
    res = res.join(ann[["probe_id", "gene_symbol", "gene_title"]], on="feature_id")
    res["label_name"] = np.where(res.gene_symbol.astype(str).str.len() > 0, res.gene_symbol, res.feature_id)
    res.to_csv(RESULTS_DIR / "differential_expression_all.csv", index=False)

    n_up, n_down = volcano(res, path=FIG_DIR / "volcano_plot.png")
    deg = res[(res.fdr_bh < 0.05) & (res.log2FC.abs() >= 1)]
    deg.to_csv(RESULTS_DIR / "differentially_expressed_genes.csv", index=False)

    # Top-50 candidates: significant, ranked by effect size (AUC distance from 0.5) then |log2FC|
    cand = deg.assign(effect=(deg.auc_cancer_gt_healthy - .5).abs()) \
              .sort_values(["effect", "log2FC"], key=lambda s: s.abs() if s.name == "log2FC" else s,
                           ascending=False).head(50)
    cand.to_csv(RESULTS_DIR / "top50_candidate_genes.csv", index=False)

    summary = {"features_tested": int(len(res)), "fdr<0.05": int((res.fdr_bh < .05).sum()),
               "fdr<0.05_and_|log2FC|>=1": int(len(deg)), "up_in_cancer": n_up, "down_in_cancer": n_down}
    print(summary)
    pd.Series(summary).to_json(RESULTS_DIR / "de_summary.json")
    print(cand[["feature_id", "gene_symbol", "log2FC", "fdr_bh", "auc_cancer_gt_healthy"]].head(15).to_string(index=False))


if __name__ == "__main__":
    main()
