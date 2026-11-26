"""Week 5 - biomarker discovery and interpretation.

Three independent lines of evidence per feature:
  1. Selection stability  : how often it lands in the top-50 ANOVA-F features over 200 random
                            80 % subsamples (stability selection)
  2. Model weight         : mean |standardised logistic-regression coefficient| on a top-50 panel
  3. Permutation importance (log-loss) on held-out folds (+ SHAP if the `shap` package exists)
The composite rank (mean of the three ranks) gives the Top-10 biomarker list.

CAUTION: the 50-feature panel is chosen using all samples, so importances here are for
INTERPRETATION only - they are not performance estimates (see train_model.py for that).
"""
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from config import CLEAN_MATRIX, FEATURE_ANNOTATION, FIG_DIR, RANDOM_STATE, RESULTS_DIR

warnings.filterwarnings("ignore")
PANEL = 50


def stability(Xv, y, n_iter=200, k=PANEL):
    counts = np.zeros(Xv.shape[1])
    sss = StratifiedShuffleSplit(n_splits=n_iter, train_size=0.8, random_state=RANDOM_STATE)
    for tr, _ in sss.split(Xv, y):
        F, _p = f_classif(Xv[tr], y[tr])
        F = np.nan_to_num(F)
        counts[np.argpartition(-F, k)[:k]] += 1
    return counts / n_iter


def main():
    d = joblib.load(CLEAN_MATRIX)
    X, meta = d["X"], d["meta"]
    y = meta.loc[X.index, "label"].values.astype(int)
    Xv = X.values.astype("float32")
    feats = np.array(X.columns)

    stab = stability(Xv, y)
    de = pd.read_csv(RESULTS_DIR / "differential_expression_all.csv").set_index("feature_id")
    F, _ = f_classif(Xv, y)
    order = np.lexsort((-np.nan_to_num(F), -stab))          # stability first, F-score breaks ties
    panel_idx = order[:PANEL]
    panel = feats[panel_idx]
    Xp = Xv[:, panel_idx]

    # model weight + permutation importance over repeated CV folds
    coefs, perms = [], []
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=RANDOM_STATE)
    for tr, te in cv.split(Xp, y):
        sc = StandardScaler().fit(Xp[tr])
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, solver="liblinear")
        lr.fit(sc.transform(Xp[tr]), y[tr])
        coefs.append(np.abs(lr.coef_[0]))
        pi = permutation_importance(lr, sc.transform(Xp[te]), y[te], scoring="neg_log_loss",
                                    n_repeats=20, random_state=RANDOM_STATE)
        perms.append(pi.importances_mean)
    coef_mean, perm_mean = np.mean(coefs, 0), np.mean(perms, 0)

    shap_mean = np.full(PANEL, np.nan)
    try:  # optional
        import shap
        sc = StandardScaler().fit(Xp)
        lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, solver="liblinear").fit(sc.transform(Xp), y)
        sv = shap.LinearExplainer(lr, sc.transform(Xp)).shap_values(sc.transform(Xp))
        shap_mean = np.abs(sv).mean(0)
    except Exception as exc:
        print("SHAP skipped:", type(exc).__name__)

    imp = pd.DataFrame({"feature_id": panel, "selection_stability": stab[panel_idx],
                        "abs_LR_coefficient": coef_mean, "permutation_importance": perm_mean,
                        "mean_abs_SHAP": shap_mean})
    imp = imp.join(de[["gene_symbol", "gene_title", "log2FC", "fdr_bh", "auc_cancer_gt_healthy"]], on="feature_id")
    imp["direction"] = np.where(imp.log2FC > 0, "Up in cancer", "Down in cancer")
    rk = pd.concat([imp.selection_stability.rank(ascending=False), imp.abs_LR_coefficient.rank(ascending=False),
                    imp.permutation_importance.rank(ascending=False)], axis=1)
    imp["composite_rank_score"] = rk.mean(axis=1)
    imp = imp.sort_values("composite_rank_score").reset_index(drop=True)
    imp.insert(0, "rank", imp.index + 1)
    imp.to_csv(RESULTS_DIR / "biomarker_importance.csv", index=False)
    top10 = imp.head(10)
    top10.to_csv(RESULTS_DIR / "top10_biomarkers.csv", index=False)
    top10[["rank", "feature_id", "gene_symbol", "gene_title", "direction", "log2FC", "fdr_bh"]].to_csv(
        RESULTS_DIR / "gene_function_table.csv", index=False)

    # figure
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    t = imp.head(15).iloc[::-1]
    lab = t.apply(lambda r: r.gene_symbol if isinstance(r.gene_symbol, str) and r.gene_symbol else r.feature_id, axis=1)
    ax[0].barh(lab, t.abs_LR_coefficient, color=np.where(t.direction == "Up in cancer", "#e76f51", "#457b9d"))
    ax[0].set_xlabel("mean |standardised LR coefficient|"); ax[0].set_title("Top-15 biomarkers (red = up in cancer)")
    ax[1].barh(lab, t.permutation_importance, color="#6a994e")
    ax[1].set_xlabel("permutation importance (Δ log-loss)"); ax[1].set_title("Permutation importance (held-out folds)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "biomarker_importance.png", dpi=150); plt.close(fig)

    # optional pathway enrichment (needs gene symbols + internet + gseapy)
    enr = "skipped"
    try:
        genes = [g for g in imp.gene_symbol.dropna().astype(str)
                 if g and g != "nan" and not g.endswith("_at") and not g.startswith(("LOC", "AC0"))]
        genes = list(dict.fromkeys(genes))
        if len(genes) < 5:
            enr = "skipped (fewer than 5 usable gene symbols)"
        else:
            import gseapy as gp
            r = gp.enrichr(gene_list=genes,
                           gene_sets=["KEGG_2021_Human", "GO_Biological_Process_2023"],
                           outdir=None)
            r.results.sort_values("Adjusted P-value").head(30).to_csv(
                RESULTS_DIR / "pathway_enrichment.csv", index=False)
            enr = f"done ({len(genes)} genes sent)"
    except Exception as exc:
        enr = f"FAILED: {type(exc).__name__}: {exc}"
    print("Enrichment:", enr)
    print(top10[["rank", "feature_id", "direction", "log2FC", "selection_stability","abs_LR_coefficient", "permutation_importance"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
