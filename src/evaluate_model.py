"""Week 4 (cont.) - evaluation figures: model comparison, ROC curves, confusion matrices."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from config import FIG_DIR, RESULTS_DIR

COL = {"Logistic Regression": "#457b9d", "SVM": "#e76f51", "Random Forest": "#2a9d8f"}


def main():
    sns.set_theme(style="whitegrid")
    comp = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    oof = pd.read_csv(RESULTS_DIR / "oof_predictions.csv")
    models = comp.Model.tolist()
    y = oof.true_label.values

    # comparison bars
    mets = ["Balanced_Accuracy", "Sensitivity", "Specificity", "F1", "ROC_AUC"]
    fig, ax = plt.subplots(figsize=(9, 4.5)); w = .8 / len(models)
    for i, m in enumerate(models):
        r = comp[comp.Model == m].iloc[0]
        ax.bar(np.arange(len(mets)) + i * w, [r[f"{k}_mean"] for k in mets], w,
               yerr=[r[f"{k}_std"] if not np.isnan(r[f"{k}_std"]) else 0 for k in mets],
               label=m, color=COL[m], capsize=3)
    ax.set_xticks(np.arange(len(mets)) + w); ax.set_xticklabels(mets); ax.set_ylim(.8, 1.02)
    ax.set_title("Nested CV performance (mean ± SD over 3 repeats)"); ax.legend(loc="lower left")
    fig.tight_layout(); fig.savefig(FIG_DIR / "model_comparison.png", dpi=150); plt.close(fig)

    # ROC (out-of-fold)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for m in models:
        s = oof[f"{m}__score"].values
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, label=f"{m} (AUC={roc_auc_score(y, s):.3f})", color=COL[m], lw=2)
    ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set_xlabel("1 - Specificity"); ax.set_ylabel("Sensitivity")
    ax.set_title("ROC - out-of-fold predictions (nested CV, repeat 1)"); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(FIG_DIR / "roc_curves.png", dpi=150); plt.close(fig)

    # confusion matrices
    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8))
    for ax, m in zip(np.atleast_1d(axes), models):
        cm = confusion_matrix(y, oof[f"{m}__pred"].values, labels=[0, 1])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Healthy", "Cancer"], yticklabels=["Healthy", "Cancer"])
        ax.set_title(m); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout(); fig.savefig(FIG_DIR / "confusion_matrices.png", dpi=150); plt.close(fig)

    # which samples were ever misclassified
    mis = oof[[any(oof.loc[i, f"{m}__pred"] != oof.loc[i, "true_label"] for m in models) for i in oof.index]]
    mis.to_csv(RESULTS_DIR / "misclassified_samples.csv", index=False)
    print("Figures written. Misclassified (by any model):", mis.sample_id.tolist())


if __name__ == "__main__":
    main()
