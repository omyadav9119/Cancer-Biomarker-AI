"""Week 4 - model training and leakage-safe evaluation.

Models      : Logistic Regression, SVM, Random Forest (all class-weighted)
Pipeline    : SelectKBest(ANOVA F) -> StandardScaler -> classifier
              (feature selection happens INSIDE every training fold)
Evaluation  : nested CV - outer RepeatedStratifiedKFold(5 folds x 3 repeats) for performance,
              inner StratifiedKFold(3) GridSearchCV for hyper-parameters (training data only)
Extras      : stratified 80/20 hold-out, label-permutation sanity check, final models refit on
              all samples (for the dashboard).
"""
import json
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import CLEAN_MATRIX, MODEL_DIR, RANDOM_STATE, RESULTS_DIR

warnings.filterwarnings("ignore")
N_JOBS = -1


def make_models():
    def pipe(clf):
        return Pipeline([("select", SelectKBest(f_classif)), ("scale", StandardScaler()), ("clf", clf)])
    return {
        "Logistic Regression": (
            pipe(LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear")),
            {"select__k": [50, 200], "clf__C": [0.01, 0.1, 1.0]}),
        "SVM": (
            pipe(SVC(class_weight="balanced", probability=False, random_state=RANDOM_STATE)),
            {"select__k": [50, 200], "clf__C": [0.1, 1, 10], "clf__kernel": ["linear", "rbf"]}),
        "Random Forest": (
            pipe(RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                        random_state=RANDOM_STATE, n_jobs=1)),
            {"select__k": [50, 200], "clf__max_depth": [None, 5]}),
    }


def score_of(est, X):
    return est.decision_function(X) if hasattr(est, "decision_function") else est.predict_proba(X)[:, 1]


def metrics(y, pred, score):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"Accuracy": accuracy_score(y, pred), "Balanced_Accuracy": balanced_accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Sensitivity": recall_score(y, pred, zero_division=0),
            "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
            "F1": f1_score(y, pred, zero_division=0),
            "ROC_AUC": roc_auc_score(y, score) if len(np.unique(y)) == 2 else np.nan,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp}


def grid(pipe, params, cv_splits=3):
    return GridSearchCV(pipe, params, scoring="balanced_accuracy",
                        cv=StratifiedKFold(cv_splits, shuffle=True, random_state=RANDOM_STATE),
                        n_jobs=N_JOBS, refit=True)


def main():
    d = joblib.load(CLEAN_MATRIX)
    X, meta = d["X"], d["meta"]
    y = meta.loc[X.index, "label"].values.astype(int)
    Xv = X.values.astype("float32")
    print(f"X={Xv.shape}  cancer={int((y==1).sum())}  healthy={int((y==0).sum())}", flush=True)
    models = make_models()

    # ------------------------------------------------ nested cross-validation
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
    fold_rows, oof = [], {m: [] for m in models}
    best_params_log = []
    for name, (pipe, params) in models.items():
        t0 = time.time()
        oof_scores = np.full((3, len(y)), np.nan)
        pooled_pred = np.full((3, len(y)), -1)
        for i, (tr, te) in enumerate(outer.split(Xv, y)):
            rep, fold = divmod(i, 5)
            gs = grid(clone(pipe), params).fit(Xv[tr], y[tr])
            s = score_of(gs.best_estimator_, Xv[te]); p = gs.best_estimator_.predict(Xv[te])
            oof_scores[rep, te] = s; pooled_pred[rep, te] = p
            fold_rows.append({"Model": name, "Repeat": rep + 1, "Fold": fold + 1, **metrics(y[te], p, s)})
            best_params_log.append({"Model": name, "Repeat": rep + 1, "Fold": fold + 1,
                                    **{k: str(v) for k, v in gs.best_params_.items()}})
        oof[name] = (oof_scores, pooled_pred)
        print(f"{name}: nested CV done in {time.time()-t0:.0f}s", flush=True)

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(RESULTS_DIR / "cv_fold_results.csv", index=False)
    pd.DataFrame(best_params_log).to_csv(RESULTS_DIR / "cv_selected_hyperparameters.csv", index=False)

    # pooled-per-repeat metrics (each repeat covers every sample exactly once -> stable sensitivity/specificity)
    rows = []
    for name, (sc, pr) in oof.items():
        for rep in range(3):
            rows.append({"Model": name, "Repeat": rep + 1, **metrics(y, pr[rep], sc[rep])})
    pooled = pd.DataFrame(rows)
    pooled.to_csv(RESULTS_DIR / "cv_pooled_results.csv", index=False)
    cols = ["Accuracy", "Balanced_Accuracy", "Precision", "Sensitivity", "Specificity", "F1", "ROC_AUC"]
    comp = pooled.groupby("Model")[cols].agg(["mean", "std"])
    comp.columns = [f"{a}_{b}" for a, b in comp.columns]
    comp = comp.reset_index().sort_values("Balanced_Accuracy_mean", ascending=False)
    comp.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    print(comp[["Model"] + [c for c in comp.columns if c.endswith("mean")]].round(4).to_string(index=False), flush=True)

    # out-of-fold predictions (repeat 1) for ROC / confusion matrices
    oofdf = pd.DataFrame({"sample_id": X.index, "true_label": y,
                          "class": meta.loc[X.index, "class"].values, "subtype": meta.loc[X.index, "subtype"].values})
    for name, (sc, pr) in oof.items():
        oofdf[f"{name}__score"] = sc[0]; oofdf[f"{name}__pred"] = pr[0]
    oofdf.to_csv(RESULTS_DIR / "oof_predictions.csv", index=False)

    # ------------------------------------------------ stratified hold-out (80/20)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    hold_rows, roc_rows = [], []
    for name, (pipe, params) in models.items():
        gs = grid(clone(pipe), params).fit(Xv[tr], y[tr])
        s = score_of(gs.best_estimator_, Xv[te]); p = gs.best_estimator_.predict(Xv[te])
        hold_rows.append({"Model": name, "n_test": len(te), "n_test_healthy": int((y[te] == 0).sum()),
                          "best_params": str(gs.best_params_), **metrics(y[te], p, s)})
        fpr, tpr, _ = roc_curve(y[te], s)
        roc_rows += [{"Model": name, "fpr": a, "tpr": b} for a, b in zip(fpr, tpr)]
    pd.DataFrame(hold_rows).to_csv(RESULTS_DIR / "holdout_results.csv", index=False)
    pd.DataFrame(roc_rows).to_csv(RESULTS_DIR / "holdout_roc.csv", index=False)
    print("Hold-out:\n", pd.DataFrame(hold_rows)[["Model", "Balanced_Accuracy", "ROC_AUC", "Sensitivity", "Specificity"]].round(3).to_string(index=False), flush=True)

    # ------------------------------------------------ label-permutation sanity check (leakage test)
    rng = np.random.RandomState(RANDOM_STATE)
    pipe_lr = models["Logistic Regression"][0].set_params(select__k=100, clf__C=0.1)
    null_auc = []
    for _ in range(30):
        yp = rng.permutation(y)
        sc = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(Xv, yp):
            m = clone(pipe_lr).fit(Xv[a], yp[a]); sc[b] = m.decision_function(Xv[b])
        null_auc.append(roc_auc_score(yp, sc))
    real_sc = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE).split(Xv, y):
        real_sc[b] = clone(pipe_lr).fit(Xv[a], y[a]).decision_function(Xv[b])
    perm = {"real_auc": float(roc_auc_score(y, real_sc)), "null_auc_mean": float(np.mean(null_auc)),
            "null_auc_max": float(np.max(null_auc)), "n_permutations": 30}
    json.dump(perm, open(RESULTS_DIR / "label_permutation_check.json", "w"), indent=2)
    print("Permutation check:", perm, flush=True)

    # ------------------------------------------------ final models on all data (for dashboard)
    best_name = comp.iloc[0]["Model"]
    meta_out = {"best_model": best_name, "features": list(X.columns),
                "feature_means": X.mean().astype(float).tolist(), "n_samples": int(len(y))}
    for name, (pipe, params) in models.items():
        gs = GridSearchCV(pipe, params, scoring="balanced_accuracy",
                          cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE), n_jobs=N_JOBS).fit(Xv, y)
        joblib.dump(gs.best_estimator_, MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib")
        meta_out.setdefault("final_params", {})[name] = {k: str(v) for k, v in gs.best_params_.items()}
    json.dump(meta_out, open(MODEL_DIR / "model_meta.json", "w"))
    print("Saved final models. Best model by nested-CV balanced accuracy:", best_name, flush=True)


if __name__ == "__main__":
    main()
