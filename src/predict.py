"""Sample-level prediction helper (used by the dashboard and usable from the command line).

Input table: either samples x features or features x samples, with the same feature IDs
(GPL570 probe IDs, or gene symbols if the pipeline was run with annotation) and log2-scale,
GC-RMA-normalised values. Missing features are imputed with the training mean; the share of
matched features is reported because predictions on poorly matching input are unreliable.
"""
import json
import sys

import joblib
import numpy as np
import pandas as pd

from config import MODEL_DIR


def load_model(name):
    meta = json.load(open(MODEL_DIR / "model_meta.json"))
    model = joblib.load(MODEL_DIR / f"{name.lower().replace(' ', '_')}.joblib")
    return model, meta


def orient(df, features):
    """Return samples x features, guessing orientation from where the feature IDs sit."""
    feats = set(features)
    if len(feats & set(df.columns.astype(str))) >= len(feats & set(df.index.astype(str))):
        out = df.copy(); out.columns = out.columns.astype(str)
    else:
        out = df.T.copy(); out.columns = out.columns.astype(str)
    return out


def predict_table(df, model_name):
    model, meta = load_model(model_name)
    feats = meta["features"]
    S = orient(df, feats)
    S = S.apply(pd.to_numeric, errors="coerce")
    S = S.loc[:, ~S.columns.duplicated()]
    matched = [f for f in feats if f in S.columns]
    coverage = len(matched) / len(feats)
    A = S.reindex(columns=feats)
    means = pd.Series(meta["feature_means"], index=feats)
    A = A.fillna(means)
    clf = model
    score = clf.decision_function(A.values.astype("float32")) if hasattr(clf, "decision_function") \
        else clf.predict_proba(A.values.astype("float32"))[:, 1]
    pred = clf.predict(A.values.astype("float32"))
    out = pd.DataFrame({"sample": S.index, "prediction": np.where(pred == 1, "Cancer", "Healthy"),
                        "decision_score": score})
    return out, coverage


if __name__ == "__main__":
    path, model_name = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "SVM")
    res, cov = predict_table(pd.read_csv(path, index_col=0), model_name)
    print(f"feature coverage: {cov:.1%}")
    print(res.to_string(index=False))
