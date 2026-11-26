"""Export a compact expression subset (~8k features) so the dashboard stays light and the
large raw matrices never need to be committed to GitHub."""
import joblib
import numpy as np
import pandas as pd

from config import CLEAN_MATRIX, DATA_DIR, RESULTS_DIR


def main():
    d = joblib.load(CLEAN_MATRIX)
    X, meta = d["X"], d["meta"]
    de = pd.read_csv(RESULTS_DIR / "differential_expression_all.csv")
    imp = pd.read_csv(RESULTS_DIR / "biomarker_importance.csv")
    keep = set(X.var().nlargest(4000).index) | set(de.head(4000).feature_id) | set(imp.feature_id)
    keep = [c for c in X.columns if c in keep]
    out = X[keep].round(3).astype("float32")
    out = pd.concat([meta.loc[X.index, ["class", "subtype"]], out], axis=1)
    out.index.name = "sample_id"
    out.to_csv(DATA_DIR / "dashboard_expression.csv")
    print("dashboard_expression.csv:", out.shape)


if __name__ == "__main__":
    main()
