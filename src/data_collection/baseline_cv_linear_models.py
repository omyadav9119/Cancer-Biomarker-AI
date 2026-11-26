
import os
import time
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# =====================================
# STEP 1: LOAD DATASET
# =====================================

print("\nSTEP 1: Loading dataset...", flush=True)

start = time.time()

data = pd.read_csv(
    "data/processed/labeled_expression_matrix.csv"
)

print("Dataset loaded:", data.shape, flush=True)
print("Loading time:", round(time.time()-start, 2), "seconds")

# =====================================
# STEP 2: PREPARE X AND Y
# =====================================

print("\nSTEP 2: Preparing features...", flush=True)

if "label" not in data.columns:
    raise ValueError("Column 'label' not found!")

y = data["label"].astype(int)

X = data.drop(
    columns=[
        c for c in [
            "sample_id", "label", "class", "subtype"
        ] if c in data.columns
    ]
)

X = X.select_dtypes(include=[np.number])

X = X.replace([np.inf, -np.inf], np.nan)

if X.isna().any().any():
    raise ValueError("Missing or infinite values found!")

if y.nunique() != 2:
    raise ValueError("Expected two classification classes!")

if y.value_counts().min() < 5:
    raise ValueError("Not enough samples for 5-fold CV!")

print("Samples:", len(X))
print("Genes/probes:", X.shape[1])
print("Cancer:", (y == 1).sum())
print("Healthy:", (y == 0).sum())

# =====================================
# STEP 3: CROSS VALIDATION
# =====================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# =====================================
# STEP 4: DEFINE MODELS
# =====================================

models = {
    "Linear SVM": LinearSVC(
        C=0.1,
        class_weight="balanced",
        max_iter=3000,
        dual="auto",
        random_state=42
    ),

    "Logistic Regression": LogisticRegression(
        C=0.1,
        class_weight="balanced",
        max_iter=1000,
        solver="liblinear"
    )
}

# =====================================
# STEP 5: OUTPUT DIRECTORIES
# =====================================

os.makedirs("results", exist_ok=True)

all_results = []

# =====================================
# STEP 6: TRAIN MODELS FOLD BY FOLD
# =====================================

for model_name, model in models.items():

    print("\n" + "="*45, flush=True)
    print("MODEL:", model_name, flush=True)
    print("="*45, flush=True)

    fold_number = 0

    for train_index, test_index in cv.split(X, y):

        fold_number += 1

        print(
            f"\nStarting Fold {fold_number}/5...",
            flush=True
        )

        start = time.time()

        X_train = X.iloc[train_index]
        X_test = X.iloc[test_index]

        y_train = y.iloc[train_index]
        y_test = y.iloc[test_index]

        # Feature selection happens only on training data
        pipeline = Pipeline([
            ("selection", SelectKBest(
                score_func=f_classif,
                k=min(100, X.shape[1])
            )),

            ("scaling", StandardScaler()),

            ("classifier", model)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        decision_scores = pipeline.decision_function(X_test)

        # Calculate confusion matrix
        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions)

        balanced_acc = balanced_accuracy_score(
            y_test, predictions
        )

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        sensitivity = recall_score(
            y_test, predictions, zero_division=0
        )

        specificity = tn / (tn + fp) if (tn + fp) else 0

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        auc = roc_auc_score(
            y_test, decision_scores
        )

        elapsed = round(time.time() - start, 2)

        row = {
            "Model": model_name,
            "Fold": fold_number,
            "Accuracy": accuracy,
            "Balanced_Accuracy": balanced_acc,
            "Precision": precision,
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "F1": f1,
            "ROC_AUC": auc,
            "Time_seconds": elapsed
        }

        all_results.append(row)

        # Save results after every fold
        pd.DataFrame(all_results).to_csv(
            "results/model_fold_results.csv",
            index=False
        )

        print(
            f"Fold {fold_number} completed in {elapsed}s",
            flush=True
        )

        print(
            f"Accuracy: {accuracy:.4f} | "
            f"Balanced Accuracy: {balanced_acc:.4f} | "
            f"ROC-AUC: {auc:.4f}",
            flush=True
        )

# =====================================
# STEP 7: FINAL MODEL COMPARISON
# =====================================

print("\nGenerating final comparison...", flush=True)

results_df = pd.DataFrame(all_results)

summary = results_df.groupby("Model").agg(
    {
        "Accuracy": ["mean", "std"],
        "Balanced_Accuracy": ["mean", "std"],
        "Precision": ["mean", "std"],
        "Sensitivity": ["mean", "std"],
        "Specificity": ["mean", "std"],
        "F1": ["mean", "std"],
        "ROC_AUC": ["mean", "std"]
    }
)

summary.to_csv(
    "results/model_comparison.csv"
)

print("\nALL MODELS COMPLETED!", flush=True)

print("\nFINAL RESULTS:")
print(summary)

print("\nFiles saved:")
print("results/model_fold_results.csv")
print("results/model_comparison.csv")
