"""Run the whole pipeline end-to-end (after data/processed/labeled_expression_matrix.csv exists).
    python src/run_pipeline.py
"""
import time

import biomarkers
import evaluate_model
import export_dashboard_data
import feature_selection
import preprocess
import train_model

STEPS = [("Preprocessing & QC", preprocess.main), ("Differential expression", feature_selection.main),
         ("Model training (nested CV)", train_model.main), ("Evaluation figures", evaluate_model.main),
         ("Biomarker discovery", biomarkers.main), ("Dashboard data export", export_dashboard_data.main)]

if __name__ == "__main__":
    for name, fn in STEPS:
        t = time.time(); print(f"\n=== {name} ===", flush=True); fn()
        print(f"--- {name}: {time.time()-t:.0f}s", flush=True)
    print("\nDone. Launch the dashboard with:  streamlit run dashboard/app.py")
