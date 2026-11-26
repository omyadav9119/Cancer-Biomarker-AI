"""Cancer-Biomarker-AI - Streamlit dashboard.   Run:  streamlit run dashboard/app.py

RESEARCH PROTOTYPE - not a clinically validated diagnostic tool.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RES, DATA, FIG = ROOT / "results", ROOT / "data" / "processed", ROOT / "results" / "figures"

st.set_page_config(page_title="Cancer-Biomarker-AI", page_icon="🧬", layout="wide")


# ------------------------------------------------------------------ cached loaders
@st.cache_data
def read(path):
    return pd.read_csv(path)


@st.cache_data
def load_expression():
    return pd.read_csv(DATA / "dashboard_expression.csv", index_col=0)


@st.cache_data
def load_json(path):
    return json.load(open(path))


def need(path):
    if not Path(path).exists():
        st.error(f"Missing `{Path(path).relative_to(ROOT)}`. Run `python src/run_pipeline.py` first.")
        st.stop()
    return path


def show_fig(name, caption=None):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, use_container_width=True)


def label_of(df):
    return df.gene_symbol.where(df.gene_symbol.notna() & (df.gene_symbol.astype(str) != ""), df.feature_id)


# ------------------------------------------------------------------ sidebar
st.sidebar.title("🧬 Cancer-Biomarker-AI")
page = st.sidebar.radio("Navigate", ["Project Overview", "Dataset Explorer", "Gene Expression Analysis",
                                     "Cancer Classification", "Important Biomarkers", "Model Performance"])
st.sidebar.warning("Research prototype - **not** a clinically validated diagnostic tool.")

# ================================================================== 1. OVERVIEW
if page == "Project Overview":
    st.title("Breast cancer classification & biomarker discovery")
    st.markdown("""
Machine-learning pipeline on **GSE65194** (Affymetrix GPL570, log2 GC-RMA) that separates **breast tumour
from healthy breast tissue** and asks *which genes drive that separation*.

**Pipeline:** GEO download → replicate averaging → QC / annotation → differential expression
(Mann-Whitney + Benjamini-Hochberg) → nested-CV Logistic Regression / SVM / Random Forest → stability &
permutation-importance biomarkers → this dashboard.
""")
    meta = read(need(DATA / "sample_labels.csv"))
    c = st.columns(4)
    c[0].metric("Patient-level samples", len(meta))
    c[1].metric("Cancer", int((meta.label == 1).sum()))
    c[2].metric("Healthy", int((meta.label == 0).sum()))
    comp = read(need(RES / "model_comparison.csv"))
    best = comp.iloc[0]
    c[3].metric("Best model (nested CV)", best.Model, f"bal. acc {best.Balanced_Accuracy_mean:.3f}")
    st.subheader("Key caveats")
    st.markdown("""
* Only **11 healthy samples** → class imbalance; fold-level specificity rests on 2 samples per fold, so use the pooled numbers.
* Tumour-vs-normal is an *easy* problem (large tissue-composition differences), so near-perfect scores are expected; a label-permutation test confirmed no leakage.
* Single cohort, no external validation inside this dashboard (see README for TCGA-BRCA protocol).
""")
    chk = RES / "label_permutation_check.json"
    if chk.exists():
        j = load_json(chk)
        st.info(f"Leakage check: real AUC = {j['real_auc']:.3f} vs shuffled-label AUC = {j['null_auc_mean']:.3f} "
                f"(max {j['null_auc_max']:.3f}, {j['n_permutations']} permutations).")

# ================================================================== 2. DATASET EXPLORER
elif page == "Dataset Explorer":
    st.title("Dataset explorer")
    meta = read(need(DATA / "sample_labels.csv"))
    pcs = read(need(RES / "pca_coordinates.csv"))
    c1, c2 = st.columns([1, 2])
    with c1:
        st.plotly_chart(px.bar(meta.subtype.value_counts().reset_index(), x="subtype", y="count",
                               color="subtype", title="Samples per subtype"), use_container_width=True)
        sel = st.multiselect("Filter subtype", sorted(meta.subtype.unique()), default=sorted(meta.subtype.unique()))
    with c2:
        axes = st.columns(2)
        px_, py_ = axes[0].selectbox("X axis", ["PC1", "PC2", "PC3", "PC4", "PC5"], 0), axes[1].selectbox("Y axis", ["PC1", "PC2", "PC3", "PC4", "PC5"], 1)
        p = pcs[pcs.subtype.isin(sel)]
        st.plotly_chart(px.scatter(p, x=px_, y=py_, color="subtype", symbol="class", hover_name="sample_id",
                                   title="PCA (top 5,000 most variable features)"), use_container_width=True)
    st.dataframe(meta[meta.subtype.isin(sel)], use_container_width=True, height=300)
    st.subheader("Data quality")
    qc = RES / "data_quality_report.md"
    if qc.exists():
        st.markdown(qc.read_text())
    a, b = st.columns(2)
    with a: show_fig("qc_sample_boxplot.png")
    with b: show_fig("qc_heatmap_top100.png")

# ================================================================== 3. GENE EXPRESSION
elif page == "Gene Expression Analysis":
    st.title("Gene expression analysis")
    expr = load_expression()
    de = read(need(RES / "differential_expression_all.csv"))
    de["label"] = label_of(de)
    tab1, tab2 = st.tabs(["Gene search", "Volcano plot"])
    with tab1:
        q = st.text_input("Search gene symbol, probe ID or description", "")
        hits = de[de.apply(lambda r: q.lower() in f"{r.label} {r.feature_id} {r.gene_title}".lower(), axis=1)] if q else de.head(25)
        hits = hits[hits.feature_id.isin(expr.columns)]
        st.caption(f"{len(hits)} match(es) available in the dashboard subset (top variable + top differential features).")
        if len(hits):
            show = hits.head(200)
            pick = st.selectbox("Feature", show.feature_id,
                                format_func=lambda f: f"{show.set_index('feature_id').loc[f, 'label']} ({f})")
            row = de.set_index("feature_id").loc[pick]
            m = st.columns(3)
            m[0].metric("log2FC (cancer-healthy)", f"{row.log2FC:.2f}")
            m[1].metric("FDR (BH)", f"{row.fdr_bh:.2e}")
            m[2].metric("AUC (cancer > healthy)", f"{row.auc_cancer_gt_healthy:.2f}")
            by = st.radio("Group by", ["class", "subtype"], horizontal=True)
            d = expr[[by, pick]].reset_index().rename(columns={pick: "expression"})
            st.plotly_chart(px.box(d, x=by, y="expression", color=by, points="all", hover_name="sample_id",
                                   title=f"{row.label} - log2 expression"), use_container_width=True)
            if isinstance(row.gene_title, str) and row.gene_title:
                st.caption(row.gene_title)
    with tab2:
        c = st.columns(2)
        fdr = c[0].slider("FDR threshold", 0.001, 0.2, 0.05, 0.001)
        lfc = c[1].slider("|log2FC| threshold", 0.0, 4.0, 1.0, 0.1)
        v = de.assign(nlp=-np.log10(de.p_value.clip(lower=1e-300)))
        v["status"] = "n.s."
        v.loc[(v.fdr_bh < fdr) & (v.log2FC >= lfc), "status"] = "Up in cancer"
        v.loc[(v.fdr_bh < fdr) & (v.log2FC <= -lfc), "status"] = "Down in cancer"
        plot = pd.concat([v[v.status != "n.s."], v[v.status == "n.s."].sample(min(8000, (v.status == "n.s.").sum()), random_state=0)])
        fig = px.scatter(plot, x="log2FC", y="nlp", color="status", hover_name="label",
                         color_discrete_map={"n.s.": "#bbbbbb", "Up in cancer": "#e76f51", "Down in cancer": "#457b9d"},
                         labels={"nlp": "-log10 p"}, render_mode="webgl")
        st.plotly_chart(fig, use_container_width=True)
        st.write(v.status.value_counts().to_frame("features"))
        st.download_button("Download significant features (CSV)",
                           v[v.status != "n.s."].drop(columns=["nlp"]).to_csv(index=False), "significant_features.csv")

# ================================================================== 4. CLASSIFICATION
elif page == "Cancer Classification":
    st.title("Sample-level classification")
    from predict import predict_table
    meta_path = ROOT / "models" / "model_meta.json"
    need(meta_path)
    info = load_json(meta_path)
    model_name = st.selectbox("Model", ["SVM", "Logistic Regression", "Random Forest"],
                              index=["SVM", "Logistic Regression", "Random Forest"].index(info["best_model"]))
    st.markdown("Upload a CSV of **log2 GC-RMA** expression (GPL570 feature IDs as column headers *or* as row index; "
                "samples in the other dimension). Final models were trained on all 141 samples.")
    ex = ROOT / "data" / "example_input.csv"
    if ex.exists():
        st.download_button("Download example input (4 *training* samples - demo only)", ex.read_bytes(), "example_input.csv")
    up = st.file_uploader("Expression CSV", type=["csv"])
    if up is not None:
        df = pd.read_csv(up, index_col=0)
        res, cov = predict_table(df, model_name)
        (st.success if cov > 0.9 else st.warning)(f"Feature coverage: {cov:.1%}. "
            + ("" if cov > 0.9 else "Many model features are missing and were mean-imputed - treat results as unreliable."))
        st.dataframe(res.style.format({"decision_score": "{:.3f}"}), use_container_width=True)
        fig = px.bar(res, x="sample", y="decision_score", color="prediction",
                     color_discrete_map={"Cancer": "#e76f51", "Healthy": "#2a9d8f"},
                     title="Decision score (>0 = cancer side of the boundary for LR/SVM; RF uses probability-like score)")
        st.plotly_chart(fig, use_container_width=True)
        st.download_button("Download predictions (CSV)", res.to_csv(index=False), "predictions.csv")
    st.caption("Healthy samples are rare in the training data (n=11) - confidence for 'Healthy' calls is lower than for 'Cancer'.")

# ================================================================== 5. BIOMARKERS
elif page == "Important Biomarkers":
    st.title("Important biomarkers")
    imp = read(need(RES / "biomarker_importance.csv"))
    imp["label"] = label_of(imp)
    n = st.slider("Show top N", 5, len(imp), 10)
    t = imp.head(n)
    st.dataframe(t[["rank", "feature_id", "gene_symbol", "gene_title", "direction", "log2FC", "fdr_bh",
                    "selection_stability", "abs_LR_coefficient", "permutation_importance"]], use_container_width=True)
    st.plotly_chart(px.bar(t.iloc[::-1], x="abs_LR_coefficient", y="label", color="direction", orientation="h",
                           color_discrete_map={"Up in cancer": "#e76f51", "Down in cancer": "#457b9d"},
                           title="Model weight of top biomarkers"), use_container_width=True)
    st.caption("Importances are for interpretation (panel chosen on all samples), not performance estimates. "
               "If features show as probe IDs, re-run preprocessing with GPL570 annotation to get gene symbols.")
    enr = RES / "pathway_enrichment.csv"
    if enr.exists():
        st.subheader("Pathway enrichment (Enrichr)")
        st.dataframe(read(enr))
    st.download_button("Download biomarker table (CSV)", imp.drop(columns=["label"]).to_csv(index=False), "biomarkers.csv")

# ================================================================== 6. PERFORMANCE
else:
    st.title("Model performance")
    comp = read(need(RES / "model_comparison.csv"))
    st.subheader("Nested cross-validation (5 folds × 3 repeats, tuning inside training folds)")
    st.dataframe(comp.round(4), use_container_width=True)
    metric = st.selectbox("Metric", ["Balanced_Accuracy", "Sensitivity", "Specificity", "F1", "ROC_AUC", "Accuracy"])
    fig = go.Figure(go.Bar(x=comp.Model, y=comp[f"{metric}_mean"], error_y=dict(type="data", array=comp[f"{metric}_std"].fillna(0))))
    fig.update_layout(yaxis_range=[0.8, 1.02], title=metric)
    st.plotly_chart(fig, use_container_width=True)
    c = st.columns(2)
    with c[0]: show_fig("roc_curves.png")
    with c[1]: show_fig("confusion_matrices.png")
    hold = RES / "holdout_results.csv"
    if hold.exists():
        st.subheader("Stratified 80/20 hold-out")
        st.dataframe(read(hold).drop(columns=["best_params"], errors="ignore").round(3), use_container_width=True)
        st.caption("Only ~2 healthy samples in the hold-out set - interpret with care.")
    mis = RES / "misclassified_samples.csv"
    if mis.exists():
        st.subheader("Samples misclassified by at least one model (out-of-fold)")
        st.dataframe(read(mis))
    top = RES / "top10_biomarkers.csv"
    top_txt = read(top)[["rank", "feature_id", "gene_symbol", "direction", "log2FC"]].round(3).to_string(index=False) if top.exists() else "n/a"
    report = ("# Cancer-Biomarker-AI - analysis report\n\nDataset: GSE65194 (GPL570). Models: LR / SVM / RF, nested CV.\n\n"
              "## Model comparison (mean/SD over 3 repeats)\n```\n" + comp.round(4).to_string(index=False) + "\n```\n\n"
              "## Top-10 biomarkers\n```\n" + top_txt + "\n```\n\nResearch prototype - not a clinically validated diagnostic tool.\n")
    try:
        st.download_button("Download analysis report (Markdown)", report, "analysis_report.md")
    except Exception:
        pass
