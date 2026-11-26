"""Week 1 (cont.) - build the patient-level labeled matrix from expression_matrix.csv + sample_metadata.csv.

* drops the 14 breast-cancer cell lines
* label: Healthy = 0, tumour (Her2 / Luminal A / Luminal B / TNBC) = 1
* technical duplicate arrays (titles like 'TUM001_repA', 'TUM001_repB') are AVERAGED into one patient,
  so the same patient can never appear in both training and test folds.
Output: data/processed/labeled_expression_matrix.csv, sample_labels.csv, replicate_mapping.csv
"""
import re

import pandas as pd

from config import DATA_DIR


def main():
    meta = pd.read_csv(DATA_DIR / "sample_metadata.csv")
    meta["group"] = meta.characteristics_ch1.str.extract(r"sample_group:\s*([^|]+)")[0].str.strip()
    meta = meta[meta.group != "CellLine"].copy()
    meta["model_id"] = meta.title.str.split(",").str[-1].str.strip().str.replace(r"_rep[A-Z]$", "", regex=True)
    expr = pd.read_csv(DATA_DIR / "expression_matrix.csv", index_col=0)   # probes x arrays

    rows, labels, mapping = [], [], []
    for mid, g in meta.groupby("model_id", sort=False):
        grp = g.group.iloc[0]
        rows.append(expr[g.sample_id].mean(axis=1).rename(mid))
        lab = 0 if grp == "Healthy" else 1
        labels.append({"sample_id": mid, "label": lab, "class": "Healthy" if lab == 0 else "Cancer",
                       "subtype": grp, "n_arrays_averaged": len(g), "source_sample_ids": ";".join(g.sample_id)})
        mapping += [{"model_sample_id": mid, "source_sample_id": s, "sample_group": grp, "label": lab,
                     "n_arrays_in_group": len(g), "aggregation": "mean" if len(g) > 1 else "single"} for s in g.sample_id]
    labels = pd.DataFrame(labels)
    X = pd.concat(rows, axis=1).T
    out = pd.concat([labels[["sample_id", "label", "class", "subtype"]].set_index("sample_id"), X], axis=1).reset_index(names="sample_id")
    out.to_csv(DATA_DIR / "labeled_expression_matrix.csv", index=False)
    labels.to_csv(DATA_DIR / "sample_labels.csv", index=False)
    pd.DataFrame(mapping).to_csv(DATA_DIR / "replicate_mapping.csv", index=False)
    print(out.shape, labels["class"].value_counts().to_dict())


if __name__ == "__main__":
    main()
