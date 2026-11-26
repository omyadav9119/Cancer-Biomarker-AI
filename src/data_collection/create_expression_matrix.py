import GEOparse
import pandas as pd
import os

print("Loading GEO dataset...")

gse = GEOparse.get_GEO(
    "GSE65194",
    destdir="data/raw"
)

print("GEO dataset loaded!")
print("Total samples:", len(gse.gsms))

expression_data = []

for i, (gsm_name, gsm) in enumerate(gse.gsms.items(), start=1):

    print(f"Processing sample {i}/{len(gse.gsms)}: {gsm_name}")

    table = gsm.table[["ID_REF", "VALUE"]].copy()
    table = table.rename(columns={"VALUE": gsm_name})
    table = table.set_index("ID_REF")

    expression_data.append(table)

print("Combining all samples...")

expression_matrix = pd.concat(expression_data, axis=1)

os.makedirs("data/processed", exist_ok=True)

expression_matrix.to_csv(
    "data/processed/expression_matrix.csv"
)

print("Expression matrix saved successfully!")
print("Matrix shape:", expression_matrix.shape)