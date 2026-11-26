
import GEOparse
import pandas as pd
import os

print("Loading GEO dataset...")

gse = GEOparse.get_GEO(
    "GSE65194",
    destdir="data/raw"
)

print("Extracting sample metadata...")

metadata_list = []

for gsm_name, gsm in gse.gsms.items():

    sample_info = {"sample_id": gsm_name}

    for key, value in gsm.metadata.items():

        if isinstance(value, list):
            sample_info[key] = " | ".join(map(str, value))
        else:
            sample_info[key] = str(value)

    metadata_list.append(sample_info)

metadata_df = pd.DataFrame(metadata_list)

os.makedirs("data/processed", exist_ok=True)

metadata_df.to_csv(
    "data/processed/sample_metadata.csv",
    index=False
)

print("Metadata saved successfully!")
print("Metadata shape:", metadata_df.shape)

print(metadata_df.head())
