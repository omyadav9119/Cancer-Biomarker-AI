
import pandas as pd
import os

# Define file paths
metadata_path = "data/processed/sample_metadata.csv"

# Check whether metadata file exists
if not os.path.exists(metadata_path):
    raise FileNotFoundError(
        f"Metadata file not found: {metadata_path}"
    )

# Step 1: Load metadata
metadata = pd.read_csv(metadata_path)

print("Metadata loaded successfully!")
print("Total samples:", len(metadata))
print("Total columns:", len(metadata.columns))

# Step 2: Select important columns
columns_to_check = [
    "sample_id",
    "title",
    "source_name_ch1",
    "characteristics_ch1",
    "description",
    "relation",
    "supplementary_file"
]

# Keep only columns that actually exist
columns_to_check = [
    col for col in columns_to_check
    if col in metadata.columns
]

# Step 3: Create sample review table
sample_review = metadata[columns_to_check].copy()

# Step 4: Display all sample titles
print("\nALL SAMPLE TITLES:\n")

for index, row in sample_review.iterrows():

    print(
        row.get("sample_id", "NA"),
        " | ",
        row.get("title", "NA"),
        " | ",
        row.get("source_name_ch1", "NA")
    )

# Step 5: Create output directory
os.makedirs("data/processed", exist_ok=True)

# Step 6: Save review file
output_path = "data/processed/sample_review.csv"

sample_review.to_csv(
    output_path,
    index=False
)

print("\nSample review saved successfully!")
print("Saved at:", output_path)
