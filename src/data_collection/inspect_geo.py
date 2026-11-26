import GEOparse


gse = GEOparse.get_GEO(
    geo="GSE65194",
    destdir="data/raw"
)

sample_ids = list(gse.gsms.keys())

print("First 5 sample IDs:")

for sample_id in sample_ids[:5]:

    sample = gse.gsms[sample_id]

    print("\nSample ID:", sample_id)

    # Display sample title
    print("Title:", sample.metadata.get("title"))

    # Display biological source
    print("Source:", sample.metadata.get("source_name_ch1"))

    # Display biological characteristics
    print("Characteristics:")

    for characteristic in sample.metadata.get(
        "characteristics_ch1", []
    ):
        print(characteristic)

    # Display expression measurements
    print("\nExpression data:")

    print(sample.table.head())
