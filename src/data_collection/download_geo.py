import GEOparse
import os

download_folder = "data/raw"

os.makedirs(download_folder, exist_ok=True)

print("Downloading GSE65194 dataset...")


gse = GEOparse.get_GEO(
    geo="GSE65194",
    destdir=download_folder
)

print("Download completed!")

print("GEO accession:", gse.name)

print("Total samples:", len(gse.gsms))

print("Total platforms:", len(gse.gpls))
