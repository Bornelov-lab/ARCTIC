# Included to show how genomes were de-duplicated.
# Do not need to run if you have species_info.csv already as this contains clade info added manually
# Run from the repo root, after pull_data.sh: writes data/eukaryotes/species_info_base.csv

import json
import pandas as pd

gcf_list = []
common_list = []
species_list = []
taxIds = []
cats = []
with open(
    "./ncbi_dataset/data/assembly_data_report.jsonl",
    "r",
) as f:
    for line in f:
        record = json.loads(line)
        accession = record.get("accession", "N/A")
        if accession.startswith("GCF"):
            gcf_list.append(accession)
            cats.append(record["assemblyInfo"].get("refseqCategory", "not reference"))
            common_list.append(record["organism"].get("commonName", None))
            species_list.append(record["organism"].get("organismName", None))
            taxIds.append(record["organism"]["taxId"])

data = pd.DataFrame(
    {
        "accession": gcf_list,
        "species": species_list,
        "common_name": common_list,
        "taxId": taxIds,
        "assembly_category": cats,
    }
)
best_rows = data.loc[data.groupby("taxId")["assembly_category"].idxmax()]
best_rows = best_rows[[len(i) == 1 for i in best_rows["species"].str.split(".")]]
best_rows.to_csv("./data/eukaryotes/species_info_base.csv")
