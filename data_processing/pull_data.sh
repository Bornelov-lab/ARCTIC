# Run from the repo root: writes ./ncbi_dataset/
datasets download genome taxon "eukaryota" --include cds --dehydrated --filename eukaryote_cds.zip
unzip eukaryote_cds.zip 
datasets rehydrate --directory .
