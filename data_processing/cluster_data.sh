# Run from the repo root, after pull_data.sh
cd ncbi_dataset/data
cat GCF*/cds_from_genomic.fna > combined_cds.fna
mmseqs createdb combined_cds.fna cdsDB
mmseqs translatenucs cdsDB aaDB
mmseqs linclust aaDB orthDB tmp --min-seq-id 0.3 -c 0.7 --cov-mode 1
mmseqs createtsv cdsDB cdsDB orthDB orthologue_labels.tsv
cd ../..
python data_processing/extract_cluster_idx.py
