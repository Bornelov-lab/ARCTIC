### Data processing
Files to prepare the NCBI eukaryotes dataset used to pretrain ARCTIC: RefSeq coding
sequences (CDS) from the genomes in `data/eukaryotes/species_info.csv`.

### Requirements
Please download `datasets` from
https://www.ncbi.nlm.nih.gov/datasets/docs/v2/command-line-tools/download-and-install/

You will also need `mmseqs2`, which can be installed through
```
mamba install -c conda-forge -c bioconda mmseqs2
```
and this repository's Python package (`pip install -e .` from the repo root).

### Instructions
To get the exact dataset, run from the repo root:
```bash
bash data_processing/pull_data.sh                  # 1. download CDS FASTAs -> ncbi_dataset/
bash data_processing/cluster_data.sh               # 2. orthologue groups -> data/eukaryotes/orthologue_labels.csv
python data_processing/1_parse_fasta.py            # 3. dataset with full sequences
python data_processing/2_prep_data.py              # 4. tokenized train and validation datasets
```
For the data without splice sites (ARCTIC-344M-noSS), add `--no-sss` to steps 3 and 4.

| | Step 3 output | Step 4 output (used by `pretraining/`) |
|---|---|---|
| default | `data/eukaryotes/spliced/eukaryote_cds_sss.dataset` | `data/eukaryotes/spliced/tokenized_{train,eval}.dataset` |
| `--no-sss` | `data/eukaryotes/no_splice/eukaryote_cds.dataset` | `data/eukaryotes/no_splice/tokenized_{train,eval}.dataset` |

`0_prep_species_info.py` gives an example of how to parse the assembly report json and
create the species_info file containing one genome per species. It writes
`data/eukaryotes/species_info_base.csv`; `species_info.csv` is that file plus a manually
added `clade` column. Use `species_info.csv` to get the same pretraining data as ours: RefSeq grows,
so a new download gives more species.

### What the steps do
- **Clustering** (`cluster_data.sh`): all CDSs are translated and clustered with
  `mmseqs linclust` (30% identity, 70% coverage); each cluster is one orthologue group (`orth_id`).
- **Parsing** (`1_parse_fasta.py`): keeps CDSs that start with ATG, end with a stop codon,
  have no N and a length divisible by 3; keeps the longest CDS per gene (NCBI GeneID).
  By default, an `SSS` token is inserted after the codon that contains each exon-exon
  junction, using the exon coordinates in the FASTA header (`arctic/splice_parsing.py`).
- **Preparation** (`2_prep_data.py`): removes exact duplicate sequences, splits into codons,
  tokenizes (truncated/padded to 2048 tokens), and splits 99:1 into train and validation,
  grouped by orthologue (no orthologue group in both) and stratified by species.
