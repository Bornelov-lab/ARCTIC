# Examples

Notebooks that follow three example genes from tokenization to predictions. Open them in the
`arctic` env with `jupyter lab examples/`.

| Notebook | Shows | Runs on |
|---|---|---|
| [01_reading_a_cds.ipynb](01_reading_a_cds.ipynb) | codon and splice-site (`SSS`) tokens, the vocabulary, where `SSS` goes, length limits | CPU |
| [02_embeddings.ipynb](02_embeddings.ipynb) | embeddings and how similar the genes are | GPU, or CPU (slower); downloads the model |
| [03_probing.ipynb](03_probing.ipynb) | how much mRNA stability the embeddings hold, on 12,914 human genes; what splice sites add | GPU, or CPU (slower); downloads the model |
| [04_finetuning.ipynb](04_finetuning.ipynb) | LoRA finetuning of ARCTIC-344M on one fold of human mRNA stability; finetuning vs probing; predictions with your own model | GPU; downloads the model |

## The genes

`genes.csv` holds the three genes:

| Gene | Species | Why it is here | CDS | Splice sites |
|---|---|---|---|---|
| GAPDH | human | a spliced gene: 8 coding exons | 1,008 nt | 7 |
| TDH3 | *S. cerevisiae* | the same enzyme in yeast, without splice-site markers | 999 nt | 0 |
| ADRB2 | human | a human gene without splice-site markers | 1,242 nt | 0 |

Columns: `gene`, `species`, `transcript` (Ensembl transcript or yeast systematic name), `cds`
(the plain CDS) and `cds_ss` (the CDS with `SSS` after the codon that holds each exon-exon
junction, as in pretraining). For TDH3 and ADRB2 the two are the same. The last three columns
are the measured values below.

The sequences and values come from the benchmark datasets:

| Gene | From (`data/finetuning/`) | mRNA stability (`y`) | Translation efficiency (`mean_te`) | Abundance (`logtpm`) |
|---|---|---|---|---|
| GAPDH | `saluki/human_sss_reprocessed.csv` | 2.28 | – | 10.06 (human) |
| TDH3 | `transcript_abundance/scerevisiae.csv` | – | – | 11.21 (yeast) |
| ADRB2 | `saluki/human_sss_reprocessed.csv` | −2.18 | −0.17 | – |

Notebook 04 predicts the stability of GAPDH and ADRB2 with a model finetuned on fold 9. GAPDH is in
its test fold, but ADRB2 was in its training data, so its prediction looks better than it would for
a new gene.
