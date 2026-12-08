# Transcript abundance (CaLM)

Transcript abundance (`logtpm`) in five eukaryotes (*A. thaliana*, *D. melanogaster*, human,
*P. pastoris* and *S. cerevisiae*), from the `data/transcript_abundance/` folder of the CaLM
repository (https://github.com/oxpig/CaLM):

> Outeiral C, Deane CM. Codon language embeddings provide strong signals for use in protein
> engineering. *Nature Machine Intelligence* 6, 170–179 (2024).
> https://doi.org/10.1038/s42256-024-00791-0

CaLM is under the BSD 3-Clause License. Its copyright notice and license are in
[`LICENSE`](LICENSE), and apply to the files in this folder.

## Changes

- We keep the five eukaryotes; CaLM also has *E. coli* and *H. volcanii*.
- `<species>.csv`: the CaLM file, with the sequence column renamed from `cds` to `sequence`.
- `<species>_sss.csv`: Added `SplicedCDS`, the same CDS with `SSS` where exons were joined.
