# Translation efficiency

Human and mouse translation efficiency (`mean_te`), from the TE_classic_ML repository
(https://github.com/CenikLab/TE_classic_ML):

> Liu Y, Rao S, Hoskins I, et al. Translation efficiency covariation identifies conserved
> coordination patterns across cell types. *Nature Biotechnology* 44, 797–809 (2026).
> https://doi.org/10.1038/s41587-025-02718-5

TE_classic_ML is under the GNU General Public License v3.0, and so are the files in this folder
(license in [`LICENSE`](LICENSE)). It applies to this folder only, not to the rest of the
repository.

## Changes

- `te_<sp>.csv`: [`process/download.sh`](process/download.sh) keeps six columns of the
  TE_classic_ML files, cuts the CDS out of the transcript sequence and renames `fold` to `split`.
- `te_<sp>_sss.csv`: the same rows, plus `SplicedCDS`, the CDS with `SSS` where exons were joined.
