#!/bin/bash

#wget https://github.com/CenikLab/TE_classic_ML/raw/refs/heads/main/data/data_with_human_TE_cellline_all_NA_plain.csv
#wget https://github.com/CenikLab/TE_classic_ML/raw/refs/heads/main/data/data_with_mouse_TE_cellline_all_plain_NA.csv

# Extract columns transcript_id,utr5_size,cds_size(sic!),tx_sequence,mean_te,fold.
# Then subset tx_sequence to its CDS region.
# Please note that the cds_size is the UTR5+CDS size.
cat data_with_mouse_TE_cellline_all_plain_NA.csv | cut -f2,5,6,8,77,92 | awk -v OFS="," '{seq=substr($4,$2+1,$3); if (NR==1) {seq="cds"; $6="split"}; print $1,$2,$3,seq,$5,$6}' > ../te_mouse.csv
cat data_with_human_TE_cellline_all_NA_plain.csv | cut -f2,5,6,8,87,102 | awk -v OFS="," '{seq=substr($4,$2+1,$3); if (NR==1) {seq="cds"; $6="split"}; print $1,$2,$3,seq,$5,$6}' > ../te_human.csv

