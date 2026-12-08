import re
from typing import List

import pandas as pd
from Bio import SeqIO


def parse_location(loc_str: str):
    result = []

    # Check if this is a complement location
    if loc_str.startswith("complement("):
        # Extract the content inside complement(...) and parse with complemented flag
        inner_content = loc_str[11:-1]  # Remove 'complement(' and closing ')'
        return parse_location(inner_content)

    # Check if this is a join location
    elif loc_str.startswith("join("):
        # Extract the content inside join(...) and split by commas
        inner_content = loc_str[5:-1]  # Remove 'join(' and closing ')'

        # Handle nested structures by properly parsing commas
        parts = []
        current_part = ""
        paren_level = 0

        for char in inner_content:
            if char == "(" and paren_level >= 0:
                paren_level += 1
                current_part += char
            elif char == ")" and paren_level > 0:
                paren_level -= 1
                current_part += char
            elif char == "," and paren_level == 0:
                parts.append(current_part.strip())
                current_part = ""
            else:
                current_part += char

        if current_part.strip():
            parts.append(current_part.strip())

        for part in parts:
            result.extend(parse_location(part))

        return result

    else:
        match = re.search(r"(\d+)\.\.(\d+)", loc_str)
        if match:
            result.append((int(match.group(1)), int(match.group(2))))

        return result


def get_splice_sites(exons: List[str], is_complement: bool):
    if exons:
        if not is_complement:
            exons = sorted(exons, key=lambda x: x[0])  # order, for + strand
        else:
            exons = sorted(exons, key=lambda x: -x[1])  # order desc., for - strand

        # Calculate cumulative CDS positions
        splice_sites = []
        cds_pos = 0
        for i in range(len(exons) - 1):  # Ignore last exon
            exon_start, exon_end = exons[i]
            exon_length = exon_end - exon_start + 1
            cds_pos += exon_length
            splice_sites.append(cds_pos)

        return splice_sites
    return []


def parse_cds_locations(header):
    """
    Parse CDS locations from fasta header and calculate
    positions relative to the start of the CDS
    """
    # Find the location part in the header
    location_match = re.search(r"location=([^]]*)", header)
    if not location_match:
        return []

    location_str = location_match.group(1)

    is_complement = location_str.startswith("complement")

    exons = parse_location(location_str)

    return get_splice_sites(exons, is_complement)


def insert_splice_markers(seq: str, splice_sites: List[int], token: str = "SSS"):
    if len(splice_sites) == 0:
        return seq

    output = []
    splice_set = set(splice_sites)
    codon_start = 0

    while codon_start + 3 <= len(seq):
        codon = seq[codon_start : codon_start + 3]
        codon_range = range(codon_start + 1, codon_start + 4)  # 1-based CDS positions

        output.append(codon)

        # Insert SSS if any splice site falls in this codon
        if splice_set & set(codon_range):
            output.append(token)

        codon_start += 3

    return "".join(output)


def insert_splice_to_nuc(seq: str, splice_sites: List[int], token: str = "S"):
    # Sort splice sites in descending order to avoid index shifting issues
    sorted_sites = sorted(splice_sites, reverse=True)

    seq_list = list(seq)

    for site in sorted_sites:
        if 0 <= site <= len(seq_list):
            seq_list.insert(site, token)

    return "".join(seq_list)


def get_spliced_cds_from_sequence(
    species: str, fasta_dir: str, species_info: pd.DataFrame, CDS_series: pd.Series
):
    spliced_dict = {}
    gca = species_info.set_index("species").loc[species, "accession"]
    fasta_path = f"{fasta_dir}/{gca}/cds_from_genomic.fna"
    for record in SeqIO.parse(fasta_path, "fasta"):
        seq = str(record.seq)
        header = record.description

        if seq in CDS_series.values:
            splice_sites = parse_cds_locations(header)
            spliced_seq = insert_splice_markers(seq, splice_sites)
            spliced_dict[seq] = spliced_seq

    return spliced_dict
