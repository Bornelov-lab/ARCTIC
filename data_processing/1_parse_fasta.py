# Parsing fastas in a folder containing ID/cds_from_genomic.fna
# which is the RefSeq format returned by NCBI datasets CDS queries.

import argparse
import re
import os
import shutil
from pathlib import Path
from multiprocessing import Pool, cpu_count
from Bio import SeqIO
import pandas as pd
from datasets import (
    Dataset,
    load_from_disk,
    concatenate_datasets,
    Features,
    Value,
)
from tqdm import tqdm
from arctic.splice_parsing import (
    parse_cds_locations,
    insert_splice_markers,
)
from typing import List, Union, Dict


DATA_PATH = Path("./data/eukaryotes")  # species_info.csv, orthologue_labels.csv
BASE_PATH = DATA_PATH / "spliced"
FASTA_BASE = Path("./ncbi_dataset/data")
SPLICE = True
OUT_DIR = BASE_PATH / "species_datasets"
MERGED_OUT_PATH = BASE_PATH / "eukaryote_cds_sss.dataset"
START_CODONS = ["ATG"]
STOP_CODONS = ["TAG", "TAA", "TGA"]

features = Features(
    {
        "id": Value("string"),
        "gene": Value("string"),
        "orth_id": Value("int64"),
        "sequence": Value("string"),
        "species": Value("string"),
        "length": Value("int32"),
    }
)


def parse_fasta_original(
    dir_path: Union[Path, str],
    species: str,
    orth_dict: Dict[str, int],
    start_codons: List[str],
    stop_codons: List[str],
    splice: bool = False,
):
    fasta_path = Path(dir_path) / "cds_from_genomic.fna"
    gene_xrefs = set()
    for record in SeqIO.parse(str(fasta_path), "fasta"):
        seq = str(record.seq) if record.seq else ""
        if not passes_filters(
            seq, START_CODONS, STOP_CODONS
        ):  # stop codon, N and multiple of 3 logic here.
            continue

        header = record.description

        gene_match = re.search(r"\[gene=([^\]]+)\]", header)
        gene = gene_match.group(1) if gene_match else None

        match = re.search(r"\[db_xref=[^\]]*GeneID:(\d+)", header)
        gene_xref = match.group(1) if match else None

        if gene_xref and gene_xref in gene_xrefs:
            continue

        gene_xrefs.add(gene_xref)

        gene_id = record.id.replace("lcl|", "")
        orth_id = orth_dict.get(gene_id)

        if splice:
            splice_sites = parse_cds_locations(header)
            seq = insert_splice_markers(seq, splice_sites)

        yield {
            "id": gene_id if gene_id else "",
            "gene": gene if gene else "",
            "orth_id": orth_id if orth_id else "",
            "sequence": seq,
            "species": species,
        }


def passes_filters(
    seq: str,
    start_codons: List[str] = START_CODONS,
    stop_codons: List[str] = STOP_CODONS,
):
    return (
        "N" not in seq
        and len(seq) % 3 == 0
        and any(seq.startswith(codon) for codon in start_codons)
        and any(seq.endswith(codon) for codon in stop_codons)
    )


def get_max_lengths(fasta_path: Path, start_codons: List[str], stop_codons: List[str]):
    max_lengths = {}
    for record in SeqIO.parse(fasta_path, "fasta"):
        seq = str(record.seq)
        if not passes_filters(seq, start_codons, stop_codons):
            continue

        xref_match = re.search(r"\[db_xref=[^\]]*GeneID:(\d+)", record.description)
        length = len(seq)

        if xref_match:
            gene_xref = xref_match.group(1)
            if gene_xref not in max_lengths or length > max_lengths[gene_xref]:
                max_lengths[gene_xref] = length
    return max_lengths


def yield_longest_transcripts(
    fasta_path: Path,
    species: str,
    orth_dict: Dict[str, int],
    max_lengths: Dict[str, int],
    start_codons: List[str],
    stop_codons: List[str],
    splice: bool = False,
):
    """
    Return only the longest transcripts for each gene in a species from a fasta file.
    """
    for record in SeqIO.parse(fasta_path, "fasta"):
        seq = str(record.seq)
        if not passes_filters(seq, start_codons, stop_codons):
            continue

        header = record.description
        gene_match = re.search(r"\[gene=([^\]]+)\]", header)
        xref_match = re.search(r"\[db_xref=[^\]]*GeneID:(\d+)", header)

        if xref_match:
            gene_xref = xref_match.group(1)
            length = len(seq)
            if max_lengths.get(gene_xref) == length:
                gene_id = record.id.replace("lcl|", "")

                if splice:
                    splice_sites = parse_cds_locations(header)
                    seq = insert_splice_markers(seq, splice_sites)

                yield {
                    "id": gene_id,
                    "gene": gene_match.group(1) if gene_match else "",
                    "orth_id": orth_dict.get(gene_id, ""),
                    "sequence": seq,
                    "species": species,
                    "length": length,
                }


def parse_fasta(
    dir_path: Union[Path, str],
    species: str,
    orth_dict: Dict[str, int],
    start_codons,
    stop_codons,
    splice,
):
    fasta_path = Path(dir_path) / "cds_from_genomic.fna"
    max_lengths = get_max_lengths(fasta_path, start_codons, stop_codons)
    return yield_longest_transcripts(
        fasta_path, species, orth_dict, max_lengths, start_codons, stop_codons, splice
    )


def worker_parse_and_save(args):
    dir_path, species, orth_dict, out_dir, start_codons, stop_codons, splice = args
    out_path = Path(out_dir) / f"{species.replace(' ', '_')}.dataset"

    if Path(out_path).exists():
        print(f"Species {species} already exists")
        return

    def generator():
        yield from parse_fasta(
            dir_path, species, orth_dict, start_codons, stop_codons, splice=splice
        )

    try:
        dataset = Dataset.from_generator(generator, features=features)
    except (ValueError, TypeError, IndexError, KeyError, Exception) as e:
        print(f"Caught error {e}.")
        print(f"No Xrefs found for species {species}, parsing without deduplication")

        def generator():
            yield from parse_fasta_original(
                dir_path, species, orth_dict, start_codons, stop_codons, splice=splice
            )

        dataset = Dataset.from_generator(generator, features=features)

    os.makedirs(out_dir, exist_ok=True)
    dataset.save_to_disk(str(out_path))


def parse_all_species(
    species_info: Dict[str, str], orth_dict: Dict[str, int], out_dir: Union[Path, str]
):
    args_list = [
        (
            FASTA_BASE / path,
            species,
            orth_dict,
            out_dir,
            START_CODONS,
            STOP_CODONS,
            SPLICE,
        )
        for path, species in species_info.items()
    ]

    with Pool(processes=min(cpu_count(), 16)) as pool:
        for _ in tqdm(
            pool.imap(worker_parse_and_save, args_list), total=len(args_list)
        ):
            pass


def merge_and_cleanup_datasets(
    out_dir: Union[Path, str], merged_path: Union[Path, str]
):
    print("\n Merging all individual datasets...")
    datasets = [load_from_disk(str(p)) for p in sorted(Path(out_dir).glob("*.dataset"))]
    all_columns = set()
    for ds in datasets:
        all_columns.update(ds.column_names)

    def align_columns(ds, all_columns):
        missing_cols = all_columns - set(ds.column_names)
        for col in missing_cols:
            ds = ds.add_column(col, [None] * len(ds))
        ds = ds.cast(features)
        return ds

    aligned_datasets = [align_columns(ds, all_columns) for ds in datasets]
    merged = concatenate_datasets(aligned_datasets)
    print(f" Saving merged dataset to {merged_path}")
    merged.save_to_disk(str(merged_path))

    print("Cleaning up individual datasets...")
    for p in Path(out_dir).glob("*.dataset"):
        shutil.rmtree(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-sss", action="store_true",
                        help="plain CDS without SSS, written to data/eukaryotes/no_splice")
    args = parser.parse_args()
    if args.no_sss:
        SPLICE = False
        BASE_PATH = DATA_PATH / "no_splice"
        OUT_DIR = BASE_PATH / "species_datasets"
        MERGED_OUT_PATH = BASE_PATH / "eukaryote_cds.dataset"

    print("Loading species + orthologue info...")
    species_info = pd.read_csv(DATA_PATH / "species_info.csv").set_index("accession")[
        "species"
    ].to_dict()  # skiprows = range(1,n)
    orth_dict = pd.read_csv(
        DATA_PATH / "orthologue_labels.csv", index_col=0, dtype={0: str}
    )["orth_id"].to_dict()

    print(f"Parsing {len(species_info)} species...")
    parse_all_species(species_info, orth_dict, OUT_DIR)

    merge_and_cleanup_datasets(OUT_DIR, MERGED_OUT_PATH)
    print("Processing complete")
