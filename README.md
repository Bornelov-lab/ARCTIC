# ARCTIC

**Codon language models for eukaryotic coding sequences, with splice sites**

ARCTIC (Augmented RNA Codon Transformer for Inference and Control) is a family of codon language
models for eukaryotic coding sequences (CDS). The models read a CDS one codon at a time, with
optional `SSS` tokens that mark where exons were joined, and learn from it by predicting masked
codons. They were pretrained on about 34 million RefSeq CDSs from fungal, invertebrate, vertebrate,
plant and protist genomes, in four sizes from 344M to 940M parameters, on a ModernBERT encoder that
reads up to 2,046 codons.

This repository holds the code and data behind ARCTIC: building the pretraining data,
pretraining, and using the models, through embeddings, probing, and LoRA finetuning to predict
properties such as mRNA stability, translation efficiency and transcript abundance.

## Contents

1. [Installation](#installation)
   - [Get the code](#1-get-the-code)
   - [Set up the environment](#2-set-up-the-environment)
   - [Get the models](#3-get-the-models)
2. [Data](#data)
   - [Pretraining data](#pretraining-data)
   - [Downstream datasets](#downstream-datasets)
3. [Notebooks](#notebooks)
4. [What do you want to do?](#what-do-you-want-to-do)
5. [Lab notes](#lab-notes)
6. [Citation](#citation)
7. [License](#license)
8. [References](#references)

## Installation

You need Linux, an NVIDIA GPU and [conda or mamba](https://github.com/conda-forge/miniforge).
Embedding, prediction and probing also run on a CPU, slowly (see [Lab notes](#installation-problems)).

### 1. Get the code

```bash
git clone https://github.com/Bornelov-lab/ARCTIC.git
cd ARCTIC
```

### 2. Set up the environment

```bash
mamba env create -f environment.yml   # also installs this repository
mamba activate arctic
python check_env.py
```

`check_env.py` checks the packages, the GPU, both tokenizers, and a tiny ARCTIC model with
flash-attention and with PyTorch attention. It should end with:

```
Model
  [OK] forward+backward flash_attention_2 loss 4.2537
  [OK] forward+backward sdpa            loss 4.2537
  [OK] flash-attn vs SDPA               max |diff| 0.0020 (bf16)

All checks passed.
```

Something failed, or no GPU? See [Lab notes: installation](#installation-problems).

### 3. Get the models

Six pretrained models, in the [ARCTIC collection](https://huggingface.co/collections/Bornelov-lab/arctic-6b16d4980feb5fc6c6e09228)
on Hugging Face. All are ModernBERT encoders, pretrained by masked codon prediction on the same
CDSs, and read up to 2,046 codons.

| Model | Parameters | Layers | Hidden size | Feed-forward size | Attention heads | Download | Weights |
|---|---|---|---|---|---|---|---|
| ARCTIC-344M | 344M | 28 | 1,024 | 2,624 | 16 | 1.4 GB | [link](https://huggingface.co/Bornelov-lab/ARCTIC-344M) |
| ARCTIC-344M-noSS | 344M | 28 | 1,024 | 2,624 | 16 | 1.4 GB | [link](https://huggingface.co/Bornelov-lab/ARCTIC-344M-noSS) |
| ARCTIC-515M | 515M | 28 | 1,280 | 3,072 | 20 | 2.1 GB | [link](https://huggingface.co/Bornelov-lab/ARCTIC-515M) |
| ARCTIC-515M-noSS | 515M | 28 | 1,280 | 3,072 | 20 | 2.1 GB | [link](https://huggingface.co/Bornelov-lab/ARCTIC-515M-noSS) |
| ARCTIC-735M | 735M | 28 | 1,280 | 5,120 | 20 | 2.9 GB | [link](https://huggingface.co/Bornelov-lab/ARCTIC-735M) |
| ARCTIC-940M | 940M | 34 | 1,536 | 3,936 | 24 | 3.8 GB | [link](https://huggingface.co/Bornelov-lab/ARCTIC-940M) |

ARCTIC-344M is the model in the examples. The two noSS models were pretrained on the same CDSs without `SSS`, so
their vocabulary has no splice-site token. The hidden size is also the size of the embeddings.

The scripts and notebooks download a model the first time they use it. To download one
beforehand, e.g. for a cluster node without internet, and then use the folder instead of the ID:

```bash
hf download Bornelov-lab/ARCTIC-344M --local-dir ~/arctic_models/ARCTIC-344M
```

Every model loads the same way, by its Hugging Face ID or a local folder:

```python
from arctic.utils import load_model_and_tokenizer

model, tokenizer = load_model_and_tokenizer("Bornelov-lab/ARCTIC-344M", device="cuda")  # or "cpu"
```

## Data

### Pretraining data

To download the pretraining CDSs from NCBI RefSeq and prepare them, see
[`data_processing/`](data_processing/README.md).

### Downstream datasets

We benchmark ARCTIC on three tasks: [mRNA stability](data/finetuning/saluki/),
[translation efficiency](data/finetuning/translation_efficiency/) and
[transcript abundance](data/finetuning/transcript_abundance/), with the datasets in
[`data/finetuning/`](data/finetuning/). Notebooks [03](examples/03_probing.ipynb) 
and [04](examples/04_finetuning.ipynb) do this for
human mRNA stability; for the other datasets, see [`probing/`](probing/README.md) and
[`finetuning/`](finetuning/README.md).

## Notebooks

Each notebook in [`examples/`](examples/) follows the same three genes: human GAPDH (7 splice-site
markers), its yeast counterpart TDH3, and human ADRB2 (no splice-site markers). Open them with `jupyter lab examples/`.

| Notebook | Shows | Runs on |
|---|---|---|
| [01 · Reading a CDS](examples/01_reading_a_cds.ipynb) | codon and splice-site (`SSS`) tokens, the vocabulary, where `SSS` goes, length limits | CPU |
| [02 · Embeddings](examples/02_embeddings.ipynb) | embeddings and how similar the genes are | GPU, or CPU (slower); downloads the model |
| [03 · Probing](examples/03_probing.ipynb) | how much mRNA stability the embeddings hold, on 12,914 human genes; what splice sites add | GPU, or CPU (slower); downloads the model |
| [04 · Finetuning](examples/04_finetuning.ipynb) | LoRA finetuning of ARCTIC-344M on one fold of human mRNA stability; finetuning vs probing; predictions with your own model | GPU; downloads the model |

## What do you want to do?

| I want to… | Use | Runs on |
|---|---|---|
| turn my CDSs into vectors (embeddings) for my own analysis | [`inference/embed.py`](inference/README.md) | GPU, or CPU (slower) |
| see how well ARCTIC predicts my own label, quickly | [`probing/probe.py`](probing/README.md) | GPU, or CPU (slower) |
| train the best predictor for my own label | [`finetuning/finetune.py`](finetuning/README.md) | GPU |
| predict mRNA stability, translation efficiency or transcript abundance | [`finetuning/finetune.py`](finetuning/README.md) on our data, then [`inference/predict.py`](inference/README.md#predictions-predictpy) | GPU |
| pretrain a new ARCTIC model | [`pretraining/pretrain_mlm.py`](pretraining/README.md) | several GPUs |
| rebuild the pretraining data from RefSeq | [`data_processing/`](data_processing/README.md) | CPU, with internet access |

## Lab notes

Things we learned along the way, and answers to problems you might run into.

### Installation problems

| Problem | Fix |
|---|---|
| The model checks fail with an `InductorError` on a Blackwell GPU (e.g. RTX PRO 6000, RTX 50 series, B200) | In the activated env, run once: `ln -s $CONDA_PREFIX/bin/ptxas $CONDA_PREFIX/bin/ptxas-blackwell`. Triton looks for `ptxas` under this name for these GPUs; `check_env.py` prints the command when it applies. |
| `mamba env create` fails with `__cuda ... is missing on the system` | The machine has no GPU, e.g. a cluster login node. Create the env on a GPU node, or set the CUDA version that `nvidia-smi` shows on your GPU nodes: `CONDA_OVERRIDE_CUDA=12.4 mamba env create -f environment.yml` |
| No NVIDIA GPU at all | Delete the `flash-attn` and `cuda-nvcc` lines from `environment.yml` to get the CPU build of PyTorch. Embedding, prediction and probing then run on the CPU; finetuning and pretraining need a GPU. |
| `check_env.py` says flash-attention is not available | The scripts still work: they fall back to PyTorch attention, with the same results within bf16 rounding. Finetuning is several times slower, though. The models were trained with flash-attention 2. |

## Citation

A paper is in preparation. Until then, if you use ARCTIC, please cite this repository:

```bibtex
@software{arctic,
  author = {Dash, Tirtharaj and Clark, Toby and Gautam and Bornel{\"o}v, Susanne},
  title  = {{ARCTIC}: A codon language model to study codon usage in eukaryotes},
  year   = {2026},
  url    = {https://github.com/Bornelov-lab/ARCTIC},
}
```

## License

Apache-2.0 (see [`LICENSE`](LICENSE)). The ModernBERT code in `arctic/` is adapted from Hugging Face
transformers, also under Apache-2.0. The datasets in `data/` keep the licenses of their sources,
given in the README of each folder in `data/finetuning/`.

## References

ARCTIC builds on:

- [ModernBERT](https://arxiv.org/abs/2412.13663) (Warner et al., 2024), through its implementation
  in [Hugging Face transformers](https://doi.org/10.18653/v1/2020.emnlp-demos.6) (Wolf et al., 2020)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691) (Dao, 2023)
- [LoRA](https://arxiv.org/abs/2106.09685) (Hu et al., 2021), through
  [PEFT](https://github.com/huggingface/peft)
- the StableAdamW optimizer from [optimi](https://github.com/warner-benjamin/optimi)
- [NCBI RefSeq](https://doi.org/10.1093/nar/gkv1189) (O'Leary et al., 2016) and
  [NCBI Datasets](https://doi.org/10.1038/s41597-024-03571-y) (O'Leary et al., 2024), for the
  pretraining CDSs
- [MMseqs2 Linclust](https://doi.org/10.1038/s41467-018-04964-5) (Steinegger and Söding, 2018),
  for the orthologue groups that split the pretraining data
