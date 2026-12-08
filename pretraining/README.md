# Pretraining

One script, `pretrain_mlm.py`, and one config per released model in `configs/`.
Run all commands from the repository root.

## Models

| Config | Hidden | Layers | Heads | FFN | Parameters | Tokenizer |
|---|---|---|---|---|---|---|
| `ARCTIC-344M.yaml` | 1024 | 28 | 16 | 2624 | 344.3M | codons + SSS (70) |
| `ARCTIC-344M-noSS.yaml` | 1024 | 28 | 16 | 2624 | 344.3M | codons (69) |
| `ARCTIC-515M.yaml` | 1280 | 28 | 20 | 3072 | 515.6M | codons + SSS (70) |
| `ARCTIC-735M.yaml` | 1280 | 28 | 20 | 5120 | 735.8M | codons + SSS (70) |
| `ARCTIC-940M.yaml` | 1536 | 34 | 24 | 3936 | 940.1M | codons + SSS (70) |

Shared settings: 30% masking, 20 epochs, effective batch 2048, StableAdamW (lr 5e-4,
weight decay 1e-4), 10k warmup steps, bf16, max 2048 codons. The released weights are the
checkpoint with the lowest eval loss.

## Data

The scripts in `data_processing/` write `data/eukaryotes/spliced/` (with SSS) and
`data/eukaryotes/no_splice/`, each holding `tokenized_{train,eval}.dataset`.
Use `--data-dir` if your data is elsewhere.

## Run

**Check a config** (no data or GPU needed): prints model size, batch and setup.
```bash
python pretraining/pretrain_mlm.py --config pretraining/configs/ARCTIC-344M.yaml --dry-run
```

**Smoke test** on one GPU:
```bash
python pretraining/make_demo_data.py
accelerate launch --num_processes 1 --mixed_precision bf16 pretraining/pretrain_mlm.py \
    --config pretraining/configs/ARCTIC-344M.yaml --data-dir data/demo/spliced \
    --output-dir outputs/demo --max-steps 20 \
    --set training.per_device_batch_size=4 --set training.global_batch_size=8 \
    --set training.warmup_steps=5 --set training.eval_steps=10 \
    --set training.save_steps=10 --set training.logging_steps=1
```

**One node, 4 GPUs:**
```bash
accelerate launch --num_processes 4 --mixed_precision bf16 \
    pretraining/pretrain_mlm.py --config pretraining/configs/ARCTIC-344M.yaml
```

**Several nodes (SLURM):** ARCTIC-735M and -940M used 8 nodes x 4 GPUs.
```bash
mkdir -p logs
sbatch --nodes=8 pretraining/slurm_accelerate.sh pretraining/configs/ARCTIC-344M.yaml
RESUBMIT=1 sbatch --nodes=8 pretraining/slurm_accelerate.sh ...   # auto-resume after a time limit
```

**Continue pretraining** from released weights on your own data:
```bash
accelerate launch --num_processes 4 --mixed_precision bf16 pretraining/pretrain_mlm.py \
    --config pretraining/configs/ARCTIC-344M.yaml --init-from Bornelov-lab/ARCTIC-344M \
    --data-dir path/to/your/tokenized/data --output-dir outputs/my-run
```

**Other options:** `--set KEY=VALUE` overrides any config value; `--wandb` logs to
Weights & Biases (key from `WANDB_API_KEY`).

## Outputs

```
outputs/<name>/
├── checkpoints/        every 5,000 steps; a rerun resumes from the last one
├── model/              best checkpoint + tokenizer (load with from_pretrained)
└── run_config.yaml     config, command, package versions, GPUs, schedule, best eval loss
```

## Lab notes

- **Learning rate.** All released models were trained with warmup followed by a constant
  learning rate.
- **Evaluation set.** The eval split (1% of sequences, grouped by orthologue) is also used to
  pick the best checkpoint.
