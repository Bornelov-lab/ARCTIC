"""Pretrain an ARCTIC model (masked codon modelling). Run from the repo root.

  python pretraining/pretrain_mlm.py --config pretraining/configs/ARCTIC-344M.yaml --dry-run
  accelerate launch --num_processes 4 --mixed_precision bf16 \
      pretraining/pretrain_mlm.py --config pretraining/configs/ARCTIC-344M.yaml

Multi-node: pretraining/slurm_accelerate.sh. More examples: pretraining/README.md
"""

# Libraries
import argparse
import math
import os
import sys
import time
from datetime import datetime

import yaml
import torch
import transformers
import datasets
import accelerate
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda import device_count as cuda_device_count
from transformers import (
    PreTrainedTokenizerFast,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from accelerate import Accelerator
from optimi import StableAdamW
from arctic.modeling_modernbert import ModernBertForMaskedLM
from arctic.configuration_modernbert import ModernBertConfig
from datasets import load_from_disk


# Command line
parser = argparse.ArgumentParser(description="Pretrain an ARCTIC model.")
parser.add_argument("--config", required=True, help="e.g. pretraining/configs/ARCTIC-344M.yaml")
parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set training.warmup_steps=10")
parser.add_argument("--data-dir", help="folder with tokenized_{train,eval}.dataset")
parser.add_argument("--output-dir", help="run folder (default: outputs/<name>)")
parser.add_argument("--init-from", help="continue pretraining from these weights (path or HF ID)")
parser.add_argument("--max-steps", type=int, default=-1, help="stop early (smoke tests)")
parser.add_argument("--wandb", action="store_true", help="log to W&B (key from WANDB_API_KEY)")
parser.add_argument("--wandb-project", default="ARCTIC-pretrain")
parser.add_argument("--dry-run", action="store_true", help="build the model, print the setup, exit")
args = parser.parse_args()


def apply_override(cfg, item):
    """--set training.learning_rate=1e-4 -> cfg["training"]["learning_rate"] = 1e-4"""
    key, _, value = item.partition("=")
    *parents, leaf = key.split(".")
    node = cfg
    for p in parents:
        node = node[p]
    if leaf not in node:
        raise KeyError(f"Unknown config key: {key}")
    new = yaml.safe_load(value)
    if isinstance(node[leaf], float) and not isinstance(new, float):
        new = float(value)  # YAML reads "1e-4" as a string
    node[leaf] = new


# Config
with open(args.config) as fh:
    cfg = yaml.safe_load(fh)
for item in args.set:
    apply_override(cfg, item)
if args.data_dir:
    cfg["data_dir"] = args.data_dir

name = cfg["name"]
model_cfg = cfg["model"]
train_cfg = cfg["training"]
out_dir = args.output_dir or f"outputs/{name}"
res_dir = f"{out_dir}/checkpoints"
model_path = f"{out_dir}/model"

accelerator = Accelerator()


def count_parameters(model):
    total_params = 0
    lines = [f"{'Module':<60s} {'Parameters':>15s}", "-" * 77]
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        params = parameter.numel()
        lines.append(f"{name:<60s} {params:>15,d}")
        total_params += params
    lines.append("-" * 77)
    lines.append(f"Total Trainable Params: {total_params:,d}")
    accelerator.print("\n".join(lines))
    return total_params


world_size = accelerator.num_processes

num_gpus = cuda_device_count()
accelerator.print("Number of devices: ", num_gpus)
accelerator.print("World size: ", world_size)
accelerator.print("IMPORTANT: Please ensure that these numbers are the same and as expected!")
num_gpus = max(1, num_gpus)  # Avoid division by 0 if no GPUs detected

set_seed(train_cfg["seed"])

tokenizer = PreTrainedTokenizerFast.from_pretrained(cfg["tokenizer"])

config = ModernBertConfig(
    vocab_size=tokenizer.vocab_size,
    hidden_size=model_cfg["hidden_size"],
    num_hidden_layers=model_cfg["num_hidden_layers"],
    num_attention_heads=model_cfg["num_attention_heads"],
    intermediate_size=model_cfg["intermediate_size"],
    max_position_embeddings=model_cfg["max_position_embeddings"],
    type_vocab_size=1,
    pad_token_id=tokenizer.pad_token_id,
    bos_token_id=tokenizer.cls_token_id,
    eos_token_id=tokenizer.sep_token_id,
    cls_token_id=tokenizer.cls_token_id,
    sep_token_id=tokenizer.sep_token_id,
    attention_dropout=model_cfg["attention_dropout"],
    hierarchical_loss=None,
    hierarchical_alpha=0.3,
)

# Create a Model object (new, or from released weights)
if args.init_from:
    model = ModernBertForMaskedLM.from_pretrained(args.init_from)
    if model.config.vocab_size != tokenizer.vocab_size:
        sys.exit(f"{args.init_from} has vocab {model.config.vocab_size}, tokenizer has "
                 f"{tokenizer.vocab_size}: use the matching config (with/without SSS).")
    accelerator.print(f"Continuing from {args.init_from} (config 'model' section ignored).")
else:
    model = ModernBertForMaskedLM(config)

# Print model parameters
count_parameters(model)

# Effective batch = per-GPU batch x GPUs x grad accumulation
batch_size = train_cfg["per_device_batch_size"]
gradient_accumulation_steps = max(1, train_cfg["global_batch_size"] // (batch_size * world_size))
accelerator.print("Using grad accumulation:", gradient_accumulation_steps)
effective_batch = batch_size * world_size * gradient_accumulation_steps
if effective_batch != train_cfg["global_batch_size"]:
    accelerator.print(f"WARNING: effective batch {effective_batch} != {train_cfg['global_batch_size']}")

run_info = {
    "config_file": args.config,
    "config": cfg,
    "command": " ".join(sys.argv),
    "init_from": args.init_from,
    "started": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "world_size": world_size,
    "gradient_accumulation_steps": gradient_accumulation_steps,
    "effective_batch_size": effective_batch,
    "versions": {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "accelerate": str(accelerate.__version__),
        "datasets": str(datasets.__version__),
    },
}

if args.dry_run:
    accelerator.print("\nDry run:\n" + yaml.safe_dump(run_info, sort_keys=False))
    sys.exit(0)

tokenized_train = load_from_disk(f"{cfg['data_dir']}/tokenized_train.dataset")
tokenized_eval = load_from_disk(f"{cfg['data_dir']}/tokenized_eval.dataset")

tokenized_train = tokenized_train.select_columns(['input_ids', 'token_type_ids', 'attention_mask'])
tokenized_eval = tokenized_eval.select_columns(['input_ids', 'token_type_ids', 'attention_mask'])

if args.wandb and accelerator.is_main_process:
    import wandb
    wandb.init(project=args.wandb_project, name=name)


def wsd_schedule(warmup_steps, stable_steps, total_steps, min_lr_ratio=0.05):
    """
    Warmup-Stable-Decay LR schedule with 1 - sqrt decay.

    Args:
        warmup_steps: Number of steps for linear warmup.
        stable_steps: Number of steps to keep LR constant after warmup.
        total_steps: Total number of training steps.
        min_lr_ratio: Minimum learning rate as a fraction of peak LR.
    """
    decay_steps = total_steps - warmup_steps - stable_steps

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        elif current_step < warmup_steps + stable_steps:
            return 1.0
        else:
            decay_progress = float(current_step - warmup_steps - stable_steps) / float(max(1, decay_steps))
            decay = 1.0 - math.sqrt(decay_progress)
            return max(min_lr_ratio, decay)

    return lr_lambda


training_args = TrainingArguments(
    output_dir=res_dir,
    overwrite_output_dir=True,
    num_train_epochs=train_cfg["num_train_epochs"],
    max_steps=args.max_steps,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size,
    eval_strategy="steps",
    eval_steps=train_cfg["eval_steps"],
    save_strategy="steps",
    save_steps=train_cfg["save_steps"],
    save_total_limit=None,
    logging_steps=train_cfg["logging_steps"],
    learning_rate=float(train_cfg["learning_rate"]),
    weight_decay=float(train_cfg["weight_decay"]),
    gradient_accumulation_steps=gradient_accumulation_steps,
    load_best_model_at_end=True,
    bf16=True,
    seed=train_cfg["seed"],
    disable_tqdm=False,
    dataloader_num_workers=4,
    remove_unused_columns=False,
    run_name=name,
    report_to=["wandb"] if args.wandb else "none",
)

# Optimizer steps across all GPUs
steps_per_epoch = math.ceil(len(tokenized_train) / (batch_size * world_size)) // gradient_accumulation_steps
total_steps = train_cfg["num_train_epochs"] * steps_per_epoch
if args.max_steps > 0:
    total_steps = args.max_steps
warmup_steps = train_cfg["warmup_steps"]
stable_steps = int(total_steps * train_cfg["stable_fraction"])
run_info["schedule"] = {"total_steps": total_steps, "warmup_steps": warmup_steps, "stable_steps": stable_steps}

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer, mlm=True, mlm_probability=train_cfg["mlm_probability"]
)

# Early stopping callback
early_stopping = EarlyStoppingCallback(
    early_stopping_patience=train_cfg["early_stopping_patience"], early_stopping_threshold=0.0
)

# Define optimizer and lr schedule.
optimizer = StableAdamW(
    model.parameters(),
    lr=training_args.learning_rate,
    betas=tuple(train_cfg["adam_betas"]),
    eps=float(train_cfg["adam_eps"]),
    decouple_lr=True,  # Means you need to decrease weight decay to compensate.
    weight_decay=training_args.weight_decay,
)

lr_scheduler = LambdaLR(
    optimizer,
    lr_lambda=wsd_schedule(warmup_steps=warmup_steps, stable_steps=stable_steps, total_steps=total_steps,
                           min_lr_ratio=train_cfg["min_lr_ratio"])
)

# Initialize the Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    data_collator=data_collator,
    callbacks=[early_stopping],
    optimizers=(optimizer, lr_scheduler)
)
# Model returns a mean loss, so let the Trainer divide it by grad accumulation
trainer.model_accepts_loss_kwargs = False

# Save the run setup next to the checkpoints
if accelerator.is_main_process:
    os.makedirs(out_dir, exist_ok=True)
    with open(f"{out_dir}/run_config.yaml", "w") as fh:
        yaml.safe_dump(run_info, fh, sort_keys=False)

start_time = time.time()
formatted_time = datetime.fromtimestamp(start_time).strftime("%Y-%m-%d %H:%M:%S")
accelerator.print(f"\nARCTIC MLM training started ({formatted_time})")

# Resume from this run's last checkpoint, if any
last_checkpoint = None
if os.path.isdir(res_dir):
    last_checkpoint = get_last_checkpoint(res_dir)
    if last_checkpoint:
        accelerator.print(f"Resuming from checkpoint: {last_checkpoint}")
    else:
        accelerator.print("Checkpoint directory exists but no valid checkpoint found. Training from scratch.")
else:
    accelerator.print("No checkpoint directory found. Training from scratch.")

trainer.train(resume_from_checkpoint=last_checkpoint)
best_ckpt_path = trainer.state.best_model_checkpoint

end_time = time.time()
formatted_time = datetime.fromtimestamp(end_time).strftime("%Y-%m-%d %H:%M:%S")
accelerator.print(f"ARCTIC MLM training complete ({formatted_time}).\n")

# Save the best model and tokenizer (main process only)
trainer.save_model(model_path)
if accelerator.is_main_process:
    tokenizer.save_pretrained(model_path)
    run_info.update({
        "finished": formatted_time,
        "hours": round((end_time - start_time) / 3600.0, 4),
        "best_checkpoint": best_ckpt_path,
        "best_eval_loss": trainer.state.best_metric,
    })
    for path in (f"{out_dir}/run_config.yaml", f"{model_path}/run_config.yaml"):
        with open(path, "w") as fh:
            yaml.safe_dump(run_info, fh, sort_keys=False)

accelerator.print(f"Best checkpoint path: {best_ckpt_path}")
accelerator.print(f"Trained model saved in  : {model_path}.")
accelerator.print(f"Time taken to train (hr): {(end_time - start_time) / 3600.0:.4f} hr.")
