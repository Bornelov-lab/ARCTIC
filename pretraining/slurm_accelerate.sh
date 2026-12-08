#!/bin/bash

#SBATCH --job-name=arctic-pretrain
#SBATCH --output=logs/%x_%j.out         # Standard output (%x=job-name, %j=job-id)
#SBATCH --error=logs/%x_%j.err          # Standard error
#SBATCH --time=1-00:00:00
#SBATCH --nodes=2                       # released models: 8 nodes x 4 GPUs
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32              # adjust to your nodes
#SBATCH --gres=gpu:4

# Multi-node pretraining with accelerate. From the repo root (logs/ must exist):
#   mkdir -p logs
#   sbatch pretraining/slurm_accelerate.sh pretraining/configs/ARCTIC-344M.yaml
# Set RESUBMIT=1 to queue a follow-up job that resumes after a time limit:
#   RESUBMIT=1 sbatch pretraining/slurm_accelerate.sh pretraining/configs/ARCTIC-344M.yaml

set -euo pipefail

CONFIG=${1:-pretraining/configs/ARCTIC-344M.yaml}

# Load environment (edit for your cluster)
# module load cuda/12.1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate arctic
export GPUS_PER_NODE=4

echo "Job ID: $SLURM_JOB_ID"
echo "Running on: $(hostname)"
echo "Start time: $(date)"
echo "Config: $CONFIG"

# Optional follow-up job: starts when this one ends; kept only after a time limit
if [[ "${RESUBMIT:-0}" == "1" ]]; then
    NEXT_JOB_ID=$(sbatch --parsable --export=ALL --dependency=afterany:${SLURM_JOB_ID} \
        pretraining/slurm_accelerate.sh "$CONFIG")
    echo "Queued follow-up job $NEXT_JOB_ID"
fi

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=$((29500 + $RANDOM%(1000)))
export WORLD_SIZE=$((SLURM_NNODES*GPUS_PER_NODE))

# \$SLURM_NODEID is escaped so each node gets its own rank
# albeit with that backend PyTorch assigns node ranks itself during rendezvous and mostly ignores --machine_rank
CMD="accelerate launch \
    --num_machines ${SLURM_NNODES} \
    --num_processes ${WORLD_SIZE} \
    --main_process_ip ${MASTER_ADDR} \
    --main_process_port ${MASTER_PORT} \
    --machine_rank \$SLURM_NODEID \
    --rdzv_backend c10d \
    --mixed_precision bf16 \
    --dynamo_backend no \
    pretraining/pretrain_mlm.py --config ${CONFIG}"
echo CMD: "$CMD"

set +e
srun bash -c "$CMD"
exit_code=$?
set -e

# Keep the follow-up only if training was killed by a signal (time limit, preemption)
if [[ -n "${NEXT_JOB_ID:-}" && $exit_code -le 128 ]]; then
    scancel "$NEXT_JOB_ID" || true
    echo "Training exited with code $exit_code; cancelled follow-up job $NEXT_JOB_ID"
fi

echo "End time: $(date)"
exit $exit_code
