#!/bin/bash
#=============================================================================
# Re-run the three rlax cells with the fp32 ssn_gamma/eta patch applied.
#
# This overwrites:
#   results/json/rlax.json
#   results/json/rlax_o-soft.json
#   results/json/rlax_o-srip.json
#
# All three use seed=42 (matching the rest of the sweep), so their resulting
# JSONs drop into the existing 15-cell plot pipeline without any changes.
#
# Concurrency cap of 2 honored (per the README's GPU policy).
#
# Submit:
#   cd <repo_root>
#   sbatch qwen_ska_reg/scripts/sweep_rlax_fp32.sbatch
#=============================================================================

#SBATCH --job-name=ska_rlax_fp32
#SBATCH --array=0-2
#SBATCH --account=marlowe-m000151
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --chdir=/projects/m000151/arjo/qwen-ska-reg
#SBATCH --output=qwen_ska_reg/results/logs/%x_%A_%a.out
#SBATCH --error=qwen_ska_reg/results/logs/%x_%A_%a.err

set -eo pipefail

REPO_DIR=/projects/m000151/arjo/qwen-ska-reg

export HF_HOME=$REPO_DIR/.runtime/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1

source $REPO_DIR/.venv/bin/activate
module load cuda12.9/toolkit

mkdir -p $REPO_DIR/qwen_ska_reg/results/logs
cd $REPO_DIR

echo "[setup] cwd=$(pwd)  python=$(which python)  HF_HOME=$HF_HOME"

# --- Three rlax cells (same names as in the main sweep so the JSONs
# overwrite cleanly and plot side-by-side with the other 12 cells) -----
CELLS=(
  "rlax:rlax:off:0:off:0"
  "rlax_o-soft:rlax:off:0:soft:0.01"
  "rlax_o-srip:rlax:off:0:srip:1.0"
)

CELL=${CELLS[$SLURM_ARRAY_TASK_ID]}
IFS=':' read -r RUN_NAME NORM_MODE SPEC_REG SPEC_LAMBDA ORTHO_REG ORTHO_LAMBDA <<< "$CELL"

echo "[task $SLURM_ARRAY_TASK_ID] cell = $RUN_NAME"
echo "    norm_mode = $NORM_MODE"
echo "    spec_reg  = $SPEC_REG (λ=$SPEC_LAMBDA)"
echo "    ortho_reg = $ORTHO_REG (λ=$ORTHO_LAMBDA)"
echo "    node      = $(hostname)"
echo "    start     = $(date -Iseconds)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv || true

python -m qwen_ska_reg.run_experiment \
    --run_name      "$RUN_NAME" \
    --seed          42 \
    --mm_weight     0 \
    --code_weight   0 \
    --max_steps     2000 \
    --norm_mode     "$NORM_MODE" \
    --spec_reg      "$SPEC_REG" \
    --spec_lambda   "$SPEC_LAMBDA" \
    --ortho_reg     "$ORTHO_REG" \
    --ortho_lambda  "$ORTHO_LAMBDA" || true

echo "[task $SLURM_ARRAY_TASK_ID] end = $(date -Iseconds)"
