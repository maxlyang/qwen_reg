#!/bin/bash
#=============================================================================
# SLURM array sweep for the Qwen+SKA reg/norm grid.
#
# 15 cells = (5 spec-axis × 3 ortho-axis) crossing norm-mode and regularizer
# combinations. SLURM enforces at most 2 concurrent tasks via the `%2`
# suffix on the array spec, matching the 2-parallel cap noted in the
# top-level README's handoff section.
#
# Each task writes one JSON to qwen_ska_reg/results/json/<run_name>.json
# and one stdout/stderr pair to qwen_ska_reg/results/logs/.
#
# Submit:
#   cd <repo_root>
#   sbatch qwen_ska_reg/scripts/sweep_array.sbatch
#
# Monitor:
#   squeue --me
#   tail -f qwen_ska_reg/results/logs/ska_reg_sweep_<JOBID>_0.out
#=============================================================================

#SBATCH --job-name=ska_reg_sweep
#SBATCH --array=0-14%2
#SBATCH --account=marlowe-m000151
#SBATCH --partition=preempt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --chdir=/scratch/m000151/maxlyang/ska-distill-reg
#SBATCH --output=qwen_ska_reg/results/logs/%x_%A_%a.out
#SBATCH --error=qwen_ska_reg/results/logs/%x_%A_%a.err

# --- Environment -------------------------------------------------------------
# Drop -u: conda activate references unbound vars that would trigger nounset.
set -eo pipefail

# Edit these two paths if your cluster layout differs.
REPO_DIR=/scratch/m000151/maxlyang/ska-distill-reg
QWEN_SKA_ROOT=/scratch/m000151/maxlyang/qwen_ska     # for shared HF cache + venv

# Reuse the Qwen 3.5-9B + WikiText caches downloaded during the previous
# sweep. The repo's flexible_model.py uses os.environ.setdefault for HF_HOME,
# which defers to ours when we set it first.
export HF_HOME=$QWEN_SKA_ROOT/hf_cache
export HF_HUB_CACHE=$HF_HOME/hub
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TOKENIZERS_PARALLELISM=false

source $QWEN_SKA_ROOT/miniconda3/etc/profile.d/conda.sh
conda activate ska
module load cuda12.9/toolkit

mkdir -p $REPO_DIR/qwen_ska_reg/results/logs
mkdir -p $REPO_DIR/qwen_ska_reg/results/json
cd $REPO_DIR

echo "[setup] cwd=$(pwd)  python=$(which python)  conda env=$CONDA_DEFAULT_ENV  HF_HOME=$HF_HOME"

# --- 15-cell grid ------------------------------------------------------------
# Each entry: "run_name:norm_mode:spec_reg:spec_lambda:ortho_reg:ortho_lambda"
#
# Spec axis (5):  naive, std, rlax, dist1, sigmax
# Ortho axis (3): off, soft (λ=0.01), srip (λ=1.0)
#
# Note: the repo's build_regularizers turns the regularizer off when its
# lambda is 0 OR when its mode is "off" — so the off cells pass 0 below
# and the active cells pass the real lambda. The two are consistent.
CELLS=(
  "naive:none:off:0:off:0"
  "naive_o-soft:none:off:0:soft:0.01"
  "naive_o-srip:none:off:0:srip:1.0"

  "std:std:off:0:off:0"
  "std_o-soft:std:off:0:soft:0.01"
  "std_o-srip:std:off:0:srip:1.0"

  "rlax:rlax:off:0:off:0"
  "rlax_o-soft:rlax:off:0:soft:0.01"
  "rlax_o-srip:rlax:off:0:srip:1.0"

  "dist1:none:dist1:0.01:off:0"
  "dist1_o-soft:none:dist1:0.01:soft:0.01"
  "dist1_o-srip:none:dist1:0.01:srip:1.0"

  "sigmax:none:sigmax:0.01:off:0"
  "sigmax_o-soft:none:sigmax:0.01:soft:0.01"
  "sigmax_o-srip:none:sigmax:0.01:srip:1.0"
)

NCELLS=${#CELLS[@]}
if (( SLURM_ARRAY_TASK_ID >= NCELLS )); then
    echo "ERROR: SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID out of range 0..$((NCELLS-1))"
    exit 1
fi

CELL=${CELLS[$SLURM_ARRAY_TASK_ID]}
IFS=':' read -r RUN_NAME NORM_MODE SPEC_REG SPEC_LAMBDA ORTHO_REG ORTHO_LAMBDA <<< "$CELL"

echo "[task $SLURM_ARRAY_TASK_ID/$((NCELLS-1))] cell = $RUN_NAME"
echo "    norm_mode = $NORM_MODE"
echo "    spec_reg  = $SPEC_REG (λ=$SPEC_LAMBDA)"
echo "    ortho_reg = $ORTHO_REG (λ=$ORTHO_LAMBDA)"
echo "    node      = $(hostname)"
echo "    start     = $(date -Iseconds)"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv || true

# --- Run ---------------------------------------------------------------------
# README handoff guidance:
#   - random init (default; do NOT pass --init_mode warm)
#   - mm_weight=0 (text-only, faster, sufficient for regularizer comparison)
#   - max_steps=2000 (per README example; needed for divergence to be visible)
#   - seed=42 (handoff convention; controls data shuffle + weight init)
python -m qwen_ska_reg.run_experiment \
    --run_name      "$RUN_NAME" \
    --seed          42 \
    --mm_weight     0 \
    --max_steps     2000 \
    --norm_mode     "$NORM_MODE" \
    --spec_reg      "$SPEC_REG" \
    --spec_lambda   "$SPEC_LAMBDA" \
    --ortho_reg     "$ORTHO_REG" \
    --ortho_lambda  "$ORTHO_LAMBDA"

echo "[task $SLURM_ARRAY_TASK_ID] end = $(date -Iseconds)"
