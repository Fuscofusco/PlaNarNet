#!/bin/bash
#SBATCH --job-name=PNN
#SBATCH --output=logs/job_%A_%a.out
#SBATCH --error=logs/job_%A_%a.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1
mkdir -p logs results

# Path to the JSONL or JSON config list
CONFIGS_FILE=configs.jsonl

if [ ! -f "$CONFIGS_FILE" ]; then
  echo "Could not find $CONFIGS_FILE in $(pwd)" >&2
  exit 2
fi

# train.py will use SLURM_ARRAY_TASK_ID (1-based -> converted to 0-based)
python3 train.py --config-file "$CONFIGS_FILE" --output-dir results

echo "Task ${SLURM_ARRAY_TASK_ID} finished"
