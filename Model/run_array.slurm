#!/bin/bash
#SBATCH --job-name=PNN_T3
#SBATCH --output=logs/TRUTH3/job_%A_%a.out
#SBATCH --error=logs/TRUTH3/job_%A_%a.err


# #SBATCH --nodelist=thuner-gw32 # Specify the node to run on
# #SBATCH --exclude=thuner-gw48

set -euo pipefail
cd "$SLURM_SUBMIT_DIR" || exit 1

# Path to the JSONL config list
CONFIGS_FILE=configs.jsonl

if [ ! -f "$CONFIGS_FILE" ]; then
  echo "Could not find $CONFIGS_FILE in $(pwd)" >&2
  exit 2
fi

# train.py will use SLURM_ARRAY_TASK_ID (1-based -> converted to 0-based)
python3 train.py \
  --config-file "$CONFIGS_FILE" \
  --output-dir results/TRUTH3/test \
  --name 10_Cartesian_Three_True \
  --type TRUTH3

echo "Task ${SLURM_ARRAY_TASK_ID} finished"
