#!/bin/bash
# Week 5 lab: multi-seed training of the aq15 models on one ICER GPU.
#
# Submit from the Week-05 folder (where this file, W5_train_seeds.py and data/ live):
#     sbatch W5_train_seeds.sbatch
# Check on it with `squeue --me`; the log is W5_train_seeds-<jobid>.out.
# The results go to W5_seed_results.csv (one row per model, target and seed); the lab notebook
# reads that file and makes the "mean +/- SD over seeds" table.
#
# There is deliberately NO --account line: the job is charged to your default ICER account.
# Expected run time on a recent GPU: well under 1 h for 5 seeds (the instructor's local test on
# an RTX 3080 Ti is reported in the solutions notebook). Walltime is kept at <= 4 h.
#
#SBATCH --job-name=ml4md_w5_seeds
#SBATCH --time=03:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=W5_train_seeds-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

# Course environment in the research space (no activation needed).
ENV=/mnt/research/BMB_961_SS27_001/env/.pixi/envs/default
export PATH="$ENV/bin:$PATH"

nvidia-smi --query-gpu=name,memory.total --format=csv || true
python --version

# All models, targets rgyr/sasa/pb, seeds 0-4. To also write your leaderboard predictions
# (heavy-atom GNN on PB, first seed), add:  --leaderboard leaderboard_<your_name>.csv
python W5_train_seeds.py --seeds 0 1 2 3 4 --out W5_seed_results.csv
