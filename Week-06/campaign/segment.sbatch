#!/bin/bash --login
# One campaign segment on an ICER GPU. Submitted by submit_chain.sh, which sets
# --time, --gpus and the variables below; do not add an --account line
# (jobs use your default ICER account).
#SBATCH --job-name=ml4md-seg
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --signal=B:USR1@300          # warn the runner 5 min before walltime
#SBATCH --output=%x-%j.out

: "${REPLICA_DIR:?set by submit_chain.sh}"
: "${SEGMENT_HOURS:?set by submit_chain.sh}"
COURSE_ENV=${COURSE_ENV:-/mnt/research/BMB_961_SS27_001/env/.pixi/envs/default}
RUNNER=${RUNNER:-$(dirname "$(readlink -f "$0")")/run_segment.py}
[ -f "$RUNNER" ] || RUNNER=$SLURM_SUBMIT_DIR/run_segment.py   # Slurm copies the batch script; fall back to the submit dir

echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
# exec: the runner replaces this shell, so it receives the USR1 warning signal itself
exec "$COURSE_ENV/bin/python" "$RUNNER" "$REPLICA_DIR" --hours "$SEGMENT_HOURS" $RUNNER_ARGS
