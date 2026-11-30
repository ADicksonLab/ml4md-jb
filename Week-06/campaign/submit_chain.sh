#!/bin/bash
# Submit a chain of N campaign segments for one replica; each segment starts
# only after the previous one finished successfully (afterok).
#
#   ./submit_chain.sh REPLICA_DIR N_SEGMENTS ["extra run_segment.py options"]
#   ./submit_chain.sh replicas/r1 12 "--seed 1 --target-ns 2000"
#
# If a segment fails, Slurm cancels the rest of the chain (--kill-on-invalid-dep).
# Fix the problem, then run this script again: the runner continues from the last
# completed segment in segments.log. Job IDs are appended to REPLICA_DIR/chain_jobs.txt.
set -euo pipefail

SEGMENT_HOURS=4      # the one knob: walltime of every segment (ICER course rule: <= 4 h)
GPU_TYPE=""          # empty = any GPU; or e.g. v100, a100 (same type => exact checkpoint restarts)

REPLICA_DIR=$(readlink -f "${1:?usage: $0 REPLICA_DIR N_SEGMENTS [runner options]}")
N=${2:?number of segments}
RUNNER_ARGS=${3:-}
HERE=$(dirname "$(readlink -f "$0")")

for f in system.xml topology.pdb start.xml; do
  [ -f "$REPLICA_DIR/$f" ] || { echo "missing $REPLICA_DIR/$f" >&2; exit 1; }
done
[ -f "$REPLICA_DIR/COMPLETE" ] && { echo "$REPLICA_DIR is COMPLETE; nothing submitted"; exit 0; }

minutes=$(awk -v h="$SEGMENT_HOURS" 'BEGIN { printf "%d", h * 60 }')
# Slurm reads --time=0 as "no limit"; the course rule is at most 4 h.
if [ "$minutes" -lt 1 ] || [ "$minutes" -gt 240 ]; then
  echo "SEGMENT_HOURS=$SEGMENT_HOURS gives --time=$minutes min; must be 1-240 min" >&2; exit 1
fi
gpus=${GPU_TYPE:+$GPU_TYPE:}1
prev=""
for i in $(seq 1 "$N"); do
  dep=()
  [ -n "$prev" ] && dep=(--dependency=afterok:"$prev" --kill-on-invalid-dep=yes)
  prev=$(sbatch --parsable "${dep[@]}" --time="$minutes" --gpus="$gpus" \
           --chdir="$REPLICA_DIR" --job-name="seg-$(basename "$REPLICA_DIR")" \
           --export=ALL,REPLICA_DIR="$REPLICA_DIR",SEGMENT_HOURS="$SEGMENT_HOURS",RUNNER="$HERE/run_segment.py",RUNNER_ARGS="$RUNNER_ARGS" \
           "$HERE/segment.sbatch")
  echo "$(date +%F_%T) $prev" >> "$REPLICA_DIR/chain_jobs.txt"
  echo "submitted segment job $i/$N: $prev"
done
