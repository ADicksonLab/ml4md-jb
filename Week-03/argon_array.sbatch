#!/bin/bash --login
#SBATCH --job-name=argon_phase
#SBATCH --array=0-5
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --output=results/%x-%A_%a.out
# Lines starting with #SBATCH are requests to the scheduler. --array=0-5 makes this ONE job with
# SIX tasks; each task gets its own number in $SLURM_ARRAY_TASK_ID (0, 1, ..., 5) and runs on its
# own: 30 minutes, 1 CPU, 2 GB of memory each. One task needs about 3 minutes of CPU time.
# There is no --account and no --partition line on purpose: your own login uses its default account,
# and ICER chooses the partition from your request.
#
# What the 6 tasks do (all for the same grid cell, i.e. the same temperature and density):
#   task 0, 1, 2  -> start from an fcc crystal,                       random seeds 1, 2, 3
#   task 3, 4, 5  -> start from a liquid (the crystal melted at T*=3), random seeds 1, 2, 3
# Two starting structures show whether the answer depends on where you start (hysteresis);
# three seeds per start give a replica error bar to compare with the block-averaging error bar.
#
# Log names: %x = job name, %A = array job ID, %a = task number, e.g. results/argon_phase-123456_4.out
#
# ---------------------------------------------------------------------------------------------
# HOW TO USE (run these in a terminal on ICER, inside your Week-03 folder):
#
#   mkdir -p results                       # Slurm cannot write the log files if results/ is missing
#   sbatch --export=ALL,CELL=C07 argon_array.sbatch   # replace C07 by YOUR team's cell
#      (or edit CELL= below and run plain:  sbatch argon_array.sbatch)
#
#   squeue --me                            # your waiting (PD) and running (R) tasks: 123456_0 ... 123456_5
#   sacct -j 123456 --format=JobID,State,Elapsed,MaxRSS     # state of every task, also after they finish
#   tail results/argon_phase-123456_0.out  # look at the log of task 0
#   scancel 123456                         # cancel the whole array (all 6 tasks)
#   scancel 123456_4                       # cancel only task 4
#
# When all six tasks show COMPLETED in sacct, results/ holds 6 .json summaries and 6 .npz trajectories.
# Share the summaries with the class (TEAM = your team name, no spaces):
#   mkdir -p /mnt/research/BMB_961_SS27_001/week03/results/TEAM
#   cp results/C07_*.json /mnt/research/BMB_961_SS27_001/week03/results/TEAM/
#
# Testing without the scheduler (instructors; nothing is submitted): a shortened run of one task,
#   SLURM_ARRAY_TASK_ID=0 CELL=C07 COURSE_ENV=/path/to/env RUN_ARGS="--equil-steps 200 --prod-steps 1000" \
#       bash argon_array.sbatch
# RUN_ARGS is passed to run_argon_cell.py unchanged; leave it unset for real runs.
# ---------------------------------------------------------------------------------------------

CELL=${CELL:-CHANGE_ME}      # <-- your team's cell from grid_cells.csv (C01 ... C25), or pass --export=ALL,CELL=...

# Start from a clean environment: ICER loads some modules for you by default, and they can interfere with the course environment.
if command -v module > /dev/null 2>&1; then module purge; fi

ENV=${COURSE_ENV:-/mnt/research/BMB_961_SS27_001/env/.pixi/envs/default}     # the course environment
export OMP_NUM_THREADS=1     # we asked for 1 CPU; stop numpy from starting extra threads

# Stop early, with a readable message, instead of failing deep inside Python.
if [ "$CELL" = "CHANGE_ME" ]; then
    echo "ERROR: set your cell, e.g.  sbatch --export=ALL,CELL=C07 argon_array.sbatch" >&2; exit 1
fi
if [ -z "$SLURM_ARRAY_TASK_ID" ]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID is not set; submit with sbatch (this script is a job array)" >&2; exit 1
fi
for f in run_argon_cell.py argon_md.py grid_cells.csv; do
    if [ ! -f "$f" ]; then
        echo "ERROR: $f not found in $(pwd); run sbatch from your Week-03 folder" >&2; exit 1
    fi
done
mkdir -p results

echo "task $SLURM_ARRAY_TASK_ID of array job ${SLURM_ARRAY_JOB_ID:-local}: cell $CELL, started $(date) on $(hostname)"
"$ENV/bin/python" run_argon_cell.py --grid grid_cells.csv --cell "$CELL" \
    --task "$SLURM_ARRAY_TASK_ID" --outdir results $RUN_ARGS
status=$?
echo "task $SLURM_ARRAY_TASK_ID finished $(date) with exit code $status"
exit $status
