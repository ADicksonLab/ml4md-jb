#!/bin/bash
# Copy one week's student files from this repository to the course research
# space on ICER, where students copy them to their scratch space.
#
#   bash shared/stage_student_week.sh 05            # dry run: list what would be copied
#   bash shared/stage_student_week.sh 05 --go       # copy
#
# Destination: /mnt/research/BMB_961_SS27_001/weekNN/ (group-readable by
# BMB_961_SS27_001, which includes the students).  Solutions, keys, instructor
# folders and scripts that reveal answers are never copied: the group can read
# everything here.  Week 3's reference runs and results folder are handled by
# stage_week03_extras below.
set -euo pipefail
WK=${1:?usage: stage_student_week.sh NN [--go]}
GO=${2:-}
REPO=$(cd "$(dirname "$0")/.." && pwd)
SRC="$REPO/Week-$WK/"
SPACE=/mnt/research/BMB_961_SS27_001
DEST="$SPACE/week$WK/"
HOST=${ICER_HOST:-msu}          # ICER's file-transfer node (rsync.hpcc.msu.edu)

EXCLUDES=(
  --exclude '*SOLUTIONS*' --exclude '*KEY*' --exclude 'instructor/'
  --exclude '__pycache__/' --exclude '.ipynb_checkpoints/' --exclude '*.slides.html'
  --exclude 'reference_runs/'
  # Week 2: data generators (the thermostat generator reveals the thermostat labels)
  --exclude 'data/generate_*.py' --exclude 'data/scan_phi_psi.py'
  --exclude '/README.md'          # Week 2's README is instructor notes (answers, file roles)
  # Week 3: instructor references
  --exclude 'celllist_reference.py' --exclude 'reference_phase_calls.csv'
  --exclude 'reference_phase_map.png' --exclude 'test_argon_md.py'
)
# group read (and setgid on folders), nothing for others
PERMS=(--perms --chmod=Du=rwx,Dg=rxs,Do=,Fu=rw,Fg=r,Fo=)

if [ "$GO" != "--go" ]; then
  rsync -a -n -i "${EXCLUDES[@]}" "$SRC" "$HOST:$DEST" | grep -v '^\*\*' || true
  echo "(dry run; add --go to copy)"
  exit 0
fi
rsync -a "${PERMS[@]}" "${EXCLUDES[@]}" "$SRC" "$HOST:$DEST"

if [ "$WK" = "03" ]; then
  # Fallback reference runs (the lab's REFERENCE_DIR) and a group-writable
  # folder where teams put their result JSONs.
  rsync -a "${PERMS[@]}" "$REPO/Week-03/reference_runs/" "$HOST:$SPACE/week03/reference_runs/"
  ssh "$HOST" "mkdir -p $SPACE/week03/results && chmod 2770 $SPACE/week03/results"
fi
ssh "$HOST" "ls -la $DEST"
