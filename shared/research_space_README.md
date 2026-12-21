# BMB 961 (Spring 2027): course files on ICER

Each week's lab files are in a `weekNN/` folder here. This folder is read-only
for you. Copy a week to your scratch space and work on the copy:

    cp -r /mnt/research/BMB_961_SS27_001/week05 /mnt/scratch/$USER/

Then, in your OnDemand JupyterLab session, open `/mnt/scratch/$USER/week05/`
in the file browser and open the notebooks from there. Keep each week's files
together: the notebooks read their data and helper files from their own
folder.

Use the course environment as the session's Conda environment:
`/mnt/research/BMB_961_SS27_001/env/.pixi/envs/default`. To check, run
`import sys; print(sys.executable)` in a notebook: the path must start with
`/mnt/research/BMB_961_SS27_001/env`.

Scratch is not backed up, and ICER deletes scratch files that have not been
changed for a while. Copy anything you want to keep (your finished notebooks)
to your home folder.

Other folders here:
- `env/`: the course environment. Do not change it.
- `week03/results/`: where each team puts its Week 3 phase-map results
  (instructions in the Week 3 lab).
