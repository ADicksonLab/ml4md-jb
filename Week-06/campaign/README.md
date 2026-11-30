# Campaign runner (Week 6)

Template scripts for the semester simulation campaign: each replica runs as a chain of ≤4 h GPU segments on ICER.

| File | Purpose |
|---|---|
| `run_segment.py` | Runs one segment for one replica directory, then stops cleanly and records it in `segments.log`. |
| `segment.sbatch` | Slurm job for one segment (no `--account`; uses the course environment in the research space). |
| `submit_chain.sh` | Submits N segments chained with `--dependency=afterok`. `SEGMENT_HOURS` near the top is the only length setting. |

## Replica directory

Input files (written by the preparation notebook): `system.xml` (serialized `System`, with HMR, constraints and barostat), `topology.pdb`, `start.xml` (equilibrated `State`).

Per segment the runner writes `seg_NNNN.dcd`, `seg_NNNN.csv`, `seg_NNNN.chk`, `seg_NNNN.xml`, `seg_NNNN.gpu`, then appends one line to `segments.log`. That line is the commit point. A segment that was killed before writing it is rerun and its files are overwritten. `COMPLETE` is written when `--target-ns` is reached; later jobs in the chain then exit immediately.

```bash
./submit_chain.sh /mnt/research/BMB_961_SS27_001/campaign/<team>/r1 12 "--seed 1 --target-ns 2000"
```

## Design decisions and what they rest on

Tested locally on 2026-11-25 (OpenMM 8.5.2, CUDA platform, mixed precision, RTX 3080 Ti; CLN025 in TIP3P, 3,426 atoms, CHARMM36m, PME, HMR, 4 fs, `LangevinMiddleIntegrator`, MC barostat). Not yet tested on ICER.

1. **Checkpoint vs. State XML.**
   - A checkpoint restores positions, velocities, box and step count *bitwise* and includes the RNG state. Reloading it into the *same* `Context` continues the trajectory bitwise.
   - Loading it into a *new* `Context`, as every segment does, gives round-off differences: 3×10⁻⁹ nm after one step, with or without the barostat and even with `VerletIntegrator`. Chaos then amplifies them (about 2×10⁻⁴ nm after 100 steps, about 1 nm after 5 ps). This happens with `DeterministicForces=true` as well. That property only makes two identical fresh runs bitwise identical.
   - State XML is not bitwise and carries no RNG state. With Langevin the first-step deviation is 1×10⁻³ nm (new thermal noise).
   - Consequence for the lab: the restart test compares the *restored state* (bitwise) and the *first-step deviation* (round-off ≈10⁻⁹ nm vs. thermal ≈10⁻³ nm), not final positions after many steps.
2. **Hardware changes between segments.** Checkpoints only load on the same platform, precision, OpenMM version and hardware. Mismatched platform or precision raise `OpenMMException`; a different GPU model could not be tested here. The runner records the device name next to each checkpoint and uses the State XML when the device differs or the load fails, and it logs `restart_from` per segment. Set `GPU_TYPE` in `submit_chain.sh` to keep every segment on exact checkpoint restarts.
3. **Own clock loop instead of `runForClockTime`.** `runForClockTime` stops at an arbitrary step (it checks the clock every 10 steps). Frames would still line up, because reporters key on `currentStep`, but the runner stops at whole DCD frames and never starts a chunk it cannot finish. The time budget is the smaller of `--hours` and the remaining Slurm walltime (`squeue -o %L`), minus `--margin-min`. `segment.sbatch` also sends `USR1` 5 min before the walltime.
4. **Built-in guards** (these overlap the AI-audit bugs): a timestep above 2 fs without constraints and repartitioned solute hydrogens is refused; a missing barostat is warned about; a restored step count that does not match `segments.log` stops the run.

Local integration test results:
- a 7-segment chain with one `kill -9` mid-segment and one forced State-XML fallback produced 59 DCD frames for 59,000 steps (no duplicates or gaps);
- `COMPLETE` was written at exactly the target;
- a submit-chain dry run (stand-in `sbatch`) produced the expected `afterok` dependencies and no `--account`.

## Still to do on ICER
- [ ] Real chain of 3 short segments on each GPU type; confirm `squeue %L` parsing, `USR1` delivery and `--kill-on-invalid-dep`.
- [ ] Checkpoint load across GPU models (V100 → A100): does it raise, or load silently?
- [ ] ns/day and segments/day per menu system and GPU type.
