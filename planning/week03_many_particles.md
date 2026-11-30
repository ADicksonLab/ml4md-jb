# Week 3 — From one particle to many
**Tue Feb 2 / Thu Feb 4**

> Handoff document for a dedicated planning thread. Read `planning/00_course_context.md` first; it covers rooms, dates, the AI-era design principle, the ICER campaign and environment conventions.

## Role in the course
- **Builds on:** Week 2 integrators, thermostats and LJ forces.
- **Sets up:**
  - Week 6: PME, cutoffs, barostats and ensembles in OpenMM.
  - Week 8: error bars and autocorrelation in campaign analysis.
  - Students' first real ICER batch work.

## Learning objectives
1. Implement periodic boundary conditions with the minimum-image convention, and explain wrapping vs. unwrapping.
2. Explain cutoffs (shifted/switched potentials), neighbor or cell lists and their O(N) scaling, and why long-range electrostatics needs Ewald/PME.
3. Distinguish the NVE/NVT/NPT ensembles and say what each controls.
4. Compute structural (RDF) and dynamical (MSD, diffusion coefficient) observables **with statistical error bars** (block averaging, autocorrelation time).
5. Submit and manage a Slurm job array on ICER.

## 2022 source material
- `Week-07/W7_Lab_Liquid-Argon-Simulation(-SOLUTIONS).ipynb`:
  - Content: units with `pint`, parameters, `init_vel`, `apply_pbc`, `shortest_disp_vector`, `vvlangevin`, `sim_manager`, `ljenergy`/`ljforces`, `init_positions`, mdtraj topology, `calc_rdf`, runs at several temperatures.
  - Fix: the lab title still says "Week 06".
  - The precomputed trajectories (`Week-07/traj_pos_T{50,80,120,200}.npy`, `traj_vel_T50.npy`) are reusable as fallback data.
- `Week-07/W7_Lecture_MD-Concepts2.ipynb`: the PBC and displacement-vector sections.
- `unsorted/PeriodicBoundaries.ipynb`, `unsorted/units.ipynb`: fold in or link.
- **New material needed:** cutoff shifting, cell lists, a conceptual Ewald/PME slide, ensembles/barostats, MSD/diffusion, block averaging, autocorrelation.

## Math support (see audience conventions in `00_course_context.md`)
- **Minimum image:** a 1-D picture with a box of length L, worked with numbers (x = 0.9L and x = 0.1L), then the formula.
- **Ewald/PME:** conceptual only, no equations required. Explain why 1/r sums converge slowly, using a plot of a running sum.
- **Statistics:** the standard error first as σ/√N with numbers, then the effective N, with N_eff ≈ N/(2τ_corr) (τ_corr measured in units of the sampling interval) motivated by a picture of a correlated time series. Show block averaging as a procedure ("split into blocks, average each, take the spread"), with the formula afterwards.
- **MSD and diffusion:** "mean squared distance grows linearly in time; the slope is 6D in 3-D". Show where the 6 comes from (2 per dimension).

## Lecture ideas (50 min)
- Start with the failure: naïve O(N²) LJ timings for N = 100 → 10,000, extrapolated to a 100k-atom protein system. Ask how anyone can simulate a ribosome.
- Show visually why electrostatics cannot simply be cut off (1/r decays too slowly; artifacts in ion pairs).
- Statistical error: show a time series with an obviously correlated mean, compare naïve and block-averaged error bars, and introduce "effective number of independent samples". This vocabulary is used for the rest of the semester.

## Lab ideas (2 h)
1. **Class phase map of argon (collective).**
   - Each student or team gets a (T, ρ) cell and submits it as one task of a Slurm job array on ICER (CPU is enough; numpy argon runs in minutes).
   - From each run they report the RDF, the diffusion coefficient with error bars, and a phase call (gas/liquid/solid).
   - The class assembles a shared phase map and compares it with the experimental argon triple point (~83.8 K) and the LJ phase diagram from the literature.
   - The external reference is the check; teams whose phase call disagrees must explain why (equilibration, finite size, statistics).
2. **Neighbor-list speed challenge.**
   - Implement a cell list. Students must reproduce the O(N²) energies exactly, then show a scaling plot.
   - Leaderboard on steps/second at N = 2000, with an energy-correctness gate.
3. **Judgment question:** "How long must you run to report D to 5%? Show the calculation from your autocorrelation time."

## AI-audit notebook (seeded bugs)
- Minimum image applied to positions but not to displacement vectors.
- Pair energy double-counted (sum over i ≠ j without the ½).
- Unshifted cutoff, causing energy jumps in NVE.
- MSD computed on wrapped coordinates.

## Prediction prompts
- "Where on your (T, ρ) grid will the system freeze, and what will the RDF look like there?"

## Deliverables and grading
- Phase-map contribution with error bars and phase call.
- Scaling plot and correctness check.
- Convergence calculation.
- AI-audit findings.
- Job-array submission script.

## Build tasks for this thread
- [x] Update the argon lab (units, title, MSD, block averaging, Slurm array driver) — `Week-03/W3_Lab_Argon_PhaseMap.ipynb` (+ `-SOLUTIONS`), `run_argon_cell.py`, `argon_array.sbatch`.
- [x] Write the cell-list scaffold with an energy-equality test — `W3_Takehome_CellList.ipynb` (+ `-SOLUTIONS`), `celllist_benchmark.py`, `celllist_reference.py` (instructor only).
- [x] Design the (T, ρ) grid and the shared results sheet — `grid_cells.csv`, `phase_map_results_template.csv`, `assemble_phase_map.py`; reference map from 150 runs (`reference_phase_map.png`, `reference_phase_calls.csv`).
- [x] AI-audit notebook — `W3_AI_Audit.ipynb` (+ `-KEY`).
- [x] Lecture notebook: PBC (reuse), cutoffs, PME concept, ensembles, statistics — `W3_Lecture_ManyParticles.ipynb` (RISE) + `.slides.html`.
- [~] Test the job array from a plain student-type ICER account (no `--account`; default account). Tested from the instructor account on 2026-11-25 (array job 21781993, cell C09: 6/6 COMPLETED, 3:45–4:29 per task on Skylake, default account; results reproduce the local reference, fcc solid D* = 0 vs supercooled liquid D* ≈ 0.006–0.010). Still to do: a student-type account and an OnDemand terminal.
- [x] Rubric (`W3_Rubric.md`), `_toc.yml` entries, `exclude_patterns` for solutions/keys in `_config.yml`.

## Decisions (Nov 2026 thread)
- **Units:** reduced LJ units internally (σ = ε = m = k_B = 1); `pint` converts to K, Å, g/cm³, ps, cm²/s for argon (σ = 3.405 Å, ε/k_B = 119.8 K, m = 39.948 Da, τ ≈ 2.16 ps). The 2022 lab actually used nm/Da/ps and an energy unit called the "dalnap"; it was not in reduced units as `00_course_context.md` says.
- **Thermostat (open decision, resolved):** everyone uses the provided BAOAB Langevin integrator (γ = 1/τ) in `Week-03/argon_md.py`; nothing depends on Week 2 code. The random kicks have their mean removed, so the box's centre of mass does not diffuse (otherwise D_com = T/(Nγ) ≈ 0.003, about 10 % of a liquid's D and all of a crystal's apparent D). `msd()` also subtracts COM displacement by default.
- **Lab split:** in lab = phase-map job array + AI audit (done while the array runs); take-home = cell list + convergence calculation, due before the Week 4 lab.
- **Folder:** the 2022 NN-architectures material that was in `Week-03/` was removed from `spring2027` (still on `main`; see note in `week05_architectures.md`).
- **System and grid:** N = 256 (4×4×4 fcc), r_c = 2.5σ shifted, dt = 0.005τ, 10k equilibration + 40k production steps (~150 s per run on one core). 5 × 5 grid: T* ∈ {0.6, 0.75, 0.9, 1.2, 1.6} (72–192 K) × ρ* ∈ {0.05, 0.4, 0.8, 0.95, 1.05} (0.08–1.76 g/cm³), with a priority column so a smaller class still covers every regime.
- **Arrays per team:** students cannot share one array across accounts, so each team submits its own 6-task array (fcc and melted-liquid starts × 3 seeds). The two starts disagree in nine cells along the melting band (superheating/supercooling hysteresis), which is the main discussion point; seeds give replica error bars to compare with block averaging.
- **External reference:** MD with a 2.5σ cutoff samples the truncated-and-shifted LJ fluid (LJTS): T_c ≈ 1.086 vs 1.31 for full LJ, triple point T* ≈ 0.62 vs 0.694 (Mastny & de Pablo 2007). Experimental argon (83.8 K = T* 0.70) matches full LJ, so the course model melts about 10 K low. This is taught as a model-error point.
- **Phase-call rule** (instructor reference, refined from the 150-run data): solid if non-diffusive; "arrested" for non-diffusive liquid starts well above the fcc energy; two-phase if density_cv > 1.5, or P* < 0 inside the LJTS dome; otherwise supercritical fluid (T* > 1.086), gas (ρ* ≤ 0.1) or liquid.
- **2022 code bugs found:** `apply_pbc` exits its loop after one shift; `shortest_disp_vector` uses `int()` truncation and mis-corrects displacements below −1.5 L. Both were harmless in 2022 (positions wrapped every step) but wrong with unwrapped trajectories. They are documented in `test_argon_md.py`, the lecture (cautionary tale) and the audit key (bonus).

## Status and remaining instructor actions
- All notebooks were executed in the pinned course environment with an in-process kernel, because the build sandbox blocked Jupyter kernel sockets. **Re-run each once with `jupyter nbconvert --to notebook --execute --inplace`** (on ICER or a workstation) before class; re-export the lecture slides afterwards (command in the lecture notebook's open notes). Lecture timing numbers depend on machine load; re-run on the presenting machine.
- Student lab notebook is committed without outputs (by design); the VMD snapshot cell is untested because `vmd2-python` is only in the ICER research-space environment. Test it in an OnDemand session (it falls back to a matplotlib view).
- Copy `Week-03/reference_runs/` (≈ 814 MB, NPZ git-ignored) to `/mnt/research/BMB_961_SS27_001/week03/reference_runs/` (student fallback path) and create a group-writable `/mnt/research/BMB_961_SS27_001/week03/results/` for team JSONs; stage the student files in `week03/` as for Week 1 (no solutions or keys).
- Test `argon_array.sbatch` once more from an OnDemand terminal with a student-type account: `mkdir -p results; sbatch --export=ALL,CELL=C07 argon_array.sbatch` (instructor-account test passed, see checklist).
- `density_cv` is exactly 0 for a perfect crystal because the 4×4×4 sub-boxes line up with the 4×4×4 fcc unit cells; mention this when students use it.
- Book build: `_config.yml` now excludes `environment/**` and `**/.pixi/**` (the local pixi env was being crawled and broke the build). The placeholder pattern `chapters:` with only comments (used for Weeks 3 → now filled, 6 and 9 by other threads) is invalid in Jupyter Book 1.x (`'chapters' not a non-empty list`); give each placeholder at least one entry or remove the part until its materials exist.
- Create the class Google Sheet / OneDrive sheet from `phase_map_results_template.csv` and post the link.
- Instructor-only files (`*-SOLUTIONS.ipynb`, `*-KEY.ipynb`, `celllist_reference.py`) are excluded from the book but are still in the repository. If the repository is public, keep them elsewhere (as with the 2022 solutions, this is a course-wide decision).
- *(Resolved Nov 25:)* `course_style.py` is now course-wide in `shared/`; `Week-03/course_style.py` is a generated copy.
- Packages used (all in the pinned environment): numpy, scipy (not required), matplotlib, pandas, pint, mdtraj (not required), vmd2-python (optional view), jupyterlab_rise (slides), nbformat/nbconvert. No new packages needed.

## Figure harmonization (course-wide pass, Nov 25)
Follow "Figure conventions" in `00_course_context.md`. The canonical helper is `shared/course_style.py`; the copy in this week's folder is generated by `python shared/sync_shared.py` (do not edit it). Lecture notebooks call `apply_course_style("slides")`; everything else calls `apply_course_style()`.
- Panel letters are written with `ax.set_title(letter, ...)` in `W3_Lab_Argon_PhaseMap.ipynb`, its SOLUTIONS and `assemble_phase_map.py`; switch to `panel_letter(ax, letter)`.
- `W3_Lecture_ManyParticles.ipynb`: switch to `apply_course_style("slides")`.
- `W3_Rubric.md`: add the course-wide cap (at most −5 per notebook for figure conventions).
