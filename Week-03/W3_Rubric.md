# Week 3 grading rubric — From one particle to many

Week 3 has three graded pieces: the in-lab phase map (Thursday Feb 4), the AI audit (done in lab while the job array runs), and the take-home (due before the Week 4 lab, Thu Feb 11, 2:00 PM). Points reward **verification, interpretation and judgment**, not the ability to write code from scratch; code without checks earns partial credit.

Figure rules apply everywhere: no plot titles (panel letters a, b, … are fine), sentence-case axis labels with units, `(reduced units)` for LJ quantities. `course_style.check_figure(fig)` returns an empty list for a figure that passes. A missing unit or a title costs points in the part where the figure appears.

An **AI-use log** entry is required for each notebook (template: `Week-01/W1_AI_use_log_template.md`). A missing log caps that notebook at 80 %.

## 1. Lab: class phase map of argon (100 points) — `W3_Lab_Argon_PhaseMap.ipynb`

| Part | Points | Full credit |
|---|---|---|
| Prediction | 10 | Written before the run; reconciled with the result in Section 8. Being wrong is fine; not reconciling is not. |
| PBC check | 10 | The provided minimum-image checks pass, plus one test the team wrote itself. |
| Job array | 15 | Job ID, `sacct` output showing 6 tasks, and the submit command (no `--account` line). |
| Analysis figures | 20 | Equilibration (U/N vs time), g(r) for both starts, MSD with the fit window marked; all pass `check_figure`. |
| Error bars | 15 | D with a block error **and** a replica error, and a sentence on whether they agree and why they might not. |
| Phase call | 20 | One call per starting structure, justified with structure (g(r)), dynamics (D, MSD) **and** homogeneity (density_cv, pressure or a picture). |
| Class sheet and reference | 10 | Row entered; any disagreement (between starts, or with the literature lines) explained with a specific cause: hysteresis (superheating/supercooling), finite size (N = 256), run length, or the cutoff model (LJTS vs full LJ). |

Accepted phase calls and common judgment points (instructor rule and reference calls: `reference_phase_calls.csv`, Section 9 of the solutions):
- Dense states above T* ≈ 1.09 are a supercritical fluid. "Liquid" with a correct explanation of the critical temperature gets full credit.
- ρ* = 0.4 below T_c: the box separates only weakly at N = 256. "Liquid + vapour" supported by negative pressure or density_cv gets full credit; "liquid" without discussing P < 0 gets half the phase-call points.
- fcc start solid, liquid start liquid in the same cell: the correct answer is *both are observations*; the full credit explanation names hysteresis and says which start is closer to equilibrium relative to the melting band.

## 2. AI audit (50 points) — `W3_AI_Audit.ipynb`

Per seeded bug, 10 points (× 4 = 40):

| Component | Points | Full credit |
|---|---|---|
| Found | 2 | Method and line quoted (bug 4: both `msd` and `run_nve`). |
| Explained | 3 | Names the principle: nearest image; sum over pairs; energy discontinuity at rc; MSD needs unwrapped displacements. |
| Evidence | 3 | A targeted check the student ran (two-atom test, finite-difference ratio, NVE trace, MSD plot) with numbers or a passing figure. |
| Fixed + agreement | 2 | Fix in `FixedLJArgonMD` plus a number within the stated tolerance of `argon_md`. |

Reflection: 6 points (2 per question). AI-use log: 4 points (specific 4, generic 2, missing 0). Detailed partial-credit guidance is in the instructor key (not published).

## 3. Take-home: cell lists and run length (100 points) — `W3_Takehome_CellList.ipynb`

| Part | Points | Full credit |
|---|---|---|
| A5 Correctness | 25 | `ALL PASS` from `celllist_benchmark.check_correctness` for several seeds, including the 3-cells-per-edge and atoms-on-faces cases; the small-box fallback (fewer than 3 cells per edge) handled. |
| A6 Scaling | 20 | Log-log time per force call vs N for both methods with N and N² guide lines; slopes read off (≈1 and ≈2 for N ≥ 1000); speed-up at N = 2000 and the crossover N stated. |
| A7 Leaderboard | 5 | Any `RESULT: PASS` line from the official run. Ranking is for fun; no extra points (optional +2 bonus for the top three, instructor choice). |
| B1 Equilibration | 10 | Identifies when U/N stops drifting and says what was discarded. |
| B2–B4 The calculation | 25 | τ_corr → N_eff → SEM for U; D with a block error; SEM ∝ 1/√(run length) with the extrapolation T_5% = T₀ (r₀/0.05)² worked with their own numbers; notices the fixed-5-block trap. |
| B5 Judgment | 15 | Compares replica and block error bars; argues replicas vs one long run on a queue-limited cluster; separates statistical from systematic error (fit window, cutoff model, thermostat friction). |

## 4. Oral check-off (pass / redo, during the Week 4 lab)

3–5 minutes per team: explain one figure from the lab (usually the MSD with its fit window, or the two g(r) curves of a hysteresis cell) and one function line by line (`minimum_image` or the team's cell-list neighbour loop). A redo is allowed once.
