# Week 2 rubric — How molecular simulation works

The Week 2 lab (`W2_Lab_MD_Fundamentals.ipynb`) is out of **100 points** and the AI audit (`W2_AI_Audit.ipynb`) out of **23 points**. Grading follows the course rule of grading what an AI assistant cannot supply: **verification, interpretation and judgment**. Derivations are not graded. Code that runs but has not been checked earns partial credit at most.

## Lab (100 points)

### Part 1 — Match OpenMM (40)

| Item | Points | Full credit |
|---|---|---|
| Term-by-term table (1f) | 20 | 2 points per term (10 terms): energy **and** forces pass on all 8 conformations. 1 point if only one of the two passes. |
| Finite-difference check (1g) | 6 | Every term checked on `C7eq_strained`; differences ≲ 10⁻⁵ kcal mol⁻¹ Å⁻¹ reported in a table. |
| Pair lists (1d) | 4 | Normal and 1–4 pairs built from the bond graph, not copied from the file, and checked against `params["pairs_14"]`. |
| Questions (1h) | 10 | Q1 (3): names bond, angle and improper, and explains why using force-constant size and displacement. Q2 (4): explains large, unscreened gas-phase charges and that only differences and derivatives matter. Q3 (3): one correct bug of each kind. |

### Part 2 — Integrator tournament (30)

| Item | Points | Full credit |
|---|---|---|
| Integrators and the 2b figure | 8 | Four integrators, force calls counted, three-panel figure, leapfrog energy computed from on-step velocities. |
| Prediction (2c) | 4 | Prediction written **before** the sweep. Graded on how it is reconciled with the result, not on whether it was right. |
| Drift against Δt (2c) | 6 | Log–log plot with fitted slopes of about 1 (Euler) and 2 (Verlet), over a short enough window; slopes interpreted. |
| Force calls per ps (2c) | 4 | Table at a common accuracy target; Euler shown to be unusable. |
| Time-step challenge (2d) | 4 | Δt_max ≈ 3.71 fs found numerically, compared with 2/ω, and the 2 fs used in practice explained by constraints on bonds to hydrogen. |
| Judgment answer (2e) | 4 | Uses the student's own plots as evidence. Covers bounded vs. drifting error, cost per step, and reversibility/symplecticity. |

### Part 3 — Spot the fake ensemble (20)

| Item | Points | Full credit |
|---|---|---|
| Prediction | 2 | Written before looking at the data. |
| Diagnosis (3a) | 8 | All five labels classified correctly, using ⟨K⟩ **and** σ_K compared with the canonical values. Figure against the gamma distribution. |
| Own thermostats (3b) | 6 | Berendsen plus one canonical thermostat implemented and run long enough, with a figure. The student's results confirm the diagnosis. |
| Questions (3c) | 4 | Names a fluctuation-dependent property; explains why per-atom v_x histograms hide the problem. |

### Oral check-off (10)

3–5 minutes in lab:

- Explain the drift-against-Δt plot (5).
- Walk through one of your own force functions line by line (5).

The check-off confirms that you understand the code you submit, whoever wrote it.

### Required (no points, but the lab is incomplete without them)

- **AI-use log:** what you asked, what was wrong, what you changed. Template: `Week-01/W1_AI_use_log_template.md`.
- **Figure conventions:** no titles, and sentence-case axis labels with units. Deduct 1 point per offending figure, up to 5 points.

## AI audit (23 points)

| Item | Points |
|---|---|
| Per problem (4 problems): location (1), physics of the mistake (2), evidence before and after the fix (2) | 20 |
| Reflection: why the AI's own tests passed, plus one new test that fails on the original code and passes on the fix | 3 |

Credit the symmetry argument for the torsion bug even if the exact line is not found. Diagnosing "energy not conserved" as a time-step problem earns no credit unless the student shows that a smaller Δt does not help.
