# Week 2 — How molecular simulation works
**Tue Jan 26 / Thu Jan 28**

> Handoff document for a dedicated planning thread. Read `planning/00_course_context.md` first; it covers rooms, dates, the AI-era design principle, the ICER campaign and environment conventions.

## Role in the course
- **Builds on:** Week 1 numpy skills.
- **Sets up:**
  - Week 3: many-particle simulation reuses the integrators and thermostats written here.
  - Week 4: the autograd example computes forces as −∇U.
  - Week 6: OpenMM force groups map onto the force-field terms.
  - Week 7: ML force fields replace U.

## Learning objectives
1. State F = ma with F = −∇U, and derive analytic forces for each classical force-field term.
2. Write out and explain the functional forms of a CHARMM/AMBER-type force field:
   - bonds, angles (+ Urey–Bradley), periodic dihedrals, impropers, CMAP;
   - LJ with combining rules, Coulomb;
   - exclusions and 1–4 scaling.
   Explain where the parameters come from.
3. Compare integrators (explicit Euler, velocity Verlet, leapfrog, adaptive RK45) on accuracy, energy conservation, time reversibility and cost.
4. Explain why symplectic integrators are used for MD even though RK45 is more accurate over short times.
5. Implement and compare thermostats, and identify which ones sample the canonical ensemble.

## 2022 source material
- `Week-06/W6_Lecture_MD-Concepts1.ipynb`: Hamiltonian, net forces, intuition for dU/dx, Euler vs. velocity Verlet, reversibility, chaos, Langevin, NVE vs. NVT. Most of it reusable.
- `Week-06/W6_Lab_Single-Particle-Langevin-Dynamics(-SOLUTIONS).ipynb`: potential, `vv_langevin`, `sim_manager`, free-energy plots, temperature dependence. Reusable as the base.
- `Week-07/W7_Lecture_MD-Concepts2.ipynb`:
  - Reusable: temperature as kinetic energy, Maxwell–Boltzmann, `init_vel`, thermostat overview (Berendsen/Andersen/Nosé–Hoover named only), force-field equations, coded LJ (`ulj`). Move the force-field section here.
  - Leave for Week 3: PBC (`apply_pbc`, `shortest_disp_vector`).
- `unsorted/HamiltonianMechanics-STUDENT.ipynb`: timestep-error exercise with Euler and velocity Verlet. Reuse in the integrator section.
- **New material needed:** leapfrog, RK45 via `scipy.integrate.solve_ivp`, code for each bonded term and Coulomb with analytic forces, additional thermostats (velocity rescaling, Berendsen, Andersen, Bussi/CSVR, optionally Nosé–Hoover; BAOAB Langevin).

## Math support (see audience conventions in `00_course_context.md`)
This week has the densest calculus in the course.
- **Bonds:** write F = −dU/dx for a 1-D spring first, then the 3-D bond force using the chain rule in explicit steps:
  1. U(r);
  2. r = |**r**_i − **r**_j|;
  3. dU/dr;
  4. ∂r/∂x_i = (x_i − x_j)/r.
  Write the x, y, z components separately.
- **Angles:** give the force result and verify it numerically.
- **Dihedrals and CMAP:** give the force result only, and verify it numerically. The Match-OpenMM lab already enforces this verification.
- **Integrators:** introduce them as "position after a small time step ≈ position now + velocity × Δt + …". Show the Taylor expansion term by term, with one worked numerical step of Euler and one of velocity Verlet on a harmonic oscillator, by hand.
- **Thermostats:**
  - Maxwell–Boltzmann: plot the distribution before writing it, then name every factor.
  - Langevin: explain the random force as "random kicks whose size is set by temperature and friction", before the fluctuation–dissipation formula.

## Lecture ideas (50 min)
- Build U for a small molecule one term at a time on screen. Butane, or the alanine dipeptide used later, works well. Show the energy landscape that each term adds.
- Introduce force-field parameterization in one slide (QM targets, condensed-phase properties). This sets up Week 7.
- Integrators: show the RK45 vs. Verlet energy-drift plot as a puzzle before explaining shadow Hamiltonians and symplecticity.

## Lab ideas (2 h)
1. **"Match OpenMM" force-field challenge (central activity).**
   - Instructors provide a small molecule with its parameters and the per-term energies and forces from OpenMM force groups, precomputed so students need no OpenMM yet.
   - Students implement each term in numpy and must match the energies (and forces, to a stated tolerance) term by term.
   - Forces are checked against finite differences of their own U.
   - The reference makes correctness objective: an assistant can write the code, but students must debug it until it matches, and they learn the unit and convention details (degrees vs. radians, 1–4 scaling, kcal vs. kJ) in the process.
2. **Integrator tournament.**
   - Same potential (1-D double well or harmonic bond), four integrators.
   - Required plots: energy drift vs. time; drift vs. dt (log–log, showing dt² for Verlet); force calls per unit simulated time.
   - Challenge: the largest dt that keeps energy bounded for 10⁶ steps.
   - Judgment question: "Your advisor suggests RK45 because it is more accurate. Respond."
3. **"Spot the fake ensemble."**
   - Students receive kinetic-energy histograms (or raw velocity samples) from five unlabelled thermostats on the same system.
   - Using the Maxwell–Boltzmann / canonical KE distribution, they identify which samples NVT correctly and which (Berendsen, plain velocity rescaling) give the right mean but the wrong fluctuations.
   - Then they implement two thermostats and confirm their own diagnosis.

## AI-audit notebook (seeded bugs)
- Leapfrog velocities reported at the integer step instead of the half step, so the energy looks wrong.
- Force sign error in one term; it shows up only as slow heating.
- Dihedral implemented in degrees inside `cos()`.
- Berendsen documented as "samples the canonical ensemble".

## Prediction prompts
- Before the dt sweep: "Which integrator fails first, and how will the failure look?"
- Before the thermostat histograms: "Which thermostat will give the narrowest KE distribution?"

## Deliverables and grading
- Match-OpenMM table (pass/fail per term within tolerance).
- Integrator plots + written judgment answer.
- Thermostat diagnosis with justification.
- AI-audit findings.
- Oral check-off: explain the drift-vs-dt plot.

## Build tasks for this thread
- [x] Choose the molecule and generate reference energies and forces per force group with OpenMM 8 (script kept for reproducibility). → alanine dipeptide, CHARMM36m (`charmm36_2024.xml`), `Week-02/data/generate_reference.py`.
- [x] Merge the force-field section of the 2022 Week 7 lecture into a new Week 2 lecture, along with the 2022 Week 6 integrator material. → `Week-02/W2_Lecture_MD_Fundamentals.ipynb`.
- [x] Write the lab, solutions and AI-audit notebooks.
- [x] Generate the thermostat histograms. → `Week-02/data/generate_thermostat_data.py`.
- [x] Rubric. → `Week-02/W2_Rubric.md`.

## Decisions (Nov 25, 2026)
- **Scope:** kept as planned. PBC, neighbor lists and argon stay in Week 3.
- **Match-OpenMM molecule:** alanine dipeptide in CHARMM36m (CHARMM's ALAD model compound), gas phase, 10 per-term groups, 8 conformations (5 named basins plus 3 randomly distorted).
  - Parameters are in CHARMM `.prm` units; the reference is in OpenMM units, so students do the conversion.
  - CMAP and the dihedral gradient are given (result only), as the math-support section asks.
- **Thermostat data:** 20 LJ atoms in a soft spherical trap (reduced units, N_df = 60). The two fakes are mild on purpose: velocity rescaling every 200 steps (σ_K 1.19) and Berendsen τ = 5 (σ_K 1.92), against canonical 3.29.
- **AI audit:** a united-atom butane MD code (not alanine dipeptide, so it does not give away Part 1). The four seeded problems follow the list above, with one change: the force sign error breaks Newton's third law in the 1–4 term. It shows as steady heating that the AI's own 0.2 ps test misses.
- **Units (confirmed by Josh):** keep the mixed units on purpose. Parameters are in kcal/mol, Å and degrees; the reference data are in kJ/mol and nm. Converting between them is part of the exercise.
- **2022 files (confirmed by Josh):** the 2022 ML-basics files in `Week-02/` were removed with `git rm`. They remain on `main`, and Week 4 has its own copy of the apple data.
- **Integrator system:** a CHARMM C–H bond (reduced mass, Å/fs/kcal). The velocity Verlet stability limit 2/ω = 3.72 fs ties to the usual 1–2 fs time step.

## Still to do / test (needs a person)
- Run the lecture once with RISE on ICER OnDemand, and check fonts and figure sizes on the MPS 1030 projector.
- Re-execute the lecture and solutions with normal Jupyter in the course environment. In this build they were executed with an in-process IPython runner, because kernels could not open sockets in the build sandbox.
- Replace the matplotlib ball-and-stick view in the lecture with the VMD course viewer helper once it exists.
- The lab is long for 2 h (60 + 35 + 25 min). Decide whether Part 3b or the time-step challenge can be finished after lab.
- Report upstream to OpenMM: `charmm36_2024.xml` drops all impropers when the ALAD template spans several PDB residues (see `Week-02/README.md`).

## Open decisions
- (resolved, see Decisions above)

## Figure harmonization (course-wide pass, Nov 25)
Follow "Figure conventions" in `00_course_context.md`. The canonical helper is `shared/course_style.py`; the copy in this week's folder is generated by `python shared/sync_shared.py` (do not edit it). Lecture notebooks call `apply_course_style("slides")`; everything else calls `apply_course_style()`.
- `W2_Lecture_MD_Fundamentals.ipynb`: switch to `apply_course_style("slides")` (the gray reference colors are fine).
- The previous Week-02 copy hid accidental titles (`axes.titlesize` 0.1). The shared style shows them at full size, and `check_figure` flags them. Re-run the lab and solutions and confirm that no title appears.
- `W2_Rubric.md` already matches the course grading rule (−1 per figure, at most −5).
