# Week 2 (Spring 2027) — How molecular simulation works

Tue Jan 26 lecture · Thu Jan 28 lab. Planning document: `planning/week02_md_fundamentals.md`.

## Files

| File | For | Notes |
|---|---|---|
| `W2_Lecture_MD_Fundamentals.ipynb` | book + slides | RISE deck, committed with outputs (2.2 MB, mostly one animation) |
| `W2_Lecture_MD_Fundamentals.slides.html` | backup / handout | `jupyter nbconvert --to slides`; needs no kernel |
| `W2_Lab_MD_Fundamentals.ipynb` | students | Part 1 Match OpenMM · Part 2 integrator tournament · Part 3 spot the fake ensemble |
| `W2_Lab_MD_Fundamentals-SOLUTIONS.ipynb` | **instructors only** | executed; expected answers in blockquotes |
| `W2_AI_Audit.ipynb` | students | AI-written united-atom butane MD code with 3 bugs and 1 false docstring claim |
| `W2_AI_Audit-KEY.ipynb` | **instructors only** | bug table, evidence figures, fixed code, grading notes |
| `W2_Rubric.md` | students + graders | lab 100 points, audit 23 points |
| `w2_lab_tools.py` | students | data loading, OpenMM comparison table, finite differences, dihedral gradient, CMAP, trapped-LJ system |
| `course_style.py` | all notebooks | generated copy of `shared/course_style.py` (`python shared/sync_shared.py`); do not edit |
| `data/ala2_params.json` | lab | CHARMM36m parameters of alanine dipeptide in `.prm` conventions (kcal/mol, Å, degrees) |
| `data/ala2_reference.npz` | lab | OpenMM 8.5.2 per-term energies (kJ/mol) and forces (kJ/mol/nm), 8 conformations |
| `data/ala2_start.pdb`, `data/ala2.pdb` | generator / viewing | fixed starting structure; C7eq structure (CHARMM atom names) |
| `data/phi_psi_scan.npz` | lecture | relaxed φ/ψ scan, per-term energies |
| `data/thermostat_samples.npz` | lab Part 3 | kinetic-energy and v_x samples from 5 shuffled thermostats |
| `data/generate_reference.py` | instructors | regenerates `ala2_*`; byte-reproducible (~20 s) |
| `data/scan_phi_psi.py` | instructors | regenerates `phi_psi_scan.npz` (~25–30 min of CPU, Reference platform) |
| `data/generate_thermostat_data.py` | instructors | regenerates `thermostat_samples.npz` and `instructor/thermostat_key.json` (~2–6 min) |
| `instructor/ala2_numpy_reference.py`, `instructor/check_numpy_vs_openmm.py` | **instructors only** | independent numpy force field; matches OpenMM to ~1e-12 kJ/mol |
| `instructor/thermostat_key.json` | **instructors only** | label → thermostat |

The `instructor/` folder, the SOLUTIONS notebook and the audit KEY must not be published to the student book. They are not listed in `_toc.yml`, but they are in the repository, so the repository itself must stay private or these files must move before the repository is made public.

## Packages

Everything is in the pinned course environment (`environment/pixi.toml`); nothing new is needed.
- Student notebooks: numpy, scipy (`integrate`, `interpolate`, `stats`), matplotlib, IPython (JupyterLab).
- Instructor generators: additionally openmm 8 and pdbfixer (only to rebuild `ala2_start.pdb` if it is deleted).

## Force-field notes (CHARMM36m in OpenMM)

- Use `charmm36_2024.xml` (toppar_c36_jul24, `par_all36m_prot.prm`). `charmm36.xml` is the older plain C36 (toppar_c36_aug15).
- The molecule is CHARMM's blocked alanine dipeptide model compound, residue **ALAD**. **Give it to OpenMM as one residue.** If the PDB has three residues (ACE/ALA/NME), OpenMM 8.5.2 still matches the ALAD template, but the force field's improper script works one residue at a time and **silently drops all four impropers**. This is worth reporting upstream.
- `Modeller.addHydrogens` places hydrogens with an internally seeded Langevin relaxation, so its output differs from run to run. The committed `ala2_start.pdb` is what makes the generator reproducible.
- OpenMM's tabulated LJ (`CustomNonbondedForce`, acoef/bcoef) is checked against the Lorentz–Berthelot rules in the generator; there are no NBFIX pairs in this molecule.
- The Coulomb constant is 332.0637 kcal mol⁻¹ Å e⁻² (OpenMM). CHARMM's 332.0716 fails the lab tolerance on purpose.

## Executing the notebooks

Re-run the lecture and the solutions in the course environment before committing (the book does not execute notebooks). In this build they were executed with an in-process IPython runner, because Jupyter kernels could not open sockets in the build sandbox. The outputs are equivalent, but do one normal Jupyter/RISE run on ICER OnDemand before class.

## Corrections to 2022 material (Week-06/07 on `main`)

The 2022 notebooks remain on `main`; these errors were fixed in the 2027 versions only:
1. The 2022 "Euler" code is semi-implicit (symplectic) Euler, which is why its energy stayed bounded.
2. The 2022 Langevin update multiplied the noise by Δt instead of √Δt, which gives the wrong temperature.
3. The Maxwell–Boltzmann speed distribution lacked the 4π factor.
4. "T and E are canonically conjugate" was replaced (the conjugate pairs are positions and momenta).
