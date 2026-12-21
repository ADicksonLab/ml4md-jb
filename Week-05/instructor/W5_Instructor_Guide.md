# Week 5 instructor guide — Architectures: GNNs, equivariance, attention
Tue Feb 16 (lecture, MPS 1030) / Thu Feb 18 (lab, BCH 202)

## Files
| File | Audience | Notes |
|---|---|---|
| `W5_Lecture_Architectures.ipynb` | book + RISE deck | 77 cells; executed; `slideshow` metadata on every cell |
| `W5_Lecture_Architectures.slides.html` | backup / handout | static reveal.js export, 35 slides |
| `W5_Lab_Architectures.ipynb` | students | unexecuted scaffold with TODOs |
| `W5_Lab_Architectures_SOLUTIONS.ipynb` | instructors only | executed on the local RTX 3080 Ti (not ICER); not in `_toc.yml` |
| `W5_AI_Audit.ipynb` / `W5_AI_Audit_KEY.ipynb` | students / instructors | three seeded bugs; key not in `_toc.yml` |
| `W5_train_seeds.py`, `W5_train_seeds.sbatch` | students | multi-seed runs on one ICER GPU (no `--account`) |
| `W5_Rubric.md` | students + graders | 100 points: lab 60, audit 30, oral check-off 10 |
| `data/aq15_w5.npz`, `data/aq15_leaderboard_inputs.npz` | students | built by `instructor/build_w5_data.py` from `main:Week-03` |
| `instructor/aq15_leaderboard_labels.npz` | instructors only | **git-ignored**; copy to `/mnt/research/BMB_961_SS27_001/w5/` |
| `instructor/score_leaderboard.py` | instructors | `python score_leaderboard.py LABELS.npz team*.csv` |
| `instructor/w5_reference.py` | instructors | tested reference implementations that the notebooks copy |
| `instructor/W5_build_notes.md` | instructors | decisions, data facts, benchmarks |
| `instructor/build_*.py` | instructors | regenerate each notebook (`--execute` runs it in-process) |
| `esm/mdcath_esm_rmsf.npz`, `esm/README.md` | students (optional Part 6) | 200 mdCATH domains, ESM-2 8M embeddings + 320 K Cα RMSF (Å); split by CATH superfamily; built by `instructor/esm_build/build_esm_rmsf.py` in the separate `w5-esm` env |
| `course_style.py` | everyone | Week 5 copy of the course figure style (to be promoted course-wide) |

## Suggested timing (Thu lab, 2 h). This is a proposal; adjust after the ICER CPU timing check.
- 0:00–0:10 Part 0: data, block split, molecule view.
- 0:10–0:45 Part 1: invariance tests (graded core). Oral check-offs start once the first students finish.
- 0:45–1:00 Part 2: message passing by hand.
- 1:00–1:45 Part 3: one seed in class, the locality surprise, and the GB baseline. Submit
  `W5_train_seeds.sbatch` **early** (around 1:00), so results are back before the end of the lab.
- 1:45–2:00 Part 4: PyG. Start Part 5.
- Homework (due before the Week 6 lab): finish Part 5, the leaderboard CSV, and the AI audit.

## Reference numbers (validation RMSE, block split; solutions run, 5 seeds, mean ± SD)
| Model | Rg (nm) | SASA (nm²) | PB (kcal/mol) |
|---|---|---|---|
| xyz-MLP | 0.0084 ± 0.0004 | 0.2725 ± 0.0020 | 9.18 ± 0.08 |
| Distance-matrix MLP | 0.0047 ± 0.0002 | 0.1972 ± 0.0021 | 7.55 ± 0.01 |
| GNN, Cα, 10 Å cutoff | 0.0649 ± 0.0012 | 0.2089 ± 0.0063 | 7.34 ± 0.03 |
| GNN, Cα, full graph | 0.0126 ± 0.0012 | 0.1949 ± 0.0037 | 7.52 ± 0.05 |
| GNN, heavy atoms, 8 Å, 80 epochs | — | — | 6.50 ± 0.09 |
| GB physics baseline | — | — | 6.33 |

Hidden leaderboard set (1200 frames): GB 6.40 kcal/mol; reference heavy-atom GNN 6.42 kcal/mol.

What students should take away:
1. Symmetry: only the GNN passes all three tests.
2. Locality: a 10 Å cutoff cannot represent Rg. Extended (AAQAA)₃ spans up to 44 Å, so the full graph
   needs a cutoff of about 45 Å or more. (A 40 Å "full graph" is not quite complete.)
3. Representation: Cα-only models plateau above GB on PB. Side chains are needed to approach physics.
4. Out of distribution: two Cα atoms placed 0.5 Å apart leave the PB prediction unchanged
   (−130.80 → −130.81 kcal/mol). This leads into MLIP failure modes in Week 7.

## Optional ESM-2 section (builder's test-split numbers)
Per-residue RMSF at 320 K: training mean RMSE 2.30 Å; one-hot amino-acid ridge r = 0.08 (RMSE 2.30 Å);
ESM-2 embedding ridge r = 0.60 (RMSE 1.90 Å). Within-domain z-scored RMSF: one-hot r = 0.17, ESM r = 0.59.
Message: sequence-only embeddings carry real information about flexibility, but they are the same for
every conformation. That bridges to Week 9 (AF2 and AF3 use language-model or MSA features) and to
Week 10 (ensembles). Validation contains one very flexible domain (1ux6A01, mean RMSF 13.6 Å).
Sources: mdCATH (CC BY 4.0, Mirarchi et al., Sci. Data 2024), ESM-2 (MIT, Lin et al., Science 2023),
CATH v4.2.0 superfamilies.

## Packages (all already in the pinned course environment; nothing new to install)
torch, torch_geometric (pure Python; no `torch_cluster`/`torch_scatter` needed), numpy, pandas,
matplotlib, mdtraj, scikit-learn (optional ESM section), Pillow, IPython, and `vmd` (optional molecule
view; guarded, falls back to matplotlib). The ESM-2 embeddings are precomputed; students do not need
`transformers`.

## Verify on ICER before Feb 16 (not possible from the build machine)
1. **CPU timing measured on ICER on Dec 2, 2026.** Jobs 22216249 and 22216250 ran on AMD EPYC 7H12 `amr` nodes
   (the OnDemand node type), CPU only, through `jupyter nbconvert --execute`. All four notebooks ran with no
   errors, and the VMD view rendered off-screen with software rendering.

   | Notebook / cell | 2 cores, 8 GB | 4 cores, 16 GB |
   |---|---|---|
   | Lecture (whole notebook) | 38 s | 42 s |
   | AI audit, student version (one 30-epoch GNN training) | 208 s | 282 s |
   | AI audit key (five retrainings) | 975 s | 1299 s |
   | Lab solutions (whole notebook) | 2815 s | 2444 s |
   | — xyz-MLP, distance-matrix MLP and 10 Å GNN on 3 targets (cell 47) | 566 s | 480 s |
   | — full-graph GNN on Rg (cell 53) | 422 s | 322 s |
   | — heavy-atom GNN, **10 epochs** on CPU (cell 63) | 1778 s | 1589 s |

   - An MLP run takes about 3 s. A Cα GNN epoch takes about 5 s with a 10 Å cutoff and about 11 s with the
     full graph. A heavy-atom GNN epoch takes about 160 s.
   - 4 cores are hardly faster than 2, and the audit was slower on 4. 2 cores are enough on the OnDemand form.
   - **The in-class heavy-atom cell is too slow.** It takes 26–30 min and reaches only 8.38 kcal/mol
     (validation), worse than the distance-matrix MLP. Its CPU fallback needs to change.
   - Without the heavy-atom cell, one complete pass of the lab's compute takes about 15–17 min.
2. `W5_train_seeds.sbatch` on a class-eligible GPU: queue wait, and whether 5 seeds fit in 3 h (45 min
   locally, including the leaderboard run).
3. The VMD molecule-view cell in the lab (`import vmd`; snapshot render). **Rendered on ICER on Dec 2, 2026**
   in the item-1 jobs (off-screen, software rendering on `amr` nodes), with `vmd2-python` 2.1.0b3. The
   environment moved to 2.0.1rc4 on Dec 20; its smoke test passes on ICER, but this cell has not been
   rerun with it.
4. `jupyter nbconvert --execute` for every notebook. **Done on ICER on Dec 2, 2026** in the item-1 jobs:
   the lecture, the AI audit and its key, and the lab solutions all ran through Jupyter kernels with no
   errors. The student lab (`W5_Lab_Architectures.ipynb`) was not executed: its exercise cells are left
   for students, and the solutions notebook covers the same code.
5. The RISE deck in `jupyterlab_rise` on the MPS 1030 projector (two-panel figures, the wide EGNN table).
6. Copy `instructor/aq15_leaderboard_labels.npz` to the research space (group-readable by instructors
   only).

## Open questions for co-instructors
- **Michael Feig:** how were the 8000 aq15 conformations generated (force field, method, temperature,
  two runs of 4000 frames)? Which SASA method and radii give the `aq15.sasa.dat` values? They are
  0.646 × mdtraj Shrake–Rupley heavy-atom SASA. Which PB and GB programs were used?
- Should the AI audit be due with the lab or a week later? The rubric assumes it is graded together
  with the lab.
