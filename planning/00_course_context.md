# BMB 961 (ML4MD) Spring 2027 — shared context for all weekly planning threads

Read this first. Each `weekNN_*.md` file is written to be handed to a separate planning conversation; this file holds everything those threads have in common so it is not repeated in each one.

## Course facts

- **Course:** BMB 961, *Machine Learning for Molecular Dynamics*, Michigan State University, Spring 2027.
- **Instructors:** Josh Vermaas, Alex Dickson, Michael Feig.
- **Guest lecturer:** Dylan Anstine (MSU Chemical Engineering and Materials Science; AIMNet2) gives the Week 7 Tuesday lecture (Mar 2) on ML force fields. The Week 7 lab stays with the instructors.
- **Meetings:**
  - Lecture: Tue 3:00–3:50 PM, Molecular Plant Sciences Building 1030. Students bring laptops.
  - Lab: Thu 2:00–4:00 PM, Biochemistry Building 202 (computer suite). The BMB 202 Linux machines are old and serve as browser terminals into ICER. The one exception is the instructors' existing VMD2 container, which also runs locally on these workstations.
- **Semester:** classes Jan 19 – Apr 29 (14 meeting weeks); spring break Mar 6–14; finals week May 3–7.
- **Repository:** `ADicksonLab/ml4md-jb`, local clone `/home/josh/git/ml4md-jb`, working branch `spring2027`. 2022 material is on `main` in `Week-01/` … `Week-11/` and `unsorted/`. It is a Jupyter Book (`_toc.yml`, `_config.yml`); notebooks are not executed at build time.
- **Full assessment and rationale:** `planning/spring2027_course_assessment.md`.

## Semester sequence (agreed draft)

| Wk | Dates (Tue / Thu) | Topic | Handoff doc |
|---|---|---|---|
| 1 | Jan 19 / 21 | Welcome, Jupyter/Python, environment, ICER onboarding | `week01_welcome_tools.md` |
| 2 | Jan 26 / 28 | How molecular simulation works: F = ma, F = −∇U, force-field anatomy, integrators, thermostats | `week02_md_fundamentals.md` |
| 3 | Feb 2 / 4 | Many particles: PBC, cutoffs, neighbor lists, electrostatics, ensembles, statistical error | `week03_many_particles.md` |
| 4 | Feb 9 / 11 | ML basics, training, autograd (forces as gradients) | `week04_ml_basics.md` |
| 5 | Feb 16 / 18 | Architectures: GNNs, equivariance, attention | `week05_architectures.md` |
| 6 | Feb 23 / 25 | Biomolecular simulation with OpenMM 8; **campaign launch** | `week06_biomolecular_md.md` |
| 7 | Mar 2 / 4 | ML force fields: BP/ANI → equivariant MLIPs → foundation models, ML/MM (Tue lecture: guest, Dylan Anstine) | `week07_ml_force_fields.md` |
| — | Mar 6–14 | Spring break (campaign keeps running) | — |
| 8 | Mar 16 / 18 | Analysis: convergence, TICA, MSMs, VAMPnets, on campaign data | `week08_analysis_msm.md` |
| 9 | Mar 23 / 25 | Structure prediction: AF2 → AF3 and co-folding (**proposal due**) | `week09_structure_prediction.md` |
| 10 | Mar 30 / Apr 1 | Generative models for ensembles | `week10_generative_ensembles.md` |
| 11–14 | Apr 6 – Apr 29 | Independent projects; four Tuesday topic lectures; presentations | `weeks11-14_projects.md` |

## Audience and mathematical level

The students are mainly **biochemistry graduate students**, and some have limited mathematical background (calculus possibly years ago; little linear algebra, vector calculus or probability). Every equation in lectures and labs should be written for that reader. Conventions for all weekly threads:

1. **Define every symbol where it first appears,** with its units, for example: "$k_b$ is the bond force constant, in kcal mol⁻¹ Å⁻²". No symbol should be left for the reader to infer.
2. **Say each equation in words** immediately after it, in one sentence: "the bond energy grows with the square of how far the bond is stretched from its preferred length".
3. **Show the intermediate steps** that a mathematically trained reader would skip, especially chain-rule steps, sums over indices, and vector components written out as x, y, z.
4. **Pair each equation with code.** The next notebook cell implements the equation line for line, using the same variable names. For many students the code is the more readable version.
5. **Give a worked numerical example** for every key formula (one bond, one timestep, a 3×3 transition matrix), small enough to check by hand or with a calculator.
6. **Check units.** Show that both sides of key equations have the same units; this is also a habit that catches bugs.
7. **Give the result, not the derivation, when the derivation is not the point.** Example: the analytic force for a dihedral. State that the derivation exists, show the result, and verify it numerically (finite differences).
8. **Picture before formula:** an energy curve, a vector diagram or a histogram first, then the equation.
9. **Use one notation table for the whole course** (positions $\mathbf{r}_i$, forces $\mathbf{F}_i$, potential $U$, $k_\mathrm{B}T$, lag time $\tau$, …). It goes in an appendix page of the Jupyter Book and every notebook uses it.
10. **Assessment:** labs grade interpretation, verification and judgment, not the ability to derive equations. Derivations appear as optional "for the curious" boxes.

**Course-wide supporting material** (owned with the Week 1 thread):
- **A short math primer page** in the book, each topic tied to where it is used:
  - derivatives and the chain rule → forces (Wk 2);
  - partial derivatives and the gradient ∇ → forces in 3-D, gradient descent (Wk 2, 4);
  - vectors, dot products, distances, rotations → PBC, invariance (Wk 3, 5);
  - sums and index notation (Σ over atoms or pairs) → force fields, symmetry functions (Wk 2, 7);
  - exponentials and logarithms, the Boltzmann factor → thermostats, free energies, MSM timescales (Wk 2, 8);
  - probability distributions, mean/variance, histograms → ensembles, error bars, generative models (Wk 3, 10);
  - matrices, matrix multiplication, eigenvalues and eigenvectors → neural-network layers, TICA, MSMs (Wk 4, 8).
- A math-background question in the Week 1 survey, so that teams mix backgrounds and instructors know where to slow down.

## Cross-cutting design principle: grade what AI tools cannot supply

Students may use AI coding assistants, must disclose that use, and are responsible for every line. Because code is now cheap to produce, each lab should be built from some combination of the mechanisms below. Each weekly doc proposes specific instances.

| Mechanism | What it looks like in a lab |
|---|---|
| **Verification as deliverable** | Tests that show correctness (finite-difference forces, energy-drift scaling, distribution checks, matching a reference code to a tolerance). Code without checks gets partial credit. |
| **Audit the AI** | A provided "AI-written" implementation with 2–4 realistic seeded bugs; students find, explain and fix them. |
| **Predict before you run** | A short written prediction before a key run; graded on how it is reconciled with the result. |
| **Judgment questions** | Questions with no single right answer (timestep choice, convergence, which model to trust), graded on the reasoning given. |
| **Oral check-off** | 3–5 min in lab: explain one figure and one function line by line. |
| **Leaderboard** | A fixed compute or data budget, a hidden test set, and a public ranking. |
| **External reference** | A comparison to experiment or a published dataset that cannot be faked (argon triple point, Lindorff-Larsen 2011 folding data, OpenMM energies, PDB structures released after model training). |
| **AI-use log** | A short log per lab of what was asked, what was wrong, and what was changed. |

## Cross-cutting spine: the semester simulation campaign on ICER

- **What:** each team runs a multi-replica production simulation of one system from Week 6 through the project.
- **Who uses it:** Weeks 8, 9, 10 and the project all analyze it.
- **ICER constraint:** GPU jobs for this course must be split into **≤4 h segments**. Each segment must:
  - restart from an OpenMM checkpoint/state file;
  - write its own trajectory file (`seg_0001.dcd` …), so a killed segment never corrupts earlier data;
  - stop itself cleanly before the walltime;
  - be chained (Slurm `--dependency=afterok`, or a self-resubmitting script).

  OpenMM's `Simulation.runForClockTime(...)`, with checkpoint and state files, appears suited to this; confirm its behavior in the Week 6 thread. A minimal runner is ~50 lines and should be a provided template, with students responsible for understanding and testing it.
- **Throughput:** queue wait between segments reduces the duty cycle below 100%. Benchmark real ns/day *and* real segments/day in December.
- **Teaching opportunity:** the short-segment constraint suits the many-short-trajectories regime in which MSMs work well. Several replicas per team give real error bars.
- **ICER accounts — there is no class Slurm account.**
  - Students use their **own ICER user accounts** and submit with their **default Slurm account**. Course scripts and templates must **not** contain an `--account`/`-A` line.
  - This applies to instructor scripts too (install job, ICER test jobs in `environment/`): nothing in the repository sets `--account`.
  - The course resource is the **research space** `/mnt/research/BMB_961_SS27_001` (Unix group `BMB_961_SS27_001`). It holds the shared environment, model weights, fallback trajectories and shared data. Every enrolled student must be added to that group; the shared environment is group-readable, not world-readable. This is the only per-student request to ICER, and late enrollees need it too.
  - Jobs charge to the default account, and **there is no finite allocation of GPU-hours to manage**. The practical limits are queue wait and walltime (≤4 h segments), not a budget.
  - Consequences:
    - Students in buy-in labs may default to their lab's account; that is fine.
    - Monitoring (Week 6–7 health checks) cannot query a class account. The monitoring script reads segment logs and trajectory files in the research space (or a list of team usernames), not Slurm accounting by account.
- **The ≤4 h segment rule** comes from the instructors. Shorter jobs are generally easier to schedule on ICER; keep the segment length a single variable in the runner template.
- **Fallback:** instructor-generated trajectories of every menu system, so no team is blocked by a failed campaign.

## Cross-cutting thread: generated structural ensembles vs. MD

Ensembles from ML generators should be compared directly against the teams' own MD. Two generators are the anchors:

- **aSAM / aSAMt** (Feig lab: Janson, Jussupow & Feig, *Commun. Chem.* 2025, doi:10.1038/s42004-025-01737-2; code and weights at `github.com/giacomo-janson/sam2`).
  - A latent diffusion model that generates heavy-atom protein ensembles.
  - It is conditioned on an initial structure; aSAMt (trained on mdCATH) is also conditioned on temperature.
  - Weights trained on ATLAS and on mdCATH are provided.
  - The paper compares aSAMt with long MD of fast-folding proteins, which are the same systems as the campaign menu. This gives a published baseline for the class comparison.
  - Instructor expertise is in-house.
- **BioEmu2** (Microsoft Research AI for Science, `github.com/microsoft/bioemu2`).
  - Public preview announced Oct 20, 2026 (first tag `v0.1.0rc0`); MIT license, open weights.
  - Handles proteins, nucleic acids and ligands.
  - Provides equilibrium sampling, structure prediction and forward-in-time (time-lagged) trajectory generation.
  - Requires Linux and an NVIDIA GPU; context-parallel sampling needs ≥4 GPUs.
  - The original BioEmu repository is archived in favor of BioEmu2.
  - Because BioEmu2 is a preview release, **pin a version in December** and re-test before the semester.

Where it appears:

| Week | Use |
|---|---|
| 8 | Optional: BioEmu2 time-lagged trajectories → MSM, compared with the MSM from the team's MD (kinetics, not just populations) |
| 9 | Not used (decided Nov 25, 2026). The lecture points ahead to Week 10: single AF3/Boltz structures and MSA-subsampled states are not a Boltzmann ensemble |
| 10 | **Main comparison:** aSAM/aSAMt and BioEmu2 ensembles vs. the team's campaign MD and the Lindorff-Larsen reference |
| 11–14 | Projects, e.g. aSAMt temperature series vs. MD at several temperatures; BioEmu2 on a protein–ligand or nucleic-acid system |

Instructors should precompute aSAM and BioEmu2 ensembles for every menu system on ICER GPUs, so that lab work is analysis rather than waiting in the queue.

## Course-wide infrastructure (owned outside the weekly threads)

0. **Communication: a new Slack workspace for Spring 2027** (decided; not yet created).
   - Create it once enrollment is mostly known, close to the start of the semester.
   - Send the invite in the pre-semester email together with the ICER login instructions (see Week 1).
   - The new invite link replaces the 2022 link everywhere it appears: `SoftwareSetupGuide.md`, the Week 1 lecture notebook and the syllabus. Keep the link out of the repository until the workspace exists.
   - Suggested channels: `#general`, `#help-icer`, `#campaign-status` (segment failures, queue issues), and private team channels. Lab questions go in `#general` (or a single `#labs`), using threads.
   - Students who enroll late are added as they appear.

1. **ICER is the computing platform for everything.**
   - Labs and in-lecture activities run in ICER OnDemand Jupyter sessions, opened from BMB 202 machines or laptops in a browser.
   - The campaign and all GPU-heavy work run as Slurm batch jobs.
   - Colab is not used; at most it is an emergency fallback if ICER is down.
   - One pinned course environment (pixi lock file in `environment/`) is installed once in the research space at `/mnt/research/BMB_961_SS27_001/env/.pixi/envs/default` (see `environment/ENVIRONMENT.md`). Students use it through group membership; they do not build their own (~13 GB).
   - **Lab-time capacity:** ~20 students requesting OnDemand sessions at 2:00 PM on Thursday may wait in the queue. Ask ICER whether a recurring reservation for Thursday 2–4 PM (and short Tuesday activities) can be set up for a list of users or for the `BMB_961_SS27_001` group. It cannot be tied to a class Slurm account, because there is none; students would add `--reservation=...` (not `--account`). Design labs so that CPU sessions suffice for the interactive work, with GPU-heavy steps (MLIP training, AF3/Boltz, BioEmu2, aSAM) either submitted as batch jobs or supplied as precomputed outputs in the course space.
   - Sessions longer than 4 h are not needed in lab; the 4 h limit matters only for the campaign.

   The environment replaces the 2022 pins (Python 3.7/3.8, `cudatoolkit=10.0`, `openmm=7.6`, `condacolab`, `module load CUDA/10.0.130`). Weekly threads should list the packages they need rather than install ad hoc.
2. **Molecular visualization in notebooks: VMD-based notebooks are preferred over other tools** (decided Nov 2026).
   - **VMD inside the course kernel is the default.** `import vmd` works in the course environment itself, next to mdtraj, MDAnalysis, OpenMM and NumPy 2, through the `vmd2-python` package (`environment/vmd2-python/`; built from the vmd2prototype tree, installed from the local channel beside `pixi.toml`).
     - Notebooks render VMD views inline: off-screen OpenGL snapshots (EGL; GPU or software), Tachyon ray tracing for figures, and movies for trajectories. Selections, STRIDE secondary structure, alignment, RMSD/RMSF, SASA and VMD's plugins are available from the same kernel.
     - No activation or environment variables are needed: the package sets VMD's defaults for every interpreter of the environment, so OnDemand kernels started from `<env>/bin/jupyter lab` work as they are.
     - Trajectories go in from files or straight from an mdtraj object (copied into VMD's coordinate arrays; measured identical to loading the files). Rendering is fast enough for slider/rotate widgets: about 8 ms per 640×480 frame on a GPU, about 50 ms in software (Week 1 sEH trajectory, local tests).
     - Weekly notebooks should use VMD for structure and trajectory views. A course helper (e.g. `show(traj, ...)`, `widget(traj)`, `movie(traj)`, `raytrace(...)`) keeps the notebooks short and the renderer swappable; to be written.
     - Status: installed in the research-space environment (Nov 24-25, 2026) and checked on ICER as a student kernel would run it: on a GPU-less `amr` node like the OnDemand ones, off-screen rendering uses Mesa (software, ~1 s for the first snapshot); on V100 nodes it uses the GPU (56 ms). Details in `environment/ENVIRONMENT.md`. Not yet tried through the OnDemand web UI itself.
   - **NGLView stays for Week 1** (the welcome lecture's sEH demo is left as it is) and as the fallback where in-browser mouse rotation is the point. The 4.0.1 package has an open frontend-version bug; its JupyterLab extension must be installed in the *Jupyter server* environment that OnDemand launches.
   - **Mol\*** (ipymolstar) and **py3Dmol** remain installed but are no longer planned viewers. pLDDT colouring for Week 9 can be done in VMD (AF3/AF2 write pLDDT in the B-factor column).
   - **Stand-alone VMD2 (GUI)** stays the tool for full campaign trajectories (multi-µs, one file per segment) in an OnDemand Interactive Desktop, where BMB 829 students already run VMD. Check that it reads the campaign formats (DCD/XTC + PSF/PDB from CHARMM-GUI) and the course research-space paths. Always stride or subsample before viewing a trajectory inside a notebook.
3. **ICER:** add enrolled students to the `BMB_961_SS27_001` research-space group (no class Slurm account); research space for the environment, weights, shared data and fallback trajectories; template Slurm scripts **without** `--account`; optional lab reservation.
4. **Syllabus / `intro.md`:**
   - instructors, rooms and dates;
   - remove the Zoom/hybrid format and COVID text; replace the expired 2022 Slack invite (`ml4mdbmb961`) with the new one;
   - AI policy;
   - grading rebalanced toward verification, interpretation and oral check-offs. The 2022 weights were participation 50 / proposal 10 / project 40.
5. **Jupyter Book:** stay on 1.x or migrate to 2.x; `_toc.yml` `raw/main/...` URLs must point to the right branch; update the README.

## Lecture slides: RISE from the lecture notebooks

- **The lecture notebook *is* the slide deck.** It is presented live with RISE (reveal.js inside Jupyter), so code cells can run during class and animations, plots and widgets play in the slides. The same notebook renders as the lecture page in the Jupyter Book.
- **Tooling:**
  - The original RISE supports only the classic notebook and is deprecated.
  - Use the JupyterLab extension **`jupyterlab_rise`**, which requires JupyterLab ≥ 4.1.2 (pip or conda-forge).
  - Like NGLView, it must be installed in the *Jupyter server* environment. Test it in the ICER OnDemand JupyterLab and in whatever environment instructors present from in MPS 1030.
- **Presenting:**
  - Decide whether instructors present from ICER OnDemand (same environment as the students, but dependent on the network and the queue) or from a laptop running the pinned course environment locally (more reliable in the lecture room).
  - Keep a static reveal.js export (`jupyter nbconvert --to slides`) as a backup and as a handout. Animations embedded as HTML/JS survive the export; anything that needs a live kernel does not.
- **Authoring conventions for every lecture notebook:**
  - Set each cell's `slideshow.slide_type` metadata explicitly (`slide`, `subslide`, `fragment`, `skip`, `notes`). In JupyterLab 4 this is set from the Property Inspector cell toolbar; notebook-level RISE options must be edited in the file's JSON metadata.
  - **Animations:** prefer matplotlib `FuncAnimation` rendered with `to_jshtml()`, or pre-rendered MP4/GIF files. These work live, in the static export and in the book. Use ipywidgets sliders and molecular viewers only where live interaction adds something, and accept that they need a kernel.
  - Molecular views on slides follow the visualization plan: VMD renders (snapshots, ray-traced figures, movies) from the course kernel, which also survive the static export; NGLView only in Week 1. Large trajectories are shown as pre-rendered movies, not loaded live.
  - **Equation → code pairs** (audience conventions): the equation and its one-sentence explanation go on the slide; long implementation cells are `skip` or a `fragment` revealed after the equation. The full code stays in the book page.
  - **Fit to the room:** check font size and figure size at the projector resolution of MPS 1030, and keep the MathJax rendering legible.
  - Speaker notes go in `notes` cells, so the book page and the slide deck stay a single source.
- **Execution:** lecture notebooks are committed with outputs, because the book does not execute notebooks (`execute_notebooks: 'off'`). Re-run them in the pinned course environment before committing, so the saved animations match the code.

## Figure conventions (all notebooks, slides and solutions)

Matplotlib's defaults, the 2022 notebooks, and AI-generated plotting code usually put a title on every plot and use lower-case axis labels. The course style is different. These rules are implemented once in `shared/course_style.py`; the weeks must not invent their own variants.

1. **No plot titles.** Do not call `ax.set_title()`, `plt.title()` or `fig.suptitle()`, including left-aligned "message" titles. What the figure shows goes in the surrounding text: the markdown cell before or after it in the book, or the slide heading in RISE.
2. **Panel letters** in multi-panel figures come from `panel_letter(ax, "a")`: bold, lower case, top left. Do not write them with `set_title`.
3. **Sentence-case axis labels with units in parentheses.** Capitalize only the first word, plus proper nouns, acronyms and symbols that are capitalized anyway. Examples:
   - `Time (ns)`, not `time (ns)` or `Time (Ns)`;
   - `Potential energy (kcal/mol)`;
   - `RMSD (Å)`;
   - `φ (degrees)` (a label may start with a symbol);
   - `Implied timescale (ns)`.
4. **Quantities without units:**
   - Counts and indices have no unit: `Training step`, `Frame`, `Number of neighbors`.
   - Ratios have no unit: `Folded fraction`, `Classifier accuracy`.
   - LJ quantities use `(reduced units)`.
   - A named function uses `Name, symbol`, e.g. `Radial distribution function, g(r)`.
   - Every other label has a unit that matches the notebook text (see audience conventions).
5. **Legends, colorbar labels and annotations** use the same sentence case (`Velocity Verlet`, `Explicit Euler`, `Langevin thermostat`). Colorbar labels need units.
6. **Colors:**
   - The Okabe-Ito qualitative cycle (the default after `apply_course_style()`; `OKABE_ITO[i]` when a specific color is needed).
   - `viridis` for sequential maps; `RdBu_r` for diverging maps centered on zero.
   - Neutral grays for reference lines, backgrounds and de-emphasized elements.
   - No other hard-coded palettes.
7. **Sizes come from the style, not from per-notebook overrides:**
   - `apply_course_style()` for labs, solutions, audits and book pages;
   - `apply_course_style("slides")` for lecture notebooks presented with RISE (larger text for the MPS 1030 projector).
   - Do not add `rcParams.update(...)` or per-call `fontsize=` overrides except for annotations inside a plot.
8. **The same rules apply to animations** (`FuncAnimation` frames), VMD renders with overlaid text, and generated figures in slides.

Implementation:
- **One canonical file,** `shared/course_style.py`, provides:
  - `apply_course_style(context="notebook"|"slides")`;
  - `panel_letter(ax, letter)`;
  - `check_figure(fig, unitless=())`;
  - `OKABE_ITO`, `SEQUENTIAL_CMAP`, `DIVERGING_CMAP`.
- **Weekly copies** are generated by `python shared/sync_shared.py` into every `Week-NN/` folder, so each notebook imports the copy next to it (`from course_style import apply_course_style, check_figure, panel_letter`). Each copy carries a "generated — do not edit" header.
- Run `python shared/sync_shared.py --check` before committing. Do not edit weekly copies, and do not import another week's copy via `sys.path`.
- **`check_figure(fig)`** returns an empty list for a conforming figure. It flags titles, suptitles, label case, missing units (axes and colorbars) and Title Case in legends. Quantities without units that its built-in list does not recognize are passed explicitly: `check_figure(fig, unitless=["Q"])`. Run it on every figure in solutions, keys and lecture notebooks.
- **Grading (one rule for all weeks):**
  - Figure conventions are graded inside the part where the figure appears: −1 point per non-conforming figure, at most −5 per notebook.
  - Graders use `check_figure` output as the reference.
  - Week-specific content requirements (e.g. a y = x line on parity plots) stay in the weekly rubrics.
- Give students the same rules in lab instructions. Fixing AI-generated titles and labels is a small but real part of reviewing generated code.
- When reusing 2022 notebooks, strip titles and recase labels while porting.

## Conventions for the weekly threads

- Each thread delivers, for its week:
  - lecture notebook, which is also the slide deck (RISE; see "Lecture slides" below);
  - student lab notebook and a separate solutions notebook (the 2022 `-SOLUTIONS.ipynb` pattern);
  - seeded-bug "AI-audit" notebook, where applicable;
  - data files or fetch scripts;
  - grading rubric;
  - `_toc.yml` entries;
  - list of required packages.
- Put new material in `Week-NN/` folders numbered by the **2027** week. 2022 folder numbers differ; each weekly doc lists its source folders.
- Follow the figure conventions above (no titles; sentence-case axis labels with units).
- Use the units already set up in the 2022 labs (reduced LJ units with `pint` in the argon lab; OpenMM units in biomolecular labs) and state them in every notebook.
- Solutions and keys (`*-SOLUTIONS.ipynb`, `*-KEY.ipynb`, `instructor/`) are committed to the repo, as in 2022, but are never listed in `_toc.yml`, so they stay out of the student-facing book. The repo itself is browsable, so this hides solutions from casual readers rather than securing them.
- Large instructor-only outputs go in a `Week-NN/reference_runs/` folder. They are stored with Git LFS (`.gitattributes`) and skipped by default clones (`lfs.fetchexclude` in `.lfsconfig`), so students do not use up the LFS download quota. For the class, a copy also sits on ICER under `/mnt/research/BMB_961_SS27_001/`.
