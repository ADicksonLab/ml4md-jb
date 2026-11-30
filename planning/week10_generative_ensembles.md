# Week 10 — Generative models for molecular ensembles
**Tue Mar 30 / Thu Apr 1**

> Handoff document for a dedicated planning thread. Read `planning/00_course_context.md` first; it covers rooms, dates, the AI-era design principle, the ICER campaign and environment conventions.

## Role in the course
- **Builds on:** Week 4 (training), Week 5 (equivariance), Week 8 (ensembles and error bars), Week 9 (AF3 diffusion).
- **Last content week** before projects; several projects may build on it.

## Learning objectives
1. Explain the main generative-model families: VAE, normalizing flows, GAN (briefly), diffusion and flow matching. Say why diffusion and flow matching now dominate molecular structure generation.
2. Explain Boltzmann generators and why exact likelihoods allow reweighting to the true Boltzmann distribution.
3. Describe pretrained ensemble generators, in particular aSAM/aSAMt (latent diffusion conditioned on structure and temperature) and BioEmu2 (equilibrium sampling and time-lagged generation for proteins, nucleic acids and ligands), and learned collective variables (e.g. mlcolvar) as ways to accelerate or replace sampling.
4. Evaluate a generated ensemble rigorously:
   - distributional distances (JS divergence over dihedrals/TICA);
   - classifier two-sample tests;
   - physical validity (clashes, bond lengths, chirality);
   - error bars from MD replicas.

## 2022 source material

> **Note (Week 4 thread, Nov 25 2026):** the 2022 generative-models lecture, GAN lab and their 21 images were moved with `git mv` from `Week-04/` to `Week-10/` on `spring2027` so that `Week-04/` can hold the new ML-basics material. File names are unchanged (`W4_*`); image URLs inside them still point to `raw/main/Week-04/...`, which resolves while `main` is unchanged.

- `Week-10/W4_Lecture_GenerativeModels.ipynb` (66 cells): what generative models are, molecular applications, representations, normalizing flows, VAEs, GANs. Clear and reusable for the background half; add diffusion and flow matching, Boltzmann generators and emulators.
- `Week-10/W4_Lab_GenerateMolecularConformations.ipynb`:
  - A GAN on alanine dipeptide heavy-atom positions (FU Berlin `alanine-dipeptide-3x250ns-heavy-atom-positions.npz` via mdshare; `alanine-dipeptide-nowater.pdb`).
  - Evaluation uses distance distributions and Ramachandran plots.
  - The dataset and evaluation code are reusable; replace the GAN with diffusion or flow matching.

## Current tooling to verify in this thread
- **aSAM/aSAMt** (`github.com/giacomo-janson/sam2`; Janson, Jussupow & Feig, *Commun. Chem.* 2025):
  - inputs: initial PDB structure, optional temperature;
  - available weights: ATLAS, mdCATH;
  - runtime per ensemble on ICER GPUs;
  - output format.
  - Feig lab can advise directly.
- **BioEmu2** (`github.com/microsoft/bioemu2`; public preview, `v0.1.0rc0`, MIT):
  - install on ICER (Linux + NVIDIA GPU);
  - CLI `sample-equilibrium` and the Python API;
  - single-GPU runtime for the menu systems;
  - API stability before January. Pin a version.
- Precompute ensembles for all menu systems so lab time is spent on analysis.

## Math support (see audience conventions in `00_course_context.md`)
- **Probability distributions:** histograms first; then KL and JS divergence computed for two 3-bin histograms by hand before the general formula.
- **The score, as the bridge between this week and Week 2:**
  - the score is ∇ log p(x);
  - for a Boltzmann distribution p ∝ exp(−U/k_BT), the score equals −∇U/k_BT, which is the force divided by k_BT;
  - so "learning a score" is learning a force field, and diffusion sampling is Langevin dynamics with learned forces.
  Spell out each step (log of an exponential, then the gradient). It makes diffusion models concrete for this audience.
- **Noise schedules:** a sequence of pictures (a structure blurred step by step) before any equation.
- **VAE/flow likelihoods:** keep the maximum-likelihood and KL material from the 2022 lecture in optional boxes; the main path is intuition plus pictures.

## Lecture ideas (50 min)
- 15 min of background on VAEs and flows from the 2022 lecture; GANs reduced to one slide of history.
- Diffusion and flow matching from first principles. The link to Langevin dynamics from Week 2 is direct: score-based sampling is closely related to Langevin dynamics on a learned score (annealed Langevin sampling is exactly that).
- Boltzmann generators vs. emulators: exact (reweightable) vs. approximate, and where each is useful.
- Two current generators as case studies, contrasting what each is trained on and conditioned on:
  - **aSAM/aSAMt:** trained on MD (ATLAS/mdCATH), conditioned on a starting structure and temperature. Its paper benchmarks against fast-folding protein MD, the same systems as the campaign.
  - **BioEmu2:** a foundation model covering multiple molecule types, with time-lagged generation.
- How to evaluate a generated ensemble so the result is credible.

## Lab ideas (2 h)
1. **Train a small diffusion or flow-matching model on alanine dipeptide** (internal coordinates or φ/ψ first, Cartesian as an extension). Compare with the 3×250 ns MD reference: Ramachandran JS divergence, basin populations with error bars from the three MD trajectories.
   - Leaderboard: JS divergence to held-out MD.
   - Physical-validity gate: no clashes; correct L-chirality.
2. **"Turing test" for ensembles.** Train a classifier to distinguish MD from generated samples. Classifier accuracy near 50% means the two ensembles are indistinguishable. Students report this alongside JS divergence and discuss what each metric misses.
3. **aSAM and BioEmu2 vs. the team's campaign (central comparison).**
   - Using instructor-precomputed ensembles (or a short batch job), compare aSAM/aSAMt and BioEmu2 ensembles with:
     - the team's MD replicas;
     - the Lindorff-Larsen reference;
     - the student-trained model from part 1, where applicable.
   - Metrics:
     - same TICA projection as Week 8;
     - folded fraction;
     - RMSF profile;
     - JS divergence with replica-based error bars;
     - classifier two-sample test;
     - physical validity (clashes, chirality).
   - Compare the cost: GPU-minutes for the generators vs. GPU-days for the MD.
   - Judgment question: what would you use these generators for, and what would you not? Where does the MD itself fall short (force field, convergence)?
   - Optional: an aSAMt temperature series vs. the Week 3 idea of temperature-dependent structure.
4. **Optional:** reweight a flow's samples to the Boltzmann distribution (small system) to show the Boltzmann-generator idea.

## AI-audit notebook (seeded bugs)
- Evaluated against the training data instead of held-out MD.
- φ/ψ treated as non-periodic in the model or the JS histogram (wrap-around at ±180°).
- Generated Cartesian structures include D-amino acids (chirality not checked).
- Noise schedule or timestep mismatch between training and sampling.

## Prediction prompts
- "Which basin will your model under-populate, and why?"

## Deliverables and grading
- Model + evaluation table (JS, classifier test, validity) with error bars.
- Emulator vs. campaign comparison with judgment answer.
- AI-audit findings.

## Build tasks for this thread
- [ ] Extend the lecture (keep VAE/flow background; add diffusion and flow matching, Boltzmann generators, emulators, evaluation).
- [ ] Build the diffusion/flow-matching scaffold on the 2022 alanine dipeptide data; check that it trains in lab time.
- [ ] Install and pin aSAM and BioEmu2 on ICER; precompute ensembles for all menu systems; record runtimes.
- [ ] Classifier two-sample test helper.
- [ ] AI-audit notebook, solutions, rubric.

## Status (Week 10 thread, Nov 25 2026)

**Decisions**
- Lab part 1 model: **flow matching on the (φ, ψ) torus is the main path**; a DDPM on the (cos, sin) embedding is supplied as an optional comparison (Part 5a).
- Train/test split: first 125 ns of each FU Berlin trajectory = training; last 125 ns = three held-out replicas, which give every error bar (mean ± SEM, n = 3).
- Basins (degrees): α_L φ ≥ 0; α_R φ < 0 and −120 ≤ ψ < 80; β/PPII the rest (ψ boundaries at MD density minima).
- Validity gate (Cartesian): clash if heavy atoms ≥ 3 bonds apart are < 0.22 nm (MD minimum 0.252 nm); bond within 0.02 nm of MD mean; chirality volume at Cα ((N−Cα)×(C−Cα))·(Cβ−Cα) > 0 for L. MD held-out frames: 100% valid.

**Built (in `Week-10/`, not yet committed)**
- `w10_tools.py` — data fetch/load (FU Berlin, CC BY 4.0), periodic Ramachandran histogram, JS divergence (bits), JS to replicas with SEM, basin populations/table, classifier two-sample test (gradient boosting on cos/sin features), validity report, Ramachandran free-energy plot (course figure conventions).
- `W10_Lab_GenerativeEnsembles.ipynb` (student) and `instructor/W10_Lab_GenerativeEnsembles_SOLUTIONS.ipynb`, both generated by `instructor/build_lab_notebook.py` (edit the builder, not the notebooks). Parts: 0 MD reference and error bars; 1 3-bin KL/JS by hand, periodicity, MD noise floor; 2 flow matching (fill-in `interpolate`, `fm_loss`, `sample`, with tests and a prediction prompt); 3 evaluation + classifier "Turing test" + two fake models (independent φ/ψ; memorizer) for "what each metric misses"; 4 leaderboard; 5 optional DDPM and Cartesian flow matching with the validity gate; 6 placeholder for aSAM/BioEmu2 vs campaign.
- `instructor/w10_reference.py` — reference FM-on-torus and DDPM models.
- `data/` — dihedrals (6 MB) and PDB; the 90 MB heavy-atom positions file is gitignored and fetched on demand.

**Measured (local course environment, 4 CPU threads, no GPU)**
- Whole solutions notebook incl. optional parts: 1 min 52 s.
- MD noise floor (one training half, 50k frames, vs held-out): JS 0.0057–0.0120 bits; classifier 0.517 ± 0.004 (not 0.5: 125 ns halves differ, mainly in α_L).
- MD α_L population by replica 0.025 / 0.026 / 0.045 → 0.032 ± 0.006 (≈20% relative error).
- Flow matching: 3000 steps, 8 s → JS 0.020, classifier 0.531; 10k steps + 200 Euler steps, 19 s → 0.0097; 20k steps, width 256, 88 s → 0.0070 (at the floor). DDPM 3000 steps: JS 0.0104, classifier 0.506, sampling 9 s.
- Fake models: independent φ/ψ JS 0.047, classifier 0.558; memorizer JS 0.0057, classifier 0.505 (every metric passes it).
- Cartesian FM (aligned, 10k steps, ~50 s): JS 0.018, 98.7% valid, 0 D-alanine. Same with SO(3) augmentation: JS 0.175, 55% valid. With **O(3)** augmentation (`ortho_group` instead of `special_ortho_group`): **50% D-alanine** — candidate seeded bug for the AI audit.

**Notes**
- *(Resolved Nov 25 in `shared/course_style.py`:)* `check_figure` no longer flags Greek-symbol labels ("φ (degrees)") or dimensionless counts ("Training step").
- nbclient cannot start a kernel in the planning sandbox; the solutions were verified by running all code cells in order as a script.

**Still to do**
- [ ] Lab Part 6: install/pin aSAM (pin `sam2` commit) and BioEmu2; generate ensembles for the menu systems (chignolin first, locally on GPU to time it, then ICER); TICA/folded fraction/RMSF comparison with campaign fallback trajectories and the Lindorff-Larsen reference.
- [ ] Lecture: extend `W4_Lecture_GenerativeModels.ipynb` into a 2027 RISE deck (diffusion/flow matching, score = force/k_BT, Boltzmann generators vs emulators, aSAM/BioEmu2, evaluation); fix image URLs (`raw/main/Week-04/...`).
- [ ] AI-audit notebook (training-set evaluation; non-periodic φ/ψ; O(3) augmentation → D-amino acids; noise-schedule/timestep mismatch), key, rubric.
- [ ] Leaderboard: scoring script; decide whether held-out halves stay public (data is public on mdshare, so submissions are re-run by instructors).
- [ ] `_toc.yml`: Week 10 entries (the "Week 04" caption still lists the 2022 generative notebooks now in `Week-10/`).
- [ ] Optional lab item: reweighting a flow's samples to the Boltzmann distribution.

## Figure harmonization (course-wide pass, Nov 25)
Follow "Figure conventions" in `00_course_context.md`. The canonical helper is `shared/course_style.py`; the copy in this week's folder is generated by `python shared/sync_shared.py` (do not edit it). Lecture notebooks call `apply_course_style("slides")`; everything else calls `apply_course_style()`.
- `instructor/build_lab_notebook.py` (and the generated lab and SOLUTIONS) put `../Week-03` on `sys.path` to import `course_style`. Remove that; `Week-10/course_style.py` now exists.
- The checker false positives noted earlier in this document are fixed: symbol-first labels (`φ (degrees)`) and counts (`Training step`) now pass.
- The 2022 GAN lab moved into `Week-10/` still has five plot titles. Retire it, or strip the titles if any part is kept.
