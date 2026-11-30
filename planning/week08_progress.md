# Week 8 build thread — progress notes (started Nov 25, 2026)

Companion to `week08_analysis_msm.md`. Records what has been built and checked, and decisions still open.

## 1. Pentapeptide lab ported to deeptime — validated against PyEMMA

Data: mdshare pentapeptide (25 × 500 ns, 5001 frames each, 0.1 ns/frame, 94 atoms), downloaded from `ftp.imp.fu-berlin.de/pub/cmb-data/`. `mdshare` is **not** in the course environment; plan is to stage the 26 files (51 MB) in the research space plus a fetch script.

2022 lab parameters (backbone φ/ψ as cos/sin, 16 features; TICA lag 5 frames, var_cutoff 0.95 → 4 dims; k-means k = 25; MSM lag 5 frames = 0.5 ns). deeptime 0.5.0 (course env) vs PyEMMA 2.5 (separate legacy env, Python 3.9, mdtraj 1.9.9, numpy < 1.24, `PYEMMA_NJOBS=1`):

| Quantity | PyEMMA | deeptime |
|---|---|---|
| TICA timescales (ns) | 3.70, 2.76, 1.99, 1.16 | identical |
| Slowest implied timescale, lag 0.1 / 0.5 / 1 / 2 / 5 ns | 8.26 / 8.70 / 9.74 / 10.07 / 10.25 | 8.26 / 8.70 / 9.73 / 10.06 / 10.38 |
| PCCA 4-state populations | 0.004, 0.013, 0.021, 0.961 | 0.004, 0.012, 0.021, 0.963 |
| CK test max abs error, 4 sets | 0.018 | 0.021 |

Teaching points found while porting:
- **The 2022 MSM lag (0.5 ns) is before the implied-timescale plateau.** The slowest timescale rises 8.3 → 10 ns and levels off near lag 1.5–2 ns. Bayesian 95% CI at lag 0.5 ns: 6.6–17.8 ns.
- Trajectory-split VAMP-2 (lag 0.5 ns, dim 10): torsions 3.54 ± 0.06, backbone positions 3.41 ± 0.06, CA distances 1.75 ± 0.03 (only 6 features for a pentapeptide).
- PyEMMA with `dt_traj='0.1 ns'` already returns timescales in ns; multiplying by the frame time again gives a 10× error. Candidate AI-audit bug.
- deeptime API gotchas: `vamp_score(..., covariances_test=)` vs `model.score(r=2, test_model=)`; deeptime has no featurizer (use mdtraj); `util.torch.MLP(output_nonlinearity=)` takes a class, not an instance.

## 2. VAMPnet vs TICA+MSM on the pentapeptide

16 → 64 → 64 → 64 → 5 (softmax) VAMPnet, lag 0.5 ns, 40 epochs; held-out = 5 whole trajectories, 5 different splits. MSM scored with `msm.score(test_dtrajs, r=2, dim=5)`.

| | VAMPnet | TICA + k-means + MSM |
|---|---|---|
| Test VAMP-2, mean ± SD over 5 splits | 3.79 ± 0.42 | 3.84 ± 0.36 |
| Range over splits | 3.26–4.28 | 3.32–4.26 |

- The two methods are **indistinguishable**; the choice of held-out trajectories moves the score by ~1.0, far more than the method. The leaderboard must compare methods on identical splits (paired differences), or it ranks noise.
- Frame-split (leaky) validation score: 4.17, ≈ training scores (4.16–4.24) and above the trajectory-split mean 3.79. Modest inflation; in the audit, students should spot "validation ≈ training", not a dramatic jump.
- Training via `TrajectoriesDataset` + DataLoader is slow (6 trainings ≈ 9 min on a loaded machine); the lab version should pre-build lagged tensors.

## 3. Campaign-analysis template (`campaign_tools.py`, draft)

**Finding for the Week 6 runner:** OpenMM's `DCDReporter` writes `firstStep = reportInterval` into **every** DCD header (`openmm/app/dcdreporter.py`, OpenMM 8.5.2), so segment files do not record when they start. The runner must also write either a per-segment step table or a `StateDataReporter` log at the **same interval** as the DCD (each frame's absolute step). Also: the log `Time` column includes equilibration time carried in the initial state; use steps × timestep.

The loader takes frame steps from `segments.tsv` → per-segment state log → (warning) contiguity assumption; drops frames duplicated by a restart from an older checkpoint (later segment wins); reports gaps; sets `traj.time` from steps × 4 fs; keeps replicas separate. Tested on a SIGKILLed segment (1 duplicate frame dropped, step info recovered from the log) and a deleted segment (gap reported, times correct), and on a live campaign (in-progress segment read through its log).

## 4. CLN025 mock campaign (stand-in data, local RTX 3080 Ti)

5AWL, CHARMM36m (`charmm36_2024`) + CHARMM TIP3P, 0.15 M NaCl, 3432 atoms, 340 K, HMR (3 amu) 4 fs, LangevinMiddle 1/ps, MC barostat, PME 1.2 nm. Protein-only DCD every 100 ps. Replicas r1, r2 from folded; r3, r4 heat-unfolded at 500 K (CA RMSD 0.33 / 0.81 nm after re-equilibration). 30-min segments via `runForClockTime`, chained by a driver script. Force field is a stand-in until Week 6 decides.

Throughput: ~262 ns/day per replica with 4 replicas sharing the GPU (~650 ns/day for one alone).

After ~77 ns per replica: r1 folded 100% of the time; r2 (same folded start) unfolded within ~7 ns and has not refolded; r3, r4 never folded (min CA RMSD 2.2–2.3 Å). One transition in ~300 ns total — a ready-made "replicas disagree" example.

## Open decisions
- Mock campaign length (current plan 48 × 30 min ≈ 260 ns per replica; CLN025 folding time is ~0.6 µs in the DESRES runs).
- MSM lag in the pentapeptide lab: keep 0.5 ns and make the plateau a question, or move to ~1–2 ns.
- `git rm` of the 2022 Week-08 (angiotensin) files on `spring2027`, following the Week 3 pattern.
