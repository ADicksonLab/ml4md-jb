# Week 5 build notes (instructor; shared by all Week 5 build threads)

Planning source: `planning/week05_architectures.md` and `planning/00_course_context.md`.

## Decisions (Nov 25, 2026, with Josh)
- **GNN tooling:** plain PyTorch message passing first (taught line by line), then the same network
  written with `torch_geometric.nn.MessagePassing` as a comparison section. PyG compiled extensions
  (`torch_cluster`, `torch_scatter`) are NOT in the course env, so no `radius_graph`/`SchNet`; edges
  are built in plain torch (`build_edges`) and passed to PyG as `edge_index`.
- **CNN/RNN:** dropped; one context slide only (CNNs on grids: images, distance matrices, density maps;
  RNNs on sequences, superseded by transformers).
- **Protein language model:** optional ESM-2 exercise in the lab (per-residue RMSF from public mdCATH,
  precomputed embeddings in `Week-05/esm/`, built by a separate thread).
- 2022 Week-05 structure-prediction material removed from this branch (it stays on `main`; Week 9 uses it).

## Data facts (`data/aq15_w5.npz`, built by `instructor/build_w5_data.py`)
- System: (AAQAA)3, 15 residues, sequence AAQAAAAQAAAAQAA, CHARMM caps; 180 atoms, 91 heavy atoms.
  The 2022 notebook called it "AAQAA_5" — wrong. How the conformations were generated is undocumented
  (open question for Michael Feig).
- Coordinates stored in **Ångström** (`xyz_ca` (N,15,3), `xyz_heavy` (N,91,3)); centered but randomly
  oriented.
- Targets: `rgyr` Cα radius of gyration (nm); `sasa` (nm², method undocumented; = 0.646 × mdtraj
  Shrake–Rupley heavy-atom SASA); `pb` PB electrostatic solvation free energy (kcal/mol); `gb` GB
  value (kcal/mol), the physics baseline for PB.
- Frames are **time-ordered** (Rg block means drift 1.06 → 0.91 nm; helix fraction jumps at frame
  4000). Split = contiguous 200-frame blocks assigned at random (seed 961): 5600 train / 1200 val in the
  student file; 1200 hidden test frames as rotated + translated + shuffled inputs in
  `data/aq15_leaderboard_inputs.npz` (ids `LB0000…`). Labels: `instructor/aq15_leaderboard_labels.npz`
  (git-ignored; copy to the research space). Scorer: `instructor/score_leaderboard.py`.
- Caveat: `main:Week-03/aq15.*.dat` still publishes all 8000 labels, so the leaderboard relies on honesty.
- GB baseline vs PB: val RMSE 6.33 kcal/mol; hidden test RMSE 6.40, r 0.937.

## Reference code (`instructor/w5_reference.py`) — tested
- Symmetry tests (random untrained models, 64 val structures; max |Δ| in output units):
  XYZMLP fails rotation/translation/permutation (0.8, 2.4, 1.3); DistMLP passes rotation/translation
  (~1e-6), fails permutation (1.4); GNN and PyG GNN pass all (~1e-6). Plain and PyG GNN with copied
  weights agree exactly (max diff 0.0).
- **Aggregation normalization matters:** dividing the neighbour sum by a fixed constant (≈ average
  neighbour count: 14 for the full Cα graph, ~27 for heavy atoms at 8 Å) is required for stable training.
  It is still a sum, so invariance is unchanged.
- Validation RMSE benchmarks (GPU, Adam lr 2e-3, cosine schedule, batch 64, seed 0 unless noted):

  | Model | Rg (nm) | SASA (nm²) | PB (kcal/mol) |
  |---|---|---|---|
  | XYZMLP, 30 ep, 3 seeds | 0.0085 ± 0.0005 | 0.272 ± 0.003 | 9.22 ± 0.07 |
  | DistMLP, 30 ep, 3 seeds | 0.0047 ± 0.0002 | 0.197 ± 0.001 | 7.55 ± 0.00 |
  | Cα GNN, cutoff 10 Å, no norm, 30 ep, 3 seeds | 0.0651 ± 0.0006 | 0.209 ± 0.006 | 7.33 ± 0.01 |
  | Cα GNN, cutoff 40 Å (nearly full graph; max Cα–Cα distance is 44.4 Å, so use ≥ 45 Å for a true full graph), norm 14, 80 ep | 0.0029 | — | 7.19 |
  | Heavy-atom GNN, cutoff 8 Å, norm 25, 80 ep | 0.055 | — | 6.51 |
  | GB physics baseline | — | — | 6.33 |

- Teaching points that come out of these numbers:
  1. **Locality:** with a 10 Å cutoff the Cα GNN cannot learn Rg (Rg² = (1/2N²) Σ_ij d_ij² needs all
     pairs; extended (AAQAA)3 is far longer than 10 Å). Full graph fixes it. Same issue appears with
     MLIP cutoffs in Week 7.
  2. **Representation limits:** Cα-only models plateau around 7.2–7.5 kcal/mol on PB (side chains
     matter); the heavy-atom GNN approaches GB.
  3. Training curves show underfitting (train ≈ val) at 30 epochs — more epochs help.
- Timing: this build host is CPU-overloaded (load ~66), so CPU timings here are meaningless. GPU (shared
  RTX 3080 Ti): Cα GNN ~1.5 s/epoch, heavy GNN ~3 s/epoch at batch 64. **CPU timing on an ICER
  OnDemand session must be measured before class** (listed for ICER verification).

## Conventions every notebook must follow (from 00_course_context.md)
- Define every symbol with units at first use; say each equation in words; equation → code cell with the
  same variable names; small worked numerical example; check units.
- Figures: no titles; sentence-case axis labels with units, e.g. `Predicted PB solvation energy
  (kcal/mol)`, `Radius of gyration (nm)`, `Epoch`. Use `from course_style import apply_course_style`.
- Lecture = RISE deck: explicit `slideshow.slide_type` metadata on every cell; `notes` cells for speaker
  notes; animations via `FuncAnimation(...).to_jshtml()`; committed with outputs.
- Molecular views: VMD (`import vmd`) in the course kernel is preferred, but `vmd` is NOT importable in
  the local build env; such cells must be guarded and listed for ICER verification.
- Solutions are separate `*_SOLUTIONS.ipynb` files and are not in `_toc.yml`.
- AI-use log per lab; students may use AI assistants with disclosure.
- Course env interpreter (local): `/home/josh/git/ml4md-jb/environment/.pixi/envs/default/bin/python`
  (needs `KMP_AFFINITY=disabled` in this sandbox; it does not put the CWD on sys.path when run as
  `python -`). Jupyter kernel execution: use that interpreter's `jupyter nbconvert --execute`.
