"""Build the Week 5 lab notebook (student) and its solutions from ONE source.

Usage (from Week-05/):
    python instructor/build_W5_Lab_Architectures.py              # student  -> W5_Lab_Architectures.ipynb
    python instructor/build_W5_Lab_Architectures.py --solutions  # solutions -> W5_Lab_Architectures_SOLUTIONS.ipynb
    # execute the solutions notebook (it writes instructor/W5_Lab_Architectures_numbers.json):
    KMP_AFFINITY=disabled <env>/bin/jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=3600 W5_Lab_Architectures_SOLUTIONS.ipynb
    # where kernels cannot open sockets (the Nov 2026 build host), execute in-process instead:
    python instructor/build_W5_Lab_Architectures.py --execute [notebook]
    python instructor/build_W5_Lab_Architectures.py --fill       # put executed numbers into the answer text

Why the --fill step: model answers quote real numbers. Solution code cells call record(key, value),
which stores each number in instructor/W5_Lab_Architectures_numbers.json; markdown answer cells
contain placeholders @@key:format@@ that --fill replaces in the EXECUTED notebook (no re-run, so the
text always matches the outputs above it). --fill fails loudly if any placeholder has no number.

Cell helpers:
  md(text)                 markdown, both versions
  md2(student, solution)   markdown that differs
  code(src)                code, both versions (lines containing 'record(' are dropped for students)
  code2(student, solution) code that differs
Model/test/training definitions are copied from instructor/w5_reference.py (tested source).
"""
import json
import os
import re
import sys
from textwrap import dedent

import nbformat as nbf

SOL = "--solutions" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)
OUT = os.path.join(WEEK, "W5_Lab_Architectures_SOLUTIONS.ipynb" if SOL else "W5_Lab_Architectures.ipynb")
NUMBERS = os.path.join(HERE, "W5_Lab_Architectures_numbers.json")

cells = []


def _clean(s):
    return dedent(s).strip("\n")


def md(text):
    cells.append(nbf.v4.new_markdown_cell(_clean(text)))


def md2(student, solution):
    md(solution if SOL else student)


def code(src):
    s = _clean(src)
    if not SOL:
        s = "\n".join(l for l in s.split("\n") if "record(" not in l)
    cells.append(nbf.v4.new_code_cell(s))


def code2(student, solution):
    cells.append(nbf.v4.new_code_cell(_clean(solution if SOL else student)))


ANSWER = "**Your answer:** _write here (a few sentences)._"
PREDICT = "**Your prediction (write it BEFORE running the next cells):** _write here._"


def fill():
    path = os.path.join(WEEK, "W5_Lab_Architectures_SOLUTIONS.ipynb")
    nb = nbf.read(path, as_version=4)
    nums = json.load(open(NUMBERS))
    missing = set()

    def rep(m):
        key, fmt = m.group(1), m.group(2)
        if key not in nums:
            missing.add(key)
            return m.group(0)
        return format(nums[key], fmt)

    for c in nb.cells:
        if c.cell_type == "markdown":
            c.source = re.sub(r"@@([A-Za-z0-9_]+):([^@]*)@@", rep, c.source)
    if missing:
        sys.exit(f"--fill: no recorded number for {sorted(missing)}")
    nbf.write(nb, path)
    print(f"filled {path}")


def execute_inprocess(path):
    """Execute a notebook in an in-process IPython kernel (no ZMQ sockets).

    Only needed where the sandbox forbids the sockets `jupyter nbconvert --execute` uses (the
    Nov 2026 build host). Same approach as build_W5_Lecture_Architectures.py. On ICER or a laptop
    use the nbconvert command in the module docstring instead.
    """
    import time
    from queue import Empty

    from ipykernel.inprocess.manager import InProcessKernelManager

    nbk = nbf.read(path, as_version=4)
    os.chdir(os.path.dirname(path))
    sys.path.insert(0, os.path.dirname(path))
    km = InProcessKernelManager()
    km.start_kernel()
    kc = km.client()
    kc.start_channels()

    def run(src):
        msg_id = kc.execute(src)
        outputs, count, error = [], None, False
        while True:
            try:
                msg = kc.get_iopub_msg(timeout=1)
            except Empty:
                continue
            if msg["parent_header"].get("msg_id") != msg_id and msg["msg_type"] != "stream":
                continue
            t = msg["msg_type"]
            if t == "status" and msg["content"]["execution_state"] == "idle":
                break
            if t == "execute_input":
                count = msg["content"]["execution_count"]
            elif t == "clear_output":
                outputs = []
            elif t in ("stream", "display_data", "execute_result", "error"):
                out = nbf.v4.output_from_msg(msg)
                if t == "stream" and outputs and outputs[-1].get("output_type") == "stream" \
                        and outputs[-1]["name"] == out["name"]:
                    outputs[-1]["text"] += out["text"]
                else:
                    outputs.append(out)
                error |= t == "error"
        return outputs, count, error

    run("%matplotlib inline")
    t0 = time.time()
    for k, cell in enumerate(nbk.cells):
        if cell.cell_type != "code":
            continue
        t1 = time.time()
        cell.outputs, cell.execution_count, err = run(cell.source)
        print(f"cell {k:3d}: {time.time() - t1:6.1f} s", flush=True)
        if err:
            nbf.write(nbk, path)
            raise RuntimeError(f"cell {k} failed:\n{cell.source[:300]}\n{cell.outputs[-1]}")
    kc.stop_channels()
    km.shutdown_kernel()
    nbf.write(nbk, path)
    print(f"executed {path} in {time.time() - t0:.0f} s (in-process kernel)")


if "--fill" in sys.argv:
    fill()
    sys.exit(0)
if "--execute" in sys.argv:
    i = sys.argv.index("--execute")
    execute_inprocess(os.path.abspath(sys.argv[i + 1]) if len(sys.argv) > i + 1
                      else os.path.join(WEEK, "W5_Lab_Architectures_SOLUTIONS.ipynb"))
    sys.exit(0)

# =============================================================================================
# Title and setup
# =============================================================================================
md2(r"""
# Week 5 Lab: Architectures for molecules — invariance tests, message passing, property prediction

**BMB 961, Machine Learning for Molecular Dynamics — Thursday Feb 18, 2027 (2 h)**

**Student name:** _YOUR NAME HERE_

In this lab you will:
1. write **unit tests** that check whether a model is invariant to rotation, translation and
   permutation of atoms, and run them on three models (**graded, required**);
2. follow one **message-passing** step of a graph neural network (GNN) line by line;
3. train an xyz-coordinate MLP, a distance-matrix MLP and a GNN to predict three properties of a
   peptide, compare them with a physics baseline, and submit a **leaderboard** prediction;
4. compare our plain-PyTorch GNN with the same network written in PyTorch Geometric;
5. **break the model**: find inputs where it is badly wrong, and explain why;
6. (optional) predict per-residue flexibility from a protein language model.

Work in an ICER OnDemand Jupyter session (CPU is enough) with the course kernel. The training runs
in this notebook use **one random seed** and few epochs so that they fit in class. Error bars over
seeds come from a batch job (`W5_train_seeds.sbatch`) that you submit to an ICER GPU in Part 3.

**AI assistants** are allowed. Record what you used them for in the AI-use log at the end; you are
responsible for every line you submit.
""", r"""
# Week 5 Lab: Architectures for molecules — SOLUTIONS

**Instructor copy. Not for the student-facing book.**

This notebook is the student lab with every TODO completed and a model answer for every prompt.
All numbers quoted in the answers come from the executed cells of this notebook (they are filled
in from `instructor/W5_Lab_Architectures_numbers.json`, which the cells write). It was executed
on the instructors' local workstation (NVIDIA RTX 3080 Ti, shared), **not on ICER**; the multi-seed
table was likewise produced by running `W5_train_seeds.py` locally.
""")

md(r"""
## 0. Setup and data

Run the next cell first. It loads the libraries, applies the course figure style and picks the
device: `cuda` (a GPU) if one is available, otherwise `cpu`. An OnDemand CPU session prints `cpu`;
that is expected.
""")

code(r"""
import json
import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from course_style import apply_course_style

apply_course_style()
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"PyTorch {torch.__version__}; device: {device}"
      + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))
DATA = "data/aq15_w5.npz"
NOTEBOOK_START = time.time()
""")

if SOL:
    code(r"""
    # Instructor only: record(key, value) stores numbers quoted in the model answers.
    NUMBERS_FILE = "instructor/W5_Lab_Architectures_numbers.json"
    NUM = {}

    def record(key, value):
        NUM[key] = value if isinstance(value, str) else float(value)
        with open(NUMBERS_FILE, "w") as fh:
            json.dump(NUM, fh, indent=1)
    """)

md(r"""
### 0.1 The system: (AAQAA)$_3$

The data are 8000 conformations of the 15-residue peptide **(AAQAA)$_3$**, sequence
`AAQAAAAQAAAAQAA` (A = alanine, Q = glutamine), with CHARMM N- and C-terminal caps: 180 atoms
including hydrogens, 91 heavy atoms. Peptides of this family are classic test cases for helix
formation. (The 2022 version of this lab called the peptide "AAQAA$_5$"; that label was wrong.
How the 2022 conformations were generated is not documented; we are asking.)

For each conformation we have four numbers, our **targets**:

| Key | Quantity | Units |
|---|---|---|
| `rgyr` | radius of gyration $R_g$ of the 15 C$\alpha$ atoms: the root-mean-square distance of the atoms from their centre | nm |
| `sasa` | solvent-accessible surface area (SASA) of the peptide | nm$^2$ |
| `pb` | electrostatic solvation free energy from a Poisson–Boltzmann (PB) calculation | kcal/mol |
| `gb` | the same quantity from the cheaper generalized Born (GB) approximation | kcal/mol |

`pb` is the expensive "true" answer we try to predict; `gb` is a **physics baseline**: if our
neural network cannot beat GB, it is not useful for PB. (The SASA method is not documented; the
values equal 0.646 × the mdtraj Shrake–Rupley heavy-atom SASA — from the Week 5 build notes.)

The inputs are coordinates in **Å** (ångström; 1 nm = 10 Å):
- `xyz_ca`: C$\alpha$ coordinates, shape (frames, 15, 3);
- `xyz_heavy`: heavy-atom coordinates, shape (frames, 91, 3).

Each structure is centred at the origin but randomly oriented.
""")

code(r"""
d = np.load(DATA)
print("arrays:", d.files)
print("xyz_ca   ", d["xyz_ca"].shape, "Å")
print("xyz_heavy", d["xyz_heavy"].shape, "Å")
print("sequence ", "-".join(d["res_names"]))
for s in ["train", "val"]:
    m = d["split"] == s
    print(f"{s:5s}: {m.sum():5d} frames in {len(np.unique(d['block'][m]))} blocks of 200")
for k, u in [("rgyr", "nm"), ("sasa", "nm²"), ("pb", "kcal/mol"), ("gb", "kcal/mol")]:
    print(f"{k:4s}: {d[k].min():8.2f} to {d[k].max():8.2f} {u}")
record("n_train", (d["split"] == "train").sum())
record("n_val", (d["split"] == "val").sum())
record("rg_train_min", d["rgyr"][d["split"] == "train"].min())
record("rg_train_max", d["rgyr"][d["split"] == "train"].max())
""")

md(r"""
### 0.2 The frames are in time order: why we split by blocks

The 8000 frames come from simulations and are stored **in time order**. Consecutive frames can be
similar, and the peptide drifts slowly (for example, it becomes more helical part-way through).
In Week 4 we saw that a random train/validation split of time-correlated data **leaks**: the
model is validated on near-copies of training frames and looks better than it is.

The split here is therefore by **blocks**: the frames were cut into contiguous blocks of 200, and
whole blocks were assigned at random to training, validation or the hidden test set (used for the
leaderboard; its labels are not in your file). The figure shows $R_g$ against frame number,
coloured by split; the gaps are the hidden test blocks.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [3, 1]})
for s, c in [("train", "C0"), ("val", "C1")]:
    m = d["split"] == s
    axes[0].plot(d["frame"][m], d["rgyr"][m], ".", ms=2, color=c, label=s.replace("val", "validation").capitalize())
    axes[1].hist(d["rgyr"][m], bins=40, color=c, alpha=0.6, density=True)
axes[0].set_xlabel("Frame number")
axes[0].set_ylabel("Radius of gyration (nm)")
axes[0].legend(markerscale=6)
axes[1].set_xlabel("Radius of gyration (nm)")
axes[1].set_ylabel("Probability density (1/nm)")
fig.tight_layout()
plt.show()
""")

md(r"""
How strongly are neighbouring frames correlated? The **autocorrelation at lag $k$** is the
correlation coefficient between a target at frame $t$ and at frame $t+k$:

$$C(k) = \mathrm{corr}\big(y_t,\; y_{t+k}\big),$$

where $y_t$ is the target value (here $R_g$ in nm or PB in kcal/mol) at frame $t$ and $C(k)$ is
dimensionless, between −1 and 1. In words: $C(k)$ near 1 means a frame tells you almost exactly
what the frame $k$ steps later looks like; $C(k)$ near 0 means it tells you nothing. The code
uses only pairs of frames that are both in your file (the hidden test frames leave gaps).
""")

code(r"""
def autocorr(y, frame, k):
    # pairs (t, t+k) present in the file: frame numbers that differ by exactly k
    pos = {f: n for n, f in enumerate(frame)}
    pairs = [(pos[f], pos[f + k]) for f in frame if f + k in pos]
    a, b = np.array(pairs).T
    return np.corrcoef(y[a], y[b])[0, 1]

for key in ["rgyr", "pb"]:
    C = {k: autocorr(d[key], d["frame"], k) for k in (1, 10, 100, 1000)}
    print(key, "  ".join(f"C({k}) = {c:.2f}" for k, c in C.items()))
    record(f"acf1_{key}", C[1])
    record(f"acf1000_{key}", C[1000])
""")

md(r"""
We will measure how much the split choice matters in Part 3 (section 3.1), once we have a
training function.

### 0.3 Look at the molecule: a compact and an extended conformation

The cell below picks the training frames with the smallest and the largest $R_g$, writes their
heavy atoms to PDB files and renders them with VMD (`import vmd`, available in the course kernel
on ICER). If VMD is not available, it says so and draws the C$\alpha$ traces with matplotlib
instead.
""")

code(r"""
import mdtraj as md

m_tr = np.where(d["split"] == "train")[0]
i_compact = m_tr[np.argmin(d["rgyr"][m_tr])]
i_extended = m_tr[np.argmax(d["rgyr"][m_tr])]
print(f"compact : frame {d['frame'][i_compact]}, Rg = {d['rgyr'][i_compact]:.2f} nm")
print(f"extended: frame {d['frame'][i_extended]}, Rg = {d['rgyr'][i_extended]:.2f} nm")

full = md.load("data/aq15.solute.pdb")
heavy_top = full.topology.subset(full.topology.select("not element H"))
pdb_files = {}
for name, i in [("compact", i_compact), ("extended", i_extended)]:
    fn = f"W5_Lab_Architectures_{name}.pdb"
    md.Trajectory(d["xyz_heavy"][i][None] / 10.0, heavy_top).save_pdb(fn)  # mdtraj uses nm
    pdb_files[name] = fn

try:
    import vmd
    from IPython.display import Image, display
    from PIL import Image as PILImage
    for name, fn in pdb_files.items():
        vmd.evaltcl("mol delete all")
        vmd.evaltcl(f"mol new {fn} type pdb waitfor all")
        vmd.evaltcl("mol modstyle 0 top NewCartoon")
        vmd.evaltcl("mol modcolor 0 top Structure")
        vmd.evaltcl("mol addrep top")
        vmd.evaltcl("mol modstyle 1 top Licorice 0.2")
        vmd.evaltcl("mol modselect 1 top sidechain or name CA")
        vmd.evaltcl("display resetview")
        vmd.evaltcl("color Display Background white")
        vmd.evaltcl(f"render snapshot W5_Lab_Architectures_{name}.tga")
        PILImage.open(f"W5_Lab_Architectures_{name}.tga").save(f"W5_Lab_Architectures_{name}.png")
        print(name)
        display(Image(f"W5_Lab_Architectures_{name}.png", width=400))
except ImportError:
    print("VMD (import vmd) is not available in this kernel; on ICER use the course kernel. "
          "Showing C-alpha traces with matplotlib instead.")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)
    for ax, (name, i), letter in zip(axes, [("compact", i_compact), ("extended", i_extended)], "ab"):
        x = d["xyz_ca"][i]
        ax.plot(x[:, 0], x[:, 1], "o-")
        ax.set_aspect("equal")
        ax.set_xlabel("x (Å)")
        ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontweight="bold")
    axes[0].set_ylabel("y (Å)")
    fig.tight_layout()
    plt.show()
    print(f"a, compact conformation, Rg = {d['rgyr'][i_compact]:.2f} nm; "
          f"b, extended conformation, Rg = {d['rgyr'][i_extended]:.2f} nm "
          "(Cα trace projected on the x-y plane)")
except Exception as err:   # VMD present but rendering failed (e.g. no OpenGL context)
    print("VMD is installed but rendering failed:", repr(err))
""")

# =============================================================================================
# Part 1: invariance tests
# =============================================================================================
md(r"""
## Part 1 — Invariance unit tests (graded, required)

A molecular property such as $R_g$ or a solvation energy does **not change** when we rotate the
molecule, move it, or renumber its atoms. A model that predicts such a property should behave the
same way. We say the model is **invariant** to these operations. In this part you write tests that
check this, and run them on three models.

**Notation.** A structure has $N$ atoms with positions $\mathbf{r}_1, \dots, \mathbf{r}_N$; each
$\mathbf{r}_i = (x_i, y_i, z_i)$ is in Å. A model is a function $f$ that takes the positions (and
the residue types) and returns one number $y = f(\mathbf{r}_1, \dots, \mathbf{r}_N)$, in the units
of the target.

The three operations:

| Operation | What happens to the coordinates | Symbol |
|---|---|---|
| rotation | $\mathbf{r}_i' = R\,\mathbf{r}_i$ for every atom | $R$: a 3×3 rotation matrix (dimensionless) |
| translation | $\mathbf{r}_i' = \mathbf{r}_i + \mathbf{t}$ for every atom | $\mathbf{t}$: a shift vector, Å |
| permutation | atom $i$ gets the label $\pi(i)$; coordinates and residue types are reordered together | $\pi$: a reordering of $1 \dots N$ |

**Invariance** to rotation means

$$f(R\mathbf{r}_1, \dots, R\mathbf{r}_N) = f(\mathbf{r}_1, \dots, \mathbf{r}_N)\quad\text{for every rotation } R.$$

In words: rotating the whole molecule leaves the predicted number unchanged. Translation and
permutation invariance are written the same way.

**In code.** A batch of structures is a tensor `x` of shape (B, N, 3): B structures, N atoms, 3
coordinates, each row one atom. With atoms stored as rows, $\mathbf{r}_i' = R\,\mathbf{r}_i$ for
all atoms at once is `x @ R.T` (`@` is matrix multiplication, `.T` the transpose). A test measures

$$\Delta = \max_{b}\, \big| f(\text{transformed structure } b) - f(\text{structure } b) \big|,$$

the largest change in output over the B structures, in output units. Computers round numbers
(32-bit floats keep about 7 significant digits), so an invariant model gives $\Delta \approx 10^{-6}$,
not exactly 0. We call a test passed when $\Delta$ is below a tolerance `tol` = $10^{-3}$.

**Worked example.** Two C$\alpha$ atoms 3.8 Å apart, rotated by 90° about the $z$ axis. The
rotation matrix for an angle $\theta$ about $z$ is

$$R_z(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta & 0\\ \sin\theta & \cos\theta & 0\\ 0 & 0 & 1\end{pmatrix}.$$

For $\theta$ = 90°, $\cos\theta = 0$ and $\sin\theta = 1$, so the atom at (3.8, 0, 0) moves to
(0, 3.8, 0). The coordinates change; the distance does not.
""")

code(r"""
theta = math.radians(90.0)
R_z = torch.tensor([[math.cos(theta), -math.sin(theta), 0.0],
                    [math.sin(theta),  math.cos(theta), 0.0],
                    [0.0,              0.0,             1.0]])
x_two = torch.tensor([[0.0, 0.0, 0.0],
                      [3.8, 0.0, 0.0]])          # Å, one atom per row
x_two_rot = x_two @ R_z.T
print("rotated coordinates (Å):\n", x_two_rot.round(decimals=4))
print("distance before:", round(torch.linalg.norm(x_two[1] - x_two[0]).item(), 4), "Å")
print("distance after: ", round(torch.linalg.norm(x_two_rot[1] - x_two_rot[0]).item(), 4), "Å")
""")

md(r"""
### 1.1 The three models

All three models take `x` (B, 15, 3) in Å and residue types `z` (B, 15), with 0 = ALA and 1 = GLN,
and return one number per structure. They are copied from the course reference code so that you
can read every line.

- **`XYZMLP`** flattens the 45 coordinates and the residue types into one long vector and feeds it
  to a multilayer perceptron (MLP, Week 4).
- **`DistMLP`** computes the 105 distances $d_{ij} = |\mathbf{r}_i - \mathbf{r}_j|$ between all
  pairs $i<j$ (the upper triangle of the distance matrix) and feeds those to an MLP.
- **`GNN`** is a message-passing graph neural network (lecture, and Part 2 below). Atoms are nodes;
  pairs closer than a **cutoff** $r_c$ (Å) are edges.

`build_edges` and `rbf` are helper functions of the GNN; Part 2 goes through them line by line.
""")

code(r'''
RES_INDEX = {"ALA": 0, "GLN": 1}


def load_aq15(path, target, split):
    """Return x (B,N,3) Angstrom, z (B,N), y (B,) for one split of data/aq15_w5.npz."""
    d = np.load(path)
    m = d["split"] == split
    x = torch.tensor(d["xyz_ca"][m], dtype=torch.float32)
    z = torch.tensor([RES_INDEX[r] for r in d["res_names"]]).expand(int(m.sum()), -1).clone()
    y = torch.tensor(d[target][m], dtype=torch.float32)
    return x, z, y


def mlp(n_in, n_hidden, n_out, n_layers=2):
    """Linear -> SiLU -> ... -> Linear."""
    layers, n = [], n_in
    for _ in range(n_layers):
        layers += [nn.Linear(n, n_hidden), nn.SiLU()]
        n = n_hidden
    layers.append(nn.Linear(n, n_out))
    return nn.Sequential(*layers)


class XYZMLP(nn.Module):
    """Raw Cartesian coordinates, flattened."""

    def __init__(self, n_atoms=15, n_hidden=128):
        super().__init__()
        self.net = mlp(3 * n_atoms + 2 * n_atoms, n_hidden, 1)

    def forward(self, x, z):
        onehot = nn.functional.one_hot(z, 2).float()
        return self.net(torch.cat([x.flatten(1), onehot.flatten(1)], 1)).squeeze(-1)


class DistMLP(nn.Module):
    """Upper triangle of the distance matrix (105 distances for 15 atoms)."""

    def __init__(self, n_atoms=15, n_hidden=128):
        super().__init__()
        self.register_buffer("iu", torch.triu_indices(n_atoms, n_atoms, offset=1))
        self.net = mlp(self.iu.shape[1] + 2 * n_atoms, n_hidden, 1)

    def forward(self, x, z):
        d = torch.cdist(x, x)[:, self.iu[0], self.iu[1]]
        onehot = nn.functional.one_hot(z, 2).float()
        return self.net(torch.cat([d, onehot.flatten(1)], 1)).squeeze(-1)


def build_edges(x, cutoff):
    """All ordered pairs (i, j), i != j, with |r_i - r_j| < cutoff, over a batch.

    Atoms are numbered globally: atom a of molecule b has index b*N + a.
    Returns src (j, sender), dst (i, receiver), d_ij (Angstrom).
    """
    B, N, _ = x.shape
    d = torch.cdist(x, x)                                  # (B, N, N)
    mask = (d < cutoff) & ~torch.eye(N, dtype=torch.bool, device=x.device)
    b, i, j = mask.nonzero(as_tuple=True)
    return b * N + j, b * N + i, d[b, i, j]


def rbf(d, cutoff, n_rbf=16):
    """Gaussian radial basis of the distance, times a smooth cosine cutoff."""
    mu = torch.linspace(0.0, cutoff, n_rbf, device=d.device)
    gamma = (n_rbf / cutoff) ** 2
    fcut = 0.5 * (torch.cos(math.pi * d / cutoff) + 1.0)
    return torch.exp(-gamma * (d[:, None] - mu) ** 2) * fcut[:, None]


class GNN(nn.Module):
    """Invariant message-passing network, plain PyTorch.

    h_i^(0) = embedding of residue type
    m_ij    = phi_m( [h_i, h_j, rbf(d_ij)] )            message from j to i
    h_i     <- h_i + phi_h( [h_i, sum_j m_ij] )           update
    y       = phi_out( sum_i h_i )                        readout (sum -> permutation-invariant)
    """

    def __init__(self, n_hidden=64, n_layers=3, cutoff=10.0, n_rbf=16, n_types=2, avg_neighbors=1.0):
        super().__init__()
        self.cutoff, self.n_rbf = cutoff, n_rbf
        self.avg_neighbors = avg_neighbors   # fixed constant: sum / constant is still a sum
        self.embed = nn.Embedding(n_types, n_hidden)
        self.msg = nn.ModuleList(mlp(2 * n_hidden + n_rbf, n_hidden, n_hidden, 1)
                                 for _ in range(n_layers))
        self.upd = nn.ModuleList(mlp(2 * n_hidden, n_hidden, n_hidden, 1)
                                 for _ in range(n_layers))
        self.out = mlp(n_hidden, n_hidden, 1, 1)

    def forward(self, x, z):
        B, N, _ = x.shape
        h = self.embed(z).reshape(B * N, -1)
        src, dst, d = build_edges(x, self.cutoff)
        e = rbf(d, self.cutoff, self.n_rbf)
        for msg, upd in zip(self.msg, self.upd):
            m = msg(torch.cat([h[dst], h[src], e], 1))
            agg = torch.zeros_like(h).index_add_(0, dst, m) / self.avg_neighbors  # sum over j
            h = h + upd(torch.cat([h, agg], 1))
        return self.out(h.reshape(B, N, -1).sum(1)).squeeze(-1)


def random_rotation(generator=None):
    """Uniform random 3x3 rotation matrix (QR of a Gaussian matrix, det fixed to +1)."""
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=generator))
    q = q * torch.sign(torch.diagonal(r))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q
''')

md(r"""
`random_rotation()` returns a random rotation matrix $R$. Check that it really is one: a rotation
matrix satisfies $R^{\mathsf T} R = I$ (it preserves lengths) and $\det R = +1$ (it is not a
mirror image).
""")

code(r"""
R = random_rotation()
print("R^T R =\n", (R.T @ R).round(decimals=5))
print("det R =", round(torch.det(R).item(), 5))
""")

md(r"""
### 1.2 Write the tests

Complete the three functions below. Each takes a model, a batch `x` (B, N, 3) in Å and residue
types `z` (B, N), applies the operation `n_trials` times with random choices, and returns
`(passed, worst)`: whether the largest change `worst` (output units) is below `tol`.

Hints:
- rotation: `x @ R.T`, with `R = random_rotation().to(x.device)`;
- translation: a random shift `t` of shape (1, 1, 3), a few Å in size, added to every atom;
- permutation: `p = torch.randperm(N, device=x.device)` reorders atoms; reorder **both** `x[:, p]`
  and `z[:, p]` (renumbering atoms must not change which atom is a glutamine).

`@torch.no_grad()` switches off gradient bookkeeping (not needed for testing), and
`model.eval()` puts the model in evaluation mode.
""")

code2(r'''
@torch.no_grad()
def test_rotation(model, x, z, tol=1e-3, n_trials=5):
    """Max |f(x R^T) - f(x)| over n_trials random rotations, in the model's output units.

    Returns (passed, worst): passed is True if worst < tol.
    """
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        # TODO 1: make a random rotation matrix R on the same device as x
        # TODO 2: rotate every structure and evaluate the model on the rotated batch
        # TODO 3: update worst with the largest absolute change from y0 (use .abs().max().item())
        raise NotImplementedError("test_rotation: fill in the TODOs")
    return worst < tol, worst


@torch.no_grad()
def test_translation(model, x, z, tol=1e-3, n_trials=5):
    """Max |f(x + t) - f(x)| over n_trials random shifts t (Angstrom)."""
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        # TODO: random shift t of shape (1, 1, 3), about 10 Angstrom, added to every atom
        raise NotImplementedError("test_translation: fill in the TODOs")
    return worst < tol, worst


@torch.no_grad()
def test_permutation(model, x, z, tol=1e-3, n_trials=5):
    """Max |f(x[:, p], z[:, p]) - f(x, z)| over n_trials random atom orderings p."""
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        # TODO: random permutation p of the N atoms; reorder x AND z
        raise NotImplementedError("test_permutation: fill in the TODOs")
    return worst < tol, worst
''', r'''
@torch.no_grad()
def test_rotation(model, x, z, tol=1e-3, n_trials=5):
    """Max |f(x R^T) - f(x)| over n_trials random rotations, in the model's output units.

    Returns (passed, worst): passed is True if worst < tol.
    """
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        R = random_rotation().to(x.device)
        y_rot = model(x @ R.T, z)
        worst = max(worst, (y_rot - y0).abs().max().item())
    return worst < tol, worst


@torch.no_grad()
def test_translation(model, x, z, tol=1e-3, n_trials=5):
    """Max |f(x + t) - f(x)| over n_trials random shifts t (Angstrom)."""
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        t = 10.0 * torch.randn(1, 1, 3, device=x.device)     # Angstrom
        worst = max(worst, (model(x + t, z) - y0).abs().max().item())
    return worst < tol, worst


@torch.no_grad()
def test_permutation(model, x, z, tol=1e-3, n_trials=5):
    """Max |f(x[:, p], z[:, p]) - f(x, z)| over n_trials random atom orderings p."""
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        p = torch.randperm(x.shape[1], device=x.device)
        worst = max(worst, (model(x[:, p], z[:, p]) - y0).abs().max().item())
    return worst < tol, worst
''')

md(r"""
### 1.3 Test the tests

A test is only useful if it can fail. Before testing the neural networks, run your tests on two
functions whose answer we know:

- a **positive control**: the exact radius of gyration computed from the coordinates,
  $R_g = \sqrt{\tfrac{1}{N}\sum_i |\mathbf{r}_i - \bar{\mathbf{r}}|^2}$, where
  $\bar{\mathbf{r}} = \tfrac{1}{N}\sum_i \mathbf{r}_i$ is the centre (Å), divided by 10 to give nm.
  It is invariant to all three operations, so all three tests must pass.
- a **negative control**: "the $x$ coordinate of atom 1" (in Å). It changes under all three
  operations, so all three tests must fail.

Both are wrapped as `nn.Module`s so that they look like models to the tests.
""")

code(r"""
class ExactRg(nn.Module):
    def forward(self, x, z):
        center = x.mean(1, keepdim=True)                             # (B, 1, 3), Å
        return torch.sqrt(((x - center) ** 2).sum(-1).mean(-1)) / 10  # nm

class FirstAtomX(nn.Module):
    def forward(self, x, z):
        return x[:, 0, 0]                                             # Å

x_val, z_val, y_val = load_aq15(DATA, "rgyr", "val")
x_t, z_t = x_val[:64], z_val[:64]           # 64 validation structures for the tests
print("ExactRg vs stored rgyr: max difference",
      f"{(ExactRg()(x_val, z_val) - y_val).abs().max().item():.1e} nm")
for name, f in [("ExactRg (positive control)", ExactRg()), ("FirstAtomX (negative control)", FirstAtomX())]:
    res = [t(f, x_t, z_t) for t in (test_rotation, test_translation, test_permutation)]
    print(f"{name:30s}", "  ".join(f"{'pass' if ok else 'FAIL'} ({w:.1e})" for ok, w in res))
""")

md(r"""
**Expected:** ExactRg passes all three, FirstAtomX fails all three. If not, fix your tests before
going on.

### 1.4 Predict, then run the tests on the three models

The models below are **untrained** (random weights). Invariance is a property of the architecture,
not of training, so random weights are enough to test it.
""")

md2(r"""
**Prediction prompt.** For each model (XYZMLP, DistMLP, GNN) and each test (rotation, translation,
permutation), predict pass or fail, with a one-line reason.

""" + PREDICT, r"""
**Prediction prompt.** For each model (XYZMLP, DistMLP, GNN) and each test (rotation, translation,
permutation), predict pass or fail, with a one-line reason.

**Model answer.**
- XYZMLP fails all three: its input is the raw coordinates in a fixed atom order, so rotating,
  shifting or relabelling changes the input vector.
- DistMLP passes rotation and translation (distances do not change), but fails permutation: the
  105 distances are fed in a fixed order, so relabelling atoms shuffles the input vector.
- GNN passes all three: it sees only distances, every atom is treated by the same functions, and
  sums over neighbours and over atoms do not depend on the order of the terms.
""")

code(r"""
torch.manual_seed(0)
models = {"XYZMLP": XYZMLP(), "DistMLP": DistMLP(), "GNN": GNN()}
rows = []
for name, model in models.items():
    row = {"model": name}
    for tname, test in [("rotation", test_rotation), ("translation", test_translation),
                        ("permutation", test_permutation)]:
        ok, worst = test(model, x_t, z_t)
        row[tname] = f"{'pass' if ok else 'FAIL'} ({worst:.1e})"
        record(f"inv_{name}_{tname}", worst)
    rows.append(row)
invariance_table = pd.DataFrame(rows).set_index("model")
invariance_table        # max |change| in standardized output units in parentheses
""")

md2(r"""
**Questions (graded).**
1. Did the results match your prediction? Explain any mismatch.
2. The GNN changes by about $10^{-6}$, not exactly 0. Why is that still a pass?
3. The leaderboard structures in Part 3 are randomly rotated and translated. Which of the three
   models could you safely use for them, and why?

""" + ANSWER, r"""
**Questions (graded).**
1. Did the results match your prediction? Explain any mismatch.
2. The GNN changes by about $10^{-6}$, not exactly 0. Why is that still a pass?
3. The leaderboard structures in Part 3 are randomly rotated and translated. Which of the three
   models could you safely use for them, and why?

**Model answer.**
1. As predicted. XYZMLP changes by @@inv_XYZMLP_rotation:.2f@@ (rotation),
   @@inv_XYZMLP_translation:.2f@@ (translation) and @@inv_XYZMLP_permutation:.2f@@ (permutation);
   DistMLP passes rotation (@@inv_DistMLP_rotation:.1e@@) and translation
   (@@inv_DistMLP_translation:.1e@@) but fails permutation (@@inv_DistMLP_permutation:.2f@@);
   the GNN passes all three (largest change @@inv_GNN_rotation:.1e@@, @@inv_GNN_translation:.1e@@,
   @@inv_GNN_permutation:.1e@@). Units are standardized model outputs.
2. 32-bit floating-point numbers keep about 7 significant digits. Rotating changes the rounding of
   each coordinate and distance, so outputs agree to ~$10^{-6}$, far below the tolerance and far
   below any physically meaningful difference. A real symmetry violation is of order 0.1–1.
3. DistMLP or GNN; both are rotation- and translation-invariant. Permutation does not matter for the
   leaderboard because the atoms are always listed in the same order, but the GNN is the only one
   that would also work if they were not. XYZMLP would see shifted coordinates it never saw in
   training (training structures are centred); Part 5 measures how badly it fails.
""")

# =============================================================================================
# Part 2: message passing
# =============================================================================================
md(r"""
## Part 2 — Message passing by hand

Now we open up the GNN. We use a **4-atom toy molecule** so that every number can be printed.

**Symbols** (lecture notation):
- $\mathbf{r}_i$: position of atom $i$ (Å); $d_{ij} = |\mathbf{r}_i - \mathbf{r}_j|$: distance (Å).
- $r_c$: cutoff distance (Å). The **neighbours** of atom $i$ are
  $\mathcal{N}(i) = \{\, j \ne i : d_{ij} < r_c \,\}$.
- $\mathbf{h}_i$: the **feature vector** of atom $i$, a list of $F$ numbers (dimensionless; $F$ = 64
  in our GNN). It starts as a learned vector for the residue type and is updated layer by layer.
- $\mathbf{e}_{ij}$: a vector of $K$ numbers that describes the distance $d_{ij}$ (dimensionless).
- $\phi_m$, $\phi_h$, $\phi_\text{out}$: small MLPs with learned weights.

One message-passing layer:

$$\mathbf{m}_{ij} = \phi_m\big([\mathbf{h}_i,\, \mathbf{h}_j,\, \mathbf{e}_{ij}]\big)$$

In words: the message from atom $j$ to atom $i$ is computed from both atoms' features and their
distance ($[\cdot,\cdot]$ means "put the vectors one after the other").

$$\mathbf{a}_i = \frac{1}{n_\text{avg}} \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}$$

In words: atom $i$ adds up the messages from all its neighbours, divided by a fixed number
$n_\text{avg}$ (dimensionless, chosen once before training; Part 3 explains why).

$$\mathbf{h}_i \leftarrow \mathbf{h}_i + \phi_h\big([\mathbf{h}_i,\, \mathbf{a}_i]\big)$$

In words: each atom updates its features using what it heard. After several layers, the
prediction is

$$y = \phi_\text{out}\Big(\sum_{i=1}^{N} \mathbf{h}_i\Big),$$

in words: add up the features of all atoms and turn the total into one number.

### 2.1 Edges: who talks to whom

The toy molecule, with positions in Å:

| atom | name | residue | position (Å) |
|---|---|---|---|
| 0 | A | ALA | (0, 0, 0) |
| 1 | B | GLN | (3.8, 0, 0) |
| 2 | C | ALA | (7.6, 0, 0) |
| 3 | D | ALA | (3.8, 4.0, 0) |

With $r_c$ = 5 Å: $d_{AB}$ = 3.8 Å, $d_{BC}$ = 3.8 Å, $d_{BD}$ = 4.0 Å are inside the cutoff;
$d_{AC}$ = 7.6 Å, $d_{AD} = d_{CD} = \sqrt{3.8^2 + 4.0^2}$ ≈ 5.5 Å are outside. So the neighbour
lists are $\mathcal{N}(A) = \{B\}$, $\mathcal{N}(B) = \{A, C, D\}$, $\mathcal{N}(C) = \{B\}$,
$\mathcal{N}(D) = \{B\}$: 3 pairs, and **6 directed edges** because a message goes each way.

`build_edges` finds these with three steps: all distances (`torch.cdist`), a True/False mask of
"closer than the cutoff and not the atom itself", and the positions of the True entries
(`nonzero`). `src` is the sender $j$, `dst` the receiver $i$.
""")

code(r"""
names = ["A", "B", "C", "D"]
toy_x = torch.tensor([[[0.0, 0.0, 0.0],
                       [3.8, 0.0, 0.0],
                       [7.6, 0.0, 0.0],
                       [3.8, 4.0, 0.0]]])            # (B=1, N=4, 3), Å
toy_z = torch.tensor([[0, 1, 0, 0]])                 # ALA, GLN, ALA, ALA
src, dst, d_toy = build_edges(toy_x, cutoff=5.0)
print(f"{len(src)} directed edges")
for s, t, dd in zip(src.tolist(), dst.tolist(), d_toy.tolist()):
    print(f"  message {names[s]} -> {names[t]}   d = {dd:.2f} Å")
""")

md(r"""
### 2.2 Describing a distance with radial basis functions

A single number $d_{ij}$ is a poor input for a neural network. The GNN expands it into $K$ smooth
"bumps" (Gaussian **radial basis functions**), each centred at a distance $\mu_k$:

$$e_{ij,k} = \exp\!\big(-\gamma\,(d_{ij} - \mu_k)^2\big)\; f_c(d_{ij}), \qquad
f_c(d) = \tfrac12\Big[\cos\Big(\frac{\pi d}{r_c}\Big) + 1\Big],$$

where $\mu_k$ ($k = 1 \dots K$) are evenly spaced from 0 to $r_c$ (Å), $\gamma = (K/r_c)^2$ sets
the bump width (Å$^{-2}$, so $\gamma(d-\mu)^2$ is dimensionless), and $f_c$ (dimensionless) goes
smoothly from 1 at $d = 0$ to 0 at $d = r_c$. In words: each component says "how close is
$d_{ij}$ to $\mu_k$", and everything fades to zero at the cutoff so that an atom crossing the
cutoff does not make the prediction jump.

**Worked example.** $d$ = 3.8 Å, $r_c$ = 10 Å, $K$ = 16: the centres are 10/15 ≈ 0.667 Å apart,
$\gamma = (16/10)^2 = 2.56$ Å$^{-2}$, and $f_c(3.8) = \tfrac12[\cos(0.38\pi) + 1]$. The largest
component should be the one whose centre is nearest 3.8 Å, i.e. $\mu$ = 4.0 Å.
""")

code(r"""
d_example = torch.tensor([3.8])                       # Å
r_c, K = 10.0, 16
mu = torch.linspace(0.0, r_c, K)                      # Å
gamma = (K / r_c) ** 2                                # 1/Å²
f_c = 0.5 * (math.cos(math.pi * 3.8 / r_c) + 1.0)
e_example = rbf(d_example, r_c, K)[0]
print(f"gamma = {gamma:.2f} 1/Å², f_c(3.8 Å) = {f_c:.3f}")
print("largest component at mu =", round(mu[e_example.argmax()].item(), 2), "Å")

fig, ax = plt.subplots()
ax.bar(mu.numpy(), e_example.numpy(), width=0.5)
ax.set_xlabel("Basis-function centre, μ (Å)")
ax.set_ylabel("Feature value (dimensionless)")
plt.show()
""")

md(r"""
### 2.3 One layer, one line at a time

The cell below runs the first layer of a small GNN ($F$ = 8 features, $K$ = 4 basis functions,
$r_c$ = 5 Å) on the toy molecule, with the same lines as `GNN.forward` and the shapes printed.

- `h[dst]` and `h[src]` pick, for every edge, the features of the receiver $\mathbf{h}_i$ and of the
  sender $\mathbf{h}_j$.
- `index_add_(0, dst, m)` adds message row $k$ into row `dst[k]` of a zero matrix. That is the
  sum $\sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}$ for every atom $i$ at once.
""")

code(r"""
torch.manual_seed(0)
toy_gnn = GNN(n_hidden=8, n_layers=1, cutoff=5.0, n_rbf=4)
with torch.no_grad():
    h = toy_gnn.embed(toy_z).reshape(4, -1)                      # h_i, (4 atoms, F=8)
    e = rbf(d_toy, toy_gnn.cutoff, toy_gnn.n_rbf)                # e_ij, (6 edges, K=4)
    m = toy_gnn.msg[0](torch.cat([h[dst], h[src], e], 1))        # m_ij, (6 edges, F=8)
    agg = torch.zeros_like(h).index_add_(0, dst, m) / toy_gnn.avg_neighbors   # a_i, (4, 8)
    h_new = h + toy_gnn.upd[0](torch.cat([h, agg], 1))           # updated h_i, (4, 8)
for nm_, t in [("h", h), ("e", e), ("m", m), ("agg", agg), ("h_new", h_new)]:
    print(f"{nm_:6s} shape {tuple(t.shape)}")
print("a_B (first 4 of 8 numbers):", agg[1, :4].numpy().round(3))
""")

md(r"""
**Exercise 2.1 — check one aggregated message by hand.** Atom B (index 1) has neighbours A, C, D.
Compute $\mathbf{a}_B = \mathbf{m}_{BA} + \mathbf{m}_{BC} + \mathbf{m}_{BD}$ (here $n_\text{avg}$ = 1)
yourself and compare with `agg[1]`:
1. compute each of the three messages directly from the formula
   $\mathbf{m}_{Bj} = \phi_m([\mathbf{h}_B, \mathbf{h}_j, \mathbf{e}_{Bj}])$, using `toy_gnn.msg[0]`,
   `h[...]` and `rbf(torch.tensor([d_Bj]), 5.0, 4)[0]` with the distances from the table;
2. add them up and compare with `agg[1]` using `torch.allclose`.
""")

code2(r"""
with torch.no_grad():
    a_B = torch.zeros(8)
    for j, d_Bj in [(0, 3.8), (2, 3.8), (3, 4.0)]:      # neighbours of B and their distances (Å)
        # TODO: e_Bj = ...; m_Bj = ...; a_B += m_Bj
        pass
print("a_B by hand :", a_B[:4].numpy().round(3))
print("a_B from GNN:", agg[1, :4].numpy().round(3))
print("identical?", torch.allclose(a_B, agg[1], atol=1e-6))
""", r"""
with torch.no_grad():
    a_B = torch.zeros(8)
    for j, d_Bj in [(0, 3.8), (2, 3.8), (3, 4.0)]:      # neighbours of B and their distances (Å)
        e_Bj = rbf(torch.tensor([d_Bj]), 5.0, 4)[0]
        m_Bj = toy_gnn.msg[0](torch.cat([h[1], h[j], e_Bj]))
        a_B += m_Bj
print("a_B by hand :", a_B[:4].numpy().round(3))
print("a_B from GNN:", agg[1, :4].numpy().round(3))
print("identical?", torch.allclose(a_B, agg[1], atol=1e-6))
""")

md(r"""
**Why the sums make the GNN permutation-invariant.** Renumbering the atoms changes the order of
the rows of `h` and of the edges, but $\mathbf{m}_{BA} + \mathbf{m}_{BC} + \mathbf{m}_{BD}$ is the
same in any order, and so is the final $\sum_i \mathbf{h}_i$. The network only ever sees distances,
which is why it is also rotation- and translation-invariant. This is exactly what your Part 1 tests
confirmed.

**Exercise 2.2 — how many neighbours?** The cost of a GNN grows with the number of edges. For the
validation structures, compute the average number of neighbours per atom,
$\langle|\mathcal{N}(i)|\rangle$ = (number of directed edges) / (number of atoms), for C$\alpha$
atoms at the cutoffs listed, and plot it against the cutoff. With 15 C$\alpha$ atoms the maximum
is 14 (every other atom).
""")

code2(r"""
cutoffs = [4, 6, 8, 10, 12, 15, 20, 30, 40]          # Å
n_neigh_ca = []
for rc in cutoffs:
    # TODO: src, dst, dist = build_edges(x_val, rc); append the average number of neighbours per atom
    pass

fig, ax = plt.subplots()
ax.plot(cutoffs, n_neigh_ca, "o-")
ax.set_xlabel("Cutoff, $r_c$ (Å)")
ax.set_ylabel("Neighbours per Cα atom")
plt.show()
""", r"""
cutoffs = [4, 6, 8, 10, 12, 15, 20, 30, 40]          # Å
n_neigh_ca = []
for rc in cutoffs:
    src_v, dst_v, _ = build_edges(x_val, rc)
    n_neigh_ca.append(len(src_v) / (x_val.shape[0] * x_val.shape[1]))
for rc, n in zip(cutoffs, n_neigh_ca):
    print(f"r_c = {rc:2d} Å: {n:5.2f} neighbours per atom")
record("nn_ca_10", n_neigh_ca[cutoffs.index(10)])
record("nn_ca_40", n_neigh_ca[cutoffs.index(40)])

fig, ax = plt.subplots()
ax.plot(cutoffs, n_neigh_ca, "o-")
ax.set_xlabel("Cutoff, $r_c$ (Å)")
ax.set_ylabel("Neighbours per Cα atom")
plt.show()
""")

md2(r"""
How many neighbours does a C$\alpha$ atom have at 10 Å? At 40 Å? Is any pair of C$\alpha$ atoms in
this data set farther apart than 10 Å? (Hint: `torch.cdist(x_val, x_val).max()`.) Keep the answer;
it matters in Part 3.

""" + ANSWER, r"""
How many neighbours does a C$\alpha$ atom have at 10 Å? At 40 Å? Is any pair of C$\alpha$ atoms in
this data set farther apart than 10 Å? (Hint: `torch.cdist(x_val, x_val).max()`.) Keep the answer;
it matters in Part 3.

**Model answer.** At 10 Å an atom has on average @@nn_ca_10:.1f@@ neighbours; at 40 Å it has
@@nn_ca_40:.2f@@, i.e. the graph is essentially complete (14 = all other atoms). The largest C$\alpha$–C$\alpha$
distance in the validation set is @@dmax_val:.1f@@ Å (next cell), far beyond 10 Å, so a 10 Å graph
does not connect the two ends of an extended peptide directly.
""")

if SOL:
    code(r"""
    dmax_val = torch.cdist(x_val, x_val).max().item()
    print(f"largest Cα–Cα distance in the validation set: {dmax_val:.1f} Å")
    record("dmax_val", dmax_val)
    """)

# =============================================================================================
# Part 3: property prediction
# =============================================================================================
md(r"""
## Part 3 — Property prediction

### 3.0 The training function

`train` is the Week 4 recipe: targets are **standardized** with the training mean $\mu_y$ and
standard deviation $\sigma_y$ (so the network predicts numbers of order 1), the loss is the mean
squared error, the optimizer is Adam with learning rate $2\times10^{-3}$ and a cosine schedule,
mini-batches of 64 structures. After each epoch it records the **root-mean-square error**

$$\mathrm{RMSE} = \sqrt{\frac{1}{M}\sum_{b=1}^{M}\big(\hat y_b - y_b\big)^2},$$

where $y_b$ is the true value of structure $b$, $\hat y_b$ the prediction (converted back to real
units) and $M$ the number of structures. In words: the typical size of the error, **in the units of
the target** (nm for $R_g$, nm² for SASA, kcal/mol for PB).

`fit` wraps it: it loads a split, moves it to the device, builds the model with a fixed seed, trains
it and reports the wall time.
""")

code(r'''
def train(model, data_tr, data_va, epochs=40, lr=2e-3, batch=64, seed=0, verbose=False):
    """Standardize y with training statistics; Adam; returns history and (mean, sd)."""
    torch.manual_seed(seed)
    x, z, y = data_tr
    mu, sd = y.mean(), y.std()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(y), device=y.device)
        for k in range(0, len(y), batch):
            idx = perm[k:k + batch]
            loss = ((model(x[idx], z[idx]) - (y[idx] - mu) / sd) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        hist.append((rmse(model, data_tr, mu, sd), rmse(model, data_va, mu, sd)))
        if verbose:
            print(ep, hist[-1])
    return hist, (mu, sd)


@torch.no_grad()
def predict(model, x, z, mu, sd, batch=512):
    model.eval()
    return torch.cat([model(x[k:k + batch], z[k:k + batch]) for k in range(0, len(x), batch)]) * sd + mu


def rmse(model, data, mu, sd):
    x, z, y = data
    return torch.sqrt(((predict(model, x, z, mu, sd) - y) ** 2).mean()).item()


UNITS = {"rgyr": "nm", "sasa": "nm²", "pb": "kcal/mol"}


def fit(make_model, target, epochs, seed=0, loader=load_aq15, data=None):
    """Train make_model() on one target; data = (train, val) tuples overrides the loader."""
    if data is None:
        data = (loader(DATA, target, "train"), loader(DATA, target, "val"))
    tr = [t.to(device) for t in data[0]]
    va = [t.to(device) for t in data[1]]
    torch.manual_seed(seed)
    model = make_model().to(device)
    t0 = time.time()
    hist, (mu, sd) = train(model, tr, va, epochs=epochs, seed=seed)
    wall = time.time() - t0
    print(f"  {target:4s}: train RMSE {hist[-1][0]:.4f}, val RMSE {hist[-1][1]:.4f} {UNITS[target]}"
          f"  ({epochs} epochs, {wall:.0f} s on {device})")
    return dict(model=model, hist=hist, mu=mu, sd=sd, val=va, wall=wall)
''')

md(r"""
**Epoch budget.** `EPOCHS` below is the number of passes over the training set for every in-class
run. Keep it at 30 so that your numbers are comparable with the batch-job table; lower it only if
your session is too slow (the printed wall times tell you).
""")

code(r"""
EPOCHS = 30
""")

md(r"""
### 3.1 Does the block split matter here? (leakage check)

We train the same model (DistMLP on PB) twice on the 6800 frames in your file: once with the
provided block split, and once with a **random frame split** of the same size. If neighbouring
frames are strongly correlated, the random split should give a noticeably (and misleadingly)
lower validation RMSE.
""")

code(r"""
X_all = torch.tensor(d["xyz_ca"])
Z_all = torch.tensor([RES_INDEX[r] for r in d["res_names"]]).expand(len(X_all), -1).clone()
Y_all = torch.tensor(d["pb"])
is_val_block = torch.tensor(d["split"] == "val")
rng = np.random.default_rng(0)
is_val_random = torch.zeros(len(X_all), dtype=torch.bool)
is_val_random[rng.choice(len(X_all), int(is_val_block.sum()), replace=False)] = True

split_check = {}
for name, v in [("block split", is_val_block), ("random split", is_val_random)]:
    print(name)
    data = ((X_all[~v], Z_all[~v], Y_all[~v]), (X_all[v], Z_all[v], Y_all[v]))
    split_check[name] = fit(DistMLP, "pb", EPOCHS, data=data)["hist"][-1][1]
record("leak_block", split_check["block split"])
record("leak_random", split_check["random split"])
""")

md2(r"""
How large is the difference, compared with the lag-1 autocorrelation you computed in Part 0? Would
you expect the same for a trajectory saved every 10 fs? Why do we still use the block split?

""" + ANSWER, r"""
How large is the difference, compared with the lag-1 autocorrelation you computed in Part 0? Would
you expect the same for a trajectory saved every 10 fs? Why do we still use the block split?

**Model answer.** The validation RMSE is @@leak_block:.2f@@ kcal/mol with the block split and
@@leak_random:.2f@@ kcal/mol with the random split: a small difference, and part of it is simply
that the two validation sets contain different frames. That fits the weak frame-to-frame
correlation of this data set (lag-1 autocorrelation of PB @@acf1_pb:.2f@@, of $R_g$
@@acf1_rgyr:.2f@@): the stored frames appear to be far apart in simulation time (how they were
generated is undocumented), so a random split leaks little here. For a trajectory saved every 10 fs, neighbouring frames are nearly identical (autocorrelation
close to 1) and a random split would leak strongly. We keep the block split because it is the
safe default, it also guards against slow drift (the peptide becomes more helical part-way through
the data), and we would not have known the leakage was small without measuring it. A single-seed
difference of this size is also within run-to-run noise, which is why Part 3 adds seeds.
""")

md(r"""
### 3.2 Predict, then train three models on three targets

We now train XYZMLP, DistMLP and the GNN (cutoff 10 Å) on $R_g$, SASA and PB. That is nine runs;
the printed wall times show where the time goes.
""")

md2(r"""
**Prediction prompt.** *Which target will benefit most from the GNN over the distance-matrix MLP,
and why?* Also predict the ranking of XYZMLP, DistMLP and GNN for $R_g$.

""" + PREDICT, r"""
**Prediction prompt.** *Which target will benefit most from the GNN over the distance-matrix MLP,
and why?* Also predict the ranking of XYZMLP, DistMLP and GNN for $R_g$.

**Model answer (as a student might reasonably predict).** PB should benefit most: the solvation
energy is a sum of local contributions (how exposed each charged or polar group is), which suits a
GNN that builds the answer from local environments and sums over atoms. $R_g$ is a simple function
of all pairwise distances, which DistMLP receives directly, so for $R_g$ DistMLP should do best and
XYZMLP worst. (Section 3.3 shows that the 10 Å GNN is in fact the *worst* model for $R_g$ — the
point of the locality exercise.)
""")

code(r"""
MODELS = {"XYZMLP": XYZMLP,
          "DistMLP": DistMLP,
          "GNN 10 Å": lambda: GNN(cutoff=10.0)}
TARGETS = ["rgyr", "sasa", "pb"]
runs = {}
for mname, make in MODELS.items():
    print(mname)
    for target in TARGETS:
        runs[(mname, target)] = fit(make, target, EPOCHS)

single_seed = pd.DataFrame({t: {m: runs[(m, t)]["hist"][-1][1] for m in MODELS} for t in TARGETS})
single_seed.columns = [f"{t} ({UNITS[t]})" for t in TARGETS]
for (mname, target), r in runs.items():
    record(f"s1_{mname.split()[0]}_{target}", r["hist"][-1][1])
    record(f"s1tr_{mname.split()[0]}_{target}", r["hist"][-1][0])
record("wall_gnn10_pb", runs[("GNN 10 Å", "pb")]["wall"])
single_seed.round(4)        # validation RMSE, one seed
""")

md(r"""
Learning curves for PB (training and validation RMSE after every epoch) and parity plots
(predicted against true, validation set) for each target:
""")

code(r"""
fig, ax = plt.subplots()
for k, mname in enumerate(MODELS):
    h = np.array(runs[(mname, "pb")]["hist"])
    ax.plot(np.arange(1, len(h) + 1), h[:, 0], "--", color=f"C{k}", label=f"{mname}, training")
    ax.plot(np.arange(1, len(h) + 1), h[:, 1], "-", color=f"C{k}", label=f"{mname}, validation")
ax.set_xlabel("Epoch")
ax.set_ylabel("PB RMSE (kcal/mol)")
ax.set_ylim(top=20)
ax.legend(fontsize=10, ncol=2)
plt.show()

LABEL = {"rgyr": "Rg (nm)", "sasa": "SASA (nm²)", "pb": "PB solvation energy (kcal/mol)"}
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, target, letter in zip(axes, TARGETS, "abc"):
    for k, mname in enumerate(["DistMLP", "GNN 10 Å"]):
        r = runs[(mname, target)]
        x_, z_, y_ = r["val"]
        p_ = predict(r["model"], x_, z_, r["mu"], r["sd"]).cpu()
        ax.plot(y_.cpu(), p_, ".", ms=2, alpha=0.4, color=f"C{k+1}", label=mname)
    lim = [y_.min().item(), y_.max().item()]
    ax.plot(lim, lim, "k-", lw=1)
    ax.set_xlabel(f"True {LABEL[target]}")
    ax.set_ylabel(f"Predicted {LABEL[target]}")
    ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontweight="bold")
axes[0].legend(markerscale=6)
fig.tight_layout()
plt.show()
""")

md(r"""
### 3.3 A surprise: locality

Look at the $R_g$ column of the table. The GNN, the model that passed every invariance test, is the
**worst** model for the simplest target.

The radius of gyration can be written using only pairwise distances:

$$R_g^2 = \frac{1}{2N^2}\sum_{i=1}^{N}\sum_{j=1}^{N} d_{ij}^2,$$

where $N$ = 15 C$\alpha$ atoms and $d_{ij}$ is in Å (divide $R_g$ by 10 for nm). In words: the
squared size of the molecule is the average squared distance between **all** pairs of atoms (each
pair counted twice, hence the ½). The cell checks this on one structure.
""")

code(r"""
x0 = x_val[0]                                    # one structure, (15, 3) Å
N = x0.shape[0]
d_ij = torch.cdist(x0, x0)                       # (15, 15) Å
Rg_from_pairs = torch.sqrt((d_ij ** 2).sum() / (2 * N ** 2)) / 10   # nm
print(f"Rg from all pairs: {Rg_from_pairs:.4f} nm; stored value: {y_val[0]:.4f} nm")
far = (d_ij > 10.0).sum().item() // 2
print(f"pairs farther apart than 10 Å in this structure: {far} of {N * (N - 1) // 2}")
""")

md2(r"""
**Exercise 3.1 (locality).**
1. Explain in two or three sentences why the GNN with a 10 Å cutoff cannot learn $R_g$ well, using
   the formula above and your answer to Exercise 2.2. (Each layer passes information one edge
   further; is that enough?)
2. Fix it: choose a cutoff and an `avg_neighbors` value for a GNN that can see all pairs, train it
   on $R_g$ and compare with the table.

**About `avg_neighbors`.** With a large cutoff every atom sums 14 messages instead of a few, so the
sum $\sum_j \mathbf{m}_{ij}$ is much larger than in the 10 Å model and training becomes unstable.
Dividing by a fixed number $n_\text{avg}$ ≈ the average number of neighbours keeps the aggregated
message of order 1. Because $n_\text{avg}$ is a constant chosen before training (not computed from
the structure), the result is still a plain sum times a constant: the model stays invariant. Check
this with your tests in the cell below the training.

""" + ANSWER, r"""
**Exercise 3.1 (locality).**
1. Explain in two or three sentences why the GNN with a 10 Å cutoff cannot learn $R_g$ well, using
   the formula above and your answer to Exercise 2.2. (Each layer passes information one edge
   further; is that enough?)
2. Fix it: choose a cutoff and an `avg_neighbors` value for a GNN that can see all pairs, train it
   on $R_g$ and compare with the table.

**About `avg_neighbors`.** With a large cutoff every atom sums 14 messages instead of a few, so the
sum $\sum_j \mathbf{m}_{ij}$ is much larger than in the 10 Å model and training becomes unstable.
Dividing by a fixed number $n_\text{avg}$ ≈ the average number of neighbours keeps the aggregated
message of order 1. Because $n_\text{avg}$ is a constant chosen before training (not computed from
the structure), the result is still a plain sum times a constant: the model stays invariant. Check
this with your tests in the cell below the training.

**Model answer.**
1. $R_g$ depends on every pairwise distance, including the long ones between the two ends of the
   chain. The 10 Å GNN only ever sees distances shorter than 10 Å (on average
   @@nn_ca_10:.1f@@ of the 14 partners per atom); a distance of, say, 30 Å never enters any
   $\mathbf{e}_{ij}$. Stacking 3 layers lets information hop along the chain, but each hop only
   says "I have neighbours at these short distances", not how far apart two distant atoms are, so
   the model cannot tell a straight chain from a bent one of the same local structure. Result: val
   RMSE @@s1_GNN_rgyr:.4f@@ nm, against @@s1_DistMLP_rgyr:.4f@@ nm for DistMLP.
2. A cutoff of 40 Å makes the graph essentially complete (@@nn_ca_40:.2f@@ of 14 possible
   neighbours on average; only rare pairs in the most extended frames, up to @@dmax_val:.1f@@ Å, are
   left out, and the smooth cutoff $f_c$ down-weights distances close to 40 Å), and `avg_neighbors` = 14 keeps the sum of order 1. With the same
   @@epochs:.0f@@ epochs the full-graph GNN reaches @@full_rgyr:.4f@@ nm, several times better than
   the 10 Å GNN (@@s1_GNN_rgyr:.4f@@ nm), but at this short budget still behind DistMLP
   (@@s1_DistMLP_rgyr:.4f@@ nm); the 5-seed table in 3.5 confirms the ordering. The full-graph GNN
   is undertrained rather than limited: the Week 5 build notes record 0.0029 nm for it after 80
   epochs, better than DistMLP. The invariance tests still pass with `avg_neighbors` = 14. The same
   trade-off returns in Week 7: machine-learned force fields use a cutoff (typically 5–6 Å) for
   speed, and anything longer-ranged (electrostatics) must be added separately.
""")

code2(r"""
# TODO: choose the cutoff (Å) and avg_neighbors, then run this cell
CUTOFF_FULL = None
AVG_NEIGHBORS_FULL = None

def make_full_gnn():
    return GNN(cutoff=CUTOFF_FULL, avg_neighbors=AVG_NEIGHBORS_FULL)

print("Full-graph GNN")
runs[("GNN full", "rgyr")] = fit(make_full_gnn, "rgyr", EPOCHS)

# invariance is unchanged by the normalization:
full_cpu = make_full_gnn()
print([f"{'pass' if ok else 'FAIL'} ({w:.1e})" for ok, w in
       (t(full_cpu, x_t, z_t) for t in (test_rotation, test_translation, test_permutation))])
""", r"""
CUTOFF_FULL = 40.0          # Å: larger than any Cα–Cα distance in the data
AVG_NEIGHBORS_FULL = 14.0   # every atom has 14 neighbours in the complete graph

def make_full_gnn():
    return GNN(cutoff=CUTOFF_FULL, avg_neighbors=AVG_NEIGHBORS_FULL)

print("Full-graph GNN")
runs[("GNN full", "rgyr")] = fit(make_full_gnn, "rgyr", EPOCHS)
record("full_rgyr", runs[("GNN full", "rgyr")]["hist"][-1][1])
record("epochs", EPOCHS)

# invariance is unchanged by the normalization:
full_cpu = make_full_gnn()
print([f"{'pass' if ok else 'FAIL'} ({w:.1e})" for ok, w in
       (t(full_cpu, x_t, z_t) for t in (test_rotation, test_translation, test_permutation))])
""")

md(r"""
### 3.4 The physics baseline for PB: generalized Born

GB is a fast approximation to PB that chemists have used for decades. It needs no training data.
How close is it to PB on the validation structures?
""")

code(r"""
va_mask = d["split"] == "val"
pb_val, gb_val = d["pb"][va_mask], d["gb"][va_mask]
rmse_gb = np.sqrt(np.mean((gb_val - pb_val) ** 2))
r_gb = np.corrcoef(gb_val, pb_val)[0, 1]
print(f"GB vs PB on validation: RMSE {rmse_gb:.2f} kcal/mol, Pearson r {r_gb:.3f}")
record("gb_rmse", rmse_gb)
record("gb_r", r_gb)

fig, ax = plt.subplots(figsize=(5, 5))
ax.plot(pb_val, gb_val, ".", ms=2, alpha=0.4)
lim = [min(pb_val.min(), gb_val.min()), max(pb_val.max(), gb_val.max())]
ax.plot(lim, lim, "k-", lw=1)
ax.set_xlabel("PB solvation energy (kcal/mol)")
ax.set_ylabel("GB solvation energy (kcal/mol)")
ax.set_aspect("equal")
plt.show()
""")

md2(r"""
Compare the GB RMSE with your three models on PB. Which is better? Why might all three C$\alpha$
models struggle with PB? (Think about what a C$\alpha$-only representation leaves out.)

""" + ANSWER, r"""
Compare the GB RMSE with your three models on PB. Which is better? Why might all three C$\alpha$
models struggle with PB? (Think about what a C$\alpha$-only representation leaves out.)

**Model answer.** GB reaches @@gb_rmse:.2f@@ kcal/mol (r = @@gb_r:.3f@@), better than every C$\alpha$
model: XYZMLP @@s1_XYZMLP_pb:.2f@@, DistMLP @@s1_DistMLP_pb:.2f@@, GNN 10 Å @@s1_GNN_pb:.2f@@
kcal/mol (one seed). The electrostatic solvation energy comes from the charged and polar atoms —
backbone carbonyls and amides, the glutamine side-chain amides and the caps — and how exposed
they are to water. 15 C$\alpha$ positions carry only indirect information about where those atoms
point, so every C$\alpha$ model hits the same floor. To beat GB, the model needs the atoms that
carry the charges: the heavy-atom GNN in section 3.6.
""")

md(r"""
### 3.5 Error bars over seeds (batch job on an ICER GPU)

Every number above comes from **one** training run. A different random seed (different initial
weights and mini-batch order) gives a different number. Is DistMLP really better than the GNN for
SASA, or is that seed noise? To answer, we repeat every run with 5 seeds and report
**mean ± standard deviation**.

That is too slow for class, so it runs as a batch job. From a terminal in the `Week-05` folder:

```bash
sbatch W5_train_seeds.sbatch        # submits W5_train_seeds.py to one GPU, <= 3 h walltime
squeue --me                         # check the queue
```

The script contains the same models and the same `train` function as this notebook. It writes
`W5_seed_results.csv`, one row per (model, target, seed). The sbatch file has **no** `--account`
line, so the job is charged to your default ICER account. When it has finished, run the next cell.
""")

code2(r"""
SEED_CSV = "W5_seed_results.csv"      # written by W5_train_seeds.py
""", r"""
# Solutions: produced by running W5_train_seeds.py LOCALLY on the instructors' RTX 3080 Ti
# (not on ICER): python ../W5_train_seeds.py --seeds 0 1 2 3 4 --out W5_seed_results_local.csv
SEED_CSV = "instructor/W5_seed_results_local.csv"
""")

code(r"""
if not os.path.exists(SEED_CSV):
    print(f"{SEED_CSV} not found yet: submit W5_train_seeds.sbatch and come back to this cell.")
else:
    seeds = pd.read_csv(SEED_CSV)
    print("device(s) used:", sorted(set(seeds["device"].dropna())))
    summary = (seeds.groupby(["model", "target"])["val_rmse"]
               .agg(["mean", "std", "count"]).reset_index())
    summary["val RMSE"] = [f"{m:.4f} ± {s:.4f}" if c > 1 else f"{m:.4f}"
                           for m, s, c in zip(summary["mean"], summary["std"].fillna(0), summary["count"])]
    order = ["gb_baseline", "xyzmlp", "distmlp", "gnn_c10", "gnn_full", "gnn_heavy"]
    SHORT = {"gb_baseline": "GB baseline", "xyzmlp": "XYZMLP", "distmlp": "DistMLP",
             "gnn_c10": "GNN 10 Å", "gnn_full": "GNN full graph", "gnn_heavy": "GNN heavy atoms"}
    seed_table = (summary.pivot(index="model", columns="target", values="val RMSE")
                  .reindex([m for m in order if m in set(summary["model"])])[["rgyr", "sasa", "pb"]]
                  .fillna("—"))
    seed_table.columns = [f"{t} ({UNITS[t]})" for t in seed_table.columns]
    print("n seeds per model:", int(summary["count"].max()))
    for _, r in summary.iterrows():
        record(f"ms_{r['model']}_{r['target']}_mean", r["mean"])
        record(f"ms_{r['model']}_{r['target']}_sd", 0 if pd.isna(r["std"]) else r["std"])
    record("ms_nseeds", summary["count"].max())
    display(seed_table)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, target, letter in zip(axes, ["rgyr", "sasa", "pb"], "abc"):
        s = summary[summary["target"] == target].set_index("model").reindex(
            [m for m in order if m in set(summary[summary["target"] == target]["model"])])
        ax.bar(range(len(s)), s["mean"], yerr=s["std"].fillna(0), capsize=4, color="C0")
        ax.set_xticks(range(len(s)))
        ax.set_xticklabels([SHORT[m] for m in s.index], rotation=45, ha="right")
        ax.set_ylabel(f"RMSE, {dict(rgyr='Rg', sasa='SASA', pb='PB')[target]} ({UNITS[target]})")
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontweight="bold")
    fig.tight_layout()
    plt.show()
""")

md(r"""
Model names in the CSV: `xyzmlp`, `distmlp`, `gnn_c10` (cutoff 10 Å), `gnn_full` (cutoff 40 Å,
`avg_neighbors` 14), `gnn_heavy` (heavy atoms, cutoff 8 Å, `avg_neighbors` 25, 80 epochs, PB only),
`gb_baseline` (no training). All C$\alpha$ models use 30 epochs. The bar chart shows the validation RMSE,
mean ± SD over seeds (error bars).
""")

md2(r"""
**Reconcile your prediction.** Using the table with error bars: which target actually benefits
most from a GNN over DistMLP? Which differences between models are larger than the seed-to-seed
standard deviation, and which are not? Compare with what you predicted in 3.2.

""" + ANSWER, r"""
**Reconcile your prediction.** Using the table with error bars: which target actually benefits
most from a GNN over DistMLP? Which differences between models are larger than the seed-to-seed
standard deviation, and which are not? Compare with what you predicted in 3.2.

**Model answer** (@@ms_nseeds:.0f@@ seeds, local GPU run, @@epochs:.0f@@ epochs for C$\alpha$
models; mean ± SD of the validation RMSE).
- **PB is the only target where a GNN beats DistMLP**: GNN 10 Å @@ms_gnn_c10_pb_mean:.2f@@ ±
  @@ms_gnn_c10_pb_sd:.2f@@ vs DistMLP @@ms_distmlp_pb_mean:.2f@@ ± @@ms_distmlp_pb_sd:.2f@@ kcal/mol.
  The gap is small in absolute terms but many standard deviations wide, so it is real. Notably the
  full-graph GNN is *worse* on PB (@@ms_gnn_full_pb_mean:.2f@@ ± @@ms_gnn_full_pb_sd:.2f@@): for a
  sum of local contributions, the 10 Å cutoff is a helpful built-in assumption. The prediction
  "PB benefits most" holds, but the benefit is modest.
- **$R_g$**: DistMLP is best (@@ms_distmlp_rgyr_mean:.4f@@ ± @@ms_distmlp_rgyr_sd:.4f@@ nm). The
  10 Å GNN is worst by far (@@ms_gnn_c10_rgyr_mean:.4f@@ ± @@ms_gnn_c10_rgyr_sd:.4f@@ nm, the
  locality failure); the full graph fixes most of it (@@ms_gnn_full_rgyr_mean:.4f@@ ±
  @@ms_gnn_full_rgyr_sd:.4f@@ nm) but is still behind DistMLP and even XYZMLP
  (@@ms_xyzmlp_rgyr_mean:.4f@@ ± @@ms_xyzmlp_rgyr_sd:.4f@@ nm) at this epoch budget.
- **SASA**: DistMLP @@ms_distmlp_sasa_mean:.3f@@ ± @@ms_distmlp_sasa_sd:.3f@@ and full GNN
  @@ms_gnn_full_sasa_mean:.3f@@ ± @@ms_gnn_full_sasa_sd:.3f@@ nm² differ by less than about one
  standard deviation: no winner can be declared. The 10 Å GNN (@@ms_gnn_c10_sasa_mean:.3f@@ ±
  @@ms_gnn_c10_sasa_sd:.3f@@) is slightly worse, XYZMLP (@@ms_xyzmlp_sasa_mean:.3f@@ ±
  @@ms_xyzmlp_sasa_sd:.3f@@) clearly worst.
- **Against physics**: every C$\alpha$ model is worse than GB (@@ms_gb_baseline_pb_mean:.2f@@
  kcal/mol). The real step comes from the representation, not the architecture: the heavy-atom GNN
  reaches @@ms_gnn_heavy_pb_mean:.2f@@ ± @@ms_gnn_heavy_pb_sd:.2f@@ kcal/mol (80 epochs), close to GB.
- Lessons: (i) a model must be able to see the information the target depends on (all pairs for
  $R_g$, side-chain atoms for PB); (ii) a built-in assumption such as locality helps when it matches
  the physics (PB) and hurts when it does not ($R_g$); (iii) single-seed differences of a few
  percent need error bars before anyone claims a winner. The PB learning curves (single seed) show
  training ≈ validation error for DistMLP (@@s1tr_DistMLP_pb:.2f@@ vs @@s1_DistMLP_pb:.2f@@) and the
  10 Å GNN (@@s1tr_GNN_pb:.2f@@ vs @@s1_GNN_pb:.2f@@ kcal/mol): they underfit, and longer training
  or larger networks may help. XYZMLP instead overfits (training @@s1tr_XYZMLP_pb:.2f@@ vs
  validation @@s1_XYZMLP_pb:.2f@@ kcal/mol): it memorizes coordinates rather than learning physics.
""")

md(r"""
### 3.6 Leaderboard: PB from all heavy atoms

The leaderboard target is PB. To give the model the atoms that carry the charges, we use all 91
heavy atoms. Each heavy atom gets a **type** = (residue name, atom name), e.g. `GLN:OE1` (the
glutamine side-chain oxygen); the GNN learns one embedding per type. With 91 atoms we use a
shorter cutoff (8 Å) and `avg_neighbors` = 25, close to the average neighbour count at 8 Å (printed
below).

**Training budget.** 80 epochs of the heavy-atom GNN take a few minutes on a GPU but much longer
on a CPU. The cell uses 80 epochs on a GPU and 10 on a CPU. For your real submission on a CPU
session, use the batch job instead: add `--leaderboard leaderboard_<your_name>.csv` to the python
line of `W5_train_seeds.sbatch` (it trains the same model for 80 epochs and writes the CSV).
""")

code(r'''
HEAVY_TYPES = []


def load_aq15_heavy(path, target, split):
    """Heavy-atom version: x (B,91,3) Angstrom, z (B,91) atom-type index, y (B,).

    Atom types are (residue name, atom name) pairs, e.g. ("GLN", "OE1"); `HEAVY_TYPES`
    lists them in index order after the first call.
    """
    global HEAVY_TYPES
    d = np.load(path)
    m = d["split"] == split
    resn = d["res_names"][d["heavy_resid"]]
    keys = [f"{r}:{a}" for r, a in zip(resn, d["heavy_name"])]
    HEAVY_TYPES = sorted(set(keys))
    zi = torch.tensor([HEAVY_TYPES.index(k) for k in keys])
    x = torch.tensor(d["xyz_heavy"][m], dtype=torch.float32)
    z = zi.expand(int(m.sum()), -1).clone()
    y = torch.tensor(d[target][m], dtype=torch.float32)
    return x, z, y


heavy_tr = load_aq15_heavy(DATA, "pb", "train")
heavy_va = load_aq15_heavy(DATA, "pb", "val")
src_h, _, _ = build_edges(heavy_va[0][:200], 8.0)
print(f"{len(HEAVY_TYPES)} heavy-atom types, e.g. {HEAVY_TYPES[:4]}")
print(f"average neighbours per heavy atom at 8 Å: {len(src_h) / (200 * 91):.1f}")
record("nn_heavy_8", len(src_h) / (200 * 91))

LB_EPOCHS = 80 if device == "cuda" else 10
print(f"training the heavy-atom GNN for {LB_EPOCHS} epochs on {device}")
lb_run = fit(lambda: GNN(cutoff=8.0, avg_neighbors=25.0, n_types=len(HEAVY_TYPES)), "pb",
             LB_EPOCHS, data=(heavy_tr, heavy_va))
record("heavy_val", lb_run["hist"][-1][1])
record("lb_epochs", LB_EPOCHS)
''')

md(r"""
Now predict the 1200 leaderboard structures and write the submission. The file **must** have
exactly the columns `id,pb_pred`, one row per structure, PB in kcal/mol. The leaderboard structures
are randomly rotated and translated (and listed in a shuffled order); that is fine for an invariant
model.
""")

LB_CODE = r"""
lb = np.load("data/aq15_leaderboard_inputs.npz")
x_lb = torch.tensor(lb["xyz_heavy"], dtype=torch.float32, device=device)   # (1200, 91, 3) Å
z_lb = heavy_tr[1][:1].expand(len(x_lb), -1).to(device)                     # same atom types
pb_pred = predict(lb_run["model"], x_lb, z_lb, lb_run["mu"], lb_run["sd"]).cpu().numpy()

YOUR_NAME = "your_name"                     # TODO: your name or team name, no spaces
submission = pd.DataFrame({"id": lb["id"], "pb_pred": np.round(pb_pred, 3)})
OUT_CSV = f"leaderboard_{YOUR_NAME}.csv"
submission.to_csv(OUT_CSV, index=False)
print(submission.head())
print(f"wrote {OUT_CSV} with {len(submission)} rows")
"""
code2(LB_CODE, LB_CODE.replace('f"leaderboard_{YOUR_NAME}.csv"', '"instructor/W5_Lab_Architectures_leaderboard_solutions.csv"'))

md(r"""
Submit `leaderboard_<your_name>.csv` as instructed on the course page. The instructors score it
against the hidden PB values (RMSE in kcal/mol) and post the ranking, with GB as a reference line.

**Honor code.** The 2022 version of this course published all 8000 PB values (they are still on the
`main` branch of the course repository). Using them, or any other source of the hidden labels,
for your submission is not allowed; the leaderboard is for learning what a model can do, and it
only works if everyone plays fair. Say in your AI-use log if you used an assistant for this part.
""")

if SOL:
    code(r"""
    # Instructor only: score the submission against the hidden labels (not in the student data).
    LABELS = "instructor/aq15_leaderboard_labels.npz"
    if os.path.exists(LABELS):
        lab = np.load(LABELS)
        pred = dict(zip(submission["id"], submission["pb_pred"]))
        p = np.array([pred[i] for i in lab["id"]])
        y_t, gb_t = lab["pb"].astype(float), lab["gb"].astype(float)
        print(f"heavy GNN: test RMSE {np.sqrt(np.mean((p - y_t) ** 2)):.2f} kcal/mol, "
              f"r {np.corrcoef(p, y_t)[0, 1]:.3f}")
        print(f"GB       : test RMSE {np.sqrt(np.mean((gb_t - y_t) ** 2)):.2f} kcal/mol, "
              f"r {np.corrcoef(gb_t, y_t)[0, 1]:.3f}")
        record("lb_test_rmse", np.sqrt(np.mean((p - y_t) ** 2)))
        record("lb_gb_rmse", np.sqrt(np.mean((gb_t - y_t) ** 2)))
    else:
        print("hidden labels not present")
    """)
    md(r"""
    **Instructor note.** With @@lb_epochs:.0f@@ epochs on the GPU the heavy-atom GNN reaches a
    validation RMSE of @@heavy_val:.2f@@ kcal/mol (GB: @@gb_rmse:.2f@@) and a hidden-test RMSE of
    @@lb_test_rmse:.2f@@ kcal/mol (GB on the same structures: @@lb_gb_rmse:.2f@@). The average
    heavy-atom neighbour count at 8 Å is @@nn_heavy_8:.1f@@, close to the `avg_neighbors` = 25 used (any constant of this size works).
    Students who beat GB on the leaderboard have done something beyond the default recipe (more
    epochs, ensembling seeds, a larger network, adding GB-like features).
    """)

# =============================================================================================
# Part 4: PyG
# =============================================================================================
md(r"""
## Part 4 — The same GNN in PyTorch Geometric

Libraries such as **PyTorch Geometric** (PyG) provide message passing as a building block. Below is
our GNN written with `torch_geometric.nn.MessagePassing`. Compare it with `GNN` above:

- `message(self, h_i, h_j, e)` is $\phi_m([\mathbf{h}_i, \mathbf{h}_j, \mathbf{e}_{ij}])$. PyG
  creates `h_i` and `h_j` for you from `h` and `edge_index` by a naming convention: a suffix `_i`
  means "the receiver's value", `_j` "the sender's value" (our `h[dst]` and `h[src]`).
- `self.propagate(...)` calls `message` for every edge and then **aggregates** with `aggr="add"`:
  our `index_add_`.
- `edge_index` is a (2, E) tensor of (sender, receiver) pairs: our `torch.stack([src, dst])`.

Edges are still built with our `build_edges` (PyG's `radius_graph` needs a compiled extension that
is not in the course environment).
""")

code(r'''
def make_pyg_gnn(n_hidden=64, n_layers=3, cutoff=10.0, n_rbf=16):
    """Same network written with torch_geometric.nn.MessagePassing (no compiled extensions)."""
    from torch_geometric.nn import MessagePassing

    class Layer(MessagePassing):
        def __init__(self):
            super().__init__(aggr="add")
            self.msg = mlp(2 * n_hidden + n_rbf, n_hidden, n_hidden, 1)
            self.upd = mlp(2 * n_hidden, n_hidden, n_hidden, 1)

        def forward(self, h, edge_index, e):
            agg = self.propagate(edge_index, h=h, e=e)
            return h + self.upd(torch.cat([h, agg], 1))

        def message(self, h_i, h_j, e):          # PyG: _i = receiver, _j = sender
            return self.msg(torch.cat([h_i, h_j, e], 1))

    class PyGGNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(2, n_hidden)
            self.layers = nn.ModuleList(Layer() for _ in range(n_layers))
            self.out = mlp(n_hidden, n_hidden, 1, 1)

        def forward(self, x, z):
            B, N, _ = x.shape
            h = self.embed(z).reshape(B * N, -1)
            src, dst, d = build_edges(x, cutoff)
            edge_index = torch.stack([src, dst])
            e = rbf(d, cutoff, n_rbf)
            for layer in self.layers:
                h = layer(h, edge_index, e)
            return self.out(h.reshape(B, N, -1).sum(1)).squeeze(-1)

    return PyGGNN()
''')

md(r"""
**Exercise 4.1.** The two models have the same layers but different names for them (print the
`state_dict` keys to see). Copy the weights of a plain `GNN` into the PyG model, then check that
both give the same output on 64 validation structures. (Our plain GNN uses `avg_neighbors` = 1 here,
because the PyG version has no normalization.) Run your invariance tests on the PyG model too.
""")

code2(r"""
try:
    torch.manual_seed(1)
    plain = GNN(cutoff=10.0)
    pyg = make_pyg_gnn(cutoff=10.0)
    print("plain keys:", list(plain.state_dict())[:4], "...")
    print("PyG keys  :", list(pyg.state_dict())[:4], "...")

    # TODO: copy the weights: embed -> embed, msg[k] -> layers[k].msg, upd[k] -> layers[k].upd,
    #       out -> out   (hint: module.load_state_dict(other_module.state_dict()))

    with torch.no_grad():
        diff = (plain(x_t, z_t) - pyg(x_t, z_t)).abs().max().item()
    print(f"max |plain - PyG| = {diff:.2e}")
    # TODO: run test_rotation, test_translation, test_permutation on pyg
except ImportError:
    print("torch_geometric is not installed in this kernel; use the course kernel.")
""", r"""
try:
    torch.manual_seed(1)
    plain = GNN(cutoff=10.0)
    pyg = make_pyg_gnn(cutoff=10.0)
    print("plain keys:", list(plain.state_dict())[:4], "...")
    print("PyG keys  :", list(pyg.state_dict())[:4], "...")

    pyg.embed.load_state_dict(plain.embed.state_dict())
    for k, layer in enumerate(pyg.layers):
        layer.msg.load_state_dict(plain.msg[k].state_dict())
        layer.upd.load_state_dict(plain.upd[k].state_dict())
    pyg.out.load_state_dict(plain.out.state_dict())

    with torch.no_grad():
        diff = (plain(x_t, z_t) - pyg(x_t, z_t)).abs().max().item()
    print(f"max |plain - PyG| = {diff:.2e}")
    record("pyg_diff", diff)
    for tname, test in [("rotation", test_rotation), ("translation", test_translation),
                        ("permutation", test_permutation)]:
        ok, worst = test(pyg, x_t, z_t)
        print(f"PyG {tname:11s}: {'pass' if ok else 'FAIL'} ({worst:.1e})")
except ImportError:
    print("torch_geometric is not installed in this kernel; use the course kernel.")
""")

md2(r"""
**Discussion.** What does the library hide from you, and what could go wrong because of it? Name
two things. When would you use PyG rather than writing the loop yourself?

""" + ANSWER, r"""
**Discussion.** What does the library hide from you, and what could go wrong because of it? Name
two things. When would you use PyG rather than writing the loop yourself?

**Model answer.** With copied weights the outputs differ by @@pyg_diff:.1e@@ (identical), and the
PyG model passes all three tests. PyG hides (i) the gather step: which row becomes `h_i` and which
`h_j` is decided by the `_i`/`_j` naming convention and the `flow` setting
(`source_to_target` by default), so swapping `src` and `dst` in `edge_index` silently sends messages
the wrong way; (ii) the aggregation: `aggr="add"`, `"mean"` or `"max"` changes what the model can
represent (a mean cannot count neighbours), and normalization such as our `avg_neighbors` is not
there unless you add it; (iii) batching: PyG normally concatenates graphs and keeps a `batch`
vector, which our fixed-size (B, N) layout avoids. Use PyG when you need its tested building blocks
(many published layers, variable-size graphs, efficient radius graphs on a GPU with its compiled
extensions), and once you can write the plain version yourself and check the library against it,
as here.
""")

# =============================================================================================
# Part 5: break the model
# =============================================================================================
md(r"""
## Part 5 — Break the model

A model that scores well on the validation set can still be badly wrong on inputs unlike anything
it was trained on (**out of distribution**, OOD). Your job: find such inputs for your trained
models and explain the failure.

For $R_g$ we have the perfect referee: the true $R_g$ of *any* structure is computed exactly from
its coordinates (`ExactRg`, Part 1). For PB we have no referee, but we can ask whether the
prediction is physically plausible.

Helpers (all coordinates in Å, shape (B, 15, 3)):
- `scale_structure(x, s)`: shrink ($s<1$) or stretch ($s>1$) each structure about its centre;
- `make_clash(x, i, j, gap)`: move atom `i` to `gap` Å from atom `j` (a steric clash);
- `extended_chain(n, spacing, angle_deg)`: an idealized, almost straight zigzag chain of C$\alpha$
  atoms `spacing` Å apart;
- `pred(run, x)`: the prediction of a trained run from `runs` (in target units) for C$\alpha$
  coordinates `x`.
""")

code(r"""
Z15 = torch.tensor([RES_INDEX[r] for r in d["res_names"]])     # residue types, (15,)
exact_rg = ExactRg()


def pred(run, x):
    z = Z15.expand(len(x), -1)
    return predict(run["model"], x.to(device), z.to(device), run["mu"], run["sd"]).cpu()


def scale_structure(x, s):
    c = x.mean(1, keepdim=True)
    return c + s * (x - c)


def make_clash(x, i, j, gap=0.5):
    x = x.clone()
    v = x[:, i] - x[:, j]
    x[:, i] = x[:, j] + gap * v / v.norm(dim=-1, keepdim=True)
    return x


def extended_chain(n=15, spacing=3.8, angle_deg=160.0):
    # zigzag in the xy plane: consecutive atoms `spacing` Å apart, bond angle angle_deg
    half = math.radians(angle_deg) / 2
    dx, dy = spacing * math.sin(half), spacing * math.cos(half)
    x = torch.tensor([[k * dx, (k % 2) * dy, 0.0] for k in range(n)])
    return (x - x.mean(0))[None]


rg_lo, rg_hi = d["rgyr"][d["split"] == "train"].min(), d["rgyr"][d["split"] == "train"].max()
print(f"training Rg range: {rg_lo:.2f} to {rg_hi:.2f} nm")
""")

md(r"""
**Example to start from: translation.** The training structures are all centred at the origin.
What happens to the validation RMSE of each $R_g$ model if we shift every validation structure by
20 Å along $x$ (the leaderboard structures are shifted by up to 20 Å)?
""")

code(r"""
shift = torch.tensor([20.0, 0.0, 0.0])         # Å
for mname in ["XYZMLP", "DistMLP", "GNN 10 Å"]:
    r = runs[(mname, "rgyr")]
    rm0 = torch.sqrt(((pred(r, x_val) - y_val) ** 2).mean()).item()
    rm1 = torch.sqrt(((pred(r, x_val + shift) - y_val) ** 2).mean()).item()
    print(f"{mname:9s}: val RMSE {rm0:.4f} nm -> {rm1:.4f} nm after a 20 Å shift")
    record(f"shift_{mname.split()[0]}_before", rm0)
    record(f"shift_{mname.split()[0]}_after", rm1)
""")

md(r"""
**Exercise 5.1 — break it.** Using the helpers (or your own ideas), find at least **two** inputs or
families of inputs where one of your trained models (`runs[...]`) is badly wrong. Suggested
directions:
1. **Too compact or too extended.** Scale a typical validation structure by factors from 0.5 to
   1.8, or build an `extended_chain`, and plot predicted against true $R_g$ (from `exact_rg`) for
   DistMLP and the full-graph GNN. Shade the training $R_g$ range.
2. **Clashes.** Put two atoms 0.5 Å apart with `make_clash`, or scale a structure by 0.8. What
   happens to the predicted PB? A real peptide cannot do this (atoms repel strongly below ~3 Å).
3. Look for validation structures with the largest errors: are they at the edges of the training
   distribution?

For each case report: the input, the true value (when known), the prediction, and **why** the
model fails. Then answer: why does this matter for a machine-learned force field (Week 7) that
is used to *run* a simulation?
""")

code2(r"""
# TODO: your break-the-model experiments
""", r"""
# (1) scale a typical structure: true Rg scales exactly with s
k_typ = int(torch.argmin((y_val - y_val.median()).abs()))
x_typ = x_val[k_typ:k_typ + 1]
factors = np.round(np.arange(0.5, 1.81, 0.05), 2)
x_scaled = torch.cat([scale_structure(x_typ, s) for s in factors])
true_s = exact_rg(x_scaled, None)
pred_dist = pred(runs[("DistMLP", "rgyr")], x_scaled)
pred_full = pred(runs[("GNN full", "rgyr")], x_scaled)

x_ext = extended_chain()
rg_ext = exact_rg(x_ext, None).item()
print(f"extended chain: true Rg {rg_ext:.3f} nm; DistMLP {pred(runs[('DistMLP','rgyr')], x_ext).item():.3f}, "
      f"full GNN {pred(runs[('GNN full','rgyr')], x_ext).item():.3f} nm")
record("ext_true", rg_ext)
record("ext_dist", pred(runs[("DistMLP", "rgyr")], x_ext).item())
record("ext_full", pred(runs[("GNN full", "rgyr")], x_ext).item())
for s in (0.5, 1.0, 1.8):
    k = int(np.argmin(np.abs(factors - s)))
    print(f"scale {s}: true {true_s[k]:.3f} nm, DistMLP {pred_dist[k]:.3f}, full GNN {pred_full[k]:.3f} nm")
    tag = str(s).replace(".", "p")
    record(f"sc{tag}_true", true_s[k]); record(f"sc{tag}_dist", pred_dist[k]); record(f"sc{tag}_full", pred_full[k])

fig, ax = plt.subplots()
ax.axvspan(rg_lo, rg_hi, color="0.9", label="Training range")
ax.plot(true_s, true_s, "k-", lw=1, label="Exact")
ax.plot(true_s, pred_dist, "o-", ms=4, color="C1", label="DistMLP")
ax.plot(true_s, pred_full, "s-", ms=4, color="C2", label="GNN, full graph")
ax.plot([rg_ext], [pred(runs[("GNN full", "rgyr")], x_ext).item()], "*", ms=14, color="C2")
ax.plot([rg_ext], [pred(runs[("DistMLP", "rgyr")], x_ext).item()], "*", ms=14, color="C1")
ax.set_xlabel("True Rg (nm)")
ax.set_ylabel("Predicted Rg (nm)")
ax.legend()
plt.show()
""")

if SOL:
    code(r"""
    # (2) clashes and compression: PB predictions with no physical referee
    r_pb = runs[("GNN 10 Å", "pb")]
    x_c = make_clash(x_typ, 7, 8, gap=0.5)
    x_08 = scale_structure(x_typ, 0.8)
    pb0, pbc, pb08 = pred(r_pb, x_typ).item(), pred(r_pb, x_c).item(), pred(r_pb, x_08).item()
    print(f"PB (GNN 10 Å): original {pb0:.2f}, Cα 7 moved to 0.5 Å from Cα 8: {pbc:.2f}, "
          f"scaled by 0.8: {pb08:.2f} kcal/mol")
    x_tr_ca = load_aq15(DATA, "pb", "train")[0]
    dmin_train = torch.cdist(x_tr_ca, x_tr_ca).add(1e3 * torch.eye(15)).min().item()
    print(f"closest Cα–Cα distance in the training set: {dmin_train:.2f} Å")
    record("dmin_train", dmin_train)
    record("pb_orig", pb0); record("pb_clash", pbc); record("pb_08", pb08)

    # (3) where are the largest validation errors?  residual of the full-graph GNN against Rg
    res = (pred(runs[("GNN full", "rgyr")], x_val) - y_val).abs()
    edge = (y_val < np.quantile(y_val, 0.05)) | (y_val > np.quantile(y_val, 0.95))
    print(f"full GNN |error| on Rg: middle 90% of Rg {res[~edge].mean():.4f} nm, "
          f"outer 10% {res[edge].mean():.4f} nm")
    record("err_mid", res[~edge].mean()); record("err_edge", res[edge].mean())
    """)

md2(r"""
**Break-the-model report** (fill in the table, then explain).

| Input | True value (if known) | Model and prediction | Why it fails |
|---|---|---|---|
| | | | |
| | | | |

**Why it matters for MLIPs (Week 7):** _write here._
""", r"""
**Break-the-model report (model answer).**

| Input | True value | Model and prediction | Why it fails |
|---|---|---|---|
| validation set shifted by 20 Å | RMSE before shift | XYZMLP: @@shift_XYZMLP_before:.4f@@ → @@shift_XYZMLP_after:.4f@@ nm; GNN: @@shift_GNN_before:.4f@@ → @@shift_GNN_after:.4f@@ nm | XYZMLP never saw off-centre coordinates (not translation-invariant); invariant models are unaffected |
| typical structure scaled by 0.5 | $R_g$ = @@sc0p5_true:.3f@@ nm | DistMLP @@sc0p5_dist:.3f@@, full GNN @@sc0p5_full:.3f@@ nm | far below the training range (@@rg_train_min:.2f@@–@@rg_train_max:.2f@@ nm); the networks flatten out instead of following the exact linear law |
| typical structure scaled by 1.8 | $R_g$ = @@sc1p8_true:.3f@@ nm | DistMLP @@sc1p8_dist:.3f@@, full GNN @@sc1p8_full:.3f@@ nm | above the training range |
| idealized extended chain | $R_g$ = @@ext_true:.3f@@ nm | DistMLP @@ext_dist:.3f@@, full GNN @@ext_full:.3f@@ nm | more extended than any training frame |
| Cα 7 moved 0.5 Å from Cα 8 | unknown (unphysical) | GNN 10 Å PB: @@pb_orig:.2f@@ → @@pb_clash:.2f@@ kcal/mol | the closest Cα–Cα distance in training is @@dmin_train:.2f@@ Å; the model barely reacts and returns an ordinary-looking number for an impossible structure |
| structure scaled by 0.8 | unknown (unphysical) | GNN 10 Å PB: @@pb_orig:.2f@@ → @@pb_08:.2f@@ kcal/mol | every Cα–Cα virtual bond is compressed to ~3 Å, never seen in training; the prediction moves by many kcal/mol with no physical basis |

Also: within the validation set, the full-graph GNN's mean $R_g$ error is @@err_mid:.4f@@ nm for
structures in the middle 90 % of the $R_g$ distribution and @@err_edge:.4f@@ nm in the outer 10 %:
errors grow towards the edges of the data even before we leave it.

Explanation: a neural network interpolates between training examples; outside their range its
output is set by how the activation functions happen to extrapolate, not by physics. It has no
notion of "I don't know" — every input gets a number of ordinary size.

**Why it matters for MLIPs (Week 7).** A machine-learned force field is used to *generate* the
next structure from its own predictions. If it underestimates the repulsion of a clash it was
never trained on, atoms move closer, the input becomes even less like the training data, and the
simulation can collapse or explode. That is why MLIP training sets deliberately include distorted
and high-energy structures, why active learning adds configurations where the model is uncertain,
and why cutoffs (the locality issue in 3.3) and long-range physics need care.
""")

# =============================================================================================
# Part 6: optional ESM
# =============================================================================================
md(r"""
## Part 6 — Optional: per-residue flexibility from a protein language model (ESM-2)

Protein language models such as **ESM-2** read an amino-acid sequence and produce, for each
residue, a vector of numbers (an **embedding**) learned from millions of natural sequences. Here we
ask how much these embeddings know about **flexibility**: can a simple model predict each residue's
C$\alpha$ root-mean-square fluctuation (RMSF, in Å) in MD simulations from its embedding?

`esm/mdcath_esm_rmsf.npz` (see `esm/README.md`) holds, for 200 protein domains from the public
**mdCATH** MD data set (simulations at 320 K):
- `emb`: ESM-2 (8M-parameter model) embedding of every residue, 320 numbers per residue
  (dimensionless);
- `rmsf`: C$\alpha$ RMSF of every residue, Å, averaged over 5 replica simulations;
- `aa`: one-letter amino-acid code of every residue;
- `offsets`: domain $k$ is residues `offsets[k]` to `offsets[k+1]` − 1 of the arrays above;
- `domain`, `split`, `seq`: one entry **per domain**. The split ('train'/'val'/'test') was made by
  CATH superfamily, so related proteins never end up on both sides (the same leakage idea as our
  200-frame blocks).

We compare two inputs for **ridge regression** (linear regression with a penalty $\alpha$ on large
weights; $\alpha$ is chosen on the validation domains, the result is reported on the test domains):
- a **one-hot** encoding of the amino-acid type (20 numbers per residue): a baseline that knows only
  "this is a glycine";
- the **ESM-2 embedding**, which also encodes the residue's sequence context.

Scores on test residues: RMSE (Å) and Pearson's $r$ between predicted and MD RMSF (dimensionless).
Because whole proteins differ in overall flexibility, we also score a version where the RMSF is
**z-scored within each domain**, $z = (\mathrm{RMSF} - \text{domain mean}) / \text{domain SD}$:
that asks only "which residues of this protein are the floppy ones?".
""")

code(r"""
ESM_FILE = "esm/mdcath_esm_rmsf.npz"
if not os.path.exists(ESM_FILE):
    print(f"{ESM_FILE} not found: the optional ESM exercise needs the precomputed file "
          "(see esm/README.md). Skip this part.")
    esm = None
else:
    esm = np.load(ESM_FILE)
    print("arrays:", esm.files)
    print(f"model: {esm['esm_model']}, mdCATH temperature: {esm['temperature_K']} K")
    E = esm["emb"].astype(np.float32)                       # (residues, 320)
    rmsf = esm["rmsf"].astype(np.float64)                   # (residues,), Å
    aa = esm["aa"]
    offsets = esm["offsets"]
    n_res = np.diff(offsets)                                # residues per domain
    res_split = np.repeat(esm["split"], n_res)              # domain split -> residue split
    res_dom = np.repeat(np.arange(len(n_res)), n_res)       # domain index of every residue
    is_tr, is_va, is_te = (res_split == s for s in ("train", "val", "test"))
    AA = sorted(set(aa))
    onehot = np.eye(len(AA), dtype=np.float32)[[AA.index(a) for a in aa]]
    for s in ("train", "val", "test"):
        print(f"{s:5s}: {np.sum(esm['split'] == s):3d} domains, {np.sum(res_split == s):5d} residues")

    # z-score the RMSF within each domain
    rmsf_z = np.empty_like(rmsf)
    for k in range(len(n_res)):
        sl = slice(offsets[k], offsets[k + 1])
        rmsf_z[sl] = (rmsf[sl] - rmsf[sl].mean()) / rmsf[sl].std()

    # the most flexible domain in each split
    dom_mean = np.array([rmsf[offsets[k]:offsets[k + 1]].mean() for k in range(len(n_res))])
    for s in ("train", "val", "test"):
        k = np.where(esm["split"] == s)[0][np.argmax(dom_mean[esm["split"] == s])]
        print(f"most flexible {s} domain: {esm['domain'][k]}, mean RMSF {dom_mean[k]:.1f} Å")
    k_out = int(np.argmax(np.where(esm["split"] == "val", dom_mean, -1)))
    record("esm_out_name", str(esm["domain"][k_out]))
    record("esm_out_mean", dom_mean[k_out])
    record("esm_median_dom", np.median(dom_mean))
""")

md(r"""
Note the most flexible validation domain: its mean RMSF is far above that of typical domains (the
median domain is printed above), probably a partly unfolded or very floppy protein at 320 K. One
such domain has a large effect on a validation RMSE, which is what we use to choose $\alpha$.
""")

code2(r"""
from sklearn.linear_model import Ridge

ALPHAS = np.logspace(-2, 4, 13)

def rmse_np(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))

def fit_ridge_val(F, y):
    # TODO: for each alpha in ALPHAS, fit Ridge(alpha=alpha) on the training residues (F[is_tr], y[is_tr]),
    #       compute the RMSE on the validation residues, and return (best model, best alpha)
    raise NotImplementedError

if esm is not None:
    # TODO: (1) baseline: predict the training mean RMSF for every test residue; report RMSE
    #       (2) one-hot and ESM ridge models on rmsf: test Pearson r and RMSE
    #       (3) the same two models on rmsf_z (within-domain z-scores): test Pearson r
    #       (4) parity plot of ESM predictions on the test residues; RMSF profile of one test domain
    pass
""", r"""
from sklearn.linear_model import Ridge

ALPHAS = np.logspace(-2, 4, 13)

def rmse_np(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))

def fit_ridge_val(F, y):
    best = None
    for alpha in ALPHAS:
        m = Ridge(alpha=alpha).fit(F[is_tr], y[is_tr])
        err = rmse_np(m.predict(F[is_va]), y[is_va])
        if best is None or err < best[0]:
            best = (err, alpha, m)
    return best[2], best[1]

if esm is not None:
    y_te = rmsf[is_te]
    base = rmsf[is_tr].mean()
    print(f"training-mean baseline: test RMSE {rmse_np(np.full(is_te.sum(), base), y_te):.2f} Å")
    record("esm_mean_rmse", rmse_np(np.full(is_te.sum(), base), y_te))
    preds = {}
    for name, F in [("onehot", onehot), ("esm", E)]:
        m, alpha = fit_ridge_val(F, rmsf)
        preds[name] = m.predict(F[is_te])
        r = np.corrcoef(preds[name], y_te)[0, 1]
        print(f"{name:6s} ridge (alpha {alpha:g}): test r {r:.2f}, RMSE {rmse_np(preds[name], y_te):.2f} Å")
        record(f"esm_{name}_r", r)
        record(f"esm_{name}_rmse", rmse_np(preds[name], y_te))
        record(f"esm_{name}_alpha", alpha)
        mz, alpha_z = fit_ridge_val(F, rmsf_z)
        rz = np.corrcoef(mz.predict(F[is_te]), rmsf_z[is_te])[0, 1]
        print(f"{name:6s} ridge on within-domain z-scores (alpha {alpha_z:g}): test r {rz:.2f}")
        record(f"esm_{name}_rz", rz)

    # (a) parity plot, (b) RMSF profile of the test domain closest to the median length
    te_doms = np.where(esm["split"] == "test")[0]
    k_show = te_doms[np.argmin(np.abs(n_res[te_doms] - np.median(n_res[te_doms])))]
    sl = slice(offsets[k_show], offsets[k_show + 1])
    te_index = np.cumsum(is_te) - 1                       # position of a residue among test residues
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 1.6]})
    ax = axes[0]
    ax.plot(y_te, preds["esm"], ".", ms=2, alpha=0.3)
    lim = [0, np.quantile(y_te, 0.99)]
    ax.plot(lim, lim, "k-", lw=1)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("MD Cα RMSF (Å)")
    ax.set_ylabel("Predicted Cα RMSF (Å)")
    ax = axes[1]
    idx = np.arange(n_res[k_show]) + 1
    ax.plot(idx, rmsf[sl], "k-", label="MD (mdCATH)")
    ax.plot(idx, preds["esm"][te_index[sl]], "-", color="C1", label="ESM-2 ridge")
    ax.plot(idx, preds["onehot"][te_index[sl]], "-", color="C2", label="One-hot ridge")
    ax.set_xlabel("Residue number")
    ax.set_ylabel("Cα RMSF (Å)")
    ax.legend()
    for ax, letter in zip(axes, "ab"):
        ax.text(-0.12, 1.02, letter, transform=ax.transAxes, fontweight="bold")
    fig.tight_layout()
    plt.show()
    print(f"a, test residues; b, test domain {esm['domain'][k_show]} ({n_res[k_show]} residues)")
""")

md2(r"""
**Questions (optional).** How much better is the ESM-2 embedding than the one-hot baseline, in
absolute RMSF and within domains? The embedding is computed from the **sequence only**: what does
that mean for a protein that has two conformations with different flexibility, or for the same
protein at a higher temperature? (Week 9: AlphaFold also starts from sequence representations of
this kind; Week 10: generative models produce whole ensembles.)

""" + ANSWER, r"""
**Questions (optional).** How much better is the ESM-2 embedding than the one-hot baseline, in
absolute RMSF and within domains? The embedding is computed from the **sequence only**: what does
that mean for a protein that has two conformations with different flexibility, or for the same
protein at a higher temperature? (Week 9: AlphaFold also starts from sequence representations of
this kind; Week 10: generative models produce whole ensembles.)

**Model answer.** On the test domains, predicting the training mean gives RMSE
@@esm_mean_rmse:.2f@@ Å. The one-hot model is no better (r = @@esm_onehot_r:.2f@@, RMSE
@@esm_onehot_rmse:.2f@@ Å): amino-acid identity alone says almost nothing about flexibility. The
ESM-2 ridge model reaches r = @@esm_esm_r:.2f@@, RMSE @@esm_esm_rmse:.2f@@ Å. Within domains
(z-scored RMSF) the gap is similar: one-hot r = @@esm_onehot_rz:.2f@@, ESM-2 r = @@esm_esm_rz:.2f@@.
The embedding carries sequence context — terminal tails, loops between conserved segments, likely
secondary structure — which is what marks the floppy residues. The validation set contains one
outlier, @@esm_out_name:@@ (mean RMSF @@esm_out_mean:.1f@@ Å vs a median domain mean of
@@esm_median_dom:.1f@@ Å); because $\alpha$ is chosen on validation RMSE, that single domain has
an outsized influence on the choice, a reminder to look at the data behind a metric.
Limits: the embedding is one fixed vector per residue computed from sequence alone, so it cannot
tell two conformations, two ligand states or two temperatures of the same sequence apart. At best
it predicts an average flexibility pattern at the simulated temperature (320 K), not the ensemble.
This is the bridge to Week 9 (structure prediction from sequence representations) and Week 10
(ensembles).
""")

# =============================================================================================
# Part 7: AI log and deliverables
# =============================================================================================
md(r"""
## AI-use log

For every use of an AI assistant in this lab, one line: what you asked, what was wrong or
missing in the answer, and what you changed. Write "none" if you did not use one.

| Part | What I asked | What was wrong / missing | What I changed |
|---|---|---|---|
| | | | |

## Deliverables checklist

- [ ] **Invariance tests** (Part 1): your three test functions, the controls passing/failing as
  expected, the results table for XYZMLP, DistMLP and GNN, and the answers to the graded questions.
- [ ] **GNN results table with error bars** (Part 3.5): mean ± SD over seeds from your
  `W5_seed_results.csv`, with the reconciliation of your prediction; the locality fix (3.3).
- [ ] **Break-the-model report** (Part 5): table plus explanation.
- [ ] **Leaderboard CSV** (Part 3.6): `leaderboard_<your_name>.csv` with columns `id,pb_pred`.
- [ ] **AI-audit findings**: in the separate notebook `W5_AI_Audit.ipynb`.
- [ ] AI-use log above.
- [ ] Figures: no titles; axis labels in sentence case with units.
""")

code(r"""
print(f"notebook run time: {(time.time() - NOTEBOOK_START) / 60:.1f} min on {device}")
record("nb_minutes", (time.time() - NOTEBOOK_START) / 60)
""")

# =============================================================================================
nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
nbf.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells, {'solutions' if SOL else 'student'})")
