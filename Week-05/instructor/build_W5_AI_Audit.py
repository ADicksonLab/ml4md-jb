"""Build W5_AI_Audit.ipynb (student) and W5_AI_Audit_KEY.ipynb (instructor key).

Regenerate from Week-05/:
    /home/josh/git/ml4md-jb/environment/.pixi/envs/default/bin/python instructor/build_W5_AI_Audit.py
then execute both notebooks with nbconvert (see the command at the bottom of this file).

The "AI-written" pipeline (AI_CELLS) is shared verbatim by both notebooks. It contains three seeded bugs:
  1. padded neighbor slots (index 0, distance 0) are summed without the mask  -> permutation invariance breaks
  2. coordinates converted to nm while CUTOFF = 10.0 is in Angstrom            -> every pair is a neighbor
  3. BatchNorm1d across molecules + predict() never calls model.eval()         -> predictions depend on the batch,
                                                                                 validation data leak into running stats
Everything else in the AI code is intended to be correct (see "not bugs" in the key).
"""
import os
import nbformat as nbf
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = os.path.dirname(os.path.abspath(__file__))
WEEK = os.path.dirname(HERE)

md = lambda s: new_markdown_cell(s.strip("\n"))
code = lambda s: new_code_cell(s.strip("\n"))

# =============================================================================================== shared cells
SETUP = r'''
import os
import sys
import time

sys.path.insert(0, os.getcwd())          # lets Python find course_style.py next to this notebook
import matplotlib.pyplot as plt
from course_style import apply_course_style

apply_course_style()
t_notebook_start = time.time()
'''

AI_CELL_1 = r'''
# AI cell 1 of 5 (response from the AI assistant, pasted unchanged): configuration and data
# GNN property prediction for the aq15 peptide (15 C-alpha atoms per structure).
#
# Pipeline overview
#   1. load C-alpha coordinates and the target from data/aq15_w5.npz
#   2. build a fixed-size neighbor list for every atom (radius cutoff)
#   3. message-passing GNN (SchNet-style radial basis + MLP messages)
#   4. train with Adam + cosine schedule, report validation RMSE
#
# All lengths are handled in nanometres so that coordinates and the target (Rg, nm)
# share one unit system, which avoids unit-mixing errors downstream.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

DATA_FILE = "data/aq15_w5.npz"
TARGET = "rgyr"          # C-alpha radius of gyration (nm)
CUTOFF = 10.0            # Å; standard radial cutoff for protein GNNs
MAX_NEIGHBORS = 16       # fixed neighbor slots per atom -> static tensor shapes (fast on GPU)
N_HIDDEN = 64
N_LAYERS = 3
N_RBF = 16
EPOCHS = 30
LR = 2e-3
BATCH_SIZE = 64
SEED = 0

RES_INDEX = {"ALA": 0, "GLN": 1}


def load_split(split, target=TARGET):
    """Return coordinates (B, 15, 3), residue types (B, 15) and target values (B,)."""
    data = np.load(DATA_FILE)
    sel = data["split"] == split
    # The npz stores coordinates in Angstrom; convert to nm for consistency with the target.
    xyz = data["xyz_ca"][sel] / 10.0
    res = np.array([RES_INDEX[r] for r in data["res_names"]])
    x = torch.tensor(xyz, dtype=torch.float32, device=device)
    z = torch.tensor(res, device=device).expand(len(xyz), -1).clone()
    y = torch.tensor(data[target][sel], dtype=torch.float32, device=device)
    return x, z, y


x_train, z_train, y_train = load_split("train")
x_val, z_val, y_val = load_split("val")
print(f"train: {len(y_train)} structures, val: {len(y_val)} structures")
'''

AI_CELL_2 = r'''
# AI cell 2 of 5: graph construction
def build_neighbor_list(x, cutoff=CUTOFF, max_neighbors=MAX_NEIGHBORS):
    """Fixed-size radius neighbor list.

    x : (B, N, 3) coordinates.
    Returns
      idx  (B, N, K) index j of each neighbor of atom i
      dist (B, N, K) distance |r_i - r_j|
      mask (B, N, K) True where the slot holds a real neighbor (inside the cutoff)
    with K = max_neighbors. Slots are filled nearest-first, so the list is deterministic.
    """
    B, N, _ = x.shape
    dist = torch.cdist(x, x)                                     # (B, N, N) pair distances
    self_pair = torch.eye(N, dtype=torch.bool, device=x.device)
    dist = dist.masked_fill(self_pair, float("inf"))             # exclude i == j
    dist, idx = dist.sort(dim=-1)                                # nearest neighbors first
    k = min(max_neighbors, N - 1)
    dist, idx = dist[..., :k], idx[..., :k]
    mask = dist < cutoff
    # Pad to exactly max_neighbors slots so that every atom has the same shape.
    pad = max_neighbors - k
    idx = F.pad(idx, (0, pad), value=0)
    dist = F.pad(dist, (0, pad), value=0.0)
    mask = F.pad(mask, (0, pad), value=False)
    # Empty slots point at atom 0 with distance 0: always a valid index, and no NaNs.
    idx = idx.masked_fill(~mask, 0)
    dist = dist.masked_fill(~mask, 0.0)
    return idx, dist, mask


def radial_basis(dist, cutoff=CUTOFF, n_rbf=N_RBF):
    """Gaussian radial basis functions times a smooth cosine envelope (SchNet/PhysNet style)."""
    centers = torch.linspace(0.0, cutoff, n_rbf, device=dist.device)
    gamma = (n_rbf / cutoff) ** 2
    envelope = 0.5 * (torch.cos(torch.pi * dist / cutoff) + 1.0)   # goes smoothly to 0 at the cutoff
    return torch.exp(-gamma * (dist[..., None] - centers) ** 2) * envelope[..., None]


# Sanity check on 100 training structures (a compact peptide is densely connected at this cutoff).
idx, dist, mask = build_neighbor_list(x_train[:100])
print(f"average neighbors per atom: {mask.sum(-1).float().mean():.2f} "
      f"of {x_train.shape[1] - 1} possible (cutoff {CUTOFF})")
'''

AI_CELL_3 = r'''
# AI cell 3 of 5: the model
class MessagePassingLayer(nn.Module):
    """m_ij = phi_m([h_i, h_j, rbf(d_ij)]);  h_i <- h_i + phi_h([h_i, mean_j m_ij])."""

    def __init__(self, n_hidden=N_HIDDEN, n_rbf=N_RBF):
        super().__init__()
        self.phi_m = nn.Sequential(nn.Linear(2 * n_hidden + n_rbf, n_hidden), nn.SiLU(),
                                   nn.Linear(n_hidden, n_hidden))
        self.phi_h = nn.Sequential(nn.Linear(2 * n_hidden, n_hidden), nn.SiLU(),
                                   nn.Linear(n_hidden, n_hidden))

    def forward(self, h, idx, edge_attr, mask):
        B, N, K = idx.shape
        batch_index = torch.arange(B, device=h.device)[:, None, None]
        h_j = h[batch_index, idx]                                  # (B, N, K, H) neighbor features
        h_i = h[:, :, None, :].expand(-1, -1, K, -1)                # (B, N, K, H) receiving atom
        m_ij = self.phi_m(torch.cat([h_i, h_j, edge_attr], dim=-1)) # messages
        n_neighbors = mask.sum(dim=-1, keepdim=True).clamp(min=1)   # real neighbors only
        m_i = m_ij.sum(dim=2) / n_neighbors                         # mean over neighbors
        return h + self.phi_h(torch.cat([h, m_i], dim=-1))          # residual update


class AQ15GNN(nn.Module):
    """Invariant GNN: distances only (rotation/translation invariant), sum readout (permutation invariant)."""

    def __init__(self, n_hidden=N_HIDDEN, n_layers=N_LAYERS, n_rbf=N_RBF, cutoff=CUTOFF):
        super().__init__()
        self.cutoff, self.n_rbf = cutoff, n_rbf
        self.embed = nn.Embedding(len(RES_INDEX), n_hidden)
        self.layers = nn.ModuleList([MessagePassingLayer(n_hidden, n_rbf) for _ in range(n_layers)])
        # BatchNorm on the pooled molecular features keeps the readout well conditioned
        # across very different conformations (compact vs. extended).
        self.readout = nn.Sequential(nn.Linear(n_hidden, n_hidden), nn.BatchNorm1d(n_hidden),
                                     nn.SiLU(), nn.Linear(n_hidden, 1))

    def forward(self, x, z):
        idx, dist, mask = build_neighbor_list(x, self.cutoff)
        edge_attr = radial_basis(dist, self.cutoff, self.n_rbf)
        h = self.embed(z)                                          # (B, N, H)
        for layer in self.layers:
            h = layer(h, idx, edge_attr, mask)
        return self.readout(h.sum(dim=1)).squeeze(-1)              # sum over atoms -> invariant
'''

AI_CELL_4 = r'''
# AI cell 4 of 5: training and evaluation
def predict(model, x, z, batch_size=BATCH_SIZE):
    """Model output (standardized units) for many structures, in mini-batches."""
    with torch.no_grad():                                          # inference only: no gradients
        return torch.cat([model(x[k:k + batch_size], z[k:k + batch_size])
                          for k in range(0, len(x), batch_size)])


def evaluate(model, x, z, y, y_mean, y_std):
    """RMSE in the target's units."""
    y_pred = predict(model, x, z) * y_std + y_mean
    return torch.sqrt(((y_pred - y) ** 2).mean()).item()


def train_model(model, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE, seed=SEED):
    torch.manual_seed(seed)
    # Standardize the target with training statistics only (no leakage).
    y_mean, y_std = y_train.mean(), y_train.std()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(y_train), device=device)
        total = 0.0
        for k in range(0, len(order), batch_size):
            b = order[k:k + batch_size]
            loss = F.mse_loss(model(x_train[b], z_train[b]), (y_train[b] - y_mean) / y_std)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        sched.step()
        val_rmse = evaluate(model, x_val, z_val, y_val, y_mean, y_std)
        history.append((total / len(order), val_rmse))
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"epoch {epoch:3d}   train loss {total / len(order):.4f}   val RMSE {val_rmse:.4f}")
    return history, (y_mean, y_std)
'''

AI_CELL_5 = r'''
# AI cell 5 of 5: train, report, plot, self-check
torch.manual_seed(SEED)
model = AQ15GNN().to(device)
print(f"{sum(p.numel() for p in model.parameters())} trainable parameters")
t0 = time.time()
history, (y_mean, y_std) = train_model(model)
print(f"training time: {time.time() - t0:.0f} s")
val_rmse = evaluate(model, x_val, z_val, y_val, y_mean, y_std)
print(f"Final validation RMSE: {val_rmse:.4f} nm (spread of the target: std {y_val.std():.4f} nm)")

y_pred = predict(model, x_val, z_val) * y_std + y_mean
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.plot(range(1, len(history) + 1), [h[1] for h in history])
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Validation RMSE (nm)")
ax2.scatter(y_val.cpu(), y_pred.cpu(), s=4, alpha=0.4)
lims = [y_val.min().item(), y_val.max().item()]
ax2.plot(lims, lims, "k--", lw=1)
ax2.set_xlabel("True radius of gyration (nm)")
ax2.set_ylabel("Predicted radius of gyration (nm)")
fig.tight_layout()
plt.show()

# Self-check: the prediction must not change when the peptide is rotated.
R = torch.linalg.qr(torch.randn(3, 3, device=device))[0]
diff = (predict(model, x_val @ R.T, z_val) - predict(model, x_val, z_val)).abs().max().item()
print(f"rotation invariance: max |change| = {diff:.2e}  ->  {'PASS' if diff < 1e-3 else 'FAIL'}")
'''

AI_CELLS = [AI_CELL_1, AI_CELL_2, AI_CELL_3, AI_CELL_4, AI_CELL_5]
n_ai_lines = sum(len(c.strip("\n").splitlines()) for c in AI_CELLS)


def find_line(cell_no, snippet):
    """1-based line number of the first line of AI cell `cell_no` that contains `snippet`."""
    for n, line in enumerate(AI_CELLS[cell_no - 1].strip("\n").splitlines(), start=1):
        if snippet in line:
            return n
    raise ValueError(snippet)


LOC = {
    "pad": (2, find_line(2, "idx = idx.masked_fill(~mask, 0)")),
    "sum": (3, find_line(3, "m_i = m_ij.sum(dim=2) / n_neighbors")),
    "nm": (1, find_line(1, "xyz = data[\"xyz_ca\"][sel] / 10.0")),
    "cut": (1, find_line(1, "CUTOFF = 10.0")),
    "bn": (3, find_line(3, "nn.BatchNorm1d(n_hidden)")),
    "nograd": (4, find_line(4, "with torch.no_grad():")),
}

TESTS = r'''
# Trusted symmetry tests (copied from the lab). Each returns (passed, largest |change| in model output units).
# They put the model in evaluation mode while they run and restore the mode it was in afterwards.
def random_rotation():
    """Uniform random 3x3 rotation matrix (QR of a Gaussian matrix, determinant fixed to +1)."""
    q, r = torch.linalg.qr(torch.randn(3, 3))
    q = q * torch.sign(torch.diagonal(r))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


@torch.no_grad()
def test_rotation(model, x, z, tol=1e-3, n_trials=5):
    was_training = model.training
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        R = random_rotation().to(x.device)
        worst = max(worst, (model(x @ R.T, z) - y0).abs().max().item())
    model.train(was_training)
    return worst < tol, worst


@torch.no_grad()
def test_translation(model, x, z, tol=1e-3, n_trials=5, shift=1.0):
    """shift: typical size of the random translation, in the units of x."""
    was_training = model.training
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        t = shift * torch.randn(1, 1, 3, device=x.device)
        worst = max(worst, (model(x + t, z) - y0).abs().max().item())
    model.train(was_training)
    return worst < tol, worst


@torch.no_grad()
def test_permutation(model, x, z, tol=1e-3, n_trials=5):
    """Relabel the atoms: coordinates and residue types are permuted together."""
    was_training = model.training
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        p = torch.randperm(x.shape[1], device=x.device)
        worst = max(worst, (model(x[:, p], z[:, p]) - y0).abs().max().item())
    model.train(was_training)
    return worst < tol, worst


def renumber_atoms(x, z, seed=0):
    """Give every structure its own random atom order (same molecule, different numbering)."""
    g = torch.Generator().manual_seed(seed)
    order = torch.argsort(torch.rand(x.shape[0], x.shape[1], generator=g), dim=1).to(x.device)
    return (torch.gather(x, 1, order[..., None].expand(-1, -1, 3)), torch.gather(z, 1, order))
'''

# =============================================================================================== student notebook
INTRO = r'''
# Week 5 lab, part B: audit an AI-written GNN pipeline

**BMB 961, Machine Learning for Molecular Dynamics: Thursday Feb 18, 2027.**

AI coding assistants write plausible machine-learning code quickly: confident comments, tidy docstrings, a training
curve that goes down and a self-check that prints PASS. You may use them in this course, but **you are responsible for
every line**. In the first part of today's lab you wrote invariance tests for molecular models. Here you use those
tests, and some unit bookkeeping, on code you did not write.

**The scenario.** A classmate typed this request into an AI assistant:

> *Write a PyTorch pipeline that trains a message-passing graph neural network to predict the C-alpha radius of
> gyration of the aq15 peptide conformations in `data/aq15_w5.npz`. Use a 10 Å radius cutoff for the graph and a
> fixed-size neighbor list so that it runs fast on a GPU, and report the RMSE on the validation split in the file.*

The answer (AI cells 1 to 5 below, pasted unchanged) runs without errors, the training loss goes down, the validation
RMSE looks plausible and the assistant's own self-check passes. It contains **three bugs that we seeded on purpose**.
Each one is a mistake we have seen in real AI output and in real research code.

**What you hand in** (this notebook, executed). For **each** bug, a short report (Part 3) with

1. **Symptom**: what goes wrong, observed in a cell you ran.
2. **Test**: the code that exposes it, and its output.
3. **Root cause**: which line of which AI cell, and why it is wrong (2 to 4 sentences).
4. **Fix**: the smallest change that removes the bug, made in your copy of the code (Part 2).
5. **Effect of the fix on the validation RMSE**: the numbers before and after, from `report()` (Part 2).

Then a short reflection (Part 4) and your AI-use log entry. Collapsible **hints** are below the experiments;
using them costs no points. The bugs interact: fixing one can change what another one does.
'''

UNITS = r'''
## Units and symbols

| Symbol | Meaning | Units |
|---|---|---|
| $N$ | number of C-alpha (Cα) atoms per structure, 15 for aq15 | none |
| $\mathbf{r}_i$ | position of Cα atom $i$ (x, y, z) | Å in `data/aq15_w5.npz` |
| $d_{ij} = \lvert \mathbf{r}_i - \mathbf{r}_j \rvert$ | distance between atoms $i$ and $j$ | same as $\mathbf{r}$ |
| $r_c$ | cutoff radius of the graph | must be the same unit as $d_{ij}$ |
| $\mathcal{N}(i)$, $n_i$ | the set of neighbors of atom $i$, and how many there are | none |
| $K$ | number of neighbor *slots* per atom in a fixed-size neighbor list (`MAX_NEIGHBORS`) | none |
| $\mathbf{h}_i$ | feature vector of atom $i$ (64 numbers) | none |
| $\mathbf{m}_{ij}$ | message from atom $j$ to atom $i$ (64 numbers) | none |
| $R_g$ | Cα radius of gyration, the target | nm |
| $\hat{y}_s$, $y_s$ | predicted and true $R_g$ of structure $s$ | nm |
| RMSE | root-mean-square error over the validation structures | nm |

Conversion: 1 nm = 10 Å. A Cα–Cα distance between neighboring residues, 3.8 Å, is 0.38 nm.

## What the pipeline is supposed to compute

This is the same message-passing network as in the lecture and the first part of the lab.

**Neighbors.** Atom $j$ is a neighbor of atom $i$ if it is a different atom closer than the cutoff:

$$\mathcal{N}(i) = \{\, j \neq i \;:\; d_{ij} < r_c \,\}, \qquad n_i = \text{number of atoms in } \mathcal{N}(i).$$

**Aggregation.** Each atom averages the messages it receives from its real neighbors:

$$\mathbf{a}_i = \frac{1}{n_i} \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}.$$

In words: add up the messages from the atoms inside the cutoff and divide by how many there were. A mean over a set
does not depend on the order in which the set is listed.

**Readout.** After the message-passing layers, the prediction is computed from the sum of all atom features,
$\hat{y} = \phi_\mathrm{out}\left(\sum_{i=1}^{N} \mathbf{h}_i\right)$, where $\phi_\mathrm{out}$ is a small neural network.
A sum over atoms does not depend on how the atoms are numbered, so the prediction should not either.

**Worked example.** Four atoms on a line at $x$ = 0, 3.8, 7.6 and 10.0 Å, cutoff $r_c$ = 5 Å. The distances below
5 Å are 0–1 (3.8 Å), 1–2 (3.8 Å) and 2–3 (2.4 Å), so the neighbor lists are
$\mathcal{N}(0) = \{1\}$, $\mathcal{N}(1) = \{0, 2\}$, $\mathcal{N}(2) = \{1, 3\}$, $\mathcal{N}(3) = \{2\}$.
Use the distance itself as a toy one-number message, $m_{ij} = d_{ij}$. Then for atom 2,
$a_2 = (3.8 + 2.4)/2$ = 3.1 Å. The cell below does the same calculation for every atom.
'''

WORKED_NBR = r'''
import numpy as np

x_line = np.array([0.0, 3.8, 7.6, 10.0])               # positions on a line (Å)
r_c = 5.0                                              # cutoff (Å)
d = np.abs(x_line[:, None] - x_line[None, :])          # d[i, j] = distance between atoms i and j (Å)
for i in range(len(x_line)):
    neighbors = [j for j in range(len(x_line)) if j != i and d[i, j] < r_c]     # N(i)
    n_i = len(neighbors)
    a_i = sum(d[i, j] for j in neighbors) / n_i                                 # mean message, m_ij = d_ij
    print(f"atom {i}: N(i) = {neighbors}, n_i = {n_i}, a_i = {a_i:.2f} Å")
'''

BN_BACKGROUND = r'''
## Background: a layer that looks at the whole batch

Most layers act on one structure at a time. **Batch normalization** (`nn.BatchNorm1d`) is different: in training it
rescales each feature using the other structures in the same mini-batch. For one feature $u$ and a mini-batch of
$B$ structures with values $u_1, \dots, u_B$:

$$\mu_\mathcal{B} = \frac{1}{B}\sum_{s=1}^{B} u_s, \qquad
\sigma^2_\mathcal{B} = \frac{1}{B}\sum_{s=1}^{B} (u_s - \mu_\mathcal{B})^2, \qquad
\hat{u}_s = \frac{u_s - \mu_\mathcal{B}}{\sqrt{\sigma^2_\mathcal{B} + \epsilon}}.$$

In words: subtract the batch average and divide by the batch spread, so that the feature has mean 0 and spread 1
within the batch. $\epsilon = 10^{-5}$ prevents division by zero. The layer then multiplies by a learned scale and
adds a learned shift (both start at 1 and 0). $u$ has whatever units the previous layer produced; $\hat{u}$ has none.

PyTorch layers have two modes. `model.train()` switches to **training mode**, where BatchNorm uses $\mu_\mathcal{B}$ and
$\sigma^2_\mathcal{B}$ of the current batch and also updates a stored *running average* of them. `model.eval()` switches
to **evaluation mode**, where BatchNorm uses the stored running averages instead. `torch.no_grad()` only turns off
gradient tracking; it does **not** change the mode.

**Worked example.** One feature, three structures in a batch, $u$ = 1, 2, 6. Then $\mu_\mathcal{B}$ = 3,
$\sigma^2_\mathcal{B} = (4 + 1 + 9)/3$ = 4.67, $\sqrt{\sigma^2_\mathcal{B}}$ = 2.16, and
$\hat{u}$ = −2/2.16, −1/2.16, 3/2.16 = −0.93, −0.46, 1.39. The cell checks this against PyTorch.
'''

WORKED_BN = r'''
import torch

u = torch.tensor([[1.0], [2.0], [6.0]])                # B = 3 structures, one feature each
mu_B = u.mean()
var_B = ((u - mu_B) ** 2).mean()
u_hat = (u - mu_B) / torch.sqrt(var_B + 1e-5)
print(f"by hand : mu_B = {mu_B:.2f}, var_B = {var_B:.2f}, u_hat = {u_hat.squeeze().numpy().round(2)}")

bn = torch.nn.BatchNorm1d(1)                           # learned scale 1, shift 0 at the start
bn.train()
print(f"PyTorch : u_hat = {bn(u).detach().squeeze().numpy().round(2)} (training mode)")
'''

SETUP_MD = r'''
## Setup

Run this cell first. The device (GPU or CPU) is chosen by AI cell 1. On a CPU-only ICER OnDemand session, training
takes longer than on a GPU; you can lower `EPOCHS` in your own copy for quick checks, but report final numbers with
`EPOCHS = 30`.
'''

AI_MD = r'''
## The AI's answer (do not edit these cells)

AI cells 1 to 5 are the assistant's response, pasted unchanged. Line numbers in your bug reports refer to these cells
(the first line of each cell, `# AI cell ... `, is line 1). In JupyterLab, turn on line numbers with
*View → Show Line Numbers*.
'''

AI_AFTER = r'''
The assistant's summary, also pasted unchanged:

> *The pipeline trains a SchNet-style invariant GNN on the C-alpha coordinates. Rotation invariance is verified by the
> self-check, and permutation invariance follows from the sum readout. A fixed-size neighbor list keeps tensor shapes
> static for GPU efficiency, padded slots are handled safely, and BatchNorm stabilizes the readout. Target
> standardization uses training statistics only, so there is no leakage.*
'''

PART1 = r'''
---
## Part 1: experiments

Below are the trusted symmetry tests from the first part of the lab, plus a helper `renumber_atoms` that gives every
structure its own random atom numbering. Nothing in this part is run for you. Use them, write your own checks, and add
cells wherever you like.

**Where to start**

1. Run the invariance tests from the lab on the trained `model` (64 validation structures are enough:
   `x_val[:64], z_val[:64]`).
2. Check units. For every number in the AI code that has a unit, write down which unit it is actually in when it
   is used.
3. A trained model is a function: the same structure should always get the same prediction. Check that this is true
   of the predictions this pipeline makes, the way it makes them.
'''

HINTS = r'''
<details><summary><b>Hint for experiment 1</b> (if a test fails)</summary>

Shrink the problem. Take one structure and look at what the model receives for one atom: print `idx`, `dist` and
`mask` from `build_neighbor_list` for that atom. Which numbers would change if the atoms were numbered differently?
Then follow those numbers through `MessagePassingLayer.forward` line by line.
</details>

<details><summary><b>Hint for experiment 2</b> (units)</summary>

How many Cα atoms lie within 10 Å of a given Cα atom in aq15? Compute that yourself, directly from
`np.load("data/aq15_w5.npz")["xyz_ca"]` (which is in Å), and compare it with the sanity-check line printed by AI
cell 2. The distance between consecutive Cα atoms, 3.8 Å, is a useful ruler.
</details>

<details><summary><b>Hint for experiment 3</b> (same structure, same answer?)</summary>

Predict validation structure 0 twice with the pipeline's `predict`: once together with structures 1–63, and once
together with 63 other structures. Then check which mode (`model.training`) the model is in when `predict` runs, and
re-read the background section on batch normalization.
</details>
'''

PART2 = r'''
---
## Part 2: your fixed pipeline

Do **not** edit the AI cells. Instead:

1. copy each function or class you need to change (from `def`/`class` to its last line) into the cell below;
2. edit your copy, and mark every changed line with a comment starting `# FIX:`;
3. re-run the cell, retrain (template below) and measure with `report()`.

Python looks names up when the code *runs*. Once you redefine `MessagePassingLayer` or `predict` here, every model
created afterwards uses your version, and `train_model` and `evaluate` call your `predict`. If you redefine
`load_split`, re-run the two `load_split(...)` lines so that `x_train`, `x_val`, ... are rebuilt. Models that were
already created keep their old layers.
'''

YOUR_FIXES = r'''
# Your fixes go here (copies of AI functions/classes, each changed line marked "# FIX: ...").
'''

REPORT = r'''
def report(model, y_mean, y_std, label):
    """Validation RMSE (nm), measured with the pipeline's own evaluate(): on the validation set as stored,
    and with every structure's atoms renumbered. Trusted helper; do not edit."""
    x_r, z_r = renumber_atoms(x_val, z_val)
    rmse = evaluate(model, x_val, z_val, y_val, y_mean, y_std)
    rmse_renumbered = evaluate(model, x_r, z_r, y_val, y_mean, y_std)
    print(f"{label:40s} val RMSE {rmse:.4f} nm | atoms renumbered {rmse_renumbered:.4f} nm")
    return rmse, rmse_renumbered


report(model, y_mean, y_std, "AI pipeline as delivered");
'''

RETRAIN = r'''
# Template: retrain after each fix and record the result (about 1 min per run on a GPU).
# Keep EPOCHS = 30 and SEED = 0 so that your numbers can be compared with the line above.
#
# torch.manual_seed(SEED)
# model_fix1 = AQ15GNN().to(device)                      # pass cutoff=... if you change the cutoff
# history_fix1, (y_mean_fix1, y_std_fix1) = train_model(model_fix1)
# report(model_fix1, y_mean_fix1, y_std_fix1, "after fix 1");
'''

TABLE = r'''
**Results table** (fill in from your `report()` lines; one row per retraining, fixes applied cumulatively, in the order
you found them):

| Model | Fixes applied | Val RMSE (nm) | Val RMSE, atoms renumbered (nm) |
|---|---|---|---|
| AI pipeline as delivered | none | | |
| | | | |
| | | | |
| | | | |
'''

PART3 = r'''
---
## Part 3: bug reports

One report per bug, in the order you found them. The test must be a cell **you** ran (code and output), not just the
`report()` line: `report()` shows that *something* changed, your test shows *which* problem and *why*.
'''


def bug_report(letter):
    return [md(f'''
### Bug report {letter}

- **Symptom** (what you observed, with numbers):
- **Test** (the cell below; what its output shows):
- **Root cause** (AI cell and line number, the line itself, and 2 to 4 sentences on why it is wrong):
- **Fix** (the changed line(s) in your Part 2 cell):
- **Effect on the validation RMSE** (before → after, in nm, from `report()`; also say whether the renumbered-atoms
  RMSE changed):
'''), code(f"# Test for bug {letter}\n")]


PART4 = r'''
---
## Part 4: reflection (answer briefly)

1. The assistant's self-check printed PASS. Why could that check not catch any of the three bugs? For each bug,
   name the simplest test that *would* have caught it (one sentence each).
2. Did every fix lower the validation RMSE? If one did not, explain why it is still the right fix, and what you
   would change next (and why).
3. Which bug would do the most damage (a) on the leaderboard inputs, which are rotated, translated and shuffled
   structures; (b) on a 300-residue protein; (c) in a tool that predicts one structure at a time? One sentence each.

*Your answers:*

1.
2.
3.
'''

AI_LOG = r'''
---
## AI-use log (required)

Add an entry for this lab to your AI-use log (template: `Week-01/W1_AI_use_log_template.md`). If you used an AI
assistant while hunting the bugs, record:

- **what you asked** (paste or summarize the prompt);
- **what it got wrong or missed** (did it find all three bugs? did it invent a bug that is not there? did it
  propose a "fix" that only hides the symptom?);
- **what you changed or verified yourself**.

If you did not use one, write "no AI use for the audit". Both answers are fine; an honest, specific log is what is
graded.
'''


def student_cells():
    cells = [md(INTRO), md(UNITS), code(WORKED_NBR), md(BN_BACKGROUND), code(WORKED_BN),
             md(SETUP_MD), code(SETUP), md(AI_MD)]
    cells += [code(c) for c in AI_CELLS]
    cells += [md(AI_AFTER), md(PART1), code(TESTS), md(HINTS),
              code("# Experiment 1: invariance tests\n"), code("# Experiment 2: units\n"),
              code("# Experiment 3: same structure, same answer?\n"),
              md(PART2), code(YOUR_FIXES), code(REPORT), code(RETRAIN), md(TABLE), md(PART3)]
    for letter in "ABC":
        cells += bug_report(letter)
    cells += [md(PART4), md(AI_LOG)]
    return cells

# =============================================================================================== key notebook
def loc(key):
    c, l = LOC[key]
    return f"AI cell {c}, line {l}"


KEY_INTRO = rf'''
# Week 5 AI audit: INSTRUCTOR KEY

> **Do not publish.** Answer key for `W5_AI_Audit.ipynb`. Keep it out of `_toc.yml` and out of the student book.

**Contents:** bug locations at a glance; one section per bug (diagnostic test with its real output, explanation,
minimal fix, retraining before/after); summary table and figure; what is *not* a bug; reflection answers; grading notes.

All numbers in this key are printed by its cells (executed in the pinned course environment, target = Cα radius of
gyration, 30 epochs, seed 0, single seed; the device is printed by AI cell 1). The AI cells and the trusted tests
are identical to the student notebook, so students who run the same cells on the same device get the same numbers
for the delivered model up to GPU nondeterminism (small differences in the last digits are normal; CPU and GPU runs
differ more).

## Bugs at a glance

Line numbers count the `# AI cell ...` comment as line 1. The AI code is {n_ai_lines} lines in 5 cells.

| # | Bug | Where | Offending line | Test that exposes it |
|---|---|---|---|---|
| 1 | Padded neighbor slots (index 0, distance 0) are summed without the mask; the mean divides by the number of *real* neighbors but sums *all* slots | {loc("sum")} (padding created in {loc("pad")}) | `m_i = m_ij.sum(dim=2) / n_neighbors` | permutation test fails; renumbered-atoms RMSE differs |
| 2 | Coordinates converted to nm, cutoff (and radial basis) still in Å: every pair is "within 10" | {loc("nm")} together with {loc("cut")} | `xyz = data["xyz_ca"][sel] / 10.0` with `CUTOFF = 10.0  # Å` | neighbor count = 14 of 14 instead of the count at 10 Å; nearest-neighbor distance 0.38 "Å" |
| 3 | BatchNorm across molecules + `predict()` never calls `model.eval()`: every evaluation runs in training mode | {loc("nograd")} (BatchNorm in {loc("bn")}) | `with torch.no_grad():` (no `model.eval()`) | same structure, two batches, two answers; `evaluate()` changes the running statistics; a single structure crashes |

There is no fourth bug. A list of things students often report that are *not* bugs is near the end.
'''

KEY_HELPERS = r'''
# Instructor measurement helpers (not in the student notebook).
from IPython.display import Markdown, display

RESULTS = []                                   # one row per trained model


def results_table(rows):
    """Markdown table with one column per model (rows = measured quantities)."""
    models = [r["model"] for r in rows]
    keys = [k for k in rows[0] if k != "model"]
    lines = ["| quantity | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    lines += ["| " + k + " | " + " | ".join(str(r[k]) for r in rows) + " |" for k in keys]
    return Markdown("\n".join(lines))


@torch.no_grad()
def rmse_eval_mode(model, x, z, y, y_mean, y_std, batch_size=512):
    """Validation RMSE (nm) with the model in evaluation mode (restores the mode afterwards)."""
    was_training = model.training
    model.eval()
    y_pred = torch.cat([model(x[k:k + batch_size], z[k:k + batch_size])
                        for k in range(0, len(x), batch_size)]) * y_std + y_mean
    model.train(was_training)
    return torch.sqrt(((y_pred - y) ** 2).mean()).item()


def record(label, model, history, y_mean, y_std, length_unit):
    """Store and print the numbers used in the before/after tables."""
    x_r, z_r = renumber_atoms(x_val, z_val)
    _, _, mask = build_neighbor_list(x_val[:200], model.cutoff)
    torch.manual_seed(961)
    perm_ok, perm_worst = test_permutation(model, x_val[:64], z_val[:64])
    row = {"model": label,
           "cutoff": f"{model.cutoff:g} {length_unit}",
           "mean neighbors per atom": round(mask.sum(-1).float().mean().item(), 2),
           "val RMSE reported by pipeline (nm)": round(history[-1][1], 4),
           "val RMSE, eval mode (nm)": round(rmse_eval_mode(model, x_val, z_val, y_val, y_mean, y_std), 4),
           "val RMSE, eval mode, atoms renumbered (nm)": round(rmse_eval_mode(model, x_r, z_r, y_val, y_mean, y_std), 4),
           "permutation test max change (nm)": float(f"{perm_worst * y_std.item():.2e}")}
    RESULTS.append(row)
    for k, v in row.items():
        print(f"  {k:45s} {v}")


print("Delivered model (trained in AI cell 5):")
record("0: as delivered", model, history, y_mean, y_std, "(meant as Å; x in nm)")

# Keep the delivered data (in nm) for the bug 3 diagnostics, which use the delivered model.
x_val_delivered, z_val_delivered, y_val_delivered = x_val, z_val, y_val
y_pred_delivered = y_pred.clone()             # what AI cell 5 plotted (pipeline's own predict)
'''

# ---------------------------------------------------------------------------------------------- bug 1
BUG1_MD = rf'''
---
## Bug 1: padded neighbor slots are not masked (permutation invariance breaks)

**Where:** {loc("sum")}, `m_i = m_ij.sum(dim=2) / n_neighbors`. The padding is created in {loc("pad")}
(`idx = idx.masked_fill(~mask, 0)`, and the next line sets those distances to 0).

**Diagnostic test:** the lab's three symmetry tests on 64 validation structures. The model output is in standardized
units; the cell converts the largest change to nm by multiplying by $\sigma_y$ (`y_std`, nm).
'''

BUG1_TEST = r'''
torch.manual_seed(961)
xs, zs = x_val[:64], z_val[:64]
for name, test in [("rotation", test_rotation), ("translation", test_translation), ("permutation", test_permutation)]:
    ok, worst = test(model, xs, zs)
    print(f"{name:12s} {'PASS' if ok else 'FAIL'}   largest change {worst:.2e} (standardized) = {worst * y_std:.2e} nm")
'''

BUG1_LOCALIZE_MD = r'''
Rotation and translation pass, permutation fails. Distances do not depend on numbering, so look at what *does*:
the neighbor slots. The cell prints the slots of one atom, and the size of the messages that real and padded slots
send in the first layer.
'''

BUG1_LOCALIZE = r'''
idx1, dist1, mask1 = build_neighbor_list(x_val[:1])
atom = 5
print(f"atom {atom}, neighbor index per slot : {idx1[0, atom].tolist()}")
print(f"atom {atom}, distance per slot (nm)  : {[round(v, 2) for v in dist1[0, atom].tolist()]}")
print(f"atom {atom}, mask per slot           : {mask1[0, atom].int().tolist()}")
n_pad = (~mask1).sum(-1).float().mean().item()
print(f"padding slots per atom: {n_pad:.2f} of {MAX_NEIGHBORS}; they point at atom 0 with distance 0")
print(f"radial basis at distance 0: largest value {radial_basis(torch.zeros(1, device=device)).max():.2f} "
      f"(the envelope is 1 at d = 0, not 0)")

with torch.no_grad():
    layer = model.layers[0]
    h = model.embed(z_val[:1])
    e1 = radial_basis(dist1, model.cutoff, model.n_rbf)
    K = idx1.shape[-1]
    h_j = h[torch.arange(1, device=device)[:, None, None], idx1]
    m_ij = layer.phi_m(torch.cat([h[:, :, None, :].expand(-1, -1, K, -1), h_j, e1], dim=-1))
print(f"mean |message| from real slots: {m_ij[mask1].abs().mean():.3f}; "
      f"from padding slots: {m_ij[~mask1].abs().mean():.3f}")
'''

BUG1_EXPLAIN = r'''
**Explanation.** A fixed-size neighbor list has $K$ = `MAX_NEIGHBORS` = 16 slots per atom, more than the 14 possible
partners in a 15-atom peptide, so some slots are always empty. The AI fills empty slots with index 0 and distance 0
(a safe *index*, as its comment says) and correctly computes the number of real neighbors $n_i$ from the mask. But the
sum over slots, `m_ij.sum(dim=2)`, adds **all** $K$ slots. Every padding slot sends a full-size message (the cell above
shows that padded messages are about as large as real ones), as if atom 0 sat on top of atom $i$ at distance 0. So
the code computes

$$\mathbf{a}_i^{\text{AI}} = \frac{1}{n_i}\Bigl(\sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij} + (K - n_i)\,\mathbf{m}_{i0}(d = 0)\Bigr)$$

instead of $\mathbf{a}_i = \frac{1}{n_i}\sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}$. Which atom is "atom 0" depends on how
the atoms are numbered, so the prediction depends on the numbering: permutation invariance is lost even though the
readout is a sum. The cosine envelope does not rescue it (it equals 1 at $d$ = 0), and padding with $d = r_c$ instead
would not either, because $\phi_m$ also sees $\mathbf{h}_0$ and has bias terms.

**Minimal fix:** multiply the messages by the mask before summing (one line in `MessagePassingLayer.forward`):

```python
m_ij = m_ij * mask[..., None]          # FIX: padded slots send no message
```

The fixed class is defined below. Because `AQ15GNN` looks `MessagePassingLayer` up when a model is created, every model
built from here on uses the fixed layer. A freshly initialized (untrained) model is enough to check the fix.
'''

BUG1_FIX = r'''
class MessagePassingLayer(nn.Module):
    """m_ij = phi_m([h_i, h_j, rbf(d_ij)]);  h_i <- h_i + phi_h([h_i, mean_j m_ij])."""

    def __init__(self, n_hidden=N_HIDDEN, n_rbf=N_RBF):
        super().__init__()
        self.phi_m = nn.Sequential(nn.Linear(2 * n_hidden + n_rbf, n_hidden), nn.SiLU(),
                                   nn.Linear(n_hidden, n_hidden))
        self.phi_h = nn.Sequential(nn.Linear(2 * n_hidden, n_hidden), nn.SiLU(),
                                   nn.Linear(n_hidden, n_hidden))

    def forward(self, h, idx, edge_attr, mask):
        B, N, K = idx.shape
        batch_index = torch.arange(B, device=h.device)[:, None, None]
        h_j = h[batch_index, idx]
        h_i = h[:, :, None, :].expand(-1, -1, K, -1)
        m_ij = self.phi_m(torch.cat([h_i, h_j, edge_attr], dim=-1))
        m_ij = m_ij * mask[..., None]                               # FIX: padded slots send no message
        n_neighbors = mask.sum(dim=-1, keepdim=True).clamp(min=1)
        m_i = m_ij.sum(dim=2) / n_neighbors
        return h + self.phi_h(torch.cat([h, m_i], dim=-1))


torch.manual_seed(961)
untrained = AQ15GNN().to(device)
for name, test in [("rotation", test_rotation), ("translation", test_translation), ("permutation", test_permutation)]:
    ok, worst = test(untrained, x_val[:64], z_val[:64])
    print(f"untrained model with fix 1, {name:12s} {'PASS' if ok else 'FAIL'}   largest change {worst:.2e}")
'''

BUG1_RETRAIN_MD = r'''
**Before/after.** Retrain with fix 1 only (bugs 2 and 3 still present; same seed and settings), then compare with the
delivered model. The renumbered-atoms RMSE is the validation set with every structure's atoms in a random order: the
same molecules, numbered differently.
'''

RETRAIN_FIX1 = r'''
torch.manual_seed(SEED)
model_fix1 = AQ15GNN().to(device)
history_fix1, (y_mean_fix1, y_std_fix1) = train_model(model_fix1)
record("1: + mask padding (fix 1)", model_fix1, history_fix1, y_mean_fix1, y_std_fix1, "(meant as Å; x in nm)")
display(results_table(RESULTS))
'''

BUG1_AFTER = r'''
**What to expect from students.** The permutation test (largest change, last row) is the decisive evidence: it drops
to round-off after the fix. With bug 2 still present, each atom has only 16 − 14 = 2 padding slots, so the effect on the
validation RMSE as stored is modest; its sign and size at a single seed are not meaningful. The validation set as stored
always lists the atoms in the same order as the training set, which is why bug 1 hides in an ordinary train/validation
split. The renumbered-atoms column shows what happens when the same molecules arrive numbered differently (a PDB file
written by another program, a different residue order in a multi-chain system): compare the two RMSE columns of row 0
with those of row 1. After fix 2 the number of padding slots per atom rises (see the "mean neighbors" row after fix 2:
padding = 16 − neighbors), so in the delivered code bug 1 becomes more damaging, not less, once the units are right.

Note for grading: the student `report()` uses the pipeline's own `evaluate()`, i.e. training-mode BatchNorm. While bug 3
is present, the renumbered-atoms RMSE there is barely different from the stored-order RMSE (in the executed student
notebook: see the `report()` line for the delivered model), because the batch normalization dominates the error. The
renumbering effect becomes clear in `report()` only after fix 3. Students who find bug 1 through the permutation test
and confirm it after fixing bug 3 have done it right.
'''

# ---------------------------------------------------------------------------------------------- bug 2
BUG2_MD = rf'''
---
## Bug 2: cutoff in Å, coordinates in nm (the graph is fully connected)

**Where:** {loc("nm")} converts the coordinates to nm (`/ 10.0`), while {loc("cut")} sets `CUTOFF = 10.0  # Å`.
`radial_basis` uses the same `CUTOFF`, so its Gaussians also span 0–10 *nm*.

**Diagnostic test:** count neighbors directly from the file (which is in Å, see `W5_build_notes.md`) and compare with
the AI's own sanity-check line (AI cell 2); measure a known distance in the pipeline's coordinates.
'''

BUG2_TEST = r'''
raw = np.load(DATA_FILE)
xyz_A = raw["xyz_ca"][raw["split"] == "train"]                        # straight from the file (Å)
D = np.linalg.norm(xyz_A[:100, :, None] - xyz_A[:100, None], axis=-1) # (100, 15, 15) distances (Å)
bonded_A = np.mean([D[:, i, i + 1].mean() for i in range(14)])
bonded_pipeline = (x_train[:100, 1:] - x_train[:100, :-1]).norm(dim=-1).mean().item()
expected_nbrs = ((D < 10.0).sum(-1) - 1).mean()                       # minus 1: an atom is not its own neighbor
_, _, mask_ai = build_neighbor_list(x_train[:100])
D_all = np.linalg.norm(xyz_A[:, :, None] - xyz_A[:, None], axis=-1)
print(f"consecutive Cα–Cα distance: {bonded_A:.2f} in the file (Å), {bonded_pipeline:.3f} in the pipeline's x_train")
print(f"neighbors per atom within 10 Å, from the file : {expected_nbrs:.2f}")
print(f"neighbors per atom in the pipeline (CUTOFF={CUTOFF:g}): {mask_ai.sum(-1).float().mean():.2f} of 14 possible")
print(f"largest Cα–Cα distance in the training set: {D_all.max():.1f} Å = {D_all.max() / 10:.2f} nm "
      f"(< CUTOFF = {CUTOFF:g} in the pipeline's units)")
'''

BUG2_EXPLAIN = r'''
**Explanation.** The consecutive Cα–Cα distance, a fixed 3.8 Å in every protein, comes out as about 0.38 in the
pipeline: the coordinates are in nm. The cutoff `CUTOFF = 10.0` is compared with those nm distances, so it acts as a
10 nm = 100 Å cutoff, larger than any distance in aq15. Every atom is a neighbor of every other atom (14 of 14,
printed by the AI's own sanity check, whose comment calls a densely connected graph expected). The comment at the top of AI
cell 1 ("one unit system ... avoids unit-mixing errors") is the root of it: converting the inputs to the target's unit
is unnecessary (the network maps inputs in one unit to outputs in another anyway), and the conversion was not applied
to the constants. A units check of the form "10 what?" catches it.

**Minimal fix:** keep one length unit for coordinates and cutoff. Either drop the conversion (coordinates stay in Å,
`CUTOFF = 10.0` is then really 10 Å; done below), or keep nm and set `CUTOFF = 1.0`. The target stays in nm either way.
'''

BUG2_FIX = r'''
def load_split(split, target=TARGET):
    """Return coordinates (B, 15, 3) in Å, residue types (B, 15) and target values (B,)."""
    data = np.load(DATA_FILE)
    sel = data["split"] == split
    xyz = data["xyz_ca"][sel]                     # FIX: keep Å, the unit of CUTOFF (was: / 10.0 -> nm)
    res = np.array([RES_INDEX[r] for r in data["res_names"]])
    x = torch.tensor(xyz, dtype=torch.float32, device=device)
    z = torch.tensor(res, device=device).expand(len(xyz), -1).clone()
    y = torch.tensor(data[target][sel], dtype=torch.float32, device=device)
    return x, z, y


x_train, z_train, y_train = load_split("train")
x_val, z_val, y_val = load_split("val")
_, _, mask_fixed = build_neighbor_list(x_train[:100])
print(f"neighbors per atom after the fix (CUTOFF = {CUTOFF:g} Å): {mask_fixed.sum(-1).float().mean():.2f}; "
      f"padding slots per atom: {(~mask_fixed).sum(-1).float().mean():.2f} of {MAX_NEIGHBORS}")

torch.manual_seed(SEED)
model_fix12 = AQ15GNN().to(device)
history_fix12, (y_mean_fix12, y_std_fix12) = train_model(model_fix12)
record("2a: + units consistent, 10 Å (fixes 1, 2)", model_fix12, history_fix12, y_mean_fix12, y_std_fix12, "Å")
'''

BUG2_LOCALITY_MD = r'''
**The fix makes the Rg error larger: compare row 2a with rows 0 and 1 in the table printed below (both RMSE
columns; the eval-mode column is the cleaner comparison).** This is the
important teaching moment of bug 2. With a real 10 Å cutoff each Cα sees only its sequence neighbors and a few atoms
across a helical turn, and three message-passing layers cannot carry information across the whole peptide. But
$R_g^2 = \frac{1}{2N^2}\sum_{i,j} d_{ij}^2$ (the mean squared distance between all pairs, halved) needs every pair. The
lab's build notes found the same thing (Cα GNN, 10 Å cutoff, 30 epochs: 0.0651 ± 0.0006 nm; full graph: 0.0029 nm;
`instructor/W5_build_notes.md`). The bug *accidentally* produced the full graph, which suits a global property of a
15-atom molecule. The right response is to make that choice deliberately and in the right units, not to keep the bug:
set the cutoff above the largest Cα–Cα distance in the data (printed by the diagnostic cell above), here 50 Å. (A 40 Å cutoff, used for the "full graph" row of the build notes, is just below the largest distance and therefore not quite complete.)
'''

BUG2_FULL = r'''
CUTOFF_FULL = 50.0                                                   # Å, deliberately larger than every Cα–Cα distance
assert CUTOFF_FULL > D_all.max(), "choose a cutoff above the largest distance in the data"
torch.manual_seed(SEED)
model_fix12_full = AQ15GNN(cutoff=CUTOFF_FULL).to(device)
history_fix12_full, (y_mean_fix12_full, y_std_fix12_full) = train_model(model_fix12_full)
record("2b: fixes 1, 2 + deliberate full graph (50 Å)", model_fix12_full, history_fix12_full,
       y_mean_fix12_full, y_std_fix12_full, "Å")
display(results_table(RESULTS))
'''

BUG2_AFTER = r'''
Accept either repair as "fixed" (units consistent with a 10 Å cutoff, or a deliberate larger cutoff in consistent
units). Full credit for "verified" requires the corrected neighbor count. The best answers also notice that the RMSE
went up at 10 Å and explain it with locality (reflection question 2). On a 300-residue protein the same bug would make
the graph fully connected (≈ 300 × 299 edges instead of a few thousand), which is slow and memory-hungry, and it
would silently remove the locality that MLIPs rely on in Week 7.
'''

# ---------------------------------------------------------------------------------------------- bug 3
BUG3_MD = rf'''
---
## Bug 3: BatchNorm across molecules, evaluated in training mode (validation statistics leak)

**Where:** `predict()` ({loc("nograd")}) wraps the forward pass in `torch.no_grad()` but never calls `model.eval()`.
`train_model` calls `model.train()` at the start of every epoch, so every `evaluate()`/`predict()` call (per epoch, the
final RMSE, the parity plot and the self-check) runs in **training mode**. The readout contains
`nn.BatchNorm1d` ({loc("bn")}), which in training mode normalizes each molecule's pooled features with the mean and
variance of *the other molecules in the same batch*.

**Diagnostic tests** (on the delivered model and the delivered data, in nm):

1. predict validation structure 0 together with two different sets of 63 other structures;
2. check whether calling `evaluate()` on the validation set changes the model;
3. predict a single structure;
4. evaluate the same validation set in a different order.
'''

BUG3_TEST = r'''
x_d, z_d, y_d = x_val_delivered, z_val_delivered, y_val_delivered
print(f"model.training = {model.training}  (the mode predict() runs in)")

# 1. Same structure, two different batches
x_a, z_a = x_d[:64], z_d[:64]                                         # structure 0 + structures 1..63
x_b, z_b = torch.cat([x_d[:1], x_d[-63:]]), torch.cat([z_d[:1], z_d[-63:]])   # structure 0 + the last 63
pred_a = (predict(model, x_a, z_a)[0] * y_std + y_mean).item()
pred_b = (predict(model, x_b, z_b)[0] * y_std + y_mean).item()
print(f"1. val structure 0: true Rg {y_d[0]:.4f} nm; predicted {pred_a:.4f} nm in batch A, {pred_b:.4f} nm in batch B "
      f"(difference {abs(pred_a - pred_b):.4f} nm)")

# 2. Does evaluating the validation set change the model?
bn = model.readout[1]
before = bn.running_mean.clone()
_ = evaluate(model, x_d, z_d, y_d, y_mean, y_std)
print(f"2. largest change of the BatchNorm running mean caused by one evaluate() call: "
      f"{(bn.running_mean - before).abs().max():.3e}  (momentum {bn.momentum})")

# 3. One structure at a time
try:
    predict(model, x_d[:1], z_d[:1])
    print("3. single-structure prediction ran")
except ValueError as err:
    print(f"3. single-structure prediction fails: ValueError: {err}")

# 4. Same model, same structures, different order
g = torch.Generator().manual_seed(0)
p = torch.randperm(len(y_d), generator=g).to(device)
rmse_ordered = evaluate(model, x_d, z_d, y_d, y_mean, y_std)
rmse_shuffled = evaluate(model, x_d[p], z_d[p], y_d[p], y_mean, y_std)
rmse_eval = rmse_eval_mode(model, x_d, z_d, y_d, y_mean, y_std)
print(f"4. val RMSE, pipeline evaluate(), file order   : {rmse_ordered:.4f} nm")
print(f"   val RMSE, pipeline evaluate(), shuffled order: {rmse_shuffled:.4f} nm")
print(f"   val RMSE, model.eval() (running statistics)  : {rmse_eval:.4f} nm")
print(f"   (eval-mode RMSE of the same model recorded right after training, before the predict()/evaluate() calls "
      f"of this cell: {RESULTS[0]['val RMSE, eval mode (nm)']:.4f} nm)")
'''

BUG3_EXPLAIN = r'''
**Explanation.** A trained model should be a function of one structure. Here the prediction for validation structure 0
depends on which structures share its batch (test 1), and the RMSE of the same model on the same structures depends on
their order (test 4). In training mode BatchNorm replaces each pooled feature $u_s$ by
$(u_s - \mu_\mathcal{B})/\sqrt{\sigma^2_\mathcal{B} + \epsilon}$ with the *batch* mean and variance. Information therefore
flows between test structures: test-set statistics are used to make each test prediction. The validation frames are
stored in time order, in contiguous 200-frame blocks (`W5_build_notes.md`), so a batch of 64 consecutive validation
frames contains similar conformations. Subtracting the batch mean removes part of the very differences in $R_g$ that
the model is supposed to predict. That is why the file-order RMSE is the worst of the three numbers in test 4. In this
setting the leak makes the reported number *pessimistic*; with other batch compositions it can just as well be
optimistic. The point is that the number is not a property of the model.

Two more consequences:
- Every `evaluate()` call in training mode also updates the running mean and variance (momentum 0.1, test 2). The
  per-epoch validation passes therefore write validation-set statistics into the saved model: the stored model has
  "seen" the validation inputs.
- Because the running statistics follow whatever was evaluated last, even the eval-mode RMSE of the delivered model
  changes when the pipeline's `predict()`/`evaluate()` are called on other data: compare the two eval-mode numbers
  printed at the end of test 4. The model's evaluation-mode behavior is not fixed after training.
- A single structure cannot be predicted at all (test 3): BatchNorm needs more than one value per feature in training
  mode. In a deployed tool that predicts one structure at a time, this is the first symptom anyone would see.

The self-check in AI cell 5 cannot notice any of this: it compares a batch with the same batch rotated, and rotation
does not change the batch statistics.

**Minimal fix:** put the model in evaluation mode for inference (`train_model` already switches back with
`model.train()` at the start of each epoch):

```python
def predict(model, x, z, batch_size=BATCH_SIZE):
    model.eval()                                   # FIX: BatchNorm uses running (training) statistics
    ...
```

A stronger fix, which students may propose for full credit, removes the cross-molecule coupling altogether: replace
`nn.BatchNorm1d` by `nn.LayerNorm` (normalizes within one molecule) or drop the normalization layer.
'''

BUG3_FIX = r'''
def predict(model, x, z, batch_size=BATCH_SIZE):
    """Model output (standardized units) for many structures, in mini-batches."""
    model.eval()                                                   # FIX: inference in evaluation mode
    with torch.no_grad():
        return torch.cat([model(x[k:k + batch_size], z[k:k + batch_size])
                          for k in range(0, len(x), batch_size)])


torch.manual_seed(SEED)
model_fixed = AQ15GNN(cutoff=CUTOFF_FULL).to(device)
history_fixed, (y_mean_fixed, y_std_fixed) = train_model(model_fixed)
record("3: all fixes (1, 2 with 50 Å, 3)", model_fixed, history_fixed, y_mean_fixed, y_std_fixed, "Å")

# Re-run diagnostic 1 and 3 on the fixed model (data in Å now).
x_b, z_b = torch.cat([x_val[:1], x_val[-63:]]), torch.cat([z_val[:1], z_val[-63:]])
pa = (predict(model_fixed, x_val[:64], z_val[:64])[0] * y_std_fixed + y_mean_fixed).item()
pb = (predict(model_fixed, x_b, z_b)[0] * y_std_fixed + y_mean_fixed).item()
p1 = (predict(model_fixed, x_val[:1], z_val[:1])[0] * y_std_fixed + y_mean_fixed).item()
print(f"val structure 0 after fix 3: batch A {pa:.4f} nm, batch B {pb:.4f} nm, alone {p1:.4f} nm")
'''

SUMMARY_MD = r'''
---
## Summary: before and after

All rows: target Cα $R_g$ (nm), 30 epochs, seed 0, same validation set (1200 structures). Fixes are cumulative, in the
order of this key. "Reported by pipeline" is the last-epoch validation RMSE printed by `train_model` (that is, by
the `evaluate()` in force at the time). "Eval mode" is measured by the instructor helper with `model.eval()`. For rows
0 to 2b the running statistics behind the eval-mode number were themselves updated with validation data during
training (bug 3), so only row 3 is a clean number.
'''

SUMMARY = r'''
display(results_table(RESULTS))

fig, ax = plt.subplots(figsize=(5.5, 5))
y_pred_fixed = predict(model_fixed, x_val, z_val) * y_std_fixed + y_mean_fixed
ax.scatter(y_val_delivered.cpu(), y_pred_delivered.cpu(), s=4, alpha=0.35, label="As delivered (pipeline's predict)")
ax.scatter(y_val.cpu(), y_pred_fixed.cpu(), s=4, alpha=0.35, label="All three bugs fixed")
lims = [y_val.min().item(), y_val.max().item()]
ax.plot(lims, lims, "k--", lw=1)
ax.set_xlabel("True radius of gyration (nm)")
ax.set_ylabel("Predicted radius of gyration (nm)")
ax.legend(markerscale=4)
plt.show()
'''

SUMMARY_AFTER = r'''
The parity plot compares what the AI pipeline showed its user (AI cell 5, predictions made in training mode, in
time-ordered batches) with the fully fixed model. The delivered predictions fall in parallel streaks offset from the diagonal:
each streak is a batch of time-consecutive frames shifted as a whole, because BatchNorm subtracts that batch's own
mean. Students' numbers should match the table above to within a few units in the
last digit on a GPU. On a CPU, or with a different fix order, the numbers differ more; what must hold is the
*pattern*:
- the permutation test passes only with fix 1;
- the neighbor count matches the file only with fix 2;
- predictions do not depend on the batch only with fix 3.

The per-epoch validation RMSE printed during the final training run (row 3) jumps around in the early and middle
epochs and settles only at the end (cosine learning-rate schedule). The most likely cause is that BatchNorm running
statistics lag behind weights that still change quickly; it is not a bug. With training-mode evaluation (rows 0 to 2b)
the curve looked deceptively smooth. This build did not test a LayerNorm variant; accept either fix (eval mode, or
LayerNorm / no normalization) if the student verifies it.
'''

NOT_BUGS = r'''
---
## Not bugs (students often report these; no bug points, but reward good reasoning in the reflection)

- **`torch.linalg.qr` in the self-check can return a reflection** (determinant −1) rather than a rotation. For a
  distance-based model this changes nothing; the trusted `random_rotation` fixes the sign. Worth a comment, not a bug.
- **Mean aggregation instead of the sum used in the lab.** Both are permutation invariant once padding is masked;
  dividing by the per-atom neighbor count $n_i$ is a design choice (the lab divides by a fixed constant).
- **Target in nm, coordinates in Å** (after fix 2). Inputs and outputs may have different units; the network learns
  the mapping. Only quantities that are *compared or combined* (distance vs. cutoff) must share a unit.
- **Target standardization with training statistics** is correct, as the AI says.
- **`clamp(min=1)` on the neighbor count** only matters for an isolated atom; harmless.
- **Single seed, 30 epochs.** A limitation (no error bars; the lab asks for seeds), not a bug in this code.
- **Envelope `0.5 (cos(π d / r_c) + 1)` is not zero beyond $r_c$** (it is periodic). Distances beyond the cutoff never
  reach it as real neighbors, so this is harmless here. It *is* part of why padding with $d$ = 0 sends full messages
  (bug 1), and students who connect the two deserve credit under bug 1.
'''

REFLECTION_KEY = r'''
---
## Reflection answers (what a good answer contains)

1. **Why the self-check missed everything.** It tests rotation only, and all three bugs are rotation invariant. It
   compares one batch with the same batch rotated, so the batch statistics are identical (bug 3 invisible), the atom
   numbering is unchanged (bug 1 invisible), and distances are unchanged whatever their unit (bug 2 invisible).
   Simplest tests that would have caught them: bug 1, the permutation test (or the renumbered-atoms RMSE); bug 2,
   compare the printed neighbor count, or the 3.8 Å Cα–Cα distance, with a hand estimate in the stated unit; bug 3,
   predict one structure in two different batches, or predict a single structure.
2. **Not every fix lowered the RMSE.** Fixing the units at 10 Å raises the $R_g$ error (row 2a vs. rows 0 and 1)
   because the model becomes local and $R_g$ needs all pairs. The fix is still right: the code now does what it says,
   and the cutoff is a choice made on purpose (larger cutoff in Å, more layers, or a global readout over all pairs).
   Fix 1 changes the validation RMSE as stored very little but fixes the renumbered-atoms RMSE. A metric is not a
   correctness test.
3. (a) Leaderboard inputs: rotations and translations are harmless for all versions, and the atom order is unchanged
   in that file, so the bug that matters most is bug 3: predictions depend on how the shuffled structures happen to be
   batched. If a student's own pipeline reorders atoms, bug 1 matters too. (b) 300-residue protein: bug 2 (fully
   connected graph: cost grows with the square of the number of atoms, locality lost) and bug 1 (many padding slots per
   atom). (c) One structure at a time: bug 3 (crashes with batch size 1; any workaround in training mode gives
   meaningless normalization).
'''

GRADING = r'''
---
## Grading notes

**Suggested points: 40 total.** Per bug 10 points (× 3 = 30), in four components:

| Component | Points | Full credit | Typical partial credit |
|---|---|---|---|
| Found | 2 | AI cell and line quoted (bug 1: the unmasked sum; bug 2: `/ 10.0` together with `CUTOFF = 10.0  # Å`; bug 3: `predict` without `model.eval()`, plus the BatchNorm line) | 1: right function, vague line; bug 2 with only one of the two lines |
| Explained | 3 | Mechanism in their words: padded slots send messages from atom 0 → depends on numbering; nm vs Å → effective 100 Å cutoff → full graph; training-mode BatchNorm uses the other molecules in the batch and updates running stats with validation data | 1–2: symptom only ("permutation test fails", "RMSE changes") |
| Fixed | 2 | Minimal fix in their Part 2 copy, marked `# FIX:` | 1: fix that hides the symptom (e.g. `MAX_NEIGHBORS = 14` for bug 1, which removes padding only in the full graph and fails again after fix 2; setting `drop_last` or a bigger eval batch for bug 3) |
| Verified | 3 | Their own test re-run after the fix (permutation test passes; neighbor count matches the file; same structure in two batches gives the same answer) **and** before/after validation RMSE from `report()` | 1–2: RMSE numbers only, or test only |

Reflection: 6 points (2 per question). AI-use log: 4 points (present and specific: 4; present but generic: 2;
missing: 0).

**Common issues to watch for**
- **Tests that silently fix bug 3.** A student's own `test_permutation` that calls `model.eval()` and does not switch
  back leaves the model in evaluation mode; afterwards `evaluate()` gives eval-mode numbers until the next
  `train_model`. The bug then "disappears" from their reported RMSE. The trusted tests restore the mode for this reason.
  A student who notices the reported RMSE changing after running a test has found bug 3 the hard way; give credit.
- **"Fixing" bug 1 with `MAX_NEIGHBORS = 14`.** With bug 2 present every atom has exactly 14 neighbors, so there is no
  padding and the permutation test passes. After fix 2 the padding is back. Partial credit for "fixed"; the order in
  which bugs are fixed matters, which is the point of re-running all tests after every change.
- **Reporting the bug 2 fix as "made the model worse, so I reverted it".** No credit for "fixed"; discuss in the
  oral check-off.
- **Bug 3 "fixed" by `model.eval()` once before the final evaluation only.** The per-epoch `evaluate()` calls during
  training still leak validation statistics into the running averages: 1 point for "fixed".
- Students who ask an AI assistant to find the bugs usually get bug 3 (`model.eval()` is a well-known pattern) and
  often bug 2 if they mention units. Bug 1 is often missed because the docstring and the `n_neighbors` line look like
  masking. The AI-use log should say so.

**Oral check-off option (3 min):** ask the student to explain, with the 4-atom worked example, what the padded slot
adds to $\mathbf{a}_i$; or why the same structure gets two different predictions.
'''

KEY_END = r'''
print(f"notebook wall time: {(time.time() - t_notebook_start) / 60:.1f} min on {device}")
'''


def key_cells():
    cells = [md(KEY_INTRO), md(SETUP_MD), code(SETUP), md(AI_MD)]
    cells += [code(c) for c in AI_CELLS]
    cells += [md(AI_AFTER), md("## Trusted tests (identical to the student notebook)"), code(TESTS),
              md("## Instructor measurement helpers"), code(KEY_HELPERS),
              md(BUG1_MD), code(BUG1_TEST), md(BUG1_LOCALIZE_MD), code(BUG1_LOCALIZE), md(BUG1_EXPLAIN),
              code(BUG1_FIX), md(BUG1_RETRAIN_MD), code(RETRAIN_FIX1), md(BUG1_AFTER),
              md(BUG2_MD), code(BUG2_TEST), md(BUG2_EXPLAIN), code(BUG2_FIX), md(BUG2_LOCALITY_MD),
              code(BUG2_FULL), md(BUG2_AFTER),
              md(BUG3_MD), code(BUG3_TEST), md(BUG3_EXPLAIN), code(BUG3_FIX),
              md(SUMMARY_MD), code(SUMMARY), md(SUMMARY_AFTER), md(NOT_BUGS), md(REFLECTION_KEY), md(GRADING),
              code(KEY_END)]
    return cells


KERNEL = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}


def write(cells, name):
    nb = new_notebook(cells=cells, metadata=KERNEL)
    path = os.path.join(WEEK, name)
    nbf.write(nb, path)
    print("wrote", path, len(cells), "cells")


def execute_in_process(name):
    """Execute a notebook cell by cell in an in-process IPython shell and store the outputs.

    Fallback for sandboxes where Jupyter kernels cannot open ZMQ sockets (nbconvert --execute fails with
    "Kernel died before replying to kernel_info"). Where kernels work, prefer the nbconvert command below.
    """
    import base64
    import sys
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    path = os.path.join(WEEK, name)
    nb = nbf.read(path, as_version=4)
    os.chdir(WEEK)
    sys.path.insert(0, WEEK)
    import matplotlib
    matplotlib.use("module://matplotlib_inline.backend_inline")
    from matplotlib_inline.backend_inline import flush_figures
    shell = InteractiveShell.instance()
    shell.events.register("post_execute", flush_figures)
    from matplotlib_inline.backend_inline import configure_inline_support
    configure_inline_support(shell, "module://matplotlib_inline.backend_inline")
    shell.display_formatter.active_types = ["text/plain", "text/markdown", "text/html", "image/png"]
    count = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        count += 1
        with capture_output(display=True) as cap:
            result = shell.run_cell(cell.source, store_history=True)
        outputs = []
        if cap.stdout:
            outputs.append(nbf.v4.new_output("stream", name="stdout", text=cap.stdout))
        if cap.stderr:
            outputs.append(nbf.v4.new_output("stream", name="stderr", text=cap.stderr))
        for out in cap.outputs:
            data = {}
            for mime, value in out.data.items():
                if isinstance(value, bytes):
                    value = base64.b64encode(value).decode()
                data[mime] = value
            outputs.append(nbf.v4.new_output("display_data", data=data, metadata=out.metadata or {}))
        cell.outputs, cell.execution_count = outputs, count
        if not result.success:
            nbf.write(nb, path)                              # keep partial outputs for debugging
            err = result.error_in_exec or result.error_before_exec
            raise RuntimeError(f"{name}: cell {count} failed: {err!r}\n{cap.stdout[-2000:]}")
    nbf.write(nb, path)
    InteractiveShell.clear_instance()
    print("executed", path, count, "code cells")


if __name__ == "__main__":
    import sys
    print(f"AI code: {n_ai_lines} lines; bug locations: {LOC}")
    if "--execute" in sys.argv:          # one notebook per process: python build_W5_AI_Audit.py --execute NAME
        execute_in_process(sys.argv[sys.argv.index("--execute") + 1])
    else:
        write(student_cells(), "W5_AI_Audit.ipynb")
        write(key_cells(), "W5_AI_Audit_KEY.ipynb")

# Execute (from Week-05/), preferred where Jupyter kernels can start:
#   KMP_AFFINITY=disabled /home/josh/git/ml4md-jb/environment/.pixi/envs/default/bin/jupyter nbconvert \
#       --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 W5_AI_Audit.ipynb
#   (same for W5_AI_Audit_KEY.ipynb)
# Fallback used for the Nov 2026 build (kernels could not open sockets in the build sandbox):
#   KMP_AFFINITY=disabled .../bin/python instructor/build_W5_AI_Audit.py --execute W5_AI_Audit_KEY.ipynb
#   KMP_AFFINITY=disabled .../bin/python instructor/build_W5_AI_Audit.py --execute W5_AI_Audit.ipynb
