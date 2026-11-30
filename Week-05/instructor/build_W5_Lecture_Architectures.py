"""Build Week-05/W5_Lecture_Architectures.ipynb (RISE slide deck + book page).

Regenerate and execute:
    cd /home/josh/git/ml4md-jb/Week-05
    KMP_AFFINITY=disabled ../environment/.pixi/envs/default/bin/python instructor/build_W5_Lecture_Architectures.py
    KMP_AFFINITY=disabled ../environment/.pixi/envs/default/bin/jupyter nbconvert --to notebook --execute \
        --inplace --ExecutePreprocessor.timeout=3600 W5_Lecture_Architectures.ipynb
    ../environment/.pixi/envs/default/bin/jupyter nbconvert --to slides W5_Lecture_Architectures.ipynb \
        --SlidesExporter.reveal_scroll=True

Model definitions are copied from instructor/w5_reference.py (tested) so that students read every line.
Every cell carries an explicit slideshow.slide_type.
"""
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "W5_Lecture_Architectures.ipynb"

cells = []


def md(src, slide_type="-"):
    c = nbf.v4.new_markdown_cell(src.strip("\n"))
    c.metadata["slideshow"] = {"slide_type": slide_type}
    cells.append(c)


def code(src, slide_type="-"):
    c = nbf.v4.new_code_cell(src.strip("\n"))
    c.metadata["slideshow"] = {"slide_type": slide_type}
    cells.append(c)


def notes(src):
    md("**Speaker notes.** " + src.strip("\n"), "notes")


# =============================================================================== title
md(r"""
# Week 5 lecture: architectures for molecules
### Graph neural networks, equivariance and attention

BMB 961 *Machine Learning for Molecular Dynamics* · Tue Feb 16, 2027
""", "slide")

md(r"""
**Today**

1. A 30° experiment: why a good model can still be wrong
2. Symmetry: rotation, translation, permutation (invariance and equivariance)
3. Message passing on molecular graphs
4. Equivariant networks: features that are arrows (preview of Week 7)
5. Attention and transformers (preview of Week 9)
""", "fragment")

notes(r"""
Timing for 50 min: hook 7 min · symmetry 12 min · CNN/RNN context 2 min · message passing 10 min ·
equivariant networks 7 min · attention 10 min · summary 2 min. The hook needs the training cell to have run
before class (or run it while you introduce the data; it takes well under a minute on a GPU).
Builds on Week 4 (PyTorch training, autograd forces) and Week 3 (cutoffs and neighbor lists).
""")

# =============================================================================== hook
md(r"""
## A quick experiment

Data for this week (also used in Thursday's lab): 6800 conformations of the peptide (AAQAA)$_3$,
15 residues, sequence AAQAAAAQAAAAQAA.

- Input: positions of the 15 Cα atoms, $\mathbf{r}_i = (x_i, y_i, z_i)$ in Å.
- Target: the Cα radius of gyration $R_g$ in nm (how spread out the peptide is).

We train two small networks from Week 4 on the same data:

- **xyz-MLP:** the 45 coordinates, flattened into one list.
- **Distance MLP:** the 105 Cα–Cα distances $d_{ij} = |\mathbf{r}_i - \mathbf{r}_j|$ (Å).
""", "slide")

code(r"""
import math
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from matplotlib import animation
from course_style import apply_course_style

apply_course_style()
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

RES_INDEX = {"ALA": 0, "GLN": 1}
d = np.load("data/aq15_w5.npz")
print("Residues:", " ".join(d["res_names"]))
print("Coordinates xyz_ca:", d["xyz_ca"].shape, "(frames, atoms, xyz) in Å")


def load_aq15(target, split):
    # x (B, 15, 3) Å, z (B, 15) residue type (0 = ALA, 1 = GLN), y (B,) target
    m = d["split"] == split
    x = torch.tensor(d["xyz_ca"][m], dtype=torch.float32)
    z = torch.tensor([RES_INDEX[r] for r in d["res_names"]]).expand(int(m.sum()), -1).clone()
    y = torch.tensor(d[target][m], dtype=torch.float32)
    return x.to(device), z.to(device), y.to(device)


data_tr = load_aq15("rgyr", "train")
data_va = load_aq15("rgyr", "val")
print("Training frames:", len(data_tr[2]), " validation frames:", len(data_va[2]))
print(f"Validation Rg: mean {data_va[2].mean():.3f} nm, standard deviation {data_va[2].std():.3f} nm")
""", "fragment")

md(r"""
The two models (code in the book page; it is the same code you will use on Thursday).
""", "subslide")

code(r"""
def mlp(n_in, n_hidden, n_out, n_layers=2):
    layers, n = [], n_in
    for _ in range(n_layers):
        layers += [nn.Linear(n, n_hidden), nn.SiLU()]
        n = n_hidden
    layers.append(nn.Linear(n, n_out))
    return nn.Sequential(*layers)


class XYZMLP(nn.Module):
    # Raw Cartesian coordinates, flattened.
    def __init__(self, n_atoms=15, n_hidden=128):
        super().__init__()
        self.net = mlp(3 * n_atoms + 2 * n_atoms, n_hidden, 1)

    def forward(self, x, z):
        onehot = nn.functional.one_hot(z, 2).float()
        return self.net(torch.cat([x.flatten(1), onehot.flatten(1)], 1)).squeeze(-1)


class DistMLP(nn.Module):
    # Upper triangle of the 15 x 15 distance matrix (105 distances).
    def __init__(self, n_atoms=15, n_hidden=128):
        super().__init__()
        self.register_buffer("iu", torch.triu_indices(n_atoms, n_atoms, offset=1))
        self.net = mlp(self.iu.shape[1] + 2 * n_atoms, n_hidden, 1)

    def forward(self, x, z):
        dist = torch.cdist(x, x)[:, self.iu[0], self.iu[1]]
        onehot = nn.functional.one_hot(z, 2).float()
        return self.net(torch.cat([dist, onehot.flatten(1)], 1)).squeeze(-1)


@torch.no_grad()
def predict(model, x, z, mu, sd, batch=512):
    model.eval()
    return torch.cat([model(x[k:k + batch], z[k:k + batch]) for k in range(0, len(x), batch)]) * sd + mu


def rmse(model, data, mu, sd):
    x, z, y = data
    return torch.sqrt(((predict(model, x, z, mu, sd) - y) ** 2).mean()).item()


def train(model, data_tr, data_va, epochs=30, lr=2e-3, batch=64, seed=0):
    # Week 4 recipe: standardize y with training statistics, Adam, cosine learning-rate schedule.
    torch.manual_seed(seed)
    x, z, y = data_tr
    mu, sd = y.mean(), y.std()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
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
    return mu, sd
""", "skip")

code(r"""
import time

t0 = time.time()
torch.manual_seed(0)
xyz_mlp = XYZMLP().to(device)
mu, sd = train(xyz_mlp, data_tr, data_va)
rmse_xyz = rmse(xyz_mlp, data_va, mu, sd)
torch.manual_seed(0)
dist_mlp = DistMLP().to(device)
train(dist_mlp, data_tr, data_va)
print(f"Trained both models in {time.time() - t0:.0f} s on {device}")
print(f"Validation RMSE, xyz-MLP:      {rmse(xyz_mlp, data_va, mu, sd):.4f} nm")
print(f"Validation RMSE, distance MLP: {rmse(dist_mlp, data_va, mu, sd):.4f} nm")
""", "fragment")

md(r"""
Both errors are small compared with the spread of $R_g$ in the validation set (printed above).
Both models look good. Now rotate one conformation by 30° about the $z$ axis and ask again.
""", "fragment")

notes(r"""
Ask the room before running the next cell: "Rotating the peptide does not change its shape. Should either
prediction change?" Get a show of hands. The radius of gyration is a property of the shape only.
""")

md(r"""
## Rotate the same conformation by 30°
""", "subslide")

code(r"""
def rotation_z(theta_deg, dtype=torch.float32):
    # 3 x 3 rotation matrix about the z axis (angle in degrees)
    t = math.radians(theta_deg)
    return torch.tensor([[math.cos(t), -math.sin(t), 0.0],
                         [math.sin(t),  math.cos(t), 0.0],
                         [0.0,          0.0,         1.0]], dtype=dtype)


k = 0                                       # first validation conformation
x0, z0, y0 = data_va[0][k:k + 1], data_va[1][k:k + 1], data_va[2][k].item()
R30 = rotation_z(30.0).to(device)
x30 = x0 @ R30.T                            # rotate every atom: r' = R r

print(f"True Rg:                    {y0:.4f} nm")
for name, model in [("xyz-MLP", xyz_mlp), ("distance MLP", dist_mlp)]:
    p0 = predict(model, x0, z0, mu, sd).item()
    p30 = predict(model, x30, z0, mu, sd).item()
    print(f"{name:13s} original {p0:.4f} nm   rotated 30°: {p30:.4f} nm   change {p30 - p0:+.4f} nm")
""", "fragment")

md(r"""
Sweep the angle all the way around: the same conformation, 72 orientations.
""", "subslide")

code(r"""
angles = np.arange(0, 361, 5)
pred = {"xyz-MLP": [], "Distance MLP": []}
for a in angles:
    xa = x0 @ rotation_z(float(a)).to(device).T
    pred["xyz-MLP"].append(predict(xyz_mlp, xa, z0, mu, sd).item())
    pred["Distance MLP"].append(predict(dist_mlp, xa, z0, mu, sd).item())

fig, ax = plt.subplots(figsize=(8, 4))
ax.axhline(y0, color="black", ls="--", lw=1.5, label="True value")
for name, p in pred.items():
    ax.plot(angles, p, label=name)
ax.set_xlabel("Rotation angle about z (degrees)")
ax.set_ylabel("Predicted radius of gyration (nm)")
ax.set_xticks(range(0, 361, 60))
ax.legend()
plt.show()
for name, p in pred.items():
    print(f"{name:13s} prediction range over all angles: {max(p) - min(p):.4f} nm "
          f"({(max(p) - min(p)) / rmse_xyz:.1f} x the xyz-MLP validation RMSE)")
""", "fragment")

md(r"""
The xyz-MLP has to *learn* that rotation does not matter, from examples, and it learns it only approximately.
The distance MLP cannot see the orientation at all: rotation leaves every distance unchanged.

**Better: build the symmetry into the architecture.**
""", "fragment")

notes(r"""
The training data are already randomly oriented, so the xyz-MLP has seen many orientations and its error is
small on average; the point is that its prediction still depends on something physically meaningless.
A model that depends on orientation also wastes data and capacity learning the symmetry, and it can fail badly
for orientations or conformations unlike the training set (Thursday's "break the model" exercise).
""")

code(r"""
# Animation: the peptide (Cα trace, projected on the x-y plane) rotates; the predictions are traced alongside.
xy0 = x0[0].cpu().numpy()
frames = np.arange(0, 360, 10)
fig, (axm, axp) = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
lim = np.abs(xy0[:, :2]).max() + 2
axm.set_xlim(-lim, lim); axm.set_ylim(-lim, lim); axm.set_aspect("equal")
axm.set_xlabel("x (Å)"); axm.set_ylabel("y (Å)")
trace, = axm.plot([], [], "-o", color="#555555", ms=5)
axp.axhline(y0, color="black", ls="--", lw=1.5, label="True value")
lines = {n: axp.plot([], [], label=n)[0] for n in pred}
axp.set_xlim(0, 360); axp.set_xticks(range(0, 361, 90))
allp = np.concatenate([np.array(p) for p in pred.values()] + [[y0]])
axp.set_ylim(allp.min() - 0.01, allp.max() + 0.01)
axp.set_xlabel("Rotation angle about z (degrees)"); axp.set_ylabel("Predicted Rg (nm)")
axp.legend(loc="upper right", fontsize=10)
fig.tight_layout()


def draw(i):
    a = frames[i]
    xr = xy0 @ rotation_z(float(a)).numpy().T
    trace.set_data(xr[:, 0], xr[:, 1])
    upto = angles <= a
    for n, ln in lines.items():
        ln.set_data(angles[upto], np.array(pred[n])[upto])
    return [trace, *lines.values()]


anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=150, blit=True)
# frames are saved at savefig.dpi; the course style sets 200 dpi, too large to embed 36 frames
with plt.rc_context({"savefig.dpi": 72, "savefig.bbox": None, "animation.embed_limit": 20}):
    html = anim.to_jshtml(default_mode="loop")
plt.close(fig)
print(f"Embedded animation size: {len(html) / 1e6:.2f} MB")
from IPython.display import HTML
HTML(html)
""", "subslide")

# =============================================================================== symmetry
md(r"""
## Symmetry: what can we do to a molecule without changing it?

<img alt="Equivariance diagram: rotating the input rotates the output" src="figures/equivariance.png" width="330px" style="float:right; margin-left:20px"/>

- **Translate** it: move every atom by the same vector $\mathbf{t}$ (Å).
- **Rotate** it: turn the whole molecule about its center.
- **Permute** it: relabel (renumber) identical atoms.

None of these change the physics: energy, $R_g$ and SASA stay the same.

Figure: 2022 course material (from Satorras, Hoogeboom & Welling, 2021).
""", "slide")

md(r"""
### Rotation in 2-D first

$$
\begin{pmatrix} x' \\ y' \end{pmatrix}
=
\underbrace{\begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}}_{R(\theta)}
\begin{pmatrix} x \\ y \end{pmatrix}
\qquad\text{written out:}\qquad
\begin{aligned} x' &= \cos\theta\,x - \sin\theta\,y \\ y' &= \sin\theta\,x + \cos\theta\,y \end{aligned}
$$

- $(x, y)$: a point before rotation (Å); $(x', y')$: the same point after rotation (Å).
- $\theta$: rotation angle (degrees or radians), counterclockwise.
- $R(\theta)$: the rotation matrix (dimensionless, so both sides are in Å).

In words: *each new coordinate is a mix of the old $x$ and $y$, with the mixing set by the angle.*

**Worked example:** rotate $(1, 0)$ by 90°. $\cos 90° = 0$, $\sin 90° = 1$, so
$x' = 0\cdot 1 - 1\cdot 0 = 0$ and $y' = 1\cdot 1 + 0\cdot 0 = 1$: the point moves to $(0, 1)$.
""", "subslide")

code(r"""
theta = math.radians(90.0)
R = np.array([[math.cos(theta), -math.sin(theta)],
              [math.sin(theta),  math.cos(theta)]])
r = np.array([1.0, 0.0])
r_new = R @ r
print("R(90°) =\n", R.round(3))
print("r' = R r =", r_new.round(3))
print("length before:", np.linalg.norm(r), " length after:", np.linalg.norm(r_new).round(3))
""", "fragment")

notes(r"""
Do the 90° example on the board before running the cell. Then point out that lengths are unchanged: rotation
never changes the distance between two points, and that is why distance-based models are rotation-invariant.
""")

md(r"""
### Rotation in 3-D

Rotation by $\theta$ about the $z$ axis leaves $z$ alone and rotates $x$ and $y$ exactly as in 2-D:

$$
R_z(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta & 0 \\ \sin\theta & \cos\theta & 0 \\ 0 & 0 & 1 \end{pmatrix}
$$

Any 3-D rotation can be built from rotations about $x$, $y$ and $z$. Every rotation matrix keeps lengths and
distances: $|R\mathbf{r}_i - R\mathbf{r}_j| = |\mathbf{r}_i - \mathbf{r}_j|$.

In code, coordinates are stored as rows (one row per atom, shape (N, 3)), so "$\mathbf{r}' = R\mathbf{r}$ for
every atom" becomes `x @ R.T`.
""", "subslide")

code(r"""
x_pep = data_va[0][0].cpu()                 # one conformation, (15, 3) Å
x_rot = x_pep @ rotation_z(30.0).T
change = (torch.cdist(x_rot, x_rot) - torch.cdist(x_pep, x_pep)).abs().max().item()
print("Atom 1 before:", x_pep[0].numpy().round(2), "Å   after:", x_rot[0].numpy().round(2), "Å")
print(f"Largest change in any of the 15 x 15 distances: {change:.1e} Å")
""", "fragment")

md(r"""
## Invariance and equivariance

Let $\mathbf{x}$ be all atom positions (Å) and $R$ a rotation matrix.

**Invariant output** (a number: energy, $R_g$, SASA):
$$ f(R\mathbf{x}) = f(\mathbf{x}) $$
*The output number does not change when the molecule is rotated.*

**Equivariant output** (an arrow on each atom: force, dipole, displacement):
$$ \mathbf{F}(R\mathbf{x}) = R\,\mathbf{F}(\mathbf{x}) $$
*An output arrow rotates along with the molecule.*
""", "slide")

md(r"""
Physics gives us both at once. From Week 2 and Week 4, the force on atom $i$ is minus the gradient of the energy:
$\mathbf{F}_i = -\partial U / \partial \mathbf{r}_i$.
If $U$ is invariant, $\mathbf{F}$ is automatically equivariant.
""", "fragment")

md(r"""
### Check it numerically: a Lennard-Jones cluster of 4 atoms

$$
U = \sum_{i<j} 4\varepsilon\left[\left(\frac{\sigma}{r_{ij}}\right)^{12} - \left(\frac{\sigma}{r_{ij}}\right)^{6}\right],
\qquad r_{ij} = |\mathbf{r}_i - \mathbf{r}_j|
$$

- $U$: potential energy (kcal/mol); $\varepsilon$: well depth (kcal/mol); $\sigma$: size (Å); $r_{ij}$: distance (Å).
- In words: *add up a Lennard-Jones energy for every pair; each pair depends only on its distance.*
- Forces by autograd (Week 4): $\mathbf{F}_i = -\partial U/\partial \mathbf{r}_i$, units kcal mol⁻¹ Å⁻¹.
""", "subslide")

code(r"""
eps, sigma = 0.24, 3.4                      # kcal/mol, Å (argon-like values)


def lj_energy(r):
    # r: (N, 3) positions in Å -> U in kcal/mol, sum over pairs i < j
    i, j = torch.triu_indices(len(r), len(r), offset=1)
    r_ij = (r[i] - r[j]).norm(dim=1)
    return (4 * eps * ((sigma / r_ij) ** 12 - (sigma / r_ij) ** 6)).sum()


def lj_forces(r):
    r = r.clone().requires_grad_(True)
    U = lj_energy(r)
    (grad,) = torch.autograd.grad(U, r)
    return U.detach(), -grad                 # F = -dU/dr


r4 = torch.tensor([[0.0, 0.0, 0.0], [3.6, 0.3, 0.0], [1.5, 3.4, 0.5], [5.2, 3.9, -0.4]],
                  dtype=torch.float64)       # Å
R = rotation_z(30.0, dtype=torch.float64)
U, F = lj_forces(r4)
U_rot, F_rot = lj_forces(r4 @ R.T)

print(f"U(x)  = {U.item():.6f} kcal/mol")
print(f"U(Rx) = {U_rot.item():.6f} kcal/mol      -> invariant")
print("F(Rx) on atom 1:", F_rot[0].numpy().round(4), "kcal/mol/Å")
print("R F(x) on atom 1:", (F[0] @ R.T).numpy().round(4), "kcal/mol/Å")
print(f"max |F(Rx) - R F(x)| = {(F_rot - F @ R.T).abs().max().item():.1e}   -> equivariant")
""", "fragment")

code(r"""
arrow_scale = 2.0 / F.norm(dim=1).max().item()      # Å of arrow per kcal/mol/Å: longest arrow is 2 Å
fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
for ax, (pos, frc), lab in zip(axes, [(r4, F), (r4 @ R.T, F_rot)], ["a", "b"]):
    p, f = pos.numpy(), frc.numpy()
    ax.scatter(p[:, 0], p[:, 1], s=250, color="#0072B2", zorder=3)
    ax.quiver(p[:, 0], p[:, 1], f[:, 0], f[:, 1], angles="xy", scale_units="xy", scale=1 / arrow_scale,
              color="#D55E00", width=0.012, zorder=4)
    ax.set_xlabel("x (Å)")
    ax.set_aspect("equal")
    ax.text(0.02, 0.98, lab, transform=ax.transAxes, fontsize=16, fontweight="bold", va="top")
axes[0].set_ylabel("y (Å)")
axes[0].set_xlim(-3.0, 8.0); axes[0].set_ylim(-2.5, 8)
plt.show()
print(f"Arrow scale: 1 kcal/mol/Å of force is drawn as {arrow_scale:.1f} Å of arrow")
""", "fragment")

md(r"""
(a) Original cluster, (b) rotated by 30° about $z$. Orange arrows: forces (arrow scale printed below the figure).
The arrows turn with the atoms; the energy printed above is the same.
""", "fragment")

md(r"""
### Translation and permutation

- **Translation** by $\mathbf{t}$ (Å): $U(\mathbf{x} + \mathbf{t}) = U(\mathbf{x})$ and forces do not change at all
  ($\mathbf{F}(\mathbf{x}+\mathbf{t}) = \mathbf{F}(\mathbf{x})$), because only differences $\mathbf{r}_i - \mathbf{r}_j$ enter.
- **Permutation** (relabel atoms in a new order $P$): $U$ is unchanged; the list of forces is reordered in the same way.
""", "subslide")

code(r"""
t = torch.tensor([10.0, -5.0, 2.0], dtype=torch.float64)       # Å
U_t, F_t = lj_forces(r4 + t)
P = torch.tensor([2, 0, 3, 1])                                  # new atom order
U_p, F_p = lj_forces(r4[P])
print(f"translation:  |U change| = {abs(U_t - U).item():.1e} kcal/mol,  max |F change| = {(F_t - F).abs().max().item():.1e}")
print(f"permutation:  |U change| = {abs(U_p - U).item():.1e} kcal/mol,  max |F(Px) - P F(x)| = {(F_p - F[P]).abs().max().item():.1e}")
""", "fragment")

md(r"""
### Which symmetries do our two models respect?

A **symmetry test**: transform the input, run the model, measure the change in the output.
""", "subslide")

code(r"""
@torch.no_grad()
def max_change(model, x, z, transform):
    model.eval()
    x_new, z_new = transform(x, z)
    return (model(x_new, z_new) - model(x, z)).abs().max().item()   # standardized output units


xb, zb = data_va[0][:64], data_va[1][:64]
R = rotation_z(30.0).to(device)
rotate = lambda x, z: (x @ R.T, z)
translate = lambda x, z: (x + torch.tensor([10.0, -5.0, 2.0], device=device), z)
for name, model in [("xyz-MLP", xyz_mlp), ("distance MLP", dist_mlp)]:
    print(f"{name:13s} rotation: {max_change(model, xb, zb, rotate):.1e}   "
          f"translation: {max_change(model, xb, zb, translate):.1e}")
""", "fragment")

md(r"""
**Question for Thursday:** is the distance MLP permutation-invariant? You will write
`test_rotation`, `test_translation` and `test_permutation` in the lab and run them on three models.
""", "fragment")

notes(r"""
Outputs are in standardized units (the models predict (Rg − mean)/sd). Numbers around 1e-7 are floating-point
round-off (float32), i.e. exactly invariant. Do not answer the permutation question; the lab tests carry the grade.
Hint if asked: the 105 distances are fed in a fixed order set by the atom numbering.
""")

# =============================================================================== CNN / RNN
md(r"""
## Context: two architectures we will not use this week

**Convolutional networks (CNNs)** slide a small learned filter over a **grid**.
- Built-in symmetry: shifting the input on the grid shifts the output.
- Natural for images (cryo-EM micrographs), distance or contact maps, and 3-D density grids.
- Molecules are not grids: rotating a molecule on a grid changes which voxels it occupies.

**Recurrent networks (RNNs, LSTMs)** read a **sequence** one element at a time, carrying a hidden state.
- Once used for protein sequences and for MD time series.
- Largely replaced by **transformers** (later today), which look at the whole sequence at once.
""", "slide")

notes(r"""
Two minutes only. The 2022 lecture on `main` (Week-03/W3_Lecture_NNArchitectures.ipynb) has the full CNN/RNN
material for anyone interested.
""")

# =============================================================================== message passing
md(r"""
## Message passing: a molecule as a graph

<img alt="Message passing on a graph: nodes, edges and the update equations" src="figures/gnn.png" width="720px"/>

- **Nodes** = atoms. Each node $i$ carries a feature vector $\mathbf{h}_i$ (starts as the atom or residue type).
- **Edges** = pairs of atoms closer than a cutoff $r_c$ (Å): exactly the **neighbor list** from Week 3.
- Each edge carries the distance $d_{ij}$ (Å), which is rotation- and translation-invariant.

Figure: 2022 course material.
""", "slide")

md(r"""
### One message-passing layer

$$
\mathbf{m}_{ij} = \phi_m\!\left(\mathbf{h}_i, \mathbf{h}_j, d_{ij}\right)
\qquad
\mathbf{m}_i = \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}
\qquad
\mathbf{h}_i \leftarrow \mathbf{h}_i + \phi_h\!\left(\mathbf{h}_i, \mathbf{m}_i\right)
$$

- $\mathcal{N}(i)$: the neighbor list of atom $i$ (all $j \ne i$ with $d_{ij} < r_c$).
- $\mathbf{m}_{ij}$: the message sent from atom $j$ to atom $i$; $\mathbf{m}_i$: all messages to $i$, added up.
- $\phi_m$, $\phi_h$: small neural networks (MLPs from Week 4), the same for every atom and every edge.

In words: *every atom collects messages from its neighbors, adds them up, and updates its own description.*
""", "subslide")

md(r"""
### Worked example: 4 atoms, cutoff $r_c = 5.5$ Å

Positions (Å): atom 1 $(0,0,0)$, atom 2 $(3,0,0)$, atom 3 $(0,4,0)$, atom 4 $(6,4,0)$.
Distances: $d_{12}=3$, $d_{13}=4$, $d_{23}=5$, $d_{24}=5$ (inside the cutoff); $d_{14}\approx 7.2$, $d_{34}=6$ (outside).

| atom $i$ | neighbor list $\mathcal{N}(i)$ |
|---|---|
| 1 | 2, 3 |
| 2 | 1, 3, 4 |
| 3 | 1, 2 |
| 4 | 2 |

Toy choice so you can check by hand: one number per atom, $h = (1, 2, 3, 4)$, and message $m_{ij} = h_j / d_{ij}$ (Å⁻¹).

$$
m_1 = m_{12} + m_{13} = \frac{h_2}{d_{12}} + \frac{h_3}{d_{13}} = \frac{2}{3} + \frac{3}{4}
\qquad
m_4 = m_{42} = \frac{h_2}{d_{24}} = \frac{2}{5}
$$
""", "subslide")

code(r"""
pos = np.array([[0, 0, 0], [3, 0, 0], [0, 4, 0], [6, 4, 0]], dtype=float)   # Å
h = np.array([1.0, 2.0, 3.0, 4.0])
r_c = 5.5                                                                     # Å
n_atoms = len(pos)

dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
print("distance matrix d_ij (Å):\n", dist.round(1))
neighbors = {i: [j for j in range(n_atoms) if j != i and dist[i, j] < r_c] for i in range(n_atoms)}

m = np.zeros(n_atoms)
for i in range(n_atoms):
    for j in neighbors[i]:
        m[i] += h[j] / dist[i, j]            # m_i = sum over neighbors of m_ij

for i in range(n_atoms):
    terms = " + ".join(f"{h[j]:.0f}/{dist[i, j]:.0f}" for j in neighbors[i])
    print(f"atom {i + 1}: neighbors {[j + 1 for j in neighbors[i]]}   m = {terms} = {m[i]:.3f} 1/Å")
""", "fragment")

notes(r"""
Code numbering starts at 0; the slide numbers atoms from 1. The double loop is the clearest version. Real
networks use the same edge list as two index arrays (receiver i, sender j) and `index_add_` to do the sum on the
GPU; that is the `build_edges` function in the book page and in Thursday's lab.
""")

md(r"""
### Readout: one number for the whole molecule

After the updates ($h_i \leftarrow h_i + m_i$ in the toy), add up all atoms:
$$ y = \sum_{i=1}^{N} h_i $$
- Addition does not care about order, so **relabeling atoms gives the same $y$**: permutation invariance.
- Messages use only distances, so **rotating or translating gives the same $y$**.
""", "subslide")

code(r"""
def toy_gnn(pos, h, r_c=5.5):
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    m = np.zeros(len(pos))
    for i in range(len(pos)):
        for j in range(len(pos)):
            if j != i and dist[i, j] < r_c:
                m[i] += h[j] / dist[i, j]
    h_new = h + m                     # update
    return h_new.sum()                # sum readout


order = [3, 1, 0, 2]                  # relabel the atoms
Rz = rotation_z(30.0).numpy()
print(f"original:            y = {toy_gnn(pos, h):.4f}")
print(f"atoms relabeled:     y = {toy_gnn(pos[order], h[order]):.4f}")
print(f"rotated + shifted:   y = {toy_gnn(pos @ Rz.T + 7.0, h):.4f}")
""", "fragment")

md(r"""
### The real network (same structure, learned functions)

The lab GNN replaces $h_j/d_{ij}$ by small neural networks and uses 64 numbers per atom instead of one.
Even with **random, untrained weights** it passes all three symmetry tests, because the symmetry is in the
architecture, not in the training.
""", "subslide")

code(r"""
def build_edges(x, cutoff):
    # All ordered pairs (i, j), i != j, with |r_i - r_j| < cutoff, over a batch (Week 3 neighbor list).
    # Atom a of molecule b gets the global index b*N + a. Returns sender j, receiver i, distance d_ij (Å).
    B, N, _ = x.shape
    dmat = torch.cdist(x, x)
    mask = (dmat < cutoff) & ~torch.eye(N, dtype=torch.bool, device=x.device)
    b, i, j = mask.nonzero(as_tuple=True)
    return b * N + j, b * N + i, dmat[b, i, j]


def rbf(dij, cutoff, n_rbf=16):
    # Distance -> 16 smooth "bump" features, going to zero at the cutoff.
    mu_k = torch.linspace(0.0, cutoff, n_rbf, device=dij.device)
    gamma = (n_rbf / cutoff) ** 2
    fcut = 0.5 * (torch.cos(math.pi * dij / cutoff) + 1.0)
    return torch.exp(-gamma * (dij[:, None] - mu_k) ** 2) * fcut[:, None]


class GNN(nn.Module):
    # m_ij = phi_m([h_i, h_j, rbf(d_ij)]);  h_i <- h_i + phi_h([h_i, sum_j m_ij]);  y = phi_out(sum_i h_i)
    def __init__(self, n_hidden=64, n_layers=3, cutoff=10.0, n_rbf=16, n_types=2, avg_neighbors=1.0):
        super().__init__()
        self.cutoff, self.n_rbf, self.avg_neighbors = cutoff, n_rbf, avg_neighbors
        self.embed = nn.Embedding(n_types, n_hidden)
        self.msg = nn.ModuleList(mlp(2 * n_hidden + n_rbf, n_hidden, n_hidden, 1) for _ in range(n_layers))
        self.upd = nn.ModuleList(mlp(2 * n_hidden, n_hidden, n_hidden, 1) for _ in range(n_layers))
        self.out = mlp(n_hidden, n_hidden, 1, 1)

    def forward(self, x, z):
        B, N, _ = x.shape
        h = self.embed(z).reshape(B * N, -1)
        src, dst, dij = build_edges(x, self.cutoff)
        e = rbf(dij, self.cutoff, self.n_rbf)
        for msg, upd in zip(self.msg, self.upd):
            m = msg(torch.cat([h[dst], h[src], e], 1))                                  # one message per edge
            agg = torch.zeros_like(h).index_add_(0, dst, m) / self.avg_neighbors        # sum over neighbors j
            h = h + upd(torch.cat([h, agg], 1))
        return self.out(h.reshape(B, N, -1).sum(1)).squeeze(-1)                         # sum readout
""", "skip")

code(r"""
torch.manual_seed(0)
gnn = GNN().to(device)                      # untrained
perm = torch.randperm(15, device=device)
relabel = lambda x, z: (x[:, perm], z[:, perm])
print(f"untrained GNN   rotation: {max_change(gnn, xb, zb, rotate):.1e}   "
      f"translation: {max_change(gnn, xb, zb, translate):.1e}   "
      f"permutation: {max_change(gnn, xb, zb, relabel):.1e}")
""", "fragment")

md(r"""
### The catch: locality

Each layer only passes messages between atoms closer than $r_c$.
How far apart are the Cα atoms of our peptide?
""", "subslide")

code(r"""
xv = data_va[0].cpu()
dall = torch.cdist(xv, xv)
iu = torch.triu_indices(15, 15, offset=1)
pairs = dall[:, iu[0], iu[1]].flatten().numpy()
end_to_end = dall[:, 0, 14].numpy()

fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.hist(pairs, bins=80, color="#56B4E9")
ax.axvline(10.0, color="#D55E00", lw=2.5, label="Cutoff 10 Å")
ax.set_xlabel("Cα–Cα distance (Å)")
ax.set_ylabel("Number of atom pairs")
ax.legend()
plt.show()
print(f"pairs farther apart than 10 Å: {100 * (pairs > 10).mean():.0f}% of all Cα pairs")
print(f"end-to-end distance (Cα 1 to Cα 15): {end_to_end.min():.0f} to {end_to_end.max():.0f} Å")
""", "fragment")

md(r"""
**Prediction for Thursday** (write it down): the radius of gyration is a sum over *all* pairs,
$R_g^2 = \frac{1}{2N^2}\sum_{i,j} d_{ij}^2$. Will a GNN with a 10 Å cutoff predict $R_g$ better or worse than the
distance MLP? Why?
""", "fragment")

notes(r"""
Do not give the answer: the lab reveals it (build notes: 10 Å cutoff Cα GNN fails on Rg; a full graph fixes it).
Rg² = (1/2N²) Σ_ij d_ij² with N atoms (here N = 15) and d_ij in Å; Rg in Å, the data file stores nm.
The same locality issue returns in Week 7: MLIP cutoffs (typically several Å) and long-range electrostatics.
""")

# =============================================================================== equivariant
md(r"""
## Equivariant networks: features that are arrows

An invariant GNN only ever sees distances, so it can output numbers (energy, $R_g$) but not arrows.

To output an **arrow per atom** (force, dipole, a coordinate update in a generative model), keep
**vector features** that rotate with the molecule.

<img alt="Table comparing GNN, radial field, TFN, SchNet and EGNN update equations" src="figures/egnn.png" width="900px"/>

E(n)-equivariant graph neural network (EGNN): Satorras, Hoogeboom & Welling, ICML 2021,
[arXiv:2102.09844](https://arxiv.org/abs/2102.09844). Figure: 2022 course material (table from the paper).
""", "slide")

md(r"""
### The EGNN coordinate update

$$
\mathbf{x}_i^{\,l+1} = \mathbf{x}_i^{\,l} + C \sum_{j \ne i} \left(\mathbf{x}_i^{\,l} - \mathbf{x}_j^{\,l}\right)\,\phi_x\!\left(\mathbf{m}_{ij}\right),
\qquad
\mathbf{m}_{ij} = \phi_e\!\left(\mathbf{h}_i, \mathbf{h}_j, |\mathbf{x}_i - \mathbf{x}_j|^2\right)
$$

- $\mathbf{x}_i^{\,l}$: position (an arrow, Å) of atom $i$ after layer $l$; $\mathbf{h}_i$: its invariant features.
- $\phi_e$, $\phi_x$: small neural networks; $\phi_x$ outputs **one number** per pair (dimensionless).
- $C$: a constant, $1/(N-1)$ for $N$ atoms. Units: Å = Å + Å × number ✓.

In words: *each atom moves along the lines to the other atoms; how far is decided by a number computed only
from invariant quantities.*

Why it is equivariant: rotate the molecule and every $\mathbf{x}_i - \mathbf{x}_j$ rotates, while every
$\phi_x(\mathbf{m}_{ij})$ stays the same, so the whole sum rotates with the molecule.
""", "subslide")

code(r"""
torch.manual_seed(1)
n_feat = 4
phi_e = mlp(2 * n_feat + 1, 16, 16, 1).double()
phi_x = mlp(16, 16, 1, 1).double()


def egnn_update(x, h):
    # x: (N, 3) Å, h: (N, n_feat) invariant features -> new positions (N, 3) Å
    N = len(x)
    i, j = torch.where(~torch.eye(N, dtype=torch.bool))          # all pairs j != i
    diff = x[i] - x[j]                                            # x_i - x_j, arrows (Å)
    m_ij = phi_e(torch.cat([h[i], h[j], (diff ** 2).sum(1, keepdim=True)], 1))
    C = 1.0 / (N - 1)
    shift = torch.zeros_like(x).index_add_(0, i, diff * phi_x(m_ij))
    return x + C * shift


def broken_update(x, h):
    # Same, but phi_x also sees the raw coordinates x_i (a common mistake)
    N = len(x)
    i, j = torch.where(~torch.eye(N, dtype=torch.bool))
    diff = x[i] - x[j]
    m_ij = phi_e(torch.cat([h[i], h[j], x[i, :1]], 1))            # x-coordinate instead of |x_i - x_j|^2
    return x + torch.zeros_like(x).index_add_(0, i, diff * phi_x(m_ij)) / (N - 1)


x5 = 3.0 * torch.randn(5, 3, dtype=torch.float64)                 # 5 atoms, Å
h5 = torch.randn(5, n_feat, dtype=torch.float64)
R = rotation_z(30.0, dtype=torch.float64)
t = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
with torch.no_grad():
    for name, f in [("EGNN update", egnn_update), ("broken update", broken_update)]:
        rot_err = (f(x5 @ R.T, h5) - f(x5, h5) @ R.T).abs().max().item()
        tr_err = (f(x5 + t, h5) - (f(x5, h5) + t)).abs().max().item()
        print(f"{name:14s} max |f(Rx) - R f(x)| = {rot_err:.1e} Å    max |f(x+t) - (f(x)+t)| = {tr_err:.1e} Å")
""", "fragment")

notes(r"""
The broken update feeds a raw coordinate into the network, so the "how far" number now depends on orientation.
This is the same kind of bug as in Thursday's AI-audit notebook. The EGNN errors (~1e-15) are double-precision
round-off.
""")

md(r"""
### Preview of Week 7: NequIP and MACE

- EGNN carries only distances (numbers) and position arrows.
- **NequIP** (Batzner et al., 2022) and **MACE** (Batatia et al., 2022) carry richer **tensor features**:
  numbers, arrows, and higher-order objects that describe shapes of the neighborhood (like $p$ and $d$ orbitals
  describe angular shapes). Each type rotates in its own well-defined way.
- MACE also builds messages from several neighbors at once (**many-body** messages), which captures angles.
- Machine-learned force fields predict an **invariant energy** $U$ and get **equivariant forces** as
  $\mathbf{F} = -\partial U / \partial \mathbf{x}$ by autograd, exactly as in our Lennard-Jones check.

Week 7 (guest lecture, Dylan Anstine): how these models become force fields for MD.
""", "subslide")

# =============================================================================== attention
md(r"""
## Attention: let the network choose whom to listen to

<img alt="Attention diagram" src="figures/attention.png" width="330px" style="float:right; margin-left:20px"/>

- In a GNN, *who talks to whom* is fixed by geometry (the cutoff).
- In **attention**, every element ("token": a word, a residue) can look at every other one, and the network
  **learns how much** to look at each.
- Works without coordinates: sequences (protein language models), sequence alignments, residue pairs (AlphaFold).

Figure: 2022 course material.
""", "slide")

md(r"""
### Softmax: turning scores into weights

$$
\mathrm{softmax}(\mathbf{s})_k = \frac{e^{s_k}}{\sum_{j} e^{s_j}}
$$

- $\mathbf{s} = (s_1, \dots, s_n)$: any list of scores (dimensionless); output: $n$ weights.
- In words: *exponentiate each score and divide by the total, so the weights are positive and add up to 1;
  larger scores get much larger weights.*

**Worked example:** $\mathbf{s} = (1, 2, 3)$: $e^1, e^2, e^3$, each divided by $e^1 + e^2 + e^3$.
(The same form as Boltzmann populations, $e^{-E/k_BT}/\sum e^{-E/k_BT}$, with the score playing the role of $-E/k_BT$.)
""", "subslide")

code(r"""
def softmax(s):
    e = np.exp(s - s.max())              # subtracting the max avoids overflow and does not change the result
    return e / e.sum()


s = np.array([1.0, 2.0, 3.0])
print("exp(s)         =", np.exp(s).round(3), "  sum =", np.exp(s).sum().round(3))
print("softmax(s)     =", softmax(s).round(3), "  sum =", softmax(s).sum().round(3))
""", "fragment")

md(r"""
### Scaled dot-product attention

$$
\mathrm{Attention}(Q, K, V) = \underbrace{\mathrm{softmax}\!\left(\frac{Q K^{\mathsf T}}{\sqrt{d_k}}\right)}_{A,\ \text{attention weights}} V
$$

- $n$ tokens; each has a **query** (row of $Q$: "what am I looking for?"), a **key** (row of $K$: "what do I
  contain?") and a **value** (row of $V$: "what I pass on"). All dimensionless.
- $d_k$: number of columns of $Q$ and $K$; dividing by $\sqrt{d_k}$ keeps the scores from growing with $d_k$.
- $(QK^{\mathsf T})_{ab}$ = dot product of query $a$ with key $b$: large when they point the same way.
- Softmax is taken **along each row**, so $A_{ab}$ = *how much token $a$ looks at token $b$*; each row adds to 1.
- Output row $a$ = weighted average of the value rows, using row $a$ of $A$ as weights.
""", "subslide")

md(r"""
### A 3-token example ($n = 3$, $d_k = 2$)

$$
Q = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix}, \quad
K = \begin{pmatrix} 2 & 0 \\ 0 & 2 \\ 1 & 1 \end{pmatrix}, \quad
V = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 0.5 & 0.5 \end{pmatrix}
$$

Score of token 1 looking at token 1: $(1, 0)\cdot(2, 0) = 1\cdot 2 + 0 \cdot 0 = 2$, then divide by $\sqrt{2}$.
""", "subslide")

code(r"""
tokens = ["Ala", "Gln", "Lys"]
Q = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
K = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
V = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]])
d_k = Q.shape[1]

scores = Q @ K.T                                   # (3, 3): query a . key b
scaled = scores / np.sqrt(d_k)
A = np.array([softmax(row) for row in scaled])     # softmax along each row
out = A @ V                                        # weighted average of the value rows

np.set_printoptions(precision=3, suppress=True)
print("Q K^T =\n", scores)
print("Q K^T / sqrt(d_k) =\n", scaled)
print("attention weights A (rows add to 1) =\n", A, "\nrow sums:", A.sum(1))
print("output A V =\n", out)
""", "fragment")

code(r"""
fig, ax = plt.subplots(figsize=(5.2, 4.2))
im = ax.imshow(A, cmap="viridis", vmin=0, vmax=1)
for a in range(3):
    for b in range(3):
        ax.text(b, a, f"{A[a, b]:.2f}", ha="center", va="center", fontsize=14,
                color="white" if A[a, b] < 0.5 else "black")
ax.set_xticks(range(3), tokens); ax.set_yticks(range(3), tokens)
ax.set_xlabel("Token being looked at (key)")
ax.set_ylabel("Token looking (query)")
fig.colorbar(im, ax=ax, label="Attention weight")
plt.show()
""", "subslide")

md(r"""
Read across a row: Ala mostly looks at itself, Gln mostly at itself, and Lys (query $(1,1)$) has equal
scores with all three keys, so it spreads its attention evenly.
""", "fragment")

notes(r"""
Check the third row by hand with the class: query (1,1) dotted with keys (2,0), (0,2), (1,1) gives 2, 2, 2,
so all weights equal 1/3. In a real network Q, K, V are not typed in: they are computed from token features
X as Q = X W_Q, K = X W_K, V = X W_V with learned matrices.
""")

md(r"""
### From attention to transformers

<img alt="Transformer encoder-decoder diagram" src="figures/transformer.png" width="260px" style="float:right; margin-left:20px"/>

- In a network: $Q = X W_Q$, $K = X W_K$, $V = X W_V$, where $X$ holds one feature row per token and the
  $W$ matrices are learned.
- **Multi-head attention:** several sets of $W_Q, W_K, W_V$ in parallel, each free to look for a different
  relationship (neighbor in sequence, same charge, contact, …).
- **Transformer block:** attention, then a per-token MLP, each with a residual connection ($\mathbf{h} \leftarrow \mathbf{h} + \dots$, as in our GNN) and normalization.
- Symmetry: attention without position information treats tokens as a **set**: relabel the tokens and the
  outputs are relabeled the same way (permutation equivariance, like a fully connected GNN). Sequence order is
  added on purpose through position encodings.

Figure: 2022 course material.
""", "subslide")

code(r"""
rng = np.random.default_rng(0)
X = rng.normal(size=(3, 4))                                       # 3 tokens, 4 features
W_Q, W_K, W_V = (rng.normal(size=(4, 2)) for _ in range(3))


def self_attention(X):
    Q, K, V = X @ W_Q, X @ W_K, X @ W_V
    A = np.array([softmax(row) for row in Q @ K.T / np.sqrt(Q.shape[1])])
    return A @ V


order = [2, 0, 1]
print("max |Attn(PX) - P Attn(X)| =", f"{np.abs(self_attention(X[order]) - self_attention(X)[order]).max():.1e}")
""", "fragment")

md(r"""
### Transformers on protein sequences: protein language models

- **ESM-2** (Lin et al., *Science* 2023): a transformer trained to fill in masked amino acids in a very large
  set of natural protein sequences. No structures are used in training.
- To fill in a masked residue, it must learn which residues co-vary, which is information about contacts and
  structure.
- The per-residue output vectors (**embeddings**) are useful input features for other tasks.

**Optional lab exercise (Thursday):** predict per-residue flexibility (RMSF from mdCATH MD simulations) from
precomputed ESM-2 embeddings.
""", "subslide")

# =============================================================================== pairs / triangles
md(r"""
## Preview of Week 9: pair representations and triangle updates

AlphaFold 2 (Evoformer, Jumper et al. 2021) and AlphaFold 3 (Pairformer, Abramson et al. 2024) keep a
**pair representation**: a feature vector $\mathbf{z}_{ij}$ for **every pair of residues** $i, j$ (an $N \times N$
table, like a distance map).

**Triangle update:** improve $\mathbf{z}_{ij}$ using a third residue $k$, via the pairs $(i,k)$ and $(j,k)$, for every $k$.
""", "slide")

code(r"""
fig, (axa, axb) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1, 1]})

# (a) a chain of residues with the triangle i, j, k
n_res = 10
tt = np.linspace(0, 1.6 * np.pi, n_res)
cx, cy = 3.0 * np.cos(tt) + 0.25 * np.arange(n_res), 3.0 * np.sin(tt)
ri, rj, rk = 1, 7, 4
axa.plot(cx, cy, "-", color="#BBBBBB", lw=3, zorder=1)
axa.scatter(cx, cy, s=260, color="#DDDDDD", edgecolor="#777777", zorder=2)
for (p, q), col in [((ri, rj), "#D55E00"), ((ri, rk), "#0072B2"), ((rj, rk), "#0072B2")]:
    axa.plot([cx[p], cx[q]], [cy[p], cy[q]], color=col, lw=3, zorder=3)
for r_, lab in [(ri, "i"), (rj, "j"), (rk, "k")]:
    axa.scatter(cx[r_], cy[r_], s=420, color="white", edgecolor="black", lw=2, zorder=4)
    axa.text(cx[r_], cy[r_], lab, ha="center", va="center", fontsize=15, style="italic", zorder=5)
axa.set_aspect("equal"); axa.axis("off")
axa.text(0.0, 1.0, "a", transform=axa.transAxes, fontsize=16, fontweight="bold", va="top")

# (b) the N x N pair table with z_ij, z_ik, z_jk highlighted
grid = np.zeros((n_res, n_res))
axb.imshow(grid, cmap="Greys", vmin=0, vmax=1)
for (p, q), col in [((ri, rj), "#D55E00"), ((ri, rk), "#0072B2"), ((rj, rk), "#0072B2")]:
    axb.add_patch(plt.Rectangle((q - 0.5, p - 0.5), 1, 1, color=col))
axb.set_xticks(range(n_res), range(1, n_res + 1)); axb.set_yticks(range(n_res), range(1, n_res + 1))
axb.set_xticks(np.arange(-0.5, n_res), minor=True); axb.set_yticks(np.arange(-0.5, n_res), minor=True)
axb.grid(which="minor", color="#CCCCCC", lw=1); axb.tick_params(which="minor", length=0)
axb.set_xlabel("Residue index (second of the pair)")
axb.set_ylabel("Residue index (first of the pair)")
for (p, q), lab in [((ri, rj), "ij"), ((ri, rk), "ik"), ((rj, rk), "jk")]:
    axb.text(q, p, lab, ha="center", va="center", color="white", fontsize=11, style="italic")
axb.text(-0.25, 1.0, "b", transform=axb.transAxes, fontsize=16, fontweight="bold", va="top")
fig.tight_layout()
plt.show()
""", "fragment")

md(r"""
(a) Residues $i$, $j$, $k$ along a chain. (b) The pair table: the entry $\mathbf{z}_{ij}$ (orange) is updated
from $\mathbf{z}_{ik}$ and $\mathbf{z}_{jk}$ (blue), summed over every $k$.
Intuition: *if $i$ is close to $k$ and $j$ is close to $k$, then $i$ and $j$ cannot be far apart* (the triangle
inequality), so the pair table becomes geometrically consistent.
""", "fragment")

md(r"""
A one-number-per-pair version of the "outgoing" triangle update:

$$ z_{ij} \leftarrow z_{ij} + \sum_{k} z_{ik}\, z_{jk} $$

In words: *pair $(i,j)$ gets a large boost when there are residues $k$ that are strongly paired with both.*
This sum over $k$ is a matrix product, $Z Z^{\mathsf T}$. (The real update uses learned functions of
$\mathbf{z}_{ik}$ and $\mathbf{z}_{jk}$ and vectors instead of single numbers.)
""", "subslide")

code(r"""
# 4 residues; z = 1 for "in contact", 0 otherwise. Residues 1 and 3 are not yet in contact,
# but both are in contact with residue 2.
Z = np.array([[1, 1, 0, 0],
              [1, 1, 1, 0],
              [0, 1, 1, 1],
              [0, 0, 1, 1]], dtype=float)
triangle = Z @ Z.T                                  # triangle[i, j] = sum over k of Z[i, k] * Z[j, k]
print("sum_k z_ik z_jk =\n", triangle)
print("boost for the pair (residue 1, residue 3):", triangle[0, 2])
""", "fragment")

notes(r"""
Keep this conceptual; Week 9 covers the Evoformer/Pairformer in detail. The point for today: attention and
triangle updates are the "architecture vocabulary" AlphaFold is built from. AF3 replaces the AF2 structure module
by a diffusion module (Week 10 generative models).
""")

# =============================================================================== summary
md(r"""
## Summary: architecture → symmetry built in → where it appears later

| Architecture | Input | Symmetry built in | Later in the course |
|---|---|---|---|
| MLP on xyz | flattened coordinates | none | baseline in Thursday's lab |
| MLP on distances | distance list | rotation, translation | baseline in Thursday's lab |
| CNN | grids (images, maps, densities) | shifts on the grid | (context only) |
| Invariant GNN (message passing) | atoms + neighbor list | rotation, translation, permutation | Thursday's lab; Week 7 (cutoffs) |
| Equivariant GNN (EGNN, NequIP, MACE) | atoms + vectors/tensors | same, with arrow outputs that rotate | **Week 7** ML force fields |
| Transformer / attention | sequences, sets, pairs | permutation (positions added on purpose) | **Week 9** AF2/AF3; ESM (optional lab) |
| Pair + triangle updates, diffusion | residue pairs, coordinates | | **Week 9** AF2/AF3; **Week 10** generative ensembles |
""", "slide")

md(r"""
## Thursday's lab

1. Write symmetry tests (rotation, translation, permutation) and run them on the xyz-MLP, the distance MLP and a GNN.
2. Train a GNN on $R_g$, SASA and the PB solvation energy of (AAQAA)$_3$; compare with the MLPs over several seeds.
3. Leaderboard: PB solvation energy on hidden, randomly rotated test conformations.
4. Break the model: find a conformation where your model is badly wrong, and explain why.

**Prediction prompt (write it down now):** which target will benefit most from the GNN over the distance MLP, and why?
""", "subslide")

md(r"""
## References

- Satorras, Hoogeboom & Welling, E(n) equivariant graph neural networks, ICML 2021. [arXiv:2102.09844](https://arxiv.org/abs/2102.09844)
- Gilmer et al., Neural message passing for quantum chemistry, ICML 2017. [arXiv:1704.01212](https://arxiv.org/abs/1704.01212)
- Schütt et al., SchNet, NeurIPS 2017. [arXiv:1706.08566](https://arxiv.org/abs/1706.08566)
- Batzner et al., NequIP, *Nat. Commun.* 2022. [arXiv:2101.03164](https://arxiv.org/abs/2101.03164)
- Batatia et al., MACE, NeurIPS 2022. [arXiv:2206.07697](https://arxiv.org/abs/2206.07697)
- Vaswani et al., Attention is all you need, NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Lin et al., Evolutionary-scale prediction of atomic-level protein structure with a language model (ESM-2), *Science* 2023.
- Jumper et al., AlphaFold 2, *Nature* 2021; Abramson et al., AlphaFold 3, *Nature* 2024.
- A gentle visual introduction to GNNs: [distill.pub/2021/gnn-intro](https://distill.pub/2021/gnn-intro/)
""", "subslide")

# =============================================================================== write
nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata = {
    "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
    "rise": {"scroll": True, "width": 1280, "height": 800, "transition": "none",
             "theme": "simple", "enable_chalkboard": False, "slideNumber": True},
    "celltoolbar": "Slideshow",
}
assert all("slideshow" in c.metadata for c in nb.cells)
nbf.write(nb, OUT)
print(f"wrote {OUT} with {len(cells)} cells")


# =============================================================================== optional executor
def execute_inprocess(path):
    """Execute a notebook in an in-process IPython kernel (no ZMQ sockets).

    Only needed where the sandbox forbids socket creation (the Nov 2026 build host), so that
    `jupyter nbconvert --execute` cannot start a kernel. Outputs are stored in standard nbformat form.
    On ICER or a laptop, use the nbconvert command in the module docstring instead.
    """
    import os
    import sys
    import time
    from queue import Empty

    from ipykernel.inprocess.manager import InProcessKernelManager

    nbk = nbf.read(path, as_version=4)
    os.chdir(path.parent)
    sys.path.insert(0, str(path.parent))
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
            # in-process stdout messages carry a different parent header; cells run one at a time,
            # so every stream message seen before "idle" belongs to the current cell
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
    for cell in nbk.cells:
        if cell.cell_type != "code":
            continue
        cell.outputs, cell.execution_count, err = run(cell.source)
        if err:
            nbf.write(nbk, path)
            raise RuntimeError(f"cell failed:\n{cell.source[:300]}\n{cell.outputs[-1]}")
    kc.stop_channels()
    km.shutdown_kernel()
    nbf.write(nbk, path)
    print(f"executed {path.name} in {time.time() - t0:.0f} s (in-process kernel)")


if __name__ == "__main__":
    import sys
    if "--execute" in sys.argv:
        execute_inprocess(OUT)
