"""
Build the Week 10 lab notebook in two versions from one source:

  Week-10/W10_Lab_GenerativeEnsembles.ipynb                       (student, no outputs)
  Week-10/instructor/W10_Lab_GenerativeEnsembles_SOLUTIONS.ipynb  (filled in; execute to test)

Each code cell is either shared, or a (student, solution) pair. Markdown answer cells
exist only in the solutions. Run from the repository root or from Week-10/.
"""
from pathlib import Path
import nbformat as nbf

HERE = Path(__file__).resolve().parent
WEEK = HERE.parent

cells = []  # (kind, student_src or None, solution_src or None)


def md(src, sol_only=False):
    cells.append(("markdown", None if sol_only else src.strip("\n"), src.strip("\n")))


def answer(src):
    md("**Example answer (instructors).** " + src.strip("\n"), sol_only=True)


def code(src, solution=None):
    src = src.strip("\n")
    cells.append(("code", src, (solution or src).strip("\n")))


TODO = "# YOUR CODE HERE\nraise NotImplementedError()"

# =============================================================================== header
md(r"""
# Week 10 Lab: Generative models for molecular ensembles

**Name:** YOUR NAME HERE  **Team:** YOUR TEAM HERE

Today you will train a generative model that produces conformations of alanine dipeptide, and then decide, with numbers and error bars, how good its ensemble is. The second half compares pretrained ensemble generators (aSAM/aSAMt and BioEmu2) with your team's simulation campaign.

| Part | Topic | Time (min) |
|---|---|---|
| 0 | The MD reference and its error bars | 15 |
| 1 | Comparing distributions: histograms and JS divergence | 15 |
| 2 | Flow matching on the (φ, ψ) torus | 35 |
| 3 | Evaluating the generated ensemble; the "Turing test" | 25 |
| 4 | Leaderboard (fixed budget) | in your own time |
| 5 | Optional: diffusion (DDPM) and Cartesian coordinates | optional |

**Units used in this notebook.** Dihedral angles φ and ψ are in **radians** inside every function and in **degrees** on every plot. Positions are in **nm**. Probabilities and JS divergences are dimensionless; JS is reported in **bits** (log base 2).

**AI use.** You may use AI coding assistants. Keep the AI-use log at the end of the notebook up to date: what you asked, what was wrong, what you changed. You are responsible for every line.
""")

md(r"""
## Setup

`w10_tools.py` (in this folder) contains the data loader and the evaluation functions (histograms, JS divergence, basin populations, classifier test, validity checks). Open it and skim it: every metric you report today comes from there, and you should be able to explain each one.
""")

code(r"""
import os, sys, time, math
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

import w10_tools as wt

# Course figure style (no titles; sentence-case axis labels with units)
for path in ["..", "../Week-03"]:
    sys.path.insert(0, path)
try:
    from course_style import apply_course_style, check_figure
    apply_course_style()
except ImportError:
    print("course_style.py not found; using matplotlib defaults")
    check_figure = None

torch.set_num_threads(4)          # an OnDemand CPU session; change if you asked for more cores
device = torch.device("cpu")       # everything today trains in seconds to minutes on a CPU
print("torch", torch.__version__)
""")

# =============================================================================== part 0
md(r"""
## Part 0 — The MD reference and its error bars

The data are three independent 250 ns simulations of alanine dipeptide in explicit water (one frame per ps; Computational Molecular Biology Group, FU Berlin; CC BY 4.0). We use only the two backbone dihedral angles, φ and ψ.

**Train/test split.** For each trajectory, the **first 125 ns** is training data and the **last 125 ns** is held out. The three held-out halves are three *independent replicas* of the true ensemble. Every number you report today is computed against each replica separately, so it comes with a mean and a standard error:

$$\bar{x} = \frac{1}{n}\sum_{i=1}^{n} x_i, \qquad \mathrm{SEM} = \frac{s}{\sqrt{n}}, \qquad s = \sqrt{\frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar{x})^2}$$

Here $x_i$ is the value of a metric for replica $i$, $n = 3$ is the number of replicas, $s$ is their standard deviation and SEM is the standard error of the mean. In words: the error bar is the spread between replicas, shrunk by the square root of how many replicas you have. (This is the Week 3 and Week 8 error bar, applied to a generative model.)
""")

code(r"""
train = wt.load_dihedrals("train")   # list of 3 arrays, each (125000, 2): (phi, psi) in radians
test = wt.load_dihedrals("test")     # the 3 held-out replicas
for i, (a, b) in enumerate(zip(train, test)):
    print(f"trajectory {i}: train {a.shape}, test {b.shape}, phi range {np.degrees(a[:, 0].min()):.0f} to {np.degrees(a[:, 0].max()):.0f} degrees")
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
for i, ax in enumerate(axes):
    wt.plot_ramachandran(ax, test[i], colorbar=(i == 2))
    ax.text(0.03, 0.95, f"Replica {i}", transform=ax.transAxes, va="top", color="white")
plt.show()
""")

md(r"""
The three basins are labelled in `wt.basin_populations` (read its docstring): **β/PPII** (upper left, extended), **α_R** (middle left, right-handed helix) and **α_L** (φ > 0, left-handed helix). The table gives each basin's population in the three held-out replicas.
""")

code(r"""
pops = [wt.basin_populations(r) for r in test]
for b in wt.BASINS:
    vals = [p[b] for p in pops]
    m, s = wt.mean_sem(vals)
    print(f"{b:10s}  replicas {np.round(vals, 3)}  ->  {m:.3f} ± {s:.3f}")
""")

md(r"""
**Q0.** Which basin's population differs most between replicas, *relative to its size*? What does that tell you about how well 125 ns of MD has converged that basin, and about how precisely any model can be judged on it?

*Your answer:*
""")
answer(r"""α_L: about 0.016–0.041 between replicas (SEM ≈ 0.006 on a mean ≈ 0.032, a relative error near 20%), versus ~1–3% relative for β and α_R. Transitions into α_L are rare on a 125 ns timescale, so each replica visits it only a few times. A model's α_L population can only be judged to within that error bar; a model giving 0.025 or 0.040 is consistent with MD.""")

# =============================================================================== part 1
md(r"""
## Part 1 — Comparing two distributions

A generative model is good if its samples have the *same distribution* as the MD. To put a number on "same distribution" we turn both sets of samples into histograms and compare the histograms.

**A 3-bin example, by hand first.** Suppose MD puts its frames in three bins with probabilities $p = (0.5, 0.5, 0)$ and a model gives $q = (0.25, 0.25, 0.5)$.

The **Kullback–Leibler divergence** is

$$\mathrm{KL}(p \,\|\, q) = \sum_{i} p_i \log_2 \frac{p_i}{q_i}$$

where $p_i$ and $q_i$ are the probabilities of bin $i$ (dimensionless, each set summing to 1) and $\log_2$ gives the answer in bits. In words: for every bin, how much more (or less) probable it is under $p$ than under $q$, weighted by how often $p$ visits it. It is zero only if $p = q$. Two problems: it is not symmetric, $\mathrm{KL}(p\|q) \neq \mathrm{KL}(q\|p)$, and it is infinite if $q_i = 0$ in a bin where $p_i > 0$ — which happens all the time with finite samples.

The **Jensen–Shannon (JS) divergence** fixes both by comparing each distribution with their average $m = \tfrac{1}{2}(p + q)$:

$$\mathrm{JS}(p, q) = \tfrac{1}{2}\,\mathrm{KL}(p \,\|\, m) + \tfrac{1}{2}\,\mathrm{KL}(q \,\|\, m)$$

In words: how far each distribution is from the average of the two. With $\log_2$ it lies between 0 (identical) and 1 bit (no overlap at all).

Worked example: $m = (0.375, 0.375, 0.25)$.
- $\mathrm{KL}(p\|m) = 0.5\log_2\frac{0.5}{0.375} + 0.5\log_2\frac{0.5}{0.375} + 0 = \log_2\frac{4}{3} = 0.415$ bits (the empty bin contributes 0, because $0 \cdot \log 0 = 0$).
- $\mathrm{KL}(q\|m) = 0.25\log_2\frac{0.25}{0.375}\times 2 + 0.5\log_2\frac{0.5}{0.25} = -0.292 + 0.5 = 0.208$ bits.
- $\mathrm{JS} = \tfrac{1}{2}(0.415 + 0.208) = 0.311$ bits.

**Task 1a.** Check this with `wt.js_divergence` (read its code; it implements the equation line by line).
""")
code(r"""
p = np.array([0.5, 0.5, 0.0])
q = np.array([0.25, 0.25, 0.5])
# YOUR CODE HERE: print wt.js_divergence(p, q) and check it against the hand calculation
""", r"""
p = np.array([0.5, 0.5, 0.0])
q = np.array([0.25, 0.25, 0.5])
js = wt.js_divergence(p, q)
print(f"JS = {js:.3f} bits")
assert abs(js - 0.311) < 1e-3
""")

md(r"""
**Angles are periodic.** φ = +179° and φ = −179° are 2° apart, not 358°. Any calculation with angles must respect this, otherwise frames near ±180° are put in the wrong place. `wt.wrap_angle` maps any angle into $[-\pi, \pi)$:

$$\mathrm{wrap}(a) = \big((a + \pi) \bmod 2\pi\big) - \pi$$

In words: shift so that $-\pi$ becomes 0, take the remainder after dividing by one full turn, and shift back.

**Task 1b.** Compute the *signed shortest difference* between φ₁ = 170° and φ₂ = −170° (that is, wrap(φ₂ − φ₁)), in degrees. Predict the answer before running.
""")
code(r"""
phi1, phi2 = np.radians(170.0), np.radians(-170.0)
# YOUR CODE HERE
""", r"""
phi1, phi2 = np.radians(170.0), np.radians(-170.0)
print("naive difference:", np.degrees(phi2 - phi1), "degrees")
print("shortest signed difference:", np.degrees(wt.wrap_angle(phi2 - phi1)), "degrees")
""")

md(r"""
**What is a "good" JS value?** Even two MD replicas of the same system do not give JS = 0, because each is a finite sample. This *noise floor* is the best any model can be expected to reach.

**Task 1c.** For each MD *training* half, draw 50 000 frames at random and compute its JS divergence to the three held-out replicas with `wt.js_to_replicas(samples, test, n_ref=50000)`. (`n_ref` subsamples each replica to the same size, so you compare like with like.) Report mean ± SEM for each training half.
""")
code(r"""
N = 50000
rng = np.random.default_rng(0)
# YOUR CODE HERE
""", r"""
N = 50000
rng = np.random.default_rng(0)
floor = []
for i, tr in enumerate(train):
    s = tr[rng.choice(len(tr), N, replace=False)]
    vals, m, se = wt.js_to_replicas(s, test, n_ref=N)
    floor.append(m)
    print(f"MD training half {i}: JS = {m:.4f} ± {se:.4f} bits   (per replica {np.round(vals, 4)})")
print(f"noise floor ≈ {np.min(floor):.4f}–{np.max(floor):.4f} bits")
""")
answer(r"""The floor is about 0.006–0.012 bits for 50 000 samples and 36 × 36 bins. Training half 1 is noticeably worse: its α_L population differs from the held-out halves. A model at ~0.01 bits is as close to the held-out MD as another 125 ns of MD is.""")

# =============================================================================== part 2
md(r"""
## Part 2 — Flow matching on the (φ, ψ) torus

**The idea, in pictures first.** Take a cloud of random points spread evenly over the Ramachandran square (the *noise*). Take the cloud of MD points (the *data*). Pair each noise point with a data point and draw a straight line between them. A flow-matching model learns the **velocity field** that moves points along those lines: given a point and a time $t$ between 0 (all noise) and 1 (all data), which way and how fast should it move? To generate new conformations, drop fresh random points and follow the learned velocity from $t = 0$ to $t = 1$ — exactly like integrating an equation of motion with a fixed timestep (Week 2), except the "force" is a velocity learned by a network.

Because φ and ψ are periodic, the Ramachandran square is really a **torus**: leaving the right edge brings you back on the left. "Straight line" therefore means the *shortest* way around, using `wrap`.

**The equations.** Symbols:
- $\mathbf{x}_0 = (\phi_0, \psi_0)$: a noise sample, drawn uniformly from $[-\pi, \pi)^2$ (radians);
- $\mathbf{x}_1 = (\phi_1, \psi_1)$: a data sample from the MD training set (radians);
- $t$: time along the path, dimensionless, from 0 to 1;
- $\mathbf{v}_\theta(\mathbf{x}, t)$: the network's predicted velocity (radians per unit $t$), with parameters $\theta$.

1. Shortest displacement from noise to data: $\;\mathbf{d} = \mathrm{wrap}(\mathbf{x}_1 - \mathbf{x}_0)$
2. Point on the path at time $t$: $\;\mathbf{x}_t = \mathrm{wrap}(\mathbf{x}_0 + t\,\mathbf{d})$
3. The velocity along a straight path is constant, so the **target** is $\mathbf{d}$ itself.
4. Loss (mean squared error over a batch of $B$ pairs, in rad²):
$$\mathcal{L}(\theta) = \frac{1}{B}\sum_{b=1}^{B} \big\| \mathbf{v}_\theta(\mathbf{x}_{t,b}, t_b) - \mathbf{d}_b \big\|^2$$
   In words: at a random point along a random noise-to-data path, the network should predict the direction and length of that path.
5. Sampling with $K$ Euler steps of size $\Delta t = 1/K$, starting from fresh noise at $t = 0$:
$$\mathbf{x} \leftarrow \mathrm{wrap}\big(\mathbf{x} + \Delta t\; \mathbf{v}_\theta(\mathbf{x}, t)\big), \qquad t \leftarrow t + \Delta t$$
   In words: move a small step along the learned velocity, wrap back onto the torus, repeat.

*Units check:* $\Delta t$ is dimensionless and $\mathbf{v}_\theta$ is in radians per unit $t$, so $\Delta t\,\mathbf{v}_\theta$ is in radians, like $\mathbf{x}$.

**Worked example (1-D, φ only).** $\phi_0 = 170°$, $\phi_1 = -170°$. Then $d = \mathrm{wrap}(-340°) = +20°$, and at $t = 0.5$, $\phi_t = \mathrm{wrap}(170° + 10°) = -180°$: the path crosses the edge of the plot, which is correct — the short way round goes through 180°.

**Task 2a.** Implement the two functions below and run the tests. The tests are part of your grade: code without passing checks gets partial credit.
""")
code(r"""
def wrap(a):
    # torch version of wt.wrap_angle: map angles (radians) into [-pi, pi)
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def flow_matching_pair(x1, t):
    # x1: (B, 2) data angles; t: (B, 1) times in [0, 1]
    # returns x_t (B, 2) and the target velocity d (B, 2). Draw x0 uniformly in [-pi, pi)^2.
    x0 = (torch.rand_like(x1) * 2 - 1) * math.pi
    # YOUR CODE HERE
    raise NotImplementedError()


def interpolate(x0, x1, t):
    # the same, but with x0 given (used by the tests below)
    # YOUR CODE HERE
    raise NotImplementedError()
""", r"""
def wrap(a):
    # torch version of wt.wrap_angle: map angles (radians) into [-pi, pi)
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


def interpolate(x0, x1, t):
    d = wrap(x1 - x0)             # equation 1: shortest displacement
    xt = wrap(x0 + t * d)         # equation 2: point on the path
    return xt, d                  # equation 3: target velocity = d


def flow_matching_pair(x1, t):
    # x1: (B, 2) data angles; t: (B, 1) times in [0, 1]
    x0 = (torch.rand_like(x1) * 2 - 1) * math.pi
    return interpolate(x0, x1, t)
""")
code(r"""
# Tests (do not edit). Angles in degrees for readability.
deg = lambda a: torch.tensor([[math.radians(a[0]), math.radians(a[1])]])
xt, d = interpolate(deg((170, 0)), deg((-170, 0)), torch.tensor([[0.5]]))
assert abs(math.degrees(d[0, 0]) - 20) < 1e-4, "shortest displacement should be +20 degrees"
assert abs(abs(math.degrees(xt[0, 0])) - 180) < 1e-4, "midpoint should be at ±180 degrees"
xt, d = interpolate(deg((-60, 140)), deg((60, -40)), torch.tensor([[1.0]]))
assert torch.allclose(wrap(xt - deg((60, -40))), torch.zeros(1, 2), atol=1e-5), "x_t at t=1 must be the data point"
xt, d = interpolate(deg((-60, 140)), deg((60, -40)), torch.tensor([[0.0]]))
assert torch.allclose(wrap(xt - deg((-60, 140))), torch.zeros(1, 2), atol=1e-5), "x_t at t=0 must be the noise point"
print("all interpolation tests pass")
""")

md(r"""
**The network.** $\mathbf{v}_\theta$ is a small multilayer perceptron (Week 4). Its input is not the raw angles but $(\cos\phi, \sin\phi, \cos\psi, \sin\psi)$, which are the same at +180° and −180°, so the network cannot see a fake edge. Time enters as a few sine/cosine features of $t$. This cell is provided.
""")
code(r"""
def time_features(t, n_freq=4):
    k = torch.arange(1, n_freq + 1, dtype=t.dtype) * math.pi
    return torch.cat([t, torch.sin(k * t), torch.cos(k * t)], dim=1)


class VelocityNet(nn.Module):
    def __init__(self, hidden=128, layers=3):
        super().__init__()
        mods, d = [], 4 + 9
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        mods.append(nn.Linear(d, 2))
        self.net = nn.Sequential(*mods)

    def forward(self, x, t):
        return self.net(torch.cat([torch.cos(x), torch.sin(x), time_features(t)], dim=1))
""")

md(r"""
**Task 2b.** Implement the loss (equation 4) and the Euler sampler (equation 5).
""")
code(r"""
def fm_loss(model, x1):
    t = torch.rand(x1.shape[0], 1)
    # YOUR CODE HERE
    raise NotImplementedError()


@torch.no_grad()
def sample(model, n, n_steps=50):
    x = (torch.rand(n, 2) * 2 - 1) * math.pi    # noise at t = 0
    dt = 1.0 / n_steps
    # YOUR CODE HERE
    raise NotImplementedError()
""", r"""
def fm_loss(model, x1):
    t = torch.rand(x1.shape[0], 1)
    xt, d = flow_matching_pair(x1, t)
    return ((model(xt, t) - d) ** 2).sum(dim=1).mean()


@torch.no_grad()
def sample(model, n, n_steps=50):
    x = (torch.rand(n, 2) * 2 - 1) * math.pi    # noise at t = 0
    dt = 1.0 / n_steps
    for i in range(n_steps):
        t = torch.full((n, 1), i * dt)
        x = wrap(x + dt * model(x, t))
    return x
""")
code(r"""
# Test: a model whose velocity is always zero must return the noise unchanged (still uniform).
class Zero(nn.Module):
    def forward(self, x, t):
        return torch.zeros_like(x)
s = sample(Zero(), 20000).numpy()
assert s.min() >= -math.pi and s.max() < math.pi, "samples must stay in [-pi, pi)"
assert abs(wt.basin_populations(s)["alpha_L"] - 0.5) < 0.02, "uniform noise has half its points at phi >= 0"
print("sampler tests pass")
""")

md(r"""
**Prediction (before you train).** *Which basin will your model under- or over-populate, and why?* Write your prediction here, with a reason, before running the next cell. You will be graded on how you reconcile it with the result, not on whether it was right.

*Your prediction:*
""")
code(r"""
def train_model(model, data, n_steps=3000, batch=1024, lr=2e-3, seed=0, log_every=500):
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    history, t0 = [], time.time()
    for step in range(1, n_steps + 1):
        idx = torch.randint(0, data.shape[0], (batch,))
        loss = fm_loss(model, data[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        history.append(loss.item())
        if step % log_every == 0:
            print(f"step {step:5d}  loss {np.mean(history[-log_every:]):.3f} rad^2  ({time.time() - t0:.0f} s)")
    return np.array(history)

X_train = torch.tensor(np.concatenate(train), dtype=torch.float32)   # all three training halves
model = VelocityNet()
history = train_model(model, X_train, n_steps=3000)
""")
code(r"""
fig, ax = plt.subplots()
ax.plot(np.arange(1, len(history) + 1), history, lw=1)
ax.set_xlabel("Training step")
ax.set_ylabel("Flow-matching loss (rad²)")
plt.show()
""")
md(r"""
**Q2.** The loss levels off well above zero. Why can a flow-matching loss never reach zero, even for a perfect model? (Hint: for a given $\mathbf{x}_t$ and $t$, is there one correct target $\mathbf{d}$?)

*Your answer:*
""")
answer(r"""Many different (noise, data) pairs pass through the same point $\mathbf{x}_t$ at the same $t$, each with a different $\mathbf{d}$. The best possible prediction is their *average*, so the loss keeps the variance of $\mathbf{d}$ around that average. The loss value is therefore not a measure of sample quality; only the evaluation in Part 3 is.""")

# =============================================================================== part 3
md(r"""
## Part 3 — Evaluating the generated ensemble

Generate 50 000 conformations and evaluate them three ways: a picture, JS divergence with error bars, and basin populations with error bars.
""")
code(r"""
t0 = time.time()
gen = sample(model, 50000, n_steps=50).numpy().astype(np.float64)
print(f"sampled {len(gen)} conformations in {time.time() - t0:.1f} s")

# Compare equal-sized samples: with more frames, rarer (higher free-energy) bins fill in.
md_same_n = np.concatenate(test)[np.random.default_rng(0).choice(3 * len(test[0]), len(gen), replace=False)]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), constrained_layout=True)
wt.plot_ramachandran(axes[0], md_same_n, colorbar=False)
wt.plot_ramachandran(axes[1], gen)
axes[0].text(0.03, 0.95, "MD (held out)", transform=axes[0].transAxes, va="top", color="white")
axes[1].text(0.03, 0.95, "Flow matching", transform=axes[1].transAxes, va="top", color="white")
plt.show()
""")
md(r"""
**Task 3a.** Compute the JS divergence of `gen` to the held-out replicas (mean ± SEM), and the basin table (`wt.basin_table({"Flow matching": gen}, test)`). Compare both with the MD noise floor from Task 1c.
""")
code(TODO, r"""
vals, js_m, js_se = wt.js_to_replicas(gen, test, n_ref=len(gen))
print(f"JS(flow matching, held-out MD) = {js_m:.4f} ± {js_se:.4f} bits   (noise floor {min(floor):.4f}–{max(floor):.4f})")
print(wt.basin_table({"Flow matching": gen}, test).round(3))
""")
answer(r"""Reference run (3000 steps, seed 0): JS = 0.020 ± 0.0002 bits, about two to three times the MD noise floor (0.006–0.012); 10 000 steps with 200 Euler steps reaches 0.010 (Part 4). Basins: β 0.631 vs MD 0.653 ± 0.009 (under-populated, ~2.5 SEM), α_R 0.330 vs 0.315 ± 0.007 (over-populated, ~2 SEM), α_L 0.039 vs 0.032 ± 0.006 (within ~1 SEM). The Ramachandran plot shows why: the under-trained model smears probability into the high-free-energy regions between basins (scattered points at φ > 0 outside α_L, and between β and α_R), and the β–α_R boundary is blurred. A good reconciliation of the prediction notes that α_L, often predicted to be lost because it is rare, is in fact reproduced within the (large) MD error bar. Exact values depend on the seed.""")

md(r"""
### The "Turing test" for ensembles

JS on a 36 × 36 histogram only sees what the histogram resolves. A **classifier two-sample test** asks a different question: can a machine-learning classifier tell generated samples from MD samples? Train a classifier on a labelled mix of the two, then measure its accuracy on new samples:
- accuracy ≈ 0.5: it is guessing; the ensembles are indistinguishable *to this classifier*;
- accuracy ≈ 1: they are easy to tell apart.

The standard error of an accuracy $a$ measured on $n$ test samples is $\sqrt{a(1-a)/n}$ (a binomial proportion).

**Task 3b.** Run `wt.classifier_two_sample_test(gen, np.concatenate(test))`. Then run the *same test between MD and MD*: an MD training half against the held-out MD. That is your baseline.
""")
code(TODO, r"""
pooled_test = np.concatenate(test)
acc, se = wt.classifier_two_sample_test(gen, pooled_test)
print(f"flow matching vs MD: accuracy {acc:.3f} ± {se:.3f}")
acc0, se0 = wt.classifier_two_sample_test(train[0], pooled_test)
print(f"MD training half 0 vs held-out MD: accuracy {acc0:.3f} ± {se0:.3f}")
""")
md(r"""
**Task 3c — what does each metric miss?** Two deliberately bad "models" are below.
1. `independent`: draws φ from the MD φ values and ψ from the MD ψ values *independently*, so each angle alone is perfect but the link between them is lost.
2. `memorizer`: returns training frames, unchanged.

Before running: predict for each one whether JS, the basin table and the classifier will flag it. Then run, and explain what you see.
""")
code(r"""
rng = np.random.default_rng(1)
pooled_test = np.concatenate(test)
tr_all = np.concatenate(train)
independent = np.stack([rng.choice(tr_all[:, 0], 50000), rng.choice(tr_all[:, 1], 50000)], axis=1)
memorizer = tr_all[rng.choice(len(tr_all), 50000, replace=False)]

for name, x in [("independent", independent), ("memorizer", memorizer)]:
    _, m, s = wt.js_to_replicas(x, test, n_ref=50000)
    acc, se = wt.classifier_two_sample_test(x, pooled_test)
    print(f"{name:12s} JS {m:.4f} ± {s:.4f} bits   classifier accuracy {acc:.3f} ± {se:.3f}")
print(wt.basin_table({"independent": independent, "memorizer": memorizer}, test).round(3))
""")
md(r"""
*Your answers:* (1) what each metric caught or missed for each fake model; (2) which metric you would trust most and why; (3) what *no* metric in this notebook can detect.
""")
answer(r"""Reference run: `independent` JS = 0.047 ± 0.002 bits and classifier accuracy 0.558 ± 0.004; α_R 0.356 vs 0.315 ± 0.007. Both the 2-D JS and the classifier see the lost φ–ψ correlation, but every 1-D check (a φ histogram, a ψ histogram) would look perfect; the basin table is off because α_R needs a specific ψ *given* φ < 0. `memorizer`: JS = 0.0057 ± 0.0006 bits and accuracy 0.505 ± 0.004 — at or *better than* the MD–MD baselines (a single training half gives 0.006–0.012 bits and 0.517), because it draws from all three training halves. Every metric says it is perfect, yet it has generated nothing new. Only comparing generated samples with the *training set* (e.g. nearest-neighbour distances) would reveal copying. No metric here checks *kinetics* (the order and timing of transitions): a model of the equilibrium distribution says nothing about rates, which is why BioEmu2's time-lagged mode and Week 8 MSMs are a separate question. The classifier is the most sensitive of the three, but always needs the MD–MD baseline next to it.""")

# =============================================================================== part 4
md(r"""
## Part 4 — Leaderboard

**Budget:** training must take **≤ 120 s on 4 CPU cores** (an OnDemand session; report the time printed by `train_model`), sampling ≤ 60 s. Anything inside the budget is allowed: network width and depth, number of training steps, learning rate, batch size, number of Euler steps, a different time feature, an entirely different generative model.

**Score:** JS divergence (bits) to the three held-out replicas, mean ± SEM, from 50 000 samples. Submit:
- `leaderboard_samples.npy` — shape (50000, 2), radians;
- the notebook cells that define, train and sample your model. Instructors re-run them to confirm the samples and the budget. Submitting MD frames (the memorizer) scores well on JS and is disqualified; Task 3c shows why the re-run is needed.

Record what you tried in a short table (setting → JS ± SEM → training time), including the settings that did *not* help. Two models whose JS error bars overlap are tied.
""")
code(r"""
# YOUR EXPERIMENTS HERE. Example: a longer run with more Euler steps.
# model_lb = VelocityNet(hidden=128)
# history_lb = train_model(model_lb, X_train, n_steps=10000)
# gen_lb = sample(model_lb, 50000, n_steps=200).numpy().astype(np.float64)
# print(wt.js_to_replicas(gen_lb, test, n_ref=50000)[1:])
# np.save("leaderboard_samples.npy", gen_lb)
""", r"""
# Reference results on 4 CPU cores (training time, JS mean ± SEM):
#   3000 steps, hidden 128, 50 Euler     ->   8 s, 0.0207 ± 0.0005
#   10000 steps, hidden 128, 200 Euler   ->  19 s, 0.0097 ± 0.0004
#   10000 steps, hidden 256, 200 Euler   ->  44 s, 0.0081 ± 0.0005
#   20000 steps, hidden 256, 200 Euler   ->  88 s, 0.0070 ± 0.0005   (at the MD noise floor)
model_lb = VelocityNet(hidden=128)
history_lb = train_model(model_lb, X_train, n_steps=10000, log_every=5000)
gen_lb = sample(model_lb, 50000, n_steps=200).numpy().astype(np.float64)
vals, m, s = wt.js_to_replicas(gen_lb, test, n_ref=50000)
print(f"JS = {m:.4f} ± {s:.4f} bits")
""")

# =============================================================================== part 5
md(r"""
## Part 5 (optional) — Diffusion, and Cartesian coordinates

### 5a. Denoising diffusion (DDPM)

A diffusion model works the other way round: it learns to *remove noise*. Training adds Gaussian noise to a data point in many small steps $s = 1, \dots, T$ following a fixed **noise schedule**, and the network learns to predict the noise that was added. Sampling starts from pure noise and removes it step by step.

To avoid the periodicity problem we diffuse in the 4-D embedding $\mathbf{y} = (\cos\phi, \sin\phi, \cos\psi, \sin\psi)$ and map back with $\phi = \operatorname{atan2}(\sin\phi, \cos\phi)$. The model is in `instructor`-provided code below; train it and compare JS, basins, classifier accuracy and sampling time with your flow-matching model.

Two connections to earlier weeks (more in the lecture): the network's noise prediction is, up to a scale factor, the **score** $\nabla \log p$; and for a Boltzmann distribution the score is $-\nabla U / k_\mathrm{B}T$, the force divided by $k_\mathrm{B}T$. Diffusion sampling is Langevin dynamics with a learned force.
""")
code(r"""
class DDPM(nn.Module):
    # Denoising diffusion on y = (cos phi, sin phi, cos psi, sin psi). Same MLP size as VelocityNet.
    def __init__(self, T=200, hidden=128, layers=3):
        super().__init__()
        self.T = T
        s = torch.arange(T + 1, dtype=torch.float64) / T                  # cosine noise schedule
        f = torch.cos((s + 0.008) / 1.008 * math.pi / 2) ** 2
        abar = (f / f[0]).clamp(min=1e-5)
        betas = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
        self.register_buffer("betas", betas.float())
        self.register_buffer("alphas", (1 - betas).float())
        self.register_buffer("abar", torch.cumprod(1 - betas, 0).float())
        mods, d = [], 4 + 9
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden
        mods.append(nn.Linear(d, 4))
        self.net = nn.Sequential(*mods)

    def forward(self, y, s):
        return self.net(torch.cat([y, time_features(s.float() / self.T)], dim=1))

    def loss(self, x0):
        y0 = torch.cat([torch.cos(x0), torch.sin(x0)], dim=1)
        s = torch.randint(1, self.T + 1, (x0.shape[0], 1))
        ab = self.abar[s - 1]
        eps = torch.randn_like(y0)
        return ((self(ab.sqrt() * y0 + (1 - ab).sqrt() * eps, s) - eps) ** 2).mean()

    @torch.no_grad()
    def sample(self, n):
        y = torch.randn(n, 4)
        for s in range(self.T, 0, -1):
            eps = self(y, torch.full((n, 1), s))
            a, ab, b = self.alphas[s - 1], self.abar[s - 1], self.betas[s - 1]
            y = (y - b / (1 - ab).sqrt() * eps) / a.sqrt()
            if s > 1:
                y = y + b.sqrt() * torch.randn_like(y)
        return torch.atan2(y[:, 2:], y[:, :2])

# To train it with the same loop, temporarily point fm_loss at the DDPM loss:
# ddpm = DDPM()
# _fm_loss = fm_loss; fm_loss = lambda m, x1: m.loss(x1)
# history_ddpm = train_model(ddpm, X_train, n_steps=3000); fm_loss = _fm_loss
# gen_ddpm = ddpm.sample(50000).numpy().astype(np.float64)
""")
cells[-1] = ("code", cells[-1][1], cells[-1][2] + "\n" + r"""
ddpm = DDPM()
_fm_loss = fm_loss; fm_loss = lambda m, x1: m.loss(x1)
history_ddpm = train_model(ddpm, X_train, n_steps=3000, log_every=3000); fm_loss = _fm_loss
t0 = time.time(); gen_ddpm = ddpm.sample(50000).numpy().astype(np.float64); print(f"DDPM sampling {time.time() - t0:.1f} s")
_, m, s = wt.js_to_replicas(gen_ddpm, test, n_ref=50000)
acc, se = wt.classifier_two_sample_test(gen_ddpm, pooled_test)
print(f"DDPM: JS {m:.4f} ± {s:.4f} bits, classifier accuracy {acc:.3f} ± {se:.3f}")
print(wt.basin_table({"Flow matching": gen, "DDPM": gen_ddpm}, test).round(3))""".strip("\n"))

md(r"""
### 5b. Cartesian coordinates and physical validity

Generating (φ, ψ) can never produce an impossible molecule. Generating the 30 Cartesian coordinates of the 10 heavy atoms can: atoms can overlap, bonds can stretch, and the Cα can come out as **D-alanine**. Every generated structure must pass a validity gate (`wt.validity_report`): no clashes (non-bonded heavy atoms closer than 0.22 nm), bond lengths within 0.02 nm of MD, positive chirality volume at Cα.

The cell below trains a flow-matching model on aligned Cartesian coordinates (~1 min on 4 cores), computes φ/ψ of the generated structures and runs the validity gate. Questions: what fraction is valid? Is the JS of the *valid* structures better or worse than of all structures? Why do the coordinates have to be aligned first, and what would change if you instead fed in randomly rotated copies (Week 5)?
""")
code(r"""
import mdtraj as md
top = wt.heavy_atom_topology()
xyz_train = np.concatenate(wt.load_positions("train"))[::5]           # (75000, 10, 3) nm
traj = md.Trajectory(xyz_train, top); traj.superpose(traj, 0); traj.center_coordinates()
scale = traj.xyz.std()
Xc = torch.tensor(traj.xyz.reshape(-1, 30) / scale, dtype=torch.float32)

class CartesianFM(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(30 + 9, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 30))
    def forward(self, x, t):
        return self.net(torch.cat([x, time_features(t)], dim=1))

def cartesian_loss(m, x1):                       # Euclidean flow matching: Gaussian noise, straight lines
    x0 = torch.randn_like(x1); t = torch.rand(x1.shape[0], 1)
    return ((m(( 1 - t) * x0 + t * x1, t) - (x1 - x0)) ** 2).mean()

@torch.no_grad()
def cartesian_sample(m, n, k=100):
    x = torch.randn(n, 30)
    for i in range(k):
        x = x + m(x, torch.full((n, 1), i / k)) / k
    return (x.numpy() * scale).reshape(-1, 10, 3)

# cfm = CartesianFM()
# _fm_loss = fm_loss; fm_loss = cartesian_loss
# history_c = train_model(cfm, Xc, n_steps=10000, log_every=2000); fm_loss = _fm_loss
# gen_xyz = cartesian_sample(cfm, 20000)
# rep = wt.validity_report(gen_xyz); print(rep["fractions"])
# t = md.Trajectory(gen_xyz.astype(np.float32), top)
# gen_angles = np.stack([md.compute_phi(t)[1][:, 0], md.compute_psi(t)[1][:, 0]], axis=1).astype(np.float64)
# print(wt.js_to_replicas(gen_angles, test, n_ref=20000)[1:])
""")
cells[-1] = ("code", cells[-1][1], cells[-1][2].replace("\n# ", "\n").replace("# cfm = ", "cfm = "))
answer(r"""About 98–99% of structures pass the gate (failures are mostly stretched bonds, a few clashes, no D-alanines); JS of φ/ψ ≈ 0.02 bits. Alignment removes the overall rotation and translation, which carry no information about conformation; a plain MLP fed randomly rotated copies has to learn every orientation separately, and in our tests JS rose to ~0.18 bits and the valid fraction fell to ~55%. An equivariant network (Week 5) builds that symmetry in instead.""")

# =============================================================================== part 6 placeholder + deliverables
md(r"""
## Part 6 — aSAM/aSAMt and BioEmu2 vs. your campaign

*This part is being finalized: instructors are precomputing aSAM/aSAMt and BioEmu2 ensembles for every menu system. It will use the same TICA projection as Week 8, folded fraction, RMSF, JS divergence with replica error bars, the classifier test and the validity checks, together with a cost comparison (GPU-minutes vs. GPU-days) and a judgment question.*
""")

md(r"""
## Deliverables

1. Tasks 1a–3c completed, with all tests passing.
2. **Evaluation table** for your best model: JS (mean ± SEM), classifier accuracy (± SE) with the MD–MD baseline, basin populations with MD error bars, and (if you did 5b) the valid fraction.
3. Your **prediction** from Part 2 and a paragraph reconciling it with the result.
4. Answers to Q0, Q2 and Task 3c.
5. Leaderboard submission and experiment table (Part 4).
6. AI-use log (below).

Figures must follow the course conventions: no titles; sentence-case axis labels with units.

## AI-use log

| What I asked | What was wrong in the answer | What I changed |
|---|---|---|
| | | |
""")


# =============================================================================== write
def build(version):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for kind, stu, sol in cells:
        src = stu if version == "student" else sol
        if src is None:
            continue
        cell = nbf.v4.new_markdown_cell(src) if kind == "markdown" else nbf.v4.new_code_cell(src)
        nb.cells.append(cell)
    return nb


if __name__ == "__main__":
    out_s = WEEK / "W10_Lab_GenerativeEnsembles.ipynb"
    out_k = HERE / "W10_Lab_GenerativeEnsembles_SOLUTIONS.ipynb"
    nbf.write(build("student"), out_s)
    nbf.write(build("solution"), out_k)
    print("wrote", out_s, len(build("student").cells), "cells")
    print("wrote", out_k, len(build("solution").cells), "cells")
