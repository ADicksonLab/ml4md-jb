"""Week 5 reference implementations (instructor copy).

The lecture, lab, solutions and AI-audit notebooks copy these definitions inline so that
students read every line; this file is the single tested source they are copied from.

Conventions
-----------
- Coordinates `x`: torch tensor (B, N, 3), Angstrom. N = 15 C-alpha atoms for aq15.
- Residue types `z`: long tensor (B, N), 0 = ALA, 1 = GLN.
- Every model has the call signature model(x, z) -> (B,) prediction (standardized units).
"""
import math

import numpy as np
import torch
import torch.nn as nn

RES_INDEX = {"ALA": 0, "GLN": 1}


# ----------------------------------------------------------------------------- data
def load_aq15(path, target, split):
    """Return x (B,N,3) Angstrom, z (B,N), y (B,) for one split of data/aq15_w5.npz."""
    d = np.load(path)
    m = d["split"] == split
    x = torch.tensor(d["xyz_ca"][m], dtype=torch.float32)
    z = torch.tensor([RES_INDEX[r] for r in d["res_names"]]).expand(int(m.sum()), -1).clone()
    y = torch.tensor(d[target][m], dtype=torch.float32)
    return x, z, y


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


HEAVY_TYPES = []


# ----------------------------------------------------------------------------- models
def mlp(n_in, n_hidden, n_out, n_layers=2):
    layers, n = [], n_in
    for _ in range(n_layers):
        layers += [nn.Linear(n, n_hidden), nn.SiLU()]
        n = n_hidden
    layers.append(nn.Linear(n, n_out))
    return nn.Sequential(*layers)


class XYZMLP(nn.Module):
    """Raw Cartesian coordinates, flattened. Neither rotation- nor permutation-invariant."""

    def __init__(self, n_atoms=15, n_hidden=128):
        super().__init__()
        self.net = mlp(3 * n_atoms + 2 * n_atoms, n_hidden, 1)

    def forward(self, x, z):
        onehot = nn.functional.one_hot(z, 2).float()
        return self.net(torch.cat([x.flatten(1), onehot.flatten(1)], 1)).squeeze(-1)


class DistMLP(nn.Module):
    """Upper triangle of the distance matrix. Rotation/translation-invariant,
    not permutation-invariant (the order of the 105 distances is fixed by atom order)."""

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


# ----------------------------------------------------------------------------- symmetry tests
def random_rotation(generator=None):
    """Uniform random 3x3 rotation matrix (QR of a Gaussian matrix, det fixed to +1)."""
    q, r = torch.linalg.qr(torch.randn(3, 3, generator=generator))
    q = q * torch.sign(torch.diagonal(r))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


@torch.no_grad()
def test_rotation(model, x, z, tol=1e-3, n_trials=5):
    """Max |f(xR^T) - f(x)| over random rotations, in the model's output units."""
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        R = random_rotation()
        worst = max(worst, (model(x @ R.T, z) - y0).abs().max().item())
    return worst < tol, worst


@torch.no_grad()
def test_translation(model, x, z, tol=1e-3, n_trials=5):
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        t = 10.0 * torch.randn(1, 1, 3)
        worst = max(worst, (model(x + t, z) - y0).abs().max().item())
    return worst < tol, worst


@torch.no_grad()
def test_permutation(model, x, z, tol=1e-3, n_trials=5):
    """Relabel the atoms (coordinates and residue types together)."""
    model.eval()
    y0, worst = model(x, z), 0.0
    for _ in range(n_trials):
        p = torch.randperm(x.shape[1])
        worst = max(worst, (model(x[:, p], z[:, p]) - y0).abs().max().item())
    return worst < tol, worst


# ----------------------------------------------------------------------------- training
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
