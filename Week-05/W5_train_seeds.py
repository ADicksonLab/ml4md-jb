"""Week 5 lab: train the aq15 property models over several random seeds (batch job).

The lab notebook trains each model ONCE (one seed) so that it fits in class. A single number
has no error bar, so this script repeats the same training for several seeds and writes one CSV
row per (model, target, seed). The notebook then turns the CSV into a "mean +/- standard
deviation over seeds" results table.

Run it on an ICER GPU with W5_train_seeds.sbatch, or directly:

    python W5_train_seeds.py                          # all models, targets rgyr sasa pb, seeds 0-4
    python W5_train_seeds.py --seeds 0 1 2 --models distmlp gnn_full --targets rgyr
    python W5_train_seeds.py --leaderboard my_team.csv  # also train the heavy-atom GNN on PB
                                                        # and write leaderboard predictions

Everything in this file is copied from the lab notebook (same models, same training function),
so the numbers are comparable with your in-class single-seed runs.

Units: coordinates in Angstrom; Rg in nm; SASA in nm^2; PB and GB in kcal/mol.
RMSE values in the CSV are in the units of the target.
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "aq15_w5.npz")
LB_INPUTS = os.path.join(HERE, "data", "aq15_leaderboard_inputs.npz")
UNITS = {"rgyr": "nm", "sasa": "nm^2", "pb": "kcal/mol"}
RES_INDEX = {"ALA": 0, "GLN": 1}


# ----------------------------------------------------------------------------- data
def load_aq15(path, target, split):
    """C-alpha data: x (B,15,3) Angstrom, z (B,15) residue type, y (B,)."""
    d = np.load(path)
    m = d["split"] == split
    x = torch.tensor(d["xyz_ca"][m], dtype=torch.float32)
    z = torch.tensor([RES_INDEX[r] for r in d["res_names"]]).expand(int(m.sum()), -1).clone()
    y = torch.tensor(d[target][m], dtype=torch.float32)
    return x, z, y


def heavy_types(d):
    """Atom type of every heavy atom = (residue name, atom name), e.g. 'GLN:OE1'."""
    resn = d["res_names"][d["heavy_resid"]]
    keys = [f"{r}:{a}" for r, a in zip(resn, d["heavy_name"])]
    types = sorted(set(keys))
    return types, torch.tensor([types.index(k) for k in keys])


def load_aq15_heavy(path, target, split):
    """Heavy-atom data: x (B,91,3) Angstrom, z (B,91) atom type, y (B,)."""
    d = np.load(path)
    m = d["split"] == split
    _, zi = heavy_types(d)
    x = torch.tensor(d["xyz_heavy"][m], dtype=torch.float32)
    z = zi.expand(int(m.sum()), -1).clone()
    y = torch.tensor(d[target][m], dtype=torch.float32)
    return x, z, y


# ----------------------------------------------------------------------------- models
def mlp(n_in, n_hidden, n_out, n_layers=2):
    layers, n = [], n_in
    for _ in range(n_layers):
        layers += [nn.Linear(n, n_hidden), nn.SiLU()]
        n = n_hidden
    layers.append(nn.Linear(n, n_out))
    return nn.Sequential(*layers)


class XYZMLP(nn.Module):
    def __init__(self, n_atoms=15, n_hidden=128):
        super().__init__()
        self.net = mlp(3 * n_atoms + 2 * n_atoms, n_hidden, 1)

    def forward(self, x, z):
        onehot = nn.functional.one_hot(z, 2).float()
        return self.net(torch.cat([x.flatten(1), onehot.flatten(1)], 1)).squeeze(-1)


class DistMLP(nn.Module):
    def __init__(self, n_atoms=15, n_hidden=128):
        super().__init__()
        self.register_buffer("iu", torch.triu_indices(n_atoms, n_atoms, offset=1))
        self.net = mlp(self.iu.shape[1] + 2 * n_atoms, n_hidden, 1)

    def forward(self, x, z):
        d = torch.cdist(x, x)[:, self.iu[0], self.iu[1]]
        onehot = nn.functional.one_hot(z, 2).float()
        return self.net(torch.cat([d, onehot.flatten(1)], 1)).squeeze(-1)


def build_edges(x, cutoff):
    B, N, _ = x.shape
    d = torch.cdist(x, x)
    mask = (d < cutoff) & ~torch.eye(N, dtype=torch.bool, device=x.device)
    b, i, j = mask.nonzero(as_tuple=True)
    return b * N + j, b * N + i, d[b, i, j]


def rbf(d, cutoff, n_rbf=16):
    mu = torch.linspace(0.0, cutoff, n_rbf, device=d.device)
    gamma = (n_rbf / cutoff) ** 2
    fcut = 0.5 * (torch.cos(math.pi * d / cutoff) + 1.0)
    return torch.exp(-gamma * (d[:, None] - mu) ** 2) * fcut[:, None]


class GNN(nn.Module):
    def __init__(self, n_hidden=64, n_layers=3, cutoff=10.0, n_rbf=16, n_types=2, avg_neighbors=1.0):
        super().__init__()
        self.cutoff, self.n_rbf = cutoff, n_rbf
        self.avg_neighbors = avg_neighbors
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
            agg = torch.zeros_like(h).index_add_(0, dst, m) / self.avg_neighbors
            h = h + upd(torch.cat([h, agg], 1))
        return self.out(h.reshape(B, N, -1).sum(1)).squeeze(-1)


# ----------------------------------------------------------------------------- training
def train(model, data_tr, data_va, epochs=30, lr=2e-3, batch=64, seed=0):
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
    return hist, (mu, sd)


@torch.no_grad()
def predict(model, x, z, mu, sd, batch=512):
    model.eval()
    return torch.cat([model(x[k:k + batch], z[k:k + batch])
                      for k in range(0, len(x), batch)]) * sd + mu


def rmse(model, data, mu, sd):
    x, z, y = data
    return torch.sqrt(((predict(model, x, z, mu, sd) - y) ** 2).mean()).item()


# ----------------------------------------------------------------------------- model menu
# name: (constructor, atoms, epochs, allowed targets)
MODELS = {
    "xyzmlp":    (lambda nt: XYZMLP(), "ca", 30, ("rgyr", "sasa", "pb")),
    "distmlp":   (lambda nt: DistMLP(), "ca", 30, ("rgyr", "sasa", "pb")),
    "gnn_c10":   (lambda nt: GNN(cutoff=10.0, avg_neighbors=1.0), "ca", 30, ("rgyr", "sasa", "pb")),
    "gnn_full":  (lambda nt: GNN(cutoff=40.0, avg_neighbors=14.0), "ca", 30, ("rgyr", "sasa", "pb")),
    "gnn_heavy": (lambda nt: GNN(cutoff=8.0, avg_neighbors=25.0, n_types=nt), "heavy", 80, ("pb",)),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--targets", nargs="+", default=["rgyr", "sasa", "pb"], choices=list(UNITS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=None, help="override the per-model epoch count")
    ap.add_argument("--out", default="W5_seed_results.csv")
    ap.add_argument("--leaderboard", default=None,
                    help="also train gnn_heavy on PB (first seed) and write id,pb_pred to this CSV")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    d = np.load(DATA)
    n_heavy_types = len(heavy_types(d)[0])
    rows = []
    # Physics baseline: GB vs PB on the validation set (no training, no seed).
    va = d["split"] == "val"
    rows.append(dict(model="gb_baseline", target="pb", seed="", epochs=0, n_params=0,
                     train_rmse=float(np.sqrt(np.mean((d["gb"][d["split"] == "train"]
                                                       - d["pb"][d["split"] == "train"]) ** 2))),
                     val_rmse=float(np.sqrt(np.mean((d["gb"][va] - d["pb"][va]) ** 2))),
                     unit="kcal/mol", device="", wall_s=0.0))

    fields = list(rows[0])
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerow(rows[0])
        for name in args.models:
            make, atoms, epochs, allowed = MODELS[name]
            epochs = args.epochs or epochs
            loader = load_aq15 if atoms == "ca" else load_aq15_heavy
            for target in [t for t in args.targets if t in allowed]:
                tr = [t.to(device) for t in loader(DATA, target, "train")]
                vl = [t.to(device) for t in loader(DATA, target, "val")]
                for seed in args.seeds:
                    torch.manual_seed(seed)          # seed also fixes the initial weights
                    model = make(n_heavy_types).to(device)
                    t0 = time.time()
                    hist, _ = train(model, tr, vl, epochs=epochs, seed=seed)
                    row = dict(model=name, target=target, seed=seed, epochs=epochs,
                               n_params=sum(p.numel() for p in model.parameters()),
                               train_rmse=hist[-1][0], val_rmse=hist[-1][1], unit=UNITS[target],
                               device=device, wall_s=round(time.time() - t0, 1))
                    w.writerow(row)
                    fh.flush()                       # a killed job keeps the finished rows
                    rows.append(row)
                    print(f"{name:10s} {target:5s} seed {seed}: val RMSE {row['val_rmse']:.4f} "
                          f"{UNITS[target]}  ({row['wall_s']:.0f} s)", flush=True)

    print("\nValidation RMSE, mean +/- SD over seeds")
    for name in ["gb_baseline"] + args.models:
        for target in args.targets:
            v = [r["val_rmse"] for r in rows if r["model"] == name and r["target"] == target]
            if v:
                print(f"{name:10s} {target:5s} {np.mean(v):9.4f} +/- {np.std(v, ddof=1) if len(v) > 1 else 0:.4f}"
                      f" {UNITS[target]}  (n = {len(v)})")

    if args.leaderboard:
        seed = args.seeds[0]
        tr = [t.to(device) for t in load_aq15_heavy(DATA, "pb", "train")]
        vl = [t.to(device) for t in load_aq15_heavy(DATA, "pb", "val")]
        torch.manual_seed(seed)
        model = GNN(cutoff=8.0, avg_neighbors=25.0, n_types=n_heavy_types).to(device)
        hist, (mu, sd) = train(model, tr, vl, epochs=args.epochs or 80, seed=seed)
        print(f"leaderboard model: val RMSE {hist[-1][1]:.2f} kcal/mol")
        lb = np.load(LB_INPUTS)
        x_lb = torch.tensor(lb["xyz_heavy"], dtype=torch.float32, device=device)
        z_lb = tr[1][:1].expand(len(x_lb), -1)            # same atom types for every structure
        pb_pred = predict(model, x_lb, z_lb, mu, sd).cpu().numpy()
        with open(args.leaderboard, "w", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(["id", "pb_pred"])
            for i, p in zip(lb["id"], pb_pred):
                w.writerow([i, f"{p:.3f}"])
        print(f"wrote {len(pb_pred)} predictions to {args.leaderboard}")


if __name__ == "__main__":
    main()
