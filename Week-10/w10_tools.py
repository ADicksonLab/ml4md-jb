"""
w10_tools.py -- data loading and ensemble-evaluation helpers for BMB 961 Week 10.

Everything a student needs to *evaluate* a generated ensemble lives here, so the
lab notebook can focus on building and judging the generative model:

  data        fetch_data(), load_dihedrals(), load_positions(), heavy_atom_topology()
  angles      wrap_angle()
  histograms  ramachandran_histogram(), js_divergence()
  metrics     js_to_replicas(), basin_populations(), basin_table(),
              classifier_two_sample_test()
  validity    validity_report()          (Cartesian structures: clashes, bonds, chirality)
  plotting    plot_ramachandran()        (course figure conventions: no titles,
                                          sentence-case labels with units)

Units: angles are in radians inside every function; plots show degrees.
Positions are in nm (the units of the FU Berlin data and of mdtraj).

Data: alanine dipeptide, 3 x 250 ns explicit-solvent MD, one frame per ps
(Computational Molecular Biology Group, FU Berlin; mdshare; CC BY 4.0).

Train/test split used throughout the week: for each of the three trajectories,
the FIRST 125 ns is training data and the LAST 125 ns is held-out test data.
The three held-out halves are three independent replicas, which is what gives
error bars on every metric.
"""
from __future__ import annotations

import itertools
import os
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
BASE_URL = "http://ftp.imp.fu-berlin.de/pub/cmb-data/"
FILES = {
    "dihedrals": "alanine-dipeptide-3x250ns-backbone-dihedrals.npz",
    "positions": "alanine-dipeptide-3x250ns-heavy-atom-positions.npz",
    "pdb": "alanine-dipeptide-nowater.pdb",
}
FRAME_PS = 1.0  # time between saved frames (ps)

# Heavy-atom order in the positions file (0-based):
# 0 ACE-CH3, 1 ACE-C, 2 ACE-O, 3 ALA-N, 4 ALA-CA, 5 ALA-CB, 6 ALA-C, 7 ALA-O, 8 NME-N, 9 NME-C
HEAVY_BONDS = [(0, 1), (1, 2), (1, 3), (3, 4), (4, 5), (4, 6), (6, 7), (6, 8), (8, 9)]
IDX_N, IDX_CA, IDX_CB, IDX_C = 3, 4, 5, 6

CLASH_NM = 0.22        # MD minimum for pairs >= 3 bonds apart is 0.252 nm
BOND_TOL_NM = 0.02     # allowed deviation from the MD mean bond length


# ----------------------------------------------------------------------------- data
def fetch_data(which=("dihedrals", "pdb"), data_dir=DATA_DIR):
    """Download the data files that are not already present. Returns their paths."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key in which:
        path = data_dir / FILES[key]
        if not path.exists():
            print(f"Downloading {FILES[key]} ...")
            urllib.request.urlretrieve(BASE_URL + FILES[key], path)
        paths[key] = path
    return paths


def _split(arrays, split):
    if split == "all":
        return arrays
    half = [a.shape[0] // 2 for a in arrays]
    if split == "train":
        return [a[:h] for a, h in zip(arrays, half)]
    if split == "test":
        return [a[h:] for a, h in zip(arrays, half)]
    raise ValueError("split must be 'train', 'test' or 'all'")


def load_dihedrals(split="train", data_dir=DATA_DIR):
    """List of three arrays, one per trajectory, shape (n_frames, 2): (phi, psi) in radians."""
    path = fetch_data(("dihedrals",), data_dir)["dihedrals"]
    with np.load(path) as f:
        arrays = [f[k].astype(np.float64) for k in sorted(f.files)]
    return _split(arrays, split)


def load_positions(split="train", data_dir=DATA_DIR):
    """List of three arrays, one per trajectory, shape (n_frames, 10, 3), in nm."""
    path = fetch_data(("positions", "pdb"), data_dir)["positions"]
    with np.load(path) as f:
        arrays = [f[k].reshape(-1, 10, 3) for k in sorted(f.files)]
    return _split(arrays, split)


def heavy_atom_topology(data_dir=DATA_DIR):
    """mdtraj Topology of the 10 heavy atoms, in the same order as the positions file."""
    import mdtraj as md
    path = fetch_data(("pdb",), data_dir)["pdb"]
    top = md.load(str(path)).topology
    return top.subset(top.select("element != H"))


# ----------------------------------------------------------------------------- angles
def wrap_angle(a):
    """Map any angle (radians) into [-pi, pi). Works for numpy arrays and torch tensors."""
    return (a + np.pi) % (2 * np.pi) - np.pi


# ----------------------------------------------------------------------------- histograms
def ramachandran_histogram(angles, bins=36):
    """Normalized 2-D histogram of (phi, psi) on the periodic square [-pi, pi)^2.

    Returns p with shape (bins, bins) and p.sum() == 1. Angles are wrapped first, so a
    value of +pi and one of -pi land in the same bin, as they should.
    """
    angles = wrap_angle(np.asarray(angles, dtype=np.float64))
    h, _, _ = np.histogram2d(angles[:, 0], angles[:, 1], bins=bins,
                             range=[[-np.pi, np.pi], [-np.pi, np.pi]])
    return h / h.sum()


def js_divergence(p, q):
    """Jensen-Shannon divergence between two histograms, in bits (0 = identical, 1 = no overlap).

    JS(p, q) = 1/2 KL(p || m) + 1/2 KL(q || m),  m = (p + q) / 2,
    KL(p || m) = sum_i p_i log2(p_i / m_i)   (terms with p_i = 0 contribute 0).
    Unlike KL, JS is finite when one histogram has empty bins the other does not.
    """
    p = np.asarray(p, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        nz = a > 0
        return np.sum(a[nz] * np.log2(a[nz] / b[nz]))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# ----------------------------------------------------------------------------- metrics
def mean_sem(values):
    """Mean and standard error of the mean over replicas (n - 1 in the standard deviation)."""
    values = np.asarray(values, dtype=np.float64)
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


def js_to_replicas(samples, replicas, bins=36, n_ref=None, seed=0):
    """JS divergence (bits) between generated (phi, psi) samples and each MD replica.

    Returns (per_replica_values, mean, sem). If n_ref is given, each replica is
    subsampled to n_ref frames so the comparison uses the same sample size as `samples`
    (finite samples alone make JS > 0; compare like with like).
    """
    rng = np.random.default_rng(seed)
    p = ramachandran_histogram(samples, bins)
    vals = []
    for r in replicas:
        if n_ref is not None and n_ref < len(r):
            r = r[rng.choice(len(r), n_ref, replace=False)]
        vals.append(js_divergence(p, ramachandran_histogram(r, bins)))
    m, s = mean_sem(vals)
    return np.array(vals), m, s


BASINS = ("beta/PPII", "alpha_R", "alpha_L")


def basin_populations(angles):
    """Fraction of frames in each basin (definitions in degrees).

    alpha_L : phi >= 0                       (includes the small C7ax region)
    alpha_R : phi < 0 and -120 <= psi < 80
    beta/PPII: phi < 0, everything else      (C5, PPII, C7eq)
    The psi boundaries sit at the density minima of the 750 ns MD data.
    """
    a = np.degrees(wrap_angle(np.asarray(angles)))
    phi, psi = a[:, 0], a[:, 1]
    aL = phi >= 0
    aR = (~aL) & (psi >= -120) & (psi < 80)
    beta = (~aL) & (~aR)
    return {"beta/PPII": beta.mean(), "alpha_R": aR.mean(), "alpha_L": aL.mean()}


def basin_table(models, replicas):
    """pandas DataFrame of basin populations: MD as mean +/- SEM over replicas, models as values.

    models: dict name -> (n, 2) array of generated angles.
    """
    import pandas as pd
    md_pops = [basin_populations(r) for r in replicas]
    rows = []
    for b in BASINS:
        m, s = mean_sem([p[b] for p in md_pops])
        row = {"Basin": b, "MD mean": m, "MD SEM": s}
        for name, x in models.items():
            row[name] = basin_populations(x)[b]
        rows.append(row)
    return pd.DataFrame(rows).set_index("Basin")


def angle_features(angles):
    """(cos phi, sin phi, cos psi, sin psi): a periodic-safe representation of (phi, psi)."""
    angles = np.asarray(angles)
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=1)


def classifier_two_sample_test(a, b, n=20000, features=angle_features, seed=0):
    """Classifier two-sample test ("Turing test") between two ensembles.

    Draws n samples from each ensemble, trains a gradient-boosted classifier to tell
    them apart on half the data and measures its accuracy on the other half.
    Accuracy ~0.5: the classifier cannot distinguish the ensembles.
    Accuracy ~1.0: they are easy to tell apart.

    Returns (accuracy, standard_error), where SE = sqrt(acc (1 - acc) / n_test).
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    rng = np.random.default_rng(seed)
    a = np.asarray(a)[rng.choice(len(a), min(n, len(a)), replace=False)]
    b = np.asarray(b)[rng.choice(len(b), min(n, len(b)), replace=False)]
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    X = np.concatenate([features(a), features(b)])
    y = np.concatenate([np.zeros(n), np.ones(n)])
    order = rng.permutation(2 * n)
    X, y = X[order], y[order]
    half = n  # first half trains, second half tests
    clf = HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    clf.fit(X[:half], y[:half])
    acc = (clf.predict(X[half:]) == y[half:]).mean()
    se = np.sqrt(acc * (1 - acc) / (2 * n - half))
    return acc, se


# ----------------------------------------------------------------------------- validity
def _bond_graph_separation():
    n = 10
    d = np.full((n, n), np.inf)
    np.fill_diagonal(d, 0)
    for i, j in HEAVY_BONDS:
        d[i, j] = d[j, i] = 1
    for k in range(n):  # Floyd-Warshall on 10 atoms
        d = np.minimum(d, d[:, [k]] + d[[k], :])
    return d


_MD_BOND_MEAN_NM = None


def _md_bond_means():
    global _MD_BOND_MEAN_NM
    if _MD_BOND_MEAN_NM is None:
        ref = load_positions("train")[0][::50]
        _MD_BOND_MEAN_NM = np.array([np.linalg.norm(ref[:, i] - ref[:, j], axis=1).mean()
                                     for i, j in HEAVY_BONDS])
    return _MD_BOND_MEAN_NM


def chirality_volume(xyz):
    """Signed volume at CA, ((N - CA) x (C - CA)) . (CB - CA), in nm^3. Positive = L-alanine."""
    xyz = np.asarray(xyz).reshape(-1, 10, 3)
    ca = xyz[:, IDX_CA]
    return np.einsum("ij,ij->i", np.cross(xyz[:, IDX_N] - ca, xyz[:, IDX_C] - ca), xyz[:, IDX_CB] - ca)


def validity_report(xyz):
    """Physical-validity checks for heavy-atom structures, shape (n, 10, 3) in nm.

    Returns a dict of per-structure boolean arrays and their fractions:
      clash     : any pair >= 3 bonds apart closer than CLASH_NM
      bad_bond  : any bonded length off the MD mean by more than BOND_TOL_NM
      d_amino   : negative chirality volume at CA (a D-alanine)
      valid     : none of the above
    """
    xyz = np.asarray(xyz).reshape(-1, 10, 3)
    sep = _bond_graph_separation()
    far = [(i, j) for i, j in itertools.combinations(range(10), 2) if sep[i, j] >= 3]
    dist = np.stack([np.linalg.norm(xyz[:, i] - xyz[:, j], axis=1) for i, j in far], axis=1)
    clash = (dist < CLASH_NM).any(axis=1)
    blen = np.stack([np.linalg.norm(xyz[:, i] - xyz[:, j], axis=1) for i, j in HEAVY_BONDS], axis=1)
    bad_bond = (np.abs(blen - _md_bond_means()) > BOND_TOL_NM).any(axis=1)
    d_amino = chirality_volume(xyz) < 0
    valid = ~(clash | bad_bond | d_amino)
    out = {"clash": clash, "bad_bond": bad_bond, "d_amino": d_amino, "valid": valid}
    out["fractions"] = {k: float(v.mean()) for k, v in out.items()}
    return out


# ----------------------------------------------------------------------------- plotting
def plot_ramachandran(ax, angles, bins=72, vmax_kT=8.0, colorbar=True):
    """Ramachandran free-energy surface, F = -ln p (in k_BT), with axes in degrees.

    Empty bins are left blank. Follows the course figure conventions (no title).
    """
    import matplotlib.pyplot as plt
    p = ramachandran_histogram(angles, bins)
    with np.errstate(divide="ignore"):
        F = -np.log(p)
    F -= np.nanmin(F[np.isfinite(F)])
    F[~np.isfinite(F)] = np.nan
    edges = np.linspace(-180, 180, bins + 1)
    im = ax.pcolormesh(edges, edges, F.T, vmin=0, vmax=vmax_kT, cmap="viridis", shading="flat")
    ax.set_xlabel("φ (degrees)")
    ax.set_ylabel("ψ (degrees)")
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_yticks([-180, -90, 0, 90, 180])
    ax.set_aspect("equal")
    if colorbar:
        plt.colorbar(im, ax=ax, label="Free energy (k$_\\mathrm{B}$T)")
    return im
