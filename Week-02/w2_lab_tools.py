"""Helper code for the Week 2 lab (BMB 961). You may read and use everything here.

Contents
    load_alad()                      alanine dipeptide parameters and OpenMM reference data
    check_against_openmm(fn)         term-by-term pass/fail table against OpenMM
    finite_difference_forces(f, x)   -dU/dx by central differences, to check your forces
    dihedral_angle_and_gradient()    dihedral angle and its derivative (given result, verified)
    cmap_energy_forces()             CHARMM CMAP correction (given result, verified)
    lj_trap_forces(), kinetic()      the trapped Lennard-Jones system used in Part 3

Units: parameters follow the CHARMM .prm files (kcal/mol, Angstrom, degrees);
OpenMM reference values are kJ/mol and kJ/mol/nm. See ala2_params.json["_units"].
"""
import json
import pathlib
import numpy as np
from scipy.interpolate import CubicSpline

DATA = pathlib.Path(__file__).resolve().parent / "data"
TERMS = ["bond", "urey_bradley", "angle", "dihedral", "improper", "cmap",
         "lj", "lj_14", "coulomb", "coulomb_14"]

# Tolerances used for grading (OpenMM units)
E_ABS_TOL = 1e-4      # kJ/mol
E_REL_TOL = 1e-7      # relative, for the large Coulomb energies
F_ABS_TOL = 1e-3      # kJ/mol/nm, largest single force component difference


def load_alad():
    """Return (params, ref). params: dict from ala2_params.json. ref: dict of numpy arrays."""
    params = json.load(open(DATA / "ala2_params.json"))
    ref = dict(np.load(DATA / "ala2_reference.npz"))
    ref["conformations"] = [str(c) for c in ref["conformations"]]
    return params, ref


def check_against_openmm(my_terms, conformations=None, verbose=True):
    """Compare your energies and forces with OpenMM, term by term.

    my_terms(x) must take coordinates x (shape (22, 3), Angstrom) and return a dict
    {term: (energy in kJ/mol, forces in kJ/mol/nm with shape (22, 3))} for any subset of TERMS.
    Returns a dict {term: True/False} (True = passes on every conformation checked).
    """
    params, ref = load_alad()
    names = ref["conformations"] if conformations is None else conformations
    worst_e, worst_f, present = {}, {}, set()
    for c in names:
        k = ref["conformations"].index(c)
        mine = my_terms(ref["coords_angstrom"][k])
        for t, (E, F) in mine.items():
            if t not in TERMS:
                raise KeyError(f"unknown term '{t}'; use one of {TERMS}")
            present.add(t)
            dE = abs(E - ref[f"energy_{t}"][k])
            tolE = max(E_ABS_TOL, E_REL_TOL * abs(ref[f"energy_{t}"][k]))
            worst_e[t] = max(worst_e.get(t, 0.0), dE / tolE)
            dF = np.max(np.abs(np.asarray(F) - ref[f"force_{t}"][k]))
            worst_f[t] = max(worst_f.get(t, 0.0), dF / F_ABS_TOL)
    result = {}
    if verbose:
        print(f"{'term':14s}{'energy':>10s}{'forces':>10s}   (checked on {len(names)} conformations)")
    for t in TERMS:
        if t not in present:
            if verbose:
                print(f"{t:14s}{'-':>10s}{'-':>10s}")
            continue
        okE, okF = worst_e[t] <= 1, worst_f[t] <= 1
        result[t] = bool(okE and okF)
        if verbose:
            print(f"{t:14s}{'pass' if okE else 'FAIL':>10s}{'pass' if okF else 'FAIL':>10s}")
    return result


def finite_difference_forces(energy, x, h=1e-5):
    """Forces -dU/dx by central differences. energy(x) -> float; x shape (n, 3). Same units as energy/x."""
    F = np.zeros_like(x, dtype=float)
    for a in range(x.shape[0]):
        for d in range(3):
            xp = x.copy(); xp[a, d] += h
            xm = x.copy(); xm[a, d] -= h
            F[a, d] = -(energy(xp) - energy(xm)) / (2 * h)
    return F


def dihedral_angle_and_gradient(x, i, j, k, l):
    """Dihedral angle (radians, -pi..pi, IUPAC sign convention) of atoms i-j-k-l, and its gradient.

    Returns (phi, (g_i, g_j, g_k, g_l)) where g_a = d(phi)/d(r_a), each shape (3,), units rad/Angstrom.
    Formula: Blondel & Karplus, J. Comput. Chem. 17, 1132 (1996). Chain rule for any dihedral energy:
        F_a = -dU/dphi * g_a
    """
    Fv = x[i] - x[j]; G = x[j] - x[k]; H = x[l] - x[k]
    A = np.cross(Fv, G); B = np.cross(H, G)
    A2, B2, Gn = A @ A, B @ B, np.linalg.norm(G)
    phi = np.arctan2((np.cross(B, A) @ G) / Gn, A @ B)
    g_i = -Gn / A2 * A
    g_l = Gn / B2 * B
    g_j = Gn / A2 * A + (Fv @ G) / (A2 * Gn) * A - (H @ G) / (B2 * Gn) * B
    g_k = -Gn / B2 * B - (Fv @ G) / (A2 * Gn) * A + (H @ G) / (B2 * Gn) * B
    return phi, (g_i, g_j, g_k, g_l)


class _CMAP:
    """Bicubic interpolation of the periodic CMAP grid (rows phi, columns psi, from -180 deg)."""
    def __init__(self, grid):
        g = np.asarray(grid, dtype=float); n = g.shape[0]
        self.n, self.h, self.start = n, 2 * np.pi / n, -np.pi
        ang = self.start + self.h * np.arange(n + 1)
        wrap = lambda v, ax: np.concatenate([v, np.take(v, [0], axis=ax)], axis=ax)
        self.f = g
        self.fx = CubicSpline(ang, wrap(g, 0), axis=0, bc_type="periodic")(ang[:-1], 1)
        self.fy = CubicSpline(ang, wrap(g, 1), axis=1, bc_type="periodic")(ang[:-1], 1)
        self.fxy = CubicSpline(ang, wrap(self.fx, 1), axis=1, bc_type="periodic")(ang[:-1], 1)

    def __call__(self, phi, psi):
        n, h = self.n, self.h
        u = ((phi - self.start) % (2 * np.pi)) / h; v = ((psi - self.start) % (2 * np.pi)) / h
        a, b = int(u) % n, int(v) % n; t, s = u - int(u), v - int(v)
        a1, b1 = (a + 1) % n, (b + 1) % n
        H = lambda t: np.array([1 - 3*t**2 + 2*t**3, t - 2*t**2 + t**3, 3*t**2 - 2*t**3, -t**2 + t**3])
        dH = lambda t: np.array([-6*t + 6*t**2, 1 - 4*t + 3*t**2, 6*t - 6*t**2, -2*t + 3*t**2])
        f, fx, fy, fxy = self.f, self.fx, self.fy, self.fxy
        m = np.array([[f[a, b], fy[a, b] * h, f[a, b1], fy[a, b1] * h],
                      [fx[a, b] * h, fxy[a, b] * h * h, fx[a, b1] * h, fxy[a, b1] * h * h],
                      [f[a1, b], fy[a1, b] * h, f[a1, b1], fy[a1, b1] * h],
                      [fx[a1, b] * h, fxy[a1, b] * h * h, fx[a1, b1] * h, fxy[a1, b1] * h * h]])
        return H(t) @ m @ H(s), dH(t) @ m @ H(s) / h, H(t) @ m @ dH(s) / h

_cmap_cache = {}

def cmap_energy_forces(x, params):
    """CMAP energy (kcal/mol) and forces (kcal/mol/Angstrom) for coordinates x (Angstrom).

    Given result: the energy is a bicubic interpolation of params["cmap_grid"] at the backbone
    (phi, psi); forces follow from the chain rule F_a = -(dU/dphi) dphi/dr_a - (dU/dpsi) dpsi/dr_a.
    """
    key = id(params)
    if key not in _cmap_cache:
        _cmap_cache[key] = _CMAP(params["cmap_grid"])
    cmap = _cmap_cache[key]
    (p1, p2, p3, p4), (s1, s2, s3, s4) = params["cmap_torsions"]
    phi, gphi = dihedral_angle_and_gradient(x, p1, p2, p3, p4)
    psi, gpsi = dihedral_angle_and_gradient(x, s1, s2, s3, s4)
    E, dE_dphi, dE_dpsi = cmap(phi, psi)
    F = np.zeros_like(x, dtype=float)
    for a, g in zip((p1, p2, p3, p4), gphi):
        F[a] -= dE_dphi * g
    for a, g in zip((s1, s2, s3, s4), gpsi):
        F[a] -= dE_dpsi * g
    return E, F


# ----------------------------------------------------------------- Part 3: trapped LJ droplet
# Reduced LJ units: sigma = epsilon = m = k_B = 1. Same system as data/thermostat_samples.npz.
N_ATOMS, KT_TARGET, DT_LJ = 20, 0.6, 0.005
N_DF = 3 * N_ATOMS
R_TRAP, K_TRAP = 2.2, 50.0


def lj_trap_forces(x):
    """Potential energy U and forces F (shape (20, 3)) of 20 LJ atoms in a soft spherical trap."""
    d = x[:, None, :] - x[None, :, :]
    r2 = np.sum(d**2, axis=-1)
    np.fill_diagonal(r2, np.inf)
    inv6 = r2**-3
    U = 0.5 * np.sum(4 * (inv6**2 - inv6))
    fmag = 24 * (2 * inv6**2 - inv6) / r2
    F = np.sum(fmag[:, :, None] * d, axis=1)
    r = np.linalg.norm(x, axis=1)
    out = np.maximum(r - R_TRAP, 0.0)
    U += 0.5 * K_TRAP * np.sum(out**2)
    F -= (K_TRAP * out / np.where(r > 0, r, 1.0))[:, None] * x
    return U, F


def kinetic(v, m=1.0):
    """Kinetic energy 0.5 * sum m v^2."""
    return 0.5 * m * np.sum(v**2)


def lj_trap_start(seed=0):
    """A starting configuration for the trapped droplet (no close contacts)."""
    rng = np.random.default_rng(seed)
    x = []
    while len(x) < N_ATOMS:
        p = rng.uniform(-1.8, 1.8, 3)
        if np.linalg.norm(p) < 1.8 and all(np.linalg.norm(p - q) > 1.0 for q in x):
            x.append(p)
    return np.array(x)
