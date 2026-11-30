"""Independent numpy implementation of CHARMM36m terms for the Week 2 reference check.
Units inside: kcal/mol, Angstrom, radians. Forces = -dU/dx in kcal/mol/A."""
import json, numpy as np
from scipy.interpolate import CubicSpline
COULOMB = 138.93545764438198 / 4.184 * 10     # kcal/mol A e^-2 (OpenMM's ONE_4PI_EPS0)

def bond_like(x, terms):
    E = 0.0; F = np.zeros_like(x)
    for i, j, K, r0 in terms:
        d = x[i] - x[j]; r = np.linalg.norm(d)
        E += K * (r - r0) ** 2
        dEdr = 2 * K * (r - r0)
        F[i] -= dEdr * d / r; F[j] += dEdr * d / r
    return E, F

def angle(x, terms):
    E = 0.0; F = np.zeros_like(x)
    for i, j, k, K, th0 in terms:
        a = x[i] - x[j]; b = x[k] - x[j]
        ra, rb = np.linalg.norm(a), np.linalg.norm(b)
        c = np.clip(a @ b / (ra * rb), -1, 1); th = np.arccos(c)
        dth = th - np.radians(th0)
        E += K * dth ** 2
        dEdth = 2 * K * dth
        s = np.sqrt(1 - c * c)
        dth_da = -(b / (ra * rb) - c * a / ra**2) / s
        dth_db = -(a / (ra * rb) - c * b / rb**2) / s
        F[i] -= dEdth * dth_da; F[k] -= dEdth * dth_db; F[j] += dEdth * (dth_da + dth_db)
    return E, F

def dihedral_and_grad(x, i, j, k, l):
    """IUPAC dihedral (radians) and its gradient w.r.t. the four atoms (Blondel & Karplus 1996)."""
    F_ = x[i] - x[j]; G = x[j] - x[k]; H = x[l] - x[k]
    A = np.cross(F_, G); B = np.cross(H, G)
    A2, B2, Gn = A @ A, B @ B, np.linalg.norm(G)
    phi = np.arctan2((np.cross(B, A) @ G) / Gn, A @ B)
    gi = -Gn / A2 * A
    gl = Gn / B2 * B
    gj = Gn / A2 * A + (F_ @ G) / (A2 * Gn) * A - (H @ G) / (B2 * Gn) * B
    gk = -Gn / B2 * B - (F_ @ G) / (A2 * Gn) * A + (H @ G) / (B2 * Gn) * B
    return phi, (gi, gj, gk, gl)

def dihedral(x, terms):
    E = 0.0; F = np.zeros_like(x)
    for i, j, k, l, K, n, delta in terms:
        phi, g = dihedral_and_grad(x, i, j, k, l)
        E += K * (1 + np.cos(n * phi - np.radians(delta)))
        dEdphi = -K * n * np.sin(n * phi - np.radians(delta))
        for a, ga in zip((i, j, k, l), g):
            F[a] -= dEdphi * ga
    return E, F

def improper(x, terms):
    E = 0.0; F = np.zeros_like(x)
    for i, j, k, l, K, psi0 in terms:
        psi, g = dihedral_and_grad(x, i, j, k, l)
        d = (psi - np.radians(psi0) + np.pi) % (2 * np.pi) - np.pi   # wrap to [-pi, pi)
        E += K * d ** 2
        for a, ga in zip((i, j, k, l), g):
            F[a] -= 2 * K * d * ga
    return E, F

class CMAP:
    """Bicubic interpolation of a periodic grid. grid[a, b] = E at (phi_a, psi_b),
    phi_a = start + a*h."""
    def __init__(self, grid, start_deg):
        g = np.asarray(grid); n = g.shape[0]; self.n = n
        self.h = 2 * np.pi / n; self.start = np.radians(start_deg)
        ang = self.start + self.h * np.arange(n + 1)
        per = lambda v, ax: np.concatenate([v, np.take(v, [0], axis=ax)], axis=ax)
        self.f = g
        self.fx = CubicSpline(ang, per(g, 0), axis=0, bc_type="periodic")(ang[:-1], 1)
        self.fy = CubicSpline(ang, per(g, 1), axis=1, bc_type="periodic")(ang[:-1], 1)
        self.fxy = CubicSpline(ang, per(self.fx, 1), axis=1, bc_type="periodic")(ang[:-1], 1)
    def __call__(self, phi, psi):
        n, h = self.n, self.h
        u_ = ((phi - self.start) % (2 * np.pi)) / h; v_ = ((psi - self.start) % (2 * np.pi)) / h
        a, b = int(u_) % n, int(v_) % n; t, s = u_ - int(u_), v_ - int(v_)
        a1, b1 = (a + 1) % n, (b + 1) % n
        # Hermite basis and derivatives
        H = lambda t: np.array([1 - 3*t**2 + 2*t**3, t - 2*t**2 + t**3, 3*t**2 - 2*t**3, -t**2 + t**3])
        dH = lambda t: np.array([-6*t + 6*t**2, 1 - 4*t + 3*t**2, 6*t - 6*t**2, -2*t + 3*t**2])
        # corner data matrix in Hermite order [f(0), f'(0)h, f(1), f'(1)h] in each direction
        def M(f, fx, fy, fxy):
            return np.array([[f[a, b],      fy[a, b] * h,      f[a, b1],      fy[a, b1] * h],
                             [fx[a, b] * h, fxy[a, b] * h*h,   fx[a, b1] * h, fxy[a, b1] * h*h],
                             [f[a1, b],     fy[a1, b] * h,     f[a1, b1],     fy[a1, b1] * h],
                             [fx[a1, b] * h, fxy[a1, b] * h*h, fx[a1, b1] * h, fxy[a1, b1] * h*h]])
        m = M(self.f, self.fx, self.fy, self.fxy)
        E = H(t) @ m @ H(s)
        dE_dphi = dH(t) @ m @ H(s) / h
        dE_dpsi = H(t) @ m @ dH(s) / h
        return E, dE_dphi, dE_dpsi

def cmap_term(x, cmap, torsions):
    (pi_, pj, pk, pl), (si, sj, sk, sl) = torsions
    phi, gphi = dihedral_and_grad(x, pi_, pj, pk, pl)
    psi, gpsi = dihedral_and_grad(x, si, sj, sk, sl)
    E, dphi, dpsi = cmap(phi, psi)
    F = np.zeros_like(x)
    for a, g in zip((pi_, pj, pk, pl), gphi): F[a] -= dphi * g
    for a, g in zip((si, sj, sk, sl), gpsi): F[a] -= dpsi * g
    return E, F

def pair_terms(x, pairs, kind, p, use14=False):
    E = 0.0; F = np.zeros_like(x)
    eps = np.array(p["epsilon_14" if use14 else "epsilon"]); rh = np.array(p["rmin_half_14" if use14 else "rmin_half"])
    q = np.array(p["charge"])
    for i, j in pairs:
        d = x[i] - x[j]; r = np.linalg.norm(d)
        if kind == "lj":
            e = np.sqrt(eps[i] * eps[j]); R = rh[i] + rh[j]
            E += e * ((R / r) ** 12 - 2 * (R / r) ** 6)
            dEdr = e * (-12 * R**12 / r**13 + 12 * R**6 / r**7)
        else:
            E += COULOMB * q[i] * q[j] / r
            dEdr = -COULOMB * q[i] * q[j] / r**2
        F[i] -= dEdr * d / r; F[j] += dEdr * d / r
    return E, F

def all_terms(x, p, cmap):
    n = len(x)
    excl = {tuple(e) for e in p["exclusions"]}; p14 = {tuple(e) for e in p["pairs_14"]}
    normal = [(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in excl]
    return {
        "bond": bond_like(x, p["bond"]), "urey_bradley": bond_like(x, p["urey_bradley"]),
        "angle": angle(x, p["angle"]), "dihedral": dihedral(x, p["dihedral"]),
        "improper": improper(x, p["improper"]), "cmap": cmap_term(x, cmap, p["cmap_torsions"]),
        "lj": pair_terms(x, normal, "lj", p), "lj_14": pair_terms(x, sorted(p14), "lj", p, use14=True),
        "coulomb": pair_terms(x, normal, "coulomb", p), "coulomb_14": pair_terms(x, sorted(p14), "coulomb", p),
    }
