"""Generate the Week 2 "Spot the fake ensemble" data.

System: 20 Lennard-Jones atoms in a soft spherical trap (reduced units: sigma = epsilon = m = kB = 1),
target k_B T = 0.6, so N_df = 60 (no momentum conservation in a trap) and the canonical kinetic
energy distribution is a gamma distribution with shape N_df/2 = 30 and scale k_B T:
<K> = 18.0, standard deviation 0.6 * sqrt(30) = 3.29.

Five thermostats, same system, same target temperature, run with the same velocity Verlet
core (BAOAB for Langevin). Their kinetic-energy samples are saved under shuffled labels A-E.
The two non-canonical thermostats are deliberately mild (rescaling only every 200 steps;
Berendsen with a weak coupling, tau = 5) so that they give the right mean and a plausible-looking
but too narrow distribution (sd 1.19 and 1.92 instead of 3.29 with SEED = 2027).

Run in the course environment:  python generate_thermostat_data.py   (about 6 min)
Outputs:
    thermostat_samples.npz                 student data: K_A..K_E, vx_A..vx_E, kT, N_df, ...
    ../instructor/thermostat_key.json      which label is which thermostat, and summary stats
"""
import json
import pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SEED = 2027
N, KT, DT = 20, 0.6, 0.005
N_DF = 3 * N
R_TRAP, K_TRAP = 2.2, 50.0          # flat-bottomed spherical wall: radius (sigma), stiffness (eps/sigma^2)

def forces(x):
    """Return (U, F) for LJ pairs (no cutoff) plus the spherical trap. x: (N, 3)."""
    d = x[:, None, :] - x[None, :, :]
    r2 = np.sum(d**2, axis=-1)
    np.fill_diagonal(r2, np.inf)
    inv6 = r2**-3
    U = 0.5 * np.sum(4 * (inv6**2 - inv6))
    fmag = 24 * (2 * inv6**2 - inv6) / r2          # -dU/dr / r
    F = np.sum(fmag[:, :, None] * d, axis=1)
    r = np.linalg.norm(x, axis=1)
    out = np.maximum(r - R_TRAP, 0.0)
    U += 0.5 * K_TRAP * np.sum(out**2)
    F -= (K_TRAP * out / np.where(r > 0, r, 1.0))[:, None] * x
    return U, F

def kinetic(v):
    return 0.5 * np.sum(v**2)

# ----------------------------------------------------------------- thermostats (applied after a VV step)
def rescale(v, rng, p):
    return v * np.sqrt(N_DF * KT / 2 / kinetic(v))

def berendsen(v, rng, p):
    K = kinetic(v); K0 = N_DF * KT / 2
    lam = np.sqrt(1 + DT / p["tau"] * (K0 / K - 1))
    return v * lam

def andersen(v, rng, p):
    hit = rng.random(N) < p["nu"] * DT                 # collision probability per atom per step
    v = v.copy()
    v[hit] = rng.normal(0.0, np.sqrt(KT), (hit.sum(), 3))
    return v

def bussi(v, rng, p):
    """Bussi, Donadio & Parrinello, J. Chem. Phys. 126, 014101 (2007), appendix."""
    K = kinetic(v); K0 = N_DF * KT / 2
    c = np.exp(-DT / p["tau"])
    R1 = rng.normal()
    S = rng.chisquare(N_DF - 1)                       # sum of N_df - 1 squared normals
    alpha2 = c + (1 - c) * (S + R1**2) * K0 / (N_DF * K) + 2 * R1 * np.sqrt(c * (1 - c) * K0 / (N_DF * K))
    sign = np.sign(R1 + np.sqrt(c * N_DF * K / ((1 - c) * K0)))
    return v * sign * np.sqrt(alpha2)

def run(kind, p, n_steps, rng, x0):
    x = x0.copy()
    v = rng.normal(0.0, np.sqrt(KT), (N, 3))
    U, F = forces(x)
    Ks, vxs = [], []
    for step in range(n_steps):
        if kind == "langevin":                          # BAOAB
            v += 0.5 * DT * F; x += 0.5 * DT * v
            c1 = np.exp(-p["gamma"] * DT)
            v = c1 * v + np.sqrt((1 - c1**2) * KT) * rng.normal(size=v.shape)
            x += 0.5 * DT * v
            U, F = forces(x); v += 0.5 * DT * F
        else:                                           # velocity Verlet + thermostat
            v += 0.5 * DT * F; x += DT * v
            U, F = forces(x); v += 0.5 * DT * F
            if step % p.get("every", 1) == 0:
                v = {"rescale": rescale, "berendsen": berendsen, "andersen": andersen, "bussi": bussi}[kind](v, rng, p)
        if step >= p["n_equil"] and step % p["stride"] == 0:
            Ks.append(kinetic(v)); vxs.append(v[:, 0].copy())
    return np.array(Ks), np.concatenate(vxs)

def main():
    rng = np.random.default_rng(SEED)
    # start: random points in a sphere, no close contacts
    x0 = []
    while len(x0) < N:
        p = rng.uniform(-1.8, 1.8, 3)
        if np.linalg.norm(p) < 1.8 and all(np.linalg.norm(p - q) > 1.0 for q in x0):
            x0.append(p)
    x0 = np.array(x0)
    common = {"n_equil": 20000, "stride": 20}
    setups = {
        "velocity rescaling (every 200 steps)": ("rescale", {"every": 200}),
        "Berendsen (tau = 5.0)": ("berendsen", {"tau": 5.0}),
        "Andersen (nu = 1.0 per atom per time unit)": ("andersen", {"nu": 1.0}),
        "Bussi CSVR (tau = 0.5)": ("bussi", {"tau": 0.5}),
        "Langevin BAOAB (gamma = 1.0)": ("langevin", {"gamma": 1.0}),
    }
    n_steps = 420000
    results = {}
    for name, (kind, p) in setups.items():
        K, vx = run(kind, {**common, **p}, n_steps, np.random.default_rng(rng.integers(2**32)), x0)
        results[name] = (K, vx)
        print(f"{name:45s} <K> = {K.mean():6.2f}  sd(K) = {K.std():5.2f}   (canonical: 18.00, 3.29)  n = {len(K)}")
    labels = list("ABCDE")
    order = rng.permutation(len(setups))
    names = list(setups)
    key, data = {}, {}
    for lab, idx in zip(labels, order):
        K, vx = results[names[idx]]
        data[f"K_{lab}"] = K; data[f"vx_{lab}"] = vx[:20000]
        key[lab] = {"thermostat": names[idx], "mean_K": float(K.mean()), "sd_K": float(K.std()),
                    "canonical": names[idx].split()[0] in ("Andersen", "Bussi", "Langevin")}
    np.savez_compressed(HERE / "thermostat_samples.npz", **data, kT=KT, N_df=N_DF, N_atoms=N, dt=DT,
                        sample_every_steps=common["stride"],
                        units="reduced LJ units (sigma = epsilon = m = k_B = 1)")
    (HERE.parent / "instructor").mkdir(exist_ok=True)
    with open(HERE.parent / "instructor" / "thermostat_key.json", "w") as fh:
        json.dump(key, fh, indent=1)
    print(json.dumps({k: v["thermostat"] for k, v in key.items()}))

if __name__ == "__main__":
    main()
