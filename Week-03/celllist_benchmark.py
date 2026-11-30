#!/usr/bin/env python
"""
celllist_benchmark.py -- correctness gate + speed benchmark for the Week 3 cell-list take-home.

Usage
-----
    python celllist_benchmark.py my_celllist.py
    python celllist_benchmark.py my_celllist.py --function my_other_name --steps 500

The file you pass must define

    lj_energy_forces_celllist(pos, L, rc=2.5, shift=True) -> (U, F, W)

with the same contract as argon_md.lj_energy_forces. All units are reduced LJ
units (sigma = epsilon = m = kB = 1).

What it does
------------
1. CORRECTNESS. Builds test configurations from a random seed and compares your
   U, F and W with argon_md.lj_energy_forces (the O(N^2) reference):
     U and W: relative difference <= 1e-10 (relative to max(|U_ref|, N));
     F:       every component within 1e-8 of the reference.
   The configurations include boxes with only 2 and 3 cells per edge, atoms
   sitting exactly on box faces and cell boundaries, unwrapped coordinates
   several box lengths outside the box, rc = 3.0 and shift = False.
2. SPEED (only if every check passed). Runs BAOAB Langevin MD with your
   function at N = 2000, rho* = 0.8, T* = 1.0 (dt = 0.005 tau, gamma = 1/tau),
   on one core, and reports steps per second. At a few randomly chosen steps
   the configuration is also checked against the O(N^2) reference, so code that
   is only right on the test set still FAILS.

Modes
-----
* Practice (default): a fresh random seed every run, printed so you can
  reproduce a failure with --seed.
* Leaderboard: instructors set the environment variable CELLLIST_SECRET (any
  string) or pass --secret-file; the seed is derived from it and never printed.

No speed is reported unless every correctness check passes.
"""
import argparse
import hashlib
import importlib.util
import os
import secrets
import sys
import time

# Leaderboard runs are single-core: pin thread pools before numpy/numba load.
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # find argon_md.py next to this file
import numpy as np
import argon_md as md

U_RTOL = 1e-10
F_ATOL = 1e-8
BENCH_N, BENCH_RHO, BENCH_T, BENCH_DT, BENCH_GAMMA, BENCH_RC = 2000, 0.8, 1.0, 0.005, 1.0, 2.5


# ---------------------------------------------------------------------------
# Test configurations
# ---------------------------------------------------------------------------
def _lattice(rng, n_fcc, L, n_keep, noise):
    """fcc lattice with n_fcc^3 unit cells in a box of edge L, randomly shifted,
    thermal-like noise (sigma), random vacancies so that n_keep atoms remain."""
    rho_lat = 4 * n_fcc ** 3 / L ** 3
    pos, L_out = md.fcc_lattice(n_fcc, rho_lat)
    assert abs(L_out - L) < 1e-9 * L
    pos = pos + rng.uniform(0, L, size=3) + rng.normal(0, noise, size=pos.shape)
    keep = rng.choice(len(pos), size=n_keep, replace=False)
    return md.wrap(pos[np.sort(keep)], L)


def _snap_to_planes(rng, pos, L, n_planes, frac=0.3, reach=0.15):
    """Move a random fraction of the coordinates that lie within `reach` of a cell
    boundary (k L / n_planes, including the box faces 0 and L) onto it, exactly or
    within ~1e-12."""
    pos = pos.copy()
    planes = np.arange(n_planes + 1) * (L / n_planes)
    near = np.abs(pos[..., None] - planes).min(axis=-1) < reach
    pick = near & (rng.random(pos.shape) < frac)
    nearest = planes[np.abs(pos[..., None] - planes).argmin(axis=-1)]
    jitter = rng.choice([0.0, 0.0, 1e-12, -1e-12, 1e-15, -1e-15], size=pos.shape)
    pos[pick] = nearest[pick] + jitter[pick]
    pos[pick & (pos == 0.0) & (rng.random(pos.shape) < 0.5)] = L     # some atoms exactly at x = L
    return pos


def _remove_overlaps(pos, L, r_min=0.85):
    """Drop one atom of every pair closer than r_min (sigma), so forces stay in a physical range."""
    i, j = np.triu_indices(len(pos), k=1)
    dr = md.minimum_image(pos[i] - pos[j], L)
    close = np.einsum("ij,ij->i", dr, dr) < r_min ** 2
    return np.delete(pos, np.unique(j[close]), axis=0)


def _unwrap_randomly(rng, pos, L, max_images=4):
    """Shift every atom by a random whole number of box lengths, like an unwrapped trajectory."""
    return pos + L * rng.integers(-max_images, max_images + 1, size=pos.shape)


def make_test_configurations(seed):
    """
    List of dicts with keys label, pos, L, rc, shift. Box sizes, densities,
    vacancies, noise and shifts are all drawn from `seed`.
    """
    rng = np.random.default_rng(seed)
    configs = []

    def add(label, n_fcc, L_range, rc, shift, vac_frac=(0.0, 0.1), noise=0.08,
            snap=False, unwrap=False):
        L = rng.uniform(*L_range)
        n_all = 4 * n_fcc ** 3
        n_keep = n_all - int(rng.uniform(*vac_frac) * n_all)
        pos = _lattice(rng, n_fcc, L, n_keep, noise)
        if snap:
            pos = _snap_to_planes(rng, pos, L, int(np.floor(L / rc)))
        pos = _remove_overlaps(pos, L)
        if unwrap:
            pos = _unwrap_randomly(rng, pos, L)
        n_c = int(np.floor(L / rc))
        configs.append(dict(label=f"{label} (N = {len(pos)}, L = {L:.3f}, {n_c} cells/edge, "
                                  f"rc = {rc}, shift = {shift})",
                            pos=pos, L=L, rc=rc, shift=shift))

    rc = 2.5
    add("small box, 2 cells per edge", 4, (6.3, 2.95 * rc), rc, True)       # N ~ 256, like the phase map
    add("3 cells per edge", 5, (3.0 * rc + 1e-6, 3.3 * rc), rc, True)
    add("3 cells per edge, atoms on faces, unwrapped", 5, (3.4 * rc, 3.95 * rc), rc, True,
        snap=True, unwrap=True)
    add("4-5 cells per edge, rc = 3.0, no shift", 7, (4.0 * 3.0, 4.9 * 3.0), 3.0, False)
    add("liquid density, atoms on cell boundaries, unwrapped", 8, (13.3, 14.2), rc, True,
        snap=True, unwrap=True, noise=0.12)
    add("dense, 3 cells per edge, rc = 2.6", 6, (3.0 * 2.6 + 1e-6, 3.5 * 2.6), 2.6, True,
        vac_frac=(0.0, 0.02), noise=0.05)
    return configs


# ---------------------------------------------------------------------------
# Comparison with the O(N^2) reference
# ---------------------------------------------------------------------------
def compare(result, pos, L, rc, shift, reference=None):
    """Compare a returned (U, F, W) with the O(N^2) reference. Returns (ok, message)."""
    N = len(pos)
    try:
        U, F, W = result
        U, W = float(U), float(W)
        F = np.asarray(F, dtype=float)
    except Exception as exc:                                # noqa: BLE001
        return False, f"could not unpack (U, F, W): {exc!r}"
    U_ref, F_ref, W_ref = reference if reference is not None else md.lj_energy_forces(pos, L, rc=rc, shift=shift)
    if F.shape != (N, 3):
        return False, f"F has shape {F.shape}, expected {(N, 3)}"
    if not (np.isfinite(U) and np.isfinite(W) and np.all(np.isfinite(F))):
        return False, "non-finite values in U, F or W"
    scale_U, scale_W = max(abs(U_ref), N), max(abs(W_ref), N)
    dU, dW, dF = abs(U - U_ref) / scale_U, abs(W - W_ref) / scale_W, np.max(np.abs(F - F_ref))
    msg = f"rel dU = {dU:.1e}, max |dF| = {dF:.1e}, rel dW = {dW:.1e}"
    ok = dU <= U_RTOL and dW <= U_RTOL and dF <= F_ATOL
    return ok, msg


def check_correctness(func, seed, verbose=True):
    """Run func on every test configuration. Returns True if all pass."""
    all_ok = True
    for cfg in make_test_configurations(seed):
        pos_in = cfg["pos"].copy()
        try:
            result = func(pos_in, cfg["L"], rc=cfg["rc"], shift=cfg["shift"])
        except NotImplementedError:
            if verbose:
                print("  NOT IMPLEMENTED yet")
            return False
        except Exception as exc:                            # noqa: BLE001
            ok, msg = False, f"raised {exc!r}"
        else:
            if not np.array_equal(pos_in, cfg["pos"]):
                ok, msg = False, "the function modified its input positions"
            else:
                ok, msg = compare(result, cfg["pos"], cfg["L"], cfg["rc"], cfg["shift"])
        all_ok &= ok
        if verbose:
            print(f"  {'PASS' if ok else 'FAIL'}  {cfg['label']}: {msg}")
    return all_ok


# ---------------------------------------------------------------------------
# Speed benchmark
# ---------------------------------------------------------------------------
def benchmark_configuration(rng):
    """N = 2000 atoms at rho* = 0.8: an fcc lattice of 2048 sites with 48 random vacancies."""
    L = md.box_length(BENCH_N, BENCH_RHO)
    return _lattice(rng, 8, L, BENCH_N, noise=0.02), L


def time_md(func, seed, n_steps=500, n_warmup=100, n_checks=3, verbose=True):
    """
    BAOAB Langevin MD with func as the force routine. Returns (ok, steps_per_second).
    Snapshots at n_checks secret steps (and the last step) are verified afterwards.
    """
    rng = np.random.default_rng(seed + 1)
    pos, L = benchmark_configuration(rng)
    vel = md.init_velocities(len(pos), BENCH_T, rng=rng)
    c1 = np.exp(-BENCH_GAMMA * BENCH_DT)
    c2 = np.sqrt((1.0 - c1 * c1) * BENCH_T)
    check_steps = set(rng.choice(np.arange(1, n_steps), size=n_checks, replace=False).tolist()) | {n_steps}
    snapshots = []

    U, F, W = func(pos, L, rc=BENCH_RC, shift=True)
    t0 = None
    for step in range(-n_warmup, n_steps + 1):
        if step == 0:
            t0 = time.perf_counter()                     # warm-up (and any JIT compile) is not timed
            continue
        vel = vel + 0.5 * BENCH_DT * F
        pos = pos + 0.5 * BENCH_DT * vel
        vel = c1 * vel + c2 * rng.standard_normal(vel.shape)
        pos = pos + 0.5 * BENCH_DT * vel
        U, F, W = func(pos, L, rc=BENCH_RC, shift=True)
        vel = vel + 0.5 * BENCH_DT * F
        if step in check_steps:
            snapshots.append((step, pos.copy(), (U, np.array(F, dtype=float, copy=True), W)))
    elapsed = time.perf_counter() - t0

    ok = True
    for step, p, res in snapshots:
        good, msg = compare(res, p, L, BENCH_RC, True)
        ok &= good
        if verbose:
            print(f"  {'PASS' if good else 'FAIL'}  MD snapshot at a hidden step: {msg}")
    T_kin = md.instantaneous_temperature(vel)
    if not (0.5 < T_kin < 2.0):
        ok = False
        if verbose:
            print(f"  FAIL  final temperature T* = {T_kin:.2f} (expected about {BENCH_T}); the MD blew up")
    return ok, n_steps / elapsed


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def load_function(path, name):
    path = os.path.abspath(path)
    sys.path.insert(0, os.path.dirname(path))            # so the student file can import argon_md
    spec = importlib.util.spec_from_file_location("student_celllist", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, name):
        raise SystemExit(f"{path} does not define a function called {name}")
    return getattr(module, name)


def resolve_seed(args):
    secret = None
    if args.secret_file:
        with open(args.secret_file) as fh:
            secret = fh.read().strip()
    elif os.environ.get("CELLLIST_SECRET"):
        secret = os.environ["CELLLIST_SECRET"]
    if secret:
        return int.from_bytes(hashlib.sha256(secret.encode()).digest()[:8], "little"), "LEADERBOARD"
    if args.seed is not None:
        return args.seed, "PRACTICE"
    return secrets.randbits(63), "PRACTICE"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file", help="Python file defining your cell-list function")
    p.add_argument("--function", default="lj_energy_forces_celllist")
    p.add_argument("--steps", type=int, default=500, help="timed MD steps (default 500)")
    p.add_argument("--seed", type=int, help="practice mode: reproduce a previous run")
    p.add_argument("--secret-file", help="leaderboard mode: file holding the instructor secret")
    args = p.parse_args(argv)

    func = load_function(args.file, args.function)
    seed, mode = resolve_seed(args)
    print(f"Mode: {mode}" + (f" (seed {seed}; rerun with --seed {seed})" if mode == "PRACTICE" else ""))
    print("Correctness checks against argon_md.lj_energy_forces:")
    ok = check_correctness(func, seed)
    if not ok:
        print("RESULT: FAIL (correctness) -- no speed is reported until every check passes")
        return 1
    print(f"Timing {args.steps} BAOAB steps at N = {BENCH_N}, rho* = {BENCH_RHO}, T* = {BENCH_T} (1 core) ...")
    ok, sps = time_md(func, seed, n_steps=args.steps)
    if not ok:
        print("RESULT: FAIL (correctness during MD) -- no speed reported")
        return 1
    print(f"RESULT: PASS  {sps:.1f} steps/s  (N = {BENCH_N}, rho* = {BENCH_RHO}, T* = {BENCH_T}, "
          f"dt = {BENCH_DT} tau, mode = {mode})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
