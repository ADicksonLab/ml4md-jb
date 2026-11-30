#!/usr/bin/env python
"""
run_argon_cell.py -- run one Lennard-Jones argon simulation for the class phase map.

One call = one (T*, rho*, starting structure, seed) combination. In a Slurm job
array, each array task calls this script once (see argon_array.sbatch).

Examples
--------
    # explicit state point
    python run_argon_cell.py --T 0.9 --rho 0.80 --start fcc --seed 1

    # a cell of the class grid; --task picks the start structure and seed:
    # task 0,1,2 -> fcc start, seeds 1,2,3; task 3,4,5 -> liquid start, seeds 1,2,3
    python run_argon_cell.py --grid grid_cells.csv --cell C07 --task $SLURM_ARRAY_TASK_ID

Output (in --outdir, default ./results):
    <name>.npz    trajectory (unwrapped positions, float32) and time series
    <name>.json   summary: D with error bar, tau_corr, mean U and P with error
                  bars, g(r), and the indicators used for a phase call

All quantities are in reduced LJ units (see argon_md.py); the JSON also lists
T in K and rho in g/cm^3 for argon.
"""
import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # find argon_md.py next to this file
import numpy as np
import argon_md as md


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, help="reduced temperature T*")
    p.add_argument("--rho", type=float, help="reduced density rho*")
    p.add_argument("--start", choices=["fcc", "liquid"], default="fcc",
                   help="starting structure: fcc crystal, or a liquid melted at T* = 3")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--grid", help="CSV with columns cell,T,rho (overrides --T/--rho)")
    p.add_argument("--cell", help="cell id in --grid, e.g. C07")
    p.add_argument("--task", type=int, help="0-5: start = fcc (0-2) or liquid (3-5), seed = task % 3 + 1")
    p.add_argument("--n-cells", type=int, default=4, help="fcc cells per edge; N = 4 n^3 (default 4 -> 256 atoms)")
    p.add_argument("--dt", type=float, default=0.005, help="time step (tau)")
    p.add_argument("--gamma", type=float, default=1.0, help="Langevin friction (1/tau)")
    p.add_argument("--rc", type=float, default=2.5, help="cutoff (sigma)")
    p.add_argument("--equil-steps", type=int, default=10_000)
    p.add_argument("--prod-steps", type=int, default=40_000)
    p.add_argument("--save-every", type=int, default=20)
    p.add_argument("--outdir", default="results")
    args = p.parse_args(argv)

    if args.grid:
        if args.cell is None:
            p.error("--grid needs --cell")
        with open(args.grid) as fh:
            rows = {r["cell"]: r for r in csv.DictReader(fh)}
        if args.cell not in rows:
            p.error(f"cell {args.cell} not in {args.grid}")
        args.T, args.rho = float(rows[args.cell]["T"]), float(rows[args.cell]["rho"])
    if args.task is not None:
        if not 0 <= args.task <= 5:
            p.error("--task must be 0-5")
        args.start = "fcc" if args.task < 3 else "liquid"
        args.seed = args.task % 3 + 1
    if args.T is None or args.rho is None:
        p.error("give --T and --rho, or --grid and --cell")
    return args


def starting_structure(args, rng_seed):
    """fcc crystal at the target density, or that crystal melted at T* = 3 (same density)."""
    pos, L = md.fcc_lattice(args.n_cells, args.rho)
    if args.start == "liquid":
        vel = md.init_velocities(len(pos), 3.0, rng=rng_seed + 1000)
        melt = md.run(pos, vel, L, 4000, dt=args.dt, T=3.0, gamma=args.gamma,
                      rc=args.rc, save_every=4000, seed=rng_seed + 2000)
        pos = melt["pos"][-1]
    return pos, L


def local_density_cv(frames, L, n_vox=4):
    """
    Spread of the number of atoms in n_vox^3 sub-boxes, relative to a uniform
    (ideal-gas, Poisson) distribution. About 1 for a homogeneous fluid, well
    above 1 when the box has separated into dense and dilute regions.
    """
    N = frames.shape[1]
    lam = N / n_vox ** 3
    ratios = []
    for f in frames:
        idx = np.floor(md.wrap(f, L) / L * n_vox).astype(int).clip(0, n_vox - 1)
        counts = np.bincount(np.ravel_multi_index(idx.T, (n_vox,) * 3), minlength=n_vox ** 3)
        ratios.append(counts.var() / lam)
    return float(np.mean(ratios))


def summarize(args, prod, L, wall):
    N = prod["pos"].shape[1]
    dt_frame = args.dt * args.save_every
    traj = prod["pos"]

    D, D_err, D_blocks = md.diffusion_with_error(traj, dt_frame, n_blocks=5)
    U_per = prod["U"] / N
    U_mean, U_err = md.block_average(U_per, 10)
    P_mean, P_err = md.block_average(prod["P"], 10)
    tau_U = md.integrated_autocorrelation_time(U_per)

    r, g = md.rdf(traj[::10], L, n_bins=120)
    sel = r > 0.8
    g_peak = float(g[sel].max())
    r_peak = float(r[sel][np.argmax(g[sel])])
    # first minimum after the main peak, and the long-range spread of g(r)
    after = (r > r_peak) & (r < r_peak + 1.0)
    g_min1 = float(g[after].min()) if after.any() else float("nan")
    tail = r > 0.75 * r.max()
    g_tail_std = float(np.std(g[tail]))

    msd_full = md.msd(traj, max_lag=len(traj) // 2)
    return {
        "T_reduced": args.T, "rho_reduced": args.rho,
        "T_K": float(md.to_kelvin(args.T)), "rho_g_cm3": float(md.to_g_per_cm3(args.rho)),
        "start": args.start, "seed": args.seed, "cell": args.cell,
        "N": N, "L": L, "dt": args.dt, "gamma": args.gamma, "rc": args.rc,
        "equil_steps": args.equil_steps, "prod_steps": args.prod_steps, "save_every": args.save_every,
        "D": float(D), "D_err": float(D_err), "D_blocks": D_blocks.tolist(),
        "D_cm2_s": float(md.to_cm2_per_s(D)), "D_err_cm2_s": float(md.to_cm2_per_s(D_err)),
        "U_per_atom": float(U_mean), "U_per_atom_err": float(U_err),
        "U_naive_err": float(md.naive_sem(U_per)), "tau_corr_U_frames": float(tau_U),
        "P": float(P_mean), "P_err": float(P_err),
        "T_kinetic_mean": float(prod["T"].mean()),
        "msd_final": float(msd_full[-1]),
        "g_peak": g_peak, "r_peak": r_peak, "g_min1": g_min1, "g_tail_std": g_tail_std,
        "density_cv": local_density_cv(traj[::50], L),
        "rdf_r": r.tolist(), "rdf_g": g.tolist(),
        "wall_seconds": wall,
    }


def main(argv=None):
    args = parse_args(argv)
    name = (f"{args.cell}_" if args.cell else "") + f"T{args.T:.3f}_rho{args.rho:.3f}_{args.start}_s{args.seed}"
    os.makedirs(args.outdir, exist_ok=True)
    t0 = time.time()
    seed = 10_000 * args.seed + int(1000 * args.T) + int(100 * args.rho)

    pos, L = starting_structure(args, seed)
    vel = md.init_velocities(len(pos), args.T, rng=seed)
    print(f"{name}: N = {len(pos)}, L = {L:.3f} sigma, equilibrating {args.equil_steps} steps", flush=True)
    eq = md.run(pos, vel, L, args.equil_steps, dt=args.dt, T=args.T, gamma=args.gamma,
                rc=args.rc, save_every=args.save_every, seed=seed + 1)
    print(f"{name}: production {args.prod_steps} steps", flush=True)
    prod = md.run(eq["pos"][-1], eq["vel"], L, args.prod_steps, dt=args.dt, T=args.T,
                  gamma=args.gamma, rc=args.rc, save_every=args.save_every, seed=seed + 2)
    wall = time.time() - t0

    np.savez_compressed(os.path.join(args.outdir, name + ".npz"),
                        pos=prod["pos"].astype(np.float32), t=prod["t"], U=prod["U"], K=prod["K"],
                        T=prod["T"], P=prod["P"], L=L, dt=args.dt, save_every=args.save_every,
                        U_equil=eq["U"], t_equil=eq["t"])
    summary = summarize(args, prod, L, wall)
    with open(os.path.join(args.outdir, name + ".json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    print(f"{name}: D = {summary['D']:.4f} +/- {summary['D_err']:.4f}, "
          f"U/N = {summary['U_per_atom']:.3f}, P = {summary['P']:.3f}, "
          f"g_peak = {summary['g_peak']:.2f}, wall = {wall:.0f} s", flush=True)


if __name__ == "__main__":
    main()
