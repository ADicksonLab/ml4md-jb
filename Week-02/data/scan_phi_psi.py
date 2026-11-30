"""Relaxed phi/psi scan of alanine dipeptide (CHARMM36m, gas phase) for the Week 2 lecture.

At each grid point phi and psi are held by stiff harmonic restraints while all other
degrees of freedom are minimized; the per-term energies of the relaxed structure
(restraint excluded) are stored. Grid: -180 .. 165 degrees in 15 degree steps (the
CMAP grid). The scan walks the grid in serpentine order, starting each point from
the previous minimized structure, so results are deterministic.

Run in the course environment:  python scan_phi_psi.py   (about 25-30 min of CPU time; Reference platform)
Output: phi_psi_scan.npz  (energies in kJ/mol)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))   # find generate_reference.py
import numpy as np
import openmm as mm
import openmm.unit as u
from generate_reference import HERE, GROUPS, build_single_residue, build_system, per_term, dihedral_deg

def main():
    ff, top, pos = build_single_residue()
    system, _ = build_system(ff, top)
    cm = [f for f in system.getForces() if isinstance(f, mm.CMAPTorsionForce)][0]
    t = cm.getTorsionParameters(0)
    phi_atoms, psi_atoms = list(t[1:5]), list(t[5:9])
    rest = mm.CustomTorsionForce("0.5*kr*min(d, 2*pi-d)^2; d = abs(theta - t0); pi = 3.141592653589793")
    rest.addGlobalParameter("kr", 5000.0)
    rest.addPerTorsionParameter("t0")
    rest.addTorsion(*phi_atoms, [0.0]); rest.addTorsion(*psi_atoms, [0.0])
    rest.setForceGroup(31)
    system.addForce(rest)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(pos)
    angles = np.arange(-180, 180, 15)
    n = len(angles)
    E = {k: np.zeros((n, n)) for k in GROUPS}
    PHI = np.zeros((n, n)); PSI = np.zeros((n, n))
    for a, phi in enumerate(angles):
        order = range(n) if a % 2 == 0 else range(n - 1, -1, -1)
        for b in order:
            psi = angles[b]
            rest.setTorsionParameters(0, *phi_atoms, [np.radians(phi)])
            rest.setTorsionParameters(1, *psi_atoms, [np.radians(psi)])
            rest.updateParametersInContext(ctx)
            mm.LocalEnergyMinimizer.minimize(ctx, 1e-3, 0)
            e, _ = per_term(ctx)
            for k in GROUPS:
                E[k][a, b] = e[k]
            st = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
            PHI[a, b] = dihedral_deg(st, *phi_atoms); PSI[a, b] = dihedral_deg(st, *psi_atoms)
        print(f"phi = {phi:5d} done", flush=True)
    dev = np.abs((PHI - angles[:, None] + 180) % 360 - 180).max(), np.abs((PSI - angles[None, :] + 180) % 360 - 180).max()
    print("max deviation from target phi, psi (deg):", dev)
    np.savez_compressed(HERE / "phi_psi_scan.npz", phi_deg=angles, psi_deg=angles,
                        achieved_phi=PHI, achieved_psi=PSI,
                        **{f"energy_{k}": v for k, v in E.items()},
                        energy_units="kJ/mol", note="rows = phi, columns = psi; restraint energy excluded")

if __name__ == "__main__":
    main()
