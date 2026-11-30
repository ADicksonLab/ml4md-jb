"""Generate the Week 2 "Match OpenMM" reference data for alanine dipeptide.

Run in the pinned course environment (OpenMM 8.x):
    python generate_reference.py

Force field: CHARMM36m as shipped with OpenMM (charmm36_2024.xml, built from
toppar_c36_jul24 / par_all36m_prot.prm). The molecule is CHARMM's own blocked
alanine dipeptide model compound, residue ALAD (ACE-ALA-NME), gas phase, no cutoff.

NOTE: the molecule must be presented to OpenMM as ONE residue named ALAD.
If it is given as three PDB residues (ACE/ALA/NME), OpenMM still matches the
ALAD template, but the charmm36_2024 improper script works residue by residue
and silently drops all four impropers (checked with OpenMM 8.5.2).

Outputs (next to this script):
    ala2_params.json     force-field parameters in CHARMM .prm conventions
                         (kcal/mol, Angstrom, degrees, E = K (x - x0)^2)
    ala2_reference.npz   coordinates (Angstrom), phi/psi, and per-term OpenMM energies
                         (kJ/mol) and forces (kJ/mol/nm) for 8 conformations: five
                         restrained-minimized backbone basins plus three randomly
                         distorted copies (seeded, so the output is reproducible)
    ala2_start.pdb       fixed starting structure (input; created once if missing)
    ala2.pdb             C7eq structure with CHARMM atom names (for viewing)
"""
import json
import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import importlib.resources as ir

KJ_PER_KCAL = 4.184
HERE = __import__("pathlib").Path(__file__).resolve().parent
SEED = 2027

# ---------------------------------------------------------------- topology
# PDB residue/atom name -> CHARMM ALAD atom name
NAME_MAP = {
    ("ACE", "CH3"): "CL", ("ACE", "H1"): "HL1", ("ACE", "H2"): "HL2", ("ACE", "H3"): "HL3",
    ("ACE", "C"): "CLP", ("ACE", "O"): "OL",
    ("ALA", "N"): "NL", ("ALA", "H"): "HL", ("ALA", "CA"): "CA", ("ALA", "HA"): "HA",
    ("ALA", "CB"): "CB", ("ALA", "HB1"): "HB1", ("ALA", "HB2"): "HB2", ("ALA", "HB3"): "HB3",
    ("ALA", "C"): "CRP", ("ALA", "O"): "OR",
    ("NME", "N"): "NR", ("NME", "H"): "HR", ("NME", "C"): "CR",
    ("NME", "H1"): "HR1", ("NME", "H2"): "HR2", ("NME", "H3"): "HR3",
}

START_PDB = HERE / "ala2_start.pdb"

def build_single_residue():
    """Return (ForceField, Topology, positions) for alanine dipeptide as one ALAD residue.

    The starting structure is read from ala2_start.pdb. If that file is missing it is
    created from pdbfixer's heavy-atom test structure with Modeller.addHydrogens.
    addHydrogens relaxes the new hydrogens with an internally seeded Langevin run,
    so it gives slightly different hydrogen positions every time it is called; the
    start file is therefore created once and committed, which makes the outputs
    of this script reproducible.
    """
    ff = app.ForceField("charmm36_2024.xml")
    if not START_PDB.exists():
        src = ir.files("pdbfixer") / "tests" / "data" / "alanine-dipeptide.pdb"
        pdb = app.PDBFile(str(src))
        m = app.Modeller(pdb.topology, pdb.positions)
        m.addHydrogens(ff)
        top = app.Topology()
        chain = top.addChain("A")
        res = top.addResidue("ALAD", chain)
        amap = {}
        for a in m.topology.atoms():
            amap[a] = top.addAtom(NAME_MAP[(a.residue.name, a.name)], a.element, res)
        for b in m.topology.bonds():
            top.addBond(amap[b[0]], amap[b[1]])
        with open(START_PDB, "w") as fh:
            app.PDBFile.writeFile(top, m.positions, fh)
    pdb = app.PDBFile(str(START_PDB))
    assert pdb.topology.getNumBonds() == 21, "CONECT records missing from ala2_start.pdb"
    return ff, pdb.topology, pdb.positions

# ---------------------------------------------------------------- system
GROUPS = ["bond", "urey_bradley", "angle", "dihedral", "improper", "cmap",
          "lj", "lj_14", "coulomb", "coulomb_14"]
G = {name: i for i, name in enumerate(GROUPS)}

def build_system(ff, top):
    system = ff.createSystem(top, nonbondedMethod=app.NoCutoff, constraints=None,
                             removeCMMotion=False)
    bonded_pairs = {tuple(sorted((b[0].index, b[1].index))) for b in top.bonds()}
    forces = list(system.getForces())
    for f in forces:
        if isinstance(f, mm.HarmonicBondForce):
            combined_bond = f
            # split Urey-Bradley (1-3 pairs) out of the bond force
            ub = mm.HarmonicBondForce()
            keep = []
            for k in range(f.getNumBonds()):
                i, j, r0, kb = f.getBondParameters(k)
                if tuple(sorted((i, j))) in bonded_pairs:
                    keep.append((i, j, r0, kb))      # a real bond
                else:
                    ub.addBond(i, j, r0, kb)         # a 1-3 Urey-Bradley term
            nb = mm.HarmonicBondForce()
            for p in keep:
                nb.addBond(*p)
            nb.setForceGroup(G["bond"]); ub.setForceGroup(G["urey_bradley"])
            system.addForce(nb); system.addForce(ub)
        elif isinstance(f, mm.HarmonicAngleForce):
            f.setForceGroup(G["angle"])
        elif isinstance(f, mm.PeriodicTorsionForce):
            f.setForceGroup(G["dihedral"])
        elif isinstance(f, mm.CustomTorsionForce):
            f.setForceGroup(G["improper"])
        elif isinstance(f, mm.CMAPTorsionForce):
            f.setForceGroup(G["cmap"])
        elif isinstance(f, mm.CustomNonbondedForce):
            f.setForceGroup(G["lj"])
        elif isinstance(f, mm.CustomBondForce):
            f.setForceGroup(G["lj_14"])
        elif isinstance(f, mm.NonbondedForce):
            f.setForceGroup(G["coulomb"])
            # 1-4 electrostatics go to their own group via a CustomBondForce
            c14 = mm.CustomBondForce("138.93545764438198*qq/r")
            c14.addPerBondParameter("qq")
            for k in range(f.getNumExceptions()):
                i, j, qq, sig, eps = f.getExceptionParameters(k)
                if qq.value_in_unit(u.elementary_charge**2) != 0.0:
                    c14.addBond(i, j, [qq.value_in_unit(u.elementary_charge**2)])
                    f.setExceptionParameters(k, i, j, 0.0, sig, eps)
            c14.setForceGroup(G["coulomb_14"])
            system.addForce(c14)
    # remove the original combined bond force
    system.removeForce(forces.index(combined_bond))
    names = sorted(type(f).__name__ + f":{f.getForceGroup()}" for f in system.getForces())
    return system, names

def per_term(context):
    out_e, out_f = {}, {}
    for name, g in G.items():
        st = context.getState(getEnergy=True, getForces=True, groups={g})
        out_e[name] = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        out_f[name] = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    st = context.getState(getEnergy=True, getForces=True)
    out_e["total"] = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    out_f["total"] = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    return out_e, out_f

# ---------------------------------------------------------------- parameters
def export_parameters(system, top):
    atoms = list(top.atoms())
    p = {"_units": {
            "bond": "E = Kb (r - b0)^2; Kb kcal/mol/A^2, b0 A",
            "urey_bradley": "E = Kub (s - s0)^2 on the 1-3 distance; Kub kcal/mol/A^2, s0 A",
            "angle": "E = Ktheta (theta - theta0)^2; Ktheta kcal/mol/rad^2, theta0 degrees",
            "dihedral": "E = Kchi (1 + cos(n chi - delta)); Kchi kcal/mol, delta degrees",
            "improper": "E = Kpsi (psi - psi0)^2; Kpsi kcal/mol/rad^2, psi0 degrees",
            "cmap": "cmap_grid[a][b] = energy correction (kcal/mol) at phi = -180 + 15a, psi = -180 + 15b "
                    "degrees (rows = phi, columns = psi). Between grid points OpenMM uses bicubic "
                    "interpolation with derivatives from periodic cubic splines.",
            "atoms": "charge e; epsilon kcal/mol (positive; CHARMM files list it as negative); "
                     "rmin_half A (Rmin/2); *_14 = special values used for 1-4 pairs",
            "coulomb_constant": "OpenMM uses 138.935456 kJ/mol nm e^-2 = 332.0637 kcal/mol A e^-2",
            "combining_rules": "eps_ij = sqrt(eps_i eps_j); Rmin_ij = rmin_half_i + rmin_half_j; "
                               "E_LJ = eps_ij [ (Rmin_ij/r)^12 - 2 (Rmin_ij/r)^6 ]",
         },
         "name": [a.name for a in atoms], "element": [a.element.symbol for a in atoms],
         "mass": [system.getParticleMass(i).value_in_unit(u.dalton) for i in range(len(atoms))],
         "bonds": [[b[0].index, b[1].index] for b in top.bonds()]}
    for f in system.getForces():
        g = f.getForceGroup()
        if isinstance(f, mm.HarmonicBondForce):
            key = "bond" if g == G["bond"] else "urey_bradley"
            rows = []
            for k in range(f.getNumBonds()):
                i, j, r0, kb = f.getBondParameters(k)
                rows.append([i, j, kb.value_in_unit(u.kilojoule_per_mole / u.nanometer**2) / 2 / KJ_PER_KCAL / 100,
                             r0.value_in_unit(u.angstrom)])
            p[key] = rows
        elif isinstance(f, mm.HarmonicAngleForce):
            p["angle"] = []
            for k in range(f.getNumAngles()):
                i, j, l, th0, ka = f.getAngleParameters(k)
                p["angle"].append([i, j, l, ka.value_in_unit(u.kilojoule_per_mole / u.radian**2) / 2 / KJ_PER_KCAL,
                                   np.degrees(th0.value_in_unit(u.radian))])
        elif isinstance(f, mm.PeriodicTorsionForce):
            p["dihedral"] = []
            for k in range(f.getNumTorsions()):
                i, j, l, m_, n, d, kc = f.getTorsionParameters(k)
                p["dihedral"].append([i, j, l, m_, kc.value_in_unit(u.kilojoule_per_mole) / KJ_PER_KCAL, n,
                                      np.degrees(d.value_in_unit(u.radian))])
        elif isinstance(f, mm.CustomTorsionForce):
            assert f.getEnergyFunction().startswith("k*min(dtheta")
            p["improper"] = []
            for k in range(f.getNumTorsions()):
                i, j, l, m_, (kk, th0) = f.getTorsionParameters(k)
                p["improper"].append([i, j, l, m_, kk / KJ_PER_KCAL, np.degrees(th0)])
        elif isinstance(f, mm.CMAPTorsionForce):
            size, grid = f.getMapParameters(0)
            grid = np.array(grid.value_in_unit(u.kilojoule_per_mole)) / KJ_PER_KCAL
            # OpenMM: grid[i + size*j] is the energy at phi = i*h, psi = j*h, starting at 0.
            # Re-order to the CHARMM layout: rows = phi, columns = psi, both from -180 degrees.
            g = grid.reshape(size, size).T                      # g[i_phi, j_psi], from 0
            g = np.roll(g, (size // 2, size // 2), axis=(0, 1))  # now from -180
            p["cmap_grid"] = g.tolist()
            t = f.getTorsionParameters(0)
            p["cmap_torsions"] = [list(t[1:5]), list(t[5:9])]      # phi atoms, psi atoms
        elif isinstance(f, mm.NonbondedForce):
            p["charge"] = [f.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                           for i in range(f.getNumParticles())]
        elif isinstance(f, mm.CustomNonbondedForce):
            # tabulated acoef/bcoef (A/r^12 - B/r^6): recover per-atom eps, Rmin/2 from diagonal
            types = [int(f.getParticleParameters(i)[0]) for i in range(f.getNumParticles())]
            tabs = {}
            for k in range(f.getNumTabulatedFunctions()):
                nx, ny, vals = f.getTabulatedFunction(k).getFunctionParameters()
                tabs[f.getTabulatedFunctionName(k)] = np.array(vals).reshape(ny, nx)
            A, B = tabs["acoef"], tabs["bcoef"]   # OpenMM units: kJ/mol nm^12, kJ/mol nm^6
            # A = eps Rmin^12, B = 2 eps Rmin^6  ->  Rmin^6 = 2A/B, eps = B^2/(4A)
            rmin = (2 * np.diag(A) / np.diag(B)) ** (1 / 6) * 10      # A
            eps = np.diag(B) ** 2 / (4 * np.diag(A)) / KJ_PER_KCAL
            # check that off-diagonal entries follow the combining rules (no NBFIX here)
            for a in set(types):
                for b in set(types):
                    e_ab = np.sqrt(eps[a] * eps[b]); r_ab = (rmin[a] + rmin[b]) / 2
                    B_ab = 2 * e_ab * KJ_PER_KCAL * (r_ab / 10) ** 6
                    assert abs(B[a, b] - B_ab) < 1e-6 * B_ab, ("NBFIX present", a, b)
            p["epsilon"] = [float(eps[t]) for t in types]
            p["rmin_half"] = [float(rmin[t] / 2) for t in types]
            p["exclusions"] = sorted([sorted(f.getExclusionParticles(k)) for k in range(f.getNumExclusions())])
        elif isinstance(f, mm.CustomBondForce) and g == G["lj_14"]:
            assert f.getEnergyFunction().startswith("4*epsilon")
            pairs = []
            for k in range(f.getNumBonds()):
                i, j, (sig, ep) = f.getBondParameters(k)
                pairs.append((i, j, sig * 2 ** (1 / 6) * 10, ep / KJ_PER_KCAL))
            p["pairs_14"] = sorted([[i, j] for i, j, *_ in pairs])
            p["_lj14_pairs_openmm"] = pairs   # used below to recover per-atom 1-4 values
    # per-atom 1-4 epsilon / Rmin/2: start from normal values, solve from pairs
    n = len(atoms)
    e14 = [None] * n; r14 = [None] * n
    pairs = p.pop("_lj14_pairs_openmm")
    # an atom's 1-4 values are recovered from pairs with a partner whose 1-4 values are known;
    # seed: atoms whose pairs are consistent with normal values
    for i in range(n):
        for (a, b, rm, ep) in pairs:
            if i in (a, b):
                j = b if a == i else a
                # try "both normal"
                if abs(ep - np.sqrt(p["epsilon"][i] * p["epsilon"][j])) < 1e-8 and \
                   abs(rm - p["rmin_half"][i] - p["rmin_half"][j]) < 1e-8:
                    e14[i] = e14[i] or p["epsilon"][i]; r14[i] = r14[i] or p["rmin_half"][i]
    for _ in range(5):
        for (a, b, rm, ep) in pairs:
            for i, j in ((a, b), (b, a)):
                if e14[i] is None and e14[j] is not None:
                    e14[i] = ep ** 2 / e14[j]; r14[i] = rm - r14[j]
    assert all(v is not None for v in e14), "could not recover 1-4 LJ parameters"
    for (a, b, rm, ep) in pairs:
        assert abs(ep - np.sqrt(e14[a] * e14[b])) < 1e-8 and abs(rm - r14[a] - r14[b]) < 1e-8
    p["epsilon_14"] = [float(x) for x in e14]
    p["rmin_half_14"] = [float(x) for x in r14]
    return p

# ---------------------------------------------------------------- conformations
# Named backbone basins of alanine dipeptide (phi, psi in degrees). Each structure is
# minimized with harmonic restraints on phi/psi, then the restraints are removed.
# MD snapshots are NOT used: OpenMM MD trajectories were not reproducible between
# processes even with fixed seeds, and named basins are easier to discuss in class.
BASINS = {"C7eq": (-83, 74), "C5": (-155, 160), "alphaR": (-65, -40),
          "C7ax": (70, -70), "alphaL": (60, 45)}
# Distorted copies: seeded Gaussian displacement of every atom (Angstrom)
DISTORT = {"C7eq_noisy": ("C7eq", 0.05), "alphaR_noisy": ("alphaR", 0.05),
           "C7eq_strained": ("C7eq", 0.15)}

def conformations(system, top, positions, phi_atoms, psi_atoms):
    restrained = mm.System()
    restrained.__setstate__(system.__getstate__())        # deep copy
    rest = mm.CustomTorsionForce("0.5*kr*min(d, 2*pi-d)^2; d = abs(theta - t0); pi = 3.141592653589793")
    rest.addGlobalParameter("kr", 2000.0)                 # kJ/mol/rad^2
    rest.addPerTorsionParameter("t0")
    rest.addTorsion(*phi_atoms, [0.0]); rest.addTorsion(*psi_atoms, [0.0])
    rest.setForceGroup(31)
    restrained.addForce(rest)
    ctx = mm.Context(restrained, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    confs = {}
    for name, (phi, psi) in BASINS.items():
        ctx.setPositions(positions)
        rest.setTorsionParameters(0, *phi_atoms, [np.radians(phi)])
        rest.setTorsionParameters(1, *psi_atoms, [np.radians(psi)])
        rest.updateParametersInContext(ctx)
        ctx.setParameter("kr", 2000.0)
        mm.LocalEnergyMinimizer.minimize(ctx, 1e-4, 0)
        ctx.setParameter("kr", 0.0)                       # release restraints
        mm.LocalEnergyMinimizer.minimize(ctx, 1e-4, 0)
        confs[name] = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.angstrom)
    rng = np.random.default_rng(SEED)
    for name, (base, sigma) in DISTORT.items():
        confs[name] = confs[base] + rng.normal(0.0, sigma, confs[base].shape)
    return confs

def dihedral_deg(x, i, j, k, l):
    b0, b1, b2 = x[i] - x[j], x[k] - x[j], x[l] - x[k]
    b1n = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1n) * b1n; w = b2 - np.dot(b2, b1n) * b1n
    return np.degrees(np.arctan2(np.dot(np.cross(b1n, v), w), np.dot(v, w)))

def round_floats(obj, nd=6):
    """Remove unit-conversion noise (222.49999999999997 -> 222.5); the .prm values have <= 6 decimals."""
    if isinstance(obj, float):
        return round(obj, nd) + 0.0
    if isinstance(obj, (list, tuple)):
        return [round_floats(v, nd) for v in obj]
    if isinstance(obj, dict):
        return {k: round_floats(v, nd) for k, v in obj.items()}
    return obj

def main():
    ff, top, pos = build_single_residue()
    system, layout = build_system(ff, top)
    print("forces:", layout)
    cm = [f for f in system.getForces() if isinstance(f, mm.CMAPTorsionForce)][0]
    t = cm.getTorsionParameters(0)
    phi_atoms, psi_atoms = list(t[1:5]), list(t[5:9])
    confs = conformations(system, top, pos, phi_atoms, psi_atoms)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    names = list(confs)
    E = {k: [] for k in GROUPS + ["total"]}; F = {k: [] for k in GROUPS + ["total"]}
    X, PHI, PSI = [], [], []
    for c in names:
        x = confs[c]
        ctx.setPositions(x * u.angstrom)
        e, f = per_term(ctx)
        X.append(x); PHI.append(dihedral_deg(x, *phi_atoms)); PSI.append(dihedral_deg(x, *psi_atoms))
        for k in E:
            E[k].append(e[k]); F[k].append(f[k])
        assert abs(sum(e[k] for k in GROUPS) - e["total"]) < 1e-6
    np.savez_compressed(HERE / "ala2_reference.npz",
                        conformations=np.array(names), coords_angstrom=np.array(X),
                        phi_deg=np.array(PHI), psi_deg=np.array(PSI),
                        **{f"energy_{k}": np.array(v) for k, v in E.items()},
                        **{f"force_{k}": np.array(v) for k, v in F.items()},
                        openmm_version=mm.__version__,
                        force_field="charmm36_2024.xml (CHARMM36m, toppar_c36_jul24)",
                        energy_units="kJ/mol", force_units="kJ/mol/nm", coord_units="angstrom")
    params = export_parameters(system, top)
    params = round_floats(params)
    with open(HERE / "ala2_params.json", "w") as fh:
        json.dump(params, fh, indent=1)
    with open(HERE / "ala2.pdb", "w") as fh:
        app.PDBFile.writeFile(top, confs["C7eq"] * u.angstrom, fh)
    print(f"{'':14s}" + " ".join(f"{c:>13s}" for c in names))
    print(f"{'phi':14s}" + " ".join(f"{v:13.1f}" for v in PHI))
    print(f"{'psi':14s}" + " ".join(f"{v:13.1f}" for v in PSI))
    for k in GROUPS + ["total"]:
        print(f"{k:14s}" + " ".join(f"{v:13.3f}" for v in E[k]))

if __name__ == "__main__":
    main()
