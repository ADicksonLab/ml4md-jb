# Instructor check: the numpy reference implementation must match OpenMM term by term.
# Run from Week-02/instructor with the course environment (KMP_AFFINITY=disabled if OpenMP complains).
import sys; sys.path.insert(0, ".")
import json, numpy as np, ala2_numpy_reference as fn
p = json.load(open('../data/ala2_params.json')); ref = np.load('../data/ala2_reference.npz')
cm = fn.CMAP(p["cmap_grid"], -180)
terms = ["bond","urey_bradley","angle","dihedral","improper","cmap","lj","lj_14","coulomb","coulomb_14"]
worstE = {t: 0 for t in terms}; worstF = {t: 0 for t in terms}; worstFD = {t: 0 for t in terms}
for c, x in zip(ref["conformations"], ref["coords_angstrom"]):
    k = list(ref["conformations"]).index(c)
    res = fn.all_terms(x, p, cm)
    for t in terms:
        E, F = res[t]
        worstE[t] = max(worstE[t], abs(E * 4.184 - ref[f"energy_{t}"][k]))
        worstF[t] = max(worstF[t], np.abs(F * 41.84 - ref[f"force_{t}"][k]).max())
    if c in ("C7eq", "C7eq_strained"):   # finite-difference check of the analytic forces
        h = 1e-5
        for t in terms:
            F = res[t][1]; fd = np.zeros_like(x)
            for a in range(len(x)):
                for d in range(3):
                    xp = x.copy(); xp[a, d] += h; xm = x.copy(); xm[a, d] -= h
                    fd[a, d] = -(fn.all_terms(xp, p, cm)[t][0] - fn.all_terms(xm, p, cm)[t][0]) / (2 * h)
            worstFD[t] = max(worstFD[t], np.abs(fd - F).max() * 41.84)
print(f"{'term':13s} {'max|dE| kJ/mol':>15s} {'max|dF| kJ/mol/nm':>18s} {'FD vs analytic':>15s}")
for t in terms: print(f"{t:13s} {worstE[t]:15.2e} {worstF[t]:18.2e} {worstFD[t]:15.2e}")
tot = [sum(fn.all_terms(x, p, cm)[t][0] for t in terms) * 4.184 - e for x, e in zip(ref["coords_angstrom"], ref["energy_total"])]
print("total max |dE|", max(map(abs, tot)))
