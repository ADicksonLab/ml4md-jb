#!/usr/bin/env python
"""
assemble_phase_map.py -- collect the class results and draw the LJ argon phase map.

Two ways to feed it (use whichever the class used on lab day):

1. A filled results sheet (Google Sheet / OneDrive Excel exported as CSV) with
   the columns of phase_map_results_template.csv, one row per team-cell:

       python assemble_phase_map.py --sheet class_results.csv

2. A directory of run summaries (*.json written by run_argon_cell.py), searched
   recursively, e.g. the shared course folder where every team copied theirs:

       python assemble_phase_map.py --json-dir /mnt/research/BMB_961_SS27_001/week03/results

   In this mode the phase calls are made here, with the instructor rule
   (`phase_call` below), so the map shows what the data say, not what teams wrote.
   Calls: solid, arrested (did not crystallize but does not diffuse), liquid, gas,
   supercritical, liquid-vapour, solid-vapour.

Outputs (prefix set with --out, default "phase_map"):
    <out>.png              two panels: (a) reduced units, (b) argon units (K, g/cm^3)
    <out>_calls.csv        --json-dir only: one row per cell and starting structure

Units: reduced LJ units (sigma = epsilon = m = k_B = 1) for T*, rho*, D*;
argon conversions (sigma 3.405 A, epsilon/k_B 119.8 K, m 39.948 Da) come from argon_md.

Literature references drawn on the map
--------------------------------------
* Full LJ solid-liquid coexistence (Mastny & de Pablo, J. Chem. Phys. 127, 104504 (2007)),
  fits with b = 1/T*, valid for T* >= 0.694:
      rho_solid  = b^(-1/4) [0.908629 - 0.041510 b + 0.514632 b^2 - 0.708590 b^3 + 0.428351 b^4 - 0.095229 b^5]
      rho_liquid = b^(-1/4) [0.90735  - 0.27120 b  + 0.91784 b^2  - 1.16270 b^3  + 0.68012 b^4  - 0.15284 b^5]
  At T* = 0.694 these give 0.961 (solid) and 0.845 (liquid), the published triple-point densities.
* Full LJ triple point T* = 0.694 (liquid 0.845, solid 0.961).
* Truncated-and-shifted LJ with rc = 2.5 sigma (LJTS, what our simulations sample):
  critical temperature T* ~ 1.086 and triple point T* ~ 0.62 (approximate literature values).
* Experimental argon triple point 83.8 K (T* = 0.70 with epsilon/k_B = 119.8 K).
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # find argon_md.py next to this file
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import argon_md as md

# ---------------------------------------------------------------------------
# Reference numbers (reduced units unless stated)
# ---------------------------------------------------------------------------
LJ_TRIPLE_T = 0.694
LJ_TRIPLE_RHO_LIQUID = 0.845
LJ_TRIPLE_RHO_SOLID = 0.961
LJTS_TC = 1.086            # rc = 2.5 sigma, truncated and shifted
LJTS_TRIPLE_T = 0.62       # rc = 2.5 sigma, approximate
ARGON_TRIPLE_K = 83.8      # experiment

# Instructor phase-call thresholds (see phase_call)
D_SOLID = 0.01             # sigma^2/tau: below this, atoms do not diffuse on the 200 tau run
GMIN_SOLID = 0.3           # g_min1 below this: well-separated shells (crystal); diagnostic only, see phase_call
DU_ARRESTED = 0.15         # epsilon/atom: liquid-start "solid" this much above the fcc start = not crystallized
CV_TWO_PHASE = 1.5         # density_cv above this: the box has dense and dilute regions
RHO_GAS = 0.1
RHO_DOME = (0.1, 0.7)      # densities where a fluid under tension (P < 0) below Tc is inside the liquid-vapour dome

PHASES = ["solid", "arrested", "liquid", "gas", "supercritical", "liquid-vapour", "solid-vapour", "unclear"]
PHASE_COLOR = {"solid": "#0072B2", "arrested": "#444444", "liquid": "#009E73", "gas": "#E69F00",
               "supercritical": "#CC79A7", "liquid-vapour": "#D55E00",
               "solid-vapour": "#56B4E9", "unclear": "#BBBBBB"}
PHASE_MARKER = {"solid": "s", "arrested": "P", "liquid": "o", "gas": "v", "supercritical": "D",
                "liquid-vapour": "h", "solid-vapour": "p", "unclear": "X"}
PHASE_LABEL = {"solid": "Solid (fcc)", "arrested": "Arrested (glass or defective solid)", "liquid": "Liquid", "gas": "Gas",
               "supercritical": "Supercritical fluid", "liquid-vapour": "Liquid + vapour",
               "solid-vapour": "Solid + vapour", "unclear": "Unclear or missing"}

SHEET_COLUMNS = ["team", "cell", "T", "rho", "T_K", "rho_g_cm3",
                 "phase_call_fcc", "phase_call_liquid",
                 "D_fcc", "D_err_fcc", "D_replica_err_fcc",
                 "D_liquid", "D_err_liquid", "D_replica_err_liquid",
                 "g_peak_fcc", "g_peak_liquid", "notes"]


# ---------------------------------------------------------------------------
# Literature lines
# ---------------------------------------------------------------------------
def lj_solid_density(T):
    """Full-LJ density of the solid at solid-liquid coexistence (melting line), Mastny & de Pablo 2007."""
    b = 1.0 / np.asarray(T, dtype=float)
    return b ** -0.25 * (0.908629 - 0.041510 * b + 0.514632 * b**2 - 0.708590 * b**3
                         + 0.428351 * b**4 - 0.095229 * b**5)


def lj_liquid_density(T):
    """Full-LJ density of the liquid at solid-liquid coexistence (freezing line), Mastny & de Pablo 2007."""
    b = 1.0 / np.asarray(T, dtype=float)
    return b ** -0.25 * (0.90735 - 0.27120 * b + 0.91784 * b**2 - 1.16270 * b**3
                         + 0.68012 * b**4 - 0.15284 * b**5)


# ---------------------------------------------------------------------------
# Phase calls
# ---------------------------------------------------------------------------
def phase_call(T, rho, D, g_min1, density_cv, P=None, dU_vs_fcc=None, start=None):
    """
    Instructor phase-call rule (reduced units), refined on the 150 reference runs.

    1. Two-phase if the box has separated into dense and dilute regions:
       density_cv > 1.5, OR (T < 1.086, 0.1 < rho < 0.7 and P < 0): a fluid under
       tension inside the liquid-vapour dome that a 256-atom box cannot visibly split.
       Labelled solid-vapour if D < 0.01, else liquid-vapour.
    2. Solid-like if D < 0.01 sigma^2/tau (no diffusion over the run). g_min1 is NOT
       required: hot crystals (T* >= 0.9) have g_min1 = 0.34-0.44 from thermal broadening.
       If this run started from the liquid and its potential energy per atom is more than
       0.15 epsilon above the fcc start of the same cell (dU_vs_fcc), it did not crystallize:
       'arrested' (glass or defective solid). An fcc start that does not diffuse is a (possibly
       superheated) crystal: 'solid'. If neither the start nor dU_vs_fcc is known, g_min1 < 0.3
       decides between 'solid' and 'arrested'.
    3. Otherwise a homogeneous fluid: 'supercritical' if T > 1.086 (LJTS critical
       temperature), else 'gas' if rho <= 0.1, else 'liquid'.
    """
    in_dome = (T < LJTS_TC) and (RHO_DOME[0] < rho < RHO_DOME[1]) and (P is not None) and (P < 0)
    if density_cv > CV_TWO_PHASE or in_dome:
        return "solid-vapour" if D < D_SOLID else "liquid-vapour"
    if D < D_SOLID:
        if start == "fcc":
            return "solid"
        if dU_vs_fcc is not None:
            return "arrested" if dU_vs_fcc > DU_ARRESTED else "solid"
        return "solid" if g_min1 < GMIN_SOLID else "arrested"
    if T > LJTS_TC:
        return "supercritical"
    return "gas" if rho <= RHO_GAS else "liquid"


def borderline_reasons(T, rho, D, g_min1, density_cv, P=None, seed_calls=()):
    """List of reasons why a call is close to a threshold (empty = clear call)."""
    why = []
    if 0.5 * D_SOLID <= D <= 2.0 * D_SOLID:
        why.append(f"D={D:.4f} within 2x of {D_SOLID}")
    if D < D_SOLID and g_min1 >= GMIN_SOLID:
        why.append(f"non-diffusive but g_min1={g_min1:.2f} >= {GMIN_SOLID} (hot or defective crystal, or glass)")
    if 1.1 <= density_cv <= 2.0:
        why.append(f"density_cv={density_cv:.2f} near {CV_TWO_PHASE}")
    if P is not None and T < LJTS_TC and RHO_DOME[0] < rho < RHO_DOME[1] and P < 0 and density_cv <= CV_TWO_PHASE:
        why.append(f"P={P:.3f} < 0: two-phase by tension, weak separation (finite size)")
    if abs(T - LJTS_TC) < 0.06:
        why.append("T* near LJTS Tc")
    if len(set(seed_calls)) > 1:
        why.append("seeds disagree: " + "/".join(seed_calls))
    return why


def normalise_call(text):
    """Map free-text calls from the sheet onto the PHASES vocabulary."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return "unclear"
    t = str(text).strip().lower().replace("vapor", "vapour").replace("_", "-").replace("+", "-")
    t = " ".join(t.split())
    table = {"solid": "solid", "crystal": "solid", "fcc": "solid", "solid (fcc)": "solid",
             "arrested": "arrested", "glass": "arrested", "glassy": "arrested", "amorphous": "arrested",
             "amorphous solid": "arrested", "defective solid": "arrested",
             "liquid": "liquid", "gas": "gas", "vapour": "gas",
             "supercritical": "supercritical", "supercritical fluid": "supercritical",
             "fluid": "supercritical", "liquid-like supercritical fluid": "supercritical",
             "liquid-vapour": "liquid-vapour", "liquid - vapour": "liquid-vapour",
             "two-phase": "liquid-vapour", "two phase": "liquid-vapour", "coexistence": "liquid-vapour",
             "solid-vapour": "solid-vapour", "solid - vapour": "solid-vapour"}
    return table.get(t, "unclear")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_runs(json_dir):
    """One row per run (*.json below json_dir), with the team taken from the sub-folder name."""
    rows = []
    for fn in sorted(glob.glob(os.path.join(json_dir, "**", "*.json"), recursive=True)):
        with open(fn) as fh:
            s = json.load(fh)
        if "D" not in s or "start" not in s:
            continue
        rel = os.path.relpath(os.path.dirname(fn), json_dir)
        rows.append({"team": "" if rel == "." else rel, "cell": s.get("cell"),
                     "T": s["T_reduced"], "rho": s["rho_reduced"], "start": s["start"], "seed": s["seed"],
                     "D": s["D"], "D_err": s["D_err"], "g_peak": s["g_peak"], "g_min1": s["g_min1"],
                     "density_cv": s["density_cv"], "U_per_atom": s["U_per_atom"], "P": s["P"],
                     "file": fn})
    runs = pd.DataFrame(rows)
    if len(runs):
        # potential energy relative to the mean fcc start of the same cell (and team)
        keys = ["team", "cell"]
        fcc_U = runs[runs["start"] == "fcc"].groupby(keys)["U_per_atom"].mean()
        ref = [fcc_U.get((r.team, r.cell), np.nan) for r in runs.itertuples()]
        runs["dU_vs_fcc"] = np.where(runs["start"] == "liquid", runs["U_per_atom"] - np.array(ref), np.nan)
        runs["seed_call"] = [phase_call(r.T, r.rho, r.D, r.g_min1, r.density_cv, r.P, _num(r.dU_vs_fcc), r.start)
                             for r in runs.itertuples()]
    return runs


def _num(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def summarize_starts(runs):
    """
    Combine the seeds of each (cell, start).

    D               mean of the seed values of D
    D_err           block-averaging error of that mean: sqrt(sum of seed D_err^2) / n_seeds
    D_replica_err   replica error: std of the seed values / sqrt(n_seeds)
    g_min1, density_cv, g_peak: seed means; the call uses these means.
    """
    out = []
    keys = ["team", "cell", "T", "rho", "start"] if "team" in runs else ["cell", "T", "rho", "start"]
    for key, grp in runs.groupby(keys, sort=True):
        rec = dict(zip(keys, key))
        n = len(grp)
        D = grp["D"].mean()
        rec.update(n_seeds=n, D=D,
                   D_err=float(np.sqrt((grp["D_err"] ** 2).sum()) / n),
                   D_replica_err=float(grp["D"].std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
                   g_peak=grp["g_peak"].mean(), g_min1=grp["g_min1"].mean(),
                   density_cv=grp["density_cv"].mean(),
                   U_per_atom=grp["U_per_atom"].mean(), P=grp["P"].mean(),
                   dU_vs_fcc=grp["dU_vs_fcc"].mean() if "dU_vs_fcc" in grp else np.nan)
        seed_calls = tuple(grp.sort_values("seed")["seed_call"])
        rec["call"] = phase_call(rec["T"], rec["rho"], D, rec["g_min1"], rec["density_cv"], rec["P"],
                                 _num(rec["dU_vs_fcc"]), rec["start"])
        rec["seed_calls"] = "/".join(seed_calls)
        rec["borderline"] = "; ".join(borderline_reasons(rec["T"], rec["rho"], D, rec["g_min1"],
                                                          rec["density_cv"], rec["P"], seed_calls))
        out.append(rec)
    return pd.DataFrame(out)


def starts_to_sheet(starts):
    """Turn the per-start summary into sheet rows (one per team-cell), the template layout."""
    rows = []
    keys = ["team", "cell"] if "team" in starts else ["cell"]
    for key, grp in starts.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        first = grp.iloc[0]
        row = dict(zip(keys, key))
        row.update(T=first["T"], rho=first["rho"], T_K=round(float(md.to_kelvin(first["T"])), 1),
                   rho_g_cm3=round(float(md.to_g_per_cm3(first["rho"])), 3))
        notes = []
        for start in ("fcc", "liquid"):
            sel = grp[grp["start"] == start]
            if len(sel) == 0:
                row[f"phase_call_{start}"] = ""
                continue
            s = sel.iloc[0]
            row[f"phase_call_{start}"] = s["call"]
            row[f"D_{start}"] = s["D"]
            row[f"D_err_{start}"] = s["D_err"]
            row[f"D_replica_err_{start}"] = s["D_replica_err"]
            row[f"g_peak_{start}"] = s["g_peak"]
            if s["borderline"]:
                notes.append(f"{start}: {s['borderline']}")
        row["notes"] = " | ".join(notes)
        rows.append(row)
    return pd.DataFrame(rows, columns=SHEET_COLUMNS)


def read_sheet(path, grid=None):
    """Read a filled class sheet (CSV); fill T/rho from the grid file when a team left them blank."""
    sheet = pd.read_csv(path, dtype={"team": str, "cell": str})
    sheet.columns = [c.strip() for c in sheet.columns]
    sheet["cell"] = sheet["cell"].str.strip().str.upper()
    if grid is not None and os.path.exists(grid):
        g = pd.read_csv(grid).set_index("cell")
        for col in ("T", "rho"):
            if col not in sheet:
                sheet[col] = np.nan
            sheet[col] = sheet[col].fillna(sheet["cell"].map(g[col]))
    for col in ("phase_call_fcc", "phase_call_liquid"):
        sheet[col] = [normalise_call(x) for x in sheet.get(col, [None] * len(sheet))]
    return sheet.dropna(subset=["T", "rho"])


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
def _draw_references(ax, real_units):
    """Literature lines in reduced units (real_units=False) or K and g/cm^3 (True)."""
    fx = (lambda r: md.to_g_per_cm3(np.asarray(r))) if real_units else (lambda r: np.asarray(r))
    fy = (lambda t: md.to_kelvin(np.asarray(t))) if real_units else (lambda t: np.asarray(t))
    T = np.linspace(LJ_TRIPLE_T, 2.0, 200)
    ax.fill_betweenx(fy(T), fx(lj_liquid_density(T)), fx(lj_solid_density(T)), color="0.88", lw=0)
    ax.plot(fx(lj_liquid_density(T)), fy(T), color="k", lw=1.5)
    ax.plot(fx(lj_solid_density(T)), fy(T), color="k", lw=1.5, ls="--")
    ax.plot(fx([LJ_TRIPLE_RHO_LIQUID, LJ_TRIPLE_RHO_SOLID]), fy([LJ_TRIPLE_T] * 2), color="k", lw=1.5,
            marker="|", ms=10)
    ax.axhline(fy(LJTS_TC), color="#CC79A7", ls=(0, (5, 3)), lw=1.3)
    ax.axhline(fy(LJTS_TRIPLE_T), color="0.4", ls=":", lw=1.5)
    t_ar = ARGON_TRIPLE_K if real_units else float(md.from_kelvin(ARGON_TRIPLE_K))
    ax.axhline(t_ar, color="#D55E00", ls="-.", lw=1.3)


def reference_legend_handles():
    return [Line2D([], [], color="k", lw=1.5, label="Full LJ freezing line (liquid side)"),
            Line2D([], [], color="k", lw=1.5, ls="--", label="Full LJ melting line (solid side)"),
            Line2D([], [], color="k", lw=1.5, marker="|", ms=10, label="Full LJ triple point, T* = 0.694"),
            Line2D([], [], color="#CC79A7", ls=(0, (5, 3)), lw=1.3,
                   label="LJTS (rc = 2.5σ) critical temperature, T* ≈ 1.086"),
            Line2D([], [], color="0.4", ls=":", lw=1.5, label="LJTS (rc = 2.5σ) triple point, T* ≈ 0.62"),
            Line2D([], [], color="#D55E00", ls="-.", lw=1.3, label="Argon triple point, experiment (83.8 K)")]


def _draw_cells(ax, table, real_units, ms=13):
    """One marker per team-cell; split left/right (fcc/liquid start) when the two calls differ."""
    fx = (lambda r: float(md.to_g_per_cm3(r))) if real_units else float
    fy = (lambda t: float(md.to_kelvin(t))) if real_units else float
    dx = 0.012 * (float(md.to_g_per_cm3(1.0)) if real_units else 1.0)
    for (T, rho), grp in table.groupby(["T", "rho"]):
        offsets = (np.arange(len(grp)) - (len(grp) - 1) / 2) * 2.2 * dx
        for off, row in zip(offsets, grp.itertuples()):
            a, b = row.phase_call_fcc, row.phase_call_liquid
            x, y = fx(rho) + off, fy(T)
            if a == b:
                ax.plot(x, y, ls="none", marker=PHASE_MARKER[a], ms=ms, mfc=PHASE_COLOR[a],
                        mec="k", mew=0.8, zorder=5)
            else:
                ax.plot(x, y, ls="none", marker="o", ms=ms + 1, fillstyle="left", mfc=PHASE_COLOR[a],
                        mfcalt=PHASE_COLOR[b], mec="k", mew=1.6, zorder=5)


def plot_phase_map(table, grid=None):
    """
    table: one row per team-cell with T, rho, phase_call_fcc, phase_call_liquid
    (the sheet layout). Returns the figure with (a) reduced units and (b) argon units.
    """
    table = table.copy()
    for col in ("phase_call_fcc", "phase_call_liquid"):
        table[col] = [normalise_call(x) for x in table[col]]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4))
    if grid is not None and os.path.exists(grid):
        g = pd.read_csv(grid)
        for ax, real in zip(axes, (False, True)):
            xs = md.to_g_per_cm3(g["rho"].to_numpy()) if real else g["rho"]
            ys = md.to_kelvin(g["T"].to_numpy()) if real else g["T"]
            ax.plot(xs, ys, ls="none", marker="+", color="0.6", ms=9, zorder=2)
    for ax, real in zip(axes, (False, True)):
        _draw_references(ax, real)
        _draw_cells(ax, table, real)
    axes[0].set_xlabel("Density, ρ* (reduced units)")
    axes[0].set_ylabel("Temperature, T* (reduced units)")
    axes[1].set_xlabel("Density (g/cm³)")
    axes[1].set_ylabel("Temperature (K)")
    axes[0].set_xlim(-0.02, 1.2)
    axes[0].set_ylim(0.5, 1.75)
    axes[1].set_xlim(*md.to_g_per_cm3(np.array(axes[0].get_xlim())))
    axes[1].set_ylim(*md.to_kelvin(np.array(axes[0].get_ylim())))
    for ax, letter in zip(axes, "ab"):
        try:
            from course_style import panel_letter
            panel_letter(ax, letter)
        except ImportError:
            ax.set_title(letter, loc="left", fontweight="bold")

    present = [p for p in PHASES if p in set(table["phase_call_fcc"]) | set(table["phase_call_liquid"])]
    phase_handles = [Line2D([], [], ls="none", marker=PHASE_MARKER[p], ms=11, mfc=PHASE_COLOR[p], mec="k",
                            label=PHASE_LABEL[p]) for p in present]
    if (table["phase_call_fcc"] != table["phase_call_liquid"]).any():
        phase_handles.append(Line2D([], [], ls="none", marker="o", ms=12, fillstyle="left", mfc="w",
                                    mfcalt="0.5", mec="k", mew=1.6,
                                    label="Starts disagree (left: fcc, right: liquid)"))
    if grid is not None:
        phase_handles.append(Line2D([], [], ls="none", marker="+", color="0.6", ms=9, label="Grid cell"))
    phase_handles.append(matplotlib.patches.Patch(color="0.88", label="Full LJ solid-liquid coexistence"))
    fig.legend(handles=phase_handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=11)
    fig.legend(handles=reference_legend_handles(), loc="upper center",
               bbox_to_anchor=(0.5, -0.03 - 0.045 * int(np.ceil(len(phase_handles) / 3))), ncol=2, fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--sheet", help="filled class sheet (CSV, template columns)")
    src.add_argument("--json-dir", help="directory searched recursively for run_argon_cell.py *.json")
    p.add_argument("--grid", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "grid_cells.csv"))
    p.add_argument("--out", default="phase_map", help="output prefix")
    args = p.parse_args(argv)

    try:
        import course_style
        course_style.apply_course_style()
    except ImportError:
        pass

    if args.sheet:
        table = read_sheet(args.sheet, args.grid)
    else:
        runs = load_runs(args.json_dir)
        if len(runs) == 0:
            sys.exit(f"no run summaries (*.json) found below {args.json_dir}")
        starts = summarize_starts(runs)
        starts.to_csv(args.out + "_calls.csv", index=False, float_format="%.5g")
        table = starts_to_sheet(starts)
        table.to_csv(args.out + "_sheet.csv", index=False, float_format="%.5g")
        print(f"{len(runs)} runs, {starts['cell'].nunique()} cells -> {args.out}_calls.csv, {args.out}_sheet.csv")
    fig = plot_phase_map(table, args.grid)
    fig.savefig(args.out + ".png")
    print(f"phase map -> {args.out}.png ({len(table)} team-cells)")


if __name__ == "__main__":
    main()
