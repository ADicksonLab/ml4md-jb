"""
celllist_reference.py -- INSTRUCTOR REFERENCE SOLUTION for the Week 3 take-home.

*** DO NOT PUBLISH TO STUDENTS (exclude from the Jupyter Book and the student repo). ***

O(N) Lennard-Jones energy, forces and virial with a cell list, vectorized with
numpy. Same contract as argon_md.lj_energy_forces:

    U, F, W = lj_energy_forces_celllist(pos, L, rc=2.5, shift=True)

All quantities are in reduced LJ units (sigma = epsilon = m = kB = 1).

Algorithm
---------
1. Wrap positions into [0, L) (trajectories are stored unwrapped).
2. Split the box into n_c x n_c x n_c cells with edge L / n_c >= rc,
   n_c = floor(L / rc). An atom's partners within rc are then all in its own
   cell or one of the 26 cells around it.
3. Sort atoms by cell. For the home cell and 13 "forward" neighbour offsets
   (half of the 26, so that each pair of cells is visited once), list every
   candidate pair (i, j) with i in the home cell and j in the neighbour cell.
   Inside the home cell keep only i < j.
4. Minimum-image displacements, keep r^2 < rc^2, and evaluate LJ exactly as
   argon_md.lj_energy_forces does.

Edge cases
----------
* n_c = 3: every cell is a neighbour of every other cell. With the 13 forward
  offsets each pair of distinct cells is still visited exactly once, because
  the offsets -1 and +1 lead to different cells (c - 1 and c + 1 mod 3).
* n_c < 3 (L < 3 rc, e.g. N = 256 at rho* = 0.8): the offsets -1 and +1 lead to
  the SAME cell, so pairs would be double counted. We fall back to the O(N^2)
  all-pairs code, which is fast at such small N anyway.
"""
import numpy as np

import argon_md as md

# 13 forward neighbour offsets: one of each (+o, -o) pair, chosen lexicographically positive
_FORWARD_OFFSETS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
                             if (a, b, c) > (0, 0, 0)])
assert len(_FORWARD_OFFSETS) == 13


def build_cells(pos, L, rc):
    """
    Assign atoms to cells.

    Returns
    -------
    n_c    : int, cells per box edge
    order  : (N,) atom indices sorted by cell
    start  : (n_c^3,) index into `order` where each cell's atoms begin
    count  : (n_c^3,) number of atoms in each cell
    wrapped: (N, 3) positions wrapped into [0, L)
    """
    n_c = int(np.floor(L / rc))
    wrapped = md.wrap(pos, L)
    # % n_c guards against round-off putting an atom at exactly x = L into cell n_c
    ijk = np.floor(wrapped * (n_c / L)).astype(np.int64) % n_c
    cell = (ijk[:, 0] * n_c + ijk[:, 1]) * n_c + ijk[:, 2]
    order = np.argsort(cell, kind="stable")
    count = np.bincount(cell, minlength=n_c ** 3)
    start = np.concatenate(([0], np.cumsum(count)[:-1]))
    return n_c, order, start, count, wrapped


def _pairs_between(home, nbr, start, count, order):
    """
    All (i, j) with i in cell home[k] and j in cell nbr[k], for every k, vectorized.

    For cell pair k there are a_k * b_k candidates; the local index q = 0..a_k b_k - 1
    maps to i = q // b_k, j = q % b_k.
    """
    a, b = count[home], count[nbr]
    n_pairs = a * b
    keep = n_pairs > 0
    home, nbr, a, b, n_pairs = home[keep], nbr[keep], a[keep], b[keep], n_pairs[keep]
    total = int(n_pairs.sum())
    k = np.repeat(np.arange(len(home)), n_pairs)
    first = np.concatenate(([0], np.cumsum(n_pairs)[:-1]))
    q = np.arange(total) - first[k]
    bk = b[k]
    i = order[start[home][k] + q // bk]
    j = order[start[nbr][k] + q % bk]
    return i, j


def candidate_pairs(pos, L, rc):
    """Candidate pairs (i, j), each unordered pair at most once, plus wrapped positions."""
    n_c, order, start, count, wrapped = build_cells(pos, L, rc)
    cells = np.arange(n_c ** 3)
    cx, cy, cz = cells // (n_c * n_c), (cells // n_c) % n_c, cells % n_c

    # home cell with itself: keep i < j (by position in the sorted list)
    i, j = _pairs_between(cells, cells, start, count, order)
    same = i < j
    I, J = [i[same]], [j[same]]
    for ox, oy, oz in _FORWARD_OFFSETS:
        nbr = (((cx + ox) % n_c) * n_c + (cy + oy) % n_c) * n_c + (cz + oz) % n_c
        i, j = _pairs_between(cells, nbr, start, count, order)
        I.append(i)
        J.append(j)
    return np.concatenate(I), np.concatenate(J), wrapped


def lj_energy_forces_celllist(pos, L, rc=2.5, shift=True):
    """
    Total LJ potential energy, forces and virial with a cell list (O(N)).

    Same arguments and return values as argon_md.lj_energy_forces:
    U (float, epsilon), F ((N, 3), epsilon/sigma), W (float, virial sum r_ij . f_ij).
    """
    if rc is None or rc > L / 2:
        raise ValueError(f"cell list needs a cutoff rc <= L/2 (rc = {rc}, L/2 = {L/2:.3f})")
    pos = np.asarray(pos, dtype=float)
    N = len(pos)
    if np.floor(L / rc) < 3:                             # neighbour cells would coincide
        return md.lj_energy_forces(pos, L, rc=rc, shift=shift)

    i, j, wrapped = candidate_pairs(pos, L, rc)
    dr = md.minimum_image(wrapped[i] - wrapped[j], L)
    r2 = np.einsum("ij,ij->i", dr, dr)
    keep = r2 < rc * rc
    i, j, dr, r2 = i[keep], j[keep], dr[keep], r2[keep]

    inv2 = 1.0 / r2
    inv6 = inv2 ** 3
    U = np.sum(4.0 * (inv6 ** 2 - inv6))
    if shift:
        U -= len(r2) * 4.0 * (rc ** -12 - rc ** -6)
    fmag_over_r = 24.0 * (2.0 * inv6 ** 2 - inv6) * inv2
    fij = fmag_over_r[:, None] * dr
    F = np.empty((N, 3))
    for d in range(3):                                   # bincount is much faster than np.add.at
        F[:, d] = np.bincount(i, fij[:, d], minlength=N) - np.bincount(j, fij[:, d], minlength=N)
    W = np.sum(fmag_over_r * r2)
    return U, F, W
