"""Build the Week 5 aq15 arrays from the 2022 PDB archive.

Run once (instructor side), from the Week-05 directory, in the course environment:

    python instructor/build_w5_data.py

Inputs (read directly from the 2022 material on the main branch with `git show`, so the
raw files with all 8000 labels are not duplicated in Week-05):
    main:Week-03/aq15_pdbs.tgz              8000 conformations of (AAQAA)3, PDB format
    main:Week-03/aq15.{rgyr,sasa,pb,gb}.dat  index (1-based) and target value

Outputs:
    data/aq15_w5.npz                 student data set: train/val frames only
    data/aq15_leaderboard_inputs.npz hidden-test inputs: rotated, translated, shuffled, no labels
    instructor/aq15_leaderboard_labels.npz   hidden-test labels (copy to the research space only;
                                             do NOT publish in the student book)

What the system is
------------------
`aq15` is the 15-residue peptide (AAQAA)3, sequence AAQAAAAQAAAAQAA, with CHARMM
N-terminal acetyl (CAY/CY atoms) and C-terminal caps; 180 atoms including hydrogens,
91 heavy atoms. (The 2022 lab text called it "AAQAA_5"; that is incorrect.)
The 8000 conformations are ordered in simulation time: block averages of Rg drift from
1.06 to 0.91 nm, and the helix content jumps at frame 4000, consistent with two runs of
4000 frames. How the conformations were generated is not documented in the 2022 material.

Targets (units)
---------------
rgyr : C-alpha radius of gyration, nm (recomputes exactly with mdtraj.compute_rg)
sasa : solvent-accessible surface area as provided, nm^2; method not documented
       (it equals 0.646 x the mdtraj Shrake-Rupley heavy-atom SASA, SD of the ratio 0.005)
pb   : Poisson-Boltzmann electrostatic solvation free energy, kcal/mol
gb   : Generalized Born electrostatic solvation free energy, kcal/mol (physics baseline for pb)
"""
import io
import os
import subprocess
import tarfile
import tempfile

import mdtraj as md
import numpy as np

BLOCK = 200            # frames per block for the leakage-aware split
SEED = 961             # fixed so the split is reproducible
FRACTIONS = (0.70, 0.15, 0.15)   # train, validation, hidden test (by blocks)
TARGETS = ["rgyr", "sasa", "pb", "gb"]


def from_main(path):
    """Bytes of a file on the main branch (2022 material)."""
    return subprocess.run(["git", "show", f"main:{path}"], check=True,
                          capture_output=True).stdout


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    week = os.path.dirname(here)
    data = os.path.join(week, "data")

    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(from_main("Week-03/aq15_pdbs.tgz"))) as tf:
            tf.extractall(tmp, filter="data")
        files = [os.path.join(tmp, "aq15_pdbs", f"aq15.{n}.pdb") for n in range(1, 8001)]
        traj = md.load(files)

    n_frames = traj.n_frames
    top = traj.topology
    ca = top.select("name CA")
    heavy = top.select("not element H")

    # Coordinates in Angstrom (mdtraj stores nm).
    xyz_ca = (traj.xyz[:, ca, :] * 10.0).astype(np.float32)
    xyz_heavy = (traj.xyz[:, heavy, :] * 10.0).astype(np.float32)

    res_names = np.array([top.atom(i).residue.name for i in ca])
    heavy_element = np.array([top.atom(i).element.symbol for i in heavy])
    heavy_name = np.array([top.atom(i).name for i in heavy])
    heavy_resid = np.array([top.atom(i).residue.index for i in heavy])

    y = {}
    for k in TARGETS:
        arr = np.loadtxt(io.BytesIO(from_main(f"Week-03/aq15.{k}.dat")))
        assert np.array_equal(arr[:, 0], np.arange(1, n_frames + 1))
        y[k] = arr[:, 1].astype(np.float32)

    # Leakage-aware split: contiguous blocks of BLOCK frames, blocks assigned at random.
    n_blocks = n_frames // BLOCK
    block_id = np.arange(n_frames) // BLOCK
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n_blocks)
    n_tr = int(round(FRACTIONS[0] * n_blocks))
    n_va = int(round(FRACTIONS[1] * n_blocks))
    split_of_block = np.empty(n_blocks, dtype="<U5")
    split_of_block[order[:n_tr]] = "train"
    split_of_block[order[n_tr:n_tr + n_va]] = "val"
    split_of_block[order[n_tr + n_va:]] = "test"
    split = split_of_block[block_id]

    keep = split != "test"
    np.savez_compressed(
        os.path.join(data, "aq15_w5.npz"),
        frame=np.arange(1, n_frames + 1)[keep],      # 1-based index into the 2022 files
        block=block_id[keep],
        split=split[keep],
        xyz_ca=xyz_ca[keep],                        # (N, 15, 3), Angstrom
        xyz_heavy=xyz_heavy[keep],                  # (N, 91, 3), Angstrom
        res_names=res_names,                        # (15,)
        heavy_element=heavy_element, heavy_name=heavy_name, heavy_resid=heavy_resid,
        **{k: v[keep] for k, v in y.items()},
    )

    # Hidden test: random rotation + translation per structure, shuffled order, new IDs.
    test_idx = np.where(split == "test")[0]
    perm = rng.permutation(len(test_idx))
    test_idx = test_idx[perm]
    q = rng.normal(size=(len(test_idx), 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rot = quat_to_matrix(q)
    shift = rng.uniform(-20.0, 20.0, size=(len(test_idx), 1, 3))
    ca_t = np.einsum("nij,naj->nai", rot, xyz_ca[test_idx]) + shift
    hv_t = np.einsum("nij,naj->nai", rot, xyz_heavy[test_idx]) + shift
    ids = np.array([f"LB{i:04d}" for i in range(len(test_idx))])
    np.savez_compressed(
        os.path.join(data, "aq15_leaderboard_inputs.npz"),
        id=ids, xyz_ca=ca_t.astype(np.float32), xyz_heavy=hv_t.astype(np.float32),
        res_names=res_names, heavy_element=heavy_element, heavy_name=heavy_name,
        heavy_resid=heavy_resid,
    )
    np.savez_compressed(
        os.path.join(here, "aq15_leaderboard_labels.npz"),
        id=ids, frame=test_idx + 1, **{k: v[test_idx] for k, v in y.items()},
    )
    for s in ("train", "val", "test"):
        print(f"{s:5s}: {np.sum(split == s):5d} frames, "
              f"PB mean {y['pb'][split == s].mean():8.2f} kcal/mol")


def quat_to_matrix(q):
    """Unit quaternions (N, 4) -> rotation matrices (N, 3, 3)."""
    w, x, yq, z = q.T
    return np.stack([
        np.stack([1 - 2 * (yq**2 + z**2), 2 * (x * yq - z * w), 2 * (x * z + yq * w)], -1),
        np.stack([2 * (x * yq + z * w), 1 - 2 * (x**2 + z**2), 2 * (yq * z - x * w)], -1),
        np.stack([2 * (x * z - yq * w), 2 * (yq * z + x * w), 1 - 2 * (x**2 + yq**2)], -1),
    ], axis=1)


if __name__ == "__main__":
    main()
