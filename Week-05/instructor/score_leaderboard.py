"""Score Week 5 PB-solvation leaderboard submissions.

Each team submits a CSV with columns `id,pb_pred` (kcal/mol), one row per structure in
data/aq15_leaderboard_inputs.npz. Usage (instructor side):

    python score_leaderboard.py LABELS.npz team1.csv [team2.csv ...]

LABELS.npz is instructor/aq15_leaderboard_labels.npz (kept in the research space, not in git).
Reports RMSE and MAE in kcal/mol, Pearson r, and the GB physics baseline on the same structures.
"""
import sys

import numpy as np


def score(y, p):
    err = p - y
    return np.sqrt(np.mean(err**2)), np.mean(np.abs(err)), np.corrcoef(y, p)[0, 1]


def main(labels_path, *csvs):
    lab = np.load(labels_path)
    ids, y, gb = lab["id"], lab["pb"].astype(float), lab["gb"].astype(float)
    rows = [("GB baseline", *score(y, gb))]
    for path in csvs:
        sub = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding=None)
        pred = dict(zip(sub["id"], sub["pb_pred"].astype(float)))
        missing = [i for i in ids if i not in pred]
        if missing:
            print(f"{path}: {len(missing)} ids missing, e.g. {missing[:3]}; not scored")
            continue
        rows.append((path, *score(y, np.array([pred[i] for i in ids]))))
    rows.sort(key=lambda r: r[1])
    print(f"{'Submission':40s} {'RMSE':>8s} {'MAE':>8s} {'r':>7s}   (kcal/mol)")
    for name, rmse, mae, r in rows:
        print(f"{name:40s} {rmse:8.2f} {mae:8.2f} {r:7.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
