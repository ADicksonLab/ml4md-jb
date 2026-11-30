# Week 5 grading rubric — Architectures: GNNs, equivariance, attention

Total 100 points. The lab ([W5_Lab_Architectures.ipynb](W5_Lab_Architectures.ipynb)) is worth 60,
the AI audit ([W5_AI_Audit.ipynb](W5_AI_Audit.ipynb)) 30, and the oral check-off 10.
Grading rewards verification, interpretation and judgment. Code that runs but is not checked or
explained earns partial credit at most.

## Lab (60 points)

| Part | What is graded | Points |
|---|---|---|
| 1. Invariance tests (required) | `test_rotation`, `test_translation`, `test_permutation` written correctly (random proper rotation with det = +1; atoms relabelled together with their residue types; tolerance stated and justified) | 8 |
| | "Test the tests": each test passes on a model built to be invariant and fails on one that is not | 4 |
| | Prediction written **before** running, results table for xyz-MLP, distance-matrix MLP and GNN, and an explanation of each pass/fail in terms of the model's input | 6 |
| 2. Message passing by hand | Edge counts vs. cutoff and one aggregated message checked by hand against the code | 4 |
| 3. Property prediction | Prediction prompt answered before training and reconciled with the result afterwards (graded on reasoning, not on being right) | 4 |
| | Locality: explains why the GNN with a 10 Å cutoff fails on Rg (Rg needs all pairwise distances) and shows a fix | 6 |
| | Results table with mean ± SD over ≥ 3 seeds (from the ICER batch job), units in every column, and the GB baseline for PB | 6 |
| | Leaderboard CSV submitted (`id,pb_pred`, kcal/mol, all 1200 ids) | 2 |
| 4. PyG comparison | Identical outputs shown after copying weights; one sentence on what the library hides | 3 |
| 5. Break the model | At least two failure cases with numbers (prediction vs. true value), each explained as out-of-distribution or as a symmetry or representation limit | 8 |
| Figures | No plot titles; sentence-case axis labels with units; parity plots with a y = x line | 3 |
| AI-use log | Present and specific (what was asked, what was wrong, what was changed) | 6 |

The optional Part 6 (ESM-2 probe) earns no points but can replace up to 4 lost points in Part 5.

Leaderboard: ranking is reported and carries no points. Beating the GB physics baseline on the hidden
set (RMSE 6.40 kcal/mol) earns a mention in class. The 2022 labels are public on `main`, so the
leaderboard relies on the honor code.

## AI audit (30 points)

There are three seeded bugs. The instructor key ([W5_AI_Audit_KEY.ipynb](W5_AI_Audit_KEY.ipynb)) awards
10 points per bug: found 2, explained 3, fixed 2, verified 3. The key scales this to 40 points; here
each bug is rescaled to 10. Found but not verified with a test earns at most 5 of the 10.

## Oral check-off (10 points, 3–5 min in lab)

The student explains one figure from their notebook (what each axis is, with units, and what it shows),
and explains one function line by line. The default is `test_permutation` or one message-passing
layer. Scoring: 10 = clear and correct; 6 = correct with prompting; 3 = cannot explain their own code.
