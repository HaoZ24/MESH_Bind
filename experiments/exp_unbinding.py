"""Cue-triggered unbinding (paper Section 5; Figs. 7-11).

All sweeps use N_H = 2000 and beta = 1.5.

    grid    K = 2..8, S in {2,3,4,5,6,8}, every cue count |C| = 0..K-1, D = 20
            -> results/unbinding_grid.csv      Figs. 7a, 7b, 7d, 8, 9a, 9b, 9d, 10
    dsweep  D in {5,8,10,15,20,30,50}, one cue, for (K=3; S=2,3,4) and (K=5; S=2)
            -> results/unbinding_D.csv         Figs. 7c, 9c
    shared  only n_diff = 2 or 3 of the K variables differ between the stored objects, one cue
            -> results/unbinding_shared.csv    Fig. 11

Usage
    python experiments/exp_unbinding.py [grid|dsweep|shared] [n_nets]
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, run_unbinding, seed_for

N_H = 2000
S_LIST = [2, 3, 4, 5, 6, 8]


def grid_job(job):
    """All cue counts for one (K, S) at D = 20."""
    K, S, n_nets = job
    return run_unbinding(20, K, N_H, S, list(range(K)), n_nets, seed_for("grid", K, S))


def dsweep_job(job):
    """One cue for one (D, K, S)."""
    D, K, S, n_nets = job
    return run_unbinding(D, K, N_H, S, [1], n_nets, seed_for("dsweep", D, K, S))


def shared_job(job):
    """One cue when only the first n_diff variables differ between the stored objects."""
    n_diff, K, S, n_nets = job
    D = 20

    def make_states():
        # first n_diff variables: drawn independently for each object (the cue is variable 0)
        # last K - n_diff variables: one value common to all objects
        common_values = [int(np.random.randint(D)) for _ in range(K - n_diff)]
        return [[int(np.random.randint(D)) for _ in range(n_diff)] + common_values for _ in range(S)]

    rows = run_unbinding(D, K, N_H, S, [1], n_nets, seed_for("shared", n_diff, K, S), make_states)
    for r in rows:
        r["n_diff"] = n_diff
    return rows


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "grid"
    n_nets = int(sys.argv[2]) if len(sys.argv) > 2 else 1000

    if which == "grid":
        jobs = [(K, S, n_nets) for K in range(2, 9) for S in S_LIST]
        job_fn, out = grid_job, "unbinding_grid.csv"
    elif which == "dsweep":
        jobs = [(D, K, S, n_nets) for D in (5, 8, 10, 15, 20, 30, 50)
                for K, S in ((3, 2), (3, 3), (3, 4), (5, 2))]
        job_fn, out = dsweep_job, "unbinding_D.csv"
    else:
        jobs = [(n_diff, K, S, n_nets) for n_diff in (2, 3) for K in range(n_diff, 9) for S in range(2, 9)]
        job_fn, out = shared_job, "unbinding_shared.csv"

    with Pool(2) as pool:                         # conditions are independent; each has its own seed
        rows = [r for part in pool.imap_unordered(job_fn, jobs) for r in part]

    sort_cols = [c for c in ("n_diff", "D", "K", "S", "n_cue", "method") if c in rows[0]]
    df = pd.DataFrame(rows).sort_values(sort_cols)
    df.to_csv(f"{RESULTS}/{out}", index=False)
    print(f"wrote results/{out}: {len(df)} rows, {n_nets} repetitions per condition")


if __name__ == "__main__":
    main()
