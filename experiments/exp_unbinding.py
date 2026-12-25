"""Cue-triggered unbinding (paper Section 5; Figs. 7-11).

Three sweeps, all with N_H = 2000 and beta = 1.5:
  grid    K = 2..8, S in {2,3,4,5,6,8}, every cue count 0..K-1, D = 20
          -> results/unbinding_grid.csv      (Figs. 7a, 7b, 7d, 8, 9a, 9b, 9d, 10)
  dsweep  D in {5,8,10,15,20,30,50}, one cue, (K=3; S=2,3,4) and (K=5; S=2)
          -> results/unbinding_D.csv         (Figs. 7c, 9c)
  shared  only n_diff = 2 or 3 variables differ between the stored objects, one cue
          -> results/unbinding_shared.csv    (Fig. 11)

Usage: python experiments/exp_unbinding.py [grid|dsweep|shared] [n_nets]
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, random_states, run_unbinding, seed_for

N_H = 2000
S_LIST = [2, 3, 4, 5, 6, 8]


def _grid(job):
    K, S, n_nets = job
    return run_unbinding(20, K, N_H, S, list(range(K)), n_nets, seed_for("grid", K, S))


def _dsweep(job):
    D, K, S, n_nets = job
    return run_unbinding(D, K, N_H, S, [1], n_nets, seed_for("dsweep", D, K, S))


def _shared(job):
    n_diff, K, S, n_nets = job
    D = 20

    def make_states():
        # the last K - n_diff variables have one value common to all objects;
        # the first n_diff variables are drawn independently for each object
        shared = [int(np.random.randint(D)) for _ in range(K - n_diff)]
        return [[int(np.random.randint(D)) for _ in range(n_diff)] + shared for _ in range(S)]

    rows = run_unbinding(D, K, N_H, S, [1], n_nets, seed_for("shared", n_diff, K, S), make_states)
    for r in rows:
        r["n_diff"] = n_diff
    return rows


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "grid"
    n_nets = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    if which == "grid":
        jobs, fn, out = [(K, S, n_nets) for K in range(2, 9) for S in S_LIST], _grid, "unbinding_grid.csv"
    elif which == "dsweep":
        jobs = [(D, K, S, n_nets) for D in (5, 8, 10, 15, 20, 30, 50)
                for K, S in ((3, 2), (3, 3), (3, 4), (5, 2))]
        fn, out = _dsweep, "unbinding_D.csv"
    else:
        jobs = [(nd, K, S, n_nets) for nd in (2, 3) for K in range(nd, 9) for S in range(2, 9)]
        fn, out = _shared, "unbinding_shared.csv"
    with Pool(2) as pool:
        rows = [r for part in pool.imap_unordered(fn, jobs) for r in part]
    df = pd.DataFrame(rows).sort_values([c for c in ("n_diff", "D", "K", "S", "n_cue", "method") if c in rows[0]])
    df.to_csv(f"{RESULTS}/{out}", index=False)
    print(f"wrote results/{out}: {len(df)} rows, {n_nets} networks per condition")


if __name__ == "__main__":
    main()
