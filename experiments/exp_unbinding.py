"""Cue-triggered unbinding (paper Section 5; Figs. 7-11).

All sweeps use N_H = 2000 and beta = 1.5.

    grid    K = 2..8, S in {2,3,4,5,6,8}, every cue count |C| = 0..K-1, D = 20
            -> results/unbinding_grid.csv      Figs. 7a, 7b, 7d, 8, 9a, 9b, 9d, 10
    dsweep  D in {5,8,10,15,20,30,50}, one cue, for (K=3; S=2,3,4) and (K=5; S=2)
            -> results/unbinding_D.csv         Figs. 7c, 9c
    shared  only n_diff = 2 or 3 of the K variables differ between the stored objects, one cue
            -> results/unbinding_shared.csv    Fig. 11

Each condition uses n_models fixed models, each tested on n_sets random sets of S objects
(see common.py). Besides the summary table, <name>_per_model.csv has one row per model.

Usage
    python experiments/exp_unbinding.py [grid|dsweep|shared] [n_models] [n_sets]
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, run_unbinding, seed_for

N_H = 2000                      # binding-layer size used in all unbinding experiments
S_LIST = [2, 3, 4, 5, 6, 8]     # numbers of superposed objects in the grid


def grid_job(job):
    """Grid sweep: all cue counts |C| = 0..K-1 for one (K, S) at D = 20.

    Args
        job : tuple (K, S, n_models, n_sets)   (one tuple so that it can be sent to a worker process)
    Returns
        (summary rows, per-model rows) from common.run_unbinding
    """
    K, S, n_models, n_sets = job
    return run_unbinding(20, K, N_H, S, list(range(K)), n_models, n_sets, seed_for("grid", K, S))


def dsweep_job(job):
    """Feature-dimension sweep: one cue for one (D, K, S).

    Args
        job : tuple (D, K, S, n_models, n_sets)
    Returns
        (summary rows, per-model rows) from common.run_unbinding
    """
    D, K, S, n_models, n_sets = job
    return run_unbinding(D, K, N_H, S, [1], n_models, n_sets, seed_for("dsweep", D, K, S))


def shared_job(job):
    """Shared-feature sweep: one cue when the stored objects differ on n_diff variables only.

    Args
        job : tuple (n_diff, K, S, n_models, n_sets)
    Returns
        (summary rows, per-model rows), each row tagged with n_diff
    """
    n_diff, K, S, n_models, n_sets = job
    D = 20

    def make_states():
        """S objects that differ on the first n_diff variables and agree on the rest."""
        # first n_diff variables: drawn independently for each object (the cue is variable 0)
        # last K - n_diff variables: one value common to all objects
        common_values = [int(np.random.randint(D)) for _ in range(K - n_diff)]
        return [[int(np.random.randint(D)) for _ in range(n_diff)] + common_values for _ in range(S)]

    summary, per_model = run_unbinding(D, K, N_H, S, [1], n_models, n_sets,
                                       seed_for("shared", n_diff, K, S), make_states)
    for r in summary + per_model:                 # record which sweep condition the rows belong to
        r["n_diff"] = n_diff
    return summary, per_model


def save(rows, name):
    """Write a table to results/.

    Args
        rows : list of dicts (one per table row)
        name : str, file name inside results/
    """
    # sort by whichever identifying columns this table has, so that the file order is stable
    sort_cols = [c for c in ("n_diff", "D", "K", "S", "n_cue", "method", "model") if c in rows[0]]
    pd.DataFrame(rows).sort_values(sort_cols).to_csv(f"{RESULTS}/{name}", index=False)


def main():
    """Run the sweep named on the command line and write its two tables."""
    which = sys.argv[1] if len(sys.argv) > 1 else "grid"
    n_models = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    n_sets = int(sys.argv[3]) if len(sys.argv) > 3 else 200
    n = (n_models, n_sets)

    # one job = one condition; the tuple is completed with (n_models, n_sets)
    if which == "grid":
        jobs = [(K, S) + n for K in range(2, 9) for S in S_LIST]
        job_fn, out = grid_job, "unbinding_grid"
    elif which == "dsweep":
        jobs = [(D, K, S) + n for D in (5, 8, 10, 15, 20, 30, 50)
                for K, S in ((3, 2), (3, 3), (3, 4), (5, 2))]
        job_fn, out = dsweep_job, "unbinding_D"
    else:
        jobs = [(n_diff, K, S) + n for n_diff in (2, 3) for K in range(n_diff, 9) for S in range(2, 9)]
        job_fn, out = shared_job, "unbinding_shared"

    with Pool(os.cpu_count()) as pool:            # conditions are independent; each has its own seed
        parts = list(pool.imap_unordered(job_fn, jobs))
    save([r for summary, _ in parts for r in summary], f"{out}.csv")                   # mean over models
    save([r for _, per_model in parts for r in per_model], f"{out}_per_model.csv")     # one row per model
    print(f"wrote results/{out}.csv and {out}_per_model.csv: {n_models} models x {n_sets} object sets per condition")


if __name__ == "__main__":
    main()
