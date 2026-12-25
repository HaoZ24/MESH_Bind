"""Unbinding accuracy of fixed models (check of the Monte-Carlo design).

One *model* is one fixed pair (W_HL, W_LH). Here n_models models are drawn, and each is
tested on n_sets independent sets of S objects (every stored object is the target once),
so the accuracy of each single model and the spread between models can both be read off.

Output: results/fixed_model_check.csv   one row per (K, S, n_cue, model)

Usage
    python experiments/exp_fixed_models.py [n_models] [n_sets]
"""
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, mm, random_states, seed_for, unbind

D, N_H = 20, 2000       # same sizes as the unbinding grid
# conditions to check: (K, S, number of cues)
CONDITIONS = [(2, 2, 1), (8, 2, 1), (3, 3, 1), (3, 4, 1), (5, 2, 1), (5, 3, 2), (8, 2, 3), (8, 3, 5)]


def job(args):
    """Per-model exact-match accuracy for one condition.

    Args
        args : tuple (K, S, n_cue, n_models, n_sets)
    Returns
        list of dicts, one per model: its exact-match accuracy and the standard error of
        that accuracy over the model's n_sets object sets
    """
    K, S, n_cue, n_models, n_sets = args
    np.random.seed(seed_for("fixed-model", K, S, n_cue))
    rows = []
    for model in range(n_models):
        W_HL, W_LH = mm.build_network(D, K, N_H)                  # the model; fixed for all sets below
        exact = []
        for _ in range(n_sets):
            states = random_states(S, K, D)                       # a fresh object set for this model
            s, _ = mm.superpose(states, W_HL, D)
            # every stored object is the target once; [0] selects the exact-match score
            exact.append(np.mean([unbind(W_HL, W_LH, D, K, states, s, t, n_cue)[0] for t in range(S)]))
        exact = np.array(exact)
        rows.append(dict(K=K, S=S, n_cue=n_cue, model=model, n_sets=n_sets,
                         exact=exact.mean(), se=exact.std(ddof=1) / np.sqrt(n_sets)))
    return rows


def main():
    """Run all conditions, write the per-model table and print a summary across models."""
    n_models = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_sets = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    with Pool(2) as pool:
        rows = [r for part in pool.map(job, [c + (n_models, n_sets) for c in CONDITIONS]) for r in part]
    df = pd.DataFrame(rows)
    df.to_csv(f"{RESULTS}/fixed_model_check.csv", index=False)

    # compare the spread between models with the spread expected from finite n_sets alone
    grid = pd.read_csv(f"{RESULTS}/unbinding_grid.csv")
    summary = []
    for (K, S, c), g in df.groupby(["K", "S", "n_cue"]):
        resampled = grid[(grid.K == K) & (grid.S == S) & (grid.n_cue == c) & (grid.method == "cue")].exact.iloc[0]
        # sd_between_models: observed spread of the per-model accuracies
        # sd_from_sampling_alone: spread expected if all models were equally good (finite n_sets only)
        summary.append(dict(K=K, S=S, n_cue=c, mean_over_models=g.exact.mean(),
                            min_model=g.exact.min(), max_model=g.exact.max(),
                            sd_between_models=g.exact.std(ddof=1),
                            sd_from_sampling_alone=np.sqrt((g.se ** 2).mean()),
                            grid_value=resampled))
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
