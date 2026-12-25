"""Attractor capacity (paper Proposition 4.1; Fig. 5).

A configuration v is counted as a fixed point when one step of the recurrent dynamics
returns it: WTA(W_LH,k h(v)) = v_k for every variable k, with h(v) = sign(sum_k W_HL,k v_k).
For every (D, K) the fraction of the D^K configurations that are fixed points is measured
for N_H = 10, 20, ..., 400. For each (D, K, N_H), n_models models are drawn and every one of
them is tested on all configurations; the fraction is then averaged over the models.

All D^K configurations are enumerated when D^K <= 20000; above that a random sample of
20000 configurations is used (column n_states_evaluated says which).

Outputs
  results/fig5_fixed_point_fraction.csv   one row per (D, K, N_H)
  results/fig5_critical_NH.csv            smallest N_H whose mean fraction reaches 0.99 / 0.995 / 0.999 / 1

Usage: python experiments/exp_attractor_capacity.py [n_models]
"""
import os
import sys
from itertools import product
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, mm, seed_for

NH_GRID = list(range(10, 401, 10))
MAX_STATES = 20000


def fixed_point_fraction(D, K, N_H, cfg):
    """Fraction of the configurations in cfg (n, K) that one model returns unchanged."""
    W_HL, W_LH = mm.build_network(D, K, N_H)
    ok = np.ones(len(cfg), bool)
    for start in range(0, len(cfg), 5000):                                  # in blocks, to bound memory
        c = cfg[start:start + 5000]
        # bind all configurations of the block at once: column c[:, k] of W_HL[k] is W_HL[k] v_k
        h = np.sign(sum(W_HL[k][:, c[:, k]] for k in range(K))).T          # (n, N_H)
        for k in range(K):                                                  # read every variable back
            ok[start:start + 5000] &= (h @ W_LH[k].T).argmax(1) == c[:, k]
    return ok.mean()


def run(job):
    """Fixed-point fraction against N_H for one (D, K), averaged over n_models random models."""
    D, K, n_models = job
    np.random.seed(seed_for("fig5", D, K))
    if D ** K <= MAX_STATES:
        cfg = np.array(list(product(range(D), repeat=K)))
    else:
        cfg = np.random.randint(D, size=(MAX_STATES, K))
    rows = []
    for N_H in NH_GRID:
        f = [fixed_point_fraction(D, K, N_H, cfg) for _ in range(n_models)]
        rows.append(dict(D=D, K=K, N_H=N_H, fraction=np.mean(f), se=np.std(f, ddof=1) / np.sqrt(n_models),
                         sd_models=np.std(f, ddof=1), frac_models_all_fixed=np.mean(np.array(f) == 1.0), n_models=n_models,
                         n_states=D ** K, n_states_evaluated=len(cfg)))
    return rows


THRESHOLDS = (("NH_099", 0.99), ("NH_0995", 0.995), ("NH_0999", 0.999), ("NH_all", 1.0))


def critical_table(df):
    """Smallest N_H on the grid whose mean fixed-point fraction reaches each threshold."""
    crit = []
    for (D, K), g in df.groupby(["D", "K"]):
        row = dict(D=D, K=K)
        for name, thr in THRESHOLDS:
            hit = g[g.fraction >= thr]
            row[name] = int(hit.N_H.min()) if len(hit) else np.nan
        crit.append(row)
    return pd.DataFrame(crit)


def main():
    n_models = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    # Fig. 5a-c: D in {4,5,8,10} x K in {2..5};  Fig. 5d: D = 4..20 for K = 2, 3
    pairs = {(D, K) for D in (4, 5, 8, 10) for K in (2, 3, 4, 5)}
    pairs |= {(D, K) for D in (4, 5, 6, 8, 10, 12, 15, 18, 20) for K in (2, 3)}
    with Pool(2) as pool:
        rows = [r for part in pool.imap_unordered(run, [(D, K, n_models) for D, K in sorted(pairs)]) for r in part]
    df = pd.DataFrame(rows).sort_values(["D", "K", "N_H"])
    df.to_csv(f"{RESULTS}/fig5_fixed_point_fraction.csv", index=False)

    crit = critical_table(df)
    crit.to_csv(f"{RESULTS}/fig5_critical_NH.csv", index=False)
    print(crit.to_string(index=False))


if __name__ == "__main__":
    main()
