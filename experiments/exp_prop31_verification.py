"""Numerical check of Proposition 3.1 (superposition catastrophe avoidance).

Two objects share some variables; of the a + b variables on which they differ, b are
exchanged between the objects and a are kept. The proposition states that the two
superpositions differ on p * N_H neurons in expectation, with
    p = (2/pi) [g(a) + g(b) - g(a+b)],   g(t) = arccos(1 - t/K),
and the proof shows that the number of differing neurons is Binomial(N_H, p).

The expectation in the proposition is over the random weights. The check uses n_models
fixed models, each tested on n_pairs random pairs of objects (which variables are shared,
kept or exchanged, and all feature values, are random). The mean over models is compared
with p * N_H using the standard error across models.

Output: results/prop31_verification.csv

Usage: python experiments/exp_prop31_verification.py [n_models] [n_pairs]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, mm


def p_theory(K, a, b):
    """Probability that one neuron differs between the two superpositions (Proposition 3.1)."""
    g = lambda t: np.arccos(1 - t / K)
    return 2 / np.pi * (g(a) + g(b) - g(a + b))


def draw_objects(K, shared, kept, D):
    """Two objects (v, v2) and the pair (t, t2) obtained by exchanging some of their features.

    Of the K variables, `shared` have the same value in both objects, `kept` differ and stay
    in place, and the remaining ones differ and are exchanged between the two objects.
    """
    perm = np.random.permutation(K)                  # random roles for the variables
    exch, diff = perm[shared + kept:], perm[shared:]
    v = np.random.randint(D, size=K)
    v2 = v.copy()
    v2[diff] = (v[diff] + np.random.randint(1, D, size=len(diff))) % D     # a different value
    t, t2 = v.copy(), v2.copy()
    t[exch], t2[exch] = v2[exch], v[exch]
    return v, v2, t, t2


def mismatch(W_HL, D, objs):
    """Number of neurons on which the two superpositions differ, and the largest difference."""
    v, v2, t, t2 = objs
    s1, _ = mm.superpose([list(v), list(v2)], W_HL, D)
    s2, _ = mm.superpose([list(t), list(t2)], W_HL, D)
    return int(np.sum(s1 != s2)), int(np.abs(s1 - s2).max())


def main():
    n_models = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_pairs = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    np.random.seed(20261219)
    # every split of K = 2..10 variables into (shared, kept >= 1, exchanged >= 1)
    combos = [(K, c, a, K - c - a) for K in range(2, 11) for c in range(0, K - 1) for a in range(1, K - c)]
    rows, largest = [], 0
    for (K, c, a, b) in combos:
        for D in (2, 3, 10):
            for N_H in (200, 1000):
                counts = np.zeros((n_models, n_pairs))            # differing neurons: one row per model
                for i in range(n_models):
                    W_HL = [np.random.randn(N_H, D) for _ in range(K)]      # the model; fixed for its pairs
                    for j in range(n_pairs):
                        counts[i, j], d = mismatch(W_HL, D, draw_objects(K, c, a, D))
                        largest = max(largest, d)
                per_model, p = counts.mean(axis=1), p_theory(K, a, b)
                rows.append(dict(K=K, shared=c, kept=a, exchanged=b, D=D, N_H=N_H,
                                 n_models=n_models, n_pairs=n_pairs, p_theory=p, mean_theory=p * N_H,
                                 mean_sim=per_model.mean(),
                                 se_sim=per_model.std(ddof=1) / np.sqrt(n_models),
                                 sd_models=per_model.std(ddof=1),
                                 var_theory=N_H * p * (1 - p), var_sim=counts.var(ddof=1)))
    df = pd.DataFrame(rows)
    df["t"] = (df.mean_sim - df.mean_theory) / df.se_sim          # t statistic with n_models - 1 d.o.f.
    df["var_ratio"] = df.var_sim / df.var_theory
    df.to_csv(f"{RESULTS}/prop31_verification.csv", index=False)
    print(f"{len(df)} conditions, {n_models} models x {n_pairs} object pairs each")
    print(f"t = (mean over models - p N_H) / SE across models: mean {df.t.mean():+.2f}, sd {df.t.std():.2f}, "
          f"|t| > 2.262 (two-sided 5% point for 9 d.o.f.) in {100 * np.mean(df.t.abs() > 2.262):.1f}%, "
          f"largest {df.t.abs().max():.2f}")
    print(f"relative error of the mean: mean {((df.mean_sim / df.mean_theory) - 1).mean():+.4f}, "
          f"largest {((df.mean_sim / df.mean_theory) - 1).abs().max():.3f}")
    print(f"variance of single counts / binomial variance: mean {df.var_ratio.mean():.3f}, sd {df.var_ratio.std():.3f}")
    print(f"largest |difference| on one neuron: {largest}")


if __name__ == "__main__":
    main()
