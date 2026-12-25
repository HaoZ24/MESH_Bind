"""Numerical check of Proposition 3.1 (superposition catastrophe avoidance).

Two objects share some variables; of the a + b variables on which they differ, b are
exchanged between the objects and a are kept. The proposition states that the two
superpositions differ on p * N_H neurons in expectation, with
    p = (2/pi) [g(a) + g(b) - g(a+b)],   g(t) = arccos(1 - t/K),
and the proof shows that the number of differing neurons is Binomial(N_H, p).

Which variables are shared, kept or exchanged, and all feature values, are random;
every trial uses a fresh random network.

Output: results/prop31_verification.csv

Usage: python experiments/exp_prop31_verification.py [n_nets]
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
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 150
    np.random.seed(20261219)
    # every split of K = 2..10 variables into (shared, kept >= 1, exchanged >= 1)
    combos = [(K, c, a, K - c - a) for K in range(2, 11) for c in range(0, K - 1) for a in range(1, K - c)]
    rows, largest = [], 0
    for (K, c, a, b) in combos:
        for D in (2, 3, 10):
            for N_H in (200, 1000):
                M = []
                for _ in range(R):
                    W_HL = [np.random.randn(N_H, D) for _ in range(K)]
                    m, d = mismatch(W_HL, D, draw_objects(K, c, a, D))
                    M.append(m)
                    largest = max(largest, d)
                M, p = np.array(M), p_theory(K, a, b)
                rows.append(dict(K=K, shared=c, kept=a, exchanged=b, D=D, N_H=N_H, networks=R, p_theory=p,
                                 mean_theory=p * N_H, mean_sim=M.mean(), se_sim=M.std(ddof=1) / np.sqrt(R),
                                 var_theory=N_H * p * (1 - p), var_sim=M.var(ddof=1)))
    df = pd.DataFrame(rows)
    df["z"] = (df.mean_sim - df.mean_theory) / df.se_sim
    df["var_ratio"] = df.var_sim / df.var_theory
    df.to_csv(f"{RESULTS}/prop31_verification.csv", index=False)
    print(f"{len(df)} conditions, {R} networks each")
    print(f"z = (simulated mean - p N_H) / simulated SE: mean {df.z.mean():+.2f}, sd {df.z.std():.2f}, "
          f"|z| > 2 in {100 * np.mean(df.z.abs() > 2):.1f}%, largest {df.z.abs().max():.2f}")
    print(f"variance ratio simulated / binomial: mean {df.var_ratio.mean():.3f}, sd {df.var_ratio.std():.3f}")
    print(f"largest |difference| on one neuron: {largest}")


if __name__ == "__main__":
    main()
