"""Binding properties (paper Section 3; Fig. 3) and the mechanism of cue-triggered retrieval (Fig. 6).

Fig. 3  (D = 10, N_H = 1000)
  a  sign-level mismatch between a superposition of S objects and the superposition obtained
     after permuting every variable independently across the S objects
  b  similarity of two bound states against the number of variables they share (K = 5)
  c  fraction of neurons that flip when one of K variables changes
Fig. 6  (N_H = 1000)
  a  fraction of neurons with |s| <= 1 against S
  b  agreement of sign(cue) and of sign(s) with the target code at each level of |s| (S = 4, K = 3)
  c  agreement of a one-variable cue with the target code against K

Usage: python experiments/exp_binding_properties.py [n_nets]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, mm, random_states, seed_for, sign_with_random_ties

N_H = 1000


def mean_se(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def fig3a(n_nets, D=10):
    """Every variable gets an independent, uniformly random permutation across the S objects.

    For even S the superposition has entries equal to zero, so the result depends on how
    sign(0) is treated. Three quantities are recorded:
      mismatch_random_ties   zeros are set to +-1 at random, independently for the original
                             and the permuted superposition
      ties_only_control      the same measure applied to the original superposition twice,
                             with no permutation: the part of the above that is due to
                             the random tie-breaking alone
      mismatch_sign          sign(0) = 0 is kept as a third value (no randomness)
    """
    rows = []
    for K in (2, 3, 4, 5):
        for S in range(2, 11):
            np.random.seed(seed_for("fig3a", K, S))
            out = {"mismatch_random_ties": [], "ties_only_control": [], "mismatch_sign": []}
            for _ in range(n_nets):
                W_HL = [np.random.randn(N_H, D) for _ in range(K)]
                states = np.array(random_states(S, K, D))
                s, _ = mm.superpose(states.tolist(), W_HL, D)
                perm = np.column_stack([states[np.random.permutation(S), k] for k in range(K)])
                s2, _ = mm.superpose(perm.tolist(), W_HL, D)
                out["mismatch_random_ties"].append(np.mean(sign_with_random_ties(s) != sign_with_random_ties(s2)))
                out["ties_only_control"].append(np.mean(sign_with_random_ties(s) != sign_with_random_ties(s)))
                out["mismatch_sign"].append(np.mean(np.sign(s) != np.sign(s2)))
            row = dict(K=K, S=S, n=n_nets)
            for name, v in out.items():
                row[name], row[name + "_se"] = mean_se(v)
            rows.append(row)
    return pd.DataFrame(rows)


def pair_sharing(m, K, D):
    """Two objects that agree on m randomly chosen variables and differ on the other K - m."""
    v = np.random.randint(D, size=K)
    v2 = v.copy()
    diff = np.random.permutation(K)[m:]
    v2[diff] = (v[diff] + np.random.randint(1, D, size=len(diff))) % D
    return v.tolist(), v2.tolist()


def fig3b(n_nets, D=10, K=5):
    rows = []
    for m in range(K + 1):
        np.random.seed(seed_for("fig3b", m))
        sims = []
        for _ in range(n_nets):
            W_HL = [np.random.randn(N_H, D) for _ in range(K)]
            v, v2 = pair_sharing(m, K, D)
            sims.append(np.mean(mm.bind_state(v, W_HL, D) == mm.bind_state(v2, W_HL, D)))
        mu, se = mean_se(sims)
        rows.append(dict(shared=m, K=K, hamming_similarity=mu, se=se,
                         theory=0.5 + np.arcsin(m / K) / np.pi, n=n_nets))
    return pd.DataFrame(rows)


def fig3c(n_nets, D=10):
    rows = []
    for K in range(2, 9):
        np.random.seed(seed_for("fig3c", K))
        flips = []
        for _ in range(n_nets):
            W_HL = [np.random.randn(N_H, D) for _ in range(K)]
            v, v2 = pair_sharing(K - 1, K, D)
            flips.append(np.mean(mm.bind_state(v, W_HL, D) != mm.bind_state(v2, W_HL, D)))
        mu, se = mean_se(flips)
        rows.append(dict(K=K, flip_rate=mu, se=se, theory=np.arccos((K - 1) / K) / np.pi, n=n_nets))
    return pd.DataFrame(rows)


def fig6ab(n_nets, K=3):
    """The paper does not state D for Fig. 6a,b, so both D = 5 and D = 10 are run."""
    rows_a, rows_b = [], []
    for D in (5, 10):
        for S in range(2, 11):
            np.random.seed(seed_for("fig6a", D, S))
            frac = []
            for _ in range(n_nets):
                W_HL = [np.random.randn(N_H, D) for _ in range(K)]
                s, _ = mm.superpose(random_states(S, K, D), W_HL, D)
                frac.append(np.mean(np.abs(s) <= 1))
            mu, se = mean_se(frac)
            rows_a.append(dict(D=D, K=K, S=S, frac_abs_s_le_1=mu, se=se, n=n_nets))
        S = 4
        np.random.seed(seed_for("fig6b", D))
        agree = {}
        for _ in range(n_nets):
            W_HL = [np.random.randn(N_H, D) for _ in range(K)]
            states = random_states(S, K, D)
            s, hiddens = mm.superpose(states, W_HL, D)
            target = hiddens[0]
            cue = mm.make_cue_signal([0], states[0], W_HL, D)
            sgn = sign_with_random_ties(s)
            for level in (0, 2, 4):
                idx = np.abs(s) == level
                if idx.any():
                    agree.setdefault(level, []).append((np.mean(cue[idx] == target[idx]),
                                                        np.mean(sgn[idx] == target[idx])))
        for level, v in sorted(agree.items()):
            v = np.array(v)
            rows_b.append(dict(D=D, K=K, S=S, abs_s=level, cue_vs_target=v[:, 0].mean(),
                               cue_se=v[:, 0].std(ddof=1) / np.sqrt(len(v)),
                               sign_s_vs_target=v[:, 1].mean(),
                               sign_s_se=v[:, 1].std(ddof=1) / np.sqrt(len(v)), n=len(v)))
    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def fig6c(n_nets, D=10):
    rows = []
    for K in range(2, 9):
        np.random.seed(seed_for("fig6c", K))
        a = []
        for _ in range(n_nets):
            W_HL = [np.random.randn(N_H, D) for _ in range(K)]
            v = random_states(1, K, D)[0]
            a.append(np.mean(mm.make_cue_signal([0], v, W_HL, D) == mm.bind_state(v, W_HL, D)))
        mu, se = mean_se(a)
        rows.append(dict(K=K, cue_target_agreement=mu, se=se,
                         theory=0.5 + np.arcsin(1 / np.sqrt(K)) / np.pi, n=n_nets))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    fig3a(n).to_csv(f"{RESULTS}/fig3a_permutation_mismatch.csv", index=False)
    fig3b(n).to_csv(f"{RESULTS}/fig3b_similarity.csv", index=False)
    fig3c(n).to_csv(f"{RESULTS}/fig3c_flip_rate.csv", index=False)
    a, b = fig6ab(n)
    a.to_csv(f"{RESULTS}/fig6a_uncertain_fraction.csv", index=False)
    b.to_csv(f"{RESULTS}/fig6b_signal_quality.csv", index=False)
    fig6c(n).to_csv(f"{RESULTS}/fig6c_cue_quality.csv", index=False)
    print("wrote fig3a/3b/3c and fig6a/6b/6c tables to results/")
