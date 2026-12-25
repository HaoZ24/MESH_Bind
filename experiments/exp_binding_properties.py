"""Properties of the binding operation (paper Section 3, Fig. 3) and of the cue (Fig. 6).

Fig. 3   D = 10, N_H = 1000
    a   mismatch between a superposition of S objects and the superposition obtained after
        permuting every variable independently across the objects   (Principle 1)
    b   similarity of two bound states against the number of shared variables, K = 5
                                                                    (Proposition 3.2)
    c   fraction of neurons that flip when one of K variables changes

Fig. 6   N_H = 1000
    a   fraction of neurons with |s| <= 1 against S                 (K = 3)
    b   agreement of sign(cue) and of sign(s) with the target code at each level of |s|
                                                                    (S = 4, K = 3)
    c   agreement of a one-variable cue with the target code against K

Every measurement uses n_models fixed models (one model = one set of random projections),
each tested on n_sets random object sets (common.over_models). In the tables, the value is
the mean over models, *_se its standard error across models, *_sd_models the sd between models.

Each function returns a table; main() writes them to results/fig3*.csv and results/fig6*.csv.

Usage
    python experiments/exp_binding_properties.py [n_models] [n_sets]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, mm, over_models, random_states, seed_for, sign_with_random_ties

N_H = 1000      # binding-layer size used for Figs. 3 and 6


def random_weights(K, D):
    """Draw one model.

    Only the random projections are drawn; the read-out weights are not needed here
    because nothing is read out in these measurements.

    Args
        K, D : number of variables, values per variable
    Returns
        list of K arrays (N_H, D) with i.i.d. N(0,1) entries
    """
    return [np.random.randn(N_H, D) for _ in range(K)]


def pair_sharing(m, K, D):
    """Draw two objects that share exactly m of their K feature values.

    Args
        m    : int, number of variables on which the two objects agree (0 .. K)
        K, D : number of variables, values per variable
    Returns
        (v, v2): two lists of K ints
    """
    v = np.random.randint(D, size=K)                    # first object
    v2 = v.copy()
    differ = np.random.permutation(K)[m:]               # the K - m variables that will differ
    # add a random non-zero shift modulo D: guarantees a different value on those variables
    v2[differ] = (v[differ] + np.random.randint(1, D, size=len(differ))) % D
    return v.tolist(), v2.tolist()


def table_row(names, stats, **key):
    """Build one table row from the output of common.over_models.

    Args
        names : list of column names, one per measured quantity
        stats : (mean, se, sd) from over_models; numbers or arrays with len(names) entries
        **key : columns identifying the condition (K=..., S=..., ...)
    Returns
        dict with the key columns and, per name: <name>, <name>_se, <name>_sd_models
    """
    mean, se, sd = (np.atleast_1d(x) for x in stats)
    row = dict(key)
    for i, name in enumerate(names):
        row[name], row[name + "_se"], row[name + "_sd_models"] = mean[i], se[i], sd[i]
    return row


# ---------------------------------------------------------------------------------- Fig. 3

def permutation_mismatch(n_models, n_sets, D=10):
    """Fig. 3a. Re-assign the features of S objects and compare the two superpositions.

    Every variable gets an independent random permutation across the S objects. Trivial
    re-assignments are excluded: the objects and the permutations are redrawn until the
    permuted set of objects differs from the original set (a permutation that only
    re-orders the objects, or swaps equal values, changes nothing and is not a test).

    mismatch        fraction of neurons with sign(s) != sign(s_permuted), where sign(0) = 0
                    is a value of its own: two zeros count as equal.
    opposite_sign   the part of mismatch where the signs are opposite (+1 against -1);
                    the rest is a zero on one side and +-1 on the other.
    """
    names = ["mismatch", "opposite_sign"]
    rows = []
    for K in (2, 3, 4, 5):
        for S in range(2, 11):
            def measure(W_HL):
                """The two mismatch measures for one random object set on the model W_HL."""
                while True:
                    states = np.array(random_states(S, K, D))                # (S, K) feature indices
                    # shuffle each column separately: the same features, re-assigned to objects
                    permuted = np.column_stack([states[np.random.permutation(S), k] for k in range(K)])
                    # accept only if the set of objects really changed (compare as sorted lists of tuples)
                    if sorted(map(tuple, states)) != sorted(map(tuple, permuted)):
                        break
                s, _ = mm.superpose(states.tolist(), W_HL, D)                # original superposition
                s_perm, _ = mm.superpose(permuted.tolist(), W_HL, D)         # after re-assignment
                return [np.mean(np.sign(s) != np.sign(s_perm)),              # mismatch
                        np.mean(np.sign(s) * np.sign(s_perm) == -1)]         # opposite_sign

            np.random.seed(seed_for("fig3a", K, S))
            stats = over_models(measure, lambda: random_weights(K, D), n_models, n_sets)
            rows.append(table_row(names, stats, K=K, S=S, n_models=n_models, n_sets=n_sets))
    return pd.DataFrame(rows)


def similarity_vs_shared(n_models, n_sets, D=10, K=5):
    """Fig. 3b. Fraction of neurons on which two bound states agree, against shared variables m.

    Returns a table with one row per m = 0..K: simulated similarity and the prediction
    1/2 + arcsin(m/K)/pi of Proposition 3.2.
    """
    rows = []
    for m in range(K + 1):
        def measure(W_HL):
            """Share of neurons with equal sign for one random pair of objects sharing m variables."""
            v, v2 = pair_sharing(m, K, D)
            return np.mean(mm.bind_state(v, W_HL, D) == mm.bind_state(v2, W_HL, D))

        np.random.seed(seed_for("fig3b", m))
        stats = over_models(measure, lambda: random_weights(K, D), n_models, n_sets)
        rows.append(table_row(["hamming_similarity"], stats, shared=m, K=K,
                              theory=0.5 + np.arcsin(m / K) / np.pi, n_models=n_models, n_sets=n_sets))
    return pd.DataFrame(rows)


def flip_rate_vs_K(n_models, n_sets, D=10):
    """Fig. 3c. Fraction of neurons that flip when exactly one variable changes.

    Returns a table with one row per K = 2..8: simulated flip rate and the prediction
    arccos((K-1)/K)/pi.
    """
    rows = []
    for K in range(2, 9):
        def measure(W_HL):
            """Share of neurons that change sign for one random pair differing in one variable."""
            v, v2 = pair_sharing(K - 1, K, D)
            return np.mean(mm.bind_state(v, W_HL, D) != mm.bind_state(v2, W_HL, D))

        np.random.seed(seed_for("fig3c", K))
        stats = over_models(measure, lambda: random_weights(K, D), n_models, n_sets)
        rows.append(table_row(["flip_rate"], stats, K=K, theory=np.arccos((K - 1) / K) / np.pi,
                              n_models=n_models, n_sets=n_sets))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- Fig. 6

def superposition_levels(n_models, n_sets, K=3):
    """Fig. 6a and 6b. The paper does not state D for these panels, so D = 5 and D = 10 are both run.

    Returns two tables: the fraction of neurons with |s| <= 1 against S, and, for S = 4,
    the agreement of sign(cue) and sign(s) with the target code at each level of |s|.
    """
    rows_a, rows_b = [], []
    for D in (5, 10):
        # (a) how many neurons are left undecided by the superposition
        for S in range(2, 11):
            def undecided(W_HL):
                """Share of neurons with |s| <= 1 for one random set of S objects."""
                s, _ = mm.superpose(random_states(S, K, D), W_HL, D)
                return np.mean(np.abs(s) <= 1)

            np.random.seed(seed_for("fig6a", D, S))
            stats = over_models(undecided, lambda: random_weights(K, D), n_models, n_sets)
            rows_a.append(table_row(["frac_abs_s_le_1"], stats, D=D, K=K, S=S, n_models=n_models, n_sets=n_sets))

        # (b) what the superposition and a one-variable cue each say about the target (object 0)
        S, levels = 4, (0, 2, 4)

        def agreement(W_HL):
            """Per |s| level: agreement of the cue, then of sign(s), with the target (NaN if level absent).

            As in the paper, zeros of s are set to +1 or -1 at random before the comparison, so
            at |s| = 0 the agreement of sign(s) is at chance (0.5): the superposition says nothing there.
            """
            states = random_states(S, K, D)
            s, hiddens = mm.superpose(states, W_HL, D)
            target = hiddens[0]                                      # bound pattern of the target object
            cue = mm.make_cue_signal([0], states[0], W_HL, D)        # projection of its first variable alone
            sign_s = sign_with_random_ties(s)                        # what the superposition alone suggests;
                                                                     #   zeros are set to +-1 at random, as in the paper
            out = []
            for signal in (cue, sign_s):                             # output order: cue x levels, then sign(s) x levels
                for level in levels:
                    at_level = np.abs(s) == level                    # neurons whose superposition has this magnitude
                    out.append(np.mean(signal[at_level] == target[at_level]) if at_level.any() else np.nan)
            return out

        np.random.seed(seed_for("fig6b", D))
        mean, se, sd = over_models(agreement, lambda: random_weights(K, D), n_models, n_sets)
        for i, level in enumerate(levels):
            j = i + len(levels)                  # position of the sign(s) entry for the same level
            rows_b.append(dict(D=D, K=K, S=S, abs_s=level, n_models=n_models, n_sets=n_sets,
                               cue_vs_target=mean[i], cue_se=se[i], cue_sd_models=sd[i],
                               sign_s_vs_target=mean[j], sign_s_se=se[j], sign_s_sd_models=sd[j]))
    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def cue_quality_vs_K(n_models, n_sets, D=10):
    """Fig. 6c. Agreement between the projection of one cued variable and the full bound state.

    Returns a table with one row per K = 2..8: simulated agreement and the prediction
    1/2 + arcsin(1/sqrt(K))/pi.
    """
    rows = []
    for K in range(2, 9):
        def measure(W_HL):
            """Share of neurons on which a one-variable cue has the sign of the full bound state."""
            v = random_states(1, K, D)[0]
            return np.mean(mm.make_cue_signal([0], v, W_HL, D) == mm.bind_state(v, W_HL, D))

        np.random.seed(seed_for("fig6c", K))
        stats = over_models(measure, lambda: random_weights(K, D), n_models, n_sets)
        rows.append(table_row(["cue_target_agreement"], stats, K=K,
                              theory=0.5 + np.arcsin(1 / np.sqrt(K)) / np.pi, n_models=n_models, n_sets=n_sets))
    return pd.DataFrame(rows)


def main():
    """Run all measurements and write one table per figure panel."""
    # n = (n_models, n_sets)
    n = (int(sys.argv[1]) if len(sys.argv) > 1 else 10, int(sys.argv[2]) if len(sys.argv) > 2 else 100)
    permutation_mismatch(*n).to_csv(f"{RESULTS}/fig3a_permutation_mismatch.csv", index=False)
    similarity_vs_shared(*n).to_csv(f"{RESULTS}/fig3b_similarity.csv", index=False)
    flip_rate_vs_K(*n).to_csv(f"{RESULTS}/fig3c_flip_rate.csv", index=False)
    table_a, table_b = superposition_levels(*n)
    table_a.to_csv(f"{RESULTS}/fig6a_uncertain_fraction.csv", index=False)
    table_b.to_csv(f"{RESULTS}/fig6b_signal_quality.csv", index=False)
    cue_quality_vs_K(*n).to_csv(f"{RESULTS}/fig6c_cue_quality.csv", index=False)
    print(f"wrote fig3a/3b/3c and fig6a/6b/6c tables to results/ ({n[0]} models x {n[1]} object sets)")


if __name__ == "__main__":
    main()
