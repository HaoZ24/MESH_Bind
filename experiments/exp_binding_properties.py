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

Each function returns a table; main() writes them to results/fig3*.csv and results/fig6*.csv.

Usage
    python experiments/exp_binding_properties.py [n_nets]
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, mean_se, mm, random_states, seed_for, sign_with_random_ties

N_H = 1000


def random_weights(K, D):
    """Random projections only; the read-out weights are not needed for these measurements."""
    return [np.random.randn(N_H, D) for _ in range(K)]


def pair_sharing(m, K, D):
    """Two objects that agree on m randomly chosen variables and differ on the other K - m."""
    v = np.random.randint(D, size=K)
    v2 = v.copy()
    differ = np.random.permutation(K)[m:]
    v2[differ] = (v[differ] + np.random.randint(1, D, size=len(differ))) % D
    return v.tolist(), v2.tolist()


# ---------------------------------------------------------------------------------- Fig. 3

def permutation_mismatch(n_nets, D=10):
    """Fig. 3a. Every variable gets an independent, uniformly random permutation across the S objects.

    mismatch               fraction of neurons with sign(s) != sign(s_permuted), where
                           sign(0) = 0 is a value of its own: two zeros count as equal.
    opposite_sign          the part of mismatch where the signs are opposite (+1 against -1);
                           the rest is a zero on one side and +-1 on the other.
    The next two columns are kept only to compare with the figure in the paper, which set
    zeros to +-1 at random before comparing:
    mismatch_random_ties   the paper's measure
    ties_only_control      the paper's measure applied to the *same* superposition twice,
                           i.e. the part of it that is produced by the random ties alone
    """
    rows = []
    for K in (2, 3, 4, 5):
        for S in range(2, 11):
            np.random.seed(seed_for("fig3a", K, S))
            values = {"mismatch": [], "opposite_sign": [], "mismatch_random_ties": [], "ties_only_control": []}
            for _ in range(n_nets):
                W_HL = random_weights(K, D)
                states = np.array(random_states(S, K, D))
                permuted = np.column_stack([states[np.random.permutation(S), k] for k in range(K)])
                s, _ = mm.superpose(states.tolist(), W_HL, D)
                s_perm, _ = mm.superpose(permuted.tolist(), W_HL, D)
                values["mismatch"].append(np.mean(np.sign(s) != np.sign(s_perm)))
                values["opposite_sign"].append(np.mean(np.sign(s) * np.sign(s_perm) == -1))
                values["mismatch_random_ties"].append(
                    np.mean(sign_with_random_ties(s) != sign_with_random_ties(s_perm)))
                values["ties_only_control"].append(
                    np.mean(sign_with_random_ties(s) != sign_with_random_ties(s)))
            row = dict(K=K, S=S, n=n_nets)
            for name, v in values.items():
                row[name], row[name + "_se"] = mean_se(v)
            rows.append(row)
    return pd.DataFrame(rows)


def similarity_vs_shared(n_nets, D=10, K=5):
    """Fig. 3b. Fraction of neurons on which two bound states agree, against shared variables m."""
    rows = []
    for m in range(K + 1):
        np.random.seed(seed_for("fig3b", m))
        agree = []
        for _ in range(n_nets):
            W_HL = random_weights(K, D)
            v, v2 = pair_sharing(m, K, D)
            agree.append(np.mean(mm.bind_state(v, W_HL, D) == mm.bind_state(v2, W_HL, D)))
        mu, se = mean_se(agree)
        rows.append(dict(shared=m, K=K, hamming_similarity=mu, se=se,
                         theory=0.5 + np.arcsin(m / K) / np.pi, n=n_nets))
    return pd.DataFrame(rows)


def flip_rate_vs_K(n_nets, D=10):
    """Fig. 3c. Fraction of neurons that flip when exactly one variable changes."""
    rows = []
    for K in range(2, 9):
        np.random.seed(seed_for("fig3c", K))
        flips = []
        for _ in range(n_nets):
            W_HL = random_weights(K, D)
            v, v2 = pair_sharing(K - 1, K, D)
            flips.append(np.mean(mm.bind_state(v, W_HL, D) != mm.bind_state(v2, W_HL, D)))
        mu, se = mean_se(flips)
        rows.append(dict(K=K, flip_rate=mu, se=se, theory=np.arccos((K - 1) / K) / np.pi, n=n_nets))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------- Fig. 6

def superposition_levels(n_nets, K=3):
    """Fig. 6a and 6b. The paper does not state D for these panels, so D = 5 and D = 10 are both run.

    Returns two tables: the fraction of neurons with |s| <= 1 against S, and, for S = 4,
    the agreement of sign(cue) and sign(s) with the target code at each level of |s|.
    """
    rows_a, rows_b = [], []
    for D in (5, 10):
        # (a) how many neurons are left undecided by the superposition
        for S in range(2, 11):
            np.random.seed(seed_for("fig6a", D, S))
            frac = []
            for _ in range(n_nets):
                s, _ = mm.superpose(random_states(S, K, D), random_weights(K, D), D)
                frac.append(np.mean(np.abs(s) <= 1))
            mu, se = mean_se(frac)
            rows_a.append(dict(D=D, K=K, S=S, frac_abs_s_le_1=mu, se=se, n=n_nets))

        # (b) what the superposition and a one-variable cue each say about the target (object 0)
        S = 4
        np.random.seed(seed_for("fig6b", D))
        agree = {}                                 # |s| level -> list of (cue agreement, sign(s) agreement)
        for _ in range(n_nets):
            W_HL = random_weights(K, D)
            states = random_states(S, K, D)
            s, hiddens = mm.superpose(states, W_HL, D)
            target = hiddens[0]
            cue = mm.make_cue_signal([0], states[0], W_HL, D)
            sign_s = sign_with_random_ties(s)
            for level in (0, 2, 4):
                at_level = np.abs(s) == level
                if at_level.any():
                    agree.setdefault(level, []).append((np.mean(cue[at_level] == target[at_level]),
                                                        np.mean(sign_s[at_level] == target[at_level])))
        for level, v in sorted(agree.items()):
            v = np.array(v)
            cue_mu, cue_se = mean_se(v[:, 0])
            s_mu, s_se = mean_se(v[:, 1])
            rows_b.append(dict(D=D, K=K, S=S, abs_s=level, cue_vs_target=cue_mu, cue_se=cue_se,
                               sign_s_vs_target=s_mu, sign_s_se=s_se, n=len(v)))
    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def cue_quality_vs_K(n_nets, D=10):
    """Fig. 6c. Agreement between the projection of one cued variable and the full bound state."""
    rows = []
    for K in range(2, 9):
        np.random.seed(seed_for("fig6c", K))
        agree = []
        for _ in range(n_nets):
            W_HL = random_weights(K, D)
            v = random_states(1, K, D)[0]
            agree.append(np.mean(mm.make_cue_signal([0], v, W_HL, D) == mm.bind_state(v, W_HL, D)))
        mu, se = mean_se(agree)
        rows.append(dict(K=K, cue_target_agreement=mu, se=se,
                         theory=0.5 + np.arcsin(1 / np.sqrt(K)) / np.pi, n=n_nets))
    return pd.DataFrame(rows)


def main():
    n_nets = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    permutation_mismatch(n_nets).to_csv(f"{RESULTS}/fig3a_permutation_mismatch.csv", index=False)
    similarity_vs_shared(n_nets).to_csv(f"{RESULTS}/fig3b_similarity.csv", index=False)
    flip_rate_vs_K(n_nets).to_csv(f"{RESULTS}/fig3c_flip_rate.csv", index=False)
    table_a, table_b = superposition_levels(n_nets)
    table_a.to_csv(f"{RESULTS}/fig6a_uncertain_fraction.csv", index=False)
    table_b.to_csv(f"{RESULTS}/fig6b_signal_quality.csv", index=False)
    cue_quality_vs_K(n_nets).to_csv(f"{RESULTS}/fig6c_cue_quality.csv", index=False)
    print("wrote fig3a/3b/3c and fig6a/6b/6c tables to results/")


if __name__ == "__main__":
    main()
