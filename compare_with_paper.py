"""Compare the re-run experiments (results/*.csv) with the numbers reported in the paper.

Writes results/comparison_with_paper.csv, one row per compared number:
    figure    which figure (and, in brackets, which variant of the re-run) the number belongs to
    quantity  what the number is
    paper     the value in the paper (see paper_values/paper_values.py for how it was obtained)
    rerun     the value from results/
    se        standard error of the re-run value (across models)
    diff      rerun - paper
    source    TEXT = printed in the paper, READ = read by eye from a plot, FORMULA = closed form
and prints a summary per figure.

Usage: python compare_with_paper.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "paper_values"))
import paper_values as P  # noqa: E402     (the transcribed numbers of the paper)

R = os.path.join(ROOT, "results")
rows = []           # filled by add(); becomes the comparison table


def add(fig, what, paper, new, se=np.nan, source="READ"):
    """Record one compared number.

    Args
        fig    : figure label, e.g. "Fig8" or "Fig6a[D=5]"
        what   : description of the quantity
        paper  : value in the paper
        new    : value from the re-run
        se     : standard error of the re-run value (NaN if not available)
        source : "TEXT", "READ" or "FORMULA" (see module docstring)
    """
    rows.append(dict(figure=fig, quantity=what, paper=paper, rerun=new, se=se, diff=new - paper, source=source))


def cue_row(g, K, S, n_cue):
    """Return the row of the unbinding grid for (K, S, |C| = n_cue).

    For n_cue = 0 the direct read-out baseline is used (as in the caption of Fig. 8).
    """
    method = "cue" if n_cue > 0 else "direct"
    return g[(g.K == K) & (g.S == S) & (g.n_cue == n_cue) & (g.method == method)].iloc[0]


def compare_unbinding():
    """Figs. 7-11: unbinding accuracies."""
    grid = pd.read_csv(f"{R}/unbinding_grid.csv")           # K x S x |C| at D = 20
    by_D = pd.read_csv(f"{R}/unbinding_D.csv")              # sweep over D, one cue
    shared = pd.read_csv(f"{R}/unbinding_shared.csv")       # objects sharing most features

    # Figs. 8 and 10: every heat-map cell (rows of the paper's tables are S, columns are |C|)
    for K in (3, 5, 8):
        for i, S in enumerate(P.S_LIST):
            for n_cue in range(K):
                r = cue_row(grid, K, S, n_cue)
                add("Fig8", f"exact K={K} S={S} |C|={n_cue}", P.FIG8_EXACT[K][i][n_cue], r.exact, r.exact_se, "TEXT")
                add("Fig10", f"per-variable K={K} S={S} |C|={n_cue}", P.FIG10_PER_VARIABLE[K][i][n_cue],
                    r.per_variable, r.per_variable_se, "TEXT")

    # Fig. 7: S = 2. Panels a, b: one cue against K. Panel d: 0-3 cues against K. Panel c: against D.
    for K, value in P.FIG7A_EXACT.items():
        r = cue_row(grid, K, 2, 1)
        add("Fig7a", f"exact K={K} S=2 |C|=1", value, r.exact, r.exact_se)
        add("Fig7b", f"per-variable K={K} S=2 |C|=1", P.FIG7B_PER_VARIABLE[K], r.per_variable, r.per_variable_se)
    for n_cue, by_K in P.FIG7D_EXACT.items():
        for K, value in by_K.items():
            r = cue_row(grid, K, 2, n_cue)
            add("Fig7d", f"exact K={K} S=2 |C|={n_cue}", value, r.exact, r.exact_se)
    for K, by_dim in P.FIG7C_EXACT.items():
        for D, value in by_dim.items():
            r = by_D[(by_D.K == K) & (by_D.S == 2) & (by_D.D == D)].iloc[0]
            add("Fig7c", f"exact K={K} S=2 D={D}", value, r.exact, r.exact_se)

    # Fig. 9: panel a, one cue against S for several K; panel c, K = 3 against D for several S
    for K, by_S in P.FIG9A_EXACT.items():
        for S, value in by_S.items():
            r = cue_row(grid, K, S, 1)
            add("Fig9a", f"exact K={K} S={S} |C|=1", value, r.exact, r.exact_se)
    for S, by_dim in P.FIG9C_EXACT.items():
        for D, value in by_dim.items():
            r = by_D[(by_D.K == 3) & (by_D.S == S) & (by_D.D == D)].iloc[0]
            add("Fig9c", f"exact K=3 S={S} D={D}", value, r.exact, r.exact_se)

    # Fig. 11: only n_diff variables differ between the stored objects
    for n_diff, by_S in P.FIG11_EXACT.items():
        for S, by_K in by_S.items():
            for K, value in by_K.items():
                r = shared[(shared.n_diff == n_diff) & (shared.S == S) & (shared.K == K)].iloc[0]
                add("Fig11", f"exact n_diff={n_diff} S={S} K={K}", value, r.exact, r.exact_se)


def compare_capacity():
    """Fig. 5: critical binding-layer size N_H*.

    The paper does not state its criterion, so its values are compared with the re-run
    N_H* at three thresholds of the fixed-point fraction (0.99, 0.995, 0.999).
    """
    crit = pd.read_csv(f"{R}/fig5_critical_NH.csv").set_index(["D", "K"])
    for (D, K), value in P.FIG5_NH_STAR.items():
        for col in ("NH_099", "NH_0995", "NH_0999"):
            add(f"Fig5[{col}]", f"N_H* D={D} K={K}", value, crit.loc[(D, K), col])


def compare_binding_properties():
    """Figs. 3 and 6: properties of the binding operation and of the cue."""
    # Fig. 3a. The repository's measure differs from the paper's on purpose (zeros kept as a
    # value of their own, trivial permutations excluded; see REPRODUCTION.md), so a difference
    # here is expected and is not a failure to reproduce.
    a = pd.read_csv(f"{R}/fig3a_permutation_mismatch.csv")
    for K, by_S in P.FIG3A_MISMATCH.items():
        for S, value in by_S.items():
            r = a[(a.K == K) & (a.S == S)].iloc[0]
            add("Fig3a[different measure]", f"mismatch K={K} S={S}", value, r.mismatch, r.mismatch_se)

    # Fig. 3b: R^2 of a straight-line fit (quoted in the paper), and each point against Proposition 3.2
    b = pd.read_csv(f"{R}/fig3b_similarity.csv")
    slope, intercept = np.polyfit(b.shared, b.hamming_similarity, 1)
    residual = b.hamming_similarity - (slope * b.shared + intercept)
    r2 = 1 - np.sum(residual ** 2) / np.sum((b.hamming_similarity - b.hamming_similarity.mean()) ** 2)
    add("Fig3b", "R^2 of linear fit", P.FIG3B_LINEAR_R2, r2, source="TEXT")
    for _, r in b.iterrows():
        add("Fig3b", f"similarity, {int(r.shared)} shared, vs formula", r.theory, r.hamming_similarity,
            r.hamming_similarity_se, "FORMULA")

    # Fig. 3c: flip rate against its closed form
    for _, r in pd.read_csv(f"{R}/fig3c_flip_rate.csv").iterrows():
        add("Fig3c", f"flip rate K={int(r.K)} vs formula", r.theory, r.flip_rate, r.flip_rate_se, "FORMULA")

    # Fig. 6a, 6b: the paper does not state D, so both D = 5 and D = 10 are compared
    f6a = pd.read_csv(f"{R}/fig6a_uncertain_fraction.csv")
    f6b = pd.read_csv(f"{R}/fig6b_signal_quality.csv")
    for D in (5, 10):
        for S, value in P.FIG6A_FRACTION.items():
            r = f6a[(f6a.D == D) & (f6a.S == S)].iloc[0]
            add(f"Fig6a[D={D}]", f"fraction |s|<=1 S={S}", value, r.frac_abs_s_le_1, r.frac_abs_s_le_1_se)
        for level in (0, 2, 4):
            r = f6b[(f6b.D == D) & (f6b.abs_s == level)].iloc[0]
            add(f"Fig6b[D={D}]", f"cue vs target |s|={level}", P.FIG6B["cue"][level], r.cue_vs_target, r.cue_se)
            if level > 0:       # at |s| = 0 the repository keeps sign(s) = 0 (the paper broke ties at random)
                add(f"Fig6b[D={D}]", f"sign(s) vs target |s|={level}", P.FIG6B["sign_s"][level],
                    r.sign_s_vs_target, r.sign_s_se)

    # Fig. 6c: cue quality against its closed form
    for _, r in pd.read_csv(f"{R}/fig6c_cue_quality.csv").iterrows():
        add("Fig6c", f"cue-target agreement K={int(r.K)} vs formula", r.theory, r.cue_target_agreement,
            r.cue_target_agreement_se, "FORMULA")


def compare_coarse_coding():
    """Fig. 4: mean activation fraction of the binding neurons (Proposition 3.3 predicts 1/2)."""
    s4 = pd.read_csv(f"{R}/fig4_summary.csv")
    # the value quoted in the text of the paper (D = 5, K = 3, N_H = 200)
    r = s4[s4.N_H == 200].iloc[0]
    add("Fig4", "mean activation fraction D=5 K=3 N_H=200", P.TEXT_MEAN_ACTIVATION, r.mean_a,
        r.sd_a / np.sqrt(200), "TEXT")                      # se of a mean over 200 neurons
    # every (D, K) of the figure against the prediction 1/2
    for _, r in s4[s4.N_H == 500].iterrows():
        add("Fig4", f"mean activation fraction D={int(r.D)} K={int(r.K)} vs 1/2", 0.5, r.mean_a,
            r.sd_a / np.sqrt(500), "FORMULA")


def main():
    """Collect all comparisons, write the table and print one summary line per figure."""
    compare_unbinding()
    compare_capacity()
    compare_binding_properties()
    compare_coarse_coding()

    df = pd.DataFrame(rows)
    df.to_csv(f"{R}/comparison_with_paper.csv", index=False)

    # per figure: number of compared values, mean signed and absolute difference, largest
    # absolute difference, and how many values differ by more than 0.05 and 0.10
    pd.set_option("display.width", 200)
    summary = df.groupby("figure").agg(
        n=("diff", "size"),
        mean_diff=("diff", "mean"),
        mean_abs_diff=("diff", lambda x: x.abs().mean()),
        max_abs_diff=("diff", lambda x: x.abs().max()),
        n_over_005=("diff", lambda x: int((x.abs() > 0.05).sum())),
        n_over_010=("diff", lambda x: int((x.abs() > 0.10).sum())))
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
