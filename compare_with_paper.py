"""Compare the re-run experiments (results/*.csv) with the numbers reported in the paper.

Writes results/comparison_with_paper.csv (one row per compared number) and prints a summary
per figure. 'diff' is re-run minus paper; 'se' is the standard error of the re-run value.

Usage: python compare_with_paper.py
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "paper_values"))
import paper_values as P  # noqa: E402

R = os.path.join(ROOT, "results")
rows = []


def add(fig, what, paper, new, se=np.nan, source="READ"):
    """Record one compared number. source: TEXT (printed in the paper), READ (read off a plot), FORMULA."""
    rows.append(dict(figure=fig, quantity=what, paper=paper, rerun=new, se=se, diff=new - paper, source=source))


def cue_row(g, K, S, c, method="cue"):
    """Row of the unbinding grid for (K, S, |C| = c); the no-cue baseline uses direct read-out."""
    m = method if c > 0 else "direct"
    return g[(g.K == K) & (g.S == S) & (g.n_cue == c) & (g.method == m)].iloc[0]


grid = pd.read_csv(f"{R}/unbinding_grid.csv")
grid = grid[grid.D == 20]

# Figs. 8 and 10: heat maps
for K in (3, 5, 8):
    for i, S in enumerate(P.S_LIST):
        for c in range(K):
            r = cue_row(grid, K, S, c)
            add("Fig8", f"exact K={K} S={S} |C|={c}", P.FIG8_EXACT[K][i][c], r.exact, r.exact_se, "TEXT")
            add("Fig10", f"per-variable K={K} S={S} |C|={c}", P.FIG10_PER_VARIABLE[K][i][c],
                r.per_variable, r.per_variable_se, "TEXT")

# Fig. 7
for K, v in P.FIG7A_EXACT.items():
    r = cue_row(grid, K, 2, 1)
    add("Fig7a", f"exact K={K} S=2 |C|=1", v, r.exact, r.exact_se)
    add("Fig7b", f"per-variable K={K} S=2 |C|=1", P.FIG7B_PER_VARIABLE[K], r.per_variable, r.per_variable_se)
for c, d in P.FIG7D_EXACT.items():
    for K, v in d.items():
        r = cue_row(grid, K, 2, c)
        add("Fig7d", f"exact K={K} S=2 |C|={c}", v, r.exact, r.exact_se)
ds = pd.read_csv(f"{R}/unbinding_D.csv")
for K, d in P.FIG7C_EXACT.items():
    for D, v in d.items():
        r = ds[(ds.K == K) & (ds.S == 2) & (ds.D == D)].iloc[0]
        add("Fig7c", f"exact K={K} S=2 D={D}", v, r.exact, r.exact_se)

# Fig. 9
for K, d in P.FIG9A_EXACT.items():
    for S, v in d.items():
        r = cue_row(grid, K, S, 1)
        add("Fig9a", f"exact K={K} S={S} |C|=1", v, r.exact, r.exact_se)
for S, d in P.FIG9C_EXACT.items():
    for D, v in d.items():
        r = ds[(ds.K == 3) & (ds.S == S) & (ds.D == D)].iloc[0]
        add("Fig9c", f"exact K=3 S={S} D={D}", v, r.exact, r.exact_se)

# Fig. 11
sh = pd.read_csv(f"{R}/unbinding_shared.csv")
for nd, d in P.FIG11_EXACT.items():
    for S, dd in d.items():
        for K, v in dd.items():
            r = sh[(sh.n_diff == nd) & (sh.S == S) & (sh.K == K)].iloc[0]
            add("Fig11", f"exact n_diff={nd} S={S} K={K}", v, r.exact, r.exact_se)

# Fig. 5
crit = pd.read_csv(f"{R}/fig5_critical_NH.csv").set_index(["D", "K"])
for (D, K), v in P.FIG5_NH_STAR.items():
    for col in ("NH_099", "NH_0995", "NH_0999"):
        add(f"Fig5[{col}]", f"N_H* D={D} K={K}", v, crit.loc[(D, K), col])

# Fig. 3
a = pd.read_csv(f"{R}/fig3a_permutation_mismatch.csv")
# mismatch = zeros kept as a third value; mismatch_random_ties = the measure behind the paper's curve
for col in ("mismatch", "mismatch_random_ties"):
    for K, d in P.FIG3A_MISMATCH.items():
        for S, v in d.items():
            r = a[(a.K == K) & (a.S == S)].iloc[0]
            add(f"Fig3a[{col}]", f"mismatch K={K} S={S}", v, r[col], r[col + "_se"])
b = pd.read_csv(f"{R}/fig3b_similarity.csv")
slope, icpt = np.polyfit(b.shared, b.hamming_similarity, 1)
r2 = 1 - np.sum((b.hamming_similarity - (slope * b.shared + icpt)) ** 2) / np.sum(
    (b.hamming_similarity - b.hamming_similarity.mean()) ** 2)
add("Fig3b", "R^2 of linear fit", P.FIG3B_LINEAR_R2, r2, source="TEXT")
for _, r in b.iterrows():
    add("Fig3b", f"similarity, {int(r.shared)} shared, vs formula", r.theory, r.hamming_similarity, r.hamming_similarity_se, "FORMULA")
for _, r in pd.read_csv(f"{R}/fig3c_flip_rate.csv").iterrows():
    add("Fig3c", f"flip rate K={int(r.K)} vs formula", r.theory, r.flip_rate, r.flip_rate_se, "FORMULA")

# Fig. 6
f6a = pd.read_csv(f"{R}/fig6a_uncertain_fraction.csv")
f6b = pd.read_csv(f"{R}/fig6b_signal_quality.csv")
for D in (5, 10):
    for S, v in P.FIG6A_FRACTION.items():
        r = f6a[(f6a.D == D) & (f6a.S == S)].iloc[0]
        add(f"Fig6a[D={D}]", f"fraction |s|<=1 S={S}", v, r.frac_abs_s_le_1, r.frac_abs_s_le_1_se)
    for lvl in (0, 2, 4):
        r = f6b[(f6b.D == D) & (f6b.abs_s == lvl)].iloc[0]
        add(f"Fig6b[D={D}]", f"cue vs target |s|={lvl}", P.FIG6B["cue"][lvl], r.cue_vs_target, r.cue_se)
        add(f"Fig6b[D={D}]", f"sign(s) vs target |s|={lvl}", P.FIG6B["sign_s"][lvl], r.sign_s_vs_target, r.sign_s_se)
for _, r in pd.read_csv(f"{R}/fig6c_cue_quality.csv").iterrows():
    add("Fig6c", f"cue-target agreement K={int(r.K)} vs formula", r.theory, r.cue_target_agreement, r.cue_target_agreement_se, "FORMULA")

# Fig. 4
s4 = pd.read_csv(f"{R}/fig4_summary.csv")
r = s4[s4.N_H == 200].iloc[0]
add("Fig4", "mean activation fraction D=5 K=3 N_H=200", P.TEXT_MEAN_ACTIVATION, r.mean_a,
    r.sd_a / np.sqrt(200), "TEXT")
for _, r in s4[s4.N_H == 500].iterrows():
    add("Fig4", f"mean activation fraction D={int(r.D)} K={int(r.K)} vs 1/2", 0.5, r.mean_a,
        r.sd_a / np.sqrt(500), "FORMULA")

df = pd.DataFrame(rows)
df.to_csv(f"{R}/comparison_with_paper.csv", index=False)
pd.set_option("display.width", 200)
summ = df.groupby("figure").agg(n=("diff", "size"), mean_diff=("diff", "mean"),
                                mean_abs_diff=("diff", lambda x: x.abs().mean()),
                                max_abs_diff=("diff", lambda x: x.abs().max()),
                                n_over_005=("diff", lambda x: int((x.abs() > 0.05).sum())),
                                n_over_010=("diff", lambda x: int((x.abs() > 0.10).sum())))
print(summ.round(3).to_string())
