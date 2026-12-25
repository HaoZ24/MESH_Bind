"""Draw Figs. 3-11 of the paper from the tables in results/.

Every plotted value is read from a CSV written by one of the scripts in experiments/;
nothing is typed in by hand. Figures are written to figures/ as PNG.

Error bars are standard errors across models (see experiments/common.py).

Usage: python make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")                       # draw to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(ROOT, "results")           # input tables
F = os.path.join(ROOT, "figures")           # output figures
os.makedirs(F, exist_ok=True)

# One style for all figures: three text sizes, open frame (left and bottom axis lines only).
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
    "lines.markersize": 4.5, "lines.linewidth": 1.4,
})
MK = ["o", "s", "^", "D", "v", "<", "x"]    # marker shapes, so that series differ by more than colour
S_LIST = [2, 3, 4, 5, 6, 8]                 # numbers of superposed objects in the unbinding grid


def letters(axs):
    """Write the panel letters a, b, c, ... above the top-left corner of each axes.

    Args
        axs : one axes or an array of axes (read in row order)
    """
    for ax, letter in zip(np.ravel(axs), "abcdefgh"):
        ax.text(-0.2, 1.08, letter, transform=ax.transAxes, fontweight="bold", fontsize=10)


def finish(fig, axs, name):
    """Add panel letters, tighten the layout, save the figure as figures/<name>.png and close it."""
    letters(axs)
    fig.tight_layout()
    fig.savefig(f"{F}/{name}.png")
    plt.close(fig)


def cue(g, **conditions):
    """Select rows of the unbinding grid.

    Args
        g            : table read from results/unbinding_grid.csv
        **conditions : column=value filters, e.g. K=3, S=2, n_cue=1
    Returns
        the matching rows; for the no-cue case only the direct read-out baseline is kept
        (the "attractor" baseline rows are dropped)
    """
    for column, value in conditions.items():
        g = g[g[column] == value]
    return g[(g.method == "cue") | (g.method == "direct")]


def fig3():
    """Fig. 3: permutation mismatch (a), similarity preservation (b), flip rate (c)."""
    a = pd.read_csv(f"{R}/fig3a_permutation_mismatch.csv")
    b = pd.read_csv(f"{R}/fig3b_similarity.csv")
    c = pd.read_csv(f"{R}/fig3c_flip_rate.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))

    # (a) mismatch between a superposition and its feature-permuted version, against S
    ax = axs[0]
    for S in range(3, 11, 2):                                   # shade the odd values of S
        ax.axvspan(S - 0.3, S + 0.3, color="#f3d9d9", zorder=0)
    for i, K in enumerate(sorted(a.K.unique())):
        g = a[a.K == K]
        # solid: all mismatching neurons (zero counted as its own value)
        ax.errorbar(g.S, g.mismatch, g.mismatch_se, marker=MK[i], color=f"C{i}", label=f"$K$ = {K}", capsize=0)
        # dotted: only the neurons with opposite signs (+1 against -1)
        ax.plot(g.S, g.opposite_sign, ":", color=f"C{i}", lw=1)
    ax.plot([], [], ":", color="0.3", lw=1, label="opposite signs only")       # legend entry for the dotted lines
    ax.set_xlabel("$S$ (superposed objects)")
    ax.set_ylabel("sign-level mismatch")
    ax.set_ylim(0, 0.6)
    ax.set_xticks(range(2, 11, 2))
    ax.set_title("Permutation mismatch")
    # legend: the K entries first, the dotted entry last
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda j: labels[j].startswith("opposite"))
    ax.legend([handles[j] for j in order], [labels[j] for j in order], ncol=2, loc="upper left",
              columnspacing=0.8, handlelength=1.2, fontsize=6.5, handletextpad=0.4)

    # (b) similarity of two bound states against the number of shared variables
    ax = axs[1]
    slope, intercept = np.polyfit(b.shared, b.hamming_similarity, 1)           # straight-line fit, for reference
    residual = b.hamming_similarity - (slope * b.shared + intercept)
    r2 = 1 - np.sum(residual ** 2) / np.sum((b.hamming_similarity - b.hamming_similarity.mean()) ** 2)
    ax.plot(b.shared, slope * b.shared + intercept, "--", color="0.5", lw=1, label=f"linear fit ($R^2$ = {r2:.3f})")
    ax.plot(b.shared, b.theory, color="C3", lw=1, label=r"$\frac{1}{2}+\frac{1}{\pi}\arcsin\frac{m}{K}$")
    ax.errorbar(b.shared, b.hamming_similarity, b.hamming_similarity_se, fmt="o", color="C0", label="simulation")
    ax.set_xlabel(f"shared variables $m$ (of $K$ = {int(b.K.iloc[0])})")
    ax.set_ylabel("Hamming similarity")
    ax.set_title("Similarity preservation")
    ax.legend(loc="upper left")

    # (c) fraction of neurons that flip when one variable changes, against K
    ax = axs[2]
    ax.plot(c.K, c.theory, color="C3", lw=1, label=r"$\frac{1}{\pi}\arccos\frac{K-1}{K}$")
    ax.errorbar(c.K, c.flip_rate, c.flip_rate_se, fmt="o", color="C0", label="simulation")
    ax.set_xlabel("$K$ (variables)")
    ax.set_ylabel("bit-flip rate")
    ax.set_title("Flip rate, one variable changed")
    ax.legend()

    finish(fig, axs, "fig3_binding_properties")


def fig4():
    """Fig. 4: activation fraction of single binding neurons (coarse coding)."""
    a = pd.read_csv(f"{R}/fig4_activation_fraction.csv")       # one row per neuron
    s = pd.read_csv(f"{R}/fig4_summary.csv")                   # one row per (D, K)
    s = s[s.N_H == 500].sort_values("n_states")
    m = pd.read_csv(f"{R}/fig4c_activation_matrix.csv").values  # 50 neurons x 125 configurations, 0/1
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 1.2]))

    # (a) histogram of the activation fraction over neurons
    ax = axs[0]
    for i, K in enumerate((2, 3, 4)):
        ax.hist(a[(a.D == 10) & (a.K == K)].a, bins=np.linspace(0, 1, 26), histtype="step", lw=1.3,
                label=f"$D$=10, $K$={K}", color=f"C{i}")
    ax.axvline(0.5, color="C3", lw=1)                           # the predicted mean 1/2
    ax.set_xlabel("activation fraction $a_j$")
    ax.set_ylabel("neurons")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)                     # head room for the legend
    ax.set_title("Per-neuron activation fraction")
    ax.legend(loc="upper left")

    # (b) mean activation fraction against the size of the configuration space
    ax = axs[1]
    ax.errorbar(s.n_states, s.mean_a, s.sd_a, fmt="o", color="C0", capsize=2)
    ax.axhline(0.5, color="C3", lw=1)
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("$D^K$ (number of configurations)")
    ax.set_ylabel("mean $a_j$ ($\\pm$ 1 s.d. across neurons)")
    ax.set_title("Mean is 1/2 for all ($D$, $K$)")

    # (c) raw responses: black = neuron active for that configuration
    ax = axs[2]
    ax.imshow(m, aspect="auto", cmap="Greys", interpolation="nearest", vmin=0, vmax=1.4)
    ax.set_xlabel("configuration (of $D^K$ = 125)")
    ax.set_ylabel("neuron")
    ax.set_title("Activation matrix ($D$=5, $K$=3)")

    finish(fig, axs, "fig4_coarse_coding")


def fig5(threshold="NH_0995"):
    """Fig. 5: attractor capacity.

    Args
        threshold : column of results/fig5_critical_NH.csv used as N_H*, the smallest N_H
                    whose mean fixed-point fraction reaches 0.99 / 0.995 / 0.999 / 1
                    ("NH_099", "NH_0995", "NH_0999", "NH_all")
    """
    f = pd.read_csv(f"{R}/fig5_fixed_point_fraction.csv")
    c = pd.read_csv(f"{R}/fig5_critical_NH.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))

    # (a) fraction of configurations that are fixed points, against N_H
    ax = axs[0]
    for i, K in enumerate((2, 3, 4, 5)):
        g = f[(f.D == 5) & (f.K == K)]
        ax.plot(g.N_H, g.fraction, label=f"$K$ = {K} ($D^K$ = {5 ** K})", color=f"C{i}")
    ax.set_xlabel("$N_H$")
    ax.set_ylabel("fraction of $D^K$ configurations\nthat are fixed points")
    ax.set_title("$D$ = 5")
    ax.legend(loc="lower right")

    # (b) critical size against the number of variables
    ax = axs[1]
    for i, D in enumerate((4, 5, 8, 10)):
        g = c[(c.D == D) & c.K.isin([2, 3, 4, 5])]
        ax.plot(g.K, g[threshold], marker=MK[i], label=f"$D$ = {D}")
    ax.set_xlabel("$K$ (number of variables)")
    ax.set_ylabel("$N_H^*$")
    ax.set_xticks([2, 3, 4, 5])
    ax.set_ylim(0, None)
    ax.set_title("$N_H^*$ against $K$")
    ax.legend()

    # (c) critical size against the feature dimension
    ax = axs[2]
    for i, K in enumerate((2, 3)):
        g = c[c.K == K].sort_values("D")
        ax.plot(g.D, g[threshold], marker=MK[i], label=f"$K$ = {K}")
    ax.set_xlabel("$D$ (feature dimension)")
    ax.set_ylabel("$N_H^*$")
    ax.set_ylim(0, None)
    ax.set_title("$N_H^*$ against $D$")
    ax.legend()

    finish(fig, axs, "fig5_attractor_capacity")


def fig6(D=5):
    """Fig. 6: why a cue helps.

    Args
        D : feature dimension used for panels a and b (the tables hold D = 5 and D = 10;
            the paper's panels are matched by D = 5)
    """
    a = pd.read_csv(f"{R}/fig6a_uncertain_fraction.csv")
    a = a[a.D == D]
    b = pd.read_csv(f"{R}/fig6b_signal_quality.csv")
    b = b[b.D == D]
    c = pd.read_csv(f"{R}/fig6c_cue_quality.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))

    # (a) share of neurons that the superposition leaves undecided (|s| <= 1)
    ax = axs[0]
    ax.bar(a.S, a.frac_abs_s_le_1, color=["C0" if S % 2 == 0 else "C3" for S in a.S], width=0.75)
    ax.set_xlabel("$S$ (blue: even, red: odd)")
    ax.set_ylabel("fraction with $|s| \\leq 1$")
    ax.set_xticks(range(2, 11, 2))
    ax.set_title(f"Uncertain neurons ($K$ = 3, $D$ = {D})")

    # (b) how well the cue and the superposition each predict the target, by |s|
    ax = axs[1]
    ax.errorbar(b.abs_s, b.cue_vs_target, b.cue_se, marker="o", color="C1", label="sign(cue) vs target")
    # sign(s) is defined only where s != 0; at |s| = 0 the superposition gives no sign at all
    nz = b[b.abs_s > 0]
    ax.errorbar(nz.abs_s, nz.sign_s_vs_target, nz.sign_s_se, marker="s", color="C0", label="sign($s$) vs target")
    ax.text(0.08, 0.53, "at $|s_j|$ = 0: sign($s$) = 0,\nno information", fontsize=6.5, color="C0", va="bottom")
    ax.axhline(0.5, color="0.7", ls="--", lw=0.8)               # chance level
    ax.set_xticks([0, 2, 4])
    ax.set_xlabel("$|s_j|$")
    ax.set_ylabel("agreement with target")
    ax.set_title("Signal quality ($S$ = 4, $K$ = 3)")
    ax.set_ylim(0.45, 1.25)
    ax.legend(loc="upper left")

    # (c) agreement of a one-variable cue with the full bound state, against K
    ax = axs[2]
    ax.plot(c.K, c.theory, color="C3", lw=1, label=r"$\frac{1}{2}+\frac{1}{\pi}\arcsin\frac{1}{\sqrt{K}}$")
    ax.errorbar(c.K, c.cue_target_agreement, c.cue_target_agreement_se, fmt="o", color="C0", label="simulation")
    ax.set_xlabel("$K$")
    ax.set_ylabel("cue-target agreement")
    ax.set_title("Cue quality")
    ax.legend()

    finish(fig, axs, "fig6_unbinding_mechanism")


def fig7():
    """Fig. 7: unbinding from a superposition of S = 2 objects (D = 20 unless varied)."""
    g = pd.read_csv(f"{R}/unbinding_grid.csv")
    d = pd.read_csv(f"{R}/unbinding_D.csv")
    one = cue(g, S=2, n_cue=1).sort_values("K")                 # S = 2, one cue, K = 2..8
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0))

    # (a) exact match against K
    ax = axs[0, 0]
    ax.errorbar(one.K, one.exact, one.exact_se, marker="o", label="exact match")
    # reference: exact match if the K-1 free variables were recovered independently
    ax.plot(one.K, one.per_variable ** (one.K - 1), color="0.6", lw=1, label="$p^{K-1}$ from per-variable accuracy $p$")
    ax.plot(one.K, 0.5 ** (one.K - 1), "x--", color="C3", lw=0.8, label="chance $(1/S)^{K-1}$")
    ax.set_xlabel("$K$")
    ax.set_ylabel("exact match")
    ax.set_ylim(0, 1.05)
    ax.set_title("$|C|$ = 1, $D$ = 20")
    ax.legend()

    # (b) per-variable accuracy against K
    ax = axs[0, 1]
    ax.errorbar(one.K, one.per_variable, one.per_variable_se, marker="s", color="C2", label="per-variable accuracy")
    ax.axhline(0.5, color="C3", ls="--", lw=0.8, label="chance $1/S$")
    ax.set_xlabel("$K$")
    ax.set_ylabel("per-variable accuracy")
    ax.set_ylim(0.4, 1.02)
    ax.set_title("$|C|$ = 1, $D$ = 20")
    ax.legend()

    # (c) exact match against the feature dimension D
    ax = axs[1, 0]
    for i, K in enumerate((3, 5)):
        h = d[(d.K == K) & (d.S == 2)].sort_values("D")
        ax.errorbar(h.D, h.exact, h.exact_se, marker=MK[i], color=f"C{i}", label=f"$K$ = {K}")
        ax.axhline(0.5 ** (K - 1), color=f"C{i}", ls=":", lw=0.8)        # chance for this K
    ax.set_xlabel("$D$ (feature dimension)")
    ax.set_ylabel("exact match")
    ax.set_ylim(0, 1.05)
    ax.set_title("$|C|$ = 1 (dotted: chance)")
    ax.legend(loc="center right")

    # (d) exact match against K for 0 to 3 cues
    ax = axs[1, 1]
    for n_cue in (0, 1, 2, 3):
        h = cue(g, S=2, n_cue=n_cue).sort_values("K")
        ax.errorbar(h.K, h.exact, h.exact_se, marker=MK[n_cue],
                    color="0.5" if n_cue == 0 else f"C{n_cue - 1}",       # grey dashed = no-cue baseline
                    ls="--" if n_cue == 0 else "-", label=f"$|C|$ = {n_cue}")
    ax.set_xlabel("$K$")
    ax.set_ylabel("exact match")
    ax.set_ylim(0, 1.05)
    ax.set_title("$D$ = 20")
    ax.legend(loc="lower left")

    finish(fig, axs, "fig7_unbinding_S2")


def heatmap(col, name, label):
    """Figs. 8 and 10: accuracy for every (S, |C|) at K = 3, 5, 8, with chance in the first column.

    Args
        col   : "exact" or "per_variable", the accuracy column of the unbinding grid
        name  : output file name without extension
        label : colour-bar label
    """
    g = pd.read_csv(f"{R}/unbinding_grid.csv")
    # three panels whose widths follow their number of columns, plus a narrow axes for the colour bar
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[4, 6, 9, 0.25]))
    n_rows = len(S_LIST)
    for ax, K in zip(axs, (3, 5, 8)):
        # chance level of guessing among the S stored objects
        chance = [(1 / S) ** K if col == "exact" else 1 / S for S in S_LIST]
        # M[i, j] = accuracy for S_LIST[i] and j cues
        M = np.array([[cue(g, K=K, S=S, n_cue=n_cue)[col].iloc[0] for n_cue in range(K)] for S in S_LIST])
        full = np.column_stack([chance, M])                     # chance column + data, for the cell labels

        # data cells occupy x = 1..K (green scale); the chance column occupies x = 0 (grey)
        im = ax.imshow(M, cmap="BuGn", vmin=0, vmax=1, aspect="auto", extent=(0.5, K + 0.5, n_rows - 0.5, -0.5))
        ax.imshow(np.array(chance)[:, None], cmap="Greys", vmin=0, vmax=2, aspect="auto",
                  extent=(-0.5, 0.5, n_rows - 0.5, -0.5))
        ax.set_xlim(-0.5, K + 0.5)

        # print every value in its cell, without the leading zero; white text on dark cells
        for i in range(n_rows):
            for j in range(K + 1):
                value = full[i, j]
                ax.text(j, i, f"{value:.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=6.5 if K < 8 else 5.5, color="white" if (j > 0 and value > 0.6) else "black")

        ax.axvline(1.5, color="black", ls="--", lw=0.8)         # separates the no-cue baseline from the cued columns
        ax.set_xticks(range(K + 1))
        ax.set_xticklabels(["ch."] + list(range(K)))            # "ch." = chance, then |C| = 0..K-1
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(S_LIST if K == 3 else [])            # S labels on the leftmost panel only
        ax.set_title(f"$K$ = {K}")
        ax.set_xlabel("number of cues $|C|$")
        for spine in ax.spines.values():
            spine.set_visible(False)
    axs[0].set_ylabel("$S$ (superposed objects)")
    fig.colorbar(im, cax=axs[3], label=label)
    fig.tight_layout()
    fig.savefig(f"{F}/{name}.png")
    plt.close(fig)


def fig9():
    """Fig. 9: exact match against S (a), K (b), D (c) and the number of cues (d)."""
    g = pd.read_csv(f"{R}/unbinding_grid.csv")
    d = pd.read_csv(f"{R}/unbinding_D.csv")
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2))
    small_legend = dict(ncol=2, loc="upper center", fontsize=6.5, columnspacing=0.6)

    # (a) against S, one line per K, one cue
    colours = plt.cm.viridis(np.linspace(0, 0.95, 7))
    for i, K in enumerate(range(2, 9)):
        h = cue(g, K=K, n_cue=1).sort_values("S")
        axs[0].plot(h.S, h.exact, marker="o", ms=3, color=colours[i], label=f"$K$={K}")
    axs[0].set_xlabel("$S$")
    axs[0].set_title("$|C|$ = 1")
    axs[0].set_xticks(S_LIST)
    axs[0].legend(ncol=4, fontsize=5.5, loc="upper center", columnspacing=0.5, handlelength=1)

    for i, S in enumerate((2, 3, 4, 6)):
        # (b) against K, one line per S, one cue
        h = cue(g, S=S, n_cue=1).sort_values("K")
        axs[1].plot(h.K, h.exact, marker=MK[i], label=f"$S$ = {S}")
        # (d) against the number of cues, one line per S, K = 5
        h = cue(g, K=5, S=S)
        h = h[h.n_cue >= 1].sort_values("n_cue")
        axs[3].plot(h.n_cue, h.exact, marker=MK[i], label=f"$S$ = {S}")
    axs[1].set_xlabel("$K$")
    axs[1].set_title("$|C|$ = 1")
    axs[1].set_xticks(range(2, 9, 2))
    axs[1].legend(**small_legend)
    axs[3].set_xlabel("$|C|$ (number of cues)")
    axs[3].set_title("$K$ = 5")
    axs[3].set_xticks([1, 2, 3, 4])
    axs[3].legend(**small_legend)

    # (c) against D, one line per S, K = 3, one cue
    for i, S in enumerate((2, 3, 4)):
        h = d[(d.K == 3) & (d.S == S)].sort_values("D")
        axs[2].plot(h.D, h.exact, marker=MK[i], label=f"$S$ = {S}")
    axs[2].set_xlabel("$D$")
    axs[2].set_title("$K$ = 3, $|C|$ = 1")
    axs[2].legend(**small_legend)

    for ax in axs:                                              # same y range everywhere; room above 1 for legends
        ax.set_ylim(-0.02, 1.42)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_ylabel("exact match")

    finish(fig, axs, "fig9_scaling_trends")


def fig11():
    """Fig. 11: unbinding when the stored objects differ on only 2 (a) or 3 (b) variables."""
    s = pd.read_csv(f"{R}/unbinding_shared.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, n_diff in zip(axs, (2, 3)):
        for i, S in enumerate(range(2, 9)):
            h = s[(s.n_diff == n_diff) & (s.S == S)].sort_values("K")
            ax.errorbar(h.K, h.exact, h.exact_se, marker=MK[i], label=f"$S$ = {S}")
        ax.set_xlabel("$K$")
        ax.set_ylabel("exact match")
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(f"{n_diff} features vary")
    axs[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))  # one legend, outside the right panel
    finish(fig, axs, "fig11_shared_features")


def main():
    """Draw every figure."""
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    heatmap("exact", "fig8_exact_match", "exact match")
    fig9()
    heatmap("per_variable", "fig10_per_variable", "per-variable accuracy")
    fig11()
    print("figures written to figures/")


if __name__ == "__main__":
    main()
