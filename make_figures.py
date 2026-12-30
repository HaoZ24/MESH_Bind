"""Draw Figs. 3-11 of the paper from the tables in results/.

Every plotted value is read from a CSV written by one of the scripts in experiments/;
nothing is typed in by hand. Figures are written to figures/ as PNG.

Error bars are standard errors across models (see experiments/common.py).

All figures share one style, defined once below:
    - one colour palette (named constants) and one teal colour map for the heat maps
    - open frame (left and bottom axis lines only), the same line and marker weights
    - three text sizes: titles and axis labels 9 pt, legends 7.5 pt, tick labels 8 pt
    - legends are placed in empty parts of the panel, never over data

Usage: python make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")                       # draw to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

ROOT = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(ROOT, "results")           # input tables
F = os.path.join(ROOT, "figures")           # output figures
os.makedirs(F, exist_ok=True)

# ----------------------------------------------------------------------------------------------
# Shared style
# ----------------------------------------------------------------------------------------------

# Named colours. Each has one role in every figure.
BLUE = "#2B5F8A"        # simulation points; first series
AMBER = "#E08E45"       # second series
TEAL = "#1F9E8C"        # third series; base hue of the heat maps
BRICK = "#C8553D"       # fourth series
PURPLE = "#7B6BA5"
SLATE = "#6C757D"
OCHRE = "#B79B3C"
SERIES = [BLUE, AMBER, TEAL, BRICK, PURPLE, SLATE, OCHRE]     # order used for K = 2, 3, ... or S = 2, 3, ...

CORAL = "#E0604C"       # closed-form predictions and reference values
GREY = "#9AA0A6"        # chance levels and other guide lines
TEAL_DARK = "#0B5D51"
TEAL_LIGHT = "#A9DCD3"
CREAM = "#F5E6C8"       # "inactive" in the activation matrix

MARKERS = ["o", "s", "^", "D", "v", "<", "P"]                 # so that series differ by more than colour

# Heat-map colours: white (0) through teal to dark green (1).
HEAT = LinearSegmentedColormap.from_list("mesh_teal", ["#FFFFFF", "#D9F0EB", "#8DD3C7", TEAL, TEAL_DARK, "#053B33"])
# Ordered series (Fig. 9a, K = 2..8): amber -> teal -> navy.
RAMP = LinearSegmentedColormap.from_list("mesh_ramp", ["#E0A458", TEAL, "#16324F"])

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"] if any(f.name == "Inter" for f in font_manager.fontManager.ttflist)
                   else ["DejaVu Sans"],                       # Inter if installed, else matplotlib's default
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "legend.frameon": False,
    "legend.handlelength": 1.6, "legend.handletextpad": 0.5, "legend.borderaxespad": 0.3,
    "axes.titlelocation": "left", "axes.titlepad": 6,
    "axes.spines.top": False, "axes.spines.right": False,     # open frame
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "lines.linewidth": 1.5, "lines.markersize": 5,
    "lines.markeredgecolor": "white", "lines.markeredgewidth": 0.6,   # thin white rim separates overlapping markers
    "errorbar.capsize": 0,
    "axes.prop_cycle": plt.cycler(color=SERIES),
    "savefig.dpi": 300, "savefig.bbox": "tight", "figure.facecolor": "white",
})

S_LIST = [2, 3, 4, 5, 6, 8]                 # numbers of superposed objects in the unbinding grid


def letters(axs):
    """Write the panel letters a, b, c, ... outside the top-left corner of each axes.

    Args
        axs : one axes or an array of axes (read in row order)
    """
    for ax, letter in zip(np.ravel(axs), "abcdefgh"):
        ax.text(-0.24, 1.06, letter, transform=ax.transAxes, fontweight="bold", fontsize=10.5, va="bottom")


def finish(fig, axs, name):
    """Add panel letters, tighten the layout, save the figure as figures/<name>.png and close it."""
    letters(axs)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(f"{F}/{name}.png")
    plt.close(fig)


def chance_line(ax, y, label=None):
    """Horizontal dashed grey line marking a chance level."""
    ax.axhline(y, color=GREY, ls="--", lw=1, zorder=0, label=label)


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


# ----------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------

def fig3():
    """Fig. 3: permutation mismatch (a), similarity preservation (b), flip rate (c)."""
    a = pd.read_csv(f"{R}/fig3a_permutation_mismatch.csv")
    b = pd.read_csv(f"{R}/fig3b_similarity.csv")
    c = pd.read_csv(f"{R}/fig3c_flip_rate.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))

    # (a) mismatch between a superposition and its feature-permuted version, against S
    ax = axs[0]
    for S in range(3, 11, 2):                                   # light bands mark the odd values of S
        ax.axvspan(S - 0.3, S + 0.3, color="#F3E3DF", zorder=0, lw=0)
    for i, K in enumerate(sorted(a.K.unique())):
        g = a[a.K == K]
        ax.errorbar(g.S, g.mismatch, g.mismatch_se, marker=MARKERS[i], color=SERIES[i], label=f"$K$ = {K}")
    ax.set_xlabel("$S$ (superposed objects)")
    ax.set_ylabel("sign-level mismatch")
    ax.set_ylim(0, 0.42)
    ax.set_xticks(range(2, 11, 2))
    ax.set_title("Permutation mismatch")
    ax.legend(ncol=2, loc="lower left", columnspacing=1.0)      # the area below the curves is empty

    # (b) similarity of two bound states against the number of shared variables
    ax = axs[1]
    slope, intercept = np.polyfit(b.shared, b.hamming_similarity, 1)           # straight-line fit, for reference
    residual = b.hamming_similarity - (slope * b.shared + intercept)
    r2 = 1 - np.sum(residual ** 2) / np.sum((b.hamming_similarity - b.hamming_similarity.mean()) ** 2)
    ax.plot(b.shared, slope * b.shared + intercept, "--", color=GREY, lw=1, label=f"linear fit ($R^2$ = {r2:.3f})")
    ax.plot(b.shared, b.theory, color=CORAL, label=r"$\frac{1}{2}+\frac{1}{\pi}\arcsin\frac{m}{K}$")
    ax.errorbar(b.shared, b.hamming_similarity, b.hamming_similarity_se, fmt="o", color=BLUE, label="simulation")
    ax.set_xlabel(f"shared variables $m$ (of $K$ = {int(b.K.iloc[0])})")
    ax.set_ylabel("Hamming similarity")
    ax.set_ylim(0.45, 1.03)
    ax.set_title("Similarity preservation")
    ax.legend(loc="upper left")

    # (c) fraction of neurons that flip when one variable changes, against K
    ax = axs[2]
    ax.plot(c.K, c.theory, color=CORAL, label=r"$\frac{1}{\pi}\arccos\frac{K-1}{K}$")
    ax.errorbar(c.K, c.flip_rate, c.flip_rate_se, fmt="o", color=BLUE, label="simulation")
    ax.set_xlabel("$K$ (variables)")
    ax.set_ylabel("bit-flip rate")
    ax.set_ylim(0.12, 0.36)
    ax.set_title("Bit-flip rate")
    ax.legend(loc="upper right")

    finish(fig, axs, "fig3_binding_properties")


def fig4():
    """Fig. 4: activation fraction of single binding neurons (coarse coding)."""
    a = pd.read_csv(f"{R}/fig4_activation_fraction.csv")       # one row per neuron
    s = pd.read_csv(f"{R}/fig4_summary.csv")                   # one row per (D, K)
    s = s[s.N_H == 500].sort_values("n_states")
    m = pd.read_csv(f"{R}/fig4c_activation_matrix.csv").values  # 50 neurons x 125 configurations, 0/1
    # three panels plus a narrow strip for the per-neuron marginal of panel c
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), gridspec_kw=dict(width_ratios=[1, 1, 1.15, 0.12]))

    # (a) histogram of the activation fraction over neurons; three shades of teal for K = 2, 3, 4
    ax = axs[0]
    bins = np.linspace(0, 1, 26)
    for K, shade in zip((2, 3, 4), (TEAL_LIGHT, TEAL, TEAL_DARK)):
        ax.hist(a[(a.D == 10) & (a.K == K)].a, bins=bins, color=shade, alpha=0.75, edgecolor="white", lw=0.4,
                label=f"$K$ = {K}  ($D^K$ = {10 ** K})")
    top = ax.get_ylim()[1]                                      # height of the tallest bar (with margin)
    ax.plot([0.5, 0.5], [0, top], color=CORAL, lw=1.5, label="prediction 1/2")   # stops below the legend
    ax.set_xlabel("activation fraction $a_j$")
    ax.set_ylabel("neurons")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, top * 2.0)                                   # head room so the legend sits above the bars
    ax.set_title("Per-neuron fraction ($D$ = 10)")
    ax.legend(loc="upper left")

    # (b) mean activation fraction against the size of the configuration space
    ax = axs[1]
    ax.axhline(0.5, color=CORAL, lw=1.5, zorder=1, label="prediction 1/2")
    ax.errorbar(s.n_states, s.mean_a, s.sd_a, fmt="o", color=TEAL_DARK, elinewidth=1, capsize=2.5,
                zorder=2, label="mean $\\pm$ 1 s.d.")
    ax.set_xscale("log")
    ax.set_ylim(0, 1)
    ax.set_xlabel("$D^K$ (number of configurations)")
    ax.set_ylabel("mean $a_j$")
    ax.set_title("All tested ($D$, $K$)")
    ax.legend(loc="upper left")                                 # the error bars end below 0.8

    # (c) raw responses: dark = neuron active for that configuration
    ax = axs[2]
    ax.imshow(m, aspect="auto", cmap=LinearSegmentedColormap.from_list("on_off", [CREAM, TEAL_DARK]),
              interpolation="nearest", vmin=0, vmax=1)
    ax.set_xlabel("configuration")
    ax.set_ylabel("neuron")
    ax.set_title("Responses ($D$ = 5, $K$ = 3)")

    # marginal of panel c: activation fraction of each of the 50 neurons (row mean of the matrix)
    ax = axs[3]
    ax.barh(np.arange(m.shape[0]), m.mean(axis=1), height=1.0, color=TEAL, lw=0)
    ax.axvline(0.5, color=CORAL, lw=1.2)
    ax.set_ylim(m.shape[0] - 0.5, -0.5)                         # same row order as the matrix
    ax.set_xlim(0, 1)
    ax.set_xticks([0.5])
    ax.set_yticks([])
    ax.set_xlabel("$a_j$")
    ax.spines["left"].set_visible(False)

    letters(axs[:3])
    fig.tight_layout(w_pad=1.8)
    # move the marginal strip next to the matrix it belongs to
    box, strip = axs[2].get_position(), axs[3].get_position()
    axs[3].set_position([box.x1 + 0.008, box.y0, strip.width, box.height])
    fig.savefig(f"{F}/fig4_coarse_coding.png")
    plt.close(fig)


def fig5(threshold="NH_0995"):
    """Fig. 5: attractor capacity.

    Args
        threshold : column of results/fig5_critical_NH.csv used as N_H*, the smallest N_H
                    whose mean fixed-point fraction reaches 0.99 / 0.995 / 0.999 / 1
                    ("NH_099", "NH_0995", "NH_0999", "NH_all")
    """
    f = pd.read_csv(f"{R}/fig5_fixed_point_fraction.csv")
    c = pd.read_csv(f"{R}/fig5_critical_NH.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))

    # (a) fraction of configurations that are fixed points, against N_H
    ax = axs[0]
    for i, K in enumerate((2, 3, 4, 5)):
        g = f[(f.D == 5) & (f.K == K)]
        ax.plot(g.N_H, g.fraction, color=SERIES[i], label=f"$K$ = {K}  ($D^K$ = {5 ** K})")
    ax.set_xlabel("$N_H$")
    ax.set_ylabel("fraction of configurations\nthat are fixed points")
    ax.set_ylim(0, 1.03)
    ax.set_title("$D$ = 5")
    ax.legend(loc="lower right")

    # (b) critical size against the number of variables
    ax = axs[1]
    for i, D in enumerate((4, 5, 8, 10)):
        g = c[(c.D == D) & c.K.isin([2, 3, 4, 5])]
        ax.plot(g.K, g[threshold], marker=MARKERS[i], color=SERIES[i], label=f"$D$ = {D}")
    ax.set_xlabel("$K$ (number of variables)")
    ax.set_ylabel("$N_H^*$")
    ax.set_xticks([2, 3, 4, 5])
    ax.set_ylim(0, 330)
    ax.set_title("$N_H^*$ against $K$")
    ax.legend(loc="upper left")

    # (c) critical size against the feature dimension
    ax = axs[2]
    for i, K in enumerate((2, 3)):
        g = c[c.K == K].sort_values("D")
        ax.plot(g.D, g[threshold], marker=MARKERS[i], color=SERIES[i], label=f"$K$ = {K}")
    ax.set_xlabel("$D$ (feature dimension)")
    ax.set_ylabel("$N_H^*$")
    ax.set_ylim(0, 220)
    ax.set_title("$N_H^*$ against $D$")
    ax.legend(loc="lower right")                                # below both curves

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
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))

    # (a) share of neurons that the superposition leaves undecided (|s| <= 1); even and odd S in two colours
    ax = axs[0]
    even, odd = a[a.S % 2 == 0], a[a.S % 2 == 1]
    ax.bar(even.S, even.frac_abs_s_le_1, color=BLUE, width=0.72, label="even $S$")
    ax.bar(odd.S, odd.frac_abs_s_le_1, color=CORAL, width=0.72, label="odd $S$")
    ax.set_xlabel("$S$ (superposed objects)")
    ax.set_ylabel("fraction with $|s| \\leq 1$")
    ax.set_xticks(range(2, 11, 2))
    ax.set_ylim(0, 0.75)
    ax.set_title(f"Uncertain neurons ($K$ = 3, $D$ = {D})")
    ax.legend(loc="upper right")

    # (b) how well the cue and the superposition each predict the target, by |s|
    ax = axs[1]
    chance_line(ax, 0.5)
    ax.errorbar(b.abs_s, b.cue_vs_target, b.cue_se, marker="o", color=AMBER, label="sign(cue) vs target")
    # at |s| = 0 the sign of s is drawn at random (as in the paper), hence agreement 0.5 there
    ax.errorbar(b.abs_s, b.sign_s_vs_target, b.sign_s_se, marker="s", color=BLUE, label="sign($s$) vs target")
    ax.set_xticks([0, 2, 4])
    ax.set_xlabel("$|s_j|$")
    ax.set_ylabel("agreement with target")
    ax.set_ylim(0.45, 1.03)
    ax.set_title("Signal quality ($S$ = 4, $K$ = 3)")
    ax.legend(loc="upper left")                                 # both curves are below this corner

    # (c) agreement of a one-variable cue with the full bound state, against K
    ax = axs[2]
    chance_line(ax, 0.5)
    ax.plot(c.K, c.theory, color=CORAL, label=r"$\frac{1}{2}+\frac{1}{\pi}\arcsin\frac{1}{\sqrt{K}}$")
    ax.errorbar(c.K, c.cue_target_agreement, c.cue_target_agreement_se, fmt="o", color=BLUE, label="simulation")
    ax.set_xlabel("$K$ (variables)")
    ax.set_ylabel("cue-target agreement")
    ax.set_ylim(0.49, 0.78)                                     # starts at the chance level 0.5
    ax.set_title("Cue quality")
    ax.legend(loc="upper right")

    finish(fig, axs, "fig6_unbinding_mechanism")


def fig7():
    """Fig. 7: unbinding from a superposition of S = 2 objects (D = 20 unless varied)."""
    g = pd.read_csv(f"{R}/unbinding_grid.csv")
    d = pd.read_csv(f"{R}/unbinding_D.csv")
    one = cue(g, S=2, n_cue=1).sort_values("K")                 # S = 2, one cue, K = 2..8
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0))

    # (a) exact match against K
    ax = axs[0, 0]
    # reference: exact match if the K-1 free variables were recovered independently
    ax.plot(one.K, one.per_variable ** (one.K - 1), color=SLATE, lw=1, label="$p^{K-1}$ from per-variable accuracy $p$")
    ax.plot(one.K, 0.5 ** (one.K - 1), "--", color=GREY, lw=1, label="chance $(1/S)^{K-1}$")
    ax.errorbar(one.K, one.exact, one.exact_se, marker="o", color=BLUE, label="exact match")
    ax.set_xlabel("$K$ (variables)")
    ax.set_ylabel("exact match")
    ax.set_ylim(0, 1.42)                                        # head room: the legend sits above the curves
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("One cue, $D$ = 20")
    ax.legend(loc="upper right")

    # (b) per-variable accuracy against K
    ax = axs[0, 1]
    chance_line(ax, 0.5, "chance $1/S$")
    ax.errorbar(one.K, one.per_variable, one.per_variable_se, marker="s", color=TEAL, label="per-variable accuracy")
    ax.set_xlabel("$K$ (variables)")
    ax.set_ylabel("per-variable accuracy")
    ax.set_ylim(0.4, 1.03)
    ax.set_title("One cue, $D$ = 20")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.3))     # between the curve and the chance line

    # (c) exact match against the feature dimension D
    ax = axs[1, 0]
    for i, K in enumerate((3, 5)):
        h = d[(d.K == K) & (d.S == 2)].sort_values("D")
        ax.axhline(0.5 ** (K - 1), color=SERIES[i], ls=":", lw=1)            # chance for this K, same colour
        ax.errorbar(h.D, h.exact, h.exact_se, marker=MARKERS[i], color=SERIES[i], label=f"$K$ = {K}")
    ax.plot([], [], ":", color=SLATE, lw=1, label="chance $(1/S)^{K-1}$")     # one legend entry for both dotted lines
    ax.set_xlabel("$D$ (feature dimension)")
    ax.set_ylabel("exact match")
    ax.set_ylim(0, 1.05)
    ax.set_title("One cue")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.45))   # empty band between K = 5 and the chance lines

    # (d) exact match against K for 0 to 3 cues
    ax = axs[1, 1]
    for n_cue in (0, 1, 2, 3):
        h = cue(g, S=2, n_cue=n_cue).sort_values("K")
        ax.errorbar(h.K, h.exact, h.exact_se, marker=MARKERS[n_cue],
                    color=GREY if n_cue == 0 else SERIES[n_cue - 1],          # grey dashed = no-cue baseline
                    ls="--" if n_cue == 0 else "-", label=f"$|C|$ = {n_cue}")
    ax.set_xlabel("$K$ (variables)")
    ax.set_ylabel("exact match")
    ax.set_ylim(0, 1.22)                                        # head room for the legend
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_title("$D$ = 20")
    ax.legend(loc="upper center", ncol=4, columnspacing=1.0)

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
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.7), gridspec_kw=dict(width_ratios=[4, 6, 9, 0.25]))
    n_rows = len(S_LIST)
    for ax, K in zip(axs, (3, 5, 8)):
        # chance level of guessing among the S stored objects
        chance = [(1 / S) ** K if col == "exact" else 1 / S for S in S_LIST]
        # M[i, j] = accuracy for S_LIST[i] and j cues
        M = np.array([[cue(g, K=K, S=S, n_cue=n_cue)[col].iloc[0] for n_cue in range(K)] for S in S_LIST])
        full = np.column_stack([chance, M])                     # column 0 = chance, columns 1..K = |C| = 0..K-1

        im = ax.imshow(full, cmap=HEAT, vmin=0, vmax=1, aspect="auto")

        # print every value in its cell, without the leading zero
        for i in range(n_rows):
            for j in range(K + 1):
                value = full[i, j]
                if j == 0:
                    colour, weight = GREY if value < 0.55 else "white", "normal"   # chance column: grey, lighter
                else:
                    colour, weight = "white" if value > 0.55 else "#1b2230", "bold"
                ax.text(j, i, f"{value:.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=6.5 if K < 8 else 5.5, color=colour, fontweight=weight)

        ax.axvline(0.5, color=GREY, lw=0.8)                     # separates the chance column from the data
        ax.axvline(1.5, color="#3A424E", ls="--", lw=1.0)       # separates the no-cue baseline from cued retrieval
        ax.set_xticks(range(K + 1))
        ax.set_xticklabels(["ch."] + list(range(K)))            # "ch." = chance, then |C| = 0..K-1
        ax.get_xticklabels()[0].set_color(GREY)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels(S_LIST if K == 3 else [])            # S labels on the leftmost panel only
        ax.tick_params(length=0)
        ax.set_title(f"$K$ = {K}", loc="center")
        ax.set_xlabel("number of cues $|C|$")
        for spine in ax.spines.values():                        # a thin full frame around each heat map
            spine.set_visible(True)
            spine.set_linewidth(0.8)
    axs[0].set_ylabel("$S$ (superposed objects)")
    bar = fig.colorbar(im, cax=axs[3], label=label)
    bar.outline.set_linewidth(0.8)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(f"{F}/{name}.png")
    plt.close(fig)


def fig9():
    """Fig. 9: exact match against S (a), K (b), D (c) and the number of cues (d)."""
    g = pd.read_csv(f"{R}/unbinding_grid.csv")
    d = pd.read_csv(f"{R}/unbinding_D.csv")
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3))
    small_legend = dict(ncol=2, loc="upper center", fontsize=6.5, columnspacing=0.8, handlelength=1.3)

    # (a) against S, one line per K (ordered colour ramp), one cue
    colours = RAMP(np.linspace(0, 1, 7))
    for i, K in enumerate(range(2, 9)):
        h = cue(g, K=K, n_cue=1).sort_values("S")
        axs[0].plot(h.S, h.exact, marker="o", ms=3.5, color=colours[i], label=f"$K$={K}")
    axs[0].set_xlabel("$S$")
    axs[0].set_title("One cue")
    axs[0].set_xticks(S_LIST)
    axs[0].legend(ncol=4, fontsize=6, loc="upper center", columnspacing=0.4, handlelength=0.8, handletextpad=0.25)

    for i, S in enumerate((2, 3, 4, 6)):
        # (b) against K, one line per S, one cue
        h = cue(g, S=S, n_cue=1).sort_values("K")
        axs[1].plot(h.K, h.exact, marker=MARKERS[i], ms=4, color=SERIES[i], label=f"$S$ = {S}")
        # (d) against the number of cues, one line per S, K = 5
        h = cue(g, K=5, S=S)
        h = h[h.n_cue >= 1].sort_values("n_cue")
        axs[3].plot(h.n_cue, h.exact, marker=MARKERS[i], ms=4, color=SERIES[i], label=f"$S$ = {S}")
    axs[1].set_xlabel("$K$")
    axs[1].set_title("One cue")
    axs[1].set_xticks(range(2, 9, 2))
    axs[1].legend(**small_legend)
    axs[3].set_xlabel("$|C|$ (number of cues)")
    axs[3].set_title("$K$ = 5")
    axs[3].set_xticks([1, 2, 3, 4])
    axs[3].legend(**small_legend)

    # (c) against D, one line per S, K = 3, one cue
    for i, S in enumerate((2, 3, 4)):
        h = d[(d.K == 3) & (d.S == S)].sort_values("D")
        axs[2].plot(h.D, h.exact, marker=MARKERS[i], ms=4, color=SERIES[i], label=f"$S$ = {S}")
    axs[2].set_xlabel("$D$")
    axs[2].set_title("$K$ = 3, one cue")
    axs[2].legend(**small_legend)

    for ax in axs:                                              # same y range everywhere; room above 1 for legends
        ax.set_ylim(-0.02, 1.45)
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
            ax.errorbar(h.K, h.exact, h.exact_se, marker=MARKERS[i], color=SERIES[i], label=f"$S$ = {S}")
        ax.set_xlabel("$K$ (variables)")
        ax.set_ylabel("exact match")
        ax.set_ylim(-0.02, 1.05)
        ax.set_title(f"{n_diff} features vary")
    axs[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))  # one legend, outside the right panel
    finish(fig, axs, "fig11_shared_features")


def fig_vsa():
    """Supplementary comparison: MESH against vector-symbolic baselines on the same unbinding task.

    Reads results/vsa_baselines.csv (experiments/exp_vsa_baselines.py) and the MESH grid.
    All methods use 2000 dimensions, D = 20, the same cue convention and the same score.
    """
    v = pd.read_csv(f"{R}/vsa_baselines.csv")
    g = pd.read_csv(f"{R}/unbinding_grid.csv")
    mesh = cue(g).assign(method="MESH")
    data = pd.concat([mesh[["method", "K", "S", "n_cue", "exact", "exact_se"]],
                      v[["method", "K", "S", "n_cue", "exact", "exact_se"]]])
    # method -> (label, colour, marker, line style); drawn in this order
    styles = {
        "MAP role-filler": ("role-filler sum (MAP)", GREY, "v", "--"),
        "HRR exhaustive": ("HRR, exhaustive clean-up", BRICK, "D", "-"),
        "MAP exhaustive": ("MAP, exhaustive clean-up", TEAL, "^", "-"),
        "MAP resonator": ("MAP, resonator network", AMBER, "s", "-"),
        "MESH": ("MESH (this paper)", BLUE, "o", "-"),
    }
    # panels: (title, row filter, x column, x label)
    panels = [
        ("One cue, $S$ = 2", (data.S == 2) & (data.n_cue == 1), "K", "$K$ (variables)"),
        ("One cue, $K$ = 3", (data.K == 3) & (data.n_cue == 1), "S", "$S$ (superposed objects)"),
        ("$K$ = 8, $S$ = 2", (data.K == 8) & (data.S == 2), "n_cue", "number of cues $|C|$"),
        ("$K$ = 8, $S$ = 4", (data.K == 8) & (data.S == 4), "n_cue", "number of cues $|C|$"),
    ]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.9))
    for ax, (title, rows, x, xlabel) in zip(axs, panels):
        for method, (label, colour, marker, ls) in styles.items():
            h = data[rows & (data.method == method)].sort_values(x)
            ax.errorbar(h[x], h.exact, h.exact_se, marker=marker, ms=4, color=colour, ls=ls, label=label)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_ylim(-0.03, 1.05)
        ax.set_xticks(sorted(data[rows][x].unique()))
    axs[0].set_ylabel("exact match")
    # one legend for all panels, above them
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=5, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    letters(axs)
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
    fig.savefig(f"{F}/vsa_comparison.png")
    plt.close(fig)


def fig_vsa_scaling():
    """Supplementary comparison along S, K and D: MESH against VSA and TPR models of the same size.

    Reads results/vsa_scaling.csv (experiments/exp_vsa_scaling.py). One cue everywhere, memory
    of 2000 real numbers, D = 20 unless varied. The score is exact match over the targets
    whose cue is unambiguous (no other stored object has the same cue value).

    Columns: against S; against K when all variables differ; against the total K when only
    2 variables differ; against D. The rows show two settings of the fixed parameter, both in
    the range where MESH works (S = 2 and S = 3; K = 3 and K = 5 in the first column).
    """
    v = pd.read_csv(f"{R}/vsa_scaling.csv")
    # method -> (label, colour, marker, line style); drawn in this order
    styles = {
        "MAP feature role only": ("feature roles only (MAP)", GREY, "v", "--"),
        "TPR equal split": ("TPR, equal split", OCHRE, "P", "-"),
        "MAP object role": ("object role (MAP)", TEAL, "^", "-"),
        "HRR object role": ("object role (HRR)", BRICK, "D", "-"),
        "MAP product + resonator": ("product + resonator (MAP)", AMBER, "s", "-"),
        "MESH": ("MESH (this paper)", BLUE, "o", "-"),
    }
    all_differ = v.n_diff == -1
    # grid[row][col] = (title, row filter, x column, log x axis)
    grid = [
        [("$K$ = 3", (v.direction == "S") & (v.K == 3), "S", True),
         ("all $K$ differ, $S$ = 2", (v.direction == "K_all") & (v.S == 2), "K", False),
         ("2 of $K$ differ, $S$ = 2", (v.direction == "K_shared") & (v.n_diff == 2) & (v.S == 2), "K", True),
         ("$K$ = 3, $S$ = 2", (v.direction == "D") & (v.K == 3) & (v.S == 2), "D", True)],
        [("$K$ = 5", (v.direction == "S") & (v.K == 5), "S", True),
         ("all $K$ differ, $S$ = 3", (v.direction == "K_all") & (v.S == 3), "K", False),
         ("2 of $K$ differ, $S$ = 3", (v.direction == "K_shared") & (v.n_diff == 2) & (v.S == 3), "K", True),
         ("$K$ = 3, $S$ = 3", (v.direction == "D") & (v.K == 3) & (v.S == 3), "D", True)],
    ]
    xlabels = ["$S$ (superposed objects)", "$K$ (variables)", "total $K$ (variables)", "$D$ (values per variable)"]
    log_ticks = {"S": [2, 4, 8, 16, 32, 64], "K": [3, 8, 16, 32, 64], "D": [5, 20, 100, 1000]}

    fig, axs = plt.subplots(2, 4, figsize=(7.2, 4.6), sharey=True)
    for row in range(2):
        for col in range(4):
            title, rows, x, logx = grid[row][col]
            ax = axs[row, col]
            for method, (label, colour, marker, ls) in styles.items():
                h = v[rows & (v.method == method)].dropna(subset=["exact_unambiguous"]).sort_values(x)
                ax.errorbar(h[x], h.exact_unambiguous, h.exact_unambiguous_se, marker=marker, ms=3.5, lw=1.2,
                            color=colour, ls=ls, label=label)
            ax.set_title(title)
            if logx:
                ax.set_xscale("log")
                ax.set_xticks(log_ticks[x])
                ax.set_xticklabels(log_ticks[x])
                ax.minorticks_off()
            else:
                ax.set_xticks(sorted(v[rows][x].unique()))
            ax.set_ylim(-0.03, 1.05)
            if row == 1:
                ax.set_xlabel(xlabels[col])
        axs[row, 0].set_ylabel("exact match")
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=3, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    letters(axs[0])
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8, h_pad=1.0)
    fig.savefig(f"{F}/vsa_scaling.png")
    plt.close(fig)


def fig_vsa_size():
    """Required memory size N* against the total number of variables K.

    Reads results/vsa_size.csv (experiments/exp_vsa_size.py): 2 of the K variables differ
    between the S objects, D = 20, one cue. N* is the smallest size at which exact match on
    unambiguous targets reaches 0.9 (mean and SE across models). Top row: N* on log-log
    axes with a grey line of slope 1 (N* proportional to K). Bottom row: N* / K, which is
    flat when the growth is linear. TPR points at the smallest size tested (64) are left
    out: there N* is only known to be at most 64.
    """
    v = pd.read_csv(f"{R}/vsa_size.csv")
    styles = {
        "TPR": ("TPR", OCHRE, "P"),
        "MAP object role": ("object role (MAP)", TEAL, "^"),
        "HRR object role": ("object role (HRR)", BRICK, "D"),
        "MESH": ("MESH (this paper)", BLUE, "o"),
    }
    fig, axs = plt.subplots(2, 2, figsize=(4.6, 4.6), sharex=True)
    for col, S in enumerate((2, 3)):
        top, bottom = axs[0, col], axs[1, col]
        for method, (label, colour, marker) in styles.items():
            h = v[(v.method == method) & (v.S == S) & (v.N90 > 64)].sort_values("K")
            top.errorbar(h.K, h.N90, h.N90_se, marker=marker, ms=3.5, lw=1.2, color=colour, label=label)
            bottom.errorbar(h.K, h.N90 / h.K, h.N90_se / h.K, marker=marker, ms=3.5, lw=1.2, color=colour)
        k = np.array([4, 32])
        top.plot(k, 40 * k, color=GREY, ls="--", lw=1, zorder=0)        # reference: slope 1
        top.set_xscale("log")
        top.set_yscale("log")
        top.set_title(f"$S$ = {S}")
        top.set_ylim(60, 9000)
        bottom.set_ylim(0, 230)
        bottom.set_xticks([4, 8, 16, 32])
        bottom.set_xticklabels([4, 8, 16, 32])
        bottom.minorticks_off()
        bottom.set_xlabel("total $K$ (variables)")
    axs[0, 0].set_ylabel("required size $N^*$")
    axs[1, 0].set_ylabel("$N^*$ / $K$")
    axs[0, 0].text(15, 330, "slope 1", color=GREY, fontsize=7)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    letters(axs[0])
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(f"{F}/vsa_size.png")
    plt.close(fig)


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
    if os.path.exists(f"{R}/vsa_baselines.csv"):
        fig_vsa()
    if os.path.exists(f"{R}/vsa_scaling.csv"):
        fig_vsa_scaling()
        fig_vsa_size()
    print("figures written to figures/")


if __name__ == "__main__":
    main()
