"""Draw Figs. 3-11 of the paper from the tables in results/.

Every plotted value is read from a CSV written by one of the scripts in experiments/;
nothing is typed in by hand. Figures are written to figures/ as PNG.

Usage: python make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
R, F = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 7.5, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight", "lines.markersize": 4.5, "lines.linewidth": 1.4})
MK = ["o", "s", "^", "D", "v", "<", "x"]
S_LIST = [2, 3, 4, 5, 6, 8]


def letters(axs):
    """Panel letters a, b, c, ... above the top-left corner of each axes."""
    for ax, l in zip(np.ravel(axs), "abcdefgh"):
        ax.text(-0.2, 1.08, l, transform=ax.transAxes, fontweight="bold", fontsize=10)


def cue(g, **kw):
    """Rows of the unbinding grid for the given K / S / n_cue; the no-cue rows use direct read-out."""
    for k, v in kw.items():
        g = g[g[k] == v]
    return g[(g.method == "cue") | (g.method == "direct")]


def fig3():
    """Fig. 3: permutation mismatch, similarity preservation, flip rate."""
    a = pd.read_csv(f"{R}/fig3a_permutation_mismatch.csv")
    b = pd.read_csv(f"{R}/fig3b_similarity.csv")
    c = pd.read_csv(f"{R}/fig3c_flip_rate.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    ax = axs[0]
    for S in range(3, 11, 2):
        ax.axvspan(S - 0.3, S + 0.3, color="#f3d9d9", zorder=0)
    for i, K in enumerate(sorted(a.K.unique())):
        g = a[a.K == K]
        ax.errorbar(g.S, g.mismatch, g.mismatch_se, marker=MK[i], color=f"C{i}", label=f"$K$ = {K}", capsize=0)
        ax.plot(g.S, g.opposite_sign, ":", color=f"C{i}", lw=1)     # part with opposite signs (+1 vs -1)
    ax.plot([], [], ":", color="0.3", lw=1, label="opposite signs only")
    ax.set_xlabel("$S$ (superposed objects)"); ax.set_ylabel("sign-level mismatch"); ax.set_ylim(0, 0.6)
    ax.set_xticks(range(2, 11, 2)); ax.set_title("Permutation mismatch")
    handles, labels = ax.get_legend_handles_labels()          # K entries first, dotted entry last
    order = sorted(range(len(labels)), key=lambda j: labels[j].startswith("opposite"))
    ax.legend([handles[j] for j in order], [labels[j] for j in order], ncol=2, loc="upper left",
              columnspacing=0.8, handlelength=1.2, fontsize=6.5, handletextpad=0.4)
    ax = axs[1]
    slope, icpt = np.polyfit(b.shared, b.hamming_similarity, 1)
    r2 = 1 - np.sum((b.hamming_similarity - slope * b.shared - icpt) ** 2) / np.sum(
        (b.hamming_similarity - b.hamming_similarity.mean()) ** 2)
    ax.plot(b.shared, slope * b.shared + icpt, "--", color="0.5", lw=1, label=f"linear fit ($R^2$ = {r2:.3f})")
    ax.plot(b.shared, b.theory, color="C3", lw=1, label=r"$\frac{1}{2}+\frac{1}{\pi}\arcsin\frac{m}{K}$")
    ax.errorbar(b.shared, b.hamming_similarity, b.hamming_similarity_se, fmt="o", color="C0", label="simulation")
    ax.set_xlabel(f"shared variables $m$ (of $K$ = {int(b.K.iloc[0])})"); ax.set_ylabel("Hamming similarity")
    ax.set_title("Similarity preservation"); ax.legend(loc="upper left")
    ax = axs[2]
    ax.plot(c.K, c.theory, color="C3", lw=1, label=r"$\frac{1}{\pi}\arccos\frac{K-1}{K}$")
    ax.errorbar(c.K, c.flip_rate, c.flip_rate_se, fmt="o", color="C0", label="simulation")
    ax.set_xlabel("$K$ (variables)"); ax.set_ylabel("bit-flip rate"); ax.set_title("Flip rate, one variable changed")
    ax.legend()
    letters(axs); fig.tight_layout(); fig.savefig(f"{F}/fig3_binding_properties.png"); plt.close(fig)


def fig4():
    """Fig. 4: activation fraction of single binding neurons (coarse coding)."""
    a = pd.read_csv(f"{R}/fig4_activation_fraction.csv")
    s = pd.read_csv(f"{R}/fig4_summary.csv"); s = s[s.N_H == 500].sort_values("n_states")
    m = pd.read_csv(f"{R}/fig4c_activation_matrix.csv").values
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(width_ratios=[1, 1, 1.2]))
    ax = axs[0]
    for i, K in enumerate((2, 3, 4)):
        ax.hist(a[(a.D == 10) & (a.K == K)].a, bins=np.linspace(0, 1, 26), histtype="step", lw=1.3,
                label=f"$D$=10, $K$={K}", color=f"C{i}")
    ax.axvline(0.5, color="C3", lw=1); ax.set_xlabel("activation fraction $a_j$"); ax.set_ylabel("neurons")
    ax.set_ylim(0, None); ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.set_title("Per-neuron activation fraction"); ax.legend(loc="upper left")
    ax = axs[1]
    ax.errorbar(s.n_states, s.mean_a, s.sd_a, fmt="o", color="C0", capsize=2)
    ax.axhline(0.5, color="C3", lw=1); ax.set_xscale("log"); ax.set_ylim(0, 1)
    ax.set_xlabel("$D^K$ (number of configurations)"); ax.set_ylabel("mean $a_j$ ($\\pm$ 1 s.d. across neurons)")
    ax.set_title("Mean is 1/2 for all ($D$, $K$)")
    ax = axs[2]
    ax.imshow(m, aspect="auto", cmap="Greys", interpolation="nearest", vmin=0, vmax=1.4)
    ax.set_xlabel("configuration (of $D^K$ = 125)"); ax.set_ylabel("neuron"); ax.set_title("Activation matrix ($D$=5, $K$=3)")
    letters(axs); fig.tight_layout(); fig.savefig(f"{F}/fig4_coarse_coding.png"); plt.close(fig)


def fig5(threshold="NH_0995"):
    """Fig. 5: attractor capacity. N_H* = smallest N_H whose fixed-point fraction reaches the threshold."""
    f = pd.read_csv(f"{R}/fig5_fixed_point_fraction.csv")
    c = pd.read_csv(f"{R}/fig5_critical_NH.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    ax = axs[0]
    for i, K in enumerate((2, 3, 4, 5)):
        g = f[(f.D == 5) & (f.K == K)]
        ax.plot(g.N_H, g.fraction, label=f"$K$ = {K} ($D^K$ = {5 ** K})", color=f"C{i}")
    ax.set_xlabel("$N_H$"); ax.set_ylabel("fraction of $D^K$ configurations\nthat are fixed points")
    ax.set_title("$D$ = 5"); ax.legend(loc="lower right")
    ax = axs[1]
    for i, D in enumerate((4, 5, 8, 10)):
        g = c[(c.D == D) & c.K.isin([2, 3, 4, 5])]
        ax.plot(g.K, g[threshold], marker=MK[i], label=f"$D$ = {D}")
    ax.set_xlabel("$K$ (number of variables)"); ax.set_ylabel("$N_H^*$"); ax.set_xticks([2, 3, 4, 5]); ax.set_ylim(0, None)
    ax.set_title("$N_H^*$ against $K$"); ax.legend()
    ax = axs[2]
    for i, K in enumerate((2, 3)):
        g = c[c.K == K].sort_values("D")
        ax.plot(g.D, g[threshold], marker=MK[i], label=f"$K$ = {K}")
    ax.set_xlabel("$D$ (feature dimension)"); ax.set_ylabel("$N_H^*$"); ax.set_ylim(0, None)
    ax.set_title("$N_H^*$ against $D$"); ax.legend()
    letters(axs); fig.tight_layout(); fig.savefig(f"{F}/fig5_attractor_capacity.png"); plt.close(fig)


def fig6(D=5):
    """Fig. 6: why a cue helps. Panels a and b are drawn for one D (the paper matches D = 5)."""
    a = pd.read_csv(f"{R}/fig6a_uncertain_fraction.csv"); a = a[a.D == D]
    b = pd.read_csv(f"{R}/fig6b_signal_quality.csv"); b = b[b.D == D]
    c = pd.read_csv(f"{R}/fig6c_cue_quality.csv")
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    ax = axs[0]
    ax.bar(a.S, a.frac_abs_s_le_1, color=["C0" if S % 2 == 0 else "C3" for S in a.S], width=0.75)
    ax.set_xlabel("$S$ (blue: even, red: odd)"); ax.set_ylabel("fraction with $|s| \\leq 1$")
    ax.set_xticks(range(2, 11, 2)); ax.set_title(f"Uncertain neurons ($K$ = 3, $D$ = {D})")
    ax = axs[1]
    ax.errorbar(b.abs_s, b.cue_vs_target, b.cue_se, marker="o", color="C1", label="sign(cue) vs target")
    ax.errorbar(b.abs_s, b.sign_s_vs_target, b.sign_s_se, marker="s", color="C0", label="sign($s$) vs target")
    ax.axhline(0.5, color="0.7", ls="--", lw=0.8); ax.set_xticks([0, 2, 4])
    ax.set_xlabel("$|s_j|$"); ax.set_ylabel("agreement with target"); ax.set_title("Signal quality ($S$ = 4, $K$ = 3)")
    ax.set_ylim(0.45, 1.25); ax.legend(loc="upper left")
    ax = axs[2]
    ax.plot(c.K, c.theory, color="C3", lw=1, label=r"$\frac{1}{2}+\frac{1}{\pi}\arcsin\frac{1}{\sqrt{K}}$")
    ax.errorbar(c.K, c.cue_target_agreement, c.cue_target_agreement_se, fmt="o", color="C0", label="simulation")
    ax.set_xlabel("$K$"); ax.set_ylabel("cue-target agreement"); ax.set_title("Cue quality"); ax.legend()
    letters(axs); fig.tight_layout(); fig.savefig(f"{F}/fig6_unbinding_mechanism.png"); plt.close(fig)


def fig7():
    """Fig. 7: unbinding from a superposition of S = 2 objects."""
    g = pd.read_csv(f"{R}/unbinding_grid.csv"); d = pd.read_csv(f"{R}/unbinding_D.csv")
    one = cue(g, S=2, n_cue=1).sort_values("K")
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0))
    ax = axs[0, 0]
    ax.errorbar(one.K, one.exact, one.exact_se, marker="o", label="exact match")
    ax.plot(one.K, one.per_variable ** (one.K - 1), color="0.6", lw=1, label="$p^{K-1}$ from per-variable accuracy $p$")
    ax.plot(one.K, 0.5 ** (one.K - 1), "x--", color="C3", lw=0.8, label="chance $(1/S)^{K-1}$")
    ax.set_xlabel("$K$"); ax.set_ylabel("exact match"); ax.set_ylim(0, 1.05); ax.set_title("$|C|$ = 1, $D$ = 20"); ax.legend()
    ax = axs[0, 1]
    ax.errorbar(one.K, one.per_variable, one.per_variable_se, marker="s", color="C2", label="per-variable accuracy")
    ax.axhline(0.5, color="C3", ls="--", lw=0.8, label="chance $1/S$")
    ax.set_xlabel("$K$"); ax.set_ylabel("per-variable accuracy"); ax.set_ylim(0.4, 1.02); ax.set_title("$|C|$ = 1, $D$ = 20"); ax.legend()
    ax = axs[1, 0]
    for i, K in enumerate((3, 5)):
        h = d[(d.K == K) & (d.S == 2)].sort_values("D")
        ax.errorbar(h.D, h.exact, h.exact_se, marker=MK[i], color=f"C{i}", label=f"$K$ = {K}")
        ax.axhline(0.5 ** (K - 1), color=f"C{i}", ls=":", lw=0.8)
    ax.set_xlabel("$D$ (feature dimension)"); ax.set_ylabel("exact match"); ax.set_ylim(0, 1.05)
    ax.set_title("$|C|$ = 1 (dotted: chance)"); ax.legend(loc="center right")
    ax = axs[1, 1]
    for c in (0, 1, 2, 3):
        h = cue(g, S=2, n_cue=c).sort_values("K")
        ax.errorbar(h.K, h.exact, h.exact_se, marker=MK[c], color="0.5" if c == 0 else f"C{c - 1}",
                    ls="--" if c == 0 else "-", label=f"$|C|$ = {c}")
    ax.set_xlabel("$K$"); ax.set_ylabel("exact match"); ax.set_ylim(0, 1.05); ax.set_title("$D$ = 20"); ax.legend(loc="lower left")
    letters(axs); fig.tight_layout(); fig.savefig(f"{F}/fig7_unbinding_S2.png"); plt.close(fig)


def heatmap(col, name, label):
    """Figs. 8 and 10: accuracy for every (S, |C|) at K = 3, 5, 8; first column is chance."""
    g = pd.read_csv(f"{R}/unbinding_grid.csv")
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), gridspec_kw=dict(width_ratios=[4, 6, 9, 0.25]))
    for ax, K in zip(axs, (3, 5, 8)):
        chance = [(1 / S) ** K if col == "exact" else 1 / S for S in S_LIST]
        M = np.array([[cue(g, K=K, S=S, n_cue=c)[col].iloc[0] for c in range(K)] for S in S_LIST])
        full = np.column_stack([chance, M])
        im = ax.imshow(M, cmap="BuGn", vmin=0, vmax=1, aspect="auto", extent=(0.5, K + 0.5, len(S_LIST) - 0.5, -0.5))
        ax.imshow(np.array(chance)[:, None], cmap="Greys", vmin=0, vmax=2, aspect="auto",
                  extent=(-0.5, 0.5, len(S_LIST) - 0.5, -0.5))
        ax.set_xlim(-0.5, K + 0.5)
        for i in range(len(S_LIST)):
            for j in range(K + 1):
                v = full[i, j]
                ax.text(j, i, f"{v:.2f}".replace("0.", "."), ha="center", va="center",
                        fontsize=6.5 if K < 8 else 5.5, color="white" if (j > 0 and v > 0.6) else "black")
        ax.axvline(1.5, color="black", ls="--", lw=0.8)
        ax.set_xticks(range(K + 1)); ax.set_xticklabels(["ch."] + list(range(K)))
        ax.set_yticks(range(len(S_LIST))); ax.set_yticklabels(S_LIST if K == 3 else [])
        ax.set_title(f"$K$ = {K}"); ax.set_xlabel("number of cues $|C|$")
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0].set_ylabel("$S$ (superposed objects)")
    fig.colorbar(im, cax=axs[3], label=label)
    fig.tight_layout(); fig.savefig(f"{F}/{name}.png"); plt.close(fig)


def fig9():
    """Fig. 9: exact match against S, K, D and the number of cues."""
    g = pd.read_csv(f"{R}/unbinding_grid.csv"); d = pd.read_csv(f"{R}/unbinding_D.csv")
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.2))
    cm = plt.cm.viridis(np.linspace(0, 0.95, 7))
    for i, K in enumerate(range(2, 9)):
        h = cue(g, K=K, n_cue=1).sort_values("S")
        axs[0].plot(h.S, h.exact, marker="o", ms=3, color=cm[i], label=f"$K$={K}")
    axs[0].set_xlabel("$S$"); axs[0].set_title("$|C|$ = 1"); axs[0].set_xticks(S_LIST); axs[0].legend(ncol=4, fontsize=5.5, loc="upper center", columnspacing=0.5, handlelength=1)
    for i, S in enumerate((2, 3, 4, 6)):
        h = cue(g, S=S, n_cue=1).sort_values("K")
        axs[1].plot(h.K, h.exact, marker=MK[i], label=f"$S$ = {S}")
        h = cue(g, K=5, S=S); h = h[h.n_cue >= 1].sort_values("n_cue")
        axs[3].plot(h.n_cue, h.exact, marker=MK[i], label=f"$S$ = {S}")
    axs[1].set_xlabel("$K$"); axs[1].set_title("$|C|$ = 1"); axs[1].set_xticks(range(2, 9, 2)); axs[1].legend(ncol=2, loc="upper center", fontsize=6.5, columnspacing=0.6)
    for i, S in enumerate((2, 3, 4)):
        h = d[(d.K == 3) & (d.S == S)].sort_values("D")
        axs[2].plot(h.D, h.exact, marker=MK[i], label=f"$S$ = {S}")
    axs[2].set_xlabel("$D$"); axs[2].set_title("$K$ = 3, $|C|$ = 1"); axs[2].legend(ncol=2, loc="upper center", fontsize=6.5, columnspacing=0.6)
    axs[3].set_xlabel("$|C|$ (number of cues)"); axs[3].set_title("$K$ = 5"); axs[3].set_xticks([1, 2, 3, 4]); axs[3].legend(ncol=2, loc="upper center", fontsize=6.5, columnspacing=0.6)
    for ax in axs:
        ax.set_ylim(-0.02, 1.42); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    axs[0].set_ylabel("exact match")
    letters(axs); fig.tight_layout(); fig.savefig(f"{F}/fig9_scaling_trends.png"); plt.close(fig)


def fig11():
    """Fig. 11: unbinding when the stored objects share most of their features."""
    s = pd.read_csv(f"{R}/unbinding_shared.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, nd in zip(axs, (2, 3)):
        for i, S in enumerate(range(2, 9)):
            h = s[(s.n_diff == nd) & (s.S == S)].sort_values("K")
            ax.errorbar(h.K, h.exact, h.exact_se, marker=MK[i], label=f"$S$ = {S}")
        ax.set_xlabel("$K$"); ax.set_ylabel("exact match"); ax.set_ylim(-0.02, 1.05)
        ax.set_title(f"{nd} features vary")
    axs[1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    letters(axs); fig.tight_layout(); fig.savefig(f"{F}/fig11_shared_features.png"); plt.close(fig)


if __name__ == "__main__":
    fig3(); fig4(); fig5(); fig6(); fig7()
    heatmap("exact", "fig8_exact_match", "exact match")
    fig9()
    heatmap("per_variable", "fig10_per_variable", "per-variable accuracy")
    fig11()
    print("figures written to figures/")
