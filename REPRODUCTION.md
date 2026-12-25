# Reproduction notes

The scripts that originally produced the figures of the paper were lost. Everything in
`experiments/`, `make_figures.py` and `compare_with_paper.py` was written again from the
description in the paper, run from scratch, and compared with the numbers the paper reports.
`mesh_model.py` is the original model code with comments and layout cleaned up; the cleaned
version gives bit-identical results to the original under the same seeds.

`results/comparison_with_paper.csv` lists every compared number (paper value, re-run value,
standard error of the re-run, difference). The summary below is produced by
`python compare_with_paper.py`.

## How the re-run was done

- Model functions are used unchanged from `mesh_model.py`. `tests/test_model_against_equations.py`
  checks them against a second implementation written from Eqs. 14-19 (identical Hebbian
  weights, bound states, superpositions and read-outs on 340 retrievals).
- All quantities are averages over the random weights and the random stored objects. One
  repetition = one freshly drawn network with freshly drawn objects.
- Unbinding (Figs. 7-11): 1000 repetitions per condition; in each network every stored
  object is used as the target once; the cue is the first |C| variables of the target;
  beta = 1.5, N_H = 2000. Standard errors are taken across networks and are at most 0.012.
- Other figures: 500 repetitions per condition (Figs. 3, 6), 20 networks per (D, K, N_H) (Fig. 5),
  one network per (D, K) with all D^K configurations enumerated (Fig. 4).
- Paper values come from the printed heat-map cells and the text where available, and are
  otherwise read by eye from the plots (about +-0.01 to 0.02).

## Result

| Figure | Compared numbers | Mean abs. difference | Largest | Outcome |
|---|---|---|---|---|
| 3b, 3c, 6c | 21 | 0.001 | 0.002 | match the closed-form predictions |
| 3a | 27 | 0.003 | 0.011 | matches only with the paper's random tie-breaking; this repository uses a different measure, see below |
| 4 | 12 | 0.007 | 0.029 | matches (mean activation fraction 1/2) |
| 5 | 18 | 11 (N_H) | 30 (N_H) | matches with a 0.995 threshold, see below |
| 6a, 6b | 15 | 0.002 | 0.007 | match with D = 5, see below |
| 7a-d | 46 | 0.006 | 0.024 | match |
| 8 (exact match) | 96 | 0.018 | 0.134 | match on average; 8 cells differ by more than 0.05 |
| 9a, 9c | 42 | 0.015 | 0.080 | match except 3 points taken from the Fig. 8 run |
| 10 (per variable) | 96 | 0.015 | 0.100 | match on average; 3 cells differ by more than 0.05 |
| 11 | 91 | 0.006 | 0.020 | match |

Proposition 3.1 (`exp_prop31_verification.py`, 990 conditions): the simulated mean number of
differing neurons agrees with p N_H (standardized deviations have mean +0.07 and s.d. 1.00),
and its variance with the binomial value (ratio 1.003).

## Differences and open points

**Heat maps (Figs. 8, 10).** The differences have no systematic sign (mean difference +0.002).
The cells that differ by more than 0.05 in exact match are, as paper -> re-run:
K=3: S=3,|C|=1 0.71 -> 0.64; S=4,|C|=1 0.36 -> 0.29.
K=5: S=2,|C|=1 0.78 -> 0.70; S=3,|C|=2 0.35 -> 0.43; S=3,|C|=4 0.81 -> 0.87.
K=8: S=2,|C|=3 0.61 -> 0.74; S=3,|C|=5 0.24 -> 0.35; S=5,|C|=6 0.15 -> 0.22.
Where the paper shows the same condition in another figure, that figure agrees with the
re-run rather than with the heat map (K=5, S=2, one cue: 0.70 in Fig. 7; K=8, S=2, three
cues: 0.72 in Fig. 7d; K=3, one cue: 0.65 and 0.28 in Fig. 9c). The heat maps of the paper
therefore appear to come from a run with fewer samples. Three numbers quoted in the text of
Section 5.1.2 are affected: 0.71 (S=3) and 0.36 (S=4) for K=3 with one cue, and the 0.78 used in Fig. 9.

**Fig. 3a, how sign(0) is treated.** For even S some neurons have s_j = 0. This repository
compares sign(s) of the original and the permuted superposition with sign(0) = 0 as a value
of its own, so two zeros count as equal (column `mismatch`). This differs from the figure in
the paper, whose curve is reproduced only when zeros are set to +-1 at random, independently
on the two sides (column `mismatch_random_ties`, mean absolute difference to the paper 0.003).
With that random measure two copies of the *same* superposition already differ (column
`ties_only_control`: 0.23 at S=2, 0.16 at S=4), so it overstates the effect of the permutation.

With zeros kept, the mismatch is 0.13 (K=2) to 0.27 (K=5) at S=2, 0.25-0.36 at S=4, and
0.12-0.21 for odd S. Its composition differs between even and odd S (column `opposite_sign`):
for odd S every mismatch is a pair of opposite signs; for even S almost all of it is a zero
on one side against +-1 on the other (opposite signs: exactly 0 at S=2, 0.01-0.02 at S=4,
0.04-0.06 at S=10). Uniformly random permutations include trivial ones (for S=2, half of them
leave the set of objects unchanged).

**Fig. 5, definition of N_H\*.** The paper does not state the criterion. Here a configuration
is a fixed point if one step of the dynamics returns it, and N_H\* is the smallest N_H (grid of
10) at which the mean fraction of fixed points reaches a threshold. The paper's values lie
between the 0.99 and 0.999 thresholds and agree with 0.995 (mean difference -2, mean absolute
difference 11). N_H\* grows linearly with K at every threshold (about 56, 68 and 84 neurons per
variable for 0.99, 0.995, 0.999 at D=5). It is not constant in D: from D=4 to D=20 it rises
from 70 to 100 (K=2) and from 120 to 170 (K=3) at the 0.995 threshold. For D^K > 20000 a
random sample of 20000 configurations is used instead of all of them.

**Fig. 6a, 6b, value of D.** Not stated in the paper. The paper's values are matched with
D = 5 (K = 3) and not with D = 10 (differences up to 0.07 in panel a).

**No-cue baseline (|C| = 0).** Direct read-out of sign(s) is used, as the caption of Fig. 8
says; relaxing sign(s) with the attractor dynamics gives the same numbers within 0.01.

**Shared features (Fig. 11).** The protocol is not described in detail in the paper. Here
the first n_diff variables are drawn independently for each object, the remaining ones have
one value common to all objects, and the cue is the first (varying) variable. This reproduces
the paper's curves.

**Cue ambiguity.** Feature values are drawn independently, so two stored objects can share
the cued values (for S=8, D=20 and one cue this happens for about 30% of targets). Such
trials are kept, as in the model code.

**Not known about the original runs.** The number of networks and trials behind each figure
of the paper, and the random seeds.
