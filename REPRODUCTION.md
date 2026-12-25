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

- One *model* is one fixed pair of weights (W_HL, W_LH). Every experiment draws a number of
  models and tests each of them on many independent random object sets. Results are averaged
  within a model first; the reported value is the mean over models, the standard error is
  taken across models, and the sd between models is stored in the tables (`*_sd_models`).
- Model functions come from `mesh_model.py`. `tests/test_model_against_equations.py` checks
  them against a second implementation written from Eqs. 14-19 (identical Hebbian weights,
  bound states, superpositions and read-outs on 340 retrievals).
- Unbinding (Figs. 7-10): 10 models x 200 object sets per condition (Fig. 11: 10 x 100); in
  each set every stored object is the target once; the cue is the first |C| variables of the
  target; beta = 1.5, N_H = 2000. Standard errors are at most 0.011. Per-model values are in
  `results/unbinding_*_per_model.csv`.
- Figs. 3, 6: 10 models x 100 object sets per condition. Fig. 5: 20 models per (D, K, N_H),
  each tested on all D^K configurations. Fig. 4: one model of 500 neurons, all D^K
  configurations. Proposition 3.1: 10 models x 15 object pairs for each of 990 conditions.
- Paper values come from the printed heat-map cells and the text where available, and are
  otherwise read by eye from the plots (about +-0.01 to 0.02).

## How much do models differ?

The sd of exact-match accuracy between models is 0.006 (median over the 252 grid conditions)
and at most 0.034. Part of that is sampling noise from the finite number of object sets.
`exp_fixed_models.py` measures 8 conditions with 500 sets per model: the sd between models is
0.005-0.020, against 0.005-0.015 expected from sampling alone, and the 10 models of one
condition span at most 0.055 (K=5, S=2, one cue: 0.682 to 0.737). So at N_H = 2000 different
models give nearly the same accuracy.

An earlier version of these scripts drew a new model for every object set (1000 draws per
condition). The two designs agree: over all 371 unbinding conditions the mean absolute
difference is 0.004 and the largest is 0.021.

## Result

| Figure | Compared numbers | Mean abs. difference | Largest | Outcome |
|---|---|---|---|---|
| 3b, 3c, 6c | 21 | 0.0005 | 0.001 | match the closed-form predictions |
| 3a | 27 | 0.003 | 0.010 | matches only with the paper's random tie-breaking; this repository uses a different measure, see below |
| 4 | 12 | 0.007 | 0.029 | matches (mean activation fraction 1/2) |
| 5 | 18 | 11 (N_H) | 30 (N_H) | matches with a 0.995 threshold, see below |
| 6a, 6b | 15 | 0.003 | 0.009 | match with D = 5, see below |
| 7a-d | 46 | 0.005 | 0.019 | match |
| 8 (exact match) | 96 | 0.019 | 0.113 | match on average; 10 cells differ by more than 0.05 |
| 9a, 9c | 42 | 0.013 | 0.089 | match except 3 points taken from the Fig. 8 run |
| 10 (per variable) | 96 | 0.016 | 0.106 | match on average; 3 cells differ by more than 0.05 |
| 11 | 91 | 0.006 | 0.023 | match |

Proposition 3.1 (`exp_prop31_verification.py`, 990 conditions): the mean number of differing
neurons agrees with p N_H. The t statistics (mean over models against p N_H, standard error
across the 10 models) have mean +0.05 and s.d. 1.11 (1.13 expected for 9 degrees of freedom);
4.1% exceed the two-sided 5% point; the largest is 5.60. The relative error of the mean is
+0.0002 on average and at most 0.038. The variance of single counts is 0.998 of the binomial
value on average. No neuron ever differs by more than 2.

## Differences and open points

**Heat maps (Figs. 8, 10).** The differences have no systematic sign (mean difference +0.002).
The cells that differ by more than 0.05 in exact match are, as paper -> re-run:
K=3: S=3,|C|=1 0.71 -> 0.64; S=4,|C|=1 0.36 -> 0.28.
K=5: S=2,|C|=1 0.78 -> 0.69; S=3,|C|=2 0.35 -> 0.42; S=3,|C|=3 0.73 -> 0.67; S=3,|C|=4 0.81 -> 0.87.
K=8: S=2,|C|=3 0.61 -> 0.72; S=3,|C|=5 0.24 -> 0.35; S=3,|C|=6 0.46 -> 0.52; S=5,|C|=6 0.15 -> 0.23.
These differences are 6 to 16 standard errors (taken across models), so they are not
explained by which models were drawn. Where the paper shows the same condition in another
figure, that figure agrees with the re-run rather than with the heat map (K=5, S=2, one cue:
0.70 in Fig. 7; K=8, S=2, three cues: 0.72 in Fig. 7d; K=3, one cue: 0.65 and 0.28 in Fig. 9c).
The heat maps of the paper therefore appear to come from a run with fewer samples. Three
numbers quoted in the text of Section 5.1.2 are affected: 0.71 (S=3) and 0.36 (S=4) for K=3
with one cue, and the 0.78 used in Fig. 9.

**Fig. 3a, how sign(0) is treated.** For even S some neurons have s_j = 0. This repository
compares sign(s) of the original and the permuted superposition with sign(0) = 0 as a value
of its own, so two zeros count as equal (column `mismatch`). This differs from the figure in
the paper, whose curve is reproduced only when zeros are set to +-1 at random, independently
on the two sides (column `mismatch_random_ties`, mean absolute difference to the paper 0.003).
With that random measure two copies of the *same* superposition already differ (column
`ties_only_control`: 0.23 at S=2, 0.16 at S=4), so it overstates the effect of the permutation.

With zeros kept, the mismatch is 0.13 (K=2) to 0.27 (K=5) at S=2, 0.25-0.35 at S=4, and
0.12-0.20 for odd S (sd between models at most 0.018). Its composition differs between even and odd S (column `opposite_sign`):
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

**Not known about the original runs.** The number of models and object sets behind each
figure of the paper, and the random seeds.
