# MESH-Bind

Code for the paper **"Binding Through High-Capacity Attractor Scaffold"**.

Several features of an object are bound by adding their random projections and taking the
sign. The bound states are attractors of a scaffold network, several objects are held as a
sum of bound states, and one object is retrieved from that sum by a partial cue.

## Model

| Symbol | Meaning |
|---|---|
| `K` | number of variables (features) per object |
| `D` | number of values per variable; a value is a one-hot vector |
| `N_H` | number of binding-layer neurons |
| `S` | number of objects in superposition |

```
binding         h = sign( sum_k W_HL[k] v_k )          W_HL[k]: N_H x D, entries N(0,1)
read-out        v_k = WTA( W_LH[k] h )                 W_LH[k] = (1/D) sum_u v^(u) sign(W_HL[k] v^(u))^T
superposition   s = sum_u h^(u)
unbinding       h(0) = sign( s + beta * sign( sum_{k in C} W_HL[k] v_k ) ),   beta = 1.5
                then repeat read-out and binding with the cued variables C clamped
```

The read-out weights are Hebbian and are learned from the `D` values of each variable
separately (`K*D` patterns), never from the `D^K` combinations.

## Quick start

```python
import numpy as np
import mesh_model as mm

np.random.seed(0)
D, K, N_H = 20, 3, 2000
W_HL, W_LH = mm.build_network(D, K, N_H)

objects = [[3, 7, 1], [5, 2, 9]]                       # two objects, K feature indices each
s, _ = mm.superpose(objects, W_HL, D)                  # hold both in superposition

cue_vars = [0]                                         # cue: variable 0 of the first object
h_cue = mm.make_cue_signal(cue_vars, objects[0], W_HL, D)
h0 = mm.unbind_init(s, h_cue, beta=1.5)
print(mm.clamped_retrieval(h0, W_HL, W_LH, D, K, cue_vars, {0: objects[0][0]}))   # -> [3, 7, 1]
```

## Repository layout

```
mesh_model.py                      the model (about 130 lines, numpy only)
experiments/
    common.py                      shared helpers: seeding, loop over fixed models and object sets
    exp_binding_properties.py      Fig. 3 (binding properties), Fig. 6 (why a cue helps)
    exp_coarse_coding.py           Fig. 4 (activation fraction of single neurons)
    exp_attractor_capacity.py      Fig. 5 (fixed points against N_H)
    exp_unbinding.py               Figs. 7-11 (cue-triggered unbinding)
    exp_fixed_models.py            how much fixed models differ from each other
    exp_prop31_verification.py     numerical check of Proposition 3.1
make_figures.py                    draws all figures from results/*.csv
results/                           one CSV table per experiment
figures/                           the figures
tests/                             check of mesh_model.py against a second implementation
compare_with_paper.py              compares results/ with the numbers printed in the paper
paper_values/                      those numbers, transcribed
REPRODUCTION.md                    how the results compare with the paper
```

## Reproducing the figures

```bash
pip install -r requirements.txt
python tests/test_model_against_equations.py

python experiments/exp_binding_properties.py      # Figs. 3, 6        ~1 min
python experiments/exp_coarse_coding.py           # Fig. 4            seconds
python experiments/exp_attractor_capacity.py      # Fig. 5            ~5 min
python experiments/exp_unbinding.py grid          # Figs. 7-10        ~7 min
python experiments/exp_unbinding.py dsweep        # Figs. 7c, 9c      ~1 min
python experiments/exp_unbinding.py shared        # Fig. 11           ~2 min
python experiments/exp_fixed_models.py             # spread between models  ~1 min
python experiments/exp_prop31_verification.py     # Proposition 3.1   ~1 min

python make_figures.py
python compare_with_paper.py
```

Times are for two CPU cores. The scripts accept the number of models and of object sets
per model as arguments, for example `python experiments/exp_unbinding.py grid 5 50` for a
quick run.

| Figure | File | Table(s) it is drawn from |
|---|---|---|
| 3 | `figures/fig3_binding_properties.png` | `fig3a_permutation_mismatch.csv`, `fig3b_similarity.csv`, `fig3c_flip_rate.csv` |
| 4 | `figures/fig4_coarse_coding.png` | `fig4_activation_fraction.csv`, `fig4_summary.csv`, `fig4c_activation_matrix.csv` |
| 5 | `figures/fig5_attractor_capacity.png` | `fig5_fixed_point_fraction.csv`, `fig5_critical_NH.csv` |
| 6 | `figures/fig6_unbinding_mechanism.png` | `fig6a_uncertain_fraction.csv`, `fig6b_signal_quality.csv`, `fig6c_cue_quality.csv` |
| 7 | `figures/fig7_unbinding_S2.png` | `unbinding_grid.csv`, `unbinding_D.csv` |
| 8 | `figures/fig8_exact_match.png` | `unbinding_grid.csv` |
| 9 | `figures/fig9_scaling_trends.png` | `unbinding_grid.csv`, `unbinding_D.csv` |
| 10 | `figures/fig10_per_variable.png` | `unbinding_grid.csv` |
| 11 | `figures/fig11_shared_features.png` | `unbinding_shared.csv` |

## Example figures

Binding properties (Fig. 3):

![Binding properties](figures/fig3_binding_properties.png)

Unbinding from two superposed objects (Fig. 7):

![Unbinding, S = 2](figures/fig7_unbinding_S2.png)

Exact-match accuracy for every number of objects and cues (Fig. 8):

![Exact match](figures/fig8_exact_match.png)

## Comparison with VSA and TPR models

Not part of the paper. Two scripts test other binding architectures on the same unbinding
task, with a memory of the same size (2000 real numbers) and without added noise:

- `experiments/exp_vsa_baselines.py`: product encoding in MAP, HRR and FHRR, decoded by a
  resonator network or by exhaustive search, on the full (K, S, cues) grid at D = 20.
  Figure: `figures/vsa_comparison.png`.
- `experiments/exp_vsa_size.py`: the memory size is varied instead (64 to 8192) and the smallest
  size reaching 0.9 exact match is reported against the total K (2 variables differ, S = 2, 3).
  Figure: `figures/vsa_size.png`.
- `experiments/exp_vsa_scaling.py`: one cue, along S (up to 64), K (all variables differ,
  or only 2 or 3 of a total of up to 64 differ), and D (up to 1000). Figure:
  `figures/vsa_scaling.png`, which shows the K and D directions at S = 2 and 3, where MESH works.

| Model | Memory (real numbers) | Fixed weights or codebook entries | Decoding |
|---|---|---|---|
| MESH | 2000 | `K D N` random projections (+ the Hebbian read-out derived from them) | attractor iterations, `D` comparisons per variable |
| MAP product + resonator | 2000 | `K D N` | resonator iterations, `D` comparisons per variable |
| HRR / MAP object role | 2000 | `(K D + K + S) N` | `S` comparisons, then `D` per variable |
| TPR slots | `S K d_f` <= 2000 | one-hot roles, `K D d_f` filler entries | `S` comparisons, then `D` per variable |
| TPR equal split | 1872 (12 x 12 x 13) | `12 S + 12 K + 13 K D` | `S` comparisons, then `D` per variable |
| MAP feature role only | 2000 | `(K D + K) N` | `D` comparisons per variable |

`N` = 2000. The encodings, the retrieval procedures and the rule for splitting the TPR
dimensions are choices made for this comparison (see the docstrings of the two scripts).

## How the numbers are estimated

One **model** is one fixed pair of weights `(W_HL, W_LH)`. Every experiment draws several
models and tests each of them on many independent random object sets:

1. draw a model and keep it fixed;
2. draw a set of `S` random objects, store it, retrieve every object once, record the result;
3. repeat step 2 for `n_sets` object sets and average: this is the value of that model;
4. repeat for `n_models` models.

The reported value is the mean over models, the error bar is the standard error across
models, and the sd between models is in the tables (columns `*_sd_models`).

| Experiment | Models | Tested on, per model |
|---|---|---|
| Unbinding (Figs. 7-10) | 10 | 200 object sets, every stored object the target once |
| Shared features (Fig. 11) | 10 | 100 object sets |
| Binding properties, cue quality (Figs. 3, 6) | 10 | 100 object sets |
| Attractor capacity (Fig. 5) | 20 for each `(D, K, N_H)` | all `D^K` configurations |
| Coarse coding (Fig. 4) | 1 (500 neurons) | all `D^K` configurations |
| Proposition 3.1 | 10 for each of 990 conditions | 15 object pairs |

At `N_H = 2000` models differ little: the sd of exact-match accuracy between models is 0.006
(median over conditions) and at most 0.034 (`experiments/exp_fixed_models.py`, `REPRODUCTION.md`).

Each condition has its own fixed seed (`experiments/common.py: seed_for`), so any single
number can be regenerated on its own.

## Conventions

- **Cue.** The cue is the first `|C|` variables of the target object.
- **Scoring.** *Exact match*: all non-cued variables correct. *Per-variable accuracy*:
  fraction of non-cued variables correct.
- **No-cue baseline (`|C| = 0`).** The binding layer is set to `sign(s)` and read out once.
- **Zeros of a superposition.** For even `S` some neurons have `s_j = 0`. In Fig. 3a,
  `sign(0) = 0` is a value of its own: two zeros count as equal. In Fig. 6b zeros are set to
  `+-1` at random, as in the paper, and likewise where the dynamics need a binary state (the
  no-cue baseline).
- **Permutations (Fig. 3a).** Only non-trivial re-assignments of features are used: the
  permuted set of objects must differ from the original set.
- **Fixed point (Fig. 5).** A configuration is a fixed point if one read-out and binding step
  returns it. `N_H*` is the smallest `N_H` (grid of 10) at which the mean fraction of fixed
  points reaches 0.995; the tables also give 0.99, 0.999 and 1.

## Requirements

Python 3.9 or later with numpy, pandas and matplotlib (`requirements.txt`).
