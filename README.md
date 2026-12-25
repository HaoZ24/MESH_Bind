# MESH-Bind

Code for "Binding Through High-Capacity Attractor Scaffold": an additive binding
operation, `F(v_1..v_K) = sign(sum_k W_k v_k)`, whose bound states are stored as
attractors of a scaffold network and unbound by cue-triggered attractor retrieval.

## Layout

| Path | Content |
|---|---|
| `mesh_model.py` | The model: network construction, binding, superposition, cue injection, clamped attractor retrieval |
| `experiments/` | One script per group of experiments; each writes tables to `results/` |
| `make_figures.py` | Draws Figs. 3-11 from the tables in `results/` |
| `compare_with_paper.py` | Compares the tables with the numbers reported in the paper |
| `paper_values/` | The paper's numbers, transcribed (used only for the comparison) |
| `tests/` | Check of `mesh_model.py` against a second implementation written from the paper's equations |
| `REPRODUCTION.md` | What was re-run, how it differs from the paper, and what is not known about the original runs |

## Running

```bash
pip install -r requirements.txt
python tests/test_model_against_equations.py
python experiments/exp_binding_properties.py      # Figs. 3 and 6
python experiments/exp_coarse_coding.py           # Fig. 4
python experiments/exp_attractor_capacity.py      # Fig. 5
python experiments/exp_unbinding.py grid          # Figs. 7, 8, 9, 10
python experiments/exp_unbinding.py dsweep        # Figs. 7c, 9c
python experiments/exp_unbinding.py shared        # Fig. 11
python experiments/exp_prop31_verification.py     # Proposition 3.1
python make_figures.py
python compare_with_paper.py
```

Each script takes the number of random networks per condition as an optional last
argument. Seeds are fixed per condition, so a run is reproducible. On two CPU cores
the whole set takes about 20 minutes.

## Model in brief

- `K` variables, each a one-hot vector over `D` values.
- Binding layer of `N_H` neurons; `W_HL[k]` is an `N_H x D` matrix with i.i.d. N(0,1) entries.
- Bound state: `h = sign(sum_k W_HL[k] v_k)`.
- Read-out weights are Hebbian and learned per variable from its `D` one-hot states:
  `W_LH[k] = (1/D) sum_u v^(u) sign(W_HL[k] v^(u))^T`; read-out is winner-take-all.
- Superposition of `S` objects: `s = sum_u h^(u)`.
- Unbinding with cued variables `C`: start from `h(0) = sign(s + beta * sign(sum_{k in C} W_HL[k] v_k))`
  with `beta = 1.5`, then iterate read-out and re-binding with the cued variables clamped.
