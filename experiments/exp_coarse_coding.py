"""Coarse coding (paper Proposition 3.3; Fig. 4).

For each binding neuron j, the activation fraction a_j is the share of all D^K
configurations for which the neuron is active. All D^K configurations are enumerated.

Outputs
  results/fig4_activation_fraction.csv   one row per (D, K, neuron): a_j
  results/fig4_summary.csv               mean and s.d. of a_j across neurons for each (D, K)
  results/fig4c_activation_matrix.csv    50 neurons x 125 configurations (D = 5, K = 3)

Usage: python experiments/exp_coarse_coding.py
"""
import os
import sys
from itertools import product

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, seed_for

CONFIGS = [(3, 2), (5, 2), (3, 3), (3, 4), (10, 2), (5, 3), (3, 5), (5, 4), (10, 3), (5, 5), (10, 4)]


def activation(D, K, N_H, seed):
    """Boolean matrix (N_H, D^K): neuron j active for configuration c. One random network."""
    np.random.seed(seed)
    W_HL = [np.random.randn(N_H, D) for _ in range(K)]
    cfg = np.array(list(product(range(D), repeat=K)))
    x = sum(W_HL[k][:, cfg[:, k]] for k in range(K))     # summed input of every neuron to every configuration
    return x > 0                                         # active  <=>  sign(.) = +1


def main():
    per_neuron, summary = [], []
    for D, K in CONFIGS:
        a = activation(D, K, 500, seed_for("fig4", D, K)).mean(1)
        per_neuron.append(pd.DataFrame(dict(D=D, K=K, N_H=500, neuron=np.arange(500), a=a)))
        summary.append(dict(D=D, K=K, N_H=500, n_states=D ** K, mean_a=a.mean(), sd_a=a.std(ddof=1)))
    # the setting quoted in the text of the paper: D = 5, K = 3, N_H = 200
    a = activation(5, 3, 200, seed_for("fig4-text")).mean(1)
    summary.append(dict(D=5, K=3, N_H=200, n_states=125, mean_a=a.mean(), sd_a=a.std(ddof=1)))
    pd.concat(per_neuron).to_csv(f"{RESULTS}/fig4_activation_fraction.csv", index=False)
    pd.DataFrame(summary).to_csv(f"{RESULTS}/fig4_summary.csv", index=False)
    m = activation(5, 3, 500, seed_for("fig4", 5, 3))[:50].astype(int)
    pd.DataFrame(m).to_csv(f"{RESULTS}/fig4c_activation_matrix.csv", index=False)
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
