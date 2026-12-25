"""Shared helpers for the experiment scripts.

Every experiment draws fresh random networks with mesh_model.build_network and
uses the model functions in mesh_model.py unchanged. Results are written as CSV
files to results/, and figures are drawn from those files only.
"""
import os
import sys
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mesh_model as mm  # noqa: E402

RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)
BETA = 1.5  # cue strength used throughout the paper (Eq. 19)


def seed_for(*key):
    """Deterministic seed from an experiment key, so each condition is reproducible on its own."""
    return zlib.crc32(repr(key).encode()) % (2 ** 32)


def random_states(S, K, D):
    """S objects, each with K feature values drawn independently and uniformly from D values."""
    return [[int(np.random.randint(D)) for _ in range(K)] for _ in range(S)]


def sign_with_random_ties(x):
    h = np.sign(x.astype(float))
    return np.where(h == 0, np.sign(np.random.randn(len(h))), h)


def unbind(W_HL, W_LH, D, K, states, s, target_idx, n_cue, beta=BETA, nocue="direct"):
    """One cued retrieval (Eq. 19 followed by clamped attractor dynamics).

    The first n_cue variables of the target are given as the cue.
    With n_cue = 0 there is no cue: the binding layer starts from sign(s) and is either
    read out directly (nocue="direct") or relaxed by the attractor dynamics (nocue="attractor").
    Returns (exact, per_variable) over the non-cued variables.
    """
    target = states[target_idx]
    cue_vars = list(range(n_cue))
    if n_cue == 0:
        h0 = sign_with_random_ties(s)
        if nocue == "direct":
            readout = mm.direct_readout(h0, W_LH, K)
        else:
            readout = mm.clamped_retrieval(h0, W_HL, W_LH, D, K, [], {})
    else:
        h_cue = mm.make_cue_signal(cue_vars, target, W_HL, D)
        h0 = mm.unbind_init(s, h_cue, beta, use_mask=False)
        readout = mm.clamped_retrieval(h0, W_HL, W_LH, D, K, cue_vars,
                                       {k: target[k] for k in cue_vars})
    return mm.evaluate_unbinding(states, target_idx, readout, K, cue_vars)


def run_unbinding(D, K, N_H, S, cue_counts, n_nets, seed, make_states=None, beta=BETA):
    """Unbinding accuracy for one (D, K, N_H, S) and several cue counts.

    For each of n_nets fresh networks, S objects are stored and every one of them is used
    as the target once. Accuracies are first averaged within a network; the standard error
    is taken across networks.
    Returns a list of dict rows, one per (cue count, method).
    """
    np.random.seed(seed)
    acc = {}
    for _ in range(n_nets):
        W_HL, W_LH = mm.build_network(D, K, N_H)
        states = make_states() if make_states else random_states(S, K, D)
        s, _ = mm.superpose(states, W_HL, D)
        for c in cue_counts:
            methods = ["direct", "attractor"] if c == 0 else ["cue"]
            for m in methods:
                res = [unbind(W_HL, W_LH, D, K, states, s, t, c, beta, nocue=m) for t in range(S)]
                acc.setdefault((c, m), []).append(np.mean(res, axis=0))
    rows = []
    for (c, m), v in acc.items():
        v = np.array(v)
        rows.append(dict(D=D, K=K, N_H=N_H, S=S, n_cue=c, method=m, n_nets=n_nets,
                         exact=v[:, 0].mean(), exact_se=v[:, 0].std(ddof=1) / np.sqrt(n_nets),
                         per_variable=v[:, 1].mean(), per_variable_se=v[:, 1].std(ddof=1) / np.sqrt(n_nets)))
    return rows
