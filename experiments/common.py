"""Helpers shared by the experiment scripts.

Monte-Carlo design
    The model has random weights, and the stored objects are random too, so every quantity
    in the paper (an accuracy, a mismatch, a critical size) is an average over both. One
    *repetition* therefore draws a fresh network (mesh_model.build_network) together with a
    fresh set of objects, and a condition is estimated from n_nets such repetitions. The
    standard error is taken across repetitions.

Reproducibility
    Each condition seeds numpy with seed_for(<condition key>), so any single condition can
    be re-run on its own and gives the same numbers.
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

BETA = 1.5   # cue strength, used throughout the paper (Eq. 19)


def seed_for(*key):
    """Deterministic seed derived from the parameters that identify a condition."""
    return zlib.crc32(repr(key).encode()) % (2 ** 32)


def mean_se(x):
    """Mean and standard error of a list of per-repetition values."""
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def random_states(S, K, D):
    """S objects; each of the K feature values is drawn independently and uniformly from D values."""
    return [[int(np.random.randint(D)) for _ in range(K)] for _ in range(S)]


def sign_with_random_ties(x):
    """sign(x) with zeros replaced by +-1 at random (needed to start dynamics from sign(s))."""
    h = np.sign(x.astype(float))
    return np.where(h == 0, np.sign(np.random.randn(len(h))), h)


def unbind(W_HL, W_LH, D, K, states, s, target_idx, n_cue, beta=BETA, nocue="direct"):
    """Retrieve one stored object from the superposition s.

    The cue is the first n_cue variables of the target. With n_cue = 0 there is no cue:
    the binding layer starts from sign(s) and is read out once (nocue="direct", the
    baseline of Fig. 8) or relaxed by the attractor dynamics (nocue="attractor").

    Returns (exact, per_variable), scored over the non-cued variables.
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
        h0 = mm.unbind_init(s, h_cue, beta)
        readout = mm.clamped_retrieval(h0, W_HL, W_LH, D, K, cue_vars,
                                       {k: target[k] for k in cue_vars})
    return mm.evaluate_unbinding(states, target_idx, readout, K, cue_vars)


def run_unbinding(D, K, N_H, S, cue_counts, n_nets, seed, make_states=None, beta=BETA):
    """Unbinding accuracy for one (D, K, N_H, S) at several cue counts.

    In each of the n_nets repetitions a fresh network stores S fresh objects, and every
    stored object is used as the target once. Accuracies are averaged within a repetition
    first, then across repetitions.

    Args
        cue_counts  : list of cue counts |C| to evaluate on the same networks
        make_states : optional function returning the S objects (default: random_states)
    Returns
        list of result rows (dicts), one per cue count (two for |C| = 0, one per baseline)
    """
    np.random.seed(seed)
    per_rep = {}                                   # (n_cue, method) -> list of (exact, per_variable)
    for _ in range(n_nets):
        W_HL, W_LH = mm.build_network(D, K, N_H)
        states = make_states() if make_states else random_states(S, K, D)
        s, _ = mm.superpose(states, W_HL, D)
        for c in cue_counts:
            for method in (["direct", "attractor"] if c == 0 else ["cue"]):
                scores = [unbind(W_HL, W_LH, D, K, states, s, t, c, beta, nocue=method) for t in range(S)]
                per_rep.setdefault((c, method), []).append(np.mean(scores, axis=0))

    rows = []
    for (c, method), values in per_rep.items():
        values = np.array(values)
        exact, exact_se = mean_se(values[:, 0])
        per_var, per_var_se = mean_se(values[:, 1])
        rows.append(dict(D=D, K=K, N_H=N_H, S=S, n_cue=c, method=method, n_nets=n_nets,
                         exact=exact, exact_se=exact_se,
                         per_variable=per_var, per_variable_se=per_var_se))
    return rows
