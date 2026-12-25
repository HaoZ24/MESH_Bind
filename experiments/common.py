"""Helpers shared by the experiment scripts.

Monte-Carlo design
    One *model* is one fixed pair of weights (W_HL, W_LH) from mesh_model.build_network.
    Every experiment draws n_models models and tests each of them on n_sets independent
    random sets of objects. Results are first averaged within a model, so each model has
    its own value; the reported value is the mean over models, its standard error is
    sd(model values) / sqrt(n_models), and the sd between models is reported as well.

Reproducibility
    Each condition seeds numpy with seed_for(<condition key>), so any single condition can
    be re-run on its own and gives the same numbers.
"""
import os
import sys
import zlib

import numpy as np
import pandas as pd

# Make the repository root importable so that `import mesh_model` works from experiments/.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import mesh_model as mm  # noqa: E402

RESULTS = os.path.join(ROOT, "results")      # all experiment tables are written here
os.makedirs(RESULTS, exist_ok=True)

BETA = 1.5   # cue strength, used throughout the paper (Eq. 19)


def seed_for(*key):
    """Turn the parameters that identify a condition into a reproducible random seed.

    Args
        *key : any printable values, e.g. ("grid", K, S)
    Returns
        int in [0, 2^32): CRC32 checksum of the key's text (the same on every machine and run)
    """
    return zlib.crc32(repr(key).encode()) % (2 ** 32)


def mean_se(x):
    """Mean and standard error of a list of values (one value per model).

    Args
        x : sequence of floats
    Returns
        (mean, standard error) with standard error = sample sd / sqrt(len(x))
    """
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(len(x))


def random_states(S, K, D):
    """Draw S random objects.

    Args
        S : int, number of objects
        K : int, number of variables per object
        D : int, number of values per variable
    Returns
        list of S objects, each a list of K ints drawn independently and uniformly from
        0..D-1 (so two objects may happen to share a value)
    """
    return [[int(np.random.randint(D)) for _ in range(K)] for _ in range(S)]


def sign_with_random_ties(x):
    """sign(x) with every zero replaced by +1 or -1 at random.

    Used only where the dynamics need a binary pattern but there is no cue to break the
    ties of an even-S superposition (the no-cue baseline).

    Args
        x : array (N_H,)
    Returns
        float array (N_H,) with entries +1 / -1
    """
    h = np.sign(x.astype(float))
    return np.where(h == 0, np.sign(np.random.randn(len(h))), h)


def unbind(W_HL, W_LH, D, K, states, s, target_idx, n_cue, beta=BETA, nocue="direct"):
    """Retrieve one stored object from a superposition and score the result.

    The cue is the first n_cue variables of the target. With n_cue = 0 there is no cue:
    the binding layer starts from sign(s) and is read out once (nocue="direct", the
    baseline of Fig. 8) or relaxed by the attractor dynamics (nocue="attractor").

    Args
        W_HL, W_LH : the model
        D, K       : values per variable, number of variables
        states     : list of the S stored objects
        s          : array (N_H,), their superposition
        target_idx : int, which stored object to retrieve
        n_cue      : int, number of cued variables |C| (0 .. K-1)
        beta       : float, cue strength
        nocue      : "direct" or "attractor", how to read out when n_cue = 0
    Returns
        (exact, per_variable) from mesh_model.evaluate_unbinding, over the non-cued variables
    """
    target = states[target_idx]
    cue_vars = list(range(n_cue))                              # cue = first n_cue variables
    if n_cue == 0:
        h0 = sign_with_random_ties(s)                          # no cue: start from the superposition itself
        if nocue == "direct":
            readout = mm.direct_readout(h0, W_LH, K)           # one read-out, no dynamics
        else:
            readout = mm.clamped_retrieval(h0, W_HL, W_LH, D, K, [], {})   # dynamics, nothing clamped
    else:
        h_cue = mm.make_cue_signal(cue_vars, target, W_HL, D)  # projection of the known features
        h0 = mm.unbind_init(s, h_cue, beta)                    # superposition biased by the cue (Eq. 19)
        readout = mm.clamped_retrieval(h0, W_HL, W_LH, D, K, cue_vars,
                                       {k: target[k] for k in cue_vars})   # cued variables stay clamped
    return mm.evaluate_unbinding(states, target_idx, readout, K, cue_vars)


def over_models(measure, make_model, n_models, n_sets):
    """Evaluate n_models fixed models on n_sets random object sets each.

    Args
        measure    : function(model) -> number or array. It draws one fresh object set,
                     evaluates the given model on it and returns the result. A NaN entry
                     means "not defined for this object set" and is skipped in the average.
        make_model : function() -> a new random model
        n_models   : int, number of models
        n_sets     : int, number of object sets per model
    Returns
        mean : mean over models of the per-model averages
        se   : standard error across models, sd / sqrt(n_models)
        sd   : sd between models
        (each a number if measure returns a number, else an array of the same shape)
    """
    per_model = []
    for _ in range(n_models):
        model = make_model()                                         # fixed for all sets below
        # average of the measure over n_sets object sets = the value of this model
        per_model.append(np.nanmean([measure(model) for _ in range(n_sets)], axis=0))
    per_model = np.array(per_model)                                  # shape (n_models, ...)
    sd = per_model.std(axis=0, ddof=1)
    return per_model.mean(axis=0), sd / np.sqrt(n_models), sd


def run_unbinding(D, K, N_H, S, cue_counts, n_models, n_sets, seed, make_states=None, beta=BETA):
    """Unbinding accuracy for one (D, K, N_H, S) at several cue counts.

    n_models models are drawn. Each model stores n_sets independent sets of S objects, one
    set at a time, and every stored object is used as the target once.

    Args
        D, K, N_H, S : model and task sizes
        cue_counts   : list of cue counts |C| to evaluate on the same models and object sets
        n_models     : int, number of models
        n_sets       : int, number of object sets per model
        seed         : int, seed for numpy's generator (see seed_for)
        make_states  : optional function() -> list of S objects (default: random_states)
        beta         : float, cue strength
    Returns
        summary   : list of dicts, one per cue count (two for |C| = 0, one per baseline):
                    mean over models, standard error across models, and the sd / min / max
                    between models, for exact match and per-variable accuracy
        per_model : list of dicts, one per model and cue count, with that model's accuracies
    """
    np.random.seed(seed)
    per_model = []
    for model in range(n_models):
        W_HL, W_LH = mm.build_network(D, K, N_H)                     # the model; fixed below
        scores = {}                                                  # (n_cue, method) -> one (exact, per_variable) per set
        for _ in range(n_sets):
            states = make_states() if make_states else random_states(S, K, D)
            s, _ = mm.superpose(states, W_HL, D)                     # store this object set
            for c in cue_counts:
                # with no cue both baselines are evaluated; otherwise the cued retrieval
                for method in (["direct", "attractor"] if c == 0 else ["cue"]):
                    # retrieve each of the S stored objects in turn
                    per_target = [unbind(W_HL, W_LH, D, K, states, s, t, c, beta, nocue=method) for t in range(S)]
                    scores.setdefault((c, method), []).append(np.mean(per_target, axis=0))
        # average over the object sets: the accuracies of this model
        for (c, method), v in scores.items():
            exact, per_var = np.mean(v, axis=0)
            per_model.append(dict(D=D, K=K, N_H=N_H, S=S, n_cue=c, method=method, model=model,
                                  n_sets=n_sets, exact=exact, per_variable=per_var))

    # summarise across models
    summary = []
    for (c, method), g in pd.DataFrame(per_model).groupby(["n_cue", "method"]):
        row = dict(D=D, K=K, N_H=N_H, S=S, n_cue=c, method=method, n_models=n_models, n_sets=n_sets)
        for col in ("exact", "per_variable"):
            row[col], row[col + "_se"] = mean_se(g[col])
            row[col + "_sd_models"] = g[col].std(ddof=1)
            row[col + "_min_model"], row[col + "_max_model"] = g[col].min(), g[col].max()
        summary.append(row)
    return summary, per_model
