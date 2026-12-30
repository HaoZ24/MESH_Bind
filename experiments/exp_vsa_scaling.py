"""MESH against VSA and TPR models of comparable size, along S, K and D.

Task (as in exp_unbinding.py, one cue)
    S objects, each with K variables of D values, are stored in one memory of at most 2000
    real numbers. The cue gives variable 0 of one object; its other K - 1 variables must be
    returned. Score: exact match, reported over all targets and over the targets whose cue
    is unambiguous (no other stored object has the same value of variable 0). No noise is
    added in any model.

Models (memory size in real numbers)
    MESH                     binding layer of 2000 neurons (mesh_model.py)                     2000
    MAP product + resonator  object = product of its K feature vectors; resonator decoding     2000
    HRR object role          memory = sum_u o_u * sum_k r_k * f_k(v_uk), circular convolution  2000
    MAP object role          the same with +-1 vectors and element-wise products               2000
    TPR slots                tensor o (x) r (x) f with one-hot object and feature roles:       S*K*d_f <= 2000
                             d_o = S, d_r = K, d_f = floor(2000 / (S K))
    TPR equal split          tensor with d_o = d_r = 12, d_f = 13: vectors are orthonormal     1872
                             while there are at most d of them, random unit vectors otherwise
    MAP feature role only    memory = sum_u sum_k r_k * f_k(v_uk): no object-level role        2000

Retrieval with an object-level role (HRR, MAP, both TPR variants)
    1. unbind the cued feature and its role from the memory; the result is a noisy object
       role; pick the closest of the S object roles
    2. unbind that object role and each remaining feature role; pick the closest filler

Scaling directions (one cue everywhere)
    S        S = 2..64 at K = 3, 5, 8, D = 20                       (MESH up to S = 16)
    K_all    K = 2..8, all K variables differ, S = 2, 3, 4, D = 20
    K_shared K = 3..64, only n_diff = 2 or 3 variables differ, the rest are common to all
             objects (as in Fig. 11), S = 2, 3, 4, D = 20
    D        D = 5..1000 at K = 3 (S = 2..32) and at K = 5 (S = 2)

Design: n_models independent draws of every model's weights or codebooks; each is tested on
the same n_sets object sets; at most MAX_TARGETS stored objects per set serve as target.

Output: results/vsa_scaling.csv and results/vsa_scaling_per_model.csv

Usage
    python experiments/exp_vsa_scaling.py [n_models] [n_sets]
"""
import os
import sys
from multiprocessing import Pool

# one BLAS thread per worker process (see exp_vsa_baselines.py)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, mean_se, mm, seed_for, unbind  # noqa: E402
from exp_vsa_baselines import resonator  # noqa: E402

N = 2000                    # size of every memory (real numbers); also MESH's N_H
MAX_TARGETS = 8             # stored objects used as target, per object set
MESH_MAX_S = 16             # MESH is not run beyond this many objects
N_RESONATOR_SETS = 10       # object sets per model for the (slow) resonator
MAX_RESONATOR_UNKNOWN = 7   # the resonator is not run with more unknown variables (it already fails at 5)
TPR_EQUAL = (12, 12, 13)    # (d_o, d_r, d_f) of the equal-split tensor: 1872 numbers
PARTS = os.path.join(RESULTS, ".vsa_scaling_parts")     # one file per finished condition (resumable)
TIE = 1e-9                  # size of the random jitter that breaks exact ties in a clean-up


# ----------------------------------------------------------------------------- helpers

def argmax_random_ties(scores):
    """Index of the largest score along the last axis; exact ties are broken at random."""
    return (scores + TIE * np.random.randn(*scores.shape)).argmax(-1)


def unit_vectors(count, dim):
    """`count` vectors of length `dim`: orthonormal if count <= dim, else random unit vectors."""
    if count <= dim:
        return np.eye(dim)[:count]                      # any orthonormal set is equivalent; take one-hot vectors
    v = np.random.randn(count, dim)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_objects(n_sets, S, K, D, n_diff):
    """Draw the object sets of one model.

    Args
        n_diff : None = all K variables are drawn independently for each object;
                 otherwise only the first n_diff variables are, and the remaining ones
                 have one value common to all objects of the set
    Returns
        int array (n_sets, S, K)
    """
    sets = np.random.randint(D, size=(n_sets, S, K))
    if n_diff is not None:
        sets[:, :, n_diff:] = sets[:, :1, n_diff:]      # copy object 0's values to all objects
    return sets


def rates(hit, sets):
    """Summarise per-target hits.

    Args
        hit  : bool array (n_sets, T): target t of each set retrieved exactly
        sets : int array (n_sets, S, K), the stored objects (targets are the first T)
    Returns
        (exact, exact_unambiguous): the exact-match rate over all targets, and over the
        targets whose cue is unambiguous, i.e. no other stored object has the same value of
        variable 0 (NaN if there is no such target)
    """
    T = hit.shape[1]
    cue_values = sets[:, :, 0]
    # for each target: how many stored objects (itself included) carry its cue value
    same = (cue_values[:, :T, None] == cue_values[:, None, :]).sum(-1)
    clear = same == 1
    return hit.mean(), (hit[clear].mean() if clear.any() else np.nan)


def score(readouts, sets):
    """Rates for readouts (n_sets, T, K-1) compared with variables 1..K-1 of the first T objects."""
    T = readouts.shape[1]
    return rates((readouts == sets[:, :T, 1:]).all(-1), sets)


# ----------------------------------------------------------------------------- models

def run_mesh(sets, D):
    """MESH: bind, superpose, cue with variable 0, clamped attractor retrieval."""
    n_sets, S, K = sets.shape
    W_HL, W_LH = mm.build_network(D, K, N)
    hits = []
    for objs in sets.tolist():
        s, _ = mm.superpose(objs, W_HL, D)
        hits.append([unbind(W_HL, W_LH, D, K, objs, s, t, 1)[0] for t in range(min(S, MAX_TARGETS))])
    return rates(np.array(hits, bool), sets)


def run_object_role(sets, D, kind):
    """Role-filler memory with an object-level role, as HRR or MAP.

    memory = sum_u o_u * ( sum_k r_k * f_k(v_uk) ),  * = binding of the architecture.
    HRR is computed in the Fourier domain, where circular convolution is an element-wise
    product of spectra and the approximate inverse (involution) is the complex conjugate.
    """
    n_sets, S, K = sets.shape
    if kind == "MAP":
        draw = lambda *shape: np.sign(np.random.randn(*shape, N)).astype(np.float32)   # noqa: E731
        w = np.ones(N, np.float32)
    else:
        draw = lambda *shape: np.fft.rfft(np.random.randn(*shape, N) / np.sqrt(N)).astype(np.complex64)  # noqa: E731
        w = np.full(N // 2 + 1, 2.0, np.float32)
        w[0] = w[-1] = 1.0                              # Parseval weights of the real FFT
    F, R, O = draw(K, D), draw(K), draw(S)              # fillers (K, D, M), feature roles (K, M), object roles (S, M)
    RF = R[:, None, :] * F                              # r_k * f_k(d) for every value: (K, D, M)
    norm = lambda X: np.sqrt((np.abs(X) ** 2 * w).sum(-1))          # noqa: E731   vector norms
    O_n, F_n = norm(O), norm(F)

    T = min(S, MAX_TARGETS)
    out = np.zeros((n_sets, T, K - 1), int)
    for i, objs in enumerate(sets):
        inner = RF[np.arange(K), objs].sum(1)           # (S, M): sum_k r_k * f_k(v_uk) for each object
        memory = (O * inner).sum(0)                     # (M,)
        # step 1: unbind the cued role-filler pair of each target -> noisy object role
        q = memory * np.conj(RF[0, objs[:T, 0]])        # (T, M)
        slot = argmax_random_ties(np.real((q * w) @ np.conj(O).T) / O_n)       # closest object role
        # step 2: unbind that object role and each remaining feature role -> noisy filler
        for k in range(1, K):
            z = memory * np.conj(O[slot] * R[k])        # (T, M)
            out[i, :, k - 1] = argmax_random_ties(np.real((z * w) @ np.conj(F[k]).T) / F_n[k])
    return score(out, sets)


def run_tpr(sets, D, dims):
    """Tensor product representation: memory = sum_u sum_k o_u (x) r_k (x) f_k(v_uk).

    Args
        dims : (d_o, d_r, d_f), sizes of the object-role, feature-role and filler vectors
    Returns
        (exact, exact_unambiguous), or NaNs if a dimension is zero
    """
    n_sets, S, K = sets.shape
    d_o, d_r, d_f = dims
    if min(dims) < 1:
        return np.nan, np.nan
    O, R = unit_vectors(S, d_o), unit_vectors(K, d_r)
    F = np.array([unit_vectors(D, d_f) for _ in range(K)])          # (K, D, d_f): one filler set per variable

    T = min(S, MAX_TARGETS)
    out = np.zeros((n_sets, T, K - 1), int)
    for i, objs in enumerate(sets):
        fill = F[np.arange(K), objs]                    # (S, K, d_f): filler vector of every object and variable
        memory = np.einsum("ua,kb,ukc->abc", O, R, fill)            # the tensor (d_o, d_r, d_f)
        # step 1: contract with the cued feature role and filler -> noisy object role
        g = np.einsum("abc,b,tc->ta", memory, R[0], F[0, objs[:T, 0]])   # (T, d_o)
        slot = argmax_random_ties(g @ O.T)
        # step 2: contract with that object role and each remaining feature role -> noisy filler
        for k in range(1, K):
            z = np.einsum("abc,ta,b->tc", memory, O[slot], R[k])    # (T, d_f)
            out[i, :, k - 1] = argmax_random_ties(z @ F[k].T)
    return score(out, sets)


def run_product_resonator(sets, D):
    """MAP product encoding (object = product of its K feature vectors), resonator decoding."""
    sets = sets[:N_RESONATOR_SETS]
    n_sets, S, K = sets.shape
    if K - 1 > MAX_RESONATOR_UNKNOWN:                   # far beyond what the resonator can factorise
        return np.nan, np.nan
    F = np.sign(np.random.randn(K, D, N)).astype(np.float32)
    T = min(S, MAX_TARGETS)
    Q = []
    for objs in sets:
        bound = np.prod(F[np.arange(K), objs], axis=1)  # (S, N): product over the K variables
        memory = bound.sum(0)
        Q.append(memory * F[0, objs[:T, 0]])            # unbind the cue (a +-1 vector is its own inverse)
    out = resonator(np.concatenate(Q), [F[k] for k in range(1, K)])
    return score(out.reshape(n_sets, T, K - 1), sets)


def run_feature_role_only(sets, D):
    """MAP role-filler sum without object roles: memory = sum_u sum_k r_k * f_k(v_uk).

    The memory does not say which fillers belong to the same object, so the cue cannot be
    used: each variable is read out on its own and the same answer serves every target.
    """
    n_sets, S, K = sets.shape
    F = np.sign(np.random.randn(K, D, N)).astype(np.float32)
    R = np.sign(np.random.randn(K, N)).astype(np.float32)
    T = min(S, MAX_TARGETS)
    out = np.zeros((n_sets, T, K - 1), int)
    for i, objs in enumerate(sets):
        memory = (R[:, None, :] * F)[np.arange(K), objs].sum((0, 1))
        for k in range(1, K):
            out[i, :, k - 1] = argmax_random_ties((memory * R[k]) @ F[k].T)   # one read-out, copied to all targets
    return score(out, sets)


# ----------------------------------------------------------------------------- experiment

def conditions():
    """All conditions as tuples (direction, K, S, D, n_diff)."""
    out = [("S", K, S, 20, None) for K in (3, 5, 8) for S in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)]
    out += [("K_all", K, S, 20, None) for K in range(2, 9) for S in (2, 3, 4)]
    # total number of variables up to 64 while only n_diff of them differ between objects
    out += [("K_shared", K, S, 20, n_diff) for n_diff in (2, 3) for S in (2, 3, 4)
            for K in list(range(n_diff + 1, 9)) + [12, 16, 24, 32, 48, 64]]
    d_values = (5, 10, 20, 50, 100, 200, 500, 1000)
    out += [("D", 3, S, D, None) for D in d_values for S in (2, 3, 4, 8, 16, 32)]
    out += [("D", 5, 2, D, None) for D in d_values]
    return out


def run_condition(job):
    """Every model on one condition.

    Args
        job : tuple (direction, K, S, D, n_diff, n_models, n_sets)
    Returns
        list of dicts, one per (method, model): that model's exact-match rate over all
        targets and over the targets with an unambiguous cue
    """
    direction, K, S, D, n_diff, n_models, n_sets = job
    part = f"{PARTS}/{direction}_K{K}_S{S}_D{D}_n{n_diff}_{n_models}x{n_sets}.csv"
    os.makedirs(PARTS, exist_ok=True)
    if os.path.exists(part):                            # finished in an earlier run
        return pd.read_csv(part).to_dict("records")
    np.random.seed(seed_for("vsa-scaling", direction, K, S, D, n_diff))
    rows = []
    for model in range(n_models):
        sets = make_objects(n_sets, S, K, D, n_diff)    # the same object sets for every architecture
        results = {
            "HRR object role": run_object_role(sets, D, "HRR"),
            "MAP object role": run_object_role(sets, D, "MAP"),
            "TPR slots": run_tpr(sets, D, (S, K, N // (S * K))),
            "TPR equal split": run_tpr(sets, D, TPR_EQUAL),
            "MAP product + resonator": run_product_resonator(sets, D),
            "MAP feature role only": run_feature_role_only(sets, D),
        }
        if S <= MESH_MAX_S:
            results["MESH"] = run_mesh(sets, D)
        for method, (exact, exact_unambiguous) in results.items():
            rows.append(dict(direction=direction, method=method, K=K, S=S, D=D,
                             n_diff=-1 if n_diff is None else n_diff, model=model,
                             exact=exact, exact_unambiguous=exact_unambiguous))
    pd.DataFrame(rows).to_csv(part, index=False)
    return rows


def main():
    """Run all conditions and write the per-model table and the summary across models."""
    n_models = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_sets = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    os.makedirs(PARTS, exist_ok=True)
    jobs = [c + (n_models, n_sets) for c in conditions()]
    parts = []
    with Pool(os.cpu_count()) as pool:
        for part in pool.imap_unordered(run_condition, jobs):
            parts.append(part)
            print(f"{len(parts)}/{len(jobs)} conditions done", flush=True)
    per_model = pd.DataFrame([r for part in parts for r in part])
    per_model.to_csv(f"{RESULTS}/vsa_scaling_per_model.csv", index=False)

    summary = []
    for key, g in per_model.groupby(["direction", "method", "K", "S", "D", "n_diff"]):
        row = dict(zip(["direction", "method", "K", "S", "D", "n_diff"], key), N=N,
                   n_models=n_models, n_sets=n_sets)
        for col in ("exact", "exact_unambiguous"):
            row[col], row[col + "_se"] = mean_se(g[col].dropna()) if g[col].notna().sum() > 1 else (np.nan, np.nan)
            row[col + "_sd_models"] = g[col].std(ddof=1)
        summary.append(row)
    pd.DataFrame(summary).to_csv(f"{RESULTS}/vsa_scaling.csv", index=False)
    print(f"wrote results/vsa_scaling.csv: {n_models} models x {n_sets} object sets per condition")


if __name__ == "__main__":
    main()
