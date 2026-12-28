"""Vector-symbolic (VSA / HRR) baselines on the same unbinding task as Figs. 7-10.

Task (identical to exp_unbinding.py)
    S objects, each with K variables of D = 20 values, are stored in ONE vector of 2000 real
    dimensions. A cue gives the first |C| variables of one object; the other K - |C|
    variables of that object must be returned. Score: exact match over the non-cued variables.
    Feature values are drawn independently, as in the MESH experiments.

Architectures
    MAP   bipolar vectors (+-1), binding = element-wise product, bundling = sum   (Gayler)
    HRR   real Gaussian vectors, binding = circular convolution                   (Plate)
    FHRR  complex unit phasors, binding = element-wise product                    (Plate)
    HRR and FHRR are both computed in the Fourier domain, where circular convolution is an
    element-wise product of spectra. FHRR uses 1000 complex dimensions (= 2000 real numbers).

Two ways to encode an object
    product      object = f_1(v_1) * f_2(v_2) * ... * f_K(v_K), one codebook per variable.
                 The features of an object are bound to each other.
    role_filler  object = sum_k role_k * f_k(v_k). Classical slot encoding. In a sum of
                 several objects nothing says which fillers belong together, so a cue cannot
                 select an object (the superposition catastrophe); included as a reference.

Retrieval for the product encoding
    Unbinding the cued features leaves a noisy product of the K - |C| unknown features.
    It is decoded in two ways:
    exhaustive   compare with all D^(K-|C|) candidate products (only for K - |C| <= 3).
                 An upper bound: it needs a combinatorial list of candidates.
    resonator    resonator network (Frady, Kent, Olshausen & Sommer 2020), MAP only:
                 iterate, for each unknown variable, "unbind the current guesses of the
                 others, project on this variable's codebook, take the sign".

Design: n_models independent codebook draws, each tested on n_sets object sets (as in
common.py). Output: results/vsa_baselines.csv (mean over models, s.e. and s.d. across models).

Usage
    python experiments/exp_vsa_baselines.py [n_models] [n_sets]
"""
import os
import sys
from multiprocessing import Pool

# One BLAS thread per worker process. With several threads per worker the two workers compete
# for the same cores and the run becomes several times slower.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, mean_se, seed_for

D, N = 20, 2000                 # values per variable; real dimensions of the memory vector
S_LIST = [2, 3, 4, 5, 6, 8]
MAX_EXHAUSTIVE = 3              # exhaustive decoding only when at most this many variables are unknown
N_EXHAUSTIVE_SETS = {1: 20, 2: 20, 3: 6}   # object sets per model for exhaustive decoding, by number of
                                           #   unknown variables (three unknowns = 8000 candidates, slow)
HARD_RESONATOR = 5              # with this many unknown variables or more the resonator rarely converges even
N_HARD_SETS = 5                 #   for one stored object (about 1 in 6 at five unknowns, none at six or seven),
                                #   so fewer object sets are spent there
PARTS = os.path.join(RESULTS, ".vsa_parts")     # one file per finished condition, so that a run can be resumed


# ------------------------------------------------------------------------------- codebooks

def codebooks(kind, K):
    """Draw one random codebook per variable.

    Args
        kind : "MAP", "HRR" or "FHRR"
        K    : number of variables
    Returns
        G : array (K, D, M). MAP: real +-1, M = N. HRR / FHRR: complex spectra, so that
            binding is an element-wise product in every architecture.
        w : array (M,), weight of each component in an inner product (Parseval weights of
            the real FFT for HRR, ones otherwise)
    """
    if kind == "MAP":
        return np.sign(np.random.randn(K, D, N)).astype(np.float32), np.ones(N, np.float32)
    if kind == "HRR":
        G = np.fft.rfft(np.random.randn(K, D, N) / np.sqrt(N), axis=-1).astype(np.complex64)
        w = np.full(G.shape[-1], 2.0, np.float32)
        w[0] = w[-1] = 1.0                                  # DC and Nyquist terms occur once, the rest twice
        return G, w
    M = N // 2                                              # FHRR: N/2 complex numbers = N real numbers
    return np.exp(2j * np.pi * np.random.rand(K, D, M)).astype(np.complex64), np.ones(M, np.float32)


def bind(G, state, variables):
    """Product of the code vectors of the given variables of one object: prod_k G[k, state[k]]."""
    out = np.ones(G.shape[-1], G.dtype)
    for k in variables:
        out = out * G[k, state[k]]
    return out


# ------------------------------------------------------------------------------- decoders

def exhaustive(Q, books, w):
    """Decode by comparing with every candidate product of the unknown variables.

    Args
        Q     : array (B, M), cue-unbound memory vectors
        books : list of r <= 3 arrays (D, M), codebooks of the unknown variables
        w     : inner-product weights (M,)
    Returns
        int array (B, r): the value indices of the best-matching candidate (cosine similarity)
    """
    r, B = len(books), len(Q)
    conj = [np.conj(b) for b in books]
    # squared norm of every candidate product, shape (D,)*r
    power = [np.abs(b) ** 2 for b in books]
    norm2 = power[0] * w
    for p in power[1:]:
        norm2 = norm2[..., None, :] * p                     # add one candidate axis per variable
    norm = np.sqrt(norm2.sum(-1))
    out = np.zeros((B, r), int)
    for start in range(0, B, 20):                           # small blocks keep the (b, D, D, M) array in memory
        T = Q[start:start + 20] * w                         # (b, M)
        for c in conj[:-1]:
            T = T[..., None, :] * c                         # (b, D, ..., M): partial products
        scores = np.real(T @ conj[-1].T) / norm             # (b, D, ..., D): cosine with every candidate
        flat = scores.reshape(len(scores), -1).argmax(1)
        out[start:start + 20] = np.column_stack(np.unravel_index(flat, (D,) * r))
    return out


def resonator(Q, books, max_iter=300):
    """Resonator network for bipolar (MAP) vectors.

    Each unknown variable keeps a bipolar estimate x_k (start: superposition of its whole
    codebook). One sweep updates the variables in turn:
        x_k <- sign( F_k^T F_k ( q * prod_{j != k} x_j ) )
    i.e. unbind the other estimates, project on the codebook of variable k, clean up.

    Args
        Q     : array (B, N), cue-unbound memory vectors
        books : list of r arrays (D, N) with entries +-1
    Returns
        int array (B, r): for each unknown variable, the codebook entry closest to its estimate
        (up to sign)
    """
    B, r = len(Q), len(books)
    start = [np.sign(b.sum(0) + 1e-3 * np.random.randn(N)).astype(np.float32) for b in books]   # random tie-break
    x = [np.tile(s, (B, 1)) for s in start]
    for _ in range(max_iter):
        changed = False
        for k in range(r):
            others = Q.copy()
            for j in range(r):
                if j != k:
                    others *= x[j]                          # unbind the current estimates of the other variables
            new = np.sign((others @ books[k].T) @ books[k])  # project on codebook k, then threshold
            new = np.where(new == 0, x[k], new)             # keep the old sign on an exact tie
            changed |= not np.array_equal(new, x[k])
            x[k] = new
        if not changed:                                     # every estimate is stable
            break
    # Read-out by absolute similarity: flipping the sign of an even number of estimates leaves
    # their product unchanged, so the network may settle on -f instead of f for some variables.
    return np.column_stack([np.abs(x[k] @ books[k].T).argmax(1) for k in range(r)])


# ------------------------------------------------------------------------------- experiment

def run_condition(job):
    """All architectures and decoders for one (K, S), every cue count |C| = 0..K-1.

    Args
        job : tuple (K, S, n_models, n_sets)
    Returns
        list of dicts, one per (method, |C|, model): that model's exact-match accuracy
    """
    K, S, n_models, n_sets = job
    part = f"{PARTS}/K{K}_S{S}_{n_models}x{n_sets}.csv"
    if os.path.exists(part):                                                # finished in an earlier run
        return pd.read_csv(part).to_dict("records")
    np.random.seed(seed_for("vsa", K, S))
    rows = []
    for model in range(n_models):
        sets = np.random.randint(D, size=(n_sets, S, K))                    # the object sets of this model

        # ---- product encoding: MAP, HRR, FHRR -------------------------------------------
        for kind in ("MAP", "HRR", "FHRR"):
            G, w = codebooks(kind, K)                                       # this model's codebooks
            # memory vector of every object set: sum over its S objects of the bound product
            memory = np.array([sum(bind(G, obj, range(K)) for obj in objs) for objs in sets])
            for c in range(K):                                              # cue = first c variables
                free = list(range(c, K))
                Q, truth = [], []
                for i, objs in enumerate(sets):
                    for target in objs:                                     # every stored object is the target once
                        cue = bind(G, target, range(c))
                        # unbind the cue: multiply by its inverse (itself for MAP, the conjugate otherwise)
                        Q.append(memory[i] * (cue if kind == "MAP" else np.conj(cue)))
                        truth.append(target[c:])
                Q, truth = np.array(Q), np.array(truth)
                books = [G[k] for k in free]
                if len(free) <= MAX_EXHAUSTIVE:
                    n = N_EXHAUSTIVE_SETS[len(free)] * S
                    hit = (exhaustive(Q[:n], books, w) == truth[:n]).all(1)
                    rows.append(dict(method=f"{kind} exhaustive", K=K, S=S, n_cue=c, model=model, exact=hit.mean()))
                if kind == "MAP":
                    n = N_HARD_SETS * S if len(free) >= HARD_RESONATOR else len(Q)
                    hit = (resonator(Q[:n], books) == truth[:n]).all(1)
                    rows.append(dict(method="MAP resonator", K=K, S=S, n_cue=c, model=model, exact=hit.mean()))

        # ---- role-filler encoding (MAP): the cue cannot be used -------------------------
        G, _ = codebooks("MAP", K)
        roles = np.sign(np.random.randn(K, N)).astype(np.float32)
        hits = np.zeros((n_sets, S, K), bool)
        for i, objs in enumerate(sets):
            memory = sum(roles[k] * G[k, obj[k]] for obj in objs for k in range(K))
            for k in range(K):
                score = (memory * roles[k]) @ G[k].T + 1e-3 * np.random.randn(D)   # unbind role k; random tie-break
                hits[i, :, k] = score.argmax() == objs[:, k]                # the same read-out for every target
        for c in range(K):
            rows.append(dict(method="MAP role-filler", K=K, S=S, n_cue=c, model=model,
                             exact=hits[:, :, c:].all(2).mean()))
    pd.DataFrame(rows).to_csv(part, index=False)
    return rows


def main():
    """Run every (K, S), then write the summary across models."""
    n_models = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_sets = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    os.makedirs(PARTS, exist_ok=True)
    jobs = [(K, S, n_models, n_sets) for K in range(2, 9) for S in S_LIST]
    parts = []
    with Pool(os.cpu_count()) as pool:
        for part in pool.imap_unordered(run_condition, jobs):
            parts.append(part)
            print(f"{len(parts)}/{len(jobs)} conditions done", flush=True)
    per_model = pd.DataFrame([r for part in parts for r in part])
    per_model.to_csv(f"{RESULTS}/vsa_baselines_per_model.csv", index=False)

    summary = []
    for (method, K, S, c), g in per_model.groupby(["method", "K", "S", "n_cue"]):
        mean, se = mean_se(g.exact)
        summary.append(dict(method=method, D=D, N=N, K=K, S=S, n_cue=c, n_models=n_models, n_sets=n_sets,
                            exact=mean, exact_se=se, exact_sd_models=g.exact.std(ddof=1)))
    pd.DataFrame(summary).to_csv(f"{RESULTS}/vsa_baselines.csv", index=False)
    print(f"wrote results/vsa_baselines.csv: {n_models} models x {n_sets} object sets per condition")


if __name__ == "__main__":
    main()
