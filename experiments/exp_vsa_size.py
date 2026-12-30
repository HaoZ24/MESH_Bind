"""How large must each memory be? Required size N* against the total number of variables K.

exp_vsa_scaling.py fixes the memory size at 2000 and reports accuracy. Here the size N is
varied and, for each architecture, the smallest N that reaches a target accuracy is read
off. This tests whether the required size grows linearly with K.

Task (same as the "K_shared" direction of exp_vsa_scaling.py)
    S objects with K variables of D = 20 values; only the first 2 variables differ between
    the objects, the other K - 2 have one value common to all objects. Variable 0 of the
    target is the cue; a trial is correct when all other K - 1 variables are retrieved.
    Only targets with an unambiguous cue are scored.

Size N of each architecture
    MESH                  N_H = N binding-layer neurons
    HRR / MAP object role vectors of length N
    TPR                   tensor with d_o = S, d_r = K, d_f = N // (S K): at most N numbers.
                          Fillers are orthonormal when d_f >= D, random unit vectors otherwise.

N* (required size)
    For each model (one fixed set of random codebooks or weights) the accuracy is measured
    at every N of the grid; N* is where it first reaches THRESHOLD, interpolated linearly in
    log N between the two neighbouring grid points. Models that never reach it get NaN.

Run:  python experiments/exp_vsa_size.py [n_models] [n_sets]
Writes results/vsa_size_curves.csv (accuracy at every N) and results/vsa_size.csv (N*).
"""
import os
import sys
from multiprocessing import Pool

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_vsa_scaling as sc  # noqa: E402
from common import RESULTS, mean_se, seed_for  # noqa: E402

D = 20
N_DIFF = 2                                              # variables that differ between objects
K_VALUES = (4, 8, 16, 32)
S_VALUES = (2, 3)
N_GRID = (64, 90, 128, 180, 256, 362, 512, 724, 1024, 1448, 2048, 2896, 4096, 5792, 8192)
THRESHOLDS = (0.9, 0.5)
PARTS = os.path.join(RESULTS, ".vsa_size_parts")        # one file per finished (K, S, N) (resumable)


def run_point(job):
    """Every architecture at one (K, S, N).

    Args
        job : tuple (K, S, N, n_models, n_sets)
    Returns
        list of dicts, one per (method, model), with that model's exact-match rate on
        unambiguous targets
    """
    K, S, N, n_models, n_sets = job
    part = f"{PARTS}/K{K}_S{S}_N{N}_{n_models}x{n_sets}.csv"
    if os.path.exists(part):
        return pd.read_csv(part).to_dict("records")
    np.random.seed(seed_for("vsa-size", K, S, N))
    sc.N = N                                            # the model functions read the size from here
    rows = []
    for model in range(n_models):
        sets = sc.make_objects(n_sets, S, K, D, N_DIFF)  # the same object sets for every architecture
        results = {
            "MESH": sc.run_mesh(sets, D),
            "HRR object role": sc.run_object_role(sets, D, "HRR"),
            "MAP object role": sc.run_object_role(sets, D, "MAP"),
            "TPR": sc.run_tpr(sets, D, (S, K, N // (S * K))),
        }
        for method, (_, exact_unambiguous) in results.items():
            rows.append(dict(method=method, K=K, S=S, N=N, model=model, exact=exact_unambiguous))
    pd.DataFrame(rows).to_csv(part, index=False)
    return rows


def required_size(n, acc, threshold):
    """Smallest N at which the accuracy curve first reaches `threshold`.

    Args
        n   : increasing sizes
        acc : accuracy at each size
    Returns
        N* interpolated linearly in log N; the smallest grid size if the curve starts above
        the threshold; NaN if it never reaches it
    """
    above = np.flatnonzero(np.asarray(acc) >= threshold)
    if len(above) == 0:
        return np.nan
    i = above[0]
    if i == 0:
        return float(n[0])
    frac = (threshold - acc[i - 1]) / (acc[i] - acc[i - 1])
    return float(np.exp(np.log(n[i - 1]) + frac * (np.log(n[i]) - np.log(n[i - 1]))))


def main():
    n_models = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_sets = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    os.makedirs(PARTS, exist_ok=True)
    jobs = [(K, S, N, n_models, n_sets) for N in N_GRID for K in K_VALUES for S in S_VALUES]
    rows = []
    with Pool(os.cpu_count()) as pool:
        for i, part in enumerate(pool.imap_unordered(run_point, jobs), 1):
            rows += part
            print(f"{i}/{len(jobs)} points done", flush=True)
    per_model = pd.DataFrame(rows).sort_values(["method", "S", "K", "model", "N"])

    # accuracy curves: mean and SE across models at every N
    curves = []
    for (method, S, K, N), g in per_model.groupby(["method", "S", "K", "N"]):
        m, se = mean_se(g.exact.dropna())
        curves.append(dict(method=method, S=S, K=K, N=N, exact=m, exact_se=se))
    pd.DataFrame(curves).to_csv(f"{RESULTS}/vsa_size_curves.csv", index=False)

    # required size: one N* per model, then mean and SE across models
    out = []
    for (method, S, K), g in per_model.groupby(["method", "S", "K"]):
        row = dict(method=method, S=S, K=K)
        for th in THRESHOLDS:
            stars = np.array([required_size(h.N.values, h.exact.values, th) for _, h in g.groupby("model")])
            reached = ~np.isnan(stars)
            m, se = mean_se(stars[reached]) if reached.sum() > 1 else (np.nan, np.nan)
            row.update({f"N{int(th * 100)}": m, f"N{int(th * 100)}_se": se,
                        f"N{int(th * 100)}_models_reached": int(reached.sum())})
        out.append(row)
    pd.DataFrame(out).to_csv(f"{RESULTS}/vsa_size.csv", index=False)
    print(f"wrote results/vsa_size.csv: {n_models} models x {n_sets} object sets per point")


if __name__ == "__main__":
    main()
