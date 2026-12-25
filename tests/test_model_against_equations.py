"""Cross-check of mesh_model.py against a second implementation written directly from the
equations of the paper (Eqs. 14-19), using matrices instead of the per-variable loops.

Run: python tests/test_model_against_equations.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mesh_model as mm


# ---- second implementation, from the equations --------------------------------------------
def bind(W, v):                       # Eq. 15: h = sign(sum_i W_HLi v_i), v_i one-hot -> column lookup
    return np.sign(sum(W[i][:, v[i]] for i in range(len(v))))


def hebbian(W, D):                    # Eq. 16: W_LHi = (1/D) sum_u v^(u) (h^(i,u))^T, h^(i,u) = sign(W_HLi v^(u))
    return [np.sign(Wi).T / D for Wi in W]


def retrieve(W, W_LH, s, target, cue, beta=1.5, n_iters=30):
    """Eq. 19, then Eqs. 14-15 with the cued variables clamped."""
    h = np.sign(s + beta * np.sign(sum(W[i][:, target[i]] for i in cue)))
    for _ in range(n_iters):
        v = [target[i] if i in cue else int(np.argmax(W_LH[i] @ h)) for i in range(len(W))]
        h_new = bind(W, v)
        if np.array_equal(h, h_new):
            break
        h = h_new
    return v


# ---- comparison ------------------------------------------------------------------------------
def main():
    np.random.seed(0)
    n_checked = 0
    for D, K, N_H, S in [(5, 2, 300, 2), (10, 3, 500, 3), (20, 5, 2000, 2), (20, 8, 2000, 4), (7, 4, 800, 6)]:
        for _ in range(20):
            W, W_LH = mm.build_network(D, K, N_H)
            assert all(np.allclose(a, b) for a, b in zip(W_LH, hebbian(W, D))), "Hebbian weights differ"
            states = [[int(np.random.randint(D)) for _ in range(K)] for _ in range(S)]
            s, hid = mm.superpose(states, W, D)
            assert all(np.array_equal(h, bind(W, st)) for h, st in zip(hid, states)), "bound states differ"
            assert np.array_equal(s, sum(bind(W, st) for st in states)), "superposition differs"
            for n_cue in range(1, K):
                cue = list(range(n_cue))
                h_cue = mm.make_cue_signal(cue, states[0], W, D)
                h0 = mm.unbind_init(s, h_cue, 1.5, use_mask=False)
                out = mm.clamped_retrieval(h0, W, W_LH, D, K, cue, {k: states[0][k] for k in cue})
                assert list(map(int, out)) == retrieve(W, W_LH, s, states[0], cue), "retrieval differs"
                n_checked += 1
    print(f"mesh_model.py agrees with the equation-based implementation on {n_checked} retrievals "
          f"(Hebbian weights, bound states, superpositions and read-outs identical)")


if __name__ == "__main__":
    main()
