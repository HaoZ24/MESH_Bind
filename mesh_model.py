"""MESH-Bind: additive binding with a sign nonlinearity on an attractor scaffold.

Notation (as in the paper)
    K      number of variables (features) per object
    D      number of values each variable can take; a value is a one-hot vector in {0,1}^D
    N_H    number of neurons in the binding layer
    S      number of objects held in superposition

Network
    W_HL[k]  (N_H x D)  random projection from variable k to the binding layer, entries N(0,1)
    W_LH[k]  (D x N_H)  Hebbian read-out from the binding layer back to variable k   (Eq. 16)

Operations
    binding        h = sign( sum_k W_HL[k] v_k )                                      (Eq. 15)
    read-out       v_k = WTA( W_LH[k] h )            winner-take-all = argmax         (Eq. 14)
    superposition  s = sum_u h^(u)                                                    (Eq. 18)
    unbinding      h(0) = sign( s + beta * sign( sum_{k in C} W_HL[k] v_k ) ),        (Eq. 19)
                   then iterate read-out and binding with the cued variables C clamped

An object ("state") is a list of K integers, the index of the active unit of each variable.
All randomness comes from numpy's global generator, so np.random.seed(...) fixes a run.
"""
import numpy as np


def make_onehot(idx, D):
    """One-hot vector of length D with a 1 at position idx."""
    v = np.zeros(D)
    v[idx] = 1.0
    return v


def build_network(D, K, N_H):
    """Draw the random projections and learn the Hebbian read-out weights.

    Each variable is learned on its own from its D one-hot states (Eq. 16); the D^K
    combinations are never presented.

    Returns
        W_HL : list of K arrays (N_H, D)
        W_LH : list of K arrays (D, N_H)
    """
    W_HL = [np.random.randn(N_H, D) for _ in range(K)]
    W_LH = []
    for k in range(K):
        W = np.zeros((D, N_H))
        for u in range(D):
            v_u = make_onehot(u, D)
            h_u = np.sign(W_HL[k] @ v_u)      # binding-layer response to this value alone
            W += np.outer(v_u, h_u) / D
        W_LH.append(W)
    return W_HL, W_LH


def bind_state(state, W_HL, D):
    """Bound representation of one object: h = sign(sum_k W_HL[k] v_k), a vector in {-1,+1}^N_H."""
    h = np.zeros(W_HL[0].shape[0])
    for k, idx in enumerate(state):
        h += W_HL[k] @ make_onehot(idx, D)
    return np.sign(h)


def superpose(states, W_HL, D):
    """Superposition of several objects.

    Returns
        s       : integer vector (N_H,), the sum of the bound representations
        hiddens : list with the bound representation of each object
    """
    hiddens = [bind_state(st, W_HL, D) for st in states]
    return np.sum(hiddens, axis=0), hiddens


def make_cue_signal(cue_vars, target_state, W_HL, D):
    """Projection of the cued variables alone: sign(sum_{k in C} W_HL[k] v_k)."""
    h = np.zeros(W_HL[0].shape[0])
    for k in cue_vars:
        h += W_HL[k] @ make_onehot(target_state[k], D)
    return np.sign(h)


def unbind_init(s, h_cue, beta):
    """Initial binding-layer state for retrieval: h(0) = sign(s + beta * h_cue)   (Eq. 19).

    Entries that come out exactly zero are set to +-1 at random. With the paper's
    beta = 1.5 this cannot happen (s is an integer, h_cue is +-1); it can for integer beta.
    """
    h0 = np.sign(s.astype(float) + beta * np.sign(h_cue))
    return np.where(h0 == 0, np.sign(np.random.randn(len(h0))), h0)


def clamped_retrieval(h0, W_HL, W_LH, D, K, cue_vars, cue_values, n_iters=30):
    """Attractor dynamics with the cued variables held at their known values.

    Each iteration reads every non-cued variable out of the binding layer (Eq. 14) and
    binds the resulting object again (Eq. 15). It stops when the binding-layer state no
    longer changes, or after n_iters iterations.

    Args
        h0         : initial binding-layer state
        cue_vars   : indices of the cued variables
        cue_values : dict {variable index: value index} for the cued variables
    Returns
        list of K value indices, the retrieved object
    """
    h = h0.copy()
    for _ in range(n_iters):
        state = [cue_values[k] if k in cue_vars else np.argmax(W_LH[k] @ h) for k in range(K)]
        h_new = bind_state(state, W_HL, D)
        if np.array_equal(h, h_new):
            break
        h = h_new
    return state


def direct_readout(h, W_LH, K):
    """Read all K variables out of a binding-layer state once, without attractor dynamics."""
    return [np.argmax(W_LH[k] @ h) for k in range(K)]


def evaluate_unbinding(states, target_idx, readout, K, cue_vars):
    """Score a retrieved object against the target, over the non-cued variables only.

    Returns
        exact        : 1.0 if every non-cued variable is correct, else 0.0
        per_variable : fraction of non-cued variables that are correct
    """
    target = states[target_idx]
    non_cued = [k for k in range(K) if k not in cue_vars]
    n_correct = sum(readout[k] == target[k] for k in non_cued)
    per_variable = n_correct / len(non_cued) if non_cued else 1.0
    return float(n_correct == len(non_cued)), per_variable
