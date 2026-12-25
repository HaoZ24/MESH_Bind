"""MESH-Bind: additive binding with a sign nonlinearity on an attractor scaffold.

Notation (as in the paper)
    K      number of variables (features) per object
    D      number of values each variable can take; a value is a one-hot vector in {0,1}^D
    N_H    number of neurons in the binding layer
    S      number of objects held in superposition

A *model* is one pair of weight lists (W_HL, W_LH) returned by build_network():
    W_HL[k]  (N_H x D)  random projection from variable k to the binding layer, entries N(0,1)
    W_LH[k]  (D x N_H)  Hebbian read-out from the binding layer back to variable k   (Eq. 16)

Operations
    binding        h = sign( sum_k W_HL[k] v_k )                                      (Eq. 15)
    read-out       v_k = WTA( W_LH[k] h )            winner-take-all = argmax         (Eq. 14)
    superposition  s = sum_u h^(u)                                                    (Eq. 18)
    unbinding      h(0) = sign( s + beta * sign( sum_{k in C} W_HL[k] v_k ) ),        (Eq. 19)
                   then iterate read-out and binding with the cued variables C clamped

Data conventions
    An object ("state") is a list of K integers; entry k is the index (0..D-1) of the
    active unit of variable k. Binding-layer vectors are float arrays of length N_H.
    All randomness comes from numpy's global generator, so np.random.seed(...) fixes a run.

Typical use
    W_HL, W_LH = build_network(D, K, N_H)                 # draw one model
    s, _ = superpose(objects, W_HL, D)                    # store several objects
    h_cue = make_cue_signal(cue_vars, target, W_HL, D)    # project the known features
    h0 = unbind_init(s, h_cue, beta=1.5)                  # bias the superposition by the cue
    out = clamped_retrieval(h0, W_HL, W_LH, D, K, cue_vars, cue_values)   # settle on one object
"""
import numpy as np


def make_onehot(idx, D):
    """Return the one-hot code of one feature value.

    Args
        idx : int, index of the active unit (0 <= idx < D)
        D   : int, number of values of the variable
    Returns
        float array of shape (D,), all zeros except a 1 at position idx
    """
    v = np.zeros(D)
    v[idx] = 1.0
    return v


def build_network(D, K, N_H):
    """Draw one model: random projections plus the Hebbian read-out weights learned from them.

    Each variable is learned on its own from its D one-hot values (Eq. 16), i.e. from K*D
    patterns in total. The D^K combinations of values are never presented.

    Args
        D   : int, number of values per variable
        K   : int, number of variables
        N_H : int, number of binding-layer neurons
    Returns
        W_HL : list of K arrays of shape (N_H, D); feature -> binding layer, i.i.d. N(0,1)
        W_LH : list of K arrays of shape (D, N_H); binding layer -> feature (Hebbian)
    """
    # One independent Gaussian projection matrix per variable.
    W_HL = [np.random.randn(N_H, D) for _ in range(K)]

    W_LH = []
    for k in range(K):
        W = np.zeros((D, N_H))
        for u in range(D):                    # present each of the D values of variable k alone
            v_u = make_onehot(u, D)           # the feature pattern
            h_u = np.sign(W_HL[k] @ v_u)      # the binding-layer pattern it evokes
            W += np.outer(v_u, h_u) / D       # Hebbian association: feature unit x binding neuron
        W_LH.append(W)
    return W_HL, W_LH


def bind_state(state, W_HL, D):
    """Bind the K features of one object into a single binding-layer pattern (Eq. 15).

    Args
        state : list of K ints, the value index of each variable
        W_HL  : list of K arrays (N_H, D), from build_network
        D     : int, number of values per variable
    Returns
        float array of shape (N_H,) with entries +1 / -1:  h = sign(sum_k W_HL[k] v_k)
    """
    h = np.zeros(W_HL[0].shape[0])                  # summed input to the N_H neurons
    for k, idx in enumerate(state):
        h += W_HL[k] @ make_onehot(idx, D)          # add the projection of variable k
    return np.sign(h)                               # the nonlinearity that makes this a binding


def superpose(states, W_HL, D):
    """Hold several objects at once as the sum of their bound patterns (Eq. 18).

    Args
        states : list of S objects, each a list of K ints
        W_HL   : list of K arrays (N_H, D)
        D      : int, number of values per variable
    Returns
        s       : float array (N_H,), integer-valued in {-S, ..., S}; s = sum_u h^(u)
        hiddens : list of S arrays (N_H,), the bound pattern h^(u) of each object
    """
    hiddens = [bind_state(st, W_HL, D) for st in states]
    return np.sum(hiddens, axis=0), hiddens


def make_cue_signal(cue_vars, target_state, W_HL, D):
    """Project only the cued (known) variables of the target into the binding layer.

    Args
        cue_vars     : list of ints, indices of the cued variables (the set C)
        target_state : list of K ints, the target object (only the cued entries are used)
        W_HL         : list of K arrays (N_H, D)
        D            : int, number of values per variable
    Returns
        float array (N_H,) with entries +1 / -1:  sign(sum_{k in C} W_HL[k] v_k)
    """
    h = np.zeros(W_HL[0].shape[0])
    for k in cue_vars:                                        # cued variables only
        h += W_HL[k] @ make_onehot(target_state[k], D)
    return np.sign(h)


def unbind_init(s, h_cue, beta):
    """Bias the superposition towards the cued object: the starting state of retrieval (Eq. 19).

    Args
        s     : array (N_H,), superposition from superpose()
        h_cue : array (N_H,), cue signal from make_cue_signal()
        beta  : float, cue strength (1.5 in the paper)
    Returns
        float array (N_H,) with entries +1 / -1:  h(0) = sign(s + beta * h_cue)
    """
    h0 = np.sign(s.astype(float) + beta * np.sign(h_cue))
    # A zero is impossible with beta = 1.5 (s is an integer, h_cue is +-1) but can occur
    # for integer beta; such neurons are set to +1 or -1 at random.
    return np.where(h0 == 0, np.sign(np.random.randn(len(h0))), h0)


def clamped_retrieval(h0, W_HL, W_LH, D, K, cue_vars, cue_values, n_iters=30):
    """Run the attractor dynamics from h0 while holding the cued variables at their known values.

    One iteration reads every non-cued variable out of the binding layer (Eq. 14) and
    binds the resulting object again (Eq. 15). The loop stops when the binding-layer
    pattern no longer changes (a fixed point) or after n_iters iterations.

    Args
        h0         : array (N_H,), initial binding-layer pattern (from unbind_init)
        W_HL, W_LH : the model, from build_network
        D, K       : ints, values per variable and number of variables
        cue_vars   : list of ints, indices of the cued variables (may be empty)
        cue_values : dict {variable index: value index} giving the known value of each cued variable
        n_iters    : int, maximum number of iterations
    Returns
        list of K ints: the retrieved object (cued entries equal the cue)
    """
    h = h0.copy()
    for _ in range(n_iters):
        # Read-out: a cued variable keeps its known value; any other variable takes the
        # value whose read-out unit receives the largest input (winner-take-all).
        state = [cue_values[k] if k in cue_vars else np.argmax(W_LH[k] @ h) for k in range(K)]
        h_new = bind_state(state, W_HL, D)      # bind the read-out object again
        if np.array_equal(h, h_new):            # pattern unchanged: converged
            break
        h = h_new
    return state


def direct_readout(h, W_LH, K):
    """Read all K variables out of a binding-layer pattern once, with no attractor dynamics.

    Args
        h    : array (N_H,), binding-layer pattern
        W_LH : list of K arrays (D, N_H)
        K    : int, number of variables
    Returns
        list of K ints, the winner-take-all value of each variable
    """
    return [np.argmax(W_LH[k] @ h) for k in range(K)]


def evaluate_unbinding(states, target_idx, readout, K, cue_vars):
    """Score a retrieved object against the target, counting the non-cued variables only.

    Args
        states     : list of S objects that were stored
        target_idx : int, which stored object was the target
        readout    : list of K ints, the retrieved object
        K          : int, number of variables
        cue_vars   : list of ints, cued variables (given, hence not scored)
    Returns
        exact        : 1.0 if every non-cued variable is correct, else 0.0
        per_variable : fraction of the non-cued variables that are correct
    """
    target = states[target_idx]
    non_cued = [k for k in range(K) if k not in cue_vars]              # variables to be recovered
    n_correct = sum(readout[k] == target[k] for k in non_cued)
    per_variable = n_correct / len(non_cued) if non_cued else 1.0      # nothing to recover -> 1
    return float(n_correct == len(non_cued)), per_variable
