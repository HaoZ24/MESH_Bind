"""
Shared MESH-Bind model implementation.
All experiments should import from this module to ensure consistency.

Architecture (from the paper):
- K variables, each one-hot in {0,1}^D
- K independent random projection matrices W_{HLk} ∈ R^{N_H x D}
- Binding: h = sign(Σ_k W_{HLk} · v_k)  (additive in hidden space)
- Per-variable Hebbian readout: W_{LHk} = (1/D) Σ_u v_k^(u) · h^(k,u)^T
- Readout: v_k = WTA(W_{LHk} · h)  (argmax = winner-take-all)
"""
import numpy as np


def make_onehot(idx, D):
    """Create a one-hot vector."""
    v = np.zeros(D)
    v[idx] = 1.0
    return v


def build_network(D, K, N_H):
    """
    Build the MESH network.

    Returns:
        W_HL: list of K matrices, each (N_H, D) — random projections per variable
        W_LH: list of K matrices, each (D, N_H) — Hebbian readout per variable
    """
    W_HL = [np.random.randn(N_H, D) for _ in range(K)]
    W_LH = []
    for i in range(K):
        W_LHi = np.zeros((D, N_H))
        for u in range(D):
            v_u = make_onehot(u, D)
            h_u = np.sign(W_HL[i] @ v_u)
            W_LHi += np.outer(v_u, h_u) / D
        W_LH.append(W_LHi)
    return W_HL, W_LH


def bind_state(state_indices, W_HL, D):
    """
    Bind K variables into a hidden-layer representation.

    Args:
        state_indices: list of K integers, each in [0, D)
        W_HL: list of K projection matrices
        D: feature dimension

    Returns:
        h: sign vector in {-1, +1}^N_H
    """
    N_H = W_HL[0].shape[0]
    h = np.zeros(N_H)
    for k, idx in enumerate(state_indices):
        h += W_HL[k] @ make_onehot(idx, D)
    return np.sign(h)


def superpose(states, W_HL, D):
    """
    Create superposition of S bound states.

    Args:
        states: list of S states, each a list of K indices
        W_HL: list of K projection matrices
        D: feature dimension

    Returns:
        s: integer-valued superposition vector (N_H,)
        hiddens: list of S sign vectors
    """
    hiddens = [bind_state(st, W_HL, D) for st in states]
    s = np.sum(hiddens, axis=0)
    return s, hiddens


def make_cue_signal(cue_vars, target_state, W_HL, D):
    """
    Create partial cue signal in hidden space.

    Args:
        cue_vars: list of cued variable indices
        target_state: list of K indices for the target state
        W_HL: list of K projection matrices
        D: feature dimension

    Returns:
        h_cue: sign vector from cued variables' projections
    """
    N_H = W_HL[0].shape[0]
    h_cue_raw = np.zeros(N_H)
    for k in cue_vars:
        h_cue_raw += W_HL[k] @ make_onehot(target_state[k], D)
    return np.sign(h_cue_raw)


def unbind_init(s, h_cue, beta, t_star=None, use_mask=True):
    """
    Initialize h(0) for unbinding.

    With mask:    h(0) = sign(s + β · 1[|s| ≤ t*] · sign(h_cue))
    Without mask: h(0) = sign(s + β · sign(h_cue))

    Args:
        s: superposition vector
        h_cue: cue signal (already sign'd)
        beta: cue injection strength
        t_star: energy level threshold (only used if use_mask=True)
        use_mask: whether to apply the energy-level mask

    Returns:
        h0: initial hidden state for attractor dynamics
    """
    if use_mask and t_star is not None:
        mask = (np.abs(s) <= t_star).astype(float)
        h0 = np.sign(s.astype(float) + beta * mask * np.sign(h_cue))
    else:
        h0 = np.sign(s.astype(float) + beta * np.sign(h_cue))

    # Break ties
    h0 = np.where(h0 == 0, np.sign(np.random.randn(len(h0))), h0)
    return h0


def clamped_retrieval(h0, W_HL, W_LH, D, K, cue_vars, cue_values, n_iters=30):
    """
    Run attractor dynamics with clamped cue variables.

    Args:
        h0: initial hidden state
        W_HL: list of K projection matrices
        W_LH: list of K readout matrices
        D: feature dimension
        K: number of variables
        cue_vars: list of cued variable indices
        cue_values: dict {var_idx: value_idx} for clamped variables
        n_iters: max iterations

    Returns:
        readout: list of K decoded variable indices
    """
    h = h0.copy()
    for _ in range(n_iters):
        ls = []
        for k in range(K):
            if k in cue_vars:
                ls.append(cue_values[k])
            else:
                ls.append(np.argmax(W_LH[k] @ h))
        h_new = np.zeros_like(h)
        for k in range(K):
            h_new += W_HL[k] @ make_onehot(ls[k], D)
        h_new = np.sign(h_new)
        if np.array_equal(h, h_new):
            break
        h = h_new
    return ls


def direct_readout(h, W_LH, K):
    """Readout all variables without attractor dynamics."""
    return [np.argmax(W_LH[k] @ h) for k in range(K)]


def evaluate_unbinding(states, target_idx, readout, K, cue_vars):
    """
    Evaluate unbinding result.

    Returns:
        exact: 1.0 if all non-cued variables correct, else 0.0
        partial: fraction of non-cued variables correct
    """
    target = states[target_idx]
    non_cue = [k for k in range(K) if k not in cue_vars]
    correct = sum(1 for k in non_cue if readout[k] == target[k])
    partial = correct / len(non_cue) if non_cue else 1.0
    exact = 1.0 if correct == len(non_cue) else 0.0
    return exact, partial


def run_unbinding_trial(D, K, N_H, S, cue_vars=[0], beta=None, t_star=None,
                        use_mask=True, n_nets=30, n_trials_per_net=100):
    """
    Run a full unbinding experiment.

    Args:
        D, K, N_H, S: model parameters
        cue_vars: list of cued variable indices
        beta: cue strength (default: t*+1)
        t_star: energy threshold (default: 0 for even S, 1 for odd S)
        use_mask: whether to use energy-level mask
        n_nets: number of random networks
        n_trials_per_net: trials per network

    Returns:
        mean_exact, mean_partial
    """
    if t_star is None:
        t_star = 0 if S % 2 == 0 else 1
    if beta is None:
        beta = t_star + 1

    exact_all = []
    partial_all = []

    for _ in range(n_nets):
        W_HL, W_LH = build_network(D, K, N_H)
        states = [[np.random.randint(D) for _ in range(K)] for _ in range(S)]
        s, hiddens = superpose(states, W_HL, D)

        for _ in range(n_trials_per_net):
            target_idx = np.random.randint(S)
            target = states[target_idx]

            h_cue = make_cue_signal(cue_vars, target, W_HL, D)
            h0 = unbind_init(s, h_cue, beta, t_star, use_mask)

            cue_values = {k: target[k] for k in cue_vars}
            readout = clamped_retrieval(h0, W_HL, W_LH, D, K, cue_vars, cue_values)

            ex, pa = evaluate_unbinding(states, target_idx, readout, K, cue_vars)
            exact_all.append(ex)
            partial_all.append(pa)

    return np.mean(exact_all), np.mean(partial_all)
