"""Small Markov-chain helpers for the three-state customer model.

States are always in this order: 0 = Active, 1 = At risk, 2 = Churned.
Rows of a transition matrix are "this month", columns are "next month".
"""
import numpy as np

STATES = ("Active", "At risk", "Churned")
ACTIVE, AT_RISK, CHURNED = range(3)


def build_matrix(churn_active, churn_at_risk, active_to_risk, risk_to_active):
    """Three-state transition matrix. Churned is absorbing (customers don't come back)."""
    matrix = np.array([
        [1 - active_to_risk - churn_active, active_to_risk, churn_active],
        [risk_to_active, 1 - risk_to_active - churn_at_risk, churn_at_risk],
        [0.0, 0.0, 1.0],
    ])
    check_matrix(matrix)
    return matrix


def check_matrix(matrix):
    if (matrix < 0).any() or (matrix > 1).any():
        raise ValueError("Every probability must be between 0 and 1.")
    if not np.allclose(matrix.sum(axis=1), 1.0):
        raise ValueError("Every row must add up to 1.")


def with_retention_program(matrix, effect):
    """Move `effect` probability from At risk -> Churned to At risk -> Active."""
    new = matrix.copy()
    new[AT_RISK, ACTIVE] += effect
    new[AT_RISK, CHURNED] -= effect
    check_matrix(new)
    return new


def forecast(start_counts, matrix, months):
    """Expected number of customers in each state, month 0..months (rows)."""
    history = [np.asarray(start_counts, dtype=float)]
    for _ in range(months):
        history.append(history[-1] @ matrix)
    return np.vstack(history)


def simulate(start_counts, matrix, months, replications, seed=0):
    """Simulate every customer's path many times.

    Returns an array (replications, months + 1, 3) of customer counts per state.
    """
    rng = np.random.default_rng(seed)
    start = np.repeat(np.arange(3), np.asarray(start_counts, dtype=int))
    state = np.tile(start, (replications, 1))
    cumulative = matrix.cumsum(axis=1)
    out = np.zeros((replications, months + 1, 3), dtype=int)
    out[:, 0] = np.asarray(start_counts, dtype=int)
    for m in range(1, months + 1):
        draw = rng.random(state.shape)
        # the next state is the first column whose cumulative probability passes the draw
        state = (draw[..., None] > cumulative[state]).sum(axis=-1)
        state = np.minimum(state, 2)
        for s in range(3):
            out[:, m, s] = (state == s).sum(axis=1)
    return out
