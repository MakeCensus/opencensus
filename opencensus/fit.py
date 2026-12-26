"""Fit household weights to targets.

Every method takes
  a       households x targets: how much one household adds to each target
  target  the totals to match
  base    starting weights
and returns one weight per household.
"""

import numpy as np
from scipy import sparse


def ipf(a: sparse.csr_array, target: np.ndarray, base: np.ndarray, tolerance=1e-4, max_rounds=300) -> np.ndarray:
    """Iterative proportional fitting.

    Take the targets one at a time and scale the households that count towards
    it by target / current total. Repeat until all targets hold together, or
    until 50 more rounds barely help (some targets conflict slightly). A
    household with two people in a target is scaled twice.
    """
    a = a.tocsc()
    w = base.copy()
    columns = [(a.indices[i:j], a.data[i:j]) for i, j in zip(a.indptr[:-1], a.indptr[1:])]
    last = np.inf
    for i in range(max_rounds):
        for (rows, count), t in zip(columns, target):
            total = w[rows] @ count
            if total > 0:
                # the limits only matter for near-empty cells
                w[rows] *= np.clip(t / total, 0.01, 100) ** count
        error = np.abs(a.T @ w - target).sum() / target.sum()
        if error < tolerance:
            break
        if i % 50 == 49:
            if error > 0.9 * last:
                break
            last = error
    return w


def entropy(a: sparse.csr_array, target: np.ndarray, base: np.ndarray, tolerance=1e-4, max_steps=200) -> np.ndarray:
    """Entropy balancing: the weights closest to base (relative entropy) that match the targets.

    Same kind of solution as IPF, but solved for all targets at once (Newton's
    method on the dual). Each target may be missed slightly, so conflicting or
    nearly empty targets give way instead of distorting the rest.
    """
    a = a.tocsr()
    at = a.T.tocsr()
    slack = 0.1 + tolerance * target
    x = np.zeros(a.shape[1])

    def objective(x):
        eta = a @ x
        if eta.max() > 50:
            return np.inf, None
        w = base * np.exp(eta)
        return w.sum() - target @ x + 0.5 * (slack * x * x).sum(), w

    f, w = objective(x)
    for _ in range(max_steps):
        gradient = at @ w - target + slack * x
        if np.abs(gradient / np.sqrt(target + 1)).max() < 1e-4:
            return w
        step = np.linalg.solve((at @ (sparse.diags_array(w) @ a)).toarray() + np.diag(slack), gradient)
        size, slope = 1.0, gradient @ step
        while True:
            f_new, w_new = objective(x - size * step)
            if f_new <= f - 1e-4 * size * slope + 1e-9 * abs(f):
                break
            size /= 2
            if size < 1e-10:
                raise RuntimeError("entropy balancing: line search failed")
        x, f, w = x - size * step, f_new, w_new
    raise RuntimeError("entropy balancing did not converge")


METHODS = {"ipf": ipf, "entropy": entropy}


def whole_households(w: np.ndarray, order: np.ndarray, rng) -> np.ndarray:
    """Systematic sampling: each household is drawn floor(w) or ceil(w) times."""
    total = int(round(w.sum()))
    cum = np.cumsum(w[order]) * total / w.sum()
    points = np.arange(total) + rng.random()
    return order[np.minimum(np.searchsorted(cum, points, side="right"), len(order) - 1)]


def effective_sample(w: np.ndarray) -> float:
    """Number of equally weighted households that would carry the same information."""
    return w.sum() ** 2 / (w ** 2).sum()
