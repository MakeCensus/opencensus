"""Fit household weights to targets.

Every method takes
  a       households x targets: how much one household adds to each target
  target  the totals to match
  base    starting weights
and returns one weight per household.
"""

import numpy as np
from numba import njit
from scipy import sparse

# lets the compiler vectorise sums; nothing here can be nan or infinite by design
FAST = {"reassoc", "contract", "nsz"}
SMALL = 1000  # distinct rows in the small table of ipf


@njit(cache=True, fastmath=FAST)
def _total(w, rows, count, start, several, end):
    """Total of one target. Entries before `several` have a count of 1."""
    s = 0.0
    for p in range(start, several):
        s += w[rows[p]]
    for p in range(several, end):
        s += w[rows[p]] * count[p]
    return s


@njit(cache=True, fastmath=FAST)
def _sweep(w, columns, target):
    """Scale w to each target in turn."""
    start, several, rows, count = columns
    for j in range(len(target)):
        total = _total(w, rows, count, start[j], several[j], start[j + 1])
        if total > 0:
            # the limits only matter for near-empty cells
            f = min(max(target[j] / total, 0.01), 100.0)
            for p in range(start[j], several[j]):
                w[rows[p]] *= f
            for p in range(several[j], start[j + 1]):
                w[rows[p]] *= f ** count[p]


@njit(cache=True, fastmath=FAST)
def _miss(w, columns, target):
    start, several, rows, count = columns
    s = 0.0
    for j in range(len(target)):
        s += abs(_total(w, rows, count, start[j], several[j], start[j + 1]) - target[j])
    return s


@njit(cache=True, fastmath=FAST)
def _ipf(left, right, start, cell_right, base, target, tolerance, max_rounds):
    """IPF on cells, each a (left, right) pair with weight u[left] * base * v[right].

    The cells of left row g are start[g]:start[g + 1]. Returns u and v.
    """
    split = len(left[0]) - 1
    n_left, n_right, right = len(start) - 1, right[4], right[:4]
    u, v = np.ones(n_left), np.ones(n_right)
    q = np.zeros(n_left)  # base x v, added up over the cells of a left row, so w = u x q
    for g in range(n_left):
        for c in range(start[g], start[g + 1]):
            q[g] += base[c]
    w, r, old = q.copy(), np.empty(n_right), np.empty(n_right)
    last = np.inf
    for i in range(max_rounds):
        _sweep(w, left, target[:split])
        error = 0.0
        if split < len(target):
            r[:] = 0.0
            for g in range(n_left):
                u[g] = w[g] / q[g] if q[g] > 0 else 0.0
                for c in range(start[g], start[g + 1]):
                    r[cell_right[c]] += u[g] * base[c]
            r *= v
            old[:] = r
            _sweep(r, right, target[split:])
            for k in range(n_right):
                if old[k] > 0:
                    v[k] *= r[k] / old[k]
            for g in range(n_left):
                s = 0.0
                for c in range(start[g], start[g + 1]):
                    s += base[c] * v[cell_right[c]]
                q[g] = s
                w[g] = u[g] * s
            error = _miss(r, right, target[split:])
        error = (error + _miss(w, left, target[:split])) / target.sum()
        if error < tolerance:
            break
        if i % 50 == 49:
            if error > 0.9 * last:
                break
            last = error
    for g in range(n_left):
        u[g] = w[g] / q[g] if q[g] > 0 else 0.0
    return u, v


def _distinct(a: sparse.csc_array) -> tuple[np.ndarray, np.ndarray]:
    """An example of each distinct row, and which distinct row each row is."""
    # rows are compared by two random sums: 2 x 53 bits, so different rows never meet in practice
    key = a @ np.random.default_rng(0).random((a.shape[1], 2))
    _, first, group = np.unique(key[:, 0] + 1j * key[:, 1], return_index=True, return_inverse=True)
    return first, group


def _columns(a: sparse.csc_array) -> tuple:
    """Rows and counts of each column, with the counts of 1 first."""
    column = np.repeat(np.arange(a.shape[1]), np.diff(a.indptr))
    order = np.lexsort((a.indices, a.data != 1, column))
    start = a.indptr.astype(np.int64)
    several = start[:-1] + np.bincount(column[a.data == 1], minlength=a.shape[1])
    return start, several, a.indices[order].astype(np.int32), a.data[order].astype(float)


def _compress(a: sparse.sparray) -> tuple:
    """The parts of ipf that depend only on the matrix."""
    a = a.tocsc()
    m = a.shape[1]
    # the longest run of last columns with few distinct rows, such as shares of a few attributes
    lo, hi = 0, m
    while lo < hi:
        mid = (lo + hi) // 2
        if len(_distinct(a[:, mid:])[0]) <= SMALL:
            hi = mid
        else:
            lo = mid + 1
    split = lo if a[:, lo:].nnz > a.nnz / 4 else m  # not worth it for a few entries

    first, left = _distinct(a[:, :split])
    # rows with the same first target next to each other in memory
    examples = a[:, :split].tocsr()[first]
    examples.sort_indices()
    lead = np.full(len(first), m)
    some = np.diff(examples.indptr) > 0
    lead[some] = examples.indices[examples.indptr[:-1][some]]
    order = np.argsort(lead, kind="stable")
    rank = np.empty(len(order), dtype=np.int64)
    rank[order] = np.arange(len(order))
    left = rank[left]
    first_right, right = _distinct(a[:, split:])

    cells, cell = np.unique(left * len(first_right) + right, return_inverse=True)
    cell_left, cell_right = np.divmod(cells, len(first_right))
    start = np.r_[0, np.cumsum(np.bincount(cell_left, minlength=len(first)))]
    return (_columns(examples[order].tocsc()),
            (*_columns(a[:, split:].tocsr()[first_right].tocsc()), len(first_right)),
            start, cell_right.astype(np.int32), left, right, cell)


def ipf(a: sparse.csr_array, target: np.ndarray, base: np.ndarray, tolerance=1e-4, max_rounds=300) -> np.ndarray:
    """Iterative proportional fitting.

    Take the targets one at a time and scale the households that count towards
    it by target / current total. Repeat until all targets hold together, or
    until 50 more rounds barely help (some targets conflict slightly). A
    household with two people in a target is scaled twice.

    Two exact shortcuts make it fast. Households with the same row of a are
    always scaled alike, so they are fitted as one. And a weight is its base x a
    factor from the first targets x a factor from the last ones, so the last
    targets (census shares, with few distinct rows) are fitted on a small table.
    """
    if not hasattr(a, "_compressed"):  # kept with the matrix, which every LA of a region shares
        a._compressed = _compress(a)
    *parts, left, right, cell = a._compressed
    u, v = _ipf(*parts, np.bincount(cell, weights=base, minlength=len(parts[3])),
                np.asarray(target, dtype=float), tolerance, max_rounds)
    return base * u[left] * v[right]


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
