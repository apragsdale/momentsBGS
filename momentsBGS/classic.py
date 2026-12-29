"""
Classic background selection (BGS) in any number of populations.

This is the strong-selection limit, 2 N |s| >> 1 in every population, in
which the frequency q of the deleterious allele is set by mutation and
selection alone: q = u / |s| at equilibrium. It follows Nordborg (1997) in
tracing two neutral lineages back in time, each linked to either the wild-type
or the deleterious allele.
Unlike the moment equations in numerics.py and multipop.py, it needs no
closure, but it ignores drift of the deleterious allele.

Because q is tiny, BGS is a small perturbation of the neutral coalescent, and
we solve for the part of it that is proportional to q.

One lineage
    Write the probability that a lineage in population i is linked to the
    deleterious allele as q_i (1 + x). A newly sampled lineage has x = 0.
    Going back in time, while it stays in population i,

        dx/dt = -|s_i| - (|s_i| + r) x,

    so x falls to -|s_i| / (|s_i| + r): deleterious alleles are young, so older
    lineages are rarely linked to one. A migrating lineage keeps its x.

Two lineages
    BGS changes how a pair of lineages behaves in two ways:

    * Coalescence. A pair in population i coalesces at 1 + q_i x1 x2 times the
      neutral rate. For old lineages in one population this is Nordborg's
      lambda, 1 + q (|s| / (|s| + r))^2.
    * Migration, if q differs between populations. A lineage moves from i back
      to l at 1 + (q_l - q_i) x times the neutral rate. As x < 0, it is less
      likely to come from a population where the deleterious allele is common.

The equations
    H_ij is the neutral diversity between lineages sampled from populations i
    and j, and R0_ij is the amount by which BGS lowers it. R1_ij and R2_ij are
    the contributions to R0 per unit of x1 (for the lineage in i) and of
    x1 x2. W_l = q_l H is there only to keep the equations linear. Forward in
    time, with k_i = |s_i| + r,

        dH/dt   = A H + theta
        dq_i/dt = u - |s_i| q_i + sum_l m_il (q_l - q_i)
        dW_l/dt = A W_l + H dq_l/dt + theta q_l
        dR2/dt  = (A - k_i - k_j) R2 + (W_i / nu_i if i = j)
        dR1/dt  = (A - k_i) R1 - |s_j| R2
                  - sum_l m_il (q_l - q_i) (H_lj - H_ij)
        dR0/dt  = A R0 - |s_i| R1_ij - |s_j| R1_ji

    where A is the neutral structured coalescent: migration of either lineage,
    minus coalescence at 1 / nu_i when i = j. Then

        -log(B_ij) = R0_ij / H_ij.

Pulses of migration
    If a fraction f of population d is replaced by migrants from population s,
    a lineage in d was in s before the pulse with probability P_ds = f, and in
    d with P_dd = 1 - f. For every other population P_ii = 1. Then

        q  -> q' = P q
        H  -> P H P^T,  and the same for R2 and R0
        R1 -> P R1 P^T - E,  E_ij = sum_l P_il (q_l - q'_i) (H P^T)_lj

    E is the migration term of dR1/dt for an instantaneous event.

Changing the rates over time
    All rates may differ between epochs, as long as selection stays strong.
    After a change in s or u, q moves to its new balance over about 1 / |s|
    generations. The equation for x keeps its form: its derivation uses only
    how q changes, not that q is at balance.

Time is in units of 2Ne generations. In these units |s_i| is |gamma_i|, r is
rho / 2, u is theta_left / 2 and m_il is m[i][l].
"""

import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from .multipop import _check_pulse, _migration_matrix, _per_pop
from .numerics import _check, evolve, resolve_method

# warn below this effective strength of selection, |gamma| nu = 2 N |s|
MIN_GAMMA_NU = 10


class ClassicStats:
    """
    Diversity at a neutral locus linked to one selected locus.

    Hr, Hr_neutral and log_B are dictionaries over pairs of populations,
    named as in multipop: "Hr_0_0" is the diversity within population 0 and
    "Hr_0_1" that between populations 0 and 1. stats["Hr_0_1"] is short for
    stats.Hr["Hr_0_1"].
    """

    def __init__(self, y, npops):
        # [H, W_0, W_1, ..., R2, R1, R0, q]; all but q are npops x npops matrices
        self.y = np.asarray(y, dtype=float)
        self.npops = npops

    @property
    def matrices(self):
        """H, W_0, W_1, ..., R2, R1 and R0, as an array of matrices."""
        return self.y[: -self.npops].reshape(-1, self.npops, self.npops)

    @property
    def q(self):
        """Frequency of the deleterious allele in each population."""
        return self.y[-self.npops :]

    def _by_name(self, matrix):
        n = self.npops
        return {f"Hr_{i}_{j}": matrix[i, j] for i in range(n) for j in range(i, n)}

    @property
    def Hr_neutral(self):
        """Diversity without selection."""
        return self._by_name(self.matrices[0])

    @property
    def log_B(self):
        """log(B), the log of the reduction in diversity caused by BGS."""
        H, R0 = self.matrices[0], self.matrices[-1]
        return self._by_name(-R0 / H)

    @property
    def Hr(self):
        """Diversity with background selection."""
        log_B = self.log_B
        return {name: H * np.exp(log_B[name]) for name, H in self.Hr_neutral.items()}

    def __getitem__(self, name):
        return self.Hr[name]

    def __repr__(self):
        return f"ClassicStats(npops={self.npops})"


def _generator(nu, gamma, rho, theta, theta_left, M):
    """
    (S, b) with dy/dt = S y + b, for y as in ClassicStats; see the equations
    at the top of this file.
    """
    n = len(nu)
    I = np.eye(n)

    # A matrix such as H is stored row by row, so H[i, j] is entry i * n + j.
    # These apply an n x n operator to its first or second population.
    def first(op):
        return np.kron(op, I)

    def second(op):
        return np.kron(I, op)

    s = np.diag(np.abs(gamma))
    k = s + rho / 2 * I
    u = theta_left / 2
    pops = range(n)

    # neutral structured coalescent
    migration = M - np.diag(M.sum(axis=1))
    coalescence = [first(np.diag(I[i])) @ second(np.diag(I[i])) / nu[i] for i in pops]
    A = first(migration) + second(migration) - sum(coalescence)

    # dq/dt = u + Q q
    Q = migration - s

    # R1 from W: migration depends on the background if q differs
    R1_from_W = [np.zeros((n * n, n * n)) for _ in pops]
    for i in pops:
        for l in pops:
            if l != i:
                move = first(M[i, l] * np.outer(I[i], I[l] - I[i]))  # m_il (H_lj - H_ij)
                R1_from_W[l] -= move
                R1_from_W[i] += move

    one = np.eye(n * n)
    transpose = one.reshape(n, n, n, n).transpose(1, 0, 2, 3).reshape(n * n, n * n)
    ones = np.ones((n * n, 1))

    # positions of H, W, R2, R1, R0 and q in y
    sizes = [n * n, n**3, n * n, n * n, n * n, n]
    ends = np.cumsum(sizes)
    H, W, R2, R1, R0, q = [slice(end - size, end) for size, end in zip(sizes, ends)]

    S = np.zeros((ends[-1], ends[-1]))
    S[H, H] = A
    S[W, W] = np.kron(I, A) + np.kron(Q, one)
    S[W, H] = u * np.vstack([one] * n)
    S[W, q] = theta * np.kron(I, ones)
    S[R2, R2] = A - first(k) - second(k)
    S[R2, W] = np.hstack(coalescence)
    S[R1, R1] = A - first(k)
    S[R1, R2] = -second(s)
    S[R1, W] = np.hstack(R1_from_W)
    S[R0, R0] = A
    S[R0, R1] = -first(s) - second(s) @ transpose
    S[q, q] = Q

    b = np.zeros(ends[-1])
    b[H] = theta
    b[q] = u
    return sparse.csc_matrix(S), b


def _check_selection(gamma, nus, T=0.0):
    """Selection must be negative and strong in every population."""
    if any(g >= 0 for g in gamma):
        raise ValueError("gamma must be negative in every population")
    weakest = min(abs(g) * _smallest(nu, T) for g, nu in zip(gamma, nus))
    if weakest < MIN_GAMMA_NU:
        warnings.warn(
            f"classic BGS assumes strong selection, but |gamma| * nu falls to {weakest:g}. "
            "Compare with the moment equations.",
            stacklevel=3,
        )


def _smallest(nu, T):
    """The smallest value of nu over [0, T], sampled if it is a function."""
    return min(nu(t) for t in np.linspace(0, T, 21)) if callable(nu) else nu


def _has_equilibrium(M):
    """
    Whether any two lineages eventually coalesce: some population must be
    reachable, back in time, from every other.
    """
    n = len(M)
    reachable = np.linalg.matrix_power(np.eye(n) + (M > 0), n) > 0
    return bool(np.any(np.all(reachable, axis=0)))


def steady_state(npops=1, nu=1.0, *, gamma, rho=0.0, theta=0.001, theta_left=None, m=None):
    """
    Equilibrium diversity under classic BGS.

    :param npops: Number of populations.
    :param nu: Relative size of each population (a number for all).
    :param gamma: Scaled selection 2 Ne s in each population (a number for
        all). It must be negative.
    :param rho: Scaled recombination rate 4 Ne r.
    :param theta: Scaled mutation rate 4 Ne u at the neutral locus.
    :param theta_left: The same at the selected locus (default: theta).
    :param m: Scaled migration matrix, m[i][j] = 2 Ne m_ij from j into i.
    """
    nu = _per_pop(nu, npops, "nu")
    gamma = _per_pop(gamma, npops, "gamma")
    M = _migration_matrix(m, npops)
    theta_left = theta if theta_left is None else theta_left
    _check(nu=nu, rho=rho, theta=theta, theta_left=theta_left, gamma=gamma)
    _check_selection(gamma, nu)
    if not _has_equilibrium(M):
        raise ValueError("no equilibrium: migration does not connect the populations")
    S, b = _generator(nu, gamma, rho, theta, theta_left, M)
    return ClassicStats(spsolve(S, -b), npops)


def integrate(stats, T, nu=1.0, *, gamma, rho=0.0, theta=0.001, theta_left=None,
              m=None, method="auto", rtol=1e-5, dt_fac=0.1, dt=1e-4):
    """
    Integrate ClassicStats forward by T (units of 2Ne generations).

    :param nu: Relative size of each population: a number, or a function of
        the time since the start of this call. One per population, or one
        value for all.

    gamma, rho, theta, theta_left and m are as in steady_state(). They are not
    remembered from earlier calls, and may differ from them. The other
    arguments are as in numerics.integrate().
    """
    n = stats.npops
    nus = tuple(_per_pop(nu, n, "nu"))
    gamma = _per_pop(gamma, n, "gamma")
    M = _migration_matrix(m, n)
    theta_left = theta if theta_left is None else theta_left
    method = resolve_method(method, T, varying=any(callable(x) for x in nus))
    _check_selection(gamma, nus, T)

    def build(sizes):
        _check(nu=sizes, rho=rho, theta=theta, theta_left=theta_left, gamma=gamma)
        return _generator(sizes, gamma, rho, theta, theta_left, M)

    # the adaptive tolerance is scaled within each matrix, and within q
    position = np.arange(len(stats.y))
    blocks = [*position[:-n].reshape(-1, n * n), position[-n:]]
    y = evolve(stats.y, build, T, nus, method, rtol, dt_fac, dt, blocks)
    return ClassicStats(y, n)


def split(stats, pop=0):
    """
    Split population `pop` in two. The new population is numbered last.

    Right after the split the two copies are identical, so a pair sampled
    from either is the same as a pair sampled from `pop`.
    """
    n = stats.npops
    if not 0 <= pop < n:
        raise ValueError(f"pop must be between 0 and {n - 1}")
    parent = list(range(n)) + [pop]
    H, *W, R2, R1, R0 = stats.matrices
    matrices = [H, *(W[l] for l in parent), R2, R1, R0]
    y = [matrix[np.ix_(parent, parent)].ravel() for matrix in matrices]
    return ClassicStats(np.concatenate(y + [stats.q[parent]]), n + 1)


def pulse(stats, source, dest, f):
    """
    Instantaneous migration: a fraction f of population `dest` is replaced by
    migrants from population `source`. See the equations at the top of this
    file.
    """
    n = stats.npops
    _check_pulse(n, source, dest, f)
    # P[i, l]: probability that a lineage in i after the pulse was in l before
    P = np.eye(n)
    P[dest, dest] = 1 - f
    P[dest, source] = f

    H, *_, R2, R1, R0 = stats.matrices
    q = stats.q
    H_new = P @ H @ P.T
    q_new = P @ q
    W_new = [q_l * H_new for q_l in q_new]
    # sum over l of P_il (q_l - q_new_i) (H P^T)_lj
    from_q = P @ np.diag(q) @ H @ P.T - np.diag(q_new) @ H_new
    matrices = [H_new, *W_new, P @ R2 @ P.T, P @ R1 @ P.T - from_q, P @ R0 @ P.T]
    return ClassicStats(np.concatenate([matrix.ravel() for matrix in matrices] + [q_new]), n)
