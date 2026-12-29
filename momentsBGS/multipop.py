"""
The two-locus moment system for one or two populations with migration.

Scalings are those of numerics.py, per population: nu_i = N_i / Ne,
gamma_i = 2 Ne s_i, and migration M_ij = 2 Ne m_ij, where m_ij is the
fraction of population i replaced by migrants from population j each
generation (the moments.LD convention). The system is

    dy/dt = sum_i drift_i / nu_i + sum_i gamma_i selection_i
            + (rho/2) recombination + sum_(i != j) M_ij migration_ij
            + (theta/2) (mutation @ y + inflow)

Unlike operators.py, the operators here are not written out by hand. Each
row is derived by applying the diffusion generator (diffusion.py) to the
moment's polynomial and decomposing the result onto the basis
(MultiBasis.decompose), with the closure for any term beyond the kept order.
With one population this reproduces operators.py exactly
(tests/test_multipop.py).
"""

import functools

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from . import diffusion
from .basis import Basis, check_closure, check_order, resolve_closure
from .multibasis import MultiBasis
from .numerics import _check, evolve, resolve_method
from .polynomial import Poly, apply
from .stats import Stats


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


def _assemble(basis, operator):
    """Sparse matrix of a differential operator acting on every moment."""
    rows, cols, vals = [], [], []
    for row, key in enumerate(basis):
        image = apply(operator, basis.polynomial(key))
        for term, c in basis.decompose(image).items():
            for col, w in basis.expand(term):
                rows.append(row)
                cols.append(col)
                vals.append(c * w)
    n = len(basis)
    return sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()


def _mutation(basis):
    """
    (M_right, u_right, M_left, u_left): new mutations at each locus, at unit
    rate theta / 2 (see diffusion.mutation_images). The constant part of a
    mutation image is the inflow u; the rest is a moment, giving M.
    """
    n = len(basis)
    zero = (0,) * basis.vars.nvars
    entries = {"right": ([], [], []), "left": ([], [], [])}
    inflow = {"right": np.zeros(n), "left": np.zeros(n)}
    for row, key in enumerate(basis):
        right, left = diffusion.mutation_images(basis.vars, basis.polynomial(key))
        for locus, image in (("right", right), ("left", left)):
            if set(image) <= {zero}:
                # one-locus moments: new sites bring a fixed inflow
                inflow[locus][row] = image.get(zero, 0.0)
                continue
            # two-locus moments: the image is a one-locus moment
            rows, cols, vals = entries[locus]
            for term, c in basis.decompose(image).items():
                for col, w in basis.expand(term):
                    rows.append(row)
                    cols.append(col)
                    vals.append(c * w)
    out = ()
    for locus in ("right", "left"):
        rows, cols, vals = entries[locus]
        M = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
        out += (M, inflow[locus])
    return out


@functools.lru_cache(maxsize=8)
def _unit_operators(basis_key):
    """All operators at unit rate for a basis, cached: deriving them is slow."""
    basis = MultiBasis(*basis_key)
    v = basis.vars
    pops = range(basis.npops)
    ops = {
        "drift": [_assemble(basis, diffusion.drift(v, i)) for i in pops],
        "selection": [_assemble(basis, diffusion.selection(v, i)) for i in pops],
        "recombination": sum(_assemble(basis, diffusion.recombination(v, i)) for i in pops),
        "migration": {
            (i, j): _assemble(basis, diffusion.migration(v, i, j))
            for i in pops
            for j in pops
            if i != j
        },
        "mutation": _mutation(basis),
    }
    return basis, ops


# ---------------------------------------------------------------------------
# The system
# ---------------------------------------------------------------------------


def _per_pop(value, n, name):
    values = list(value) if np.ndim(value) else [value] * n
    if len(values) != n:
        raise ValueError(f"{name} needs one value per population")
    return values


def _migration_matrix(m, n):
    M = np.zeros((n, n)) if m is None else np.array(m, dtype=float)
    if M.shape != (n, n):
        raise ValueError("migration matrix must be npops x npops")
    if not np.all(np.isfinite(M)) or np.any(M < 0):
        raise ValueError("migration rates must be non-negative and finite")
    return M


def generator(basis, nu=1.0, gamma=0.0, rho=0.0, theta=0.001, theta_left=None, m=None):
    """
    Returns (A, b) with dy/dt = A @ y + b.

    :param basis: A MultiBasis.
    :param nu: Relative size of each population (a number for all).
    :param gamma: Scaled selection 2 Ne s in each population (a number for all).
    :param m: Scaled migration matrix, m[i][j] = 2 Ne m_ij from j into i.
    """
    n = basis.npops
    nu = _per_pop(nu, n, "nu")
    gamma = _per_pop(gamma, n, "gamma")
    M = _migration_matrix(m, n)
    _check(nu=nu, rho=rho, theta=theta, theta_left=theta_left, gamma=gamma)
    _, ops = _unit_operators(basis.key)
    left_factor = 1.0 if theta_left is None else theta_left / theta
    M_right, u_right, M_left, u_left = ops["mutation"]
    A = rho / 2 * ops["recombination"] + theta / 2 * (M_right + left_factor * M_left)
    for i in range(n):
        A = A + ops["drift"][i] / nu[i] + gamma[i] * ops["selection"][i]
    for (i, j), op in ops["migration"].items():
        if M[i, j]:
            A = A + M[i, j] * op
    b = theta / 2 * (u_right + left_factor * u_left)
    return A.tocsc(), b


class MultiStats(Stats):
    """
    Expected moments over a MultiBasis: a Stats (lookup by name or key) that
    can also take the expectation of any polynomial in the basis variables.
    """

    def expectation(self, f):
        """E[f] for a polynomial f in the basis variables."""
        return self.basis.functional(f) @ self.y


def _as_multibasis(order, npops, closure, degree, gamma):
    """As numerics._as_basis, for a MultiBasis."""
    if isinstance(order, MultiBasis):
        check_closure(order.closure, gamma, stacklevel=3)
        return order
    return MultiBasis(order, npops, resolve_closure(closure, gamma, stacklevel=3), degree)


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def steady_state(order, npops=2, nu=1.0, gamma=0.0, rho=0.0, theta=0.001,
                 theta_left=None, m=None, closure=None, degree=4):
    """
    Equilibrium moments. With two populations an equilibrium exists only if
    they exchange migrants.

    :param order: Factor order, or a MultiBasis (then npops, closure and
        degree are taken from it).

    :param closure: None (default) to choose from the sign of gamma
        ("even-odd" if any population has gamma > 0, else "extrapolate"), or
        one of "extrapolate", "even-odd", "truncate"; an extrapolating closure
        that does not suit gamma raises a ClosureWarning (see basis.py).
    """
    basis = _as_multibasis(order, npops, closure, degree, gamma)
    check_order(basis, gamma, nu)
    A, b = generator(basis, nu, gamma, rho, theta, theta_left, m)
    return MultiStats(spsolve(A, -b), basis)


def integrate(stats, T, nu=1.0, gamma=0.0, rho=0.0, theta=0.001, theta_left=None,
              m=None, method="auto", rtol=1e-5, dt_fac=0.1, dt=1e-4):
    """
    Integrate MultiStats forward by T (units of 2Ne generations).

    :param nu: Relative size of each population: a number, or a function of
        the time since the start of this call. One per population, or one
        value for all.
    The other arguments are as in generator() and numerics.integrate().
    """
    basis = stats.basis
    nus = tuple(_per_pop(nu, basis.npops, "nu"))
    method = resolve_method(method, T, varying=any(callable(x) for x in nus))
    check_closure(basis.closure, gamma)
    check_order(basis, gamma, nus, T)

    def build(sizes):
        return generator(basis, sizes, gamma, rho, theta, theta_left, m)

    y = evolve(stats.y, build, T, nus, method, rtol, dt_fac, dt, basis.blocks())
    return MultiStats(y, basis)


def split(stats):
    """
    Split one population into two identical copies.

    At the split each moment of the two-population basis becomes a moment
    of the single population: set P_1 = P_0, Q_1 = Q_0, D_1 = D_0 in its
    polynomial and decompose. dl = E[p_1 - p_0] and pi2d start at zero.

    :param stats: Single-population Stats (from numerics) or MultiStats.
    """
    b = stats.basis
    if stats.npops != 1:
        raise ValueError("only a single population can be split")
    # a one-population MultiBasis has the same moments, in the same order, as
    # the Basis of numerics, so either kind of stats.y can be used with it
    one = MultiBasis(b.order, 1, b.closure, b.degree)
    two = MultiBasis(b.order, 2, b.closure, b.degree)
    # variable i (P_0, P_1, Q_0, Q_1, D_0, D_1) -> P, Q or D of one population
    merge = {i: i // 2 for i in range(two.vars.nvars)}
    y = [
        one.functional(two.polynomial(key).relabel(merge, one.vars.nvars)) @ stats.y
        for key in two
    ]
    return MultiStats(y, two)


def pulse(stats, source, dest, f):
    """
    Instantaneous migration: a fraction f of population `dest` is replaced by
    migrants from population `source`.

    With s = source and d = dest, the allele frequencies and LD in d become

        p_d -> (1 - f) p_d + f p_s,  and the same for q_d
        D_d -> (1 - f) D_d + f D_s + f (1 - f) (p_s - p_d) (q_s - q_d)

    Each moment after the pulse is the expectation of its polynomial with
    these substituted. This is exact, except that the Dr moments of highest
    order need pi2 moments one order above those kept, which the closure
    supplies.

    :param stats: MultiStats for two populations.
    :param source: Index of the population the migrants come from.
    :param dest: Index of the population that receives them.
    :param f: Fraction of dest replaced, between 0 and 1.
    """
    _check_pulse(stats.npops, source, dest, f)
    b = stats.basis
    v = b.vars

    # the variables of dest after the pulse, in terms of those before it
    P, Q, D = v.P, v.Q, v.D
    after = {
        v.p(dest): (1 - f) * P[dest] + f * P[source],
        v.q(dest): (1 - f) * Q[dest] + f * Q[source],
        v.d(dest): (1 - f) * D[dest] + f * D[source]
        # p_s - p_d = -(P_s - P_d) / 2, and the same for q
        + f * (1 - f) / 4 * (P[source] - P[dest]) * (Q[source] - Q[dest]),
    }

    @functools.lru_cache(maxsize=None)
    def power(i, k):
        return power(i, k - 1) * after[i] if k else v.one()

    def substitute(polynomial):
        out = Poly(v.nvars)
        for exponents, c in polynomial.items():
            unchanged = tuple(0 if i in after else k for i, k in enumerate(exponents))
            term = Poly(v.nvars, {unchanged: c})
            for i in after:
                if exponents[i]:
                    term = term * power(i, exponents[i])
            out.iadd(term)
        return out

    y = [stats.expectation(substitute(b.polynomial(key))) for key in b]
    return MultiStats(y, b)


def _check_pulse(npops, source, dest, f):
    pops = range(npops)
    if source not in pops or dest not in pops or source == dest:
        raise ValueError(f"source and dest must be two different populations of the {npops}")
    if not 0 <= f <= 1:
        raise ValueError("f must be between 0 and 1")


def marginal(stats, pop):
    """
    The single-population moments of population `pop`, as Stats over a
    basis.Basis of the same order and closure (the inverse of split for
    identical populations).
    """
    b = stats.basis
    single = MultiBasis(b.order, 1, b.closure, b.degree)
    # the variables P, Q, D of the single population -> those of `pop`
    v = b.vars
    to_pop = {0: v.p(pop), 1: v.q(pop), 2: v.d(pop)}
    y = [stats.expectation(single.polynomial(key).relabel(to_pop, v.nvars)) for key in single]
    return Stats(y, Basis(b.order, b.closure, b.degree))
