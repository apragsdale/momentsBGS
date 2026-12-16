"""
Steady state and integration of the two-locus moment system.

Parameters are scaled by a reference size Ne, and time is in units of 2Ne
generations (the moments.LD conventions):

    nu    = N / Ne      relative population size
    gamma = 2 Ne s      scaled selection at the left locus (< 0 deleterious)
    rho   = 4 Ne r      scaled recombination between the two loci
    theta = 4 Ne u      scaled mutation rate at the right (neutral) locus
    theta_left          scaled mutation rate at the left locus (defaults to
                            theta)

The moments y evolve as dy/dt = A y + b. A is a sparse matrix built from the
operators in operators.py, and b is the inflow of new mutations.

* Steady state: solve A y* = -b.
* Constant population size: the system has constant coefficients, so it is
  solved exactly with a matrix exponential (see _exact).
* Continuous size changes: we use Crank-Nicolson with adaptive time steps.
"""

import functools

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import expm_multiply, factorized, spsolve

from . import operators
from .basis import Basis, check_closure, check_order, resolve_closure
from .stats import Stats

METHODS = ("auto", "exact", "adaptive", "cn")


# ---------------------------------------------------------------------------
# Building the system
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=16)
def _unit_operators(basis_key):
    """
    Drift, selection and recombination at unit rate, cached per basis.
    Adaptive integration rebuilds A at every step, so caching avoids having to
    recompute these operators.  Scalar values (1/nu, gamma, rho) change between
    steps, which multiply the cached unit operators.
    """
    basis = Basis(*basis_key)
    return operators.drift(basis), operators.selection(basis), operators.recombination(basis)


def generator(basis, nu=1.0, gamma=0.0, rho=0.0, theta=0.001, theta_left=None):
    """
    Returns (A, b) with dy/dt = A @ y + b, where A is a sparse CSC matrix.

    :param basis: A Basis.
    :param nu: Relative population size. Drift is scaled by 1/nu, so to
        average over a time interval, pass the harmonic mean size over it.
    """
    _check(nu=nu, rho=rho, theta=theta, theta_left=theta_left, gamma=gamma)
    drift, selection, recombination = _unit_operators(basis.key)
    left_factor = 1.0 if theta_left is None else theta_left / theta
    mutation, inflow = operators.mutation(basis, left_factor=left_factor)
    A = drift / nu + gamma * selection + rho / 2 * recombination + theta / 2 * mutation
    b = theta / 2 * inflow
    return A.tocsc(), b


def _as_basis(order, closure, degree, gamma):
    """
    A Basis given as is (warning if its closure does not suit gamma), or one
    built for a factor order, with the closure chosen from gamma if None.
    """
    if isinstance(order, Basis):
        check_closure(order.closure, gamma, stacklevel=3)
        return order
    return Basis(order, resolve_closure(closure, gamma, stacklevel=3), degree)


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def steady_state(
    order,
    nu=1.0,
    gamma=0.0,
    rho=0.0,
    theta=0.001,
    theta_left=None,
    closure=None,
    degree=4,
):
    """
    Equilibrium expectations: the solution of A @ y = -b.

    :param order: Factor order, or a Basis. If a Basis is given, closure and
        degree are taken from it and the arguments here are ignored.
    :param closure: None (default) to choose from the sign of gamma:
        "extrapolate" for gamma <= 0, "even-odd" for gamma > 0. Or one of
        "extrapolate", "even-odd", "truncate"; a ClosureWarning is raised if an
        extrapolating closure does not suit the sign of gamma (see basis.py).
    :param degree: Degree of the extrapolating polynomial.
    """
    basis = _as_basis(order, closure, degree, gamma)
    check_order(basis, gamma, nu)
    A, b = generator(basis, nu, gamma, rho, theta, theta_left)
    return Stats(spsolve(A, -b), basis)


def integrate(
    stats,
    T,
    nu=1.0,
    gamma=0.0,
    rho=0.0,
    theta=0.001,
    theta_left=None,
    method="auto",
    rtol=1e-5,
    dt_fac=0.1,
    dt=1e-4,
):
    """
    Integrate forward in time by T (in units of 2Ne generations) and return
    a new Stats object.

    :param stats: Starting Stats, for example from steady_state(). The
        result uses the same basis, and so the same closure: a
        ClosureWarning is raised if it does not suit the sign of gamma.
    :param nu: Relative population size: a number, or a function nu(t) of the
        time elapsed since the start of this call.
    :param method:
        "auto": "exact" if nu is a number, otherwise "adaptive".
        "exact": matrix exponential, for constant nu only. It is computed
        densely or with expm_multiply, whichever is expected to be faster
        (_use_expm_multiply).
        "adaptive": Crank-Nicolson with adaptive steps.
        "cn": Crank-Nicolson with a fixed step dt, for large systems.
    :param rtol: Relative tolerance for each adaptive step (error per step,
        as in moments). Errors accumulate over steps, so the final error is
        larger: in tests, about 1-5x rtol at rtol = 1e-4 and up to ~20x at
        rtol = 1e-6. The default 1e-5 gave errors below 1e-4.
    :param dt_fac: Largest adaptive step, as a fraction of T.
    :param dt: Step size for method "cn".
    """
    method = resolve_method(method, T, varying=callable(nu))
    basis = stats.basis
    check_closure(basis.closure, gamma)
    check_order(basis, gamma, nu, T)

    def build(nus):
        return generator(basis, nus[0], gamma, rho, theta, theta_left)

    y = evolve(stats.y, build, T, (nu,), method, rtol, dt_fac, dt, basis.blocks())
    return Stats(y, basis)


# ---------------------------------------------------------------------------
# Integrators, shared with the multi-population model (multipop.py)
# ---------------------------------------------------------------------------
#
# Each takes build(nus) -> (A, b), where nus holds one relative size per
# population, and nus itself: a number or a function of time for each
# population.


def resolve_method(method, T, varying):
    """Check T and method, and turn "auto" into "exact" or "adaptive"."""
    if T < 0:
        raise ValueError("integration time must be non-negative")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if method == "auto":
        return "adaptive" if varying else "exact"
    if method == "exact" and varying:
        raise ValueError("the exact method requires constant population sizes")
    return method


def evolve(y, build, T, nus, method, rtol, dt_fac, dt, blocks):
    """
    Integrate dy/dt = A y + b over [0, T]; see integrate() for methods.
    blocks: index arrays of the statistics, for the adaptive tolerance.
    """
    y = np.array(y, dtype=float)
    if T == 0:
        return y
    if method == "exact":
        return _exact(y, build, T, nus)
    if method == "adaptive":
        return _adaptive(y, build, T, nus, rtol, dt_fac, blocks)
    return _fixed_cn(y, build, T, nus, dt)


# ---------------------------------------------------------------------------
# Exact solution for constant parameters
# ---------------------------------------------------------------------------

# Threshold on the cost ratio in _use_expm_multiply, fitted by timing both
# methods on 180 one- and two-population systems (orders 4-550, nu 0.2-5,
# T 0.001-2): it came within 1% of always picking the faster method. The
# optimum is flat (0.003-0.01 stays within 20%), and it depends somewhat on
# the machine's BLAS.
EXPM_COST_THRESHOLD = 0.0089


def _use_expm_multiply(B, T):
    """
    Choose how to compute exp(B T) z: True for scipy's expm_multiply on the
    sparse matrix, False for a dense expm. Both are accurate to ~1e-10; the
    choice is only about speed, from a rough cost model of each:

    * dense expm (scaling and squaring) does about 6 + s products of dense
      n x n matrices, with s = log2(T ||B||_1 / 5.4) squarings: cost ~ n^3
      (6 + s), whatever the sparsity;
    * expm_multiply does about T ||B||_1 sparse matrix-vector products:
      cost ~ nnz T ||B||_1, which grows with the epoch length and with the
      fastest rates in B (drift at high order, small nu).

    So expm_multiply wins for short epochs and sparse matrices (two
    populations at the usual orders), and dense expm for long epochs of
    high-order systems, where ||B|| is large.
    """
    n = B.shape[0]
    a = T * sparse.linalg.norm(B, 1)  # T ||B||_1
    squarings = max(0, np.ceil(np.log2(a / 5.4))) if a > 0 else 0
    cost_sparse = B.nnz * max(a, 1.0)
    cost_dense = n**3 * (6 + squarings)
    return cost_sparse / cost_dense < EXPM_COST_THRESHOLD


def _exact(y, build, T, nus):
    """
    With constant A and b the solution is a matrix exponential. Augmenting
    the state with a constant 1,

        d/dt [y; 1] = [[A, b], [0, 0]] [y; 1],

    gives y(T) without solving for an equilibrium, so it also works when A
    is singular (two populations without migration have no equilibrium).
    There is no time step. The exponential is computed densely or with
    expm_multiply, whichever is expected to be faster (_use_expm_multiply).
    """
    A, b = build(nus)
    n = A.shape[0]
    B = sparse.bmat([[A, sparse.csc_matrix(b.reshape(-1, 1))], [None, sparse.csc_matrix((1, 1))]]).tocsc()
    z = np.append(y, 1.0)
    if _use_expm_multiply(B, T):
        return expm_multiply(B * T, z)[:n]
    return (linalg.expm(B.toarray() * T) @ z)[:n]


# ---------------------------------------------------------------------------
# Crank-Nicolson steps for population sizes that change over time
# ---------------------------------------------------------------------------

# Nodes and weights of the 5-point Gauss-Legendre rule, mapped to [0, 1]
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(5)
_GL_NODES, _GL_WEIGHTS = (_GL_NODES + 1) / 2, _GL_WEIGHTS / 2


def _harmonic_nu(nu, t, h):
    """
    Harmonic mean of nu over the step [t, t + h].

    Drift enters as (1/nu(t)) * drift, so averaging the equations over a
    step averages 1/nu, which is the harmonic mean of nu. Each step gets its
    own value, so the integration follows nu(t) as the steps shrink. moments
    does the same with compute_N_effective.
    """
    if not callable(nu):
        return nu
    inverse = [1.0 / nu(t + h * x) for x in _GL_NODES]
    if not all(np.isfinite(inverse)) or min(inverse) <= 0:
        raise ValueError("relative population size must be positive")
    return 1.0 / np.dot(_GL_WEIGHTS, inverse)


def _cn_step(y, build, t, h, nus):
    """
    One Crank-Nicolson step from t to t + h:

        (I - h/2 A) y_new = (I + h/2 A) y + h b
    """
    A, b = build(tuple(_harmonic_nu(nu, t, h) for nu in nus))
    I = sparse.identity(A.shape[0], format="csc")
    solve = factorized((I - h / 2 * A).tocsc())
    return solve((I + h / 2 * A) @ y + h * b)


def _fixed_cn(y, build, T, nus, dt):
    if dt <= 0:
        raise ValueError("dt must be positive")
    t = 0.0
    while t < T:
        h = min(dt, T - t)
        y = _cn_step(y, build, t, h, nus)
        t += h
    return y


def _scaled_error(full, half, blocks, rtol):
    """
    Estimated error of a step divided by its tolerance. A value at most 1
    means the step is accepted.

    full is the result of one step of length h, and half the result of two
    steps of length h/2. Crank-Nicolson is second order, so the error of the
    full step is about |full - half| / 3 (Richardson's estimate).

    The tolerance is rtol * |y| + atol, with atol set within each statistic
    (block) to 1e-3 * rtol times that statistic's largest magnitude.
    * Per statistic: one atol for the whole vector, as moments uses for an
      SFS, would not work here. Hr ~ 1e-3 while DD ~ 1e-10, so a shared
      atol would leave errors in DD unchecked.
    * Proportional to rtol: tightening rtol then also tightens control of
      the smallest moments. With a fixed atol the stress tests found errors
      stuck near 1e-5 however small rtol was.
    """
    atol = np.empty_like(half)
    for block in blocks:
        atol[block] = 1e-3 * rtol * np.max(np.abs(half[block]))
    tolerance = atol + rtol * np.abs(half)
    difference = np.abs(half - full)
    # if a whole statistic is zero its tolerance is zero: accept it if the
    # difference is also zero, and reject it otherwise
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            tolerance > 0,
            difference / (3 * tolerance),
            np.where(difference > 0, np.inf, 0.0),
        )
    return np.max(ratio)


def _adaptive(y, build, T, nus, rtol, dt_fac, blocks):
    """
    Crank-Nicolson with step doubling, as in moments' SFS integration.

    Each step is taken once with length h and again as two steps of h/2. If
    they agree within tolerance the step is accepted, keeping the more
    accurate two-half-step result. Either way, the next step length is
    scaled by 0.9 * err^(-1/3), limited to between 0.2x and 2x. The exponent
    is -1/3 because the local error of a second-order method scales as h^3.
    """
    if rtol <= 0 or not 0 < dt_fac <= 1:
        raise ValueError("rtol must be positive and 0 < dt_fac <= 1")
    dt_max = dt_fac * T
    # The floor has to sit well below 1/(fastest rate), which grows like
    # order^2 / nu: after a jump in size at the start of an epoch, a
    # high-order system needs steps far below dt_max / 1000 to resolve the
    # transient (found by the stress tests). Rejections shrink the step
    # geometrically, so a low floor costs almost nothing.
    dt_min = dt_max * 0.5**30

    t, dt = 0.0, dt_max
    while t < T:
        h = min(dt, T - t)
        full = _cn_step(y, build, t, h, nus)
        half = _cn_step(y, build, t, h / 2, nus)
        half = _cn_step(half, build, t + h / 2, h / 2, nus)

        err = _scaled_error(full, half, blocks, rtol)
        if err == 0:
            factor = 2.0
        else:
            factor = min(2.0, max(0.2, 0.9 * err ** (-1 / 3)))

        if err > 1:
            # Reject the step. moments accepts a failing step once it reaches
            # the minimum length, with a warning. Raise instead, because an
            # inaccurate step here usually means the system is too stiff for
            # Crank-Nicolson (e.g. a very large order).
            if h <= dt_min:
                raise RuntimeError(
                    f"adaptive step reached its minimum ({dt_min:.2e}) without "
                    f"meeting the tolerance at t = {t:.4g}; split the epoch at "
                    "any discontinuity, or loosen rtol"
                )
            dt = max(dt_min, h * factor)
            continue

        y, t = half, t + h
        dt = max(dt_min, min(dt_max, h * factor))
    return y


def _check(nu, rho, theta, theta_left, gamma=0.0):
    """
    Validate scaled parameters. Every value must be finite: comparisons
    such as nu <= 0 are False for NaN, so without the finiteness checks a
    NaN would pass silently and fill the result with NaNs (found by the
    stress tests). gamma and nu may be one value or one per population.
    """
    def finite(x):
        return bool(np.all(np.isfinite(np.asarray(x, dtype=float))))

    if not callable(nu):
        if not finite(nu) or np.any(np.asarray(nu, dtype=float) <= 0):
            raise ValueError("relative population size must be positive and finite")
    if not finite(gamma):
        raise ValueError("selection coefficient must be finite")
    if not finite(rho) or rho < 0:
        raise ValueError("recombination rate must be non-negative and finite")
    if not finite(theta) or theta <= 0:
        raise ValueError("mutation rate must be positive and finite")
    if theta_left is not None and (not finite(theta_left) or theta_left < 0):
        raise ValueError("left-locus mutation rate must be non-negative and finite")
