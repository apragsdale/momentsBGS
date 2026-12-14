"""
The two-locus diffusion for n populations, as differential operators on
polynomials in P_i = 1 - 2p_i, Q_i = 1 - 2q_i and D_i (see polynomial.py).

Each function returns one process at unit rate, with time in units of 2Ne
generations. The full generator is

    L = sum_i drift(i) / nu_i + sum_i gamma_i selection(i)
        + (rho / 2) sum_i recombination(i) + sum_(i != j) M_ij migration(i, j)

The equation for any moment E[f] is then d E[f] / dt = E[L f], plus the
inflow of new mutations (mutation_images below).

The coefficients come from the haplotype-frequency Wright-Fisher diffusion,
moved into (P, Q, D) coordinates; tests/test_symbolic.py rederives them
with sympy. Per unit time and at nu = 1, in population i:

    drift       Var(dP) = 1 - P^2      Var(dQ) = 1 - Q^2
                Cov(dP, dQ) = 4 D      Cov(dP, dD) = -2 D P
                Cov(dQ, dD) = -2 D Q   E[dD] = -D
                Var(dD) = (1 - P^2)(1 - Q^2)/16 + D P Q - D^2
    selection   dp = gamma p(1-p), so dP = -gamma (1 - P^2) / 2;
                dq = gamma D (hitchhiking), so dQ = -2 gamma D;
                dD = gamma P D
    recombination   dD = -(rho / 2) D
    migration   population i replaces a fraction M_ij of itself with
                migrants from j per unit time:
                dP_i = M_ij (P_j - P_i), dQ_i = M_ij (Q_j - Q_i),
                dD_i = M_ij [(D_j - D_i) + (P_i - P_j)(Q_i - Q_j) / 4]
                The last term is the LD created by mixing populations that
                differ in allele frequency at both loci.
"""

from .polynomial import Poly, Variables


def drift(v: Variables, i):
    P, Q, D = v.P[i], v.Q[i], v.D[i]
    p, q, d = v.p(i), v.q(i), v.d(i)
    var_D = (1 - P * P) * (1 - Q * Q) / 16 + D * P * Q - D * D
    # (1/2) sum_xy Cov(x, y) d^2/dx dy, with mixed terms counted twice
    return [
        ((1 - P * P) / 2, (p, p)),
        ((1 - Q * Q) / 2, (q, q)),
        (var_D / 2, (d, d)),
        (4 * D, (p, q)),
        (-2 * D * P, (p, d)),
        (-2 * D * Q, (q, d)),
        (-D, (d,)),
    ]


def selection(v: Variables, i):
    P, D = v.P[i], v.D[i]
    return [
        (-(1 - P * P) / 2, (v.p(i),)),
        (-2 * D, (v.q(i),)),
        (P * D, (v.d(i),)),
    ]


def recombination(v: Variables, i):
    return [(-v.D[i], (v.d(i),))]


def migration(v: Variables, i, j):
    """Migration into population i from population j."""
    P, Q, D = v.P, v.Q, v.D
    return [
        (P[j] - P[i], (v.p(i),)),
        (Q[j] - Q[i], (v.q(i),)),
        ((D[j] - D[i]) + (P[i] - P[j]) * (Q[i] - Q[j]) / 4, (v.d(i),)),
    ]


def mutation_images(v: Variables, f):
    """
    Inflow of new mutations into E[f], under the infinite-sites model.

    A new mutation in population i starts at frequency 1/(2N_i), with
    frequency zero elsewhere. Population i gets 2 N_i u new mutations per
    generation, so the inflow into E[f] is u times the derivative of f in
    that direction, whatever N_i is. Summed over populations, and in units
    of 2Ne generations, it is (theta / 2) * sum_i df/dx_i.

    For the right locus the derivative is taken at q = 0 (a new site) and
    D = 0 (the new allele's expected LD with the left locus is zero). It
    leaves a polynomial in the left-locus variables. For the left locus,
    swap the roles of the two loci.

    Returns (right, left): the polynomials that new mutations at each locus
    feed into, at unit rate theta / 2. A constant is an inflow that does
    not depend on the state.
    """
    n = v.n
    zero_D = {v.d(i): 0.0 for i in range(n)}
    right = Poly(v.nvars)
    left = Poly(v.nvars)
    for i in range(n):
        # d/dq = -2 d/dQ, and q = 0 is Q = 1
        right.iadd(f.derivative(v.q(i)), -2.0)
        left.iadd(f.derivative(v.p(i)), -2.0)
    right = right.substitute({**{v.q(i): 1.0 for i in range(n)}, **zero_D})
    left = left.substitute({**{v.p(i): 1.0 for i in range(n)}, **zero_D})
    return right, left
