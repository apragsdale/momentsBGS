"""
Sparse operators for the single-population two-locus moment system.

Each function returns one operator with unit rate, in continuous time with
time measured in units of 2Ne generations. numerics.generator() combines them
as

    dy/dt = (1/nu) * drift + gamma * selection + (rho/2) * recombination
            + (theta/2) * (mutation_matrix @ y + mutation_inflow)

with gamma = 2Ne*s, rho = 4Ne*r, theta = 4Ne*u and nu = N(t)/Ne.

Model
-----
The left locus (allele frequency p) is under genic selection,
dp = s p(1-p) per generation, with s < 0 for a deleterious allele. The right
locus (frequency q) is neutral. Every moment is the expectation of a "weight"
(D^2, D(1-2q), 2p(1-p), 2q(1-q), or p(1-p)q(1-q)) times a power of the
factor P = 1 - 2p. See basis.py for the full list. The heterozygosities
carry a factor 2 (as in moments.LD) and pi2 does not, so coefficients
linking pi2 to Hl or Hr carry a 1/2, and those from Dr into Hr a 2.

How the equations are derived
-----------------------------
The rows follow from the Ito generator of the two-locus Wright-Fisher
diffusion. tests/test_symbolic.py checks every row against that generator
with sympy. Each equation has two parts:

* the change in the factor f(P) = P^k, which has the same form for every
  statistic, and
* the change in the weight, plus covariances between the weight and the
  factor, which differ between statistics.

Drift: the factor part is (1/2)(1 - P^2) f''(P) - a P f'(P) - c f(P). On
P^k this gives

    k(k-1)/2 * P^(k-2)  -  (k(k-1)/2 + a k + c) * P^k,

and the constants (a, c) depend on the weight:

    Hl  (2, 1)   DD  (4, 3)   Dr  (2, 3)   pi2  (2, 2)

DD, Dr and pi2 also couple to other statistics, as noted in drift() below.

Selection: dP = -2 dp, so the factor part is -(1/2)(1 - P^2) f'(P), which
on P^k gives (k/2) (P^(k+1) - P^(k-1)). The weight part is w P f, where w is
how fast selection changes the weight: w = 1 for 2p(1-p), from
d[2p(1-p)] = 2(1-2p) dp, and w = 2 for D^2, from dD = gamma D P. Together
these give

    (w + k/2) * P^(k+1)  -  (k/2) * P^(k-1).

The right locus is neutral, so selection reaches it only by hitchhiking
through linkage disequilibrium: dq = gamma D. That gives the Dr couplings
in selection().

Any factor power above the largest one kept is replaced by kept moments
through the basis closure (Basis.expand).
"""

import numpy as np
from scipy import sparse

from .basis import Basis


class _Builder:
    """
    Collects the nonzero entries of one operator, row by row.

    add(row, stat, k, value) records that d/dt of moment `row` includes
    value * (stat, k). If (stat, k) is not kept in the basis, the closure
    supplies kept moments and weights to use instead.
    """

    def __init__(self, basis):
        self.basis = basis
        self.rows, self.cols, self.vals = [], [], []

    def add(self, row, stat, k, value):
        # a negative factor power only ever appears with coefficient zero
        # (for example k/2 * P^(k-1) at k = 0)
        if value == 0 or k < 0:
            return
        for col, weight in self.basis.expand((stat, k)):
            self.rows.append(row)
            self.cols.append(col)
            self.vals.append(value * weight)

    def matrix(self):
        n = len(self.basis)
        # the closure can map several terms to the same column: coo_matrix
        # sums duplicate (row, col) entries
        return sparse.coo_matrix(
            (self.vals, (self.rows, self.cols)), shape=(n, n)
        ).tocsc()


def _factor_drift(b, row, stat, k, a, c):
    """(1/2)(1 - P^2) f'' - a P f' - c f, applied to f = P^k."""
    b.add(row, stat, k, -(k * (k - 1) / 2 + a * k + c))
    b.add(row, stat, k - 2, k * (k - 1) / 2)


def _factor_selection(b, row, stat, k, w):
    """w P f - (1/2)(1 - P^2) f', applied to f = P^k."""
    b.add(row, stat, k + 1, w + k / 2)
    b.add(row, stat, k - 1, -k / 2)


def drift(basis: Basis):
    """Genetic drift, at rate 1 / nu."""
    b = _Builder(basis)
    for row, (stat, k) in enumerate(basis):
        if stat == "DD":
            _factor_drift(b, row, "DD", k, a=4, c=3)
            # as in moments.LD: dDD gains Dz + pi2. Here Dz = Dr_1, and the
            # factor raises it to Dr_(k+1).
            b.add(row, "Dr", k + 1, 1.0)
            b.add(row, "pi2", k, 1.0)
        elif stat == "Dr":
            _factor_drift(b, row, "Dr", k, a=2, c=3)
            # covariance of D(1-2q) with the factor: 4 f'(P) times D^2
            b.add(row, "DD", k - 1, 4.0 * k)
        elif stat == "Hl":
            _factor_drift(b, row, "Hl", k, a=2, c=1)
        elif stat == "Hr":
            b.add(row, "Hr", 0, -1.0)
        elif stat == "pi2":
            _factor_drift(b, row, "pi2", k, a=2, c=2)
            # covariance of p(1-p)q(1-q)P^k between the loci: D (1-2q) times
            # P f - (1/2)(1 - P^2) f'. This is the selection factor form with
            # w = 1, but here it couples to Dr.
            b.add(row, "Dr", k + 1, 1 + k / 2)
            b.add(row, "Dr", k - 1, -k / 2)
    return b.matrix()


def selection(basis: Basis):
    """Genic selection at the left locus, at rate gamma."""
    b = _Builder(basis)
    for row, (stat, k) in enumerate(basis):
        if stat == "DD":
            # d(D^2) = 2 gamma D^2 P
            _factor_selection(b, row, "DD", k, w=2)
        elif stat == "Dr":
            # dD = gamma D P
            _factor_selection(b, row, "Dr", k, w=1)
            # d(1-2q) = -2 dq = -2 gamma D, so D(1-2q) gains -2 D^2
            b.add(row, "DD", k, -2.0)
        elif stat == "Hl":
            # d[2p(1-p)] = 2(1-2p) dp = gamma 2p(1-p) P
            _factor_selection(b, row, "Hl", k, w=1)
        elif stat == "Hr":
            # hitchhiking: d[2q(1-q)] = 2(1-2q) dq = 2 gamma D (1-2q)
            b.add(row, "Dr", 0, 2.0)
        elif stat == "pi2":
            # change in p(1-p), with q(1-q) fixed
            _factor_selection(b, row, "pi2", k, w=1)
            # hitchhiking changes q(1-q) by gamma D (1-2q), which leaves
            # p(1-p) D (1-2q). Since p(1-p) = (1 - P^2)/4, that is
            # (Dr_k - Dr_(k+2)) / 4.
            b.add(row, "Dr", k, 0.25)
            b.add(row, "Dr", k + 2, -0.25)
    return b.matrix()


def recombination(basis: Basis):
    """Recombination between the two loci, at rate rho / 2: dD = -r D."""
    b = _Builder(basis)
    for row, (stat, k) in enumerate(basis):
        if stat == "DD":
            b.add(row, "DD", k, -2.0)
        elif stat == "Dr":
            b.add(row, "Dr", k, -1.0)
    return b.matrix()


def mutation(basis: Basis, left_factor=1.0):
    """
    Mutation under an infinite-sites approximation. A new mutation arises at
    frequency near zero, so its factor P^k equals 1.

    Returns (M, u), both at unit right-locus rate:

    * u is the inflow of new one-locus diversity, to Hl and Hr: a new
      mutation adds 2p(1-p) at rate 2 x (theta / 2), so H -> theta at
      neutral equilibrium. It does not
      depend on the state, so it is the inhomogeneous term of the ODE. This
      is moments++'s constant moment "I".
    * M creates two-locus diversity (pi2) when a mutation hits one locus
      while the other is already polymorphic.

    left_factor = theta_left / theta scales mutations at the left locus. The
    system's mutation term is (theta / 2) * (M @ y + u).
    """
    n = len(basis)
    b = _Builder(basis)
    u = np.zeros(n)
    for row, (stat, k) in enumerate(basis):
        if stat == "Hl":
            u[row] = 2.0 * left_factor
        elif stat == "Hr":
            u[row] = 2.0
        elif stat == "pi2":
            # right-locus mutation while the left locus is polymorphic:
            # p(1-p) P^k = Hl_k / 2
            b.add(row, "Hl", k, 0.5)
            # left-locus mutation while the right locus is polymorphic
            b.add(row, "Hr", 0, 0.5 * left_factor)
    return b.matrix(), u
