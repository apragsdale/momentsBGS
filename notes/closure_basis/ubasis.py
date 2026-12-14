"""
Prototype: the single-population system with factor u^k, u = 1 - p (the
ancestral allele frequency), instead of P^k = (1 - 2p)^k.

Moments (same cores as basis.Basis):

    DD_k = E[D^2 u^k], Dr_k = E[D (1-2q) u^k], Hl_k = E[p(1-p) u^k],
    Hr = E[q(1-q)], pi2_k = E[p(1-p) q(1-q) u^k]

The k = 0 moments are identical to the P basis. The rows are derived by
applying the generator, written in (u, Q, D) coordinates, to each moment's
polynomial. For a positive core the sequence m_k is a Hausdorff moment
sequence in k (completely monotone), so it has no (-1)^k component.
"""

from collections import defaultdict

import numpy as np
from scipy import sparse

from momentsBGS.basis import Basis, _lagrange_weight
from momentsBGS.polynomial import Poly, apply

U, Q, D = 0, 1, 2
NV = 3
u, q, d = (Poly.variable(NV, i) for i in range(3))
one = Poly.constant(NV, 1.0)


# generator in (u, Q, D); p = 1 - u, P = 1 - 2p = 2u - 1 ---------------------
def drift():
    P = 2 * u - 1
    var_D = u * (1 - u) * (1 - q * q) / 4 + d * P * q - d * d
    return [
        (u * (1 - u) / 2, (U, U)),  # Var(du) = p(1-p)
        ((1 - q * q) / 2, (Q, Q)),
        (var_D / 2, (D, D)),
        (2 * d, (U, Q)),  # Cov(du, dQ) = 2D
        (-d * P, (U, D)),  # Cov(du, dD) = -D(1-2p)
        (-2 * d * q, (Q, D)),
        (-d, (D,)),
    ]


def selection():
    P = 2 * u - 1
    return [(-u * (1 - u), (U,)), (-2 * d, (Q,)), (P * d, (D,))]


def recombination():
    return [(-d, (D,))]


# basis, decomposition, closure ---------------------------------------------
class UBasis(Basis):
    """Same layout and closure options as basis.Basis, with factor u^k."""

    def polynomial(self, stat, k):
        f = u**k
        if stat == "DD":
            return d * d * f
        if stat == "Dr":
            return d * q * f
        # heterozygosities 2p(1-p) (as in momentsBGS / moments.LD); pi2 unscaled
        if stat == "Hl":
            return 2 * u * (1 - u) * f
        if stat == "Hr":
            return (1 - q * q) / 2
        return u * (1 - u) * (1 - q * q) / 4 * f

    def decompose(self, f, tol=1e-9):
        """{(stat, k): c}; k is not bounded by the order."""
        out = defaultdict(float)
        by = defaultdict(dict)
        for e, c in f.items():
            by[(e[Q], e[D])][e[U]] = c
        left, quad = {}, {}
        for (eq, ed), us in by.items():
            if ed == 2 and eq == 0:
                for k, c in us.items():
                    out[("DD", k)] += c
            elif ed == 1 and eq == 1:
                for k, c in us.items():
                    out[("Dr", k)] += c
            elif ed == 0 and eq == 2:
                quad = us
            elif ed == 0 and eq == 0:
                left = dict(us)
            elif any(abs(c) > tol for c in us.values()):
                raise ValueError(f"term Q^{eq} D^{ed} outside the basis")
        if quad:
            # (1 - Q^2)/4 has Q^2 coefficient -1/4
            w = {k: -4 * c for k, c in quad.items()}
            for k, c in w.items():
                left[k] = left.get(k, 0.0) - c / 4
            c0 = w.get(0, 0.0) if set(w) == {0} else None
            if c0 is not None:  # P-constant: right one-locus moment
                out[("Hr", 0)] += c0 / 2
            else:
                for k, c in _divide_left(w, tol).items():
                    out[("pi2", k)] += c
        if left:
            for k, c in _divide_left(left, tol).items():
                out[("Hl", k)] += c / 2
        return {k: c for k, c in out.items() if abs(c) > tol}



def _divide_left(g, tol):
    """h with g(u) = u(1 - u) h(u); g must vanish at u = 0 and u = 1."""
    n = max(g) if g else 0
    coef = np.zeros(n + 1)
    for k, c in g.items():
        coef[k] = c
    if abs(coef[0]) > tol or abs(coef.sum()) > tol * max(1, np.abs(coef).sum()):
        raise ValueError("left polynomial does not vanish at monomorphic sites")
    over_u = coef[1:]  # g / u
    h = np.cumsum(over_u)[:-1]  # (g/u) / (1 - u), exact since (g/u)(1) = 0
    return {k: c for k, c in enumerate(h) if abs(c) > tol}


def _assemble(basis, op):
    rows, cols, vals = [], [], []
    for row, (stat, k) in enumerate(basis):
        img = apply(op, basis.polynomial(stat, k))
        for (s, kk), c in basis.decompose(img).items():
            for col, w in basis.expand((s, kk)):
                rows.append(row)
                cols.append(col)
                vals.append(c * w)
    n = len(basis)
    return sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()


def mutation(basis, left_factor=1.0):
    """New mutations arrive at p = 0, i.e. u = 1."""
    n = len(basis)
    rows, cols, vals = [], [], []
    u_in = np.zeros(n)
    for row, (stat, k) in enumerate(basis):
        f = basis.polynomial(stat, k)
        # right locus: d/dq = -2 d/dQ at Q = 1, D = 0
        r = (f.derivative(Q) * -2.0).substitute({Q: 1.0, D: 0.0})
        # left locus: d/dp = -d/du at u = 1, D = 0
        l = (f.derivative(U) * -1.0).substitute({U: 1.0, D: 0.0})
        for img, factor in ((r, 1.0), (l, left_factor)):
            if not img:
                continue
            if set(img) <= {(0, 0, 0)}:
                u_in[row] += factor * img.get((0, 0, 0), 0.0)
                continue
            for (s, kk), c in basis.decompose(img).items():
                for col, w in basis.expand((s, kk)):
                    rows.append(row)
                    cols.append(col)
                    vals.append(factor * c * w)
    return sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc(), u_in


def build_fn(basis, gamma, rho, theta, theta_left=None):
    Dm, S, R = _assemble(basis, drift()), _assemble(basis, selection()), _assemble(basis, recombination())
    M, uin = mutation(basis, 1.0 if theta_left is None else theta_left / theta)

    def build(nus):
        return (Dm / nus[0] + gamma * S + rho / 2 * R + theta / 2 * M).tocsc(), theta / 2 * uin

    return build
