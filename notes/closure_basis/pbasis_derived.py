"""
Prototype: factor v^k with v = p (derived allele frequency). Same cores as
basis.Basis. Closures: truncate, extrapolate, and "zero" (m_(O+1) = 0).
"""
from collections import defaultdict

import numpy as np
from scipy import sparse

from momentsBGS.basis import Basis
from momentsBGS.polynomial import Poly, apply
import ubasis
from ubasis import _divide_left, Q, D

V = 0
v, q, d = (Poly.variable(3, i) for i in range(3))


def drift():
    P = 1 - 2 * v
    var_D = v * (1 - v) * (1 - q * q) / 4 + d * P * q - d * d
    return [
        (v * (1 - v) / 2, (V, V)),
        ((1 - q * q) / 2, (Q, Q)),
        (var_D / 2, (D, D)),
        (-2 * d, (V, Q)),  # Cov(dp, dQ) = -2D
        (d * P, (V, D)),  # Cov(dp, dD) = D(1-2p)
        (-2 * d * q, (Q, D)),
        (-d, (D,)),
    ]


def selection():
    P = 1 - 2 * v
    return [(v * (1 - v), (V,)), (-2 * d, (Q,)), (P * d, (D,))]


class VBasis(ubasis.UBasis):
    def __init__(self, order, closure="extrapolate", degree=4):
        self.zero = closure == "zero"
        super().__init__(order, "truncate" if self.zero else closure, degree)

    def polynomial(self, stat, k):
        f = v**k
        if stat == "DD":
            return d * d * f
        if stat == "Dr":
            return d * q * f
        # heterozygosities 2p(1-p) (as in momentsBGS / moments.LD); pi2 unscaled
        if stat == "Hl":
            return 2 * v * (1 - v) * f
        if stat == "Hr":
            return (1 - q * q) / 2
        return v * (1 - v) * (1 - q * q) / 4 * f

    def expand(self, key):
        stat, k = key
        if self.zero and k > self.max_k[stat]:
            return []
        return Basis.expand(self, key)


def mutation(basis, left_factor=1.0):
    n = len(basis)
    rows, cols, vals = [], [], []
    inflow = np.zeros(n)
    for row, (stat, k) in enumerate(basis):
        f = basis.polynomial(stat, k)
        r = (f.derivative(Q) * -2.0).substitute({Q: 1.0, D: 0.0})
        l = f.derivative(V).substitute({V: 0.0, D: 0.0})  # new alleles at p = 0
        for img, factor in ((r, 1.0), (l, left_factor)):
            if not img:
                continue
            if set(img) <= {(0, 0, 0)}:
                inflow[row] += factor * img.get((0, 0, 0), 0.0)
                continue
            for (s, kk), c in basis.decompose(img).items():
                for col, w in basis.expand((s, kk)):
                    rows.append(row); cols.append(col); vals.append(factor * c * w)
    return sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc(), inflow


def build_fn(basis, gamma, rho, theta, theta_left=None):
    Dm = ubasis._assemble(basis, drift())
    S = ubasis._assemble(basis, selection())
    R = ubasis._assemble(basis, ubasis.recombination())
    M, inflow = mutation(basis, 1.0 if theta_left is None else theta_left / theta)

    def build(nus):
        return (Dm / nus[0] + gamma * S + rho / 2 * R + theta / 2 * M).tocsc(), theta / 2 * inflow

    return build
