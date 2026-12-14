"""
Test a closure that fits m_k = poly_d(k) + (-1)^k poly_d1(k) through the top
d + d1 + 2 kept moments, against truncation and plain extrapolation.
"""
import numpy as np
from scipy.sparse.linalg import spsolve

import momentsBGS as mb
from momentsBGS import operators
from momentsBGS.numerics import evolve


class MixedBasis(mb.Basis):
    def __init__(self, order, d=4, d1=2):
        super().__init__(order, closure="extrapolate", degree=d)
        self.d1 = d1

    def expand(self, key):
        stat, k = key
        kmax = self.max_k[stat]
        if k <= kmax:
            return [(self.index((stat, k)), 1.0)]
        n = min(self.degree + self.d1 + 2, kmax + 1)
        d1 = min(self.d1, n // 2 - 1)
        d = n - d1 - 2
        nodes = np.arange(kmax, kmax - n, -1)
        # columns: k^i (i <= d) and (-1)^k k^j (j <= d1), in local coordinates
        def row(x):
            t = (x - kmax) / n
            return np.concatenate([t ** np.arange(d + 1), (-1.0) ** x * t ** np.arange(d1 + 1)])
        V = np.array([row(x) for x in nodes])
        w = np.linalg.lstsq(V.T, row(k), rcond=None)[0]
        return [(self.index((stat, int(x))), float(c)) for x, c in zip(nodes, w)]


def build_fn(basis, gamma, rho, theta):
    D, S, R = operators.drift(basis), operators.selection(basis), operators.recombination(basis)
    M, u = operators.mutation(basis)
    def build(nus):
        return (D / nus[0] + gamma * S + rho / 2 * R + theta / 2 * M).tocsc(), theta / 2 * u
    return build


STATS = [("DD", 0), ("Dr", 1), ("pi2", 0), ("Hl", 0), ("Hr", 0)]


def run(basis, gamma, history, rho=1.0, theta=0.01):
    build = build_fn(basis, gamma, rho, theta)
    A, b = build((1.0,))
    y = spsolve(A, -b)
    ev = np.linalg.eigvals(A.toarray()).real.max()
    out = [np.array([y[basis.index(s)] for s in STATS])]
    for nu, T in history:
        y = evolve(y, build, T, (nu,), "exact", None, None, None, None)
        out.append(np.array([y[basis.index(s)] for s in STATS]))
    return out, ev


def compare(gamma, history, orders, ref_order):
    ref, _ = run(mb.Basis(ref_order, "truncate"), gamma, history)
    print(f"gamma={gamma}, history={history or 'equilibrium'} (max rel. error over epochs; ! = unstable)")
    for O in orders:
        row = []
        for name, basis in [("trunc", mb.Basis(O, "truncate")), ("extrap", mb.Basis(O)), ("mixed", MixedBasis(O))]:
            res, ev = run(basis, gamma, history)
            err = max(np.max(np.abs(a / r - 1)) for a, r in zip(res, ref))
            row.append(f"{name} {err:.0e}{'!' if ev > 1e-9 else ' '}")
        print(f"   O={O:3}: " + "   ".join(row))


if __name__ == "__main__":
    compare(-200.0, [], [10, 20, 40], 600)
    compare(-2.0, [], [10, 20], 200)
    compare(-50.0, [(0.05, 0.02), (5.0, 0.05), (0.5, 0.01)], [10, 20, 40, 60], 400)
    compare(20.0, [], [10, 20, 30, 40], 160)
    compare(50.0, [], [20, 40, 60, 80], 300)
