"""
Compare closures in the P = (1-2p) basis and the u = (1-p) basis, for
purifying and positive selection, at equilibrium and through a bottleneck.

Reference: P basis with truncation at a high, converged order. Compared:
DD_0, Dr_0, pi2_0, Hl_0, Hr (identical polynomials in both bases).
"""

import sys

import numpy as np
from scipy.sparse.linalg import spsolve

import momentsBGS as mb
from momentsBGS.numerics import evolve

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from ubasis import UBasis, build_fn as ubuild  # noqa: E402

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/positive_selection")
from mixed_closure import build_fn as pbuild  # noqa: E402

STATS = [("DD", 0), ("Dr", 0), ("pi2", 0), ("Hl", 0), ("Hr", 0)]
RHO, THETA = 1.0, 0.01


def run(basis, build, history):
    A, b = build((1.0,))
    y = spsolve(A, -b)
    ev = np.linalg.eigvals(A.toarray()).real.max()
    out = [np.array([y[basis.index(s)] for s in STATS])]
    for nu, T in history:
        y = evolve(y, build, T, (nu,), "exact", None, None, None, None)
        out.append(np.array([y[basis.index(s)] for s in STATS]))
    return out, ev


def compare(gamma, history, orders, ref_order):
    ref, _ = run(mb.Basis(ref_order, "truncate"), pbuild(mb.Basis(ref_order, "truncate"), gamma, RHO, THETA), history)
    label = "equilibrium" if not history else "bottleneck history"
    print(f"gamma={gamma:+}, {label}  (max rel. error over epochs; ! = unstable)")
    for O in orders:
        row = []
        cases = [
            ("P trunc", mb.Basis(O, "truncate"), pbuild),
            ("P extrap", mb.Basis(O), pbuild),
            ("u trunc", UBasis(O, "truncate"), ubuild),
            ("u extrap", UBasis(O), ubuild),
        ]
        for name, basis, bf in cases:
            res, ev = run(basis, bf(basis, gamma, RHO, THETA), history)
            err = max(np.max(np.abs(a / r - 1)) for a, r in zip(res, ref))
            row.append(f"{name} {err:.0e}{'!' if ev > 1e-9 else ' '}")
        print(f"   O={O:3}: " + "  ".join(row))


if __name__ == "__main__":
    bottleneck = [(0.05, 0.02), (5.0, 0.05), (0.5, 0.01)]
    compare(-200.0, [], [10, 20, 40], 600)
    compare(-50.0, [], [10, 20], 300)
    compare(-2.0, [], [5, 10, 20], 200)
    compare(-50.0, bottleneck, [10, 20, 40, 60], 400)
    compare(5.0, [], [5, 10, 20], 100)
    compare(20.0, [], [10, 20, 30, 40], 160)
    compare(50.0, [], [10, 20, 40, 60, 80], 300)
    compare(100.0, [], [20, 40, 80, 120, 160], 400)
