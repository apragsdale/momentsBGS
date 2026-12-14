"""
Two-locus test of extrapolating even and odd powers separately (P basis),
plus a check of whether each parity branch is actually monotone in k.
"""
import sys
import numpy as np
import momentsBGS as mb

sys.path.insert(0, __file__.rsplit("/", 1)[0])
sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/positive_selection")
import compare as C  # noqa: E402
from mixed_closure import build_fn as pb  # noqa: E402
from one_locus import ParityBasis  # noqa: E402


def cmp(gamma, history, orders, ref_order, degrees=(2, 4)):
    ref, _ = C.run(mb.Basis(ref_order, "truncate"), pb(mb.Basis(ref_order, "truncate"), gamma, C.RHO, C.THETA), history)
    print(f"gamma={gamma:+}, {'equilibrium' if not history else 'bottleneck history'}  (! = unstable)")
    for O in orders:
        cases = [("trunc", mb.Basis(O, "truncate")), ("extrap", mb.Basis(O))]
        cases += [(f"parity d={d}", ParityBasis(O, degree=d)) for d in degrees]
        row = []
        for name, b in cases:
            res, ev = C.run(b, pb(b, gamma, C.RHO, C.THETA), history)
            err = max(np.max(np.abs(a / r - 1)) for a, r in zip(res, ref))
            row.append(f"{name} {err:.0e}{'!' if ev > 1e-9 else ' '}")
        print(f"   O={O:3}: " + "  ".join(row))


def monotone(gamma, order=300):
    b = mb.Basis(order, "truncate")
    from scipy.sparse.linalg import spsolve
    A, u = pb(b, gamma, C.RHO, C.THETA)((1.0,))
    y = spsolve(A, -u)
    out = []
    for s in ["Hl", "DD", "Dr", "pi2"]:
        m = np.array([y[b.index((s, k))] for k in range(61)])
        flags = []
        for par, lab in ((0, "even"), (1, "odd")):
            br = m[par::2]
            dif = np.diff(br)
            ok = np.all(dif < 0) or np.all(dif > 0)
            flags.append(f"{lab} {'mono' if ok else 'NOT mono (sign changes ' + str(int(np.sum(np.diff(np.sign(br)) != 0))) + ')'}")
        out.append(f"{s}: " + ", ".join(flags))
    print(f"  gamma={gamma:+}: " + "; ".join(out))


if __name__ == "__main__":
    print("Are the parity branches monotone in k (k <= 60, converged)?")
    for g in [-50.0, -2.0, 5.0, 20.0, 50.0]:
        monotone(g)
    bott = [(0.05, 0.02), (5.0, 0.05), (0.5, 0.01)]
    cmp(-200.0, [], [10, 20, 40], 600)
    cmp(-50.0, [], [10, 20, 40], 300)
    cmp(-2.0, [], [5, 10, 20], 200)
    cmp(-50.0, bott, [10, 20, 40, 60], 400)
    cmp(5.0, [], [5, 10, 20], 100)
    cmp(20.0, [], [10, 20, 30, 40], 160)
    cmp(50.0, [], [20, 40, 60, 80], 300)
    cmp(100.0, [], [40, 80, 120, 160], 400)
