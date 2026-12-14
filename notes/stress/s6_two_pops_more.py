"""Section 6: two populations with positive selection and migration; histories."""
import time
import warnings

import numpy as np

import momentsBGS as mb
from momentsBGS import multipop
from common import Log

warnings.simplefilter("ignore", mb.ClosureWarning)
log = Log()
TH = 1e-3
t0 = time.time()


def stats(y):
    v = y.basis.vars
    fs = [v.D[0] ** 2, v.D[1] ** 2, v.D[0] * v.D[1], v.D[0] * v.P[0] * v.Q[0], v.D[1] * v.Q[0],
          (1 - v.P[0] ** 2) * (1 - v.Q[0] ** 2) / 16, (1 - v.P[1] ** 2) / 4, (1 - v.P[0] * v.P[1]) / 4,
          (v.P[0] - v.P[1]) / 2]
    return np.array([y.expectation(f) for f in fs])


def rel(a, b):
    scale = np.maximum(np.abs(b), 1e-3 * np.abs(b).max())
    return np.max(np.abs(a - b) / scale)


def left_slowest(y, nus, g, rho, m):
    A, _ = multipop.generator(y.basis, nus, g, rho, TH, None, m)
    idx = [i for i, k in enumerate(y.basis) if k.family == "Hl"]
    w = np.linalg.eigvals(A[idx][:, idx].toarray())
    return w.real.max()


# positive selection with migration, equilibrium
nus, m = [1.0, 2.0], [[0, 1.0], [0.5, 0]]
for g in (2.0, 5.0, 10.0):
    for rho in (0.0, 1.0, 100.0):
        O = int(1.5 * g * max(nus)) + 10
        p = f"g={g:+} rho={rho:g} O={O}"
        y = multipop.steady_state(O, npops=2, nu=nus, gamma=g, rho=rho, theta=TH, m=m)
        y2 = multipop.steady_state(O + 16, npops=2, nu=nus, gamma=g, rho=rho, theta=TH, m=m)
        e = rel(stats(y), stats(y2))
        log.check("pos_mig", p, f"order {O} vs {O + 16}", f"{e:.1e}", e < 1e-4)
        ev = left_slowest(y, nus, g, rho, m)
        log.check("pos_mig", p, "left block slowest eig", f"{ev:+.3f}", ev < -0.05)
        v = y.basis.vars
        for i in (0, 1):
            dd = y.expectation(v.D[i] ** 2)
            pi2 = y.expectation((1 - v.P[i] ** 2) * (1 - v.Q[i] ** 2) / 16)
            log.check("pos_mig", p, f"0<=DD_{i}<=pi2_{i}", f"{dd:.2e}/{pi2:.2e}", 0 <= dd <= pi2)
    print(f"g={g} done {time.time() - t0:.0f}s", flush=True)

# histories: split, then size changes with migration
hist = [([0.2, 3.0], 0.05, [[0, 2.0], [0.5, 0]]), ([1.0, lambda t: 3.0 * np.exp(t / 0.05)], 0.05, [[0, 0.5], [0.5, 0]])]
# gamma = 5 would need order ~90 in two populations (too slow here)
for g in (-20.0, -5.0, 0.0, 2.0):
    for rho in (0.0, 1.0, 100.0):
        p = f"g={g:+} rho={rho:g}"
        res = {}
        nmax = 3.0 * np.e
        for O in ((10, 18) if g <= 0 else (int(1.5 * g * nmax) + 10, int(1.5 * g * nmax) + 26)):
            for method in ("auto", "adaptive"):
                y = multipop.split(mb.steady_state(O, gamma=g, rho=rho, theta=TH))
                out = []
                for nus_, T, m_ in hist:
                    const = not any(callable(x) for x in nus_)
                    meth = method if (const or method == "adaptive") else "auto"
                    kw = dict(rtol=1e-7) if meth == "adaptive" else {}
                    y = multipop.integrate(y, T, nu=nus_, gamma=g, rho=rho, theta=TH, m=m_, method=meth, **kw)
                    out.append(stats(y))
                res[(O, method)] = out
        Os = sorted({k[0] for k in res})
        e = max(rel(a, b) for a, b in zip(res[(Os[0], "auto")], res[(Os[1], "auto")]))
        log.check("hist2", p, f"order {Os[0]} vs {Os[1]}", f"{e:.1e}", e < 1e-4)
        e = max(rel(a, b) for a, b in zip(res[(Os[0], "adaptive")][:1], res[(Os[0], "auto")][:1]))
        log.check("hist2", p, "adaptive vs exact (constant epoch)", f"{e:.1e}", e < 1e-5)
    print(f"hist g={g} done {time.time() - t0:.0f}s", flush=True)
log.summary()
