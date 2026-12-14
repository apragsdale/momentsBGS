"""Section 4: two populations."""
import sys
import time
import warnings

import numpy as np
import moments

import momentsBGS as mb
from momentsBGS import multipop
from common import Log, max_rel, NAMES

sys.path.insert(0, __file__.rsplit("/", 3)[0] + "/tests")
from test_multipop import _ld_polynomial  # noqa: E402

warnings.simplefilter("ignore", mb.ClosureWarning)
log = Log()
TH = 1e-3
t0 = time.time()


def vec(y, fs):
    return np.array([y.expectation(f) for f in fs])


# a) neutral equilibrium with migration against moments.LD
for rho in (0.0, 1.0, 100.0, 1e4):
    for m in ([[0, 0.1], [0.1, 0]], [[0, 1.0], [3.0, 0]], [[0, 50.0], [50.0, 0]]):
        for nus in ([1.0, 1.0], [0.2, 5.0]):
            p = f"rho={rho:g} m={m[0][1]},{m[1][0]} nu={nus}"
            try:
                ld = moments.LD.LDstats(moments.LD.Numerics.steady_state(nus, m=m, rho=rho, theta=TH), num_pops=2)
            except Exception as e:
                log.check("ld", p, "moments.LD failed", repr(e)[:80], True)
                continue
            y = multipop.steady_state(4, npops=2, nu=nus, rho=rho, theta=TH, m=m)
            ld_names, h_names = ld.names()
            worst = 0.0
            for names, values in ((ld_names, ld[0]), (h_names, ld[1])):
                scale = max(abs(v) for v in values)
                for name, value in zip(names, values):
                    ours = y.expectation(_ld_polynomial(y.basis.vars, name))
                    worst = max(worst, abs(ours - value) / max(abs(value), 1e-6 * scale))
            log.check("ld", p, "all stats", f"{worst:.1e}", worst < 1e-6)
print(f"a done {time.time() - t0:.0f}s", flush=True)

# b) split then no migration: marginals equal one population, same order and closure
for g in (-200.0, -20.0, -1.0, 0.0, 1.0, 5.0, 10.0):
    for rho in (0.0, 1.0, 100.0, 1e4):
        nus = [2.0, 0.5]
        O = 16 if g <= 0 else int(1.5 * abs(g) * max(nus)) + 10
        p = f"g={g:+} rho={rho:g} O={O}"
        y1 = mb.steady_state(O, gamma=g, rho=rho, theta=TH)
        y2 = multipop.integrate(multipop.split(y1), 0.1, nu=nus, gamma=g, rho=rho, theta=TH)
        for pop in (0, 1):
            r = mb.integrate(y1, 0.1, nu=nus[pop], gamma=g, rho=rho, theta=TH)
            e = max_rel(multipop.marginal(y2, pop), r)
            log.check("split", p, f"marginal{pop}", f"{e:.1e}", e < 1e-7)
        # high-order one-population reference: is the 2-pop answer accurate?
        R = mb.steady_state(max(60, int(3 * abs(g) * max(nus)) + 60), gamma=g, rho=rho, theta=TH, closure="truncate")
        for pop in (0, 1):
            r = mb.integrate(R, 0.1, nu=nus[pop], gamma=g, rho=rho, theta=TH)
            e = max_rel(multipop.marginal(y2, pop), r)
            log.check("split", p, f"marginal{pop}_vs_ref", f"{e:.1e}", e < 1e-4)
print(f"b done {time.time() - t0:.0f}s", flush=True)

# c) label swap with everything asymmetric
for gam in ([-20.0, -5.0], [3.0, 1.0], [-5.0, 3.0]):
    for rho in (0.0, 10.0):
        O = 12
        kw = dict(rho=rho, theta=TH, theta_left=2e-3)
        a = multipop.steady_state(O, npops=2, nu=[0.5, 2.0], gamma=gam, m=[[0, 0.7], [2.0, 0]], **kw)
        b = multipop.steady_state(O, npops=2, nu=[2.0, 0.5], gamma=gam[::-1], m=[[0, 2.0], [0.7, 0]], **kw)
        v = a.basis.vars
        fs = [v.D[0] ** 2, v.D[1] ** 2, v.D[0] * v.D[1], v.D[0] * v.P[0] * v.Q[0], v.D[0] * v.P[1] * v.Q[1],
              (1 - v.P[0] ** 2) * (1 - v.Q[1] ** 2) / 16, (1 - v.P[0] * v.P[1]) / 4, v.D[1] * v.Q[0]]
        swap = lambda f: f.relabel({v.p(0): v.p(1), v.p(1): v.p(0), v.q(0): v.q(1), v.q(1): v.q(0), v.d(0): v.d(1), v.d(1): v.d(0)}, v.nvars)
        e = max(abs(a.expectation(f) / b.expectation(swap(f)) - 1) for f in fs)
        log.check("swap", f"gamma={gam} rho={rho}", "label symmetry", f"{e:.1e}", e < 1e-9)
print(f"c done {time.time() - t0:.0f}s", flush=True)

# d) strong migration: two demes of size 1 act as one population of size 2
for g in (-10.0, 0.0, 3.0):
    for m_ in (20.0, 200.0, 2000.0):
        O = 16 if g <= 0 else int(1.5 * abs(g) * 2) + 10
        y = multipop.steady_state(O, npops=2, nu=[1.0, 1.0], gamma=g, rho=1.0, theta=TH, m=[[0, m_], [m_, 0]])
        r = mb.steady_state(O, nu=2.0, gamma=g, rho=1.0, theta=TH)
        e = max_rel(multipop.marginal(y, 0), r)
        log.check("panmixia", f"g={g:+} m={m_:g}", "marginal vs nu=2", f"{e:.1e}", e < 30 / m_, "(tolerance 30/m)")
print(f"d done {time.time() - t0:.0f}s", flush=True)

# e) equilibria with migration: fixed point, inequalities, order convergence
for g in (-100.0, -20.0, 0.0, 5.0, 10.0):
    for rho in (0.0, 1.0, 100.0):
        m = [[0, 1.0], [0.5, 0]]
        nus = [1.0, 2.0]
        O = 12 if g <= 0 else int(1.5 * abs(g) * max(nus)) + 10
        p = f"g={g:+} rho={rho:g} O={O}"
        y = multipop.steady_state(O, npops=2, nu=nus, gamma=g, rho=rho, theta=TH, m=m)
        z = multipop.integrate(y, 0.3, nu=nus, gamma=g, rho=rho, theta=TH, m=m)
        e = np.max(np.abs(z.y - y.y) / np.maximum(np.abs(y.y), 1e-12 * np.abs(y.y).max()))
        log.check("mig_eq", p, "fixed point", f"{e:.1e}", e < 1e-7)
        v = y.basis.vars
        for i in (0, 1):
            dd = y.expectation(v.D[i] ** 2)
            pi2 = y.expectation((1 - v.P[i] ** 2) * (1 - v.Q[i] ** 2) / 16)
            log.check("mig_eq", p, f"0<=DD_{i}<=pi2_{i}", f"{dd:.2e} vs {pi2:.2e}", 0 <= dd <= pi2)
            hl = [y.expectation((1 - v.P[i] ** 2) / 4 * v.P[i] ** k) for k in range(0, O - 5, 2)]
            ok = min(hl) >= -1e-12 * hl[0] and np.all(np.diff(hl) <= 1e-12 * hl[0])
            log.check("mig_eq", p, f"Hl_{i} even moments", "", ok)
        y2 = multipop.steady_state(O + 16, npops=2, nu=nus, gamma=g, rho=rho, theta=TH, m=m)
        fs = [v.D[0] ** 2, v.D[1] ** 2, v.D[0] * v.D[1], v.D[0] * v.Q[0], v.D[1] * v.Q[0],
              (1 - v.P[0] ** 2) * (1 - v.Q[0] ** 2) / 16, (1 - v.P[0] * v.P[1]) / 4]
        a, b = vec(y, fs), vec(multipop.MultiStats(y2.y, y2.basis), [f for f in fs])
        # expectations through each basis's own variables
        b = np.array([y2.expectation(f) for f in fs])
        e = np.max(np.abs(a / b - 1))
        log.check("mig_eq", p, f"order {O} vs {O + 16}", f"{e:.1e}", e < 1e-4)
    print(f"e g={g} done {time.time() - t0:.0f}s", flush=True)
log.summary()
