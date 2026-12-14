"""Section 2: histories, integrators, fixed points."""
import time

import numpy as np
import moments

import momentsBGS as mb
from common import Log, max_rel, hausdorff, NAMES

THETA = 1e-3
log = Log()
t0 = time.time()

HISTORIES = {
    "bottleneck": [(0.1, 0.05), (1.0, 0.1)],
    "expansion": [(5.0, 0.1)],
    "crash": [(0.01, 0.005), (2.0, 0.05)],
    "growth": [(lambda t: 0.5 * (10.0 / 0.5) ** (t / 0.2), 0.2)],
}


def run(y, hist, gamma, rho, method="auto", rtol=1e-6, dt=None):
    out = []
    for nu, T in hist:
        kw = dict(nu=nu, gamma=gamma, rho=rho, theta=THETA)
        if method == "cn":
            y = mb.integrate(y, T, method="cn", dt=dt, **kw)
        elif method == "adaptive":
            y = mb.integrate(y, T, method="adaptive", rtol=rtol, **kw)
        else:
            y = mb.integrate(y, T, **kw)
        out.append(y)
    return out


def max_gnu(hist, gamma):
    m = 1.0
    for nu, T in hist:
        if callable(nu):
            m = max(m, max(nu(T * x) for x in np.linspace(0, 1, 11)))
        else:
            m = max(m, nu)
    return abs(gamma) * m


def moments_hl(hist, gamma, n=400):
    """E[2p(1-p)] (heterozygosity) from moments' SFS integration (independent code)."""
    fs = moments.Spectrum(moments.LinearSystem_1D.steady_state_1D(n, gamma=gamma, h=0.5)) * THETA
    out = []
    for nu, T in hist:
        fs.integrate([nu] if not callable(nu) else (lambda t, f=nu: [f(t)]), T, gamma=gamma, h=0.5, theta=THETA)
        i = np.arange(n + 1)
        out.append(float(np.sum(fs.data * 2 * i * (n - i) / (n * (n - 1)))))
    return out


for gamma in [-200.0, -20.0, -1.0, 0.0, 5.0, 20.0, 50.0]:
    for rho in [0.0, 1.0, 100.0]:
        base = f"g={gamma:+} rho={rho}"
        O = 20 if gamma <= 0 else int(1.5 * gamma) + 10
        y0 = mb.steady_state(O, gamma=gamma, rho=rho, theta=THETA)
        # fixed point under each method
        for method in ("exact", "adaptive", "cn"):
            kw = dict(nu=1.0, gamma=gamma, rho=rho, theta=THETA)
            if method == "cn":
                y1 = mb.integrate(y0, 0.5, method="cn", dt=0.01, **kw)
            else:
                y1 = mb.integrate(y0, 0.5, method=method, **kw)
            e = max_rel(y1, y0)
            log.check("fixed", base, method, f"{e:.1e}", e < 1e-8)
        # relaxation from zero
        z = mb.Stats(np.zeros(len(y0.y)), y0.basis)
        y1 = mb.integrate(z, 40.0, nu=1.0, gamma=gamma, rho=rho, theta=THETA)
        e = max_rel(y1, y0)
        log.check("relax", base, "from_zero", f"{e:.1e}", e < 1e-6)
        # one step vs two halves
        ya = mb.integrate(y0, 0.2, nu=3.0, gamma=gamma, rho=rho, theta=THETA)
        yb = mb.integrate(mb.integrate(y0, 0.1, nu=3.0, gamma=gamma, rho=rho, theta=THETA),
                          0.1, nu=3.0, gamma=gamma, rho=rho, theta=THETA)
        e = max_rel(ya, yb)
        log.check("semigroup", base, "halves", f"{e:.1e}", e < 1e-9)

        for hname, hist in HISTORIES.items():
            p = f"{base} {hname}"
            ge = max_gnu(hist, gamma)
            O = 20 if gamma <= 0 else int(1.5 * ge) + 10
            Or = int(3 * ge) + 60
            if Or > 700:
                continue
            try:
                ys = run(mb.steady_state(O, gamma=gamma, rho=rho, theta=THETA), hist, gamma, rho)
                rs = run(mb.steady_state(Or, gamma=gamma, rho=rho, theta=THETA, closure="truncate"), hist, gamma, rho)
            except Exception as ex:
                log.check("hist", p, "exception", repr(ex)[:120], False)
                continue
            e = max(max_rel(a, b) for a, b in zip(ys, rs))
            log.check("hist", p, "vs_ref", f"{e:.1e}", e < 1e-4, f"(O={O}, ref {Or})")
            for s in ys + rs:
                for name, v in hausdorff(s, s.basis.order):
                    log.check("hist", p, f"hausdorff:{name}", f"{v:.2e}", False, f"(order {s.basis.order})")
            # adaptive vs exact for the constant epochs
            if not any(callable(nu) for nu, _ in hist):
                ya = run(mb.steady_state(O, gamma=gamma, rho=rho, theta=THETA), hist, gamma, rho, "adaptive", 1e-7)
                e = max(max_rel(a, b) for a, b in zip(ya, ys))
                log.check("hist", p, "adaptive_vs_exact", f"{e:.1e}", e < 1e-5)
            else:
                yc = run(mb.steady_state(O, gamma=gamma, rho=rho, theta=THETA), hist, gamma, rho, "cn", dt=2e-4)
                e = max(max_rel(a, b) for a, b in zip(yc, ys))
                log.check("hist", p, "adaptive_vs_cn", f"{e:.1e}", e < 1e-4)
            # one-locus Hl against moments' SFS integration
            if rho == 1.0:
                try:
                    hl = moments_hl(hist, gamma)
                    e = max(abs(s["Hl_0"] / h - 1) for s, h in zip(rs, hl))
                    log.check("hist", p, "Hl_vs_moments_sfs", f"{e:.1e}", e < 2e-3)
                except Exception as ex:
                    log.check("hist", p, "moments_exception", repr(ex)[:120], False)
    print(f"gamma={gamma} done ({time.time() - t0:.0f}s)", flush=True)
log.summary()
