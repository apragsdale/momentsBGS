"""Section 1: one population at equilibrium across gamma, rho, nu."""
import time

import numpy as np
from scipy.sparse.linalg import spsolve

import momentsBGS as mb
from common import Log, user_order, ref_order, max_rel, max_real_eig, exact_Hl, hausdorff

THETA = 1e-3
GAMMAS = [-2000, -500, -100, -20, -5, -1, -0.1, 0, 0.1, 1, 5, 20, 100, 300]
RHOS = [0, 0.01, 1, 10, 100, 1e3, 1e4]
NUS = [0.1, 1, 10]

log = Log()
t0 = time.time()
for nu in NUS:
    for g in GAMMAS:
        g = float(g)
        if abs(g) * nu > 1000:
            continue
        O = user_order(g, nu)
        Or = ref_order(g, nu)
        for rho in RHOS:
            p = f"nu={nu} g={g:+} rho={rho} O={O}"
            kw = dict(nu=nu, gamma=g, rho=rho, theta=THETA)
            try:
                y = mb.steady_state(O, **kw)
                ref = mb.steady_state(Or, closure="truncate", **kw)
            except Exception as e:
                log.check("eq", p, "exception", repr(e), False)
                continue
            if not np.all(np.isfinite(y.y)):
                log.check("eq", p, "finite", "nan/inf", False)
                continue
            # 1. convergence against high-order truncation
            e = max_rel(y, ref)
            log.check("eq", p, "vs_ref", f"{e:.1e}", e < 1e-4)
            # reference itself converged? compare to a slightly lower order
            ref2 = mb.steady_state(Or - 20, closure="truncate", **kw)
            e2 = max_rel(ref2, ref)
            log.check("eq", p, "ref_converged", f"{e2:.1e}", e2 < 1e-6)
            # 2. exact one-locus Hl
            ex = exact_Hl(g, nu, THETA)
            e = abs(y["Hl_0"] / ex - 1)
            log.check("eq", p, "Hl_exact", f"{e:.1e}", e < 1e-6)
            e = abs(ref["Hl_0"] / ex - 1)
            log.check("eq", p, "Hl_exact_ref", f"{e:.1e}", e < 1e-8)
            # 3. exact constraints, on the user-order and reference solutions
            for lab, s in (("user", y), ("ref", ref)):
                for name, v in hausdorff(s, s.basis.order):
                    log.check("eq", p, f"hausdorff_{lab}:{name}", f"{v:.2e}", False)
            # 4. neutral right locus: Hr = theta nu / 2 when gamma = 0
            if g == 0:
                e = abs(y["Hr"] / (THETA * nu) - 1)
                log.check("eq", p, "Hr_neutral", f"{e:.1e}", e < 1e-10)
            # 5. stability of the user's system
            A, b = mb.generator(y.basis, nu, g, rho, THETA)
            ev = max_real_eig(A)
            log.check("eq", p, "stable", f"{ev:+.2e}", not (ev > 1e-8))
    print(f"nu={nu} done ({time.time() - t0:.0f}s)", flush=True)

# 6. neutral vs moments.LD (independent code)
import moments
for nu in NUS:
    for rho in RHOS:
        ld = moments.LD.LDstats(moments.LD.Numerics.steady_state([nu], rho=rho, theta=THETA), num_pops=1)
        dd, dz, pi2 = ld[0][0], ld[0][1], ld[0][2]
        y = mb.steady_state(10, nu=nu, gamma=0.0, rho=rho, theta=THETA)
        for nm, a, b in (("DD", y["DD_0"], dd), ("Dz", y["Dr_1"], dz), ("pi2", y["pi2_0"], pi2)):
            e = abs(a / b - 1)
            log.check("ld", f"nu={nu} rho={rho}", nm, f"{e:.1e}", e < 1e-6)
log.summary()
