"""Section 3: edge cases and exact invariances (one population)."""
import warnings

import numpy as np
import demes
import moments

import momentsBGS as mb
from common import Log, max_rel, exact_Hl, hausdorff, NAMES

log = Log()
TH = 1e-3


def attempt(sec, p, name, fn):
    try:
        return fn()
    except Exception as e:
        log.check(sec, p, name, f"exception {e!r}"[:160], False)
        return None


# low orders and every closure: runs, finite, Hl exact at gamma = 0
for O in (0, 1, 2, 3):
    for cl in ("extrapolate", "even-odd", "truncate"):
        for g in (-50.0, 0.0, 50.0):
            p = f"O={O} {cl} g={g:+}"
            y = attempt("loworder", p, "steady", lambda: mb.steady_state(O, gamma=g, rho=1.0, theta=TH, closure=cl))
            if y is None:
                continue
            log.check("loworder", p, "finite", "", np.all(np.isfinite(y.y)))
            if g == 0:
                big = mb.steady_state(20, gamma=0.0, rho=1.0, theta=TH)
                e = max_rel(y, big)
                log.check("loworder", p, "neutral_order_independent", f"{e:.1e}", e < 1e-10)
            z = attempt("loworder", p, "integrate", lambda: mb.integrate(y, 0.1, nu=0.3, gamma=g, rho=1.0, theta=TH))
            if z is not None:
                log.check("loworder", p, "integrate_finite", "", np.all(np.isfinite(z.y)))

# degree larger than order, degree 0 equals truncation
for O in (2, 5):
    for d in (0, 1, 8):
        p = f"O={O} degree={d}"
        y = attempt("degree", p, "steady", lambda: mb.steady_state(O, gamma=-20.0, rho=1.0, theta=TH, degree=d))
        if y is not None:
            log.check("degree", p, "finite", "", np.all(np.isfinite(y.y)))
    a = mb.steady_state(O, gamma=-20.0, rho=1.0, theta=TH, closure="extrapolate", degree=0)
    b = mb.steady_state(O, gamma=-20.0, rho=1.0, theta=TH, closure="truncate")
    log.check("degree", f"O={O}", "degree0_is_truncate", f"{max_rel(a, b):.1e}", max_rel(a, b) < 1e-12)

# theta_left = 0: the selected locus never segregates
for g in (-20.0, 0.0, 20.0):
    y = mb.steady_state(30, gamma=g, rho=1.0, theta=TH, theta_left=0.0)
    two = max(abs(y[n]) for n in ("DD_0", "Dr_0", "Dr_1", "pi2_0", "Hl_0"))
    log.check("theta_left0", f"g={g:+}", "two_locus_zero", f"{two:.1e}", two == 0)
    e = abs(y["Hr"] / TH - 1)
    log.check("theta_left0", f"g={g:+}", "Hr_neutral", f"{e:.1e}", e < 1e-12)

# neutral symmetry: swapping theta and theta_left swaps the loci
for rho in (0.0, 1.0, 100.0):
    for nu in (0.2, 1.0, 5.0):
        a = mb.steady_state(10, nu=nu, gamma=0.0, rho=rho, theta=2e-3, theta_left=5e-4)
        b = mb.steady_state(10, nu=nu, gamma=0.0, rho=rho, theta=5e-4, theta_left=2e-3)
        p = f"rho={rho} nu={nu}"
        for x, y in (("DD_0", "DD_0"), ("pi2_0", "pi2_0"), ("Hl_0", "Hr"), ("Hr", "Hl_0")):
            e = abs(a[x] / b[y] - 1)
            log.check("swap", p, f"{x}<->{y}", f"{e:.1e}", e < 1e-10)
        # Dz is E[D(1-2p)(1-2q)]: symmetric in the loci too
        e = abs(a["Dr_1"] / b["Dr_1"] - 1)
        log.check("swap", p, "Dz", f"{e:.1e}", e < 1e-10)

# continuity in gamma through zero (closure switches at 0)
ref = mb.steady_state(20, gamma=0.0, rho=1.0, theta=TH)
for g in (-1e-10, 1e-10):
    y = mb.steady_state(20, gamma=g, rho=1.0, theta=TH)
    # Dr_0 is proportional to gamma near 0 (zero at gamma = 0): leave it out
    e = max_rel(y, ref, names=[n for n in NAMES if n != "Dr_0"])
    log.check("gamma0", f"g={g}", f"continuity ({y.basis.closure})", f"{e:.1e}", e < 1e-8)
# Dr_0 / gamma is smooth through 0, whichever closure each side picks
slope = [mb.steady_state(40, gamma=g, rho=1.0, theta=TH)["Dr_0"] / g for g in (-1e-6, 1e-6)]
e = abs(slope[0] / slope[1] - 1)
log.check("gamma0", "Dr_0/gamma at 0-, 0+", "continuous", f"{e:.1e}", e < 1e-5)

# extreme rho against moments.LD (neutral) and the free-recombination limit
for rho in (1e5, 1e6, 1e8):
    y = mb.steady_state(10, gamma=0.0, rho=rho, theta=TH)
    ld = moments.LD.LDstats(moments.LD.Numerics.steady_state([1.0], rho=rho, theta=TH), num_pops=1)
    e = max(abs(y["DD_0"] / ld[0][0] - 1), abs(y["pi2_0"] / ld[0][2] - 1))
    log.check("rho", f"rho={rho:g}", "vs_moments.LD", f"{e:.1e}", e < 1e-6)
    for g in (-100.0, 50.0):
        y = attempt("rho", f"rho={rho:g} g={g:+}", "steady", lambda: mb.steady_state(10 if g < 0 else 85, gamma=g, rho=rho, theta=TH))
        if y is None:
            continue
        # at free recombination pi2 -> p(1-p) q(1-q) = Hl * Hr / 4 (independent loci)
        e = abs(y["pi2_0"] / (y["Hl_0"] * y["Hr"] / 4) - 1)
        log.check("rho", f"rho={rho:g} g={g:+}", "pi2->Hl*Hr", f"{e:.1e}", e < 10 / rho ** 0.5 + 1e-6, "(tolerance 10/sqrt(rho))")
        log.check("rho", f"rho={rho:g} g={g:+}", "DD<=pi2", "", 0 <= y["DD_0"] <= y["pi2_0"])

# extreme sizes
for nu in (1e-3, 1e3):
    for g in (-20.0, 0.0, 0.5):
        O = 20 if g <= 0 else int(1.5 * abs(g) * nu) + 10
        p = f"nu={nu:g} g={g:+} O={O}"
        y = attempt("nu", p, "steady", lambda: mb.steady_state(O, nu=nu, gamma=g, rho=1.0, theta=TH))
        if y is None:
            continue
        e = abs(y["Hl_0"] / exact_Hl(g, nu, TH) - 1)
        log.check("nu", p, "Hl_exact", f"{e:.1e}", e < 1e-6)
        for name, v in hausdorff(y, y.basis.order):
            log.check("nu", p, f"hausdorff:{name}", f"{v:.2e}", False)

# time edge cases
y = mb.steady_state(20, gamma=-20.0, rho=1.0, theta=TH)
z = mb.integrate(y, 0.0, nu=0.1, gamma=-20.0, rho=1.0, theta=TH)
log.check("time", "T=0", "unchanged", "", np.array_equal(z.y, y.y))
z = mb.integrate(y, 1e-12, nu=0.1, gamma=-20.0, rho=1.0, theta=TH)
log.check("time", "T=1e-12", "nearly unchanged", f"{max_rel(z, y):.1e}", max_rel(z, y) < 1e-9)
for method in ("exact", "adaptive"):
    z = attempt("time", f"T=1e3 {method}", "run", lambda: mb.integrate(y, 1e3, nu=4.0, gamma=-20.0, rho=1.0, theta=TH, method=method))
    if z is not None:
        s = mb.steady_state(20, nu=4.0, gamma=-20.0, rho=1.0, theta=TH)
        log.check("time", f"T=1e3 {method}", "reaches steady state", f"{max_rel(z, s):.1e}", max_rel(z, s) < 1e-6)

# input validation
for name, fn in [
    ("nu<=0", lambda: mb.steady_state(5, nu=0.0)),
    ("rho<0", lambda: mb.steady_state(5, rho=-1.0)),
    ("theta<=0", lambda: mb.steady_state(5, theta=0.0)),
    ("theta_left<0", lambda: mb.steady_state(5, theta_left=-1.0)),
    ("order<0", lambda: mb.steady_state(-1)),
    ("order float", lambda: mb.steady_state(2.5)),
    ("bad closure", lambda: mb.steady_state(5, closure="jackknife")),
    ("T<0", lambda: mb.integrate(y, -1.0)),
    ("exact with callable nu", lambda: mb.integrate(y, 1.0, nu=lambda t: 1.0, method="exact")),
    ("nu(t)<=0", lambda: mb.integrate(y, 0.1, nu=lambda t: -1.0)),
    ("gamma nan", lambda: mb.steady_state(5, gamma=float("nan"))),
    ("nu nan", lambda: mb.steady_state(5, nu=float("nan"))),
    ("rho inf", lambda: mb.steady_state(5, rho=float("inf"))),
]:
    try:
        r = fn()
        finite = r is not None and np.all(np.isfinite(r.y))
        log.check("validate", name, "raises", f"returned ({'finite' if finite else 'non-finite'})", False)
    except (ValueError, TypeError, KeyError) as e:
        log.check("validate", name, "raises", type(e).__name__, True)
    except Exception as e:
        log.check("validate", name, "raises", f"unexpected {type(e).__name__}: {e}"[:100], False)

# from_demes against the same history done by hand, both signs of s
b = demes.Builder(time_units="generations")
b.add_deme("A", epochs=[dict(start_size=10000, end_time=2000), dict(start_size=1000, end_time=1000),
                        dict(start_size=2000, end_size=20000, end_time=0)])
g = b.resolve()
for s in (-2e-3, 5e-4):
    Ne = 10000
    gamma = 2 * Ne * s
    O = 20 if s < 0 else int(1.5 * abs(gamma) * 2) + 10
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        y = mb.from_demes(g, O, s=s, r=1e-6, u=1e-8, rtol=1e-8)
    kw = dict(gamma=gamma, rho=4 * Ne * 1e-6, theta=4 * Ne * 1e-8)
    h = mb.steady_state(O, **kw)
    h = mb.integrate(h, 1000 / (2 * Ne), nu=0.1, **kw)
    h = mb.integrate(h, 1000 / (2 * Ne), nu=lambda t: 0.2 * 10 ** (t / (1000 / (2 * Ne))), rtol=1e-8, **kw)
    e = max_rel(y, h)
    log.check("demes", f"s={s}", f"vs manual ({y.basis.closure})", f"{e:.1e}", e < 1e-6)
    log.check("demes", f"s={s}", "no warnings", str([str(x.message)[:60] for x in w]), len(w) == 0)

log.summary()
