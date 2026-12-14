"""Shared helpers for the stress tests."""
import math
import warnings

import numpy as np
from scipy.integrate import quad
from scipy.sparse.linalg import eigs

import momentsBGS as mb
from momentsBGS import numerics

warnings.simplefilter("ignore", mb.ClosureWarning)

NAMES = ["DD_0", "Dr_0", "Dr_1", "pi2_0", "Hl_0", "Hr"]


class Log:
    def __init__(self):
        self.rows = []

    def check(self, section, params, name, value, ok, note=""):
        self.rows.append((section, params, name, value, bool(ok), note))
        if not ok:
            print(f"  FAIL [{section}] {params} {name}: {value} {note}", flush=True)

    def summary(self):
        n = len(self.rows)
        bad = [r for r in self.rows if not r[4]]
        print(f"\n{n} checks, {len(bad)} failures")
        return bad


def user_order(gamma, nu=1.0):
    """The order a user following the README would pick."""
    ge = abs(gamma) * nu
    return 20 if gamma <= 0 else int(math.ceil(1.5 * ge)) + 10


def ref_order(gamma, nu=1.0):
    return min(2500, int(math.ceil(3 * abs(gamma) * nu)) + 60)


def max_rel(a, b, names=NAMES, floor=1e-3):
    """
    Max relative difference. A statistic that passes near zero (Dz changes
    sign with gamma and rho) is measured against floor x the largest
    magnitude among the names of its family instead of its own value.
    """
    fam = {}
    for n in names:
        f = n.split("_")[0]
        fam[f] = max(fam.get(f, 0.0), abs(b[n]))
    out = 0.0
    for n in names:
        x, y = a[n], b[n]
        scale = max(abs(y), floor * fam[n.split("_")[0]])
        if scale == 0:
            out = max(out, abs(x))
        else:
            out = max(out, abs(x - y) / scale)
    return out


def max_real_eig(A):
    n = A.shape[0]
    if n <= 1200:
        return np.linalg.eigvals(A.toarray()).real.max()
    try:
        # eigenvalues nearest a point to the right of the expected spectrum
        ev = eigs(A.tocsc(), k=6, sigma=1.0, which="LM", return_eigenvectors=False, maxiter=5000)
        return ev.real.max()
    except Exception:
        return float("nan")


def exact_Hl(gamma, nu=1.0, theta=1.0, k=0):
    """E[2p(1-p) P^k] for the infinite-sites density, size nu (gamma_eff = gamma nu)."""
    g = gamma * nu
    if g == 0:
        f = lambda x: 1 - x
    elif g > 0:
        f = lambda x: -np.expm1(-2 * g * (1 - x)) / -np.expm1(-2 * g)
    else:
        a = 2 * abs(g)
        # (e^{a(1-x)} - 1)/(e^a - 1), stable
        f = lambda x: (np.exp(-a * x) - np.exp(-a)) / (1 - np.exp(-a))
    # resolve the boundary layer of width ~1/(2|g|) near x = 0
    pts = sorted({min(0.5, c / (1 + 2 * abs(g))) for c in (1, 10, 100)})
    val = quad(lambda x: (1 - 2 * x) ** k * f(x), 0, 1, limit=500, points=pts, epsabs=0, epsrel=1e-12)[0]
    # density theta*nu/x times the selection factor, so E[p(1-p)P^k] = theta*nu*val
    # (heterozygosity 2p(1-p), as in moments.LD and momentsBGS: twice that)
    return 2 * theta * nu * val


def hausdorff(stats, order, margin=6):
    """
    Exact constraints, all from |P| <= 1 and nonnegative cores:
    DD_0 <= pi2_0 (D^2 <= p(1-p)q(1-q)); for even k, DD_k, Hl_k, pi2_k >= 0
    and nonincreasing in k. Returns list of (name, violation size).
    """
    bad = []
    if stats["DD_0"] > stats["pi2_0"] * (1 + 1e-9):
        bad.append(("DD>pi2", stats["DD_0"] / stats["pi2_0"]))
    # the top few powers carry the closure's own error, so stop short of them
    for s in ("DD", "Hl", "pi2"):
        m = [stats[(s, k)] for k in range(0, max(0, order - margin) + 1, 2)]
        scale = abs(m[0]) if m[0] != 0 else 1.0
        tol = 1e-9 * scale
        if min(m) < -tol:
            bad.append((f"{s}_even<0", min(m) / scale))
        d = np.diff(m)
        if len(d) and d.max() > tol:
            k = 2 * int(np.argmax(d > tol))  # first even k with m_(k+2) > m_k
            bad.append((f"{s}_even increasing from k={k}", d.max() / scale))
    return bad
