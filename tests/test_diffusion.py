"""
Check the (P, Q, D) operators in diffusion.py against the Wright-Fisher
diffusion written directly in haplotype frequencies, for two populations
with migration. sympy does the change of variables.
"""

import itertools

import pytest

sp = pytest.importorskip("sympy")

from momentsBGS import diffusion
from momentsBGS.polynomial import Poly, Variables, apply

N = 2
X = [sp.symbols(f"x{i}_1:4") for i in range(N)]  # x_AB, x_Ab, x_aB per pop


def haplotypes(i):
    x1, x2, x3 = X[i]
    return x1, x2, x3, 1 - x1 - x2 - x3


def coordinates(i):
    x1, x2, x3, x4 = haplotypes(i)
    p, q = x1 + x2, x1 + x3
    return 1 - 2 * p, 1 - 2 * q, x1 * x4 - x2 * x3


V = Variables(N)
SYMBOLS = [None] * V.nvars
for i in range(N):
    SYMBOLS[V.p(i)], SYMBOLS[V.q(i)], SYMBOLS[V.d(i)] = coordinates(i)


def to_sympy(f: Poly):
    return sum(
        c * sp.Mul(*[s**k for s, k in zip(SYMBOLS, e)]) for e, c in f.items()
    )


def hap_drift(f, i):
    x = X[i]
    full = haplotypes(i)
    return sp.Rational(1, 2) * sum(
        full[a] * (int(a == b) - full[b]) * sp.diff(f, x[a], x[b])
        for a in range(3)
        for b in range(3)
    )


def hap_selection(f, i):
    x1, x2, x3 = X[i]
    p = x1 + x2
    v = (x1 * (1 - p), x2 * (1 - p), -x3 * p)
    return sum(v[a] * sp.diff(f, X[i][a]) for a in range(3))


def hap_recombination(f, i):
    D = coordinates(i)[2]
    v = (-D, D, D)
    return sum(v[a] * sp.diff(f, X[i][a]) for a in range(3))


def hap_migration(f, i, j):
    return sum((X[j][a] - X[i][a]) * sp.diff(f, X[i][a]) for a in range(3))


def monomials():
    """A spread of test polynomials: low-degree monomials in all variables."""
    one = V.one()
    out = []
    for e in itertools.product(range(3), repeat=V.nvars):
        # keep it small: total degree at most 3, D degree at most 2
        if sum(e) <= 3 and sum(e[2 * N :]) <= 2:
            out.append(Poly(V.nvars, {e: 1.0}))
    out.append((1 - V.P[0] * V.P[1]) * (1 - V.Q[0] ** 2) * V.P[1] ** 2 + one)
    return out


CASES = [
    ("drift0", lambda: diffusion.drift(V, 0), lambda f: hap_drift(f, 0)),
    ("drift1", lambda: diffusion.drift(V, 1), lambda f: hap_drift(f, 1)),
    ("selection0", lambda: diffusion.selection(V, 0), lambda f: hap_selection(f, 0)),
    ("recombination1", lambda: diffusion.recombination(V, 1), lambda f: hap_recombination(f, 1)),
    ("migration01", lambda: diffusion.migration(V, 0, 1), lambda f: hap_migration(f, 0, 1)),
    ("migration10", lambda: diffusion.migration(V, 1, 0), lambda f: hap_migration(f, 1, 0)),
]


@pytest.mark.parametrize("name,op,gen", CASES, ids=[c[0] for c in CASES])
def test_operator_matches_haplotype_diffusion(name, op, gen):
    operator = op()
    for f in monomials():
        ours = to_sympy(apply(operator, f))
        reference = gen(to_sympy(f))
        assert sp.expand(ours - reference) == 0, f"{name} disagrees on {dict(f)}"
