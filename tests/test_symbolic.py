"""
Check every operator row against the Ito generator of the two-locus
Wright-Fisher diffusion. The generator is computed symbolically in
haplotype-frequency space, with no reference to the moment equations.
"""

from fractions import Fraction

import pytest

sp = pytest.importorskip("sympy")

from momentsBGS import Basis, operators

x1, x2, x3 = sp.symbols("x1 x2 x3")
x4 = 1 - x1 - x2 - x3
X = (x1, x2, x3)
p, q = x1 + x2, x1 + x3
D = x1 * x4 - x2 * x3
P, Q = 1 - 2 * p, 1 - 2 * q

POLY = {
    "DD": lambda k: D**2 * P**k,
    "Dr": lambda k: D * Q * P**k,
    "Hl": lambda k: 2 * p * (1 - p) * P**k,
    "Hr": lambda k: 2 * q * (1 - q),
    "pi2": lambda k: p * (1 - p) * q * (1 - q) * P**k,
}


def gen_drift(f):
    # multinomial sampling covariance x_i (delta_ij - x_j), per 1/(2N)
    return sp.Rational(1, 2) * sum(
        X[i] * (int(i == j) - X[j]) * sp.diff(f, X[i], X[j])
        for i in range(3)
        for j in range(3)
    )


def gen_selection(f):
    # haplotypes carrying the left-locus allele (x1, x2) have fitness 1 + s
    v = (x1 * (1 - p), x2 * (1 - p), -x3 * p)
    return sum(v[i] * sp.diff(f, X[i]) for i in range(3))


def gen_recombination(f):
    v = (-D, D, D)
    return sum(v[i] * sp.diff(f, X[i]) for i in range(3))


ORDER = 8
KMAX = 5  # rows checked are far enough below ORDER that no closure applies
BASIS = Basis(ORDER)


@pytest.mark.parametrize(
    "op,gen",
    [
        (operators.drift, gen_drift),
        (operators.selection, gen_selection),
        (operators.recombination, gen_recombination),
    ],
    ids=["drift", "selection", "recombination"],
)
def test_rows_match_generator(op, gen):
    A = op(BASIS).tocsr()
    for row, m in enumerate(BASIS):
        if m.k > KMAX:
            continue
        start, end = A.indptr[row], A.indptr[row + 1]
        # the row as a polynomial: sum of coefficient * moment polynomial.
        # Coefficients are small rationals, so convert them exactly.
        rhs = 0
        for col, value in zip(A.indices[start:end], A.data[start:end]):
            coefficient = sp.Rational(Fraction(float(value)).limit_denominator(64))
            other = BASIS.keys[col]
            rhs += coefficient * POLY[other.family](other.k)
        lhs = gen(POLY[m.family](m.k))
        assert sp.expand(lhs - rhs) == 0, f"{BASIS.name(m)} row disagrees with generator"
