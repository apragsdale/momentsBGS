"""
A small sparse polynomial algebra, used to derive moment equations.

A Poly maps exponent tuples to float coefficients. For n populations the
variables are, in this order,

    P_0 .. P_(n-1)    P_i = 1 - 2 p_i   (left, selected locus)
    Q_0 .. Q_(n-1)    Q_i = 1 - 2 q_i   (right, neutral locus)
    D_0 .. D_(n-1)    linkage disequilibrium in population i

Variables(n) gives each variable as a Poly, so polynomials can be written
the way they are on paper, e.g. (1 - v.P[0] * v.P[1]) / 2.

A differential operator is a list of (coefficient Poly, derivative) pairs,
where derivative is a tuple of the variables differentiated: () for none,
(x,) for d/dx and (x, y) for d^2/dx dy. apply() evaluates one on a Poly.
"""

from collections import defaultdict
from math import prod

# coefficients smaller than this (relative to 1) are treated as zero
TOLERANCE = 1e-12


class Poly(dict):
    """A polynomial: {exponent tuple: coefficient}."""

    def __init__(self, nvars, terms=()):
        super().__init__(terms)
        self.nvars = nvars

    @classmethod
    def constant(cls, nvars, c):
        return cls(nvars, {(0,) * nvars: float(c)} if c else {})

    @classmethod
    def variable(cls, nvars, index):
        e = [0] * nvars
        e[index] = 1
        return cls(nvars, {tuple(e): 1.0})

    def _lift(self, other):
        return other if isinstance(other, Poly) else Poly.constant(self.nvars, other)

    def copy(self):
        return Poly(self.nvars, self)

    def iadd(self, other, scale=1.0):
        """self += scale * other, dropping terms that cancel."""
        for e, c in other.items():
            v = self.get(e, 0.0) + scale * c
            if abs(v) > TOLERANCE:
                self[e] = v
            else:
                self.pop(e, None)
        return self

    def __add__(self, other):
        return self.copy().iadd(self._lift(other))

    __radd__ = __add__

    def __sub__(self, other):
        return self.copy().iadd(self._lift(other), -1.0)

    def __rsub__(self, other):
        return self._lift(other).copy().iadd(self, -1.0)

    def __neg__(self):
        return self * -1.0

    def __mul__(self, other):
        if not isinstance(other, Poly):
            return Poly(self.nvars, {e: c * other for e, c in self.items()} if other else {})
        out = defaultdict(float)
        for e1, c1 in self.items():
            for e2, c2 in other.items():
                out[tuple(a + b for a, b in zip(e1, e2))] += c1 * c2
        return Poly(self.nvars, {e: c for e, c in out.items() if abs(c) > TOLERANCE})

    __rmul__ = __mul__

    def __truediv__(self, c):
        return self * (1.0 / c)

    def __pow__(self, k):
        out = Poly.constant(self.nvars, 1.0)
        for _ in range(k):
            out = out * self
        return out

    def derivative(self, index):
        out = Poly(self.nvars)
        for e, c in self.items():
            if e[index]:
                d = list(e)
                d[index] -= 1
                out[tuple(d)] = c * e[index]
        return out

    def substitute(self, values):
        """Set some variables to numbers: values = {index: number}."""
        out = Poly(self.nvars)
        for e, c in self.items():
            factor = prod(values[i] ** e[i] for i in values if e[i])
            d = tuple(0 if i in values else x for i, x in enumerate(e))
            out.iadd({d: c * factor})
        return out

    def relabel(self, mapping, nvars):
        """
        Move every variable i to index mapping[i] of a polynomial in nvars
        variables, all at once. Two variables sent to the same index are
        multiplied (merged); a one-to-one mapping permutes the variables.
        """
        out = Poly(nvars)
        for e, c in self.items():
            d = [0] * nvars
            for i, x in enumerate(e):
                d[mapping[i]] += x
            out.iadd({tuple(d): c})
        return out


class Variables:
    """The variables P_i, Q_i, D_i of an n-population system, as Polys."""

    def __init__(self, n):
        self.n = n
        self.nvars = 3 * n
        self.P = [Poly.variable(self.nvars, self.p(i)) for i in range(n)]
        self.Q = [Poly.variable(self.nvars, self.q(i)) for i in range(n)]
        self.D = [Poly.variable(self.nvars, self.d(i)) for i in range(n)]

    # index of each variable in an exponent tuple
    def p(self, i):
        return i

    def q(self, i):
        return self.n + i

    def d(self, i):
        return 2 * self.n + i

    def one(self):
        return Poly.constant(self.nvars, 1.0)


def apply(operator, f):
    """Evaluate a differential operator [(coefficient, derivative), ...] on f."""
    out = Poly(f.nvars)
    for coefficient, derivative in operator:
        g = f
        for index in derivative:
            g = g.derivative(index)
        if g:
            out.iadd(coefficient * g)
    return out
