"""
Moment basis for one or two populations, with a two-dimensional closure.

Every moment is E[f] for a polynomial f in P_i = 1 - 2p_i, Q_i = 1 - 2q_i
and D_i (see polynomial.py). A moment is named by a key (family, core, m):
f is the family's core polynomial times the factor P_0^m_0 ... P_(n-1)^m_(n-1)
of the selected locus. Selection raises the factor degree |m| by one, which
is what makes the hierarchy infinite; the closure handles the top.

Families (i, j, k, l index populations), following moments.LD and moments++:

    DD    D_i D_j P^m                              |m| <= order
    Dr    D_i (1 - 2q_k) P^m                       |m| <= order + 2
    pi2   H_p^ij x H_q^kl x P^m / 4
    Hl    left-locus heterozygosity H_p^ij x P^m (see below)
    Hr    H_q^kl = q_k (1 - q_l) + q_l (1 - q_k), no factor

As in moments.LD, heterozygosities are 2p(1 - p) (theta at neutral
equilibrium) and pi2 = E[p(1 - p) q(1 - q)] has no factor of 4, hence the
1/4 in pi2.

At factor degree zero these are moments.LD's statistics (without its
merging of left and right, which holds only without selection). With one
population they are exactly the moments of basis.Basis, in the same order
and with the same names.

Infinite sites
--------------
New mutations keep arriving at sites that are monomorphic everywhere, so
only expectations of polynomials that vanish at such sites are finite. For
the left locus with two populations that means vanishing at P = (1, 1) and
P = (-1, -1). The moments.LD heterozygosities do, with

    H_00 = 2 p_0 (1 - p_0) = (1 - P_0^2)/2
    H_01 = p_0 (1 - p_1) + p_1 (1 - p_0) = (1 - P_0 P_1)/2
    H_11 = 2 p_1 (1 - p_1) = (1 - P_1^2)/2

but they cannot all carry every factor: P_1 H_00 - (P_0 + P_1) H_01 + P_0 H_11
= 0, so such moments would be linearly dependent. The basis keeps

    Hl_0_1[a,b] = E[H_01 P_0^a P_1^b]      all a + b <= order
    Hl_0_0[a]   = E[H_00 P_0^a]            a <= order (2 x moments++ Hl_a in pop 0)
    Hl_1_1[b]   = E[H_11 P_1^b]            b <= order (2 x moments++ Hl_b in pop 1)
    dl          = E[p_1 - p_0] = E[(P_0 - P_1)/2]

These span every polynomial of degree <= order + 2 that vanishes at
monomorphic sites, and are independent: each monomial of degree >= 2 is the
leading term of exactly one of them (mixed monomials of H_01, pure powers of
H_00 or H_11), and dl supplies the one direction of degree 1. Moments such
as E[H_00 P_1] are combinations of these (_decompose_left).

The right locus is neutral and the system is unchanged by relabeling its
alleles (q -> 1 - q, D -> -D) except for mutation, which brings no inflow
into odd polynomials. So only polynomials even under that symmetry are
needed: D_i D_j, D_i Q_k, and q_k(1 - q_l) + q_l(1 - q_k).

Closure
-------
A term outside the kept range is replaced by a combination of kept moments
of the same family and core (expand):

* "extrapolate": two-dimensional families are fit by a polynomial of total
  degree `degree` in (a, b) through a triangle of kept moments next to the
  boundary |m| = max, the 2-D analogue of the 1-D stencil in basis.py.
  One-dimensional families (and everything when n = 1) use the 1-D stencil.
* "even-odd": the same, within the moments whose exponents have the same
  parity (even or odd) as the target's. Under positive selection mass near P_0 = -1 and/or P_1 = -1
  gives components alternating as (-1)^a, (-1)^b and (-1)^(a+b), so the 2-D
  families are split into the four sublattices (a mod 2, b mod 2), and the
  stencil is applied on each in units of 2. See basis.py for when to use it.
* "truncate": the nearest kept moment(s): reduce the exponents as evenly
  as possible to the boundary and average the candidates.
"""

import functools
from typing import NamedTuple

import numpy as np

from .basis import CLOSURES, FAMILIES, _lagrange_weight, closure_nodes
from .polynomial import Poly, Variables


class Key(NamedTuple):
    """Key of a moment: family, core (populations) and factor exponents m."""

    family: str
    core: object
    m: tuple


class MultiBasis:
    """
    The moments kept for a factor order, with the same interface as
    basis.Basis: iterate for the keys (Key(family, core, m)), look up
    positions with index(key or name), and write any moment over kept ones
    with expand(key).

    :param order: Largest factor degree |m| kept for DD and the Hl family
        (Dr keeps order + 2, as in basis.Basis).
    :param npops: Number of populations (1 or 2).
    :param closure: "extrapolate", "even-odd" or "truncate" (see basis.py).
    :param degree: Degree of the extrapolating polynomial.
    """

    def __init__(self, order, npops=2, closure="extrapolate", degree=4):
        if npops not in (1, 2):
            raise NotImplementedError("one or two populations")
        if int(order) != order or order < 0:
            raise ValueError("order must be a non-negative integer")
        if closure not in CLOSURES:
            raise ValueError(f"closure must be one of {CLOSURES}")
        self.npops = n = npops
        self.order = int(order)
        self.closure = closure
        self.degree = 0 if closure == "truncate" else int(degree)
        self.vars = Variables(n)

        pops = range(n)
        self.left_cores = ["00"] if n == 1 else ["00", "01", "11", "d"]
        self.right_cores = [(k, l) for k in pops for l in pops if k <= l]
        self.cores = {
            "DD": [(i, j) for i in pops for j in pops if i <= j],
            "Dr": [(i, k) for i in pops for k in pops],
            "Hl": self.left_cores,
            "Hr": self.right_cores,
            "pi2": [(lc, rc) for rc in self.right_cores for lc in self.left_cores],
        }
        self.keys = [
            Key(family, core, m)
            for family in FAMILIES
            for core in self.cores[family]
            for m in self._kept_factors(family, core)
        ]
        self._index = {key: i for i, key in enumerate(self.keys)}
        self._index.update({self.name(key): i for i, key in enumerate(self.keys)})

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    @property
    def key(self):
        """Hashable identity: MultiBasis(*key) rebuilds it. Used to cache operators."""
        return (self.order, self.npops, self.closure, self.degree)

    def __len__(self):
        return len(self.keys)

    def __iter__(self):
        return iter(self.keys)

    def _shape(self, family, core):
        """
        (kind, kmax) of the factors kept for a family and core: kind "full"
        keeps every m with |m| <= kmax; kind ("line", axis) keeps m = 0..kmax
        along one axis; kind "none" is m = 0 only.
        """
        O = self.order
        if family == "Hr":
            return "none", 0
        if family == "DD":
            return "full", O
        if family == "Dr":
            return "full", O + 2
        left = core if family == "Hl" else core[0]
        if left == "01" or self.npops == 1:
            return "full", O
        if left == "d":
            return "none", 0
        # H_00 carries powers of P_0 only, H_11 powers of P_1 only
        return ("line", int(left[0])), O

    def _kept_factors(self, family, core):
        kind, kmax = self._shape(family, core)
        n = self.npops
        if kind == "none":
            return [(0,) * n]
        if kind == "full":
            if n == 1:
                return [(k,) for k in range(kmax + 1)]
            return [(a, d - a) for d in range(kmax + 1) for a in range(d, -1, -1)]
        axis = kind[1]
        return [tuple(k if x == axis else 0 for x in range(n)) for k in range(kmax + 1)]

    def name(self, key):
        family, core, m = key
        if self.npops == 1:
            return family if family == "Hr" else f"{family}_{m[0]}"
        factor = "[" + ",".join(map(str, m)) + "]"
        if family in ("DD", "Dr"):
            return f"{family}_{core[0]}_{core[1]}{factor}"
        if family == "Hr":
            return f"Hr_{core[0]}_{core[1]}"
        left, right = (core, None) if family == "Hl" else core
        right = "" if right is None else f"_{right[0]}_{right[1]}"
        if left == "d":
            return "dl" if family == "Hl" else f"pi2d{right}"
        pops = f"_{left[0]}_{left[1]}"
        if left == "01":
            return f"{family}{pops}{right}{factor}"
        return f"{family}{pops}{right}[{m[int(left[0])]}]"

    @property
    def names(self):
        return [self.name(k) for k in self.keys]

    def index(self, key):
        """Position of a kept moment, given its key or its name ("DD_0_1[2,0]")."""
        if not isinstance(key, str):
            key = Key(*key)
        if key not in self._index:
            raise KeyError(f"{key} is not kept at order {self.order}")
        return self._index[key]

    def blocks(self):
        """
        Index arrays of each family, the groups that share an absolute
        tolerance in adaptive integration (see numerics._scaled_error).
        Grouping by family rather than core matters for moments that start
        at zero, such as dl = E[p_1 - p_0] after a split.
        """
        groups = {}
        for i, key in enumerate(self.keys):
            groups.setdefault(key.family, []).append(i)
        return [np.array(g) for g in groups.values()]

    def __repr__(self):
        return (
            f"MultiBasis(order={self.order}, npops={self.npops}, size={len(self)}, "
            f"closure={self.closure})"
        )

    # ------------------------------------------------------------------
    # Polynomials
    # ------------------------------------------------------------------

    def left_core(self, core):
        P = self.vars.P
        if core == "d":
            return (P[0] - P[1]) / 2
        i, j = int(core[0]), int(core[1])
        return (1 - P[i] * P[j]) / 2

    def right_core(self, core):
        k, l = core
        return (1 - self.vars.Q[k] * self.vars.Q[l]) / 2

    def polynomial(self, key):
        """The polynomial whose expectation is the moment `key`."""
        family, core, m = Key(*key)
        v = self.vars
        factor = v.one()
        for i, e in enumerate(m):
            factor = factor * v.P[i] ** e
        if family == "DD":
            return v.D[core[0]] * v.D[core[1]] * factor
        if family == "Dr":
            return v.D[core[0]] * v.Q[core[1]] * factor
        if family == "Hl":
            return self.left_core(core) * factor
        if family == "Hr":
            return self.right_core(core)
        return self.left_core(core[0]) * self.right_core(core[1]) * factor / 4

    # ------------------------------------------------------------------
    # Decomposition: polynomial -> combination of moments (any order)
    # ------------------------------------------------------------------

    def decompose(self, f: Poly, tolerance=1e-9):
        """
        Write E[f] as {key: coefficient} over moments of any factor degree.
        Raises ValueError if f is outside the span of the families (for
        example odd in the right locus, or not vanishing at monomorphic
        sites).
        """
        n = self.npops
        out = {}

        def put(key, c):
            if abs(c) > tolerance:
                out[key] = out.get(key, 0.0) + c

        # split f by its (Q, D) part; the rest is a polynomial in P
        by_right = {}
        for e, c in f.items():
            by_right.setdefault(e[n:], {})[e[:n]] = c
        left_only = {}  # the P polynomial with no Q or D
        quadratic = {}  # Q_k Q_l -> P polynomial
        for right, ps in by_right.items():
            qe, de = right[:n], right[n:]
            dsum, qsum = sum(de), sum(qe)
            if dsum == 2 and qsum == 0:
                i, j = [x for x in range(n) for _ in range(de[x])]
                for m, c in ps.items():
                    put(Key("DD", (i, j), m), c)
            elif dsum == 1 and qsum == 1:
                core = (de.index(1), qe.index(1))
                for m, c in ps.items():
                    put(Key("Dr", core, m), c)
            elif dsum == 0 and qsum == 2:
                k, l = [x for x in range(n) for _ in range(qe[x])]
                quadratic[(k, l)] = ps
            elif dsum == 0 and qsum == 0:
                left_only = dict(ps)
            elif any(abs(c) > tolerance for c in ps.values()):
                raise ValueError(f"term with Q exponents {qe}, D exponents {de} is outside the basis")

        # With the right core H = (1 - Q_k Q_l)/2,
        #     c Q_k Q_l P^m = -2c H P^m + c P^m:
        # a term in H with weight -2c, and c P^m for the left-only part.
        for rc, ps in quadratic.items():
            weight = {}
            for m, c in ps.items():
                weight[m] = -2.0 * c
                left_only[m] = left_only.get(m, 0.0) + c
            # The weight's value at P = 1 multiplies H alone: an Hr moment.
            # The rest of the weight vanishes at monomorphic left sites, so
            # it is a combination of left cores: with H, pi2 moments
            # (pi2 = left core x right core / 4).
            c0 = sum(weight.values())  # P^m = 1 at P = 1
            put(Key("Hr", rc, (0,) * n), c0)
            weight[(0,) * n] = weight.get((0,) * n, 0.0) - c0
            for lc, m, c in self._decompose_left(weight, tolerance):
                put(Key("pi2", (lc, rc), m), 4 * c)
        for lc, m, c in self._decompose_left(left_only, tolerance):
            put(Key("Hl", lc, m), c)
        return out

    def _decompose_left(self, ps, tolerance):
        """
        Decompose a polynomial in P (as {m: c}) onto the left-locus moments.
        Reduce from the highest degree down. Every monomial of degree d >= 2
        is the leading term of one basis polynomial, whose other term has
        degree d - 2:

            P_0^a P_1^b (a, b >= 1)  from H_01 P_0^(a-1) P_1^(b-1)
            P_i^d                    from H_ii P_i^(d-2)

        since (1 - P_i P_j)/2 * P^m = (P^m - P_i P_j P^m)/2. What remains
        has degree <= 1 and must be a multiple of dl = (P_0 - P_1)/2.
        """
        n = self.npops
        g = {m: c for m, c in ps.items() if abs(c) > tolerance}
        out = []

        def lower(m, c):
            v = g.get(m, 0.0) + c
            if abs(v) > tolerance:
                g[m] = v
            else:
                g.pop(m, None)

        top = max((sum(m) for m in g), default=-1)
        for d in range(top, 1, -1):
            for m in [m for m in list(g) if sum(m) == d]:
                c = g.pop(m)
                nonzero = [i for i in range(n) if m[i]]
                if len(nonzero) == 1:  # a pure power of P_i
                    i = nonzero[0]
                    core = "00" if i == 0 else "11"
                    reduced = tuple(x - 2 if k == i else x for k, x in enumerate(m))
                else:  # mixed: n = 2, a and b >= 1
                    core = "01"
                    reduced = (m[0] - 1, m[1] - 1)
                # the basis polynomial is (P^reduced - P^m)/2
                out.append((core, reduced, -2 * c))
                lower(reduced, c)
        if n == 2:
            c = g.pop((1, 0), 0.0)
            if c:
                out.append(("d", (0, 0), 2 * c))
                lower((0, 1), c)
        if any(abs(c) > tolerance for c in g.values()):
            raise ValueError(
                "left-locus polynomial does not vanish at monomorphic sites: "
                f"remainder {g}"
            )
        return out

    # ------------------------------------------------------------------
    # Closure: moment of any order -> combination of kept moments
    # ------------------------------------------------------------------

    def expand(self, key):
        """[(index, weight), ...] over kept moments for a moment `key`."""
        key = Key(*key)
        i = self._index.get(key)
        if i is not None:
            return [(i, 1.0)]
        kind, kmax = self._shape(key.family, key.core)
        if kind == "none":
            raise KeyError(f"{key} is not a moment")  # only m = 0 exists
        if kind == "full" and self.npops == 2:
            points = _stencil_2d(key.m, kmax, self.degree, self.closure == "even-odd")
        else:
            axis = 0 if kind == "full" else kind[1]
            k = key.m[axis]
            if k < 0 or any(x for j, x in enumerate(key.m) if j != axis):
                raise KeyError(f"{key} is not a moment")
            nodes = closure_nodes(kmax, k, self.closure, self.degree)
            points = [
                (tuple(x if j == axis else 0 for j in range(self.npops)), _lagrange_weight(nodes, x, k))
                for x in nodes
            ]
        return [
            (self._index[Key(key.family, key.core, m)], w) for m, w in points if w != 0
        ]

    def functional(self, f: Poly):
        """Vector w with E[f] = w @ y, using the closure where needed."""
        w = np.zeros(len(self))
        for key, c in self.decompose(f).items():
            for i, x in self.expand(key):
                w[i] += c * x
        return w


@functools.lru_cache(maxsize=None)
def _stencil_2d(target, kmax, degree, even_odd=False):
    """
    Points of the kept triangle {a, b >= 0, a + b <= kmax} and weights that
    reproduce, at `target`, every polynomial of total degree `degree`.

    Extrapolation uses the triangular lattice {(x0 + i, y0 + j): i + j <= d},
    whose top edge lies on the boundary a + b = kmax, placed so that the
    target projects onto the middle of that edge. Polynomials of total degree
    d are determined by their values on such a lattice.

    With degree 0 (truncation) the target is reduced as evenly as possible
    onto the boundary, averaging when two points are equally close.

    With even_odd, only points with the parities (ra, rb) of the target are
    used. Writing a = 2i + ra, b = 2j + rb, those points form the triangle
    i + j <= (kmax - ra - rb) // 2, and the target lies beyond it, so the
    stencil there is the ordinary one in (i, j).
    """
    a, b = target
    if a < 0 or b < 0:
        raise KeyError(f"negative factor exponent {target}")
    if even_odd:
        ra, rb = a % 2, b % 2
        half = (kmax - ra - rb) // 2
        if half >= 0:  # otherwise no kept point has these parities
            sub = _stencil_2d(((a - ra) // 2, (b - rb) // 2), half, degree)
            return tuple(((2 * i + ra, 2 * j + rb), w) for (i, j), w in sub)
    e = a + b - kmax  # distance beyond the boundary
    if degree == 0:
        lo, hi = max(0, e - b), min(e, a)  # amount taken from a
        best = min(abs(2 * i - e) for i in range(lo, hi + 1))
        cands = [i for i in range(lo, hi + 1) if abs(2 * i - e) == best]
        return tuple(((a - i, b - (e - i)), 1.0 / len(cands)) for i in cands)
    d = min(degree, kmax)
    # The ideal corner x0 = a - (e + d)/2 can fall halfway between lattice
    # points. Then average the two neighboring stencils: each reproduces
    # degree-d polynomials, so the average does too, and it treats the two
    # populations symmetrically (swapping a and b swaps the two stencils).
    center = a - (e + d) / 2
    corners = {min(max(x, 0), kmax - d) for x in (int(np.floor(center)), int(np.ceil(center)))}
    total = {}
    for x0 in corners:
        for p, w in _lattice_weights(target, x0, kmax - d - x0, d):
            total[p] = total.get(p, 0.0) + w / len(corners)
    return tuple(total.items())


def _lattice_weights(target, x0, y0, d):
    """Lagrange weights on the lattice {(x0 + i, y0 + j): i + j <= d}."""
    a, b = target
    pts = [(x0 + i, y0 + j) for i in range(d + 1) for j in range(d + 1 - i)]
    powers = [(i, j) for i in range(d + 1) for j in range(d + 1 - i)]
    # local coordinates keep the Vandermonde matrix well conditioned
    V = np.array([[(x - x0) ** i * (y - y0) ** j for i, j in powers] for x, y in pts], dtype=float)
    target_row = np.array([(a - x0) ** i * (b - y0) ** j for i, j in powers], dtype=float)
    weights = np.linalg.solve(V.T, target_row)
    return [(p, float(w)) for p, w in zip(pts, weights)]
