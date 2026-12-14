"""
The basis of two-locus moments for a single population.

The left locus (allele frequency p) is under selection and the right locus
(allele frequency q) is neutral. Moments carry powers of P = (1 - 2p), the
"factor" through which selection at the left locus enters every equation:

    DD_k  = E[D^2 P^k]                  k = 0..order
    Dr_k  = E[D (1 - 2q) P^k]           k = 0..order + 2
    Hl_k  = E[2 p (1 - p) P^k]          k = 0..order
    Hr    = E[2 q (1 - q)]
    pi2_k = E[p (1 - p) q (1 - q) P^k]  k = 0..order

As in moments.LD, Hl and Hr are heterozygosities (2p(1 - p), equal to theta
at neutral equilibrium) while pi2 has no factor of 4, so r^2 = DD / pi2.
moments++ uses p(1 - p) for Hl and Hr: its values are half of these.

The constant moment (I = 1) of moments++ is not part of the state vector:
mutation into it is carried as the inhomogeneous term of the ODE instead.

Moment closure: an equation can refer to a factor power above the largest
one kept for its statistic. Basis.expand writes such a moment as a linear
combination of kept moments:

* "extrapolate": polynomial extrapolation in k through the top degree + 1
  kept moments of the same statistic. Under purifying selection the moments
  vary smoothly and slowly in k (about A / (k + |gamma|)), so this is
  accurate even at low order.
* "even-odd": the same extrapolation, but through kept moments of the same
  parity (even or odd) as the target only (k, k - 2, k - 4, ...). Under
  positive selection alleles spend as long near p = 1 (P = -1) as near
  p = 0, which gives the moments a (-1)^k component: even and odd powers
  each vary smoothly in k, but together they alternate, and plain
  extrapolation fails. Even-odd extrapolation needs an order of about
  1.5 x gamma * nu (1.2 x for large gamma; check by raising the order).
* "truncate": use the largest kept power (P^(k+1) ~ P^k), as in moments++.
  It works for either sign of selection, but needs an order of about
  2 x |gamma| * nu.

Choosing: extrapolation is right for gamma <= 0 and even-odd for gamma > 0.
Each fails for the other sign: even-odd leaves an alternating mode that strong
purifying selection makes unstable, and plain extrapolation cannot represent
the real alternating component under positive selection. With closure=None
(the default of steady_state, generator and from_demes) the closure is
chosen from the sign of gamma (choose_closure), and an explicit closure that
does not match the sign raises a ClosureWarning (check_closure). See
notes/positive_selection.md for the measurements.
"""

import warnings
from typing import NamedTuple

import numpy as np

FAMILIES = ("DD", "Dr", "Hl", "Hr", "pi2")
CLOSURES = ("extrapolate", "even-odd", "truncate")


class ClosureWarning(UserWarning):
    """The closure does not suit the sign of selection."""


def _gammas(gamma):
    """Selection coefficients as a list (one value, or one per population)."""
    try:
        return [float(g) for g in gamma]
    except TypeError:
        return [float(gamma)]


def choose_closure(gamma):
    """
    The closure suited to a selection coefficient: "even-odd" if any gamma is
    positive, otherwise "extrapolate". gamma may be one value or one per
    population. With mixed signs no closure suits both; even-odd is chosen,
    because plain extrapolation fails under positive selection at any order,
    while even-odd converges for gamma < 0 once the order is high enough.
    """
    return "even-odd" if any(g > 0 for g in _gammas(gamma)) else "extrapolate"


def check_closure(closure, gamma, stacklevel=2):
    """
    Warn (ClosureWarning) if an extrapolating closure does not suit the sign
    of gamma. Truncation suits either sign and is never warned about, and
    neither is any closure without selection.
    """
    gs = _gammas(gamma)
    if closure == "truncate" or not any(gs):
        return
    if any(g > 0 for g in gs) and any(g < 0 for g in gs):
        warnings.warn(
            f"selection of both signs (gamma = {gamma}): no closure suits both. "
            f"Using closure='{closure}'; check convergence by increasing the order.",
            ClosureWarning,
            stacklevel=stacklevel + 1,
        )
        return
    wanted = choose_closure(gamma)
    if closure != wanted:
        why = (
            "under positive selection the moments alternate in k, which plain "
            "extrapolation cannot follow"
            if wanted == "even-odd"
            else "under purifying selection even-odd extrapolation leaves an "
            "alternating mode that can make the system unstable"
        )
        warnings.warn(
            f"closure='{closure}' with gamma = {gamma}: {why}, so the result may "
            f"be inaccurate or unstable. Use closure='{wanted}', or closure=None "
            "to choose from the sign of gamma.",
            ClosureWarning,
            stacklevel=stacklevel + 1,
        )


def resolve_closure(closure, gamma, stacklevel=2):
    """closure, or the one chosen from gamma if None; warns on a mismatch."""
    if closure is None:
        return choose_closure(gamma)
    check_closure(closure, gamma, stacklevel + 1)
    return closure


def closure_nodes(kmax, k, closure, degree):
    """
    The kept powers (0..kmax) through which moment k > kmax is extrapolated:
    the top degree + 1 of them, or with "even-odd" the top degree + 1 of the
    same parity as k. Truncation is degree 0 (just kmax). At very low order
    there may be fewer kept powers than degree + 1; then all are used. If
    none has the parity of k (kmax = 0), fall back to kmax.
    """
    if closure == "even-odd":
        top = kmax if (kmax - k) % 2 == 0 else kmax - 1
        nodes = list(range(top, -1, -2))[: degree + 1]
        if nodes:
            return nodes
    return [kmax - j for j in range(min(degree, kmax) + 1)]


class Moment(NamedTuple):
    """Key of a single-population moment: family and factor power k."""

    family: str
    k: int = 0


class Basis:
    """
    The moments kept for a factor order, in the order of the state vector,
    together with the closure for moments above that order.

    The interface matches multibasis.MultiBasis: iterate for the keys
    (Moment(family, k)), look up positions with index(key or name), and
    write any moment over kept ones with expand(key).

    :param order: Largest power of P = (1 - 2p) kept for DD, Hl and pi2.
    :param closure: "extrapolate", "even-odd" or "truncate" (see the module
        docstring). A Basis needs an explicit closure; the solvers choose
        one from gamma when given an order instead of a Basis.
    :param degree: Degree of the extrapolating polynomial. Ignored with
        truncation.
    """

    def __init__(self, order, closure="extrapolate", degree=4):
        if int(order) != order or order < 0:
            raise ValueError("order must be a non-negative integer")
        if closure not in CLOSURES:
            raise ValueError(f"closure must be one of {CLOSURES}")
        if int(degree) != degree or degree < 0:
            raise ValueError("degree must be a non-negative integer")
        self.order = int(order)
        self.closure = closure
        self.degree = 0 if closure == "truncate" else int(degree)
        # Largest factor power kept for each family. Dr keeps two more
        # than the others: the pi2 equations refer to Dr_(k+1) under drift and
        # Dr_(k+2) under selection, and keeping them avoids a closure there.
        self.max_k = {
            "DD": self.order,
            "Dr": self.order + 2,
            "Hl": self.order,
            "Hr": 0,
            "pi2": self.order,
        }
        self.keys = [
            Moment(family, k) for family in FAMILIES for k in range(self.max_k[family] + 1)
        ]
        self._index = {key: i for i, key in enumerate(self.keys)}
        self._index.update({self.name(key): i for i, key in enumerate(self.keys)})

    @property
    def key(self):
        """Hashable identity: Basis(*key) rebuilds it. Used to cache operators."""
        return (self.order, self.closure, self.degree)

    def __len__(self):
        return len(self.keys)

    def __iter__(self):
        return iter(self.keys)

    def name(self, key):
        family, k = Moment(*key)
        return family if family == "Hr" else f"{family}_{k}"

    @property
    def names(self):
        return [self.name(key) for key in self.keys]

    def index(self, key):
        """Position of a kept moment, given its key or its name ("Hl_3")."""
        if not isinstance(key, str):
            key = Moment(*key)
        if key not in self._index:
            raise KeyError(f"{key} is not kept at order {self.order}")
        return self._index[key]

    def blocks(self):
        """Index arrays of each family (see numerics._scaled_error)."""
        return [
            np.array([i for i, key in enumerate(self.keys) if key.family == family])
            for family in FAMILIES
        ]

    def expand(self, key):
        """
        Express moment `key` = (family, k) as [(index, weight), ...] over
        kept moments.

        A kept moment is itself with weight 1. A moment above the largest kept
        power kmax is extrapolated in k through the polynomial that passes
        through the top kept moments (family, kmax), (family, kmax - 1), ...,
        (family, kmax - degree). With truncation, degree is 0: the moment is
        replaced by (stat, kmax).

        This is the only place the closure enters. The operators call it for
        every term they add.
        """
        family, k = Moment(*key)
        if k < 0:
            raise ValueError(f"negative factor power for {family}")
        kmax = self.max_k[family]
        if k <= kmax:
            return [(self._index[Moment(family, k)], 1.0)]
        nodes = closure_nodes(kmax, k, self.closure, self.degree)
        return [
            (self._index[Moment(family, x)], _lagrange_weight(nodes, x, k))
            for x in nodes
        ]

    def __repr__(self):
        c = self.closure + (f", degree={self.degree}" if self.closure != "truncate" else "")
        return f"Basis(order={self.order}, size={len(self)}, closure={c})"


def _lagrange_weight(nodes, node, at):
    """
    Weight of the value at `node` when evaluating, at `at`, the polynomial
    that interpolates values at `nodes`. This is the Lagrange basis
    polynomial for `node`.
    """
    w = 1.0
    for x in nodes:
        if x != node:
            w *= (at - x) / (node - x)
    return w
