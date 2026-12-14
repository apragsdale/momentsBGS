"""
The even-odd closure and the choice of closure from the sign of selection.
"""

import warnings

import numpy as np
import pytest

import momentsBGS as mb
from momentsBGS import multipop
from momentsBGS.basis import ClosureWarning, closure_nodes
from momentsBGS.multibasis import _stencil_2d

KW = dict(rho=1.0, theta=0.01)


def _max_rel(a, b, names=("DD_0", "Dr_0", "pi2_0", "Hl_0", "Hr")):
    return max(abs(a[n] / b[n] - 1) for n in names)


# ---------------------------------------------------------------------------
# Stencils
# ---------------------------------------------------------------------------


def test_even_odd_nodes():
    # same parity as the target, from the top down
    assert closure_nodes(10, 11, "even-odd", 2) == [9, 7, 5]
    assert closure_nodes(10, 12, "even-odd", 2) == [10, 8, 6]
    assert closure_nodes(10, 11, "extrapolate", 2) == [10, 9, 8]
    # too few kept powers: use what there is, and fall back to kmax if none
    assert closure_nodes(3, 4, "even-odd", 4) == [2, 0]
    assert closure_nodes(0, 1, "even-odd", 4) == [0]


def test_even_odd_reproduces_alternating_sequences():
    """m_k = f0(k) + (-1)^k f1(k), with f0, f1 of degree <= 4, is exact."""
    b = mb.Basis(20, closure="even-odd", degree=4)
    f0 = np.polynomial.Polynomial([1.0, -0.3, 0.02, 1e-3, -2e-5])
    f1 = np.polynomial.Polynomial([0.5, 0.1, -0.01, 2e-4, 3e-6])
    m = lambda k: f0(k) + (-1) ** k * f1(k)
    y = np.zeros(len(b))
    for k in range(b.max_k["DD"] + 1):
        y[b.index(("DD", k))] = m(k)
    for k in (21, 22, 23):
        assert sum(w * y[i] for i, w in b.expand(("DD", k))) == pytest.approx(m(k), rel=1e-9)
    # plain extrapolation cannot follow it
    plain = mb.Basis(20, closure="extrapolate", degree=4)
    assert abs(sum(w * y[i] for i, w in plain.expand(("DD", 21))) / m(21) - 1) > 0.5


def test_even_odd_2d_reproduces_four_sublattice_components():
    """g(a, b) = sum over sign patterns s_a^a s_b^b of quadratics in (a, b)."""
    rng = np.random.default_rng(1)
    coef = rng.normal(size=(4, 6))
    terms = lambda a, b: np.array([1, a, b, a * a, a * b, b * b], dtype=float)

    def g(a, b):
        signs = [1, (-1) ** a, (-1) ** b, (-1) ** (a + b)]
        return sum(s * c @ terms(a, b) for s, c in zip(signs, coef))

    kmax = 14
    for target in [(15, 0), (0, 15), (8, 7), (7, 8), (9, 7), (16, 0), (5, 11)]:
        pts = _stencil_2d(target, kmax, 2, True)
        assert all(sum(p) <= kmax and p[0] % 2 == target[0] % 2 and p[1] % 2 == target[1] % 2 for p, _ in pts)
        assert sum(w * g(*p) for p, w in pts) == pytest.approx(g(*target), rel=1e-8)


# ---------------------------------------------------------------------------
# Choosing the closure, and warnings
# ---------------------------------------------------------------------------


def test_default_closure_follows_sign_of_gamma():
    assert mb.steady_state(10, gamma=5.0, **KW).basis.closure == "even-odd"
    assert mb.steady_state(10, gamma=-5.0, **KW).basis.closure == "extrapolate"
    assert mb.steady_state(10, gamma=0.0, **KW).basis.closure == "extrapolate"
    assert mb.choose_closure([2.0, -1.0]) == "even-odd"
    m = [[0, 1.0], [1.0, 0]]
    y = multipop.steady_state(4, gamma=[0.0, 3.0], m=m, **KW)
    assert y.basis.closure == "even-odd"


@pytest.mark.parametrize(
    "gamma, closure, warns",
    [
        (20.0, "extrapolate", True),
        (-20.0, "even-odd", True),
        (20.0, "even-odd", False),
        (-20.0, "extrapolate", False),
        (20.0, "truncate", False),
        (-20.0, "truncate", False),
        (0.0, "even-odd", False),
        (0.0, "extrapolate", False),
    ],
)
def test_warning_on_unsuitable_closure(gamma, closure, warns):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mb.steady_state(40, gamma=gamma, closure=closure, **KW)
    hits = [w for w in caught if issubclass(w.category, ClosureWarning)]
    assert len(hits) == (1 if warns else 0)
    if warns:
        assert hits[0].filename == __file__  # points at the caller


def test_integrate_warns_when_selection_changes_sign():
    y = mb.steady_state(20, gamma=-20.0, **KW)
    with pytest.warns(ClosureWarning):
        mb.integrate(y, 0.01, gamma=20.0, **KW)
    y2 = multipop.split(y)
    with pytest.warns(ClosureWarning):
        multipop.integrate(y2, 0.01, gamma=[20.0, 20.0], **KW)


def test_mixed_signs_warn():
    m = [[0, 1.0], [1.0, 0]]
    with pytest.warns(ClosureWarning, match="both signs"):
        multipop.steady_state(4, gamma=[-5.0, 5.0], m=m, closure="even-odd", **KW)


# ---------------------------------------------------------------------------
# Accuracy
# ---------------------------------------------------------------------------


def test_even_odd_accuracy_under_positive_selection():
    """Order 1.2 gamma with even-odd beats truncation at 2 gamma (see notes)."""
    gamma = 50.0
    truth = mb.steady_state(250, gamma=gamma, closure="truncate", **KW)
    assert _max_rel(mb.steady_state(60, gamma=gamma, **KW), truth) < 1e-4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ClosureWarning)
        assert _max_rel(mb.steady_state(60, gamma=gamma, closure="extrapolate", **KW), truth) > 0.1
    assert _max_rel(mb.steady_state(60, gamma=gamma, closure="truncate", **KW), truth) > 1e-2


def test_even_odd_two_populations_after_split():
    """Without migration each population evolves alone: compare marginals."""
    gamma, nu = 10.0, [2.0, 0.5]
    ref1 = mb.steady_state(60, gamma=gamma, closure="truncate", **KW)
    y1 = mb.steady_state(16, gamma=gamma, **KW)
    y2 = multipop.integrate(multipop.split(y1), 0.1, nu=nu, gamma=gamma, **KW)
    assert y2.basis.closure == "even-odd"
    for pop in (0, 1):
        ref = mb.integrate(ref1, 0.1, nu=nu[pop], gamma=gamma, **KW)
        assert _max_rel(multipop.marginal(y2, pop), ref) < 1e-3
