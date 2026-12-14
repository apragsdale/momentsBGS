import numpy as np
import pytest

import momentsBGS as mb


def test_basis_layout():
    b = mb.Basis(3)
    assert len(b) == 4 * 3 + 7
    assert b.names[:4] == ["DD_0", "DD_1", "DD_2", "DD_3"]
    with pytest.raises(KeyError):
        b.index(("Dr", 6))
    with pytest.raises(ValueError):
        b.expand(("DD", -1))


def test_truncation_closure():
    b = mb.Basis(10, closure="truncate")
    assert b.expand(("DD", 12)) == [(b.index("DD_10"), 1.0)]
    assert b.expand(("DD", 4)) == [(b.index("DD_4"), 1.0)]


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 4])
def test_extrapolation_reproduces_polynomials(degree):
    b = mb.Basis(10, degree=degree)
    rng = np.random.default_rng(1)
    for _ in range(5):
        coef = rng.normal(size=degree + 1)
        f = lambda k: np.polyval(coef, k)
        y = np.array([f(m.k) for m in b])
        for stat in ("DD", "Dr", "Hl", "pi2"):
            for h in (1, 2):
                k = b.max_k[stat] + h
                value = sum(w * y[i] for i, w in b.expand((stat, k)))
                assert value == pytest.approx(f(k), rel=1e-10, abs=1e-10)


def test_extrapolation_degree_limited_by_order():
    b = mb.Basis(2, degree=4)
    assert len(b.expand(("DD", 3))) == 3  # only DD_0..DD_2 are kept


def test_neutral_one_locus():
    y = mb.steady_state(10, gamma=0, rho=1.0, theta=0.01, theta_left=0.02)
    # heterozygosity 2p(1-p) = theta at neutral equilibrium
    assert y["Hr"] == pytest.approx(0.01)
    assert y["Hl_0"] == pytest.approx(0.02)
    # new mutations enter at p ~ 0, so (1-2p) is polarized even without
    # selection: dHl_1/dt = -3 Hl_1 + theta_left
    assert y["Hl_1"] == pytest.approx(0.02 / 3)


def test_neutral_matches_moments_LD():
    moments = pytest.importorskip("moments")
    rho, theta = 2.0, 0.01
    y = mb.steady_state(10, gamma=0, rho=rho, theta=theta)
    ld = moments.LD.LDstats(moments.LD.Numerics.steady_state([1], rho=rho, theta=theta), num_pops=1)
    DD, Dz, pi2 = ld[0]
    assert y["DD_0"] == pytest.approx(DD, rel=1e-10)
    assert y["Dr_1"] == pytest.approx(Dz, rel=1e-10)
    assert y["pi2_0"] == pytest.approx(pi2, rel=1e-10)
    assert y["Hr"] == pytest.approx(ld[1][0], rel=1e-10)


def test_neutral_integration_matches_moments_LD():
    moments = pytest.importorskip("moments")
    rho, theta = 2.0, 0.01
    y = mb.steady_state(10, gamma=0, rho=rho, theta=theta)
    y = mb.integrate(y, 0.1, nu=3.0, rho=rho, theta=theta)
    y = mb.integrate(y, 0.05, nu=0.2, rho=rho, theta=theta)
    ld = moments.LD.LDstats(moments.LD.Numerics.steady_state([1], rho=rho, theta=theta), num_pops=1)
    ld.integrate([3.0], 0.1, rho=rho, theta=theta, dt_fac=1e-4)
    ld.integrate([0.2], 0.05, rho=rho, theta=theta, dt_fac=1e-4)
    DD, Dz, pi2 = ld[0]
    # moments.LD's Crank-Nicolson steps are converged to ~1e-6
    assert y["DD_0"] == pytest.approx(DD, rel=2e-6)
    assert y["Dr_1"] == pytest.approx(Dz, rel=2e-6)
    assert y["pi2_0"] == pytest.approx(pi2, rel=2e-6)


def test_steady_state_is_fixed_point():
    p = dict(gamma=-20, rho=4.0, theta=0.01)
    y0 = mb.steady_state(30, **p)
    for method in ("exact", "adaptive"):
        y1 = mb.integrate(y0, 0.5, method=method, **p)
        assert np.allclose(y1.y, y0.y, rtol=1e-10, atol=0)


def test_relaxes_to_new_steady_state():
    p = dict(gamma=-10, rho=1.0, theta=0.01)
    y = mb.steady_state(30, nu=1, **p)
    y = mb.integrate(y, 40, nu=2.0, **p)
    target = mb.steady_state(30, nu=2.0, **p)
    assert np.allclose(y.y, target.y, rtol=1e-8, atol=1e-18)


def test_selection_reduces_linked_diversity():
    base = dict(rho=0.1, theta=0.01)
    neutral = mb.steady_state(20, gamma=0, **base)
    sel = mb.steady_state(20, gamma=-20, **base)
    assert sel["Hl_0"] < neutral["Hl_0"]
    assert sel["Hr"] < neutral["Hr"]


STATS = ("DD_0", "Dr_1", "pi2_0", "Hl_0", "Hr")


def max_rel_diff(a, b):
    return max(abs(a[s] - b[s]) / abs(b[s]) for s in STATS)


@pytest.mark.parametrize("gamma", [-200, -250])
def test_truncation_converges_in_order(gamma):
    p = dict(gamma=gamma, rho=4.0, theta=0.01, closure="truncate")
    a, b = mb.steady_state(2 * abs(gamma), **p), mb.steady_state(4 * abs(gamma), **p)
    assert max_rel_diff(a, b) < 1e-8
    assert a["DD_0"] > 0


@pytest.mark.parametrize("gamma,rho", [(-50, 1.0), (-200, 1.0), (-200, 100.0)])
def test_extrapolation_matches_converged_truncation(gamma, rho):
    p = dict(gamma=gamma, rho=rho, theta=0.01)
    truth = mb.steady_state(3 * abs(gamma), closure="truncate", **p)
    low = mb.steady_state(10, **p)
    assert max_rel_diff(low, truth) < 1e-5
    # truncation at the same low order is far off
    assert max_rel_diff(mb.steady_state(10, closure="truncate", **p), truth) > 0.1


def _history(basis, gamma):
    p = dict(gamma=gamma, rho=1.0, theta=0.01)
    y = mb.steady_state(basis, **p)
    for nu, T in [(0.05, 0.02), (5.0, 0.05), (0.5, 0.01)]:
        y = mb.integrate(y, T, nu=nu, **p)
    return y


def test_extrapolation_out_of_equilibrium():
    # a bottleneck makes selection effectively weak (|gamma nu| = 2.5) and the
    # expansion makes it strong (|gamma nu| = 250)
    truth = _history(mb.Basis(200, closure="truncate"), -50)
    assert max_rel_diff(_history(mb.Basis(40), -50), truth) < 2e-4
    assert max_rel_diff(_history(mb.Basis(40, closure="truncate"), -50), truth) > 0.1


def test_exact_matches_fine_crank_nicolson():
    p = dict(gamma=-50, rho=2.0, theta=0.01)
    y0 = mb.steady_state(20, **p)
    exact = mb.integrate(y0, 0.05, nu=0.3, **p)
    cn = mb.integrate(y0, 0.05, nu=0.3, method="cn", dt=1e-5, **p)
    assert max_rel_diff(cn, exact) < 1e-6


def test_exact_requires_constant_size():
    y = mb.steady_state(10, gamma=-1, theta=0.01)
    with pytest.raises(ValueError):
        mb.integrate(y, 0.1, nu=lambda t: 1 + t, method="exact", theta=0.01)


def _piecewise_reference(y, T, nu, p, pieces):
    """Exact solutions over many short pieces with the harmonic-mean size."""
    from momentsBGS.numerics import _harmonic_nu

    h = T / pieces
    for i in range(pieces):
        y = mb.integrate(y, h, nu=_harmonic_nu(nu, i * h, h), **p)
    return y


def test_adaptive_exponential_growth():
    p = dict(gamma=-50, rho=1.0, theta=0.01)
    T, n0, n1 = 0.05, 0.05, 5.0
    nu = lambda t: n0 * (n1 / n0) ** (t / T)
    y0 = mb.steady_state(30, **p)
    ref = _piecewise_reference(y0, T, nu, p, 2000)
    # per-step error control: the final error is a few to ~20 times rtol
    for rtol, tol in [(1e-4, 2e-3), (1e-5, 2e-4), (1e-6, 5e-5)]:
        y = mb.integrate(y0, T, nu=nu, rtol=rtol, **p)
        assert max_rel_diff(y, ref) < tol


def test_adaptive_constant_size_matches_exact():
    p = dict(gamma=-50, rho=1.0, theta=0.01)
    y0 = mb.steady_state(20, **p)
    exact = mb.integrate(y0, 0.1, nu=0.2, **p)
    adaptive = mb.integrate(y0, 0.1, nu=0.2, method="adaptive", rtol=1e-7, **p)
    assert max_rel_diff(adaptive, exact) < 1e-5


def test_from_demes(tmp_path):
    import demes

    b = demes.Builder(time_units="generations")
    b.add_deme(
        "X",
        epochs=[
            dict(start_size=10000, end_time=2000),
            dict(start_size=2000, end_time=1000),
            dict(start_size=2000, end_size=20000, end_time=0),
        ],
    )
    g = b.resolve()
    s, r, u = -0.001, 1e-6, 1e-8
    y = mb.from_demes(g, order=30, s=s, r=r, u=u)

    Ne = 10000
    p = dict(gamma=2 * Ne * s, rho=4 * Ne * r, theta=4 * Ne * u)
    T = 1000 / (2 * Ne)
    z = mb.steady_state(30, **p)
    z = mb.integrate(z, T, nu=0.2, **p)
    z = mb.integrate(z, T, nu=lambda t: 0.2 * 10 ** (t / T), **p)
    assert np.allclose(y.y, z.y, rtol=1e-12)

    path = tmp_path / "model.yaml"
    demes.dump(g, path)
    assert np.allclose(mb.from_demes(path, order=30, s=s, r=r, u=u).y, y.y)
