"""
Tests of the generated (one- and two-population) moment system.
"""

import itertools
from math import comb

import numpy as np
import pytest

import momentsBGS as mb
from momentsBGS import multipop, operators
from momentsBGS.multibasis import MultiBasis, _stencil_2d
from momentsBGS.polynomial import Poly


# ---------------------------------------------------------------------------
# Basis and closure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("closure", ["truncate", "extrapolate"])
def test_one_population_matches_hand_written_operators(closure):
    order = 8
    old = mb.Basis(order, closure=closure)
    new = MultiBasis(order, 1, closure)
    assert new.names == old.names
    _, ops = multipop._unit_operators(new.key)
    assert abs(ops["drift"][0] - operators.drift(old)).max() == 0
    assert abs(ops["selection"][0] - operators.selection(old)).max() == 0
    assert abs(ops["recombination"] - operators.recombination(old)).max() == 0
    M, u = operators.mutation(old, left_factor=0.7)
    M_right, u_right, M_left, u_left = ops["mutation"]
    assert abs(M_right + 0.7 * M_left - M).max() == 0
    assert np.all(u_right + 0.7 * u_left == u)


def test_two_population_layout():
    b = MultiBasis(3)
    names = b.names
    assert len(names) == len(set(names))
    assert names[:3] == ["DD_0_0[0,0]", "DD_0_0[1,0]", "DD_0_0[0,1]"]
    # order-0 moments: moments.LD's statistics, plus E[p1 - p0]
    order0 = [n for n in names if "[" not in n or n.endswith("[0,0]") or n.endswith("[0]")]
    assert sorted(order0) == sorted(
        [f"DD_{i}_{j}[0,0]" for i, j in ["00", "01", "11"]]
        + [f"Dr_{i}_{k}[0,0]" for i in "01" for k in "01"]
        + ["Hl_0_0[0]", "Hl_0_1[0,0]", "Hl_1_1[0]", "dl"]
        + ["Hr_0_0", "Hr_0_1", "Hr_1_1"]
        + [f"pi2_{l}_{r}" + ("[0,0]" if l == "0_1" else "[0]") for r in ["0_0", "0_1", "1_1"] for l in ["0_0", "0_1", "1_1"]]
        + ["pi2d_0_0", "pi2d_0_1", "pi2d_1_1"]
    )
    for name in ["Hl_0_1[1,2]", "Hl_0_0[3]", "Hl_1_1[3]", "pi2_1_1_0_1[2]", "pi2_0_1_1_1[3,0]"]:
        assert name in names
    assert "Hl_0_0[4]" not in names  # beyond the order


def test_decomposition_round_trip():
    """Decomposing a combination of basis polynomials recovers it."""
    b = MultiBasis(4)
    rng = np.random.default_rng(2)
    coef = rng.normal(size=len(b))
    f = Poly(b.vars.nvars)
    for key, c in zip(b, coef):
        f.iadd(b.polynomial(key), c)
    dec = b.decompose(f)
    got = np.zeros(len(b))
    for key, c in dec.items():
        got[b.index(key)] = c
    assert np.allclose(got, coef, atol=1e-9)


def test_left_basis_spans_and_is_independent():
    """
    The left-locus moments span exactly the polynomials of degree
    <= order + 2 that vanish where the site is monomorphic in both
    populations, and are linearly independent.
    """
    order = 4
    b = MultiBasis(order)
    left = [b.polynomial(k) for k in b if k.family == "Hl"]
    monomials = sorted({e for f in left for e in f})
    M = np.array([[f.get(e, 0.0) for e in monomials] for f in left])
    dimension = (order + 3) * (order + 4) // 2 - 2  # all of degree <= order + 2, less 2 conditions
    assert len(left) == np.linalg.matrix_rank(M) == dimension


def test_decomposition_uses_syzygy():
    """E[H_00 P_1] is not kept, but is a combination of kept moments."""
    b = MultiBasis(4)
    P = b.vars.P
    dec = b.decompose((1 - P[0] ** 2) / 2 * P[1])
    # P_1 H_00 = P_0 H_01 - (P_0 - P_1)/2: both are (P_1 - P_0^2 P_1)/2
    names = {b.name(k): c for k, c in dec.items()}
    assert names == pytest.approx({"Hl_0_1[1,0]": 1.0, "dl": -1.0})


def test_decomposition_rejects_infinite_moments():
    b = MultiBasis(4)
    P = b.vars.P
    with pytest.raises(ValueError):
        b.decompose(P[0] * P[1])  # does not vanish at monomorphic sites
    with pytest.raises(ValueError):
        b.decompose(b.vars.Q[0] * (1 - P[0] * P[1]))  # odd in the right locus


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_2d_extrapolation_reproduces_polynomials(degree):
    kmax = 9
    rng = np.random.default_rng(degree)
    powers = [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]
    coef = rng.normal(size=len(powers))
    f = lambda a, b: sum(c * a**i * b**j for c, (i, j) in zip(coef, powers))
    for target in [(10, 0), (0, 10), (5, 5), (3, 8), (11, 0), (6, 5), (1, 10)]:
        stencil = _stencil_2d(target, kmax, degree)
        assert all(a + b <= kmax and a >= 0 and b >= 0 for (a, b), _ in stencil)
        value = sum(w * f(*p) for p, w in stencil)
        assert value == pytest.approx(f(*target), rel=1e-9, abs=1e-9)


def test_2d_truncation_nearest_boundary():
    assert sorted(p for p, _ in _stencil_2d((3, 3), 5, 0)) == [(2, 3), (3, 2)]
    assert _stencil_2d((6, 0), 5, 0) == (((5, 0), 1.0),)
    assert _stencil_2d((4, 3), 5, 0) == (((3, 2), 1.0),)


# ---------------------------------------------------------------------------
# Against moments.LD (neutral, two populations, migration)
# ---------------------------------------------------------------------------


def _ld_polynomial(v, name):
    """moments.LD statistics as polynomials in P, Q, D."""
    kind, *idx = name.split("_")
    P, Q, D = v.P, v.Q, v.D
    idx = list(map(int, idx))
    if kind == "DD":
        return D[idx[0]] * D[idx[1]]
    if kind == "Dz":
        return D[idx[0]] * P[idx[1]] * Q[idx[2]]
    if kind == "pi2":
        i, j, k, l = idx
        return (1 - P[i] * P[j]) * (1 - Q[k] * Q[l]) / 16
    i, j = idx  # H_i_j = E[p_i(1 - p_j) + p_j(1 - p_i)]
    return (1 - Q[i] * Q[j]) / 2


def test_neutral_two_populations_match_moments_LD():
    moments = pytest.importorskip("moments")
    rho, theta, T = 2.0, 0.01, 0.3
    nu, m = [2.0, 0.3], [[0, 1.5], [0.4, 0]]
    y = multipop.split(mb.steady_state(4, rho=rho, theta=theta))
    y = multipop.integrate(y, T, nu=nu, rho=rho, theta=theta, m=m)

    ld = moments.LD.LDstats(
        moments.LD.Numerics.steady_state([1], rho=rho, theta=theta), num_pops=1
    ).split(0)
    ld.integrate(nu, T, m=m, rho=rho, theta=theta, dt_fac=1e-4)
    ld_names, h_names = ld.names()
    for names, values, tol in [(ld_names, ld[0], 2e-5), (h_names, ld[1], 1e-9)]:
        for name, value in zip(names, values):
            ours = y.expectation(_ld_polynomial(y.basis.vars, name))
            # moments.LD's Crank-Nicolson steps limit agreement to ~1e-5
            assert ours == pytest.approx(value, rel=tol), name


# ---------------------------------------------------------------------------
# Against the moments SFS (the selected locus alone)
# ---------------------------------------------------------------------------


def _sfs_expectation(f, npops, fs):
    """
    E[f(p)] from an expected SFS, for a polynomial f in P_i = 1 - 2p_i that
    vanishes at monomorphic sites. A monomial prod p_i^k_i has expectation
    sum over entries of fs[j] * prod C(j_i, k_i) / C(n_i, k_i).
    """
    ns = [s - 1 for s in fs.shape]
    data = np.array(fs.data, dtype=float)
    data[(0,) * npops] = data[tuple(ns)] = 0  # f vanishes at both corners
    total = 0.0
    for e, c in f.items():
        for ks in itertools.product(*[range(e[i] + 1) for i in range(npops)]):
            # (1 - 2p)^a = sum_k C(a, k) (-2)^k p^k
            w = c * np.prod([comb(e[i], ks[i]) * (-2.0) ** ks[i] for i in range(npops)])
            grids = np.meshgrid(
                *[
                    np.array([comb(j, ks[i]) / comb(ns[i], ks[i]) for j in range(ns[i] + 1)])
                    for i in range(npops)
                ],
                indexing="ij",
            )
            total += w * np.sum(np.prod(grids, axis=0) * data)
    return total


def test_selected_locus_matches_moments_sfs_one_population():
    moments = pytest.importorskip("moments")
    gamma = -10.0
    y = mb.steady_state(20, gamma=gamma, theta=1.0)
    fs = moments.Spectrum(moments.LinearSystem_1D.steady_state_1D(320, gamma=gamma, h=0.5))
    b = MultiBasis(20, 1)
    for k in [0, 2, 10]:
        f = b.polynomial(("Hl", "00", (k,)))
        # the SFS has its own closure error, ~1e-5 at n = 320
        assert _sfs_expectation(f, 1, fs) == pytest.approx(y[f"Hl_{k}"], rel=5e-5)


def test_selected_locus_matches_moments_sfs_two_populations():
    moments = pytest.importorskip("moments")
    gamma, T, n = -5.0, 0.2, 80
    nu, m, g = [2.0, 0.5], [[0, 1.0], [3.0, 0]], [gamma, 2 * gamma]
    y = multipop.split(mb.steady_state(20, gamma=gamma, theta=1.0))
    y = multipop.integrate(y, T, nu=nu, gamma=g, theta=1.0, m=m)
    fs = moments.Spectrum(moments.LinearSystem_1D.steady_state_1D(2 * n, gamma=gamma, h=0.5))
    fs = fs.split(0, n, n)
    fs.integrate(nu, T, m=m, gamma=g, h=[0.5, 0.5], theta=1.0)
    b = y.basis
    keys = [("Hl", "01", (0, 0)), ("Hl", "01", (3, 1)), ("Hl", "01", (0, 5)),
            ("Hl", "00", (0, 0)), ("Hl", "00", (4, 0)), ("Hl", "11", (0, 3)), ("Hl", "d", (0, 0))]
    for key in keys:
        # the 2-D SFS at n = 80 agrees to ~5e-4, halving its error at n = 40
        ref = _sfs_expectation(b.polynomial(key), 2, fs)
        assert y[key] == pytest.approx(ref, rel=1.5e-3), b.name(key)


# ---------------------------------------------------------------------------
# Internal consistency with selection at both loci linked
# ---------------------------------------------------------------------------

RHO, THETA = 1.0, 0.01


def test_marginals_without_migration_match_one_population():
    """With no migration, each population evolves as a single population."""
    y1 = mb.steady_state(12, gamma=-20.0, rho=RHO, theta=THETA)
    nu = [3.0, 0.2]
    y2 = multipop.integrate(multipop.split(y1), 0.1, nu=nu, gamma=-20.0, rho=RHO, theta=THETA)
    for pop in (0, 1):
        ref = mb.integrate(y1, 0.1, nu=nu[pop], gamma=-20.0, rho=RHO, theta=THETA)
        assert np.allclose(multipop.marginal(y2, pop).y, ref.y, rtol=1e-10, atol=0)


def test_split_is_symmetric():
    y = multipop.split(mb.steady_state(6, gamma=-10.0, rho=RHO, theta=THETA))
    v = y.basis.vars
    assert y.expectation(v.D[0] ** 2) == pytest.approx(y.expectation(v.D[1] ** 2), rel=1e-12)
    assert abs(y["dl"]) < 1e-15
    for a in range(5):
        assert y[f"Hl_0_0[{a}]"] == pytest.approx(y[f"Hl_1_1[{a}]"], rel=1e-12)


def _swap_populations(f, v):
    """Swap the population labels of a polynomial."""
    swap = {}
    for i, j in [(v.p(0), v.p(1)), (v.q(0), v.q(1)), (v.d(0), v.d(1))]:
        swap[i], swap[j] = j, i
    return f.relabel(swap, v.nvars)


def test_population_labels_are_interchangeable():
    y1 = mb.steady_state(8, gamma=-10.0, rho=RHO, theta=THETA)
    args = dict(rho=RHO, theta=THETA, T=0.15)
    a = multipop.integrate(multipop.split(y1), nu=[2.0, 0.4], gamma=[-10.0, -30.0],
                           m=[[0, 1.0], [0.3, 0]], **args)
    b = multipop.integrate(multipop.split(y1), nu=[0.4, 2.0], gamma=[-30.0, -10.0],
                           m=[[0, 0.3], [1.0, 0]], **args)
    basis = a.basis
    for key in basis:
        f = basis.polynomial(key)
        assert a.expectation(f) == pytest.approx(b.expectation(_swap_populations(f, basis.vars)), rel=1e-10, abs=1e-20)


def test_steady_state_with_migration_is_fixed_point():
    params = dict(nu=[1.0, 0.5], gamma=-20.0, rho=RHO, theta=THETA, m=[[0, 1.0], [2.0, 0]])
    y = multipop.steady_state(8, **params)
    z = multipop.integrate(y, 0.5, **params)
    assert np.allclose(z.y, y.y, rtol=1e-8, atol=1e-20)


def test_order_convergence_with_migration():
    def run(order):
        y = multipop.split(mb.steady_state(order, gamma=-50.0, rho=RHO, theta=THETA))
        y = multipop.integrate(y, 0.2, nu=[2.0, 0.1], gamma=-50.0, rho=RHO, theta=THETA,
                               m=[[0, 2.0], [0.5, 0]])
        v = y.basis.vars
        P, Q, D = v.P, v.Q, v.D
        stats = [D[0] ** 2, D[1] ** 2, D[0] * D[1], D[1] * Q[1],
                 (1 - P[0] * P[1]) * (1 - Q[0] * Q[1]) / 16, (1 - Q[1] ** 2) / 4]
        return np.array([y.expectation(f) for f in stats])

    reference = run(30)
    # extrapolation at order 20 agrees with order 30 to ~3e-5 (worst: DD_0_1)
    assert np.allclose(run(20), reference, rtol=1e-4, atol=0)


def test_adaptive_matches_exact_two_populations():
    y = multipop.split(mb.steady_state(6, gamma=-10.0, rho=RHO, theta=THETA))
    params = dict(gamma=-10.0, rho=RHO, theta=THETA, m=[[0, 1.0], [0.5, 0]])
    exact = multipop.integrate(y, 0.1, nu=[2.0, 0.5], **params)
    adaptive = multipop.integrate(y, 0.1, nu=[lambda t: 2.0, 0.5], method="adaptive",
                                  rtol=1e-6, **params)
    # per-step control: the final error is up to ~20x rtol (see numerics)
    assert np.allclose(adaptive.y, exact.y, rtol=5e-5, atol=1e-16)


# ---------------------------------------------------------------------------
# Pulse migration
# ---------------------------------------------------------------------------


def two_populations(order, gamma):
    """Moments after a split 0.2 ago, with different sizes."""
    y = multipop.split(mb.steady_state(order, gamma=gamma, rho=RHO, theta=THETA))
    return multipop.integrate(y, 0.2, nu=[2.0, 0.5], gamma=gamma, rho=RHO, theta=THETA)


@pytest.mark.parametrize("source, dest, f", [(0, 1, 0.1), (1, 0, 0.6), (0, 1, 1)])
def test_neutral_pulse_matches_moments_LD(source, dest, f):
    moments = pytest.importorskip("moments")
    y = two_populations(4, 0.0)
    names, h_names = moments.LD.Util.moment_names(2)

    def to_LD(stats):
        v = stats.basis.vars
        values = [np.array([stats.expectation(_ld_polynomial(v, n)) for n in group])
                  for group in (names, h_names)]
        return moments.LD.LDstats(values, num_pops=2)

    ours = to_LD(multipop.pulse(y, source, dest, f))
    expected = to_LD(y).pulse_migrate(source, dest, f)
    assert np.allclose(ours[0], expected[0], rtol=1e-12, atol=0)
    assert np.allclose(ours[1], expected[1], rtol=1e-12, atol=0)


@pytest.mark.parametrize("gamma, order", [(-50.0, 10), (5.0, 20)])
@pytest.mark.parametrize("source, dest", [(0, 1), (1, 0)])
def test_pulse_is_the_limit_of_brief_migration(gamma, order, source, dest):
    """Migration at rate -log(1 - f) / T for a very short time T."""
    f, T = 0.3, 1e-7
    y = two_populations(order, gamma)
    m = np.zeros((2, 2))
    m[dest, source] = -np.log(1 - f) / T
    brief = multipop.integrate(y, T, nu=[2.0, 0.5], gamma=gamma, rho=RHO, theta=THETA, m=m)
    pulse = multipop.pulse(y, source, dest, f)
    for block in y.basis.blocks():
        scale = abs(brief.y[block]).max()
        assert np.allclose(pulse.y[block], brief.y[block], rtol=0, atol=1e-4 * scale)


def test_pulse_limits():
    """f = 0 changes nothing; f = 1 makes the populations identical."""
    y = two_populations(6, -10.0)
    assert np.allclose(multipop.pulse(y, 0, 1, 0).y, y.y, rtol=1e-12, atol=0)
    z = multipop.pulse(y, 0, 1, 1)
    source = multipop.marginal(y, 0)
    assert np.allclose(z.y, multipop.split(source).y, rtol=1e-9, atol=1e-18)


def test_pulse_errors():
    y = two_populations(4, 0.0)
    for source, dest, f in [(0, 0, 0.1), (0, 2, 0.1), (-1, 0, 0.1), (0, 1, 1.1), (0, 1, -0.1)]:
        with pytest.raises(ValueError):
            multipop.pulse(y, source, dest, f)
