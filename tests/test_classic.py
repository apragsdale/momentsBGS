"""
Tests of classic (strong-selection) background selection.
"""

import warnings

import numpy as np
import pytest

import momentsBGS as mb
from momentsBGS import classic, multipop

THETA = 1e-3


def fst(H):
    return 1 - (H["Hr_0_0"] + H["Hr_1_1"]) / 2 / H["Hr_0_1"]


def log_B(stats):
    return np.array(list(stats.log_B.values()))


def structured_coalescent(nu, gamma, rho, theta_left, M):
    """
    -log(B) for every pair of populations at equilibrium, from the full
    structured coalescent of Nordborg (1997).

    Each lineage is in one of 2 n states: its population, and whether it is
    linked to the wild-type (0) or deleterious (1) allele. Unlike classic.py,
    this is not an expansion in the deleterious allele frequency q. It does
    hold q fixed, which is accurate only if theta_left >> 1 (4 N u >> 1).
    """
    n = len(nu)
    M = np.array(M, dtype=float)
    r, u = rho / 2, theta_left / 2
    migration = M - np.diag(M.sum(axis=1))
    q = np.linalg.solve(np.diag(np.abs(gamma)) - migration, np.full(n, u))
    freq = np.array([1 - q, q])  # freq[background, population]

    def state(i, background):
        return 2 * i + background

    # one lineage, back in time
    Q = np.zeros((2 * n, 2 * n))
    for i in range(n):
        Q[state(i, 1), state(i, 0)] += u / q[i] + r * freq[0, i]
        Q[state(i, 0), state(i, 1)] += r * freq[1, i]
        for l in range(n):
            if l != i:
                for a in (0, 1):
                    Q[state(i, a), state(l, a)] += M[i, l] * freq[a, l] / freq[a, i]
    Q -= np.diag(Q.sum(axis=1))

    # expected coalescence times of two lineages
    I = np.eye(2 * n)
    coalescence = np.zeros((2 * n, 2 * n))
    for i in range(n):
        for a in (0, 1):
            coalescence[state(i, a), state(i, a)] = 1 / (nu[i] * freq[a, i])
    S = np.kron(Q, I) + np.kron(I, Q) - np.diag(coalescence.ravel())
    T = np.linalg.solve(S, -np.ones(4 * n**2)).reshape(n, 2, n, 2)
    T = np.einsum("iajb,ai,bj->ij", T, freq, freq)

    I = np.eye(n)
    S = np.kron(migration, I) + np.kron(I, migration) - np.diag(np.diag(1 / np.array(nu)).ravel())
    T_neutral = np.linalg.solve(S, -np.ones(n**2)).reshape(n, n)
    return np.array([-np.log(T[i, j] / T_neutral[i, j]) for i in range(n) for j in range(i, n)])


# ---------------------------------------------------------------------------
# Equilibrium
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("r_over_s", [0, 0.1, 1])
def test_strong_selection_limit(r_over_s):
    """One population: -log(B) tends to q (|s| / (|s| + r))^2."""
    gamma = -1e5
    y = classic.steady_state(gamma=gamma, rho=2 * r_over_s * abs(gamma), theta_left=THETA)
    expected = THETA / (2 * abs(gamma)) / (1 + r_over_s) ** 2
    assert -y.log_B["Hr_0_0"] == pytest.approx(expected, rel=1e-4)
    assert y.q == pytest.approx([THETA / (2 * abs(gamma))])


@pytest.mark.parametrize(
    "nu, gamma, M",
    [
        ([1], [-1e6], [[0]]),
        ([1, 0.5], [-1e6, -1e6], [[0, 2], [1, 0]]),
        ([1, 0.5], [-1e6, -3e6], [[0, 20], [10, 0]]),
        ([1, 0.4, 2], [-1.5e6, -0.6e6, -3e6], [[0, 1, 0.3], [2, 0, 0], [0, 0.7, 0]]),
    ],
)
@pytest.mark.parametrize("rho", [0, 1e6])
def test_matches_structured_coalescent(nu, gamma, M, rho):
    # both are accurate if theta_left >> 1 but q = theta_left / 2|gamma| << 1
    theta_left = 1000
    y = classic.steady_state(len(nu), nu, gamma=gamma, rho=rho, theta_left=theta_left, m=M)
    expected = structured_coalescent(nu, gamma, rho, theta_left, M)
    assert np.allclose(-log_B(y), expected, rtol=5e-3, atol=0)


def test_neutral_diversity_with_migration():
    """n equal populations: H_ii = n theta and H_ij = (n + (n - 1) / 2M) theta."""
    for n in (2, 3):
        M = 0.7
        m = M / (n - 1) * (1 - np.eye(n))
        H = classic.steady_state(n, gamma=-100, theta=THETA, m=m).Hr_neutral
        assert H["Hr_0_0"] == pytest.approx(n * THETA)
        assert H["Hr_0_1"] == pytest.approx((n + (n - 1) / (2 * M)) * THETA)


def test_integrating_from_equilibrium_changes_nothing():
    rates = dict(gamma=[-100, -300], rho=1, m=[[0, 2], [1, 0]])
    y = classic.steady_state(2, [1, 0.5], **rates)
    assert np.allclose(classic.integrate(y, 3, [1, 0.5], **rates).y, y.y, rtol=1e-10, atol=0)


# ---------------------------------------------------------------------------
# Histories, against the moment equations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        dict(nu=0.2),
        dict(gamma=-50),
        dict(gamma=-800),
        dict(theta_left=5 * THETA),
        dict(theta=5 * THETA),
        dict(rho=400),
        dict(nu=0.2, gamma=-400, rho=40, theta=2 * THETA, theta_left=3 * THETA),
    ],
)
@pytest.mark.parametrize("T", [0.005, 0.5])
def test_changing_rates_matches_moments(change, T):
    """Any of the rates can change between epochs."""
    before = dict(gamma=-200, rho=0.4, theta=THETA, theta_left=THETA)
    after = before | dict(nu=1) | change

    y = classic.integrate(classic.steady_state(**before), T, **after)
    H = []
    for select in (1, 0):
        start = mb.steady_state(16, **before | dict(gamma=before["gamma"] * select))
        H.append(mb.integrate(start, T, **after | dict(gamma=after["gamma"] * select))["Hr"])

    assert y.Hr_neutral["Hr_0_0"] == pytest.approx(H[1], rel=1e-9)
    assert y.log_B["Hr_0_0"] == pytest.approx(np.log(H[0] / H[1]), rel=0.03)


@pytest.mark.parametrize(
    "gamma, M",
    [(-200, 0), (-200, 2), ([-100, -300], 0), ([-100, -300], 2), ([-100, -300], 20), ([-400, -200], 2)],
)
def test_two_populations_match_moments(gamma, M):
    """A split, then different sizes, asymmetric migration and selection."""
    rates = dict(rho=1, theta=THETA)
    epoch = dict(nu=[1, 0.5], m=[[0, M], [M / 2, 0]], **rates)

    y = classic.split(classic.steady_state(gamma=-200, **rates))
    y = classic.integrate(y, 0.5, gamma=gamma, **epoch)
    H = []
    for select in (1, 0):
        z = multipop.split(mb.steady_state(12, gamma=-200 * select, **rates))
        H.append(multipop.integrate(z, 0.5, gamma=np.multiply(gamma, select), **epoch))

    for name in y.log_B:
        assert y.Hr_neutral[name] == pytest.approx(H[1][name], rel=1e-9)
        assert y.log_B[name] == pytest.approx(np.log(H[0][name] / H[1][name]), rel=0.03)
    assert fst(y.Hr) - fst(y.Hr_neutral) == pytest.approx(fst(H[0]) - fst(H[1]), rel=0.05)


def test_exact_and_adaptive_integration_agree():
    rates = dict(gamma=[-100, -150, -200], rho=1, m=[[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    y = classic.steady_state(3, **rates)
    exact = classic.integrate(y, 0.4, [1, 2, 0.5], **rates)
    adaptive = classic.integrate(y, 0.4, [lambda t: 1, 2, 0.5], rtol=1e-7, **rates)
    assert np.allclose(log_B(exact), log_B(adaptive), rtol=1e-5, atol=0)


# ---------------------------------------------------------------------------
# Splits and populations
# ---------------------------------------------------------------------------


def test_split_copies_the_parent():
    rates = dict(gamma=[-100, -300], m=[[0, 2], [1, 0]])
    y = classic.steady_state(2, [1, 0.5], **rates)
    z = classic.split(y, 1)
    parent = [0, 1, 1]
    assert np.array_equal(z.q, y.q[parent])
    for i in range(3):
        for j in range(i, 3):
            assert z[f"Hr_{i}_{j}"] == y[f"Hr_{parent[i]}_{parent[j]}"]


def test_order_of_populations_does_not_matter():
    nu, gamma = np.array([1, 0.4, 2]), np.array([-150, -60, -300])
    M = np.array([[0, 1, 0.3], [2, 0, 0], [0, 0.7, 0]])
    order = [2, 0, 1]
    start = classic.split(classic.split(classic.steady_state(gamma=-200)))
    y = classic.integrate(start, 0.2, nu, gamma=gamma, m=M)
    z = classic.integrate(start, 0.2, nu[order], gamma=gamma[order], m=M[np.ix_(order, order)])
    for i in range(3):
        for j in range(i, 3):
            a, b = sorted((order[i], order[j]))
            assert z.log_B[f"Hr_{i}_{j}"] == pytest.approx(y.log_B[f"Hr_{a}_{b}"], rel=1e-9)


# ---------------------------------------------------------------------------
# Pulse migration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gamma", [-200, [-100, -400], [-400, -100]])
@pytest.mark.parametrize("source, dest, f", [(0, 1, 0.1), (1, 0, 0.5)])
def test_pulse_matches_moments(gamma, source, dest, f):
    """Split, integrate, pulse, integrate."""
    rates = dict(rho=1, theta=THETA)
    epoch = dict(nu=[1, 0.5], **rates)

    y = classic.split(classic.steady_state(gamma=-200, **rates))
    y = classic.integrate(y, 0.3, gamma=gamma, **epoch)
    y = classic.integrate(classic.pulse(y, source, dest, f), 0.05, gamma=gamma, **epoch)
    H = []
    for select in (1, 0):
        g = np.multiply(gamma, select)
        z = multipop.split(mb.steady_state(10, gamma=-200 * select, **rates))
        z = multipop.integrate(z, 0.3, gamma=g, **epoch)
        H.append(multipop.integrate(multipop.pulse(z, source, dest, f), 0.05, gamma=g, **epoch))

    for name in y.log_B:
        assert y.Hr_neutral[name] == pytest.approx(H[1][name], rel=1e-9)
        assert y.log_B[name] == pytest.approx(np.log(H[0][name] / H[1][name]), rel=0.02)


@pytest.mark.parametrize("source, dest", [(0, 2), (2, 1)])
def test_pulse_is_the_limit_of_brief_migration(source, dest):
    """Three populations; migration at rate -log(1 - f) / T for a very short time T."""
    f, T = 0.3, 1e-9
    nu, gamma = [1, 0.4, 2], [-150, -60, -300]
    y = classic.split(classic.split(classic.steady_state(gamma=-200)))
    y = classic.integrate(y, 0.2, nu, gamma=gamma, m=[[0, 1, 0.3], [2, 0, 0], [0, 0.7, 0]])
    m = np.zeros((3, 3))
    m[dest, source] = -np.log(1 - f) / T
    brief = classic.integrate(y, T, nu, gamma=gamma, m=m)
    pulse = classic.pulse(y, source, dest, f)
    assert np.allclose(pulse.q, brief.q, rtol=1e-6, atol=0)
    for a, b in zip(pulse.matrices, brief.matrices):
        assert np.allclose(a, b, rtol=0, atol=1e-6 * abs(b).max())


def test_pulse_limits():
    """f = 0 changes nothing; f = 1 makes the populations identical."""
    y = classic.split(classic.steady_state(gamma=-200))
    y = classic.integrate(y, 0.2, [1, 0.5], gamma=[-100, -300])
    assert np.allclose(classic.pulse(y, 0, 1, 0).y, y.y, rtol=1e-12, atol=0)
    z = classic.pulse(y, 0, 1, 1)
    for name in z.log_B:
        assert z[name] == pytest.approx(y["Hr_0_0"])
        assert z.log_B[name] == pytest.approx(y.log_B["Hr_0_0"])


# ---------------------------------------------------------------------------
# Errors and warnings
# ---------------------------------------------------------------------------


def test_errors():
    y = classic.steady_state(gamma=-100)
    with pytest.raises(TypeError, match="gamma"):
        classic.integrate(y, 0.1)
    with pytest.raises(ValueError, match="negative"):
        classic.steady_state(gamma=5)
    with pytest.raises(ValueError, match="negative"):
        classic.steady_state(2, gamma=[-100, 0], m=[[0, 1], [1, 0]])
    with pytest.raises(ValueError, match="no equilibrium"):
        classic.steady_state(2, gamma=-100)
    with pytest.raises(ValueError, match="pop must be"):
        classic.split(y, 1)
    with pytest.raises(ValueError, match="source and dest"):
        classic.pulse(y, 0, 1, 0.1)
    with pytest.raises(ValueError, match="between 0 and 1"):
        classic.pulse(classic.split(y), 0, 1, 1.5)


def test_warns_if_selection_is_weak():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        y = classic.steady_state(gamma=-100)
    with pytest.warns(UserWarning, match="strong selection"):
        classic.steady_state(gamma=-5)
    with pytest.warns(UserWarning, match="strong selection"):
        classic.integrate(y, 0.1, lambda t: 1 - 9.5 * t, gamma=-100)
