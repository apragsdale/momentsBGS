"""
Comparison with operators and solutions from moments++ (C++), stored in
tests/data by tools/convert_cpp_reference.py (factor order 100).

The operators agree entry for entry except in two known places:

* pi2_k drift for k >= 1: moments++ uses pi2_{k-1} where the generator
  gives pi2_{k-2}, and coefficient -k/4 on Dr_{k-1} where it gives -k/2
  (see test_symbolic.py).
* Selection closure at the top of the Dr and pi2 ranges: here any factor
  power above the largest one kept maps to the largest one. moments++
  truncates a few of those rows differently.

moments++ defines Hl and Hr as p(1-p) and q(1-q); here they are 2p(1-p) and
2q(1-q), as in moments.LD. The fixture converts the moments++ operators and
solutions with the change of basis S = diag(2 on Hl and Hr, 1 elsewhere):
y -> S y, A -> S A S^-1, inflow -> S inflow.
"""

import os

import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

import momentsBGS as mb
from momentsBGS import operators

DATA = os.path.join(os.path.dirname(__file__), "data")
ORDER = 100


@pytest.fixture(scope="module")
def cpp():
    d = np.load(os.path.join(DATA, f"cpp_unit_operators_O{ORDER}.npz"))
    names = list(d["names"])
    n = len(names)
    basis = mb.Basis(ORDER, closure="truncate")
    perm = [names.index(x) for x in basis.names]
    ops = {}
    for op in ("drift", "selection", "recombination", "mutation"):
        M = np.zeros((n, n))
        M[d[op + "_rows"], d[op + "_cols"]] = d[op + "_vals"]
        ops[op] = M
    inflow = ops["mutation"][perm, names.index("I")]
    ops = {op: M[np.ix_(perm, perm)] for op, M in ops.items()}
    # moments++'s p(1-p) heterozygosities to this package's 2p(1-p)
    S = _scale(basis)
    ops = {op: S[:, None] * M / S[None, :] for op, M in ops.items()}
    return basis, ops, S * inflow


def _scale(basis):
    return np.array([2.0 if stat in ("Hl", "Hr") else 1.0 for stat, _ in basis])


def differing_rows(basis, A, B):
    diff = np.abs(A - B).max(axis=1)
    return {basis.names[i] for i in np.nonzero(diff > 1e-12)[0]}


def test_basis_matches(cpp):
    basis, ops, _ = cpp
    assert len(basis) + 1 == 4 * ORDER + 8  # moments++ also keeps I


def test_recombination(cpp):
    basis, ops, _ = cpp
    assert differing_rows(basis, operators.recombination(basis).toarray(), ops["recombination"]) == set()


def test_mutation(cpp):
    basis, ops, inflow = cpp
    M, u = operators.mutation(basis)
    assert differing_rows(basis, M.toarray(), ops["mutation"]) == set()
    assert np.array_equal(u, inflow)


def test_selection(cpp):
    basis, ops, _ = cpp
    rows = differing_rows(basis, operators.selection(basis).toarray(), ops["selection"])
    assert rows == {f"Dr_{ORDER}", f"Dr_{ORDER + 1}", f"pi2_{ORDER}"}


def test_drift(cpp):
    basis, ops, _ = cpp
    rows = differing_rows(basis, operators.drift(basis).toarray(), ops["drift"])
    assert rows == {f"pi2_{k}" for k in range(1, ORDER + 1)}


def _steady(ops, inflow, N, s, r, u):
    gamma, rho, theta = 2 * N * s, 4 * N * r, 4 * N * u
    A = ops["drift"] + gamma * ops["selection"] + rho / 2 * ops["recombination"] + theta / 2 * ops["mutation"]
    return spsolve(sparse.csc_matrix(A), -theta / 2 * inflow)


@pytest.mark.parametrize("model", [3, 6])
def test_continuous_time_matches_cpp_solution(cpp, model):
    """
    Solving the moments++ operators in continuous time reproduces the
    moments++ (discrete-generation) eigenvector solution. This checks the
    time and parameter scaling.
    """
    basis, ops, inflow = cpp
    d = np.load(os.path.join(DATA, f"cpp_steady_states_O{ORDER}.npz"))
    names = list(d["names"])
    perm = [names.index(x) for x in basis.names]
    N, s, r, uL, uR = d[f"model_{model}_params"]
    y_cpp = d[f"model_{model}_y"][perm] * _scale(basis)
    y = _steady(ops, inflow, N, s, r, uR)
    for stat in ("DD_0", "Dr_0", "Dr_1", "pi2_0", "Hl_0", "Hr"):
        i = basis.names.index(stat)
        assert y[i] == pytest.approx(y_cpp[i], rel=2e-3)


@pytest.mark.parametrize("N,s", [(1e5, -1e-4), (2.5e4, -1e-4)])
def test_one_locus_stats_unaffected(cpp, N, s):
    """Hl and Hr do not depend on the pi2 equations."""
    basis, ops, inflow = cpp
    y_cpp = _steady(ops, inflow, N, s, 1e-8, 1.25e-8)
    y = mb.steady_state(
        ORDER, gamma=2 * N * s, rho=4 * N * 1e-8, theta=4 * N * 1.25e-8, closure="truncate"
    )
    assert y["Hl_0"] == pytest.approx(y_cpp[basis.index("Hl_0")], rel=1e-10)
    assert y["Hr"] == pytest.approx(y_cpp[basis.index("Hr")], rel=1e-4)
