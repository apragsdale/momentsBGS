"""
Tables for notes/positive_selection.md (everything except the Wright-Fisher
comparison, which is wf_pairs.py). Runs in about a minute.

    python analysis.py
"""

import numpy as np
from scipy.sparse.linalg import spsolve

import momentsBGS as mb
from momentsBGS import operators


def build(order, gamma, rho=0.0, nu=1.0, theta_left=1e-6, closure="truncate"):
    """Single-population system with theta = 1. Returns (basis, A, b)."""
    b = mb.Basis(order, closure)
    A = operators.drift(b) / nu + gamma * operators.selection(b) + rho / 2 * operators.recombination(b)
    M, u = operators.mutation(b, left_factor=theta_left)
    return b, (A + 0.5 * M).tocsc(), 0.5 * u


def max_real_eig(A):
    return np.linalg.eigvals(A.toarray()).real.max()


def per_theta_left(order, gamma, rho, nu=1.0):
    """Two-locus moments per unit theta * theta_L, at small theta_L."""
    th = 1e-6
    b, A, u = build(order, gamma, rho, nu, th)
    y = spsolve(A, -u)
    return b, y / th


def stats_table():
    print("Equilibrium moments per unit theta*theta_L (compare wf_pairs.py, which uses theta = theta_L = 1)")
    for gamma, rho in [(2, 2), (5, 2), (20, 2), (20, 20), (100, 10), (100, 50), (-20, 2), (-50, 2)]:
        b, y = per_theta_left(max(80, int(2.5 * abs(gamma))), float(gamma), float(rho))
        vals = {k: y[b.index(k)] for k in [("Dr", 0), ("DD", 0), ("Dr", 1), ("pi2", 0)]}
        print(f"  gamma={gamma:5} rho={rho:4}: " + "  ".join(f"{k[0]}_{k[1]} {v: .4e}" for k, v in vals.items()))


def order_table():
    print("\nOrder needed (truncation): relative error of Dr_0 vs order 4*gamma*nu, and stability")
    for gamma, nu in [(20, 1), (50, 1), (100, 1), (20, 5)]:
        ge = gamma * nu
        ref_b, ref = per_theta_left(int(4 * ge), float(gamma), 2.0, nu)
        r = ref[ref_b.index("Dr_0")]
        row = []
        for f in (0.5, 1.0, 1.5, 2.0):
            O = int(f * ge)
            b, A, u = build(O, float(gamma), 2.0, nu)
            y = spsolve(A, -u) / 1e-6
            row.append(f"O={O}: err {abs(y[b.index('Dr_0')] / r - 1):.0e}{' UNSTABLE' if max_real_eig(A) > 0 else ''}")
        print(f"  gamma={gamma} nu={nu} (gamma*nu={ge}): " + "; ".join(row))


def feedback_table():
    print("\nRecurrent sweeps: Hr / theta against 1/(1 + lambda c), lambda = theta_L gamma (gamma=20, rho=2)")
    gamma, rho = 20.0, 2.0
    b, y = per_theta_left(60, gamma, rho)
    c = -(gamma * y[b.index("Dr_0")] / 0.5) / gamma
    for th in [0.001, 0.01, 0.05, 0.1, 0.3, 1.0]:
        b, A, u = build(60, gamma, rho, 1.0, th)
        hr = spsolve(A, -u)[b.index("Hr")] / 1.0  # Hr = theta when neutral
        print(f"  theta_L={th:6}: lambda={th * gamma:5.2f} model {hr: .4f}  classic {1 / (1 + th * gamma * c):.4f}"
              f"  max Re eig {max_real_eig(A):+.2f}")


def sweep_table():
    print("\nReduction per fixation c = -delta / (gamma / (1 - e^-2gamma)); classic (2 gamma)^(-rho/gamma)")
    for gamma in [5.0, 20.0, 100.0, 500.0]:
        row = []
        for x in [0.0, 0.05, 0.2, 0.5, 1.0, 2.0]:
            b, y = per_theta_left(int(2.2 * gamma) + 20, gamma, x * gamma)
            delta = gamma * y[b.index("Dr_0")] / 0.5
            c = -delta / (gamma / -np.expm1(-2 * gamma))
            row.append(f"{x}: {c:.3f}/{(2 * gamma) ** (-x):.3f}")
        print(f"  gamma={gamma:5}  rho/gamma -> " + "  ".join(row))


def ld_table():
    print("\nsigma_d^2 = DD_0/pi2_0 and Dz/pi2 = Dr_1/pi2_0 for a selected-neutral pair")
    for rho in [0.0, 2.0, 20.0, 100.0]:
        row = []
        for gamma in [-100.0, -20.0, 0.0, 20.0, 100.0]:
            b, y = per_theta_left(max(60, int(2.5 * abs(gamma))), gamma, rho)
            pi2 = y[b.index("pi2_0")]
            row.append(f"{gamma:+.0f}: {y[b.index('DD_0')] / pi2:.3f}/{y[b.index('Dr_1')] / pi2:.3f}")
        print(f"  rho={rho:5}: " + "  ".join(row))


if __name__ == "__main__":
    stats_table()
    order_table()
    feedback_table()
    sweep_table()
    ld_table()
