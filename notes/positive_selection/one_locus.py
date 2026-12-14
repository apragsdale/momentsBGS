"""
One locus, equilibrium: Hl_k = E[p(1-p)(1-2p)^k] from the moment system,
against the exact infinite-sites density

    phi(x) = theta (1 - exp(-2 gamma (1 - x))) / ((1 - exp(-2 gamma)) x (1 - x)),

which holds for either sign of gamma (time in 2Ne generations, dp = gamma p(1-p)).
"""
import numpy as np
from scipy import integrate

import momentsBGS as mb
from momentsBGS import operators
from scipy.sparse.linalg import spsolve


def exact_Hl(k, gamma, theta=1.0):
    # p(1-p) phi(x) = theta * g(x), g = (1 - e^{-2 gamma (1-x)}) / (1 - e^{-2 gamma});
    # Hl is the heterozygosity 2p(1-p), so E[Hl P^k] = 2 theta int (1-2x)^k g
    g = lambda x: -np.expm1(-2 * gamma * (1 - x)) / -np.expm1(-2 * gamma)
    val, _ = integrate.quad(lambda x: (1 - 2 * x) ** k * g(x), 0, 1, limit=400, epsabs=1e-14, epsrel=1e-12)
    return 2 * theta * val


class ParityBasis(mb.Basis):
    """Extrapolate through kept powers of the same parity as the target."""

    def expand(self, key):
        stat, k = key
        kmax = self.max_k[stat]
        if k <= kmax:
            return [(self.index((stat, k)), 1.0)]
        top = kmax if (kmax - k) % 2 == 0 else kmax - 1
        nodes = [x for x in range(top, -1, -2)][: self.degree + 1]
        return [(self.index((stat, x)), mb.basis._lagrange_weight(nodes, x, k)) for x in nodes]


def system(basis, gamma, nu=1.0, rho=0.0, theta=1.0):
    A = operators.drift(basis) / nu + gamma * operators.selection(basis) + rho / 2 * operators.recombination(basis)
    M, u = operators.mutation(basis)
    return (A + theta / 2 * M).tocsc(), theta / 2 * u


def steady(basis, gamma, **kw):
    A, b = system(basis, gamma, **kw)
    return spsolve(A, -b), A


if __name__ == "__main__":
    np.set_printoptions(linewidth=150)
    for gamma in [10.0, 50.0]:
        ex = np.array([exact_Hl(k, gamma) for k in range(12)])
        print(f"\ngamma = {gamma}: exact Hl_k / Hl_0, k = 0..11:\n  ", np.round(ex / ex[0], 4))
    print("\nmax relative error of Hl_0..Hl_5 at equilibrium (inf = unstable/singular)")
    for gamma in [-50.0, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0]:
        ex = np.array([exact_Hl(k, gamma) for k in range(6)])
        row = []
        for O in [10, 20, 40, 80, 160]:
            for name, basis in [("trunc", mb.Basis(O, "truncate")), ("extr", mb.Basis(O)), ("parity", ParityBasis(O))]:
                y, A = steady(basis, gamma)
                hl = np.array([y[basis.index(("Hl", k))] for k in range(6)])
                err = np.max(np.abs(hl / ex - 1))
                # rightmost eigenvalue of the Hl block (closure can create unstable modes)
                idx = [basis.index(("Hl", k)) for k in range(O + 1)]
                ev = np.linalg.eigvals(A[idx][:, idx].toarray()).real.max()
                row.append(f"{name}{O}:{err:.0e}{'!' if ev > 1e-9 else ''}")
        print(f"gamma={gamma:6}: " + " ".join(row))
    print("('!' marks a closure with an eigenvalue of positive real part: unstable)")
