"""
How large is the (-1)^k part of the moments under negative selection?

Write m_k = f0(k) + (-1)^k f1(k) with f0, f1 smooth. The even powers give
f0 + f1 and the odd powers f0 - f1, so interpolating the even branch to an
odd k and subtracting the actual value gives 2 f1(k). Reported: |f1| / |f0|
at k = 10 and 30, and whether m_k is monotone in k over k <= 40.
"""
import numpy as np

import momentsBGS as mb


def alternating_ratio(m, k):
    even = np.arange(k - 5, k + 6, 2)  # even neighbours of odd k (k odd)
    coef = np.polyfit(even, m[even], 4)
    branch_even = np.polyval(coef, k)  # f0 + f1 at k
    f1 = (branch_even - m[k]) / 2
    f0 = (branch_even + m[k]) / 2
    return abs(f1 / f0)


def report(label, y, stats=("Hl", "DD", "Dr", "pi2")):
    out = []
    for s in stats:
        m = np.array([y[(s, k)] for k in range(45)])
        mono = np.all(np.diff(m[:41]) < 0) or np.all(np.diff(m[:41]) > 0)
        out.append(f"{s}: {alternating_ratio(m, 11):.0e}/{alternating_ratio(m, 31):.0e}{'' if mono else ' non-monotone'}")
    print(f"  {label:38s}" + "   ".join(out))


if __name__ == "__main__":
    kw = dict(rho=1.0, theta=0.01)
    print("|f1/f0| at k = 11 / 31 (equilibrium, truncation at high order)")
    for g in [-0.5, -2.0, -5.0, -20.0, -100.0, 5.0, 50.0]:
        y = mb.steady_state(max(120, int(4 * abs(g))), gamma=g, closure="truncate", **kw)
        report(f"gamma={g}", y)
    print("through a bottleneck (gamma=-50): (nu, T) = (0.05, 0.02), (5, 0.05), (0.5, 0.01)")
    y = mb.steady_state(150, gamma=-50.0, closure="truncate", **kw)
    for nu, T in [(0.05, 0.02), (5.0, 0.05), (0.5, 0.01)]:
        y = mb.integrate(y, T, nu=nu, gamma=-50.0, **kw)
        report(f"  end of nu={nu} epoch", y)
