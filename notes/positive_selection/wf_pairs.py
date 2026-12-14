"""
Wright-Fisher estimate of the infinite-sites two-locus moments, independent
of the moment equations.

Haploid Wright-Fisher with M = 2N copies. Haplotypes AB, Ab, aB, ab; allele
A (left locus, frequency p) has fitness 1 + s, and the right locus (B,
frequency q) is neutral. Per generation: selection, then recombination
(D -> D - r D), then multinomial sampling. In the diffusion limit this is
the model of momentsBGS with gamma = M s, rho = 2 M r, nu = 1.

Infinite sites. A two-locus moment E[f], with f zero whenever either locus
is monomorphic, sums f over pairs of (left site, right site) that are both
segregating. A pair starts when a mutation hits one locus while a site at
the other locus segregates, and ends when either site is lost or fixed. With
M u = theta / 2 new mutations per generation at each locus, Little's law
gives

    E[f] = (theta/2)(theta_L/2) [ G_L E_A(sum f) + G_R E_B(sum f) ]

* G_L, G_R: expected number of generations a single new left (selected) or
  right (neutral) mutation segregates; computed exactly from the WF chain.
* A: a right mutation arises while a left site segregates. The left count
  is drawn from the left site's sojourn distribution (Green's function),
  and the new right allele lands on a random chromosome.
* B: the reverse, with a neutral right site and a new left mutation.
* sum f: f summed over the generations of the pair's life.

Usage: python wf_pairs.py M gamma rho [replicates] [seed]
"""

import sys

import numpy as np
from scipy import stats


def green(M, s):
    """Expected generations spent at each count 1..M-1, from one copy."""
    i = np.arange(1, M)
    x = i * (1 + s) / (M + i * s)  # frequency after selection
    Q = stats.binom.pmf(i[None, :], M, x[:, None])  # transient part
    e1 = np.zeros(M - 1)
    e1[0] = 1.0
    return np.linalg.solve((np.eye(M - 1) - Q).T, e1)  # row vector e1 (I-Q)^-1


def simulate_pairs(counts, M, s, r, rng, max_gen=200000):
    """
    counts: (R, 4) initial haplotype counts AB, Ab, aB, ab. Returns the sum
    over each pair's life of [D(1-2q), D^2, D(1-2p)(1-2q), p(1-p)q(1-q)].
    """
    n = counts.astype(float)
    R = len(n)
    sums = np.zeros((R, 4))
    active = np.arange(R)
    w = np.array([1 + s, 1 + s, 1.0, 1.0])
    for _ in range(max_gen):
        x = n[active] / M
        p = x[:, 0] + x[:, 1]
        q = x[:, 0] + x[:, 2]
        alive = (p > 0) & (p < 1) & (q > 0) & (q < 1)
        active, x, p, q = active[alive], x[alive], p[alive], q[alive]
        if len(active) == 0:
            break
        D = x[:, 0] * x[:, 3] - x[:, 1] * x[:, 2]
        sums[active] += np.column_stack(
            [D * (1 - 2 * q), D * D, D * (1 - 2 * p) * (1 - 2 * q), p * (1 - p) * q * (1 - q)]
        )
        # next generation: selection, recombination, sampling
        x = x * w
        x /= x.sum(1, keepdims=True)
        D = x[:, 0] * x[:, 3] - x[:, 1] * x[:, 2]
        x = x + r * D[:, None] * np.array([-1.0, 1.0, 1.0, -1.0])
        x = np.clip(x, 0, 1)
        # multinomial by sequential binomials
        left = np.full(len(active), M)
        rest = np.ones(len(active))
        new = np.zeros((len(active), 4))
        for k in range(3):
            prob = np.where(rest > 0, np.clip(x[:, k] / np.maximum(rest, 1e-300), 0, 1), 0)
            new[:, k] = rng.binomial(left, prob)
            left = left - new[:, k].astype(int)
            rest = rest - x[:, k]
        new[:, 3] = left
        n[active] = new
    return sums


def estimate(M, gamma, rho, R=200000, seed=1):
    rng = np.random.default_rng(seed)
    s, r = gamma / M, rho / (2 * M)
    gL, gR = green(M, s), green(M, 0.0)
    GL, GR = gL.sum(), gR.sum()
    i = rng.choice(np.arange(1, M), size=R, p=gL / GL)  # case A: left count
    j = rng.choice(np.arange(1, M), size=R, p=gR / GR)  # case B: right count
    # case A: new right mutation on a random chromosome
    onA = rng.random(R) < i / M
    A = np.column_stack([onA, i - onA, ~onA, M - i - (~onA)]).astype(int)
    # case B: new left mutation on a random chromosome
    onB = rng.random(R) < j / M
    B = np.column_stack([onB, ~onB, j - onB, M - j - (~onB)]).astype(int)
    a = simulate_pairs(A, M, s, r, rng)
    b = simulate_pairs(B, M, s, r, rng)
    # theta = theta_L = 1
    contrib = 0.25 * np.vstack([GL * a, GR * b])  # each row: one draw of A or B
    mean = 0.25 * (GL * a.mean(0) + GR * b.mean(0))
    se = 0.25 * np.sqrt(GL**2 * a.var(0) / R + GR**2 * b.var(0) / R)
    one_locus = 0.5 * (gL * (np.arange(1, M) / M) * (1 - np.arange(1, M) / M)).sum()
    return mean, se, one_locus


if __name__ == "__main__":
    M, gamma, rho = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 200000
    seed = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    mean, se, hl = estimate(M, gamma, rho, R, seed)
    names = ["Dr_0", "DD_0", "Dr_1", "pi2_0"]
    print(f"M={M} gamma={gamma} rho={rho} R={R}  Hl_0 (exact WF) = {hl:.5f}")
    for nm, m_, e in zip(names, mean, se):
        print(f"  {nm:6s} {m_: .5e} +- {e:.1e}")
