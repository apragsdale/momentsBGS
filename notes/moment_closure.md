# Moment closure by extrapolation

> Convention: written when Hl and Hr were p(1-p) and q(1-q), as in
> moments++. The package now uses 2p(1-p), as in moments.LD. Relative
> errors and ratios such as Hl_k/Hl_0 are unchanged; absolute values of
> Hl and Hr quoted here are half of what the package now returns.

How momentsBGS closes the hierarchy of moment equations, why it works, where
it is weak, and how it relates to the jackknife used by moments for the SFS.

Code: `Basis.expand` (`momentsBGS/basis.py`, one population) and
`MultiBasis.expand` / `_stencil_2d` (`momentsBGS/multibasis.py`, two
populations). The numbers below were measured with the code at commit
`0fb439a`; the scripts are short and are described next to each table.

## 1. The problem

Every moment is

    m_k = E[w · P^k],    P = 1 - 2p,

for a fixed "core" w (D², D(1-2q), p(1-p), p(1-p)q(1-q), ...) and a power k
of the factor P at the selected locus. Drift lowers or keeps the power, but
selection raises it by one: the selection part of the equation for m_k is

    γ [ (w' + k/2) m_(k+1) - (k/2) m_(k-1) ]

(w' = 1 or 2 depending on the core). So the equations form an infinite
hierarchy. Keeping powers k ≤ O, the equation for m_O needs m_(O+1), and
the pi2 equations need Dr up to O+2. (Dr is kept to O+2 for that reason, so
the pi2 rows themselves need no closure.) A closure replaces the missing
moments with combinations of kept ones.

## 2. Truncation

moments++ sets m_(O+1) = m_O. The error it introduces is
m_O - m_(O+1), and it enters the equations multiplied by γ(w' + O/2). It
becomes negligible only when the moments have flattened out in k, which
under strong selection requires O ≳ 2|γ|. At γ = -200 this means
hundreds of moments per statistic.

## 3. Extrapolation

Treat m_k as a smooth function of k. Fit the polynomial of degree d
(default 4) through the top d + 1 kept moments m_O, ..., m_(O-d), and
evaluate it at O+1 or O+2. The value is a fixed linear combination of kept
moments. With Lagrange weights,

    m_(O+1) ≈ 5 m_O - 10 m_(O-1) + 10 m_(O-2) -  5 m_(O-3) +   m_(O-4)
    m_(O+2) ≈ 15 m_O - 40 m_(O-1) + 45 m_(O-2) - 24 m_(O-3) + 5 m_(O-4)

These are the rules "fifth finite difference = 0" applied once and twice.

Every operator row that refers to a moment beyond the kept range receives
these weights spread over the kept columns (`Basis.expand` is the only place
the closure enters). The system stays linear, and steady states and
integration are unchanged. Truncation is the same machinery with d = 0. At
very low order the degree is capped at O, so that only kept moments are
used.

## 4. Why it works under strong selection

    m_k = ∫ w(x) (1 - 2x)^k φ(x) dx.

For a strongly deleterious allele, φ is concentrated near x = 0, where
(1 - 2x)^k ≈ e^(-2kx). Then m_k is close to a Laplace transform of wφ at 2k,
roughly A / (k + |γ|): smooth and slowly varying in k. A degree-4
polynomial extrapolated one step has an error set by the fifth derivative,
about 5! A / (O + |γ|)^6. That is small even when O ≪ |γ|. Truncation's
error is A / (O + |γ|)^2 before the factor γ.

Equilibrium, one population, maximum relative error over DD_0, Dr_1, pi2_0,
Hl_0 and Hr (ρ = 1, θ = 0.01; reference: truncation at order 600, 300 or
200, converged to 2e-10 or better):

| γ, ν | extrapolate, O = 10 | O = 20 | O = 40 | truncate, O = 10 | O = 20 | O = 40 |
|---|---|---|---|---|---|---|
| -200, 1 | 5e-9 | 1e-8 | 2e-8 | 0.8 | 2 | 5 |
| -50, 0.05 (γν = -2.5) | 6e-6 | 1e-14 | 3e-15 | 9e-6 | 3e-14 | 0 |
| -2, 1 | 1e-6 | 7e-16 | 4e-16 | 8e-7 | 2e-16 | 0 |

Under strong selection, extrapolation at order 10 does what truncation
cannot do at order 40. Under weak effective selection both closures
converge by order 20, because the moments decay quickly in k.

### What the closure assumes about the distribution

moments' jackknife has a clear premise: the density φ is locally quadratic
in frequency. Extrapolation in k has an equally clear premise, and it is
exact rather than heuristic.

Write t = P = 1 - 2p and dμ = w φ dx, so that m_k = ∫ t^k dμ. Polynomial
extrapolation of degree d through consecutive nodes is the rule
"(d+1)-th finite difference = 0" (Section 3). The finite differences of a
moment sequence are themselves moments:

    Δ^(d+1) m_j = Σ_i (-1)^(d+1-i) C(d+1, i) m_(j+i) = ∫ t^j (t - 1)^(d+1) dμ.

Since 1 - t = 2p, the error of the closure for m_(O+1), with nodes
j = O-d, ..., O, is exactly

    error = ± E[ w · (1 - 2p)^(O-d) · (2p)^(d+1) ].

So **the extrapolation closure assumes that the weighted distribution has
negligible mass away from p = 0**. Specifically, it neglects the moment
weighted by (2p)^(d+1). Up to the factor 2^(d+1), that is the probability
that d+1 more sampled copies all carry the derived allele. The jackknife
neglects curvature of φ in the interior; this neglects mass at high derived
frequency.

The closure is exact when μ is a point mass at p = 0, or that point mass
with up to d derivatives (equivalently, m_k is a polynomial of degree ≤ d
in k). That is the limit of strong purifying selection. With φ confined to
a boundary layer of width about 1/|γ|, the neglected term is about
(d+1)!/(O + |γ|)^(d+1) relative to m. This is the regime where a local
quadratic in frequency is worst: moments needs large sample sizes for
strong selection. Truncation is the case d = 0, which neglects
E[w P^O · 2p], only one power of p, and that is why it needs O ~ 2|γ|.

**Even-odd** uses nodes spaced by 2, so its rule is a finite difference in
steps of 2, and t^2 - 1 = -4p(1 - p):

    error = ± E[ w · (1 - 2p)^j · (4p(1 - p))^(d+1) ].

It neglects mass away from **both** boundaries. It is exact for point masses
(with derivatives) at p = 0 and p = 1, which is the limit of strong
positive selection: alleles are either on their way out or on their way to
fixation. The (-1)^k component is just the mass at p = 1.

Check against the exact one-locus density (Hl, θ = 1): the formula matches
the actual error of each closure for m_(O+1):

| γ, O | extrapolate | even-odd |
|---|---|---|
| -200, 10 | 3.3e-10 | 1.1e-8 |
| -20, 10 | 9.8e-6 | 6.5e-4 |
| -20, 40 | 1.9e-7 | 8.0e-6 |
| +20, 10 | 72 | 6.5e-4 |
| +20, 40 | 17 | 8.0e-6 |
| +200, 10 | 690 | 1.1e-8 |

The even-odd errors are the same for ±γ, by the P → -P symmetry.

These numbers also separate **accuracy** from **stability**. Taken one at a
time, the even-odd closure is accurate under purifying selection (1e-8 at
γ = -200), yet the closed system fails there (Section 5, and
`positive_selection.md` Section 7). The rule constrains nothing at p = 1, so
the closed system admits a spurious mode concentrated there, and strong
selection amplifies it. The plain rule also penalises mass at p = 1, which
is right exactly when that mass is negligible. So a closure has to be
accurate for the true distribution and must not admit spurious mass where
the true distribution has none.


## 5. Where it is weak

The polynomial fit assumes m_k has no component that oscillates in k.
Alleles at high frequency (x near 1, so P near -1) contribute a term like
(-1)^k. A polynomial cannot follow an alternating sequence. For such a
component the degree-4 weights amplify the error instead of cancelling it:
their absolute values sum to 31, so the error is about 32 times the
component. The amplification is larger at higher degree.

The moments do alternate when effective selection is weak. In the
equilibria above with γν = -2.5 and -2, the fifth differences of Hl_k
alternate in sign at every k. At equilibrium this is harmless (Section 4).
It becomes costly when **strong selection acts on a state inherited from a
period of weak effective selection**. Take a single population with
γ = -50 through a bottleneck, then an expansion, then a contraction
(ν, T) = (0.05, 0.02), (5, 0.05), (0.5, 0.01). The reference is
extrapolation at order 120, which agrees with truncation at order 300 to
1e-10 or better. The maximum relative error at the end of each epoch:

| order | bottleneck (γν = -2.5) | expansion (γν = -250) | contraction (γν = -25) |
|---|---|---|---|
| 10 | 2e-7 | 2e-2 | 7e-3 |
| 20 | 2e-7 | 1e-3 | 1e-3 |
| 40 | 3e-8 | 2e-5 | 6e-5 |
| 60 | 1e-9 | 2e-7 | 3e-6 |

The bottleneck itself is easy. After it, the moments alternate in k at
every power (sign changes of the fifth differences at all k up to 55). The
expansion then applies strong selection to that state, and its closure
errors are multiplied by a large γ. The order needed with extrapolation is
therefore set by such transitions, not by |γ|: in this example O ≈ 40 for
errors below 1e-4.

Practical consequence: check convergence by repeating a calculation at a
higher order (for example O and 2O), especially for histories with
bottlenecks followed by growth.

### Alternation and amplification, for either sign of selection

Two separate effects decide whether a closure works. (Scripts:
`notes/positive_selection/alternation.py` and `mixed_closure.py`; the
amplification numbers come from perturbing the closed moment in the top
row.)

**Amplification.** In row k, selection enters with a coefficient of about
γ k/2 and drift with about k²/2. Below the crossover k ≈ |γν|, drift does
not damp errors coming down from the top of the hierarchy. So a relative
error ε in the closed moment m_(O+1) reaches the low moments as roughly
10ε to 500ε while O ≲ 1.5|γν|. Above that it is damped super-exponentially.
The behaviour is almost identical for γ = +50 and -50: amplification of Hl_0
is about 10 at O ≤ 50, 1e-3 or 1e-4 at O = 75, 1e-10 at O = 100 and 1e-30 at
O = 150.

**Accuracy of the closure.** Truncation's ε is of order 1, so it always
needs O above the crossover: O ≈ 2|γν|, whatever the sign. Extrapolation
can work far below the crossover, but only when m_k is smooth in k.

**The (-1)^k component exists for negative selection too.** Write
m_k = f0(k) + (-1)^k f1(k). It comes from alleles near p = 1, so under
purifying selection it falls off roughly like e^(-2|γ|). |f1/f0| at k = 11
at equilibrium:

| γ | Hl | DD | Dr | pi2 |
|---|---|---|---|---|
| -0.5 | 2e-2 | 9e-2 (not monotone) | 2e-1 (not monotone) | 2e-2 |
| -2 | 4e-3 | 2e-2 | 4e-2 (not monotone) | 3e-3 |
| -5 | 5e-5 | 2e-4 | 5e-4 | 4e-5 |
| -20 | 2e-7 | 1e-6 | 1e-7 | 2e-7 |
| -100 | 7e-11 | 5e-10 | 1e-10 | 7e-11 |
| +5 | 3e-1 | 9e-1 | 3 | 2e-1 |
| +50 | 8e-1 | 1 | 2e2 | 3e-1 |

At equilibrium this is harmless. Where the alternating part is sizable,
|γ| is small, so the crossover is at low order and every closure converges
quickly. Where |γ| is large, the alternating part is negligible.

It matters when the two effects combine: **strong selection acting on a
state that alternates**. Through the bottleneck history of Section 5, the
alternating part sits at high powers after the expansion: at k = 31 it
grows from about 1e-5 to 3e-3 for DD, which is exactly where the stencil
reads. That epoch is above the crossover until O ≈ 1.5|γν| = 375, which is
why extrapolation needs O ≈ 40 there. Under positive selection the
alternating part is of order 1 at all k, extrapolation loses its
advantage, and the order requirement falls back to the crossover.

**A closure that fits both parts doesn't fix this.** Fitting
poly₄(k) + (-1)^k poly₂(k) through the top 8 moments helped positive
selection only modestly:
- at γ = 20, O = 40, the error was 2e-7 (truncation: 9e-6);
- at γ = 50, O = 60, it was 3e-3 (truncation: 7e-2);
- it still needed O ≈ 1.5γ.

It made purifying selection worse:
- it was unstable at γ = -200;
- in the bottleneck history it gave 5e-3 at O = 40, against 6e-5 for
  extrapolation.

The extra freedom fits noise rather than structure when f1 is negligible.

**Rule of thumb.** O ≥ 2·max|γν| over the history is safe for any closure
and either sign. Lower orders rely on extrapolation, which is valid only
for purifying selection while the moments stay smooth in k. Check by
repeating at a higher order.

## 6. Two populations

With two populations the factor is P_0^a P_1^b. DD, Dr and the
cross-population heterozygosity Hl_0_1 (and their pi2 counterparts) keep
every (a, b) with a + b ≤ O (O + 2 for Dr). Missing moments lie just beyond
the boundary a + b = O, and are extrapolated in two dimensions:

* Fit a polynomial of total degree d (default 4) in (a, b). It is
  determined by its values on a triangular lattice
  {(x0 + i, y0 + j) : i + j ≤ d}, which has 15 points for d = 4.
* Place the lattice inside the kept triangle with its top edge on the
  boundary a + b = O, positioned so that the target, projected back along
  (-1, -1), lands on the middle of that edge.
* When that position falls halfway between lattice points, average the
  two neighbouring placements. Each reproduces degree-d polynomials, so the
  average does too, and swapping the populations swaps the two placements.
  Without this averaging, swapping population labels changed D_0 D_1 by
  about 1e-4. With it, results are identical to 1e-10.

The within-population heterozygosities Hl_0_0[a] = E[2p_0(1-p_0) P_0^a] and
Hl_1_1[b] carry one population's factor only, and use the one-dimensional
stencil of Section 3. With degree 0 (truncation), the target is moved to
the nearest boundary point(s), reducing a and b as evenly as possible and
averaging ties.

Tests: `test_2d_extrapolation_reproduces_polynomials` (exactness of the
stencils), `test_population_labels_are_interchangeable`, and
`test_order_convergence_with_migration`. In that test, with γ = -50,
ν = (2, 0.1) and asymmetric migration, order 20 agrees with order 30 to
1.5e-5.

## 7. Relation to the jackknife in moments

The two closures share the same idea: express the quantities just beyond
the truncation as fixed linear combinations of kept ones, derived by
assuming local smoothness, so that the system stays linear. Neither is a
jackknife in the statistical (resampling) sense; moments uses the name for
its sample-size closure (Jouganous et al. 2017).

| | moments jackknife (SFS) | extrapolation here |
|---|---|---|
| quantity closed | SFS entries at sample size n+1 (or n+2) | moments of power O+1, O+2 |
| assumed smooth | the density φ(x), locally quadratic in frequency | m_k as a function of the power k |
| equivalent assumption | curvature of φ beyond quadratic is negligible | E[w (1-2p)^(O-d) (2p)^(d+1)] ≈ 0: little mass away from p = 0 (even-odd: away from p = 0 and 1); see Section 4 |
| exact when | φ is quadratic near each grid point | μ is a point mass (with derivatives) at p = 0 (even-odd: at p = 0 and 1) |
| type of fit | interpolation: each new entry from about 3 neighbouring entries | extrapolation beyond the last kept moment |
| applied to | every entry of the larger sample | only the top one or two powers |

The problems are closely related. Moments of degree ≤ n at the selected
locus are exact linear functionals of the expected SFS of sample size n
(write the polynomial in the Bernstein basis). So working at order O is
like working at sample size O + 2, and both methods are rules for moving to
the next size. They differ in what they assume is smooth. Interpolating in
frequency is generally safer than extrapolating in k, but it requires an
SFS-like representation of the moments.

## 8. Open directions (untested)

* **Rational extrapolation.** Since m_k ≈ A / (k + |γ|) under strong
  selection, fitting 1/m_k, or using a Padé form, might need fewer kept
  moments. But it makes the closure nonlinear in the moments.
* **Separate even and odd fits.** Now implemented as `closure="even-odd"`
  and chosen automatically for γ > 0 (see Section 4 and
  `positive_selection.md` Section 7).
* **A jackknife-style closure.** Map the top moments to sample-size-(O+2)
  SFS entries, apply moments' jackknife in frequency, and map back.
* **Adaptive order.** Raise O automatically when consecutive orders
  disagree.

## 9. Changing the factor: (1-p)^k and p^k instead of (1-2p)^k

Scripts: `notes/closure_basis/` (`ubasis.py` for (1-p)^k, `pbasis_derived.py`
for p^k, `compare.py`). The cores are the same, so the k = 0 moments are the
same statistics in every basis, and each factor spans the same polynomials.
Only the closure changes. Rows were derived directly in the new coordinates,
and each basis reproduces the converged P-basis answer at high order where
its closure is stable.

Both factors are completely monotone in k (Hausdorff moment sequences),
and both have a clear meaning: E[w p^k] is w times the chance that k more
sampled copies all carry the derived allele. "Zero" below means
m_(O+1) = 0.

Max relative error in DD_0, Dr_0, pi2_0, Hl_0 and Hr (! = unstable):

| case | P extrapolation | (1-p)^k extrapolation | p^k zero closure |
|---|---|---|---|
| γ = -200, O = 5–10 | 3e-9 to 1e-8 | 3e-7, unstable | 3e-11 to 1e-11 |
| γ = -50, O = 10 | 5e-6 | 2e-4, unstable | 3e-12 |
| γ = -2, O = 10 | 1e-6 | 3e-5 | 7e-5 |
| bottleneck, γ = -50, O = 40 | 6e-5 | 1e34, unstable | 9e-4 |
| bottleneck, γ = -50, O = 60 | 3e-6 | 2e48, unstable | 2e-4 |
| γ = +20, O = 40 | 2e-3 (truncation: 9e-6) | 9e-4 | 1, unstable |
| γ = +100, O = 160 | 4e-6 (truncation: 6e-9) | 2e-3 | n/a (fails at O = 120) |

What this shows:

- **Smoothness in k is not what decides stability.** (1-p)^k is
  monotone and still the worst choice. Its sequences are nearly flat, since
  new mutations sit at u ≈ 1, so the closed moment is as large as the kept
  ones. The selection term then feeds that error back unchecked.
- **What matters is that the factor is small where the mass is.**
  - Under purifying selection mass is near p = 0, so
    m_(k+1)/m_k ≈ k/(2|γ|). The closed moment enters row k with a relative
    weight of about k/(2|γ|), so errors are damped instead of amplified.
    p^k with m_(O+1) = 0 is then essentially exact at O = 5–10, needs no
    extrapolation, and is always stable.
  - It loses to P extrapolation when the state is pushed away from p = 0,
    as after the bottleneck and expansion, and it fails completely under
    positive selection, where mass also sits near p = 1.
- **Positive selection has mass at both ends.** A power of a single
  frequency decays at only one end, and P^k handles the two ends as the
  smooth and (-1)^k parts. None of the one-sided factors beat P truncation
  at O ≈ 2γ.
- **An untested idea:** two families, E[w p^a] and E[w (1-p)^b] for
  a, b ≤ O/2, each closed by zero. Each family would decay at the end the
  other doesn't cover. For sweeping alleles, E[p(1-p) p^k] still decays
  only like 2γ/k², so whether this helps is an open question.
