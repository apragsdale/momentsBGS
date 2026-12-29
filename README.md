# momentsBGS

Two-locus moment equations with selection at one locus, for predicting
linked-selection effects (diversity and LD) in one or two populations, with
size changes, splits and migration. For strong purifying selection, diversity
can be computed in any number of populations.

It began as a Python reimplementation of the single-population model in
[`moments++`](https://github.com/gvbarroso/momentspp) (Barroso & Ragsdale,
[2026](https://academic.oup.com/genetics/article-abstract/233/2/iyag081/8539911)).
It uses the continuous-time, sparse-matrix approach and the parameter scalings
of [`moments.LD`](https://github.com/MomentsLD/moments).

## A note on the code and documentation

This is all clearly done in a semi-automated fashion. I (APR) used Claude-Code
(mostly Opus 5.x) to convert and extend the methods. While I made high-level
decisions, coding under the hood was left mostly to the machine. The README
(currently) is also difficult to follow due to Claude's terrible writing
style -- this will be fixed once things are more settled and tested.

## Install

```
python -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest
```

## Model

The left locus (allele frequency `p`) is under genic selection (`dp = s p(1-p)`
per generation, `s < 0` deleterious). The right locus (frequency `q`) is
neutral, which is the `moments++` convention. Selection enters through powers of
`P = 1 - 2p`, and the state vector for factor order `O` is

| moment | definition | k |
|---|---|---|
| `DD_k` | E[D² Pᵏ] | 0..`O` |
| `Dr_k` | E[D (1-2q) Pᵏ] | 0..`O`+2 |
| `pi2_k` | E[p(1-p) q(1-q) Pᵏ] | 0..`O` |
| `Hl_k` | E[2p(1-p) Pᵏ] | 0..`O` |
| `Hr` | E[2q(1-q)] | – |

The conventions follow `moments.LD`:
- `Hl` and `Hr` are heterozygosities, 2p(1-p), equal to θ at neutral
  equilibrium, so `Hr / theta` is the reduction in diversity, B;
- `DD_0`, `Dr_1` (`moments.LD`'s `Dz`), `pi2_0`, `Hl_0` and `Hr` are
  `moments.LD`'s statistics when neutral.

Note that `moments++` defines Hl and Hr as p(1-p), half the values here.

### Moment closure

The equations for the top kept powers refer to powers above them. Three
closures are available, and by default (`closure=None`) one is chosen from
the sign of γ:

- `"extrapolate"` (chosen when γ ≤ 0) estimates each such moment by polynomial
  extrapolation in k, of degree `degree=4`, through the top kept moments of the
  same statistic. This is the analogue of the jackknife in `moments`' SFS
  integration. It works because under purifying selection the derived allele
  stays rare, so the moments decay slowly and smoothly in k (about A / (k
  + |γ|)).
- `"even-odd"` (chosen when γ > 0) extrapolates through kept moments of the
  same parity as the target only (k, k−2, k−4, …). Beneficial alleles spend as
  long near fixation (P ≈ −1) as near loss, so the moments alternate in k.
  Even-odd extrapolation needs an order of about 1.5 × γ_eff (1.2 × for large
  γ, closer to 2 × for two populations at moderate γ; check by raising the
  order). With two populations it works on the four (a mod 2, b mod 2)
  sublattices.
- `"truncate"` uses the largest kept power (Pᵏ⁺¹ ≈ Pᵏ), as `moments++` does.
  It suits either sign but needs an order of about 2 × |γ_eff|.

Here γ_eff = 2N(t)s is the largest effective selection over the history.
Each extrapolating closure fails for the other sign of selection, and
passing it explicitly for that sign raises a `ClosureWarning`. A basis keeps
its closure, so `integrate` also warns if the sign of γ differs from the one
the starting statistics were computed for. With two populations whose γ
differ in sign, `"even-odd"` is chosen with a warning.

With extrapolation under purifying selection the order needed depends little on
the strength of selection. It is set by periods of weak effective selection
(|γ·ν| of order 1–10, as in bottlenecks), when the moments are less smooth in
k. An order of 20–40 is a reasonable start. Check by comparing with a higher
order.

Scaled parameters, with time in units of 2Ne generations:
`nu = N/Ne`, `gamma = 2Ne·s`, `rho = 4Ne·r`, `theta = 4Ne·u` (right locus),
`theta_left = 4Ne·u_L` (default `theta`).

## Usage

```python
import momentsBGS as mb

y = mb.steady_state(order=30, gamma=-500, rho=4.0, theta=0.01)
y = mb.integrate(y, T=0.1, nu=2.0, gamma=-500, rho=4.0, theta=0.01)
y = mb.integrate(y, T=0.1, nu=lambda t: 2.0 * 5 ** (t / 0.1), gamma=-500, rho=4.0, theta=0.01)
y["DD_0"], y["pi2_0"], y["Hr"]               # by name, or by key: y[("pi2", 3)]

# per-generation rates with a demes model (single deme)
y = mb.from_demes("model.yaml", order=30, s=-1e-3, r=1e-8, u=1.25e-8)
```

### Integration

* Constant size (`nu` a number): solved exactly. Within the epoch
  dy/dt = A y + b has constant coefficients. Appending a constant 1 to the
  state, z = [y; 1], makes it dz/dt = M z with M = [[A, b], [0, 0]], so
  z(T) = e^{MT} z₀. The mutation input b is carried in M, no equilibrium is
  needed (two populations without migration have none), and there is
  no time step. The matrix exponential is computed densely or with
  `expm_multiply`, whichever is expected to be faster for the system's size,
  sparsity and the epoch length.
* Changing size (`nu` a function of the time elapsed): Crank–Nicolson
  with adaptive steps.
  * Drift in each (small) time-step uses the harmonic-mean size over the step.
  * The error is estimated by step doubling, and the tolerance `rtol` applies
    to each step. The absolute tolerance is scaled within each statistic,
    because statistics differ by many orders of magnitude.
  * Errors accumulate, so the final error may be about 1–20× `rtol`. The default
    `rtol = 1e-5` gave errors below 1e-4 in tests.
  * The step may shrink to 2⁻³⁰ of its maximum. If it reaches that minimum
    without meeting the tolerance, `integrate` raises an error rather than
    accepting the step.
  * Take care when measuring background selection this way. A single
    selected site lowers diversity only very slightly, and the integration
    error can be larger than that. In one example, a population that grew
    fivefold with `theta_left=0.001`, the estimate of −log(B) was 5% too low
    at γ = −100 and less than half the true value at γ = −1000. The fix is to
    run with `theta_left=1`, which makes the effect large enough to measure,
    and then multiply log(B) by your actual `theta_left`. This works because
    log(B) is almost exactly proportional to `theta_left`.

`from_demes` uses the exact solution for constant-size epochs and adaptive
steps for exponential or linear ones.

## Two populations with migration

`momentsBGS.multipop` has the same interface as the single-population
functions: `steady_state`, `integrate` and `generator` take the same arguments
plus `npops` (default 2) and the migration matrix `m`, and `MultiBasis` and
`MultiStats` work like `Basis` and `Stats` (iterate for keys, `index(key or
name)`, `expand(key)`, `stats[name or key]`). `split` and `marginal` convert
between one and two populations. Its equations are not written out by hand.
`diffusion.py` holds the generator in coordinates P = 1-2p, Q = 1-2q and D.
Each row is that generator applied to the moment's polynomial, decomposed back
onto the basis (`multibasis.py`). With one population this reproduces
`operators.py` exactly.

```python
import momentsBGS as mb
from momentsBGS import multipop

y = mb.steady_state(20, gamma=-50, rho=1.0, theta=0.001)
y = multipop.split(y)                       # two identical copies
y = multipop.integrate(
    y, 0.2,
    nu=[2.0, 0.1],                          # per population; numbers or nu(t)
    gamma=-50,                              # one value, or one per population
    rho=1.0, theta=0.001,
    m=[[0, 2.0], [0.5, 0]],                 # m[i][j] = 2 Ne m_ij, from j into i
)
multipop.marginal(y, 1)["DD_0"]             # one population's moments, as Stats
v = y.basis.vars
y.expectation(v.D[0] * v.D[1])              # any polynomial in P, Q, D
```

`basis.vars` and `expectation` exist only for `MultiBasis` and `MultiStats`.
For one population, `multipop.steady_state(order, npops=1, ...)` gives the
same moments as `mb.steady_state`, with these available, but is slower to
build.

**Avoid `multipop.steady_state` with migration and strong purifying selection.**
Unless the order is larger than about |γ|, its results can be badly wrong, and
raising the order can make them worse before they improve. Nothing warns you
when this happens. Instead, start from a single population, `split` it, and
`integrate` with migration for long enough to reach equilibrium, as this is
accurate even at low order. For example, with γ = −100, a split followed by
`T=200` gives the correct equilibrium at order 20.

The basis follows `moments.LD` and `moments++`. Populations are 0 and 1, and
the factor is P^m = P_0^a P_1^b with P_i = 1 - 2p_i. Heterozygosities are
H_ij = p_i(1-p_j) + p_j(1-p_i) at the left locus, and the same in q at
the right locus:

| moment | definition | kept |
|---|---|---|
| `DD_i_j[a,b]` | E[D_i D_j P^m] | a+b ≤ O |
| `Dr_i_k[a,b]` | E[D_i (1-2q_k) P^m] | a+b ≤ O+2 |
| `pi2_i_j_k_l[...]`, `pi2d_k_l` | the Hl moment (or `dl`) times the right-locus H_kl, divided by 4 | as Hl |
| `Hl_0_1[a,b]` | E[(p_0(1-p_1) + p_1(1-p_0)) P^m] | a+b ≤ O |
| `Hl_0_0[a]`, `Hl_1_1[b]` | E[2p_0(1-p_0) P_0^a], E[2p_1(1-p_1) P_1^b] | a, b ≤ O |
| `dl` | E[p_1 - p_0] | — |
| `Hr_k_l` | E[q_k(1-q_l) + q_l(1-q_k)] | — |

At factor degree zero these are `moments.LD`'s statistics (two-population
`Dz_i_j_k` is `Dr_i_k` with factor P_j). The one addition is `dl`. The moments
`DD_0_0[k,0]`, `Dr_0_0[k,0]` and `pi2_0_0_0_0[k]` are the `moments++`
moments of population 0, and `Hl_0_0[k]` is twice `moments++`'s.

Why the left locus has this shape:
- Not every factor on every H: The three left heterozygosities cannot
  all carry every factor, because P_1 H_00 − (P_0+P_1) H_01 + P_0 H_11 = 0
  would make the moments linearly dependent. The within-population ones carry
  only their own population's factor; moments such as E[H_00 P_1] are
  combinations of kept moments.
- Why `dl` is needed: Under infinite sites, only polynomials that vanish
  where the left locus is monomorphic in both populations have finite
  expectations. The H families span all of them up to degree O+2 except one
  direction, which `dl` supplies. It is zero under neutrality after a split,
  which is why `moments.LD` does not need it.
- What is left out: Polynomials odd in the right locus (q → 1-q) get no
  mutational input and are left out, as in `moments.LD`.

The closure extrapolates `DD`, `Dr` and `Hl_0_1` (and their pi2
counterparts) with a total-degree-4 polynomial in (a, b). It fits a triangle
of kept moments along the boundary a + b = O, and averages the two
placements when the target lies between them, so the populations are
treated symmetrically. `Hl_0_0` and `Hl_1_1` use the 1-D stencil of the
single-population model. At order 20 the system has 2,896 moments, its operators
are built in about 1 s, and an exact epoch of length 0.2 takes about 0.1 s
(`expm_multiply`).

## Strong selection: classic BGS

`momentsBGS.classic` computes diversity in the strong-selection limit, for any
number of populations. It follows Nordborg (1997), tracing lineages back in
time as they move between the wild-type and deleterious backgrounds, and
ignores drift of the deleterious allele. There is no moment closure, and so no
order to choose.

```python
from momentsBGS import classic

y = classic.steady_state(gamma=-200, rho=1.0, theta=0.001)
y = classic.split(y)                        # the new population is numbered last
y = classic.integrate(
    y, 0.2,
    nu=[1.0, 0.5],                          # per population; numbers or nu(t)
    gamma=[-100, -300],                     # one value, or one per population
    rho=1.0, theta=0.001,
    m=[[0, 2.0], [1.0, 0]],                 # as in multipop
)
y["Hr_0_1"]                                 # diversity with BGS
y.Hr_neutral["Hr_0_1"]                      # and without
y.log_B["Hr_0_1"]                           # log of their ratio
```

`gamma` must be given in every call, and must be negative. As in `multipop`,
the rates may differ between calls. The equations are at the top of
`classic.py`.

Which to use depends on |γ|ν = 2N|s|, at its smallest over the history:

| \|γ\|ν | use |
|---|---|
| below about 100 | the moment equations, as drift of the deleterious allele matters (`classic` warns below 10) |
| 100 to 10⁴ | either: they differ by about 1% at 100 and 0.1% at 1000. `classic` is simpler if ν changes continuously |
| above 10⁴ | `classic`, as rounding error starts to matter in the moment equations |

Use the moment equations for positive selection or for LD statistics, and
`classic` for more than two populations.

## Verification

* `tests/test_symbolic.py` derives the Itô generator of the two-locus
  Wright–Fisher diffusion symbolically in haplotype-frequency space. It checks
  every drift, selection and recombination row against that generator.
* `tests/test_cpp_reference.py` compares the operators entry by entry with
  `moments++` output at order 100 (fixtures built by
  `tools/convert_cpp_reference.py`). It also checks that a continuous-time
  solve of the `moments++` operators reproduces the `moments++` solution.
* `tests/test_numerics.py` matches `moments.LD` exactly under neutrality, for
  both the steady state and integration. It also checks fixed points,
  relaxation to a new equilibrium, order convergence and the `demes` interface.
* `tests/test_classic.py` compares `classic` with the moment equations for one
  and two populations, and with Nordborg's structured coalescent for up to
  three.
