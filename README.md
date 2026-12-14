# momentsBGS

Two-locus moment equations with selection at one locus, for predicting
linked-selection effects (diversity and LD) under arbitrary single-population
size histories.

This is a Python reimplementation of the single-population model in
[moments++](https://github.com/gvbarroso/momentspp) (Barroso & Ragsdale,
[2025](https://www.biorxiv.org/content/10.1101/2025.02.19.639084v1)). It
uses the continuous-time, sparse-matrix approach and the parameter scalings of
[moments.LD](https://github.com/MomentsLD/moments).

## Install

```
python -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/python -m pytest
```

## Model

The **left** locus (allele frequency `p`) is under genic selection
(`dp = s p(1-p)` per generation, `s < 0` deleterious). The **right** locus
(frequency `q`) is neutral, which is the moments++ convention. Selection
enters through powers of `P = 1 - 2p`, and the state vector for factor order
`O` is

| moment | definition | k |
|---|---|---|
| `DD_k` | E[D² Pᵏ] | 0..O |
| `Dr_k` | E[D (1-2q) Pᵏ] | 0..O+2 |
| `Hl_k` | E[2p(1-p) Pᵏ] | 0..O |
| `Hr` | E[2q(1-q)] | – |
| `pi2_k` | E[p(1-p) q(1-q) Pᵏ] | 0..O |

The conventions follow moments.LD:
- `Hl` and `Hr` are heterozygosities, 2p(1-p), equal to θ at neutral
  equilibrium, so `Hr / theta` is the reduction in diversity, B;
- `pi2` has no factor of 4, so r² = `DD / pi2`;
- `DD_0`, `Dr_1` (moments.LD's `Dz`), `pi2_0`, `Hl_0` and `Hr` are
  moments.LD's statistics when neutral.

moments++ defines Hl and Hr as p(1-p), half the values here.

### Moment closure

The equations for the top kept powers refer to powers above them. Three
closures are available, and by default (`closure=None`) one is chosen from
the sign of γ:

- `"extrapolate"` (chosen when γ ≤ 0) estimates each such moment by
  polynomial extrapolation in k, of degree `degree=4`, through the top kept
  moments of the same statistic. This is the analogue of the jackknife in
  moments' SFS integration. It works because under purifying selection the
  derived allele stays rare, so the moments decay slowly and smoothly in k
  (about A / (k + |γ|)).
- `"even-odd"` (chosen when γ > 0) extrapolates through kept moments of
  the same parity as the target only (k, k−2, k−4, …). Beneficial alleles
  spend as long near fixation (P ≈ −1) as near loss, so the moments
  alternate in k. The even and odd powers are each smooth, but plain
  extrapolation can't follow the two together. Even-odd extrapolation needs
  an order of about 1.5 × γ_eff (1.2 × for large γ, closer to 2 × for two
  populations at moderate γ; check by raising the order). With two populations it works on the four
  (a mod 2, b mod 2) sublattices.
- `"truncate"` uses the largest kept power (Pᵏ⁺¹ ≈ Pᵏ), as moments++ does.
  It suits either sign but needs an order of about 2 × |γ_eff|.

Here γ_eff = 2N(t)s is the largest effective selection over the history.
Each extrapolating closure fails for the other sign of selection, and
passing it explicitly for that sign raises a `ClosureWarning`. A basis keeps
its closure, so `integrate` also warns if the sign of γ differs from the one
the starting statistics were computed for. With two populations whose γ
differ in sign, `"even-odd"` is chosen with a warning. See
`notes/positive_selection.md` for the measurements.

Relative error of DD, Dz, pi2, Hl and Hr, compared with converged solutions:

| case | truncation | extrapolation | even-odd |
|---|---|---|---|
| equilibrium, γ = −1000, order 5 | 10% (converges near order 1600) | 1e-10 | |
| equilibrium, γ = −200, order 10 | 80% | 5e-9 | unstable |
| bottleneck then 100× expansion, γ = −50, order 40 | 40% | 6e-5 | 200% |
| equilibrium, γ = +50, order 60 | 7% | unstable | 1e-5 |
| equilibrium, γ = +100, order 120 | 2% | unstable | 2e-7 |

With extrapolation under purifying selection the order needed depends
little on the strength of selection. It is set by periods of weak effective selection (|γ·ν| of order
1–10, as in bottlenecks), when the moments are less smooth in k. An order of
20–40 is a reasonable start. Check by comparing with a higher order.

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

* **Constant size** (`nu` a number): solved exactly. Within the epoch
  dy/dt = A y + b has constant coefficients, so
  y(T) = y* + e^{AT}(y₀ − y*), where y* is the epoch's equilibrium. There is
  no time step, and the cost does not depend on T. The dense matrix
  exponential suits the small systems that extrapolation allows. For large
  truncated systems use `method="cn"` with a fixed `dt`.
* **Changing size** (`nu` a function of the time elapsed): Crank–Nicolson
  with adaptive steps, following moments.
  * Drift in each step uses the harmonic-mean size over the step.
  * The error is estimated by step doubling, and the tolerance `rtol` applies
    to each step. The absolute tolerance is scaled within each statistic,
    because statistics differ by many orders of magnitude.
  * Errors accumulate, so the final error is about 1–20× `rtol`. The default
    `rtol = 1e-5` gave errors below 1e-4 in tests.
  * The step may shrink to 2⁻³⁰ of its maximum. If it reaches that minimum
    without meeting the tolerance, `integrate` raises an error rather than
    accepting the step.

`from_demes` uses the exact solution for constant-size epochs and adaptive
steps for exponential or linear ones.

## Two populations with migration

`momentsBGS.multipop` has the same interface as the single-population
functions: `steady_state`, `integrate` and `generator` take the same
arguments plus `npops` (default 2) and the migration matrix `m`, and
`MultiBasis` and `MultiStats` work like `Basis` and `Stats` (iterate for
keys, `index(key or name)`, `expand(key)`, `stats[name or key]`).
`split` and `marginal` convert between one and two populations. Its
equations are not
written out by hand. `diffusion.py` holds the generator in coordinates
P = 1-2p, Q = 1-2q and D. Each row is that generator applied to the moment's
polynomial, decomposed back onto the basis (`multibasis.py`). With one
population this reproduces `operators.py` exactly.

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

The basis follows moments.LD and moments++. Populations are 0 and 1, and
the factor is P^m = P_0^a P_1^b with P_i = 1 - 2p_i. Heterozygosities are
H_ij = (p_i(1-p_j) + p_j(1-p_i))/2 at the left locus, and the same in q at
the right locus:

| moment | definition | kept |
|---|---|---|
| `DD_i_j[a,b]` | E[D_i D_j P^m] | a+b ≤ O |
| `Dr_i_k[a,b]` | E[D_i (1-2q_k) P^m] | a+b ≤ O+2 |
| `Hl_0_1[a,b]` | E[(p_0(1-p_1) + p_1(1-p_0)) P^m] | a+b ≤ O |
| `Hl_0_0[a]`, `Hl_1_1[b]` | E[2p_0(1-p_0) P_0^a], E[2p_1(1-p_1) P_1^b] | a, b ≤ O |
| `dl` | E[p_1 - p_0] | — |
| `Hr_k_l` | E[q_k(1-q_l) + q_l(1-q_k)] | — |
| `pi2_i_j_k_l[...]`, `pi2d_k_l` | the Hl moment (or `dl`) times the right-locus H_kl, divided by 4 | as Hl |

At factor degree zero these are moments.LD's statistics (two-population
`Dz_i_j_k` is `Dr_i_k` with factor P_j). The one addition is `dl`. The moments
`DD_0_0[k,0]`, `Dr_0_0[k,0]` and `pi2_0_0_0_0[k]` are the moments++
moments of population 0, and `Hl_0_0[k]` is twice moments++'s.

Why the left locus has this shape:
- **Not every factor on every H.** The three left heterozygosities cannot
  all carry every factor, because P_1 H_00 − (P_0+P_1) H_01 + P_0 H_11 = 0
  would make the moments linearly dependent. The within-population ones carry
  only their own population's factor; moments such as E[H_00 P_1] are
  combinations of kept moments.
- **Why `dl` is needed.** Under infinite sites, only polynomials that vanish
  where the left locus is monomorphic in both populations have finite
  expectations. The H families span all of them up to degree O+2 except one
  direction, which `dl` supplies. It is zero under neutrality after a split,
  which is why moments.LD does not need it.
- **What is left out.** Polynomials odd in the right locus (q → 1-q) get no
  mutational input and are left out, as in moments.LD.

The closure extrapolates `DD`, `Dr` and `Hl_0_1` (and their pi2
counterparts) with a total-degree-4 polynomial in (a, b). It fits a triangle
of kept moments along the boundary a + b = O, and averages the two
placements when the target lies between them, so the populations are
treated symmetrically. `Hl_0_0` and `Hl_1_1` use the 1-D stencil of the
single-population model. At order 20 the system has 2,896 moments, its operators
are built in about 1 s, and an exact epoch takes about 1 s
(`expm_multiply`).

Checks (`tests/test_multipop.py`, `tests/test_diffusion.py`):

* every generator term against the haplotype-space diffusion for two
  populations, with migration (sympy);
* neutral two-population moments with asymmetric migration against
  moments.LD (agreement 1e-5, the limit of moments.LD's time steps;
  heterozygosity to 1e-10);
* the selected locus, with selection and migration, against the moments 2-D
  SFS. The error shrinks as the sample size grows: 5e-4 at n = 80. The
  one-population version agrees to 1e-5 at n = 320;
* with no migration, each population matches the single-population model to
  1e-14;
* swapping population labels gives identical results;
* order convergence under migration and selection: order 20 against order 30
  agree to 1.5e-5 at γ = -50.

## Verification

* `tests/test_symbolic.py` derives the Itô generator of the two-locus
  Wright–Fisher diffusion symbolically in haplotype-frequency space. It checks
  every drift, selection and recombination row against that generator.
* `tests/test_cpp_reference.py` compares the operators entry by entry with
  moments++ output at order 100 (fixtures built by
  `tools/convert_cpp_reference.py`). It also checks that a continuous-time
  solve of the moments++ operators reproduces the moments++ solution.
* `tests/test_numerics.py` matches moments.LD exactly under neutrality, for
  both the steady state and integration. It also checks fixed points,
  relaxation to a new equilibrium, order convergence and the demes interface.

## Differences from moments++

1. **pi2 drift equations (k ≥ 1).** For `pi2_k`, moments++ couples to
   `pi2_{k-1}` with coefficient k(k-1)/2 and to `Dr_{k-1}` with -k/4. The
   generator gives `pi2_{k-2}` and -k/2 (`Drift.cpp`, branch
   `countLeft == 2 && countRight == 2`). Neutral results are unchanged.
   With selection, at converged order, the correction changes DD by up to
   ~7%, pi2 by ~3% and σd² by ~4% for |2Ns| ≈ 1–5. It changes them by
   < 0.2% for |2Ns| ≥ 20 and is negligible for strong selection. One-locus
   statistics (`Hl`, `Hr`) are essentially unaffected.
2. **Closure at the top order.** The selection rows `Dr_O`, `Dr_{O+1}` and
   `pi2_O` are truncated here by the same rule as every other row. moments++
   truncates them differently. This only matters when the order is not
   converged.
3. **Left-locus mutation into pi2.** New two-locus polymorphism from a
   left-locus mutation uses `theta_left`. moments++ uses the right-locus rate
   there, which matters only when `left_factor != 1`.
4. **Continuous time.** The generator is the sum of the operators, rather
   than the per-generation product `D·U·R·S`. The two agree to about 1e-4 in
   the tested cases.

## Roadmap

* Two populations: a demes interface for splits and migration, and
  accuracy studies of the 2-D closure across γ, ν and m (in particular when
  effective selection differs strongly between the populations).
* Faster operator assembly if larger orders are needed (rows are currently
  derived in pure Python).
* Inference (`scipy.optimize`, as in `moments.LD.Inference`).
