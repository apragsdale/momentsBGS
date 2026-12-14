# Positive selection in the moments++ framework

> Convention: written when Hl and Hr were p(1-p) and q(1-q), as in
> moments++. The package now uses 2p(1-p), as in moments.LD. Relative
> errors and ratios such as Hl_k/Hl_0 are unchanged; absolute values of
> Hl and Hr quoted here are half of what the package now returns.

Can the two-locus moment system be used for beneficial mutations, for
example to study how recurrent sweeps shape linked neutral diversity? How
strong can selection be, what does it predict, and where does it break?

Scripts are in `notes/positive_selection/`:
- `one_locus.py`: the selected locus against its exact equilibrium density;
- `wf_pairs.py`: an independent Wright–Fisher estimate of the two-locus
  moments;
- `analysis.py`: the remaining tables, in about a second.

Numbers are for one population at equilibrium unless stated otherwise.
Throughout, γ = 2Ne·s > 0 means beneficial and ρ = 4Ne·r.

## Short answer

The equations need no change: nothing in their derivation assumes s < 0,
and with γ > 0 they agree with Wright–Fisher simulations up to γ = 100
(Section 2). But they are not usable out of the box with the current
defaults:

1. **Closure.** Use `closure="truncate"` and order O ≳ 2·max(γν) over the
   history. The default extrapolation closure is *worse* than truncation
   for positive selection. Below the needed order the system is often
   unstable, and `steady_state` returns a meaningless answer without any
   warning.
2. **θ_L must be small.** The sweep rate λ = θ_L·γ (fixations per 2Ne
   generations, per class of selected sites) has to be well below 1. The
   model then reproduces the classic recurrent-sweep result. It becomes
   inaccurate at λ ≈ 1 and unstable at λ ≳ 10.
3. **Scope.** The model covers genic selection only, new mutations under
   infinite sites, one selected site class per pair (so no interference
   between sweeps), and the diffusion limit.

## 1. Is the derivation sign-dependent?

No. γ enters the operators only as a multiplier of the selection operator,
which is the generator applied to each moment. The rows were checked
symbolically for an arbitrary s, and nothing in their derivation uses its
sign. The parts that might look sign-dependent are fine as well:

- **Fixations.** Every moment's core (p(1−p), D, and their products)
  vanishes at p = 1 as well as p = 0. Substituted sites therefore drop out,
  just as lost sites do, and nothing accumulates. The one-locus moments
  match the exact infinite-sites density φ(x) ∝ (1 − e^(−2γ(1−x))) /
  (x(1−x)(1 − e^(−2γ))) to machine precision once the order is high enough
  (Section 3).
- **Mutation.** New alleles enter at p = 0 (P = 1) whatever their effect.

## 2. Validation against Wright–Fisher simulations

`wf_pairs.py` simulates haploid Wright–Fisher with M = 2N copies:
selection, then recombination, then multinomial sampling. Under infinite
sites, a two-locus moment E[f] is the sum of f over pairs of segregating
sites. A pair starts when a mutation hits one locus while a site at the
other locus is segregating. By Little's law,

  E[f] = (θ/2)(θ_L/2)·[G_L·E_A(Σf) + G_R·E_B(Σf)]

where:
- G is a new mutation's expected sojourn time (exact, from the chain);
- the starting frequency of the segregating site is drawn from its exact
  sojourn distribution;
- Σf is f summed over the pair's lifetime.

This is the leading order in θ·θ_L, and it uses nothing from the moment
equations.

Model values are per unit θ·θ_L at θ_L → 0. Simulation values are ±1 SE,
with 0.4–1 million pairs of each kind:

| γ, ρ (M) | | Dr₀ = E[D(1−2q)] | DD₀ | Dr₁ (Dz) | pi2₀ |
|---|---|---|---|---|---|
| +2, 2 (1000) | model | −0.0658 | 0.1000 | 0.0684 | 0.409 |
| | WF | −0.0706 ± 0.0062 | 0.0975 ± 0.0030 | 0.0648 ± 0.0033 | 0.397 ± 0.007 |
| +5, 2 (1000) | model | −0.158 | 0.1065 | 0.0864 | 0.448 |
| | WF | −0.165 ± 0.006 | 0.1059 ± 0.0025 | 0.0836 ± 0.0033 | 0.448 ± 0.006 |
| +20, 2 (1000) | model | −0.322 | 0.0930 | 0.1217 | 0.409 |
| | WF | −0.319 ± 0.004 | 0.0934 ± 0.0012 | 0.1240 ± 0.0022 | 0.405 ± 0.003 |
| +20, 2 (4000) | WF | −0.314 ± 0.013 | 0.0923 ± 0.0042 | 0.117 ± 0.008 | 0.406 ± 0.011 |
| +20, 20 (1000) | model | −0.0586 | 0.0250 | 0.0120 | 0.469 |
| | WF | −0.0561 ± 0.0018 | 0.0244 ± 0.0003 | 0.0126 ± 0.0008 | 0.456 ± 0.004 |
| +100, 10 (2000) | model | −0.321 | 0.0634 | 0.1011 | 0.392 |
| | WF | −0.310 ± 0.003 | 0.0603 ± 0.0009 | 0.0950 ± 0.0017 | 0.378 ± 0.003 |
| +100, 50 (2000) | model | −0.0850 | 0.0193 | 0.0147 | 0.464 |
| | WF | −0.0809 ± 0.0019 | 0.0183 ± 0.0003 | 0.0133 ± 0.0007 | 0.448 ± 0.004 |
| −20, 2 (1000) | model | 5.5e-4 | 3.17e-4 | 5.3e-4 | 0.01252 |
| | WF | 5.0e-4 ± 1.8e-4 | 3.08e-4 ± 0.10e-4 | 4.9e-4 ± 1.6e-4 | 0.01243 ± 0.00013 |
| −50, 2 (1000) | model | 9.5e-5 | 5.04e-5 | 9.3e-5 | 0.00500 |
| | WF | 1.9e-4 ± 0.5e-4 | 5.51e-5 ± 0.15e-5 | 1.8e-4 ± 0.5e-4 | 0.00503 ± 0.00004 |

How to read the differences:
- **γ ≤ 20 and ρ = 2:** agreement is within the simulation error.
- **γ = +100:** the model is about 4% high across the board. That matches
  the simulation's own one-locus Hl₀, which is 4% below the exact diffusion
  value (0.955 against 0.995) because s = 0.05 is not small. Rescaling by
  that ratio brings everything within 1%.
- **ρ = 20 with M = 1000:** pi2 is about 3% high, for γ = −20 as well as
  +20. This is probably the discrete recombination step (r = 0.01).
- **Not explained:** DD₀ at γ = −50 is 9% (3 SE) below the simulation. I
  haven't tracked this down; it is purifying selection, so it doesn't bear
  on the question here.

The simulation also runs neutral as a sanity check, and agrees within
error.

## 3. Hang-up 1: closure and order

**The moments alternate in k.** Under strong positive selection, an allele
spends about as long near p = 1 (on its way to fixation) as near p = 0. In
P = 1−2p, mass near P = −1 gives a (−1)ᵏ component. P → −P together with
γ → −γ is a symmetry of drift and selection: sweeping alleles are the
mirror image of alleles being lost. The exact moments at γ = 50 are
Hlₖ/Hl₀ = 1, 0.010, 0.33, 0.0095, 0.19, 0.0092, …

**Consequences, from `one_locus.py`** (relative error of Hl₀..Hl₅ against
the exact density):
- **Truncation** converges once O ≈ 1.5–2γ. At γ = 50 the error is 4e-5
  at O = 80; at γ = 100 it is 1e-8 at O = 160.
- **Extrapolation, the default,** does worse than truncation, for example
  2e-2 against 4e-5 at γ = 50, O = 80. It assumes m_k is smooth in k, which
  an alternating sequence is not.
- **Parity-split extrapolation** fits even and odd powers separately. It
  converges at about half the order (5e-4 at γ = 50, O = 40). But it fails
  badly for negative selection at low order, so it is not a drop-in
  default.
- **Below the threshold** the closed system typically has eigenvalues with
  positive real part. Integration grows without bound, and the steady-state
  solve returns a finite but meaningless vector.

The full two-locus system behaves the same way. Errors in Dr₀ against
order 4γν:

| γ, ν (γν) | O = 0.5γν | O = γν | O = 1.5γν | O = 2γν |
|---|---|---|---|---|
| 20, 1 (20) | 2, unstable | 1 | 5e-3 | 6e-6 |
| 50, 1 (50) | 0.8, unstable | 1, unstable | 3e-5 | 4e-12 |
| 100, 1 (100) | 1, unstable | 0.9, unstable | 3e-7 | 4e-13 |
| 20, 5 (100) | 1, unstable | 1 | 2e-7 | 2e-13 |

**What sets the order is γν = 2N(t)s**, selection relative to drift at
that time, not γ alone. An expansion therefore raises the order needed.
In one test, a short epoch at ν = 5 (T = 0.05) still came out right at
O = 40, but only because the unstable mode (growth rate about +10) had too
little time to grow. That is not a safe margin.

**Cost.** For one population the system has 4O+7 moments, so O = 2γν is
cheap for steady states even at γν = 500 (4,487 moments, 0.1 s).
Integration gets stiff as O grows, since drift eigenvalues scale as O²/ν.
For two populations the families are 2-D, about O²/2 moments each, so
γν ≈ 50–100 (O = 100–200) is the practical limit with the current
pure-Python assembly.

## 4. Hang-up 2: θ_L and the feedback through Hr

The right-locus diversity Hr feeds back into the two-locus moments:
left-locus mutations arising on segregating right sites enter pi2 at rate
(θ_L/2)·Hr, and Hr is itself reduced by hitchhiking. For purifying
selection this hardly matters, because the per-site effect is
−θ_L/(2|γ|). For positive selection the per-site effect is about −γ·θ_L,
so θ_L has to be small.

At γ = 20, ρ = 2 (c = 0.64), here is Hr/(θ/2) against the recurrent-sweep
formula 1/(1 + λc), with λ = θ_L·γ:

| λ | 0.02 | 0.2 | 1 | 2 | 6 | 20 |
|---|---|---|---|---|---|---|
| model | 0.987 | 0.885 | 0.593 | 0.405 | 0.139 | −0.020, unstable |
| 1/(1+λc) | 0.987 | 0.886 | 0.609 | 0.437 | 0.206 | 0.072 |

So the linear moment system does capture the nonlinear saturation of
recurrent sweeps while they rarely overlap. It fails once several sweeps
from the same site class run at once, which is interference between
selected sites that a two-locus system cannot represent. The instability
threshold is λ ≈ 10–50, depending on γ and ρ.

In practice, θ_L should be the rate for a site or a small window. To
combine many selected sites, add up their per-site effects outside the
model, for example as coalescence rates, 1/(1 + Σλᵢcᵢ). Don't push θ_L up
inside one system. The comparison in Section 2 was first done at θ_L = 1
and disagreed by 10×: λ = 20 there.

## 5. Outcomes

**Hitchhiking per fixation.** Here δ = γ·Dr₀/(θ/2) is the per-site change in
linked diversity per unit θ_L. Dividing by the fixation rate
γ/(1 − e^(−2γ)) gives the reduction per fixation, c. The model's c is shown
next to the crude deterministic approximation (2γ)^(−ρ/γ):

| ρ/γ | 0 | 0.05 | 0.2 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|---|
| γ = 5 | 0.59 / 1 | 0.54 / 0.89 | 0.42 / 0.63 | 0.28 / 0.32 | 0.16 / 0.10 | 0.074 / 0.010 |
| γ = 20 | 0.84 / 1 | 0.73 / 0.83 | 0.50 / 0.48 | 0.27 / 0.16 | 0.12 / 0.025 | 0.039 / 0.001 |
| γ = 100 | 0.95 / 1 | 0.78 / 0.77 | 0.45 / 0.35 | 0.17 / 0.071 | 0.051 / 0.005 | 0.011 / 0.0001 |
| γ = 500 | 0.99 / 1 | 0.75 / 0.71 | 0.35 / 0.25 | 0.090 / 0.032 | 0.017 / 0.001 | 0.003 / 0 |

- With complete linkage, c approaches 1 (a complete sweep) as γ grows. For
  weak selection it is lower, because drift during the sweep matters and
  some beneficial alleles that are eventually lost still drag variation.
- At larger ρ/γ the model's c is much larger than the deterministic
  formula, by 10× or more at ρ/γ = 1–2. The simulation confirms the model at
  ρ/γ = 0.5 and 1 (Section 2). δ also includes partial hitchhiking by
  alleles that are later lost, which the per-fixation formula ignores.

**LD between the selected site and linked neutral sites.** σd² = DD₀/pi2₀
and Dz/pi2 = Dr₁/pi2₀, by γ:

| ρ | γ = −100 | −20 | 0 | +20 | +100 |
|---|---|---|---|---|---|
| 0 | 0.005 / 0.010 | 0.027 / 0.046 | 0.455 / 0.364 | 0.298 / 0.436 | 0.261 / 0.481 |
| 2 | 0.005 / 0.010 | 0.025 / 0.042 | 0.231 / 0.154 | 0.227 / 0.297 | 0.235 / 0.422 |
| 20 | 0.005 / 0.008 | 0.017 / 0.021 | 0.044 / 0.012 | 0.053 / 0.026 | 0.107 / 0.146 |
| 100 | 0.003 / 0.004 | 0.007 / 0.004 | 0.010 / 0.001 | 0.010 / 0.000 | 0.015 / 0.003 |

- **Purifying selection** suppresses σd² between the selected and the
  neutral site by 1–2 orders of magnitude.
- **Positive selection** leaves σd² near neutral at tight linkage. It
  raises σd² at ρ ~ γ/5 (2.4× at γ = 100, ρ = 20), so LD extends over a
  distance that scales with γ.
- **Dz is the clearest signature.** Dz/pi2 is 2–3× the neutral value at
  ρ = 2, and 12× at ρ = 20 for γ = 100. Dr₀ = E[D(1−2q)] is negative,
  which is the hitchhiking term that removes linked diversity.

## 6. Recommendations

Before relying on positive selection in the code:

1. **Choose the closure and order automatically.** For γ > 0, use truncation
   with O ≥ 2·max(γν) over the history, or at least warn when the order is
   below that.
2. **Check stability.** After building A, flag any eigenvalue with positive
   real part (cheap for one population; a few Arnoldi iterations for two).
3. **Document θ_L.** Explain the per-site interpretation of θ_L and the
   λ = θ_L·γ ≪ 1 requirement, and give a helper that returns per-site δ and
   c for combining sites outside the model.
4. **Extensions worth considering:**
   - a parity-aware closure, to halve the order for positive selection;
   - dominance, since sweeps of recessive or dominant alleles differ;
   - for strong selection in two populations, faster operator assembly.

## 7. Addendum: parity-split extrapolation on the full two-locus system

Script: `notes/closure_basis/parity.py`. The closure extrapolates even powers
through even powers and odd powers through odd powers (`ParityBasis`,
degree d, nodes spaced by 2). In Section 3 this was tested on the one-locus
moments only.

**Each parity branch is monotone in k** for every statistic, k ≤ 60, at
γ = -50, -2, +20 and +50. At γ = +5 the odd branch of DD crosses zero
once.

Max relative error in DD_0, Dr_0, pi2_0, Hl_0 and Hr (! = unstable):

| case | truncation | extrapolation | parity, d = 4 |
|---|---|---|---|
| γ = +5, O = 10 | 7e-3 | 2 | 1e-3 |
| γ = +20, O = 30 / 40 | 8e-3 / 9e-6 | 1, unstable / 2e-3 | 1e-5 / 2e-9 |
| γ = +50, O = 60 / 80 | 7e-2 / 2e-5 | 2, unstable / 1e-2 | 1e-5 / 2e-10 |
| γ = +100, O = 80 / 120 | 3, unstable / 2e-2 | 1, unstable / 3 | 1e-2 / 2e-7 |
| γ = -2, O = 10 | 8e-7 | 1e-6 | 4e-6 |
| γ = -50, O = 10 / 40 | 4 / 4 | 5e-6 / 8e-7 | 3e2, unstable / 2 |
| γ = -200, O = 10–40 | 2–10 | 1e-8 | 4e2–7e3, unstable |
| bottleneck, γ = -50, O = 60 | 0.3 | 3e-6 | 5e-3 |

**Positive selection.** This is the best closure tested. It is accurate to
about 1e-5 at O ≈ 1.2γν, against 2γν for truncation, it stays stable below
the truncation threshold, and degree 4 beats degree 2.

**Purifying selection.** It is the worst closure tested, even though the
branches are monotone. Once even and odd powers are extrapolated
independently, nothing ties the two branches together, so a (-1)^k mode is
left unconstrained. When that mode is physical (γ > 0) the closure resolves
it. When it is absent (γ < 0) it becomes a spurious mode that strong
selection amplifies, which shows up as the instability. The ordinary stencil
forces the two branches to agree, which is correct exactly when f1 ≈ 0.

**Practical rule.** Choose by the sign of γ: ordinary extrapolation when
γ ≤ 0, parity extrapolation (d = 4) when γ > 0, with O ≳ 1.5·max(γν)
(1.2 suffices for large γ in one population).
This is now implemented in the package as `closure="even-odd"`. With the
default `closure=None` it is chosen whenever γ > 0, and an extrapolating
closure that doesn't match the sign of γ raises a `ClosureWarning`. With
two populations the parity split would be over all four (a mod 2, b mod 2)
sublattices. That is what the package does. Checks, against one-population
or high-order truncation references:

- **Split, then 0.1 time units without migration** (sizes 3 and 0.5): the
  marginals match the one-population answer.
  - γ = 20: 2e-3 at O = 24 and 3e-6 at O = 32. Extrapolation diverges
    (up to 2e2) and truncation gives 3e-3.
  - γ = 40: 2e-4 at O = 64 (γν = 120 in population 0).
- **Equilibrium with migration** (m = 1):
  - γ = +10, sizes 1 and 1: converged to 1e-5 at O = 24.
  - γ = +10, sizes 1 and 2 (γν = 20): 13% off at O = 24 and 1e-5 at
    O = 40. Truncation at O = 40 is still 2% off.
  - All of these are stable.

So with two populations the order needed is closer to 2·max(γν) at moderate
γ, though even-odd is still much more accurate than truncation at the same
order.
