# Stress test: status (paused 2026-12-15)

Scripts, run from this directory with `../../.venv/bin/python <script>`:
`s1_equilibrium.py`, `s2_histories.py`, `s3_edges.py`, `s4_two_pops.py`,
`s5_wf.py`. Helpers are in `common.py`, and `variants.py` holds the
experimental two-population closure variants.

## Done, and passing

Reported failures that were artefacts of the checks themselves are left out.

- **One population at equilibrium.** Grid: γ from −2000 to +300,
  ρ from 0 to 1e4, ν ∈ {0.1, 1, 10}, 1425 checks. Everything passes:
  - agreement with converged truncation (< 1e-4);
  - Hl against the exact density (< 1e-6);
  - moments.LD at γ = 0;
  - stability;
  - the exact inequalities (DD ≤ pi2; even moments non-negative and
    decreasing).

  The only violations are at the top two powers of the order-2500
  truncation reference, which is closure error at the top and expected.
- **Histories.** Bottleneck, expansion, crash and growth.
  - The user order 1.5γν + 10 always matches the reference.
  - The one-locus Hl matches moments' SFS integration.
  - Fixed points, relaxation from zero and the semigroup property hold.
- **Edge cases.** Order 0–3, degree larger than order, θ_L = 0, extreme ρ
  (up to 1e8), ν and T, and from_demes (both signs of s) all pass.
  At γ = 0, swapping θ and θ_L swaps the loci exactly.
- **Wright–Fisher at ρ = 0 and ρ = 200**, for γ = ±20, ±5 and 0: every
  statistic is within 2.1 SE.
- **Two populations:**
  - moments.LD with migration (ρ up to 1e4, asymmetric m, unequal sizes);
  - split marginals for γ from −200 to +10;
  - label symmetry, checked with tests' `_relabel` (`Poly.rename` is not a
    permutation);
  - the strong-migration limit.

## Code fixes made (uncommitted; all 80 unit tests pass)

1. `numerics._adaptive`: the step floor is now dt_max/2^30, down from
   /2^10. Adaptive CN used to fail on a size jump at the start of an epoch
   with high order (positive selection), as happens in from_demes.
2. `numerics._adaptive`: atol scales with rtol (1e-3·rtol, which equals
   the old 1e-8 at the default rtol). Before, a tighter rtol could not get
   the small statistics below about 1e-5.
3. `numerics._check` and `multipop.generator` now reject NaN and infinite
   inputs (nu, gamma, rho, theta, theta_left, m). Before, NaN passed
   silently.

## Open: two populations, migration, strong purifying selection

With migration, the extrapolation closure creates **spurious slow modes
dominated by dl = E[p1 − p0]**. With ν = [1, 2], m = [[0, 1], [0.5, 0]]:
- at γ = −20, O = 12: extra eigenvalues −0.112 and −0.410;
- at γ = −100: an eigenvalue of about −2e-4 to 0. A is then nearly
  singular, so the steady states drift with order: at O = 28, E[D0²] < 0
  and H00 is off by 8%. O = 8 looks plausible (H00 ≈ 5e-6, the
  one-population value).

Truncating either family or lowering the degree makes it worse. The likely
mechanism is that the dl rate is a near-cancellation between migration
(−(m01 + m10) dl) and −γ(H00 − H11), so closure errors are multiplied by
|γ|.

**Caveat:** the "truth" comparisons at γ = −20 used truncation at O = 40–60,
which is under-converged (pop 1 has γν = −40). The next step was to redo
them at γ = −10, with truncation at O = 60 and 80 as the reference:

    ../../.venv/bin/python diag/dmg.py -10 60 1.0
    ../../.venv/bin/python diag/dltrue.py -10 extrapolate:12 extrapolate:20 truncate:60 truncate:80

(diag/var_run.py imports variants.py by absolute path. dltrue's dl-weight
column is wrong, because it normalises by the Hl entries: fix it before
relying on it.)

Then:
- check against moments' 2-D SFS with selection and migration for H00,
  H01 and dl;
- decide whether this is a closure-design issue (it may need a different
  treatment of dl or the H families) or a bug.

## Not yet run

- Two populations with positive selection and migration across ρ.
- Two-population histories (split followed by size changes with migration).
