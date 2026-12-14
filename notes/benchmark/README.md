# Run time and accuracy against moments++

Six single-epoch models from `momentspp/test/test`, steady states, purifying
selection. moments++ was built locally for a fair timing (below).

Parameters, in N, s, r = 1e-8, u = 1.25e-8 units (ρ = 0.004 or 0.001,
θ = 0.005 or 0.00125):

| model | N | s | γ |
|---|---|---|---|
| 1 | 1e5 | -5e-3 | -1000 |
| 2 | 1e5 | -1e-3 | -200 |
| 3 | 1e5 | -1e-4 | -20 |
| 4 | 2.5e4 | -5e-3 | -250 |
| 5 | 2.5e4 | -1e-3 | -50 |
| 6 | 2.5e4 | -1e-4 | -5 |

## Head-to-head (moments++ built locally)

Script: `head_to_head.py <momentspp binary> <momentspp/test/test> [limit_s]`.

**Build.** moments++ was built from the momentspp repo at 1bfc1ed,
out-of-tree in `~/.local/mpp-bench`:
- Release mode with `-O3 -march=native`, not VERBOSE;
- Bio++ at the commits pinned in the Dockerfile, with a one-character fix
  to bpp-phyl's `ExtendedFloatEigen.h` (`arr.cols` → `arr.cols()`), which
  macOS clang rejects;
- Homebrew `eigen@3` (3.4.1), boost, yaml-cpp, gsl, mpfr and libomp.

**Method.** Wall-clock times on the same machine. moments++ times include
process start-up and file output, about 0.02 s. momentsBGS times are cold
(operator cache cleared). Each code is compared with a converged momentsBGS
truncation solution at order 3|γ| + 60. "Error" is the largest relative
error over DD_0, Dr_0, pi2_0, Hl_0 and Hr.

**Steady state, same order, truncation in both codes.** Times are similar
across all six models:

| order | moments++, 1 thread | moments++, 8 threads | momentsBGS |
|---|---|---|---|
| 20 | 0.02 s | | 1 ms |
| 100 | 0.35 s | | 2.6 ms |
| 200 | 2.5 s | 2.5 s | 4.7 ms |
| 400 | 20 s | | 9 ms |
| 600 | 75 s | 75 s | 12.5 ms |
| 1000 | 360 s | | 20 ms |

- moments++ scales as about O³ (dense matrices); momentsBGS scales as
  about O (sparse banded solve).
- At order 1000 momentsBGS is about 18,000× faster.
- More threads make no difference to moments++ for a steady state.

**Order 20 with the default closure (extrapolation).** momentsBGS takes
0.8–0.9 ms for every model. Error against the converged answer:

| γ | -5 | -20 | -50 | -200 | -250 | -1000 |
|---|---|---|---|---|---|---|
| error | 2e-10 | 7e-6 | 4e-6 | 4e-8 | 1e-8 | 2e-9 |

**What moments++ achieves.**

| γ | best moments++ error, any order ≤ 1000 | at |
|---|---|---|
| -5 | 4.4% (flat in order) | any order |
| -20 | 0.15–0.6% | O ≥ 50 |
| -50 | 4–19% | |
| -200 | 17–210%, gets worse above 400 | |
| -250 | 72%+ | |
| -1000 | factor ≥ 40 | |

- For γ = -1000 at O ≥ 400, and for γ = -250 at O ≥ 600, moments++ stops
  itself: "Leading Eigenvalue > 1! Consider using a smaller order". It
  wastes 1–18 minutes before doing so.
- Its Hl_0, a one-locus quantity, is off by 1e-4 to 1e-3 even at order
  1000. momentsBGS's truncation converges to roundoff by order 1.5|γ|.
- This points to moments++'s numerics (single-generation transition
  matrix, power iteration or eigen solve), not to the closure. The
  truncation itself converges.

**Like-for-like at equal accuracy.** Take γ = -20, the setting where
moments++ is most accurate. moments++'s best is 0.17% error at order 50
in 0.06 s. momentsBGS reaches 7e-6 error at order 20 in 0.8 ms, and
1e-8 with truncation at order 50 in 1.8 ms. That is about 30–75× faster
at equal order, and more accurate. For |γ| ≥ 50 there is no order at
which moments++ matches momentsBGS's order-20 result.

## Older comparison: stored VERBOSE logs

moments++'s logged times are from VERBOSE runs in October 2025, on another
machine, at 1-second resolution: 1–4 s at order 100, 530–675 s at 600, and
about 3,400 s at 1000. Those times are 5–10× slower than the local
non-VERBOSE build. `vs_momentspp.py` reproduces the comparison.

## momentsBGS time-dependent epochs

momentsBGS timings for one epoch, γ = -20, at various orders:

| order (moments) | steady state | constant size, exact | exponential growth, adaptive |
|---|---|---|---|
| 20 (87) | 0.001 s | 0.002 s | 0.03 s |
| 100 (407) | 0.002 s | 0.01 s | 0.10 s |
| 600 (2407) | 0.013 s | 1.5 s | 0.54 s |
| 1000 (4007) | 0.020 s | 6.1 s | 0.93 s |
| 2500 (10007) | 0.057 s | 120 s | 2.7 s |

Above 1500 moments the exact method uses `expm_multiply`, whose cost grows
with T·‖A‖ ~ T·O²/ν. It is then slower than adaptive Crank–Nicolson.
`method="auto"` currently picks exact for any constant-size epoch.

## Accuracy: where moments++ gives sensible results


**moments++ answers wobble with the order.** Its two-locus statistics
change by 0.3–1% from one order to the next, even far above the order
truncation needs. At γ = -20, DD_0 at O = 100, 200, 400, 600, 800 and 1000
is 8.380, 8.345, 8.384, 8.374, 8.370 and 8.388 (×1e-9). That looks like
noise in its steady-state solve, not closure error. By the criterion
"agrees with the next order to 1e-3", moments++ is sensible only for:
- model 3 (γ = -20), from O = 800;
- model 6 (γ = -5), from O = 400.

For the strong-selection models (γ = -50 to -1000) it doesn't settle by
O = 1000. At γ = -200 its O = 1000 answer differs from momentsBGS by a
factor of about 5 in DD.

**Model 3 (γ = -20).** The two codes agree to 0.1–0.4%, within moments++'s
wobble. momentsBGS gives DD_0 = 8.3913e-9, Dr_0 = 1.5199e-8,
pi2_0 = 3.1285e-7 at O = 20, 40, 100 and 1000 alike.

**Model 6 (γ = -5).** There is a systematic difference at every order:
- momentsBGS is higher in DD_0, Dr_0 and Dr_1 (Dz) by 3.6–4.5%, and in
  pi2_0 by 1.3%;
- Hl and Hr agree.

This fits the known difference in moments++'s pi2 drift rows
(tests/test_cpp_reference.py): pi2_(k-1) where the generator gives
pi2_(k-2), and -k/4 where it gives -k/2 on Dr_(k-1). The momentsBGS rows
are checked symbolically against the generator (tests/test_symbolic.py).
At γ = 0 they match moments.LD to 1e-6, and they agree with Wright–Fisher
simulations. So the 4% offset is most likely moments++'s error. It is
largest at weak selection, where pi2 contributes most to DD and Dz.
