"""
Run time and accuracy against moments++ (C++), using its stored outputs in
momentspp/test/test: six single-epoch models (steady state), factor orders
100..1000. moments++ times come from its logs (1-second resolution, VERBOSE
mode, single thread, the machine that produced them in Oct 2025).

    python vs_momentspp.py /path/to/momentspp/test/test
"""
import os
import re
import sys
import time

import numpy as np

import momentsBGS as mb
from momentsBGS import numerics

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
from convert_cpp_reference import convert_name, read_params  # noqa: E402

STATS = ["DD_0", "Dr_0", "Dr_1", "pi2_0", "Hl_0", "Hr"]
src = sys.argv[1]
params = read_params(os.path.join(src, "params.csv"))


def cpp_runs(m):
    out = {}
    for f in os.listdir(os.path.join(src, f"model_{m}")):
        g = re.fullmatch(rf"model_{m}_P_16_ADDMAT_e_0_O_(\d+)_eigen_steady-state.txt", f)
        if not g:
            continue
        O = int(g.group(1))
        vals = {}
        with open(os.path.join(src, f"model_{m}", f)) as fh:
            for line in fh:
                name, value = line.split("=")
                n = convert_name(name)
                if n in STATS:
                    # moments++ heterozygosities are p(1-p); momentsBGS's are 2p(1-p)
                    vals[n] = float(value) * (2 if n in ("Hl_0", "Hr") else 1)
        log = open(os.path.join(src, f"model_{m}", f"log_O_{O}_P_16_ADDMAT.txt")).read()
        d, h, mi, s = map(float, re.search(r"Total execution time: ([\d.]+)d, ([\d.]+)h, ([\d.]+)m, ([\d.]+)s", log).groups())
        out[O] = (vals, d * 86400 + h * 3600 + mi * 60 + s)
    return dict(sorted(out.items()))


def rel(a, b):
    return max(abs(a[k] / b[k] - 1) for k in STATS if k != "pi2_0"), abs(a["pi2_0"] / b["pi2_0"] - 1)


def ours(O, closure, kw):
    numerics._unit_operators.cache_clear()
    t = time.perf_counter()
    y = mb.steady_state(O, closure=closure, **kw)
    return {k: y[k] for k in STATS}, time.perf_counter() - t


for m, p in enumerate(params, start=1):
    kw = dict(gamma=2 * p["N"] * p["s"], rho=4 * p["N"] * p["r"], theta=4 * p["N"] * p["uR"])
    runs = cpp_runs(m)
    Os = list(runs)
    # moments++ is "sensible" at O if it agrees with the next order to 1e-3
    sensible = [O for O, O2 in zip(Os, Os[1:]) if rel(runs[O][0], runs[O2][0])[0] < 1e-3]
    best = runs[Os[-1]][0]
    print(f"\nmodel {m}: N={p['N']:g} s={p['s']:g}  gamma={kw['gamma']:g}  "
          f"moments++ converged from O={sensible[0] if sensible else 'never (<=1000)'}")
    fast, t_fast = ours(20, None, kw)
    e = rel(fast, best)
    print(f"  momentsBGS default closure O=20: {t_fast:.2f}s; vs moments++ O={Os[-1]}: "
          f"max rel diff {e[0]:.1e} (pi2 {e[1]:.1e})")
    for O in Os:
        if O > 600:
            continue
        y, t = ours(O, "truncate", kw)
        e = rel(y, runs[O][0])
        flag = "" if O in sensible else "  (moments++ not converged)"
        print(f"  O={O:4d}: moments++ {runs[O][1]:6.0f}s | momentsBGS truncate {t:6.2f}s, same-order diff "
              f"{e[0]:.1e} (pi2 {e[1]:.1e}){flag}")
