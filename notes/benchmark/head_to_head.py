"""
Head-to-head run time: moments++ (built locally, Release, -march=native,
not VERBOSE) against momentsBGS, on the six single-epoch models of
momentspp/test/test. Steady states. Wall-clock times on this machine.

    python head_to_head.py /path/to/momentspp-binary /path/to/momentspp/test/test [max_seconds]
"""
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

import momentsBGS as mb
from momentsBGS import numerics

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "tools"))
from convert_cpp_reference import read_params  # noqa: E402

BIN, SRC = sys.argv[1], sys.argv[2]
LIMIT = float(sys.argv[3]) if len(sys.argv) > 3 else 600.0
ORDERS = [20, 50, 100, 200, 300, 400, 600, 800, 1000]
CPP_NAMES = {"DD_0_0": "DD_0", "Dr_0_0": "Dr_0", "pi2_0_0_0_0": "pi2_0", "Hl_0_0": "Hl_0", "Hr_0_0": "Hr"}
STATS = list(CPP_NAMES.values())


def run_cpp(model, O, threads):
    with tempfile.TemporaryDirectory() as d:
        for f in (f"model_{model}/model_{model}.yaml", "opt.bpp"):
            src = os.path.join(SRC, f)
            open(os.path.join(d, os.path.basename(f)), "w").write(open(src).read())
        t = time.perf_counter()
        r = subprocess.run([BIN, "param=opt.bpp", f"F=model_{model}.yaml", f"O={O}", "L=b", f"NT={threads}", "V=0", "P=16"],
                           cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        wall = time.perf_counter() - t
        if r.returncode != 0:
            # moments++ stops itself when the truncated system is unstable
            # ("Leading Eigenvalue > 1")
            reason = "unstable (leading eigenvalue > 1)" if "Leading Eigenvalue" in r.stderr else r.stderr.strip()[-80:]
            return wall, reason
        vals = {}
        for line in open(os.path.join(d, f"b_O_{O}_expectations.txt")):
            name, value = line.split("=")
            if name.strip() in CPP_NAMES:
                vals[CPP_NAMES[name.strip()]] = float(value)
    # moments++ heterozygosities are p(1-p); momentsBGS's are 2p(1-p)
    vals["Hl_0"] *= 2
    vals["Hr"] *= 2
    return wall, vals


def ours(O, closure, kw):
    numerics._unit_operators.cache_clear()
    t = time.perf_counter()
    y = mb.steady_state(O, closure=closure, **kw)
    return time.perf_counter() - t, {k: y[k] for k in STATS}


def err(a, b):
    return max(abs(a[k] / b[k] - 1) for k in STATS)


for m, p in enumerate(read_params(os.path.join(SRC, "params.csv")), start=1):
    kw = dict(gamma=2 * p["N"] * p["s"], rho=4 * p["N"] * p["r"], theta=4 * p["N"] * p["uR"])
    _, truth = ours(max(60, int(3 * abs(kw["gamma"])) + 60), "truncate", kw)
    t20, y20 = ours(20, None, kw)
    print(f"\nmodel {m}: gamma={kw['gamma']:g}  momentsBGS default O=20: {t20 * 1e3:.1f} ms, "
          f"error vs converged {err(y20, truth):.1e}", flush=True)
    for O in ORDERS:
        wall, cpp = run_cpp(m, O, 1)
        tt, yt = ours(O, "truncate", kw)
        if isinstance(cpp, str):
            print(f"  O={O:4d}: moments++ {wall:8.2f}s REFUSED: {cpp} | momentsBGS truncate {tt * 1e3:7.1f} ms "
                  f"(error {err(yt, truth):.1e})", flush=True)
            if wall > LIMIT:
                break
            continue
        extra = ""
        if O in (200, 600):
            wall8, _ = run_cpp(m, O, 8)
            extra = f", 8 threads {wall8:.2f}s"
        print(f"  O={O:4d}: moments++ {wall:8.2f}s{extra} (error {err(cpp, truth):.1e}, Hl {abs(cpp['Hl_0'] / truth['Hl_0'] - 1):.0e}) | "
              f"momentsBGS truncate {tt * 1e3:7.1f} ms (error {err(yt, truth):.1e})", flush=True)
        if wall > LIMIT:
            break
