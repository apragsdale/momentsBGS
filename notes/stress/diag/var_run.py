import sys, numpy as np, time
sys.path.insert(0, "/Users/aaron/Code/momentsBGS/notes/stress")
from variants import Variant, build
from scipy.sparse.linalg import spsolve
TH=1e-3; m=[[0,1.0],[0.5,0]]; nus=[1.0,2.0]
for g in (-100.0, -20.0):
    for mode, deg in [("none", 4), ("trunc_lines", 4), ("trunc_2d", 4), ("none", 2), ("none", 1)]:
        row = []
        for O in (8, 12, 16):
            b = Variant(O, mode, deg)
            A, rhs = build(b, nus, [g, g], 1.0, TH, m)
            w = np.linalg.eigvals(A.toarray()); w = w[np.argsort(np.abs(w.real))]
            y = spsolve(A, -rhs); v = b.vars
            H00 = b.functional((1 - v.P[0] ** 2) / 4) @ y
            row.append(f"O={O}: slowest {w[0].real:+.3f}, H00 {H00:.4e}")
        print(f"g={g} {mode} d={deg}: " + " | ".join(row), flush=True)
