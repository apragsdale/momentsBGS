"""H00, H01, H11, dl at equilibrium with migration from moments' 2-D SFS."""
import sys
import warnings

import numpy as np
import moments

sys.path.insert(0, __file__.rsplit("/", 4)[0] + "/tests")
from test_multipop import _sfs_expectation  # noqa: E402
import momentsBGS as mb  # noqa: E402
from momentsBGS import multipop  # noqa: E402

warnings.simplefilter("ignore")
g = float(sys.argv[1])
ns = [int(x) for x in sys.argv[2].split(",")]
nus, m = [1.0, 2.0], [[0, 1.0], [0.5, 0]]
TH = 1e-3
v = mb.MultiBasis(2, 2, "extrapolate").vars
fs_polys = {"H00": (1 - v.P[0] ** 2) / 4, "H11": (1 - v.P[1] ** 2) / 4, "H01": (1 - v.P[0] * v.P[1]) / 4, "dl": (v.P[0] - v.P[1]) / 2}
for n in ns:
    fs = moments.Spectrum(moments.LinearSystem_1D.steady_state_1D(2 * n, gamma=g, h=0.5)) * TH
    fs = fs.split(0, n, n)
    for T in (5.0, 5.0, 5.0):
        fs.integrate(nus, T, gamma=[g, g], h=[0.5, 0.5], m=m, theta=TH)
    vals = {k: _sfs_expectation(f, 2, fs) for k, f in fs_polys.items()}
    print(f"moments 2-D SFS n={n}:", {k: f"{x:.6e}" for k, x in vals.items()}, flush=True)
for O in (8, 12, 20):
    y = multipop.steady_state(O, npops=2, nu=nus, gamma=g, rho=1.0, theta=TH, m=m)
    print(f"momentsBGS extrapolate O={O}:", {k: f"{y.expectation(f):.6e}" for k, f in fs_polys.items()}, flush=True)
