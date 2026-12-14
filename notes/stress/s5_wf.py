"""Section 5: Wright-Fisher spot checks at recombination extremes."""
import sys

import numpy as np
from scipy.sparse.linalg import spsolve

import momentsBGS as mb

sys.path.insert(0, __file__.rsplit("/", 2)[0] + "/positive_selection")
from wf_pairs import estimate  # noqa: E402

TH = 1e-6
names = ["Dr_0", "DD_0", "Dr_1", "pi2_0"]
for gamma, rho in [(20.0, 0.0), (-20.0, 0.0), (5.0, 0.0), (5.0, 200.0), (-5.0, 200.0), (0.0, 0.0)]:
    O = 20 if gamma <= 0 else int(1.5 * gamma) + 30
    y = mb.steady_state(O, gamma=gamma, rho=rho, theta=1.0, theta_left=TH)
    model = np.array([y[n] for n in names]) / TH  # per unit theta * theta_L
    mean, se, hl = estimate(1000, gamma, rho, 400000, 7)
    z = (model - mean) / se
    print(f"gamma={gamma:+} rho={rho:g}:  " + "  ".join(
        f"{n} {a:.4f} vs {b:.4f}±{e:.4f} (z={zz:+.1f})" for n, a, b, e, zz in zip(names, model, mean, se, z)), flush=True)
