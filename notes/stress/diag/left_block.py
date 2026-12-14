"""Left-locus one-locus block of the two-population system, alone, at high order."""
import sys
import time

import numpy as np
from scipy.sparse.linalg import spsolve

from momentsBGS import diffusion
from momentsBGS.multibasis import MultiBasis
from momentsBGS.multipop import _assemble, _mutation


class LeftOnly(MultiBasis):
    def __init__(self, order, closure):
        super().__init__(order, 2, closure)
        self.keys = [k for k in self.keys if k.family == "Hl"]
        self._index = {k: i for i, k in enumerate(self.keys)}


def solve(O, closure, g, nus=(1.0, 2.0), m=((0, 1.0), (0.5, 0)), theta=1e-3):
    b = LeftOnly(O, closure)
    v = b.vars
    A = sum(_assemble(b, diffusion.drift(v, i)) / nus[i] + g * _assemble(b, diffusion.selection(v, i)) for i in (0, 1))
    for i, j in ((0, 1), (1, 0)):
        A = A + m[i][j] * _assemble(b, diffusion.migration(v, i, j))
    _, _, ML, uL = _mutation(b)
    A = (A + theta / 2 * ML).tocsc()
    y = spsolve(A, -theta / 2 * uL)
    f = lambda p: b.functional(p) @ y
    return len(b), {"H00": f((1 - v.P[0] ** 2) / 4), "H11": f((1 - v.P[1] ** 2) / 4),
                    "H01": f((1 - v.P[0] * v.P[1]) / 4), "dl": f((v.P[0] - v.P[1]) / 2)}


if __name__ == "__main__":
    g = float(sys.argv[1])
    for spec in sys.argv[2:]:
        cl, O = spec.split(":")
        t = time.time()
        n, r = solve(int(O), cl, g)
        print(f"g={g} {cl} O={O} n={n} ({time.time() - t:.0f}s):", {k: f"{x:.6e}" for k, x in r.items()}, flush=True)
