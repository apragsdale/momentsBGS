"""Experimental two-population closure variants (for diagnosing the dl mode)."""
import numpy as np
from momentsBGS import diffusion
from momentsBGS.multibasis import MultiBasis, Key
from momentsBGS.multipop import _assemble, _mutation


class Variant(MultiBasis):
    """mode: which families get truncation instead of extrapolation."""

    def __init__(self, order, mode, degree=4):
        super().__init__(order, 2, "extrapolate", degree)
        self.mode = mode
        self._trunc = MultiBasis(order, 2, "truncate")

    def expand(self, key):
        key = Key(*key)
        if key in self._index:
            return [(self._index[key], 1.0)]
        kind, _ = self._shape(key.family, key.core)
        line = kind != "full"
        if (self.mode == "trunc_lines" and line) or (self.mode == "trunc_2d" and not line):
            return self._trunc.expand(key)
        return super().expand(key)


def build(basis, nus, gammas, rho, theta, m):
    v = basis.vars
    A = rho / 2 * sum(_assemble(basis, diffusion.recombination(v, i)) for i in (0, 1))
    for i in (0, 1):
        A = A + _assemble(basis, diffusion.drift(v, i)) / nus[i] + gammas[i] * _assemble(basis, diffusion.selection(v, i))
    for i, j in ((0, 1), (1, 0)):
        if m[i][j]:
            A = A + m[i][j] * _assemble(basis, diffusion.migration(v, i, j))
    MR, uR, ML, uL = _mutation(basis)
    return (A + theta / 2 * (MR + ML)).tocsc(), theta / 2 * (uR + uL)
