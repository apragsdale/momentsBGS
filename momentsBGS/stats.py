"""Container for computed moments, with lookup by name or key."""

import numpy as np


class Stats:
    """
    Expected two-locus moments, ordered as in a basis (basis.Basis for one
    population; multipop.MultiStats extends this for multibasis.MultiBasis).

    Look up a moment by name, stats["DD_0"], or by key, stats[("pi2", 3)]
    (anything the basis accepts in index()).
    """

    def __init__(self, y, basis):
        y = np.asarray(y, dtype=float)
        if y.shape != (len(basis),):
            raise ValueError("length of y does not match the basis")
        self.y = y
        self.basis = basis

    @property
    def order(self):
        return self.basis.order

    @property
    def npops(self):
        return getattr(self.basis, "npops", 1)

    def __getitem__(self, key):
        return self.y[self.basis.index(key)]

    def to_dict(self):
        return dict(zip(self.basis.names, self.y))

    def __repr__(self):
        return f"{type(self).__name__}(order={self.order}, npops={self.npops}, size={len(self.y)})"
