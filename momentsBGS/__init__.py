"""
momentsBGS: two-locus moment equations with selection at one locus.

A Python reimplementation of the single-population model in moments++
(Barroso & Ragsdale, 2025), in continuous time with moments.LD scalings,
extended to two populations with migration (multipop).
"""

from .basis import Basis, Moment, ClosureWarning, OrderWarning, choose_closure
from .stats import Stats
from .numerics import generator, steady_state, integrate
from .demography import from_demes
from . import operators, multipop
from .multibasis import MultiBasis
from .multipop import MultiStats

__version__ = "0.1.0.dev0"
