"""
Expectations under a demes-specified size history.

Rates are per generation (s, r, u, as in the moments++ yaml metadata) and
are scaled here by the reference size Ne. By default Ne is the size of the
oldest epoch.
"""

import math
import warnings

import demes

from . import numerics
from .basis import ClosureWarning


def from_demes(
    graph,
    order,
    s,
    r,
    u,
    u_left=None,
    Ne=None,
    closure=None,
    degree=4,
    rtol=1e-5,
):
    """
    Compute two-locus expectations at the end of a single-population demes
    model.

    :param graph: A demes.Graph or the path to a demes YAML file.
    :param order: Factor order (number of (1-2p) factors kept).
    :param s: Selection coefficient at the left locus, unscaled.
        A negative value indicates negative selection, and a positive
        value indicates beneficial mutation.
    :param r: Recombination rate between the loci, unscaled.
    :param u: Mutation rate at the right (neutral) locus, unscaled.
    :param u_left: Mutation rate at the left locus, unscaled. Defaults
        to ``u``.
    :param Ne: Reference size (default: the size of the oldest epoch).
    :param closure: Moment closure. None (default) chooses from the sign of
        s: "extrapolate" for s <= 0, "even-odd" for s > 0. Or one of
        "extrapolate", "even-odd", "truncate" (see basis.py).
    :param degree: Degree of the extrapolating polynomial. Defaults to 4.
    :param rtol: Relative tolerance of adaptive steps in epochs whose size
        changes continuously. Defaults to 1e-5. Constant-size epochs are
        solved exactly.
    """
    if not isinstance(graph, demes.Graph):
        graph = demes.load(graph)
    graph = graph.in_generations()
    if len(graph.demes) != 1:
        raise NotImplementedError("only single-deme models are supported so far")
    epochs = graph.demes[0].epochs
    if not math.isinf(epochs[0].start_time):
        raise ValueError("the deme must start at time infinity")
    if epochs[-1].end_time != 0:
        raise ValueError("the deme must have end time of zero")
    if Ne is None:
        Ne = epochs[0].start_size

    # per-generation rates to the scaled parameters used by numerics
    params = dict(
        gamma=2 * Ne * s,
        rho=4 * Ne * r,
        theta=4 * Ne * u,
        theta_left=None if u_left is None else 4 * Ne * u_left,
    )
    # the oldest epoch extends back to infinity, so start at its equilibrium
    stats = numerics.steady_state(
        order, nu=epochs[0].start_size / Ne, closure=closure, degree=degree, **params
    )
    # then step forward through the later epochs. demes times count back
    # from the present in generations, and numerics uses 2Ne generations.
    # integrate() solves constant-size epochs exactly and uses adaptive
    # steps when nu is a function of time.
    # selection is the same in every epoch, so steady_state has already
    # warned about an unsuitable closure: don't repeat it for each epoch
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ClosureWarning)
        for epoch in epochs[1:]:
            T = (epoch.start_time - epoch.end_time) / (2 * Ne)
            stats = numerics.integrate(
                stats, T, nu=_size_function(epoch, Ne, T), rtol=rtol, **params
            )
    return stats


def _size_function(epoch, Ne, T):
    """
    Relative size during an epoch: a number if constant, otherwise a
    function of the time t elapsed since the epoch began (0 <= t <= T, in
    units of 2Ne generations), following the demes size functions.
    """
    n0, n1 = epoch.start_size / Ne, epoch.end_size / Ne
    if epoch.size_function == "constant" or n0 == n1:
        return n0
    if epoch.size_function == "exponential":
        return lambda t: n0 * (n1 / n0) ** (t / T)
    if epoch.size_function == "linear":
        return lambda t: n0 + (n1 - n0) * t / T
    raise ValueError(f"unsupported size function {epoch.size_function}")
