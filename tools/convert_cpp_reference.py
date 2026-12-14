"""
Convert moments++ VERBOSE output (dense per-generation operator CSVs and
steady-state text files) into the small sparse fixtures in tests/data.

Usage:
    python tools/convert_cpp_reference.py <dir with model_*/ and params.csv>

Each moments++ operator is linear in its rate, so dividing out the rate
(s, r, u or 1/2N) leaves the unit operator, which should not depend on the
model. This script checks that across models before writing anything.
"""

import os
import re
import sys

import numpy as np

ORDER = 100
OPS = {0: "selection", 1: "recombination", 2: "mutation", 3: "drift"}
STEADY_MODELS = (3, 6)  # weak selection: moments++ solutions are stable


def read_params(path):
    rows = []
    with open(path) as f:
        next(f)
        for line in f:
            N, _, r, s, uL, uR = [x.rstrip(";") for x in line.strip().split(",")]
            rows.append(dict(N=float(N), r=float(r), s=float(s), uL=float(uL), uR=float(uR)))
    return rows


def convert_name(name):
    name = name.strip()
    if name == "I":
        return "I"
    m = re.fullmatch(r"(DD|Dr|Hl|Hr|pi2)_[0-9_]+?(?:_\(1-2p0\)\^(\d+))?", name)
    if m is None:
        raise ValueError(f"unrecognized moment name {name}")
    stat, k = m.group(1), int(m.group(2) or 0)
    return "Hr" if stat == "Hr" else f"{stat}_{k}"


def read_steady_state(path):
    names, values = [], []
    with open(path) as f:
        for line in f:
            name, value = line.split("=")
            names.append(convert_name(name))
            values.append(float(value))
    return names, np.array(values)


def unit_operators(src, model, par):
    stem = os.path.join(src, f"model_{model}", f"model_{model}_P_16_ADDMAT_e_0_O_{ORDER}")
    rates = {0: par["s"], 1: par["r"], 2: par["uR"], 3: 1 / (2 * par["N"])}
    out = {}
    for i, op in OPS.items():
        M = np.loadtxt(f"{stem}_op_{i}.csv", delimiter=",") / rates[i]
        out[op] = M
    return out


def main(src, dest):
    params = read_params(os.path.join(src, "params.csv"))
    names, _ = read_steady_state(
        os.path.join(src, "model_1", f"model_1_P_16_ADDMAT_e_0_O_{ORDER}_eigen_steady-state.txt")
    )
    ref = unit_operators(src, 1, params[0])
    other = unit_operators(src, 4, params[3])
    for op in OPS.values():
        if not np.allclose(ref[op], other[op], rtol=1e-10, atol=0):
            raise RuntimeError(f"unit {op} operator differs between models 1 and 4")

    fixture = {"names": np.array(names)}
    for op, M in ref.items():
        r, c = np.nonzero(M)
        fixture[f"{op}_rows"], fixture[f"{op}_cols"] = r, c
        fixture[f"{op}_vals"] = M[r, c]
    np.savez_compressed(os.path.join(dest, f"cpp_unit_operators_O{ORDER}.npz"), **fixture)

    steady = {}
    for m in STEADY_MODELS:
        par = params[m - 1]
        path = os.path.join(src, f"model_{m}", f"model_{m}_P_32_ADDMAT_e_0_O_{ORDER}_eigen_steady-state.txt")
        n, y = read_steady_state(path)
        assert n == names
        steady[f"model_{m}_y"] = y
        steady[f"model_{m}_params"] = np.array([par["N"], par["s"], par["r"], par["uL"], par["uR"]])
    np.savez_compressed(os.path.join(dest, f"cpp_steady_states_O{ORDER}.npz"), names=np.array(names), **steady)
    print("wrote fixtures to", dest)


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1], os.path.join(here, "..", "tests", "data"))
