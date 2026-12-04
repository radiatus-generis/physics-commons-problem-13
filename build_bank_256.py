#!/usr/bin/env python3
"""Generate the 256-knot starting fiber bank (fiber_bank_256.npz) using workspace-relative paths."""
import time
from pathlib import Path

import numpy as np

from fiber_solver import power_for, region_values

ROOT = Path(__file__).resolve().parent


def build_256_bank(out_path: Path | None = None):
    if out_path is None:
        out_path = ROOT / "fiber_bank_256.npz"
    if out_path.exists():
        d = np.load(out_path)
        return d["k_list"], d["eta"], d["a0"], d["z0"], d["D"], d["Z"]

    t0 = time.monotonic()
    k_low = np.geomspace(1e-6, 0.02, 56)
    k_mid = np.geomspace(0.02, 1.5, 151)
    k_hi = np.linspace(1.5, 4.0, 50)
    k_list = np.unique(np.concatenate([[0.0], k_low, k_mid, k_hi]))
    assert len(k_list) == 256, f"Expected 256 knots, got {len(k_list)}"

    extent, step = 128, 0.04
    power = power_for(extent, step) + 1
    order = 96
    j = np.arange(-round(extent / step), round(extent / step) + 1)
    eta = j * step

    a0, z0 = region_values(0.0, extent, step, power, order)
    D = np.zeros((len(k_list), len(eta)), dtype=np.float64)
    Z = np.zeros((len(k_list), len(eta)), dtype=np.complex128)
    for i, k in enumerate(k_list):
        if k == 0.0:
            D[i], Z[i] = a0, z0
        else:
            D[i], Z[i] = region_values(float(k), extent, step, power, order)

    np.savez(out_path, k_list=k_list, eta=eta, a0=a0, z0=z0, D=D, Z=Z)
    print(f"Saved {len(k_list)}-knot bank ({len(eta)} eta pts) to {out_path} in {time.monotonic() - t0:.2f}s", flush=True)
    return k_list, eta, a0, z0, D, Z


if __name__ == "__main__":
    build_256_bank()
