#!/usr/bin/env python3
"""512-knot tail-aware cutting-plane LP + 64-knot continuous knot-position polish."""
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize

sys.path.insert(0, "/tmp/p13-work")
sys.path.insert(0, "/tmp/p13-work/tasks/quantum-backflow-bound-v2/tests/files")
from fiber_solver import power_for, region_values
from optimize_l4 import load_full_bank, off_negative_coeff, off_positive_coeff, solve_tail_aware_lp
from refine_minimax import eval_all


def build_512_bank():
    cache_p = Path("/tmp/p13-work/bank_512.npz")
    if cache_p.exists():
        d = np.load(cache_p)
        return d["k_list"], d["eta"], d["a0"], d["z0"], d["D"], d["Z"]

    k_256, eta, a0, z0, D_256, Z_256 = load_full_bank()
    # Add 256 new knots: extra density in [1e-6, 0.05] and [0.25, 4.0]
    k_new = np.unique(np.concatenate([
        np.geomspace(1.2e-6, 0.05, 130),
        np.geomspace(0.05, 0.25, 40),
        np.linspace(0.255, 4.0, 90),
    ]))
    # Filter out any exact duplicates of k_256
    k_new = np.array([k for k in k_new if np.min(np.abs(k_256 - k)) > 1e-9])[:256]

    t0 = time.monotonic()
    ext_in, stp_in, pwr_in = 128, 0.04, power_for(128, 0.04) + 1
    ext_out, stp_out, pwr_out = 16384, 0.5, 17
    neg_dense = -np.arange(128.5, 512.5, 0.5)
    neg_med = -np.arange(514.0, 2048.0, 2.0)
    neg_coarse = -np.arange(2056.0, 16384.5, 16.0)
    pos_coarse = -neg_dense[::-1]
    eta_out = np.concatenate([neg_coarse[::-1], neg_med[::-1], neg_dense[::-1], pos_coarse])
    idx_sel = np.round((eta_out + ext_out) / stp_out).astype(int)

    D_new = np.zeros((len(k_new), len(eta)), dtype=np.float64)
    Z_new = np.zeros((len(k_new), len(eta)), dtype=np.complex128)
    n_in = 6401
    for i, k in enumerate(k_new):
        dk_in, zk_in = region_values(float(k), ext_in, stp_in, pwr_in, 96)
        dk_out, zk_out = region_values(float(k), ext_out, stp_out, pwr_out, 64)
        D_new[i, :n_in] = dk_in
        D_new[i, n_in:] = dk_out[idx_sel]
        Z_new[i, :n_in] = zk_in
        Z_new[i, n_in:] = zk_out[idx_sel]
    print(f"Built {len(k_new)} new knots in {time.monotonic() - t0:.2f}s", flush=True)

    k_all = np.concatenate([k_256, k_new])
    order = np.argsort(k_all)
    k_all = k_all[order]
    D_all = np.vstack([D_256, D_new])[order]
    Z_all = np.vstack([Z_256, Z_new])[order]
    np.savez(cache_p, k_list=k_all, eta=eta, a0=a0, z0=z0, D=D_all, Z=Z_all)
    return k_all, eta, a0, z0, D_all, Z_all


def eval_candidate_on_eta(regions_k, b, gamma, a0, z0, D, Z):
    M = 16384
    zero = (1.0 / M + 1.0 / (M * M)) / (2.0 * math.pi)
    c_neg = np.array([off_negative_coeff(float(k), M) for k in regions_k])
    c_pos = np.array([off_positive_coeff(float(k), M) for k in regions_k])
    a_all = np.concatenate([a0, [0.0, 1.0]])
    z0_conj = np.concatenate([z0.conjugate(), [0.0, 0.0]])
    D_all = np.hstack([D, np.zeros((len(b), 1)), np.ones((len(b), 1))])
    Z_all = np.hstack([Z, np.zeros((len(b), 1)), np.zeros((len(b), 1))])
    f, _, _, _, _ = eval_all(a_all, z0_conj, D_all, Z_all, b, gamma)
    abs_b = np.abs(b)
    neg_tail = zero + float(np.dot(c_neg, abs_b)) + abs(gamma)
    T_val = float(np.sum(b))
    off_p = zero + float(np.dot(c_pos, abs_b)) + abs(gamma)
    pos_tail = 0.5 * (math.hypot(1.0 - T_val, 2.0 * off_p) - 1.0 - T_val)
    return max(float(np.max(f)), neg_tail, pos_tail)


def main():
    k_list, eta, a0, z0, D, Z = build_512_bank()
    b_init = np.zeros(len(k_list))
    b_init[0] = 1.0
    print(f"Solving tail-aware LP over {len(k_list)} knots x {len(eta)} eta pts...", flush=True)
    b, gamma, val = solve_tail_aware_lp(a0, z0, D, Z, k_list, b_init, 0.03587, max_iters=180, budget=240.0)

    # Keep top 64 knots (if < 64 have |b|>1e-7, fill up to 64 with nearby/largest-gradient knots)
    idx_sorted = np.argsort(-np.abs(b))
    keep = sorted([int(i) for i in idx_sorted[:64] if abs(b[i]) > 1e-8])
    print(f"\nRefining with {len(keep)} active knots...", flush=True)
    b_sub, gamma_sub, val_sub = solve_tail_aware_lp(
        a0, z0, D[keep], Z[keep], k_list[keep], b[keep], gamma, max_iters=150, budget=240.0
    )

    regions = [{"k": round(float(k_list[i]), 10), "weight": round(float(w), 10)} for i, w in zip(keep, b_sub) if abs(w) > 1e-8]
    cert = {
        "version": 2,
        "method": "regions_parity",
        "regions": regions,
        "gamma": round(float(gamma_sub), 10),
    }
    exact_budget = sum((Fraction.from_float(abs(r["weight"])) for r in regions), Fraction())
    out_path = Path("/tmp/p13-work/candidate_l4_64.json")
    out_path.write_text(json.dumps(cert, indent=2) + "\n")
    print(f"\nSaved {len(regions)} regions to {out_path} | predicted_U={val_sub:.9f} | exact_budget={float(exact_budget):.6f} | bytes={out_path.stat().st_size}")


if __name__ == "__main__":
    main()
