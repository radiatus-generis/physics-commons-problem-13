#!/usr/bin/env python3
"""Fast hybrid bank: cached fiber_bank_256 ([-128,128]@0.04) + outer [-16384, -128] & [128, 16384]."""
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from build_bank_256 import build_256_bank
from fiber_solver import power_for, region_values
from refine_minimax import eval_all


def get_outer_fibers(k_list, eta_outer):
    """Compute d_k(eta) and z_k(eta) on eta_outer using region_values at extent=16384, step=1.0? No, direct quadrature!"""
    # Use contour-shifted trapezoidal rule on t in [0, 32] with dt=0.002 (16001 points)
    # Wait: for |eta| up to 16384, exp(i * eta * t) oscillates fast, so FFT at step=0.5, power=16 (n=65536) has dt = 2*pi/(65536*0.5) = 1.9e-4!
    # Wait: with n=65536 (2^16), len(t) for t<=32 is 167,000, which takes 0.01s per knot!
    extent, step = 16384, 0.5
    power = 17  # n = 131072, dt = 2*pi / (131072 * 0.5) = 9.587e-5 -> plenty accurate and 16x smaller than 2^21!
    a0, z0 = region_values(0.0, extent, step, power, 64)
    # Select indices for eta_outer (multiples of 0.5)
    idx_sel = np.round((eta_outer + extent) / step).astype(int)
    a_out = a0[idx_sel]
    z0_out = z0[idx_sel]
    D_out = np.zeros((len(k_list), len(idx_sel)), dtype=np.float64)
    Z_out = np.zeros((len(k_list), len(idx_sel)), dtype=np.complex128)
    for i, k in enumerate(k_list):
        if k == 0.0:
            D_out[i], Z_out[i] = a_out, z0_out
        else:
            dk, zk = region_values(float(k), extent, step, power, 64)
            D_out[i] = dk[idx_sel]
            Z_out[i] = zk[idx_sel]
    return a_out, z0_out, D_out, Z_out


def bundle_solve(a0, z0, D, Z, b_init, gamma_init, max_iters=200, budget=240.0, l1_pen=1e-7):
    K, _ = D.shape
    a_all = np.concatenate([a0, [0.0, 1.0]])
    z0_conj = np.concatenate([z0.conjugate(), [0.0, 0.0]])
    D_all = np.hstack([D, np.zeros((K, 1)), np.ones((K, 1))])
    Z_all = np.hstack([Z, np.zeros((K, 1)), np.zeros((K, 1))])

    b = b_init.copy()
    gamma = float(gamma_init)
    best_b, best_g, best_val = b.copy(), gamma, 1e9
    cuts_A, cuts_rhs = [], []

    for it in range(max_iters):
        f, d, z, diff, rad = eval_all(a_all, z0_conj, D_all, Z_all, b, gamma)
        cur_val = float(np.max(f))
        if cur_val < best_val:
            best_val = cur_val
            best_b = b.copy()
            best_g = gamma

        top_idx = np.argsort(-f)[:12]
        idx_to_add = np.unique(np.concatenate([top_idx, [len(f) - 2, len(f) - 1]]))
        for idx in idx_to_add:
            r = max(float(rad[idx]), 1e-15)
            df_dd = 0.5 * (-diff[idx] / r - 1.0)
            df_dzr = 2.0 * z[idx].real / r
            df_dzi = 2.0 * z[idx].imag / r
            gb = D_all[:, idx] * df_dd + Z_all[:, idx].real * df_dzr + Z_all[:, idx].imag * df_dzi
            gg = df_dzr
            rhs = float(np.dot(gb, b) + gg * gamma - f[idx])
            row = np.concatenate([gb, -gb, [gg, -1.0]])
            cuts_A.append(row)
            cuts_rhs.append(rhs)

        if len(cuts_A) > 2500:
            cuts_A = cuts_A[-2500:]
            cuts_rhs = cuts_rhs[-2500:]

        c = np.concatenate([np.full(2 * K, l1_pen), [0.0, 1.0]])
        A_ub = np.vstack([
            np.array(cuts_A),
            np.concatenate([np.ones(2 * K), [0.0, 0.0]])[None, :],
        ])
        b_ub = np.concatenate([np.array(cuts_rhs), [budget]])
        bounds = [(0.0, 128.0)] * (2 * K) + [(-1.0, 1.0), (0.0, 1.0)]

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            print("LP failed:", res.message)
            break
        x = res.x
        b = x[:K] - x[K:2 * K]
        gamma = x[2 * K]
        t_lb = x[2 * K + 1]
        gap = best_val - t_lb
        if it % 10 == 0 or it == max_iters - 1 or gap < 2e-7:
            print(f"  iter={it:3d} | best_U={best_val:.9f} | lb={t_lb:.9f} | gap={gap:.2e} | sum|b|={np.sum(np.abs(best_b)):.3f} | g={best_g:.7f}", flush=True)
        if gap < 2e-7 and it > 5:
            break
    return best_b, best_g, best_val


def main():
    t0 = time.monotonic()
    k_list, eta_in, a0_in, z0_in, D_in, Z_in = build_256_bank(ROOT / "fiber_bank_256.npz")

    # Outer eta grid: [-16384, -128.5] and [128.5, 16384]
    neg_dense = -np.arange(128.5, 512.5, 0.5)
    neg_med = -np.arange(514.0, 2048.0, 2.0)
    neg_coarse = -np.arange(2056.0, 16384.5, 16.0)
    pos_coarse = -neg_dense[::-1]
    eta_out = np.concatenate([neg_coarse[::-1], neg_med[::-1], neg_dense[::-1], pos_coarse])
    a0_out, z0_out, D_out, Z_out = get_outer_fibers(k_list, eta_out)
    print(f"Computed outer fibers ({len(eta_out)} pts) in {time.monotonic() - t0:.2f}s", flush=True)

    a0 = np.concatenate([a0_in, a0_out])
    z0 = np.concatenate([z0_in, z0_out])
    D = np.hstack([D_in, D_out])
    Z = np.hstack([Z_in, Z_out])

    b_init = np.zeros(len(k_list))
    b_init[0] = 1.0
    print(f"Solving hybrid LP over 256 knots x {len(a0)} eta pts...", flush=True)
    b, gamma, val = bundle_solve(a0, z0, D, Z, b_init, 0.0385, max_iters=200, budget=240.0, l1_pen=1e-7)

    idx_sorted = np.argsort(-np.abs(b))
    keep = sorted([i for i in idx_sorted[:64] if abs(b[i]) > 1e-7])
    print(f"\nRefining with {len(keep)} active knots...", flush=True)
    b_sub, gamma_sub, val_sub = bundle_solve(
        a0, z0, D[keep], Z[keep], b[keep], gamma, max_iters=150, budget=240.0, l1_pen=0.0
    )

    regions = [{"k": round(float(k_list[i]), 10), "weight": round(float(w), 10)} for i, w in zip(keep, b_sub) if abs(w) > 1e-8]
    cert = {
        "version": 2,
        "method": "regions_parity",
        "regions": regions,
        "gamma": round(float(gamma_sub), 10),
    }
    exact_budget = sum((Fraction.from_float(abs(r["weight"])) for r in regions), Fraction())
    out_path = ROOT / "candidate_hybrid.json"
    out_path.write_text(json.dumps(cert, indent=2) + "\n")
    print(f"\nSaved {len(regions)} regions to {out_path} | best_U={val_sub:.9f} | exact_budget={float(exact_budget):.6f} | bytes={out_path.stat().st_size}")


if __name__ == "__main__":
    main()
