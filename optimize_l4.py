#!/usr/bin/env python3
"""L4-targeted cutting-plane LP with exact tail_bounds.py (minus & plus) constraints."""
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
from fiber_solver import region_values
from refine_minimax import eval_all


def off_negative_coeff(k, M=16384):
    zero = (1.0 / M + 1.0 / (M * M)) / (2.0 * math.pi)
    if k == 0.0:
        return zero
    best = (math.sqrt(k / M) + 6.0 / M) / (2.0 * math.pi)
    for num in range(1, 100):
        delta = num / 100.0
        b = (math.sqrt(2.0 * k / ((1.0 - delta) * M)) + 2.0 / (delta * M)) / (2.0 * math.pi)
        if b < best:
            best = b
    return best


def off_positive_coeff(k, M=16384):
    if k == 0.0:
        return (1.0 / M + 1.0 / (M * M)) / (2.0 * math.pi)
    return 1.0 / (math.pi * M)


def load_full_bank():
    k_list, eta_in, a0_in, z0_in, D_in, Z_in = build_256_bank(ROOT / "fiber_bank_256.npz")

    outer_p = ROOT / "outer_bank_256.npz"
    if outer_p.exists():
        od = np.load(outer_p)
        eta_out, a0_out, z0_out, D_out, Z_out = od["eta"], od["a0"], od["z0"], od["D"], od["Z"]
    else:
        t0 = time.monotonic()
        neg_dense = -np.arange(128.5, 512.5, 0.5)
        neg_med = -np.arange(514.0, 2048.0, 2.0)
        neg_coarse = -np.arange(2056.0, 16384.5, 16.0)
        pos_coarse = -neg_dense[::-1]
        eta_out = np.concatenate([neg_coarse[::-1], neg_med[::-1], neg_dense[::-1], pos_coarse])

        extent, step, power = 16384, 0.5, 17
        a0_full, z0_full = region_values(0.0, extent, step, power, 64)
        idx_sel = np.round((eta_out + extent) / step).astype(int)
        a0_out, z0_out = a0_full[idx_sel], z0_full[idx_sel]
        D_out = np.zeros((len(k_list), len(idx_sel)), dtype=np.float64)
        Z_out = np.zeros((len(k_list), len(idx_sel)), dtype=np.complex128)
        for i, k in enumerate(k_list):
            if k == 0.0:
                D_out[i], Z_out[i] = a0_out, z0_out
            else:
                dk, zk = region_values(float(k), extent, step, power, 64)
                D_out[i], Z_out[i] = dk[idx_sel], zk[idx_sel]
        np.savez(outer_p, eta=eta_out, a0=a0_out, z0=z0_out, D=D_out, Z=Z_out)
        print(f"Saved outer_bank_256.npz in {time.monotonic() - t0:.2f}s", flush=True)

    return (
        k_list,
        np.concatenate([eta_in, eta_out]),
        np.concatenate([a0_in, a0_out]),
        np.concatenate([z0_in, z0_out]),
        np.hstack([D_in, D_out]),
        np.hstack([Z_in, Z_out]),
    )


def solve_tail_aware_lp(a0, z0, D, Z, k_sub, b_init, gamma_init, max_iters=200, budget=240.0):
    K, _ = D.shape
    M = 16384
    zero = (1.0 / M + 1.0 / (M * M)) / (2.0 * math.pi)
    c_neg = np.array([off_negative_coeff(float(k), M) for k in k_sub])
    c_pos = np.array([off_positive_coeff(float(k), M) for k in k_sub])

    a_all = np.concatenate([a0, [0.0, 1.0]])
    z0_conj = np.concatenate([z0.conjugate(), [0.0, 0.0]])
    D_all = np.hstack([D, np.zeros((K, 1)), np.ones((K, 1))])
    Z_all = np.hstack([Z, np.zeros((K, 1)), np.zeros((K, 1))])

    # Variables: u (K), v (K), gp (1), gm (1), t (1)  -> 2K + 3
    # b = u - v, gamma = gp - gm, |gamma| = gp + gm
    b = b_init.copy()
    gamma = float(gamma_init)
    best_b, best_g, best_U = b.copy(), gamma, 1e9

    cuts_A, cuts_rhs = [], []

    # Exact linear constraint for negative_tail:
    # zero + sum(c_neg * (u + v)) + (gp + gm) - t <= 0  =>  c_neg.(u+v) + gp + gm - t <= -zero
    neg_tail_row = np.concatenate([c_neg, c_neg, [1.0, 1.0, -1.0]])
    cuts_A.append(neg_tail_row)
    cuts_rhs.append(-zero)

    for it in range(max_iters):
        f, d, z, diff, rad = eval_all(a_all, z0_conj, D_all, Z_all, b, gamma)
        abs_b = np.abs(b)
        neg_tail = zero + float(np.dot(c_neg, abs_b)) + abs(gamma)
        # positive_tail = (sqrt((1 - T)^2 + 4*(zplus + |gamma|)^2) - 1 - T) / 2
        T_val = float(np.sum(b))
        zplus = zero + float(np.dot(c_pos, abs_b))
        off_p = zplus + abs(gamma)
        rad_p = math.hypot(1.0 - T_val, 2.0 * off_p)
        pos_tail = 0.5 * (rad_p - 1.0 - T_val)

        cur_U = max(float(np.max(f)), neg_tail, pos_tail)
        if cur_U < best_U:
            best_U = cur_U
            best_b = b.copy()
            best_g = gamma

        # Add cuts for top 10 grid/asymptotic points
        top_idx = np.argsort(-f)[:10]
        idx_to_add = np.unique(np.concatenate([top_idx, [len(f) - 2, len(f) - 1]]))
        for idx in idx_to_add:
            r = max(float(rad[idx]), 1e-15)
            df_dd = 0.5 * (-diff[idx] / r - 1.0)
            df_dzr = 2.0 * z[idx].real / r
            df_dzi = 2.0 * z[idx].imag / r
            gb = D_all[:, idx] * df_dd + Z_all[:, idx].real * df_dzr + Z_all[:, idx].imag * df_dzi
            gg = df_dzr
            rhs = float(np.dot(gb, b) + gg * gamma - f[idx])
            row = np.concatenate([gb, -gb, [gg, -gg, -1.0]])
            cuts_A.append(row)
            cuts_rhs.append(rhs)

        # Add cut for positive_tail:
        # d(pos_tail)/dT = 0.5 * (-(1-T)/rad_p - 1), d(pos_tail)/doff_p = 2*off_p/rad_p
        rp = max(rad_p, 1e-15)
        dp_dT = 0.5 * (-(1.0 - T_val) / rp - 1.0)
        dp_doff = 2.0 * off_p / rp
        # grad wrt u: dp_dT + dp_doff * c_pos; wrt v: -dp_dT + dp_doff * c_pos; wrt gp, gm: dp_doff
        gu = dp_dT + dp_doff * c_pos
        gv = -dp_dT + dp_doff * c_pos
        rhs_p = float(np.dot(gu, np.maximum(0.0, b)) + np.dot(gv, np.maximum(0.0, -b)) + dp_doff * abs(gamma) - pos_tail)
        cuts_A.append(np.concatenate([gu, gv, [dp_doff, dp_doff, -1.0]]))
        cuts_rhs.append(rhs_p)

        if len(cuts_A) > 2500:
            # Always keep row 0 (exact negative_tail linear constraint)
            cuts_A = [cuts_A[0]] + cuts_A[-2499:]
            cuts_rhs = [cuts_rhs[0]] + cuts_rhs[-2499:]

        c = np.concatenate([np.full(2 * K, 1e-9), [0.0, 0.0, 1.0]])
        A_ub = np.vstack([
            np.array(cuts_A),
            np.concatenate([np.ones(2 * K), [0.0, 0.0, 0.0]])[None, :],
        ])
        b_ub = np.concatenate([np.array(cuts_rhs), [budget]])
        bounds = [(0.0, 128.0)] * (2 * K) + [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]

        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            print("  LP status:", res.message)
            break
        x = res.x
        b = x[:K] - x[K:2 * K]
        gamma = x[2 * K] - x[2 * K + 1]
        t_lb = x[2 * K + 2]
        gap = best_U - t_lb
        if it % 10 == 0 or it == max_iters - 1 or gap < 2e-7:
            print(f"  iter={it:3d} | best_U={best_U:.9f} | lb={t_lb:.9f} | gap={gap:.2e} | sum|b|={np.sum(np.abs(best_b)):.3f} | g={best_g:.7f}", flush=True)
        if gap < 2e-7 and it > 5:
            break
    return best_b, best_g, best_U


def main():
    k_list, eta, a0, z0, D, Z = load_full_bank()
    b_init = np.zeros(len(k_list))
    b_init[0] = 1.0
    print(f"Solving tail-aware LP over {len(k_list)} knots x {len(eta)} eta pts...", flush=True)
    b, gamma, val = solve_tail_aware_lp(a0, z0, D, Z, k_list, b_init, 0.0384, max_iters=160, budget=240.0)

    idx_sorted = np.argsort(-np.abs(b))
    keep = sorted([i for i in idx_sorted[:64] if abs(b[i]) > 1e-7])
    print(f"\nRefining with {len(keep)} active knots...", flush=True)
    b_sub, gamma_sub, val_sub = solve_tail_aware_lp(
        a0, z0, D[keep], Z[keep], k_list[keep], b[keep], gamma, max_iters=140, budget=240.0
    )

    regions = [{"k": round(float(k_list[i]), 10), "weight": round(float(w), 10)} for i, w in zip(keep, b_sub) if abs(w) > 1e-8]
    cert = {
        "version": 2,
        "method": "regions_parity",
        "regions": regions,
        "gamma": round(float(gamma_sub), 10),
    }
    exact_budget = sum((Fraction.from_float(abs(r["weight"])) for r in regions), Fraction())
    out_path = ROOT / "candidate_l4.json"
    out_path.write_text(json.dumps(cert, indent=2) + "\n")
    print(f"\nSaved {len(regions)} regions to {out_path} | predicted_U={val_sub:.9f} | exact_budget={float(exact_budget):.6f} | bytes={out_path.stat().st_size}")


if __name__ == "__main__":
    main()
