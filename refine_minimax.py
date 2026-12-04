"""Minimax eigenvalue-loss evaluation helper for cutting-plane LP optimization."""
import numpy as np


def eval_all(a_all, z0_conj, D_all, Z_all, b, gamma):
    """Evaluate the backflow eigenvalue loss and intermediate quantities across the frequency grid.

    For each grid point (plus asymptotic endpoints), computes:
      d = b @ D_all
      z = z0_conj + b @ Z_all + gamma
      diff = a_all - d
      rad = sqrt(diff^2 + 4 |z|^2)
      f = 0.5 * (rad - a_all - d) = -lambda_min(M(eta))
    """
    d = b @ D_all
    z = z0_conj + b @ Z_all + gamma
    diff = a_all - d
    rad = np.hypot(diff, 2.0 * np.abs(z))
    f = 0.5 * (rad - a_all - d)
    return f, d, z, diff, rad
