"""Pinned dilation-fiber solver v1.0.0. Requires NumPy 2.2.6; no SciPy.

The analytic reduction and bounds between samples and at infinity are described
in the task. Quadrature is audited numerically at three nested resolutions.
"""
import math
import numpy as np
from numpy.polynomial.legendre import leggauss

SOLVER_VERSION = "dilation-contour-1.0.0"
NUMPY_VERSION = "2.2.6"
NUMERICAL_PAD = 2e-6
AGREEMENT_TOL = 2e-7


def power_for(extent, step):
    return math.ceil(math.log2(2 * math.pi * max(1 / .0003, extent / .16) / step))


def region_values(k, extent, step, power, order):
    """Return normalized negative-quadrant region fiber (d_k, z_k)."""
    n = 1 << power
    dt = 2 * math.pi / (n * step)
    t = dt * np.arange(int(40 / dt) + 1)
    j = np.arange(-round(extent / step), round(extent / step) + 1)
    eta = j * step
    if k == 0:
        f = 1 / np.cosh(t)
        ft = np.fft.ifft(f, n=n) * (n * dt)
        integral = ft[j % n] - .5 * dt * f[0]
        return (1 + np.tanh(math.pi * eta / 2)) / 2, integral / (2j * math.pi)
    alpha = 1 / extent
    w = t + 1j * alpha
    f = np.exp(-2j * k / np.tanh(w)) / np.cosh(w)
    ft = np.fft.ifft(f, n=n) * (n * dt)
    horizontal = ft[j % n] - .5 * dt * f[0]
    del ft, f, w
    nodes, weights = leggauss(order)
    y = (nodes + 1) * (alpha / 2)
    weights = weights * (alpha / 2) / np.cos(y)
    vertical = np.empty(len(eta))
    for left in range(0, len(eta), 2048):
        e = eta[left:left + 2048]
        vertical[left:left + len(e)] = np.exp(-e[:, None] * y - 2 * k / np.tan(y)) @ weights
    off = (1j * vertical + np.exp(-eta * alpha) * horizontal) / (2j * math.pi)
    # The distributional singularity is removed analytically, before quadrature.
    v = np.tanh(t)
    h = np.empty(len(t), dtype=complex)
    h[0] = -2j * k
    h[1:] = np.expm1(-2j * k * v[1:]) / np.sinh(t[1:])
    ht = np.fft.ifft(h, n=n) * (n * dt)
    correction = (ht[j % n] - .5 * dt * h[0]).imag / math.pi
    diag = (1 + np.tanh(math.pi * eta / 2)) / 2 + correction
    return diag, off


def min_eigenvalue(a, d, z):
    return (a + d - np.hypot(a - d, 2 * abs(z))) / 2


def matrix_distance(x, y):
    """Gershgorin upper bound on the largest entrywise error matrix norm."""
    return float(np.max(np.maximum(abs(x[0] - y[0]), abs(x[1] - y[1])) + abs(x[2] - y[2])))


def analytic_bounds(regions, extent, step):
    s = math.fsum(abs(b) for k, b in regions) + 1e-13
    total = math.fsum(b for k, b in regions)
    d = math.fsum(abs(b) * (1.274 * k + .5 * k * k) for k, b in regions)
    # exp(-3 M) dominates the logistic remainder exp(-pi M).
    epsilon = math.exp(-3 * extent)
    off_plus = .319 * (1 + s) / extent
    off_minus = .319 * (1 + math.fsum(abs(b) if k == 0 else 3 * abs(b) for k, b in regions)) / extent + .16 * math.fsum(abs(b) * math.sqrt(k / extent) for k, b in regions)
    negative_tail = d / extent + abs(total) * epsilon + off_minus
    positive_tail = max(0., -min(1 - epsilon, total - d / extent - abs(total) * epsilon)) + off_plus
    # Linear interpolation of Hermitian matrices, followed by eigenvalue concavity.
    curvature = 1.35 * max(1., s) + .62 * (1 + s)
    interpolation = curvature * step * step / 8
    return negative_tail + 1e-12, positive_tail + 1e-12, interpolation + 1e-12


def solve(regions, extent=64, step=.02):
    if np.__version__ != NUMPY_VERSION:
        raise ValueError("this solver requires NumPy " + NUMPY_VERSION)
    power = power_for(extent, step)
    matrices = []
    # Accumulate independently regenerated fibers, without trusting submitted arrays.
    for resolution, order in enumerate((64, 96, 128)):
        a, az = region_values(0., extent, step, power + resolution, order)
        d = np.zeros_like(a)
        z = az.conjugate()
        for k, b in regions:
            if b == 0:
                continue
            if k == 0:
                kd, kz = a, az
            else:
                kd, kz = region_values(k, extent, step, power + resolution, order)
            d += b * kd
            z += b * kz
        matrices.append((a, d, z))
    # Each Simpson estimate uses two nested trapezoidal rules. The vertical
    # Gauss rules are also different, so their contribution is convergence-tested.
    estimates = [tuple((4 * matrices[i + 1][q] - matrices[i][q]) / 3 for q in range(3)) for i in (0, 1)]
    disagreement = matrix_distance(*estimates)
    if not math.isfinite(disagreement) or disagreement > AGREEMENT_TOL:
        raise ValueError("quadrature disagreement exceeds 2e-7")
    maxima = []
    locations = []
    for matrix in estimates:
        eig = min_eigenvalue(*matrix)
        index = int(np.argmin(eig))
        maxima.append(float(-eig[index]))
        locations.append(-extent + index * step)
    neg, pos, interpolation = analytic_bounds(regions, extent, step)
    # Score the worse resolution; numerical allowance is distinct from the
    # analytic interpolation and infinite-domain allowances.
    upper = max(maxima[0] + interpolation, maxima[1] + interpolation, neg, pos) + NUMERICAL_PAD
    if not math.isfinite(upper):
        raise ValueError("nonfinite recomputed bound")
    return {"upper_bound": upper, "sample_bounds": maxima, "sample_locations": locations,
            "negative_tail_bound": neg, "positive_tail_bound": pos,
            "interpolation_allowance": interpolation, "quadrature_disagreement": disagreement,
            "numerical_allowance": NUMERICAL_PAD, "fft_powers": [power, power + 1, power + 2],
            "solver_version": SOLVER_VERSION}
