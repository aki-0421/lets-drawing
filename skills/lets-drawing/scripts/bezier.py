"""Fit a single cubic to an artist's ordered samples, with fixed endpoints."""

import numpy as np


def evaluate(c, t):
    """Evaluate a cubic Bezier at several parameter values."""
    t = np.asarray(t)[:, None]
    s = 1 - t
    return s**3 * c[0] + 3 * t * s**2 * c[1] + 3 * t**2 * s * c[2] + t**3 * c[3]


def _fit(points, t, smoothing):
    p0, p3 = points[0], points[-1]
    if len(points) == 2:
        return np.linspace(p0, p3, 4)
    if len(points) == 3:
        # The three-point fit is underdetermined. Elevate a quadratic
        # instead of inventing an inflection at the middle landmark.
        u = t[1]
        q = (points[1] - (1 - u) ** 2 * p0 - u**2 * p3) / (2 * u * (1 - u))
        return np.array([p0, (p0 + 2 * q) / 3, (2 * q + p3) / 3, p3])
    s = 1 - t
    basis = np.column_stack((3 * s * s * t, 3 * s * t * t))
    rhs = points - s[:, None] ** 3 * p0 - t[:, None] ** 3 * p3
    # A small penalty on the second differences suppresses unstable
    # handles when samples cluster near a tip. Every sample participates.
    k = np.sqrt(smoothing * len(points))
    lhs = np.vstack([basis, k * np.array([[2.0, -1.0], [-1.0, 2.0]])])
    rhs = np.vstack([rhs, k * p0, k * p3])
    handles = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
    return np.vstack([p0, handles, p3])


def fit_stroke(points, smoothing=0.00015):
    """Return one cubic and the residual for each input point, in canvas px."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError("Choose at least two finite (x, y) positions per stroke")
    if not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("Smoothing must be finite and nonnegative")
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
    if np.any(lengths < 0.001):
        raise ValueError("Remove consecutive duplicate points")
    if np.linalg.norm(p[0] - p[-1]) < 0.001:
        raise ValueError(
            "A stroke needs distinct endpoints. Use shared tips for a closed shape"
        )
    t = np.r_[0, np.cumsum(lengths) / lengths.sum()]
    best = None
    for _ in range(8):
        c = _fit(p, t, smoothing)
        delta = evaluate(c, t) - p
        error = np.linalg.norm(delta, axis=1)
        score = error @ error + smoothing * len(p) * np.sum(
            np.diff(c, n=2, axis=0) ** 2
        )
        if best is None or score < best[0]:
            best = score, c, error
        if len(p) <= 3 or error.max() < 0.001:
            break
        # Project each sample along the tangent. Ordered, bracketed updates
        # prevent adjacent samples swapping places near a sharp turn.
        tangent = 3 * (
            (1 - t[:, None]) ** 2 * (c[1] - c[0])
            + 2 * (t * (1 - t))[:, None] * (c[2] - c[1])
            + t[:, None] ** 2 * (c[3] - c[2])
        )
        dt = np.sum(delta * tangent, axis=1) / np.maximum(
            1e-12, np.sum(tangent * tangent, axis=1)
        )
        t[1:-1] = np.clip((t - dt)[1:-1], (t[:-2] + t[1:-1]) / 2, (t[1:-1] + t[2:]) / 2)
    return best[1], best[2]


def nearest_on_curve(curve, point):
    """Project onto a cubic by finding the extrema of squared distance."""
    from numpy.polynomial import Polynomial

    p, q, r, s = curve
    coeff = np.array(
        [p - point, 3 * (q - p), 3 * (p - 2 * q + r), s - 3 * r + 3 * q - p]
    )
    x, y = (Polynomial(axis) for axis in coeff.T)
    roots = (x * x.deriv() + y * y.deriv()).roots()
    t = np.array(
        [0.0, 1.0, *(v.real for v in roots if abs(v.imag) < 1e-7 and 0 < v.real < 1)]
    )
    candidates = evaluate(curve, t)
    return candidates[np.argmin(np.linalg.norm(candidates - point, axis=1))]
