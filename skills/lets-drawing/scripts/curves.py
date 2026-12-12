"""Fit one continuous cubic path to an ordered sequence of pen positions."""

import math

import cv2
import numpy as np


def _tangents(points):
    # Estimate a shared tangent at each potential knot from both sides.
    n = len(points)
    closed = np.array_equal(points[0], points[-1])
    i = np.arange(n)
    radius = min(3, max(1, (n - 1) // 4))
    if closed:
        vector = points[(i + radius) % (n - 1)] - points[(i - radius) % (n - 1)]
    else:
        vector = (
            points[np.minimum(i + radius, n - 1)] - points[np.maximum(i - radius, 0)]
        )
    return vector / np.maximum(1e-9, np.linalg.norm(vector, axis=1)[:, None])


def _fit(points, tangent, distance, first, last):
    """Least-squares handle lengths along constrained endpoint tangents."""
    segment = points[first : last + 1]
    length = distance[last] - distance[first]
    t = ((distance[first : last + 1] - distance[first]) / length)[:, None]
    a, b = segment[0], segment[-1]
    u, v = tangent[first], -tangent[last]
    left = 3 * t * (1 - t) ** 2
    right = 3 * t**2 * (1 - t)
    baseline = ((1 - t) ** 3 + left) * a + (t**3 + right) * b
    matrix = np.column_stack(((left * u).ravel(), (right * v).ravel()))
    handles = np.linalg.lstsq(matrix, (segment - baseline).ravel(), rcond=None)[0]
    # Parallel or ill-conditioned tangents otherwise produce loops.
    handles = np.where(
        (handles < length * 0.05) | (handles > length * 0.8), length / 3, handles
    )
    curve = baseline + left * handles[0] * u + right * handles[1] * v
    errors = np.linalg.norm(curve - segment, axis=1)
    peak = int(errors.argmax())
    return (a, a + handles[0] * u, b + handles[1] * v, b), first + peak, errors[peak]


def fit_curve(points, tolerance=0.85):
    """Return connected cubic spans, keeping the two pen endpoints fixed."""
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive")
    raw = np.asarray(points, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 2 or not np.isfinite(raw).all():
        raise ValueError("Expected finite (x,y) samples")
    raw = raw[np.r_[True, np.any(np.diff(raw, axis=0), axis=1)]]
    if len(raw) < 2:
        raise ValueError("A curve needs two distinct positions")
    closed = np.array_equal(raw[0], raw[-1])
    if len(raw) >= 7:
        # Reduce subpixel staircase noise along the stroke, never across x/y.
        pad = np.pad(raw, ((4, 4), (0, 0)), mode="wrap" if closed else "edge")
        smooth = cv2.GaussianBlur(pad, (1, 9), sigmaX=0, sigmaY=1.35)[4:-4]
        shift = smooth - raw
        # Do not round off deliberate bends or unevenly spaced landmarks.
        raw += shift / np.maximum(1, np.linalg.norm(shift, axis=1)[:, None] / tolerance)
        raw[[0, -1]] = np.asarray(points)[[0, -1]]
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    tangents = _tangents(raw)
    ranges = [(0, len(raw) - 1)]
    curves = []
    while ranges:
        first, last = ranges.pop()
        span, split, error = _fit(raw, tangents, distances, first, last)
        if error > tolerance and first < split < last:
            # Subdivide the fit, not the pen action. Both sides use the same
            # tangent at the join. Keep pathological splits away from the tips.
            inset = max(1, (last - first) // 8)
            split = max(first + inset, min(last - inset, split))
            ranges.extend([(split, last), (first, split)])
        else:
            curves.append(span)
    return np.array(curves)


def path_data(curves):
    def xy(pt):
        return f"{pt[0]:.3f},{pt[1]:.3f}"

    return (
        "M"
        + xy(curves[0, 0])
        + "".join(f"C{xy(a)} {xy(b)} {xy(end)}" for _, a, b, end in curves)
    )


def smooth_path(points, tolerance=0.85):
    """Use ordered samples as a single SVG stroke in a drawing recipe."""
    return path_data(fit_curve(points, tolerance))
