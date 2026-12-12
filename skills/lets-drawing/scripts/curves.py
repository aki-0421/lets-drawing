"""Fit one continuous cubic path to an ordered sequence of pen positions."""

import math

import cv2
import numpy as np


def _tangents(points, landmarks=False):
    # Estimate a shared tangent at each potential knot from both sides.
    n = len(points)
    if landmarks:
        # The spacing on either side of a selected apex can differ by 10x.
        # Give the two incident directions equal influence on its tangent.
        edges = np.diff(points, axis=0)
        edges /= np.maximum(np.linalg.norm(edges, axis=1)[:, None], 1e-9)
        v = np.vstack([edges[0], edges[:-1] + edges[1:], edges[-1]])
        return v / np.maximum(1e-9, np.linalg.norm(v, axis=1)[:, None])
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
    return (a, a + handles[0] * u, b + handles[1] * v, b), first + peak, errors


def stabilize_points(points, radius=3):
    """Filter by arc length while anchoring tips, corners and closed seams."""
    if not math.isfinite(radius) or radius < 0:
        raise ValueError("Stabilization radius must be finite and nonnegative")
    raw = np.asarray(points, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 2 or len(raw) < 2 or not np.isfinite(raw).all():
        raise ValueError("Expected at least two finite (x,y) samples")
    raw = raw[np.r_[True, np.any(np.diff(raw, axis=0), axis=1)]]
    if len(raw) < 2:
        raise ValueError("A curve needs two distinct positions")
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    if not radius or len(raw) < 4 or distance[-1] < 5:
        return raw

    # Sample at uniform travel intervals. Avoid bias from dense input events
    # at slow bends or from diagonal steps in the source skeleton.
    grid = np.linspace(0, distance[-1], int(np.ceil(distance[-1])) + 1)
    path = np.column_stack([np.interp(grid, distance, v) for v in raw.T])
    sigma = min(radius, distance[-1] / 8)
    closed = np.array_equal(raw[0], raw[-1])
    if closed:
        path = path[:-1]
    pad = max(2, math.ceil(6 * sigma))
    padding = ((pad, pad), (0, 0))
    extended = (
        np.pad(path, padding, mode="wrap")
        if closed
        else np.pad(path, padding, mode="reflect", reflect_type="odd")
    )

    def gaussian(values):
        return cv2.GaussianBlur(
            values, (1, 2 * math.ceil(3 * sigma) + 1), sigmaX=0, sigmaY=sigma
        )

    # Compensate for curvature shrinkage from the first Gaussian pass.
    filtered = gaussian(extended)
    shift = (2 * filtered - gaussian(filtered) - extended)[pad:-pad]
    span = max(2, round(2 * sigma))
    before = path - extended[pad - span : pad - span + len(path)]
    after = extended[pad + span : pad + span + len(path)] - path
    norm = np.linalg.norm(before, axis=1) * np.linalg.norm(after, axis=1)
    cosine = np.sum(before * after, axis=1) / np.maximum(1e-9, norm)
    # A sustained turn is a design feature. Pin the vertex and taper the
    # correction around it, as at an endpoint.
    strength = np.clip((cosine - 0.2) / 0.55, 0, 1)
    if not closed:
        strength *= np.clip(np.minimum(grid, grid[-1] - grid) / sigma, 0, 1)
    shift /= np.maximum(1, np.linalg.norm(shift, axis=1)[:, None] / sigma)
    shift *= strength[:, None]
    if closed:
        shift = np.vstack([shift, shift[0]])
    result = raw + np.column_stack([np.interp(distance, grid, v) for v in shift.T])
    result[[0, -1]] = raw[[0, -1]]
    return result


def sample_path(path):
    """Uniformly sample one existing Skia stroke including both endpoints."""
    import skia

    measure = skia.PathMeasure(path, False, 4)
    length = measure.getLength()
    if length <= 0:
        raise ValueError("Expected a non-empty stroke")
    return np.array(
        [
            tuple(measure.getPosTan(float(s))[0])
            for s in np.linspace(0, length, math.ceil(length) + 1)
        ]
    )


def fit_curve(points, tolerance=0.85, stabilize=3):
    return fit_spans(points, tolerance, stabilize)[0]


def fit_spans(points, tolerance, stabilize, *, landmarks=False):
    """Return connected cubic spans, keeping the two pen endpoints fixed."""
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Tolerance must be positive")
    raw = stabilize_points(points, stabilize)
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    tangents = _tangents(raw, landmarks)
    ranges = [(0, len(raw) - 1)]
    curves = []
    residuals = np.zeros(len(raw))
    while ranges:
        first, last = ranges.pop()
        span, split, error = _fit(raw, tangents, distances, first, last)
        if error.max() > tolerance and first < split < last:
            # Subdivide the fit, not the pen action. Both sides use the same
            # tangent at the join. Keep pathological splits away from the tips.
            inset = max(1, (last - first) // 8)
            split = max(first + inset, min(last - inset, split))
            ranges.extend([(split, last), (first, split)])
        else:
            curves.append(span)
            residuals[first : last + 1] = error
    return np.array(curves), residuals


def path_data(curves):
    def xy(pt):
        return f"{pt[0]:.3f},{pt[1]:.3f}"

    return (
        "M"
        + xy(curves[0, 0])
        + "".join(f"C{xy(a)} {xy(b)} {xy(end)}" for _, a, b, end in curves)
    )


def smooth_path(points, tolerance=0.85, stabilize=3):
    """Use ordered samples as a single SVG stroke in a drawing recipe."""
    return path_data(fit_curve(points, tolerance, stabilize))
