"""Fit and edit open pen paths made of tangent-connected cubic spans."""

import numpy as np


def evaluate(c, t):
    """A path gives every span an equal portion of the parameter range."""
    t = np.asarray(t)
    if c.ndim == 3:
        u = t * len(c)
        i = np.clip(np.floor(u).astype(int), 0, len(c) - 1)
        c, t = c[i].transpose(1, 0, 2), u - i
    t = t[:, None]
    s = 1 - t
    return s**3 * c[0] + 3 * t * s**2 * c[1] + 3 * t**2 * s * c[2] + t**3 * c[3]


def samples(spans, spacing=0.45):
    """Limit distance per sample even when adjacent spans differ in length."""
    speed = 3 * np.linalg.norm(np.diff(spans, axis=1), axis=2).max(axis=1)
    counts = np.maximum(8, np.ceil(speed / spacing).astype(int))
    ts = np.concatenate(
        [(i + np.arange(n) / n) / len(spans) for i, n in enumerate(counts)] + [[1.0]]
    )
    xy = evaluate(spans, ts)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    return ts, xy, arc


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

    if curve.ndim == 3:
        return min(
            (nearest_on_curve(c, point) for c in curve),
            key=lambda xy: np.linalg.norm(xy - point),
        )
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


def has_loop(curve):
    """Analytically test for P(t) = P(u), with distinct t,u in [0,1]."""
    if curve.ndim == 3:
        if any(has_loop(c) for c in curve):
            return True
        for i, c in enumerate(curve):
            for j in range(i + 1, len(curve)):
                d = curve[j]
                if j == i + 1:
                    # Most consecutive spans lie on opposite sides of the
                    # normal through the knot and only share that endpoint.
                    tangent = d[1] - d[0]
                    if np.all((c[:-1] - d[0]) @ tangent < 0) and np.all(
                        (d[1:] - d[0]) @ tangent > 0
                    ):
                        continue
                if any(j != i + 1 or t < 1 - 1e-5 for t in crossings(c, d)):
                    return True
        return False
    p, q, r, s = np.asarray(curve, dtype=float)
    if np.linalg.norm(p - s) < 0.001:
        return True
    a, b, c = s - 3 * r + 3 * q - p, 3 * (p - 2 * q + r), 3 * (q - p)
    # Factor out (t-u). The remaining vector equation is linear in
    # t*t+t*u+u*u and t+u, including for intersections between samples.
    system = np.column_stack((a, b))
    if np.linalg.matrix_rank(system) == 2:
        square, total = np.linalg.solve(system, -c)
        disc = 4 * square - 3 * total**2
        if disc < 0:
            return False
        root = np.sqrt(disc)
        return bool(total - root >= -1e-9 and total + root <= 2 + 1e-9)
    # Collinear controls can double back over the same part of a line.
    axis = (s - p) / np.linalg.norm(s - p)
    if np.max(np.abs((curve - p) @ np.array([-axis[1], axis[0]]))) > 1e-6:
        return False
    speed = np.polynomial.Polynomial([c @ axis, 2 * b @ axis, 3 * a @ axis])
    samples = [0.0, 1.0, *(v for v in speed.deriv().roots() if 0 < v < 1)]
    return min(speed(x) for x in samples) < -1e-7


def reviewed_fit(points, smoothing=0.00015, outlier=4):
    """Exclude at most one isolated, unsupported internal sample per stroke."""
    p = np.asarray(points, dtype=float)
    curve, errors = fit_stroke(p, smoothing)
    excluded = None
    if outlier and len(p) >= 6 and errors.max() >= outlier * 0.5:
        best = float("inf")
        for i in range(1, len(p) - 1):
            if np.linalg.norm(p[i - 1] - p[i + 1]) < 0.001:
                continue
            other = np.delete(p, i, axis=0)
            trial, remaining = fit_stroke(other, smoothing)
            distance = float(np.linalg.norm(nearest_on_curve(trial, p[i]) - p[i]))
            rms = float(np.sqrt(np.mean(remaining**2)))
            if (
                distance > max(outlier, 5 * rms, 2 * remaining.max())
                and rms < 0.45 * np.sqrt(np.mean(errors**2))
                and rms < best
                and not has_loop(trial)
            ):
                best = rms
                excluded = i
                chosen = trial, np.insert(remaining, i, distance)
        if excluded is not None:
            curve, errors = chosen
    if has_loop(np.round(curve, 3)):
        raise ValueError(
            "Loop or self-intersection. Recheck sample order or use separate open arcs"
        )
    return curve, errors, excluded


def derivative(c, t):
    return 3 * (
        (1 - t) ** 2 * (c[1] - c[0])
        + 2 * (1 - t) * t * (c[2] - c[1])
        + t * t * (c[3] - c[2])
    )


def subcurve(c, left, right):
    """Exact restriction to a parameter interval, retaining both tangents."""
    if c.ndim == 3:
        a, b = left * len(c), right * len(c)
        return np.asarray(
            [
                subcurve(span, max(0, a - i), min(1, b - i))
                for i, span in enumerate(c)
                if min(i + 1, b) - max(i, a) > 1e-9
            ]
        )
    p, q = evaluate(c, np.array([left, right]))
    scale = (right - left) / 3
    return np.array(
        [p, p + scale * derivative(c, left), q - scale * derivative(c, right), q]
    )


def crossings(c, d):
    """Find crossing parameters on c, then refine the two curves jointly."""
    if c.ndim == 3 or d.ndim == 3:
        c, d = c.reshape(-1, 4, 2), d.reshape(-1, 4, 2)
        hits = sorted(
            (i + t) / len(c)
            for i, a in enumerate(c)
            for b in d
            for t in crossings(a, b)
        )
        return [v for i, v in enumerate(hits) if not i or v - hits[i - 1] > 1e-6]
    if np.any(c.max(axis=0) < d.min(axis=0)) or np.any(d.max(axis=0) < c.min(axis=0)):
        return []
    grid = np.linspace(0, 1, 129)
    a, b = evaluate(c, grid), evaluate(d, grid)
    low, high = np.minimum(a[1:], a[:-1]), np.maximum(a[1:], a[:-1])
    other_low, other_high = np.minimum(b[1:], b[:-1]), np.maximum(b[1:], b[:-1])
    candidates = np.all(
        (low[:, None] <= other_high + 0.2) & (high[:, None] >= other_low - 0.2), axis=2
    )
    result = []
    for i, j in np.argwhere(candidates):
        t, u = (i + 0.5) / 128, (j + 0.5) / 128
        for _ in range(10):
            delta = evaluate(c, np.array([t]))[0] - evaluate(d, np.array([u]))[0]
            if np.linalg.norm(delta) < 1e-6:
                if (
                    -1e-8 <= t <= 1 + 1e-8
                    and -1e-8 <= u <= 1 + 1e-8
                    and all(abs(k - t) > 1e-5 for k in result)
                ):
                    result.append(float(np.clip(t, 0, 1)))
                break
            jac = np.column_stack((derivative(c, t), -derivative(d, u)))
            if abs(np.linalg.det(jac)) < 1e-9:
                break
            step = np.linalg.solve(jac, delta)
            t, u = t - step[0], u - step[1]
            if not (-0.1 <= t <= 1.1 and -0.1 <= u <= 1.1):
                break
    return sorted(result)


def fit_run(points, tolerance=0.65):
    """Fit the selected run without dropping landmarks or lifting the pen."""
    from spline import approximate

    p = np.asarray(points, dtype=float)
    if len(p) < 2 or np.any(np.linalg.norm(np.diff(p, axis=0), axis=1) < 0.001):
        raise ValueError("Choose distinct, ordered positions for a pen stroke")
    if np.linalg.norm(p[0] - p[-1]) < 0.001:
        raise ValueError("Use two open arcs with shared tips for a closed outline")
    if len(p) > 2:
        direction = np.diff(p, axis=0)
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        if np.any((direction[1:] * direction[:-1]).sum(axis=1) < -0.97):
            raise ValueError("Loop or reversal. Review the two sides separately")
    spans, errors = approximate(p, tolerance)
    if has_loop(np.round(spans, 3)):
        raise ValueError("Loop or self-intersection. Review the two sides separately")
    return spans, errors
