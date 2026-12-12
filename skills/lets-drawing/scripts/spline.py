"""Fit a complete ink stroke with a curvature-continuous cubic B-spline."""

import itertools

import numpy as np

# Convert values sampled at 0, 1/3, 2/3 and 1 to Bezier control points.
_TO_CONTROLS = np.array(
    [[1, 0, 0, 0], [-5 / 6, 3, -1.5, 1 / 3], [1 / 3, -1.5, 3, -5 / 6], [0, 0, 0, 1]]
)


def _basis(t, knots):
    """Clamped endpoints and simple interior knots give C2 continuity."""
    k = np.pad(knots, (3, 3), mode="edge")
    x = t[:, None]
    basis = ((x >= k[:-1]) & (x < k[1:])).astype(float)
    for degree in range(1, 4):
        h = k[degree:] - k[:-degree]
        u = (x - k[:-degree]) / np.where(h > 0, h, 1)
        basis = u[:, :-1] * basis[:, :-1] + (1 - u[:, 1:]) * basis[:, 1:]
    basis[t == knots[-1], -1] = 1
    return basis


def _solve(p, t, knots, stiffness):
    h = np.diff(knots)
    probes = np.linspace(knots[:-1], knots[1:], 4, axis=1)
    design = _basis(np.r_[t, probes.ravel()], knots)
    spans = _TO_CONTROLS @ design[len(p) :].reshape(len(h), 4, -1)
    # Penalize bending over physical distance. Independent per-span handle
    # fits can otherwise amplify a tiny error at a join into a visible wave.
    bend = np.diff(spans, n=2, axis=1) * (6 * stiffness / h**1.5)[:, None, None]
    weights = np.sqrt(np.gradient(t))[:, None]
    lhs = np.vstack([design[: len(p)] * weights, bend.reshape(-1, spans.shape[-1])])
    rhs = np.vstack([p * weights, np.zeros((2 * len(h), 2))])
    rhs -= lhs[:, [0, -1]] @ p[[0, -1]]
    inner = np.linalg.lstsq(lhs[:, 1:-1], rhs, rcond=None)[0]
    controls = np.vstack([p[0], inner, p[-1]])
    errors = np.linalg.norm(design[: len(p)] @ controls - p, axis=1)
    return spans @ controls, errors


def approximate(points, tolerance):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Use a positive fit error")
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    t = np.r_[0, np.cumsum(lengths)]
    if len(points) == 2:
        return np.linspace(points[0], points[1], 4)[None], np.zeros(2)
    # Sparse straights also constrain the handles between distant landmarks.
    n = np.ceil(lengths / 8).astype(int)
    index = np.r_[0, np.cumsum(n)]
    u = np.interp(np.arange(index[-1] + 1), index, t)
    support = np.column_stack([np.interp(u, t, axis) for axis in points.T])
    knots = t[[0, -1]]
    minimum = max(2.0, tolerance * 6)
    while True:
        curves, errors = _solve(support, u, knots, (tolerance * 2.6) ** 2)
        more = []
        for a, b in itertools.pairwise(knots):
            if b - a < 2 * minimum:
                continue
            within = np.flatnonzero((u > a) & (u < b))
            if not len(within):
                continue
            peak = within[errors[within].argmax()]
            if errors[peak] > tolerance:
                inset = max(minimum, (b - a) / 5)
                more.append(np.clip(u[peak], a + inset, b - inset))
        if not more:
            return curves, errors[index]
        knots = np.sort(np.r_[knots, more])
