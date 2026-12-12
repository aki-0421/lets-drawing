"""Detect separate ink runs before reducing an ordered contour to landmarks."""

from itertools import pairwise

import cv2
import numpy as np
from curves import stabilize_points
from inking import _chains, _continuous


def skeleton(mask):
    binary = np.pad((mask > 0).astype(np.uint8) * 255, 1)
    return cv2.ximgproc.thinning(binary, thinningType=cv2.ximgproc.THINNING_GUOHALL)[
        1:-1, 1:-1
    ]


def _corners(p, closed):
    """Identify a returning tip at the scale of a few pixels, not raster stairs."""
    n = len(p)
    span = min(6, max(1, n // 4))
    indices = np.arange(n)
    if not closed:
        indices = indices[span:-span]
    a = p[indices] - p[(indices - span) % n]
    b = p[(indices + span) % n] - p[indices]
    turn = (a * b).sum(axis=1) / np.maximum(
        1e-9, np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    )
    corners = []
    for i in np.argsort(turn, kind="stable"):
        if turn[i] > 0.12:
            break
        k = int(indices[i])
        if all(
            min(abs(k - j), n - abs(k - j) if closed else n) > span for j in corners
        ):
            corners.append(k)
    return sorted(corners)


def _open_walks(chain):
    # A junction can be visited twice along a self-crossing chain. Lift the
    # pen at that junction before processing the enclosed arc separately.
    seen = {}
    start = 0
    for i, xy in enumerate(chain):
        if xy in seen:
            j = seen[xy]
            if j > start:
                yield chain[start : j + 1]
            yield chain[j : i + 1]
            start = i
            seen.clear()
        seen[xy] = i
    if start < len(chain) - 1:
        yield chain[start:]


def _arcs(p):
    closed = np.array_equal(p[0], p[-1])
    if closed:
        p = p[:-1]
    corners = _corners(p, closed)
    if closed:
        if not corners:
            corners = [0]
        if len(corners) == 1:
            corners.append((corners[0] + len(p) // 2) % len(p))
            corners.sort()
        # Start at a real endpoint of a hair lock. Its two sides are
        # independent open paths even when they share BOTH endpoints.
        p = np.vstack((p, p[: corners[0] + 1]))
        cuts = [*corners, len(p) - 1]
    else:
        cuts = [0, *corners, len(p) - 1]
    for a, b in pairwise(cuts):
        if b > a:
            yield p[a : b + 1]


def detect(alpha):
    """Stable whole-image IDs, independent of the requested crop and spacing."""
    thin = skeleton(alpha)
    paths = []
    # Subpixel refinement uses the same offset at a shared junction.
    density = alpha.astype(np.float32)

    def offset(kernel):
        return cv2.filter2D(density, -1, kernel) / weight

    weight = np.maximum(cv2.boxFilter(density, -1, (3, 3), normalize=False), 1)
    horizontal = np.tile(np.array([-1, 0, 1], np.float32), (3, 1))
    dx, dy = offset(horizontal), offset(horizontal.T)
    walks = _continuous(list(_chains(thin)))
    for segment in (s for chain, _, _ in walks for s in _open_walks(chain)):
        pixels = np.asarray(segment)
        x, y = pixels.T
        coords = pixels + 0.5 + 0.8 * np.column_stack([dx[y, x], dy[y, x]])
        for arc in _arcs(coords):
            if np.linalg.norm(arc[-1] - arc[0]) >= 0.001:
                paths.append(arc)
    # Preserve single-pixel accents as short pen taps, also subject to review.
    count = cv2.boxFilter(
        (thin > 0).astype(np.uint8),
        -1,
        (3, 3),
        normalize=False,
        borderType=cv2.BORDER_CONSTANT,
    )
    for y, x in np.argwhere((thin > 0) & (count == 1)):
        paths.append(np.array([[x + 0.375, y + 0.5], [x + 0.625, y + 0.5]]))
    return sorted(paths, key=len, reverse=True)


def simplify(path, step=5, tolerance=0.55):
    """Bound chord error and keep extra samples where the tangent turns."""
    if (
        not np.isfinite(step)
        or step < 2
        or not np.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError("Use step >= 2 and positive curve error")
    p = stabilize_points(path, 2)
    # Remove residual alternating pixel steps before measuring curvature.
    if len(p) >= 5:
        p[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    indices = {0, len(p) - 1}
    spans = [(0, len(p) - 1)]
    while spans:
        a, b = spans.pop()
        if b <= a + 1:
            continue
        chord = p[b] - p[a]
        delta = p[a + 1 : b] - p[a]
        u = np.clip((delta @ chord) / max(1e-9, chord @ chord), 0, 1)
        error = np.linalg.norm(delta - u[:, None] * chord, axis=1)
        peak = int(np.argmax(error))
        if error[peak] <= tolerance:
            continue
        split = a + 1 + peak
        indices.add(split)
        spans.extend([(a, split), (split, b)])
    # Even a shallow bend needs support on both sides of its apex. Long
    # straight chords only need sparse registration points.
    for a, b in pairwise(sorted(indices)):
        length = distances[b] - distances[a]
        lo = max(0, a - 5)
        hi = min(len(p) - 1, b + 5)
        v = p[min(a + 5, b)] - p[lo]
        w = p[hi] - p[max(b - 5, a)]
        cosine = np.dot(v, w) / max(1e-9, np.linalg.norm(v) * np.linalg.norm(w))
        spacing = step if cosine < 0.975 else (2 * step if cosine < 0.997 else 6 * step)
        if len(indices) == 2 and length >= 6 * step:
            spacing = 6 * step
        count = int(np.ceil(length / spacing))
        if count > 1:
            indices.update(
                np.searchsorted(
                    distances, np.linspace(distances[a], distances[b], count + 1)[1:-1]
                )
            )
    return p[sorted(indices)]
