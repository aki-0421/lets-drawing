"""Detect separate ink runs before reducing an ordered contour to landmarks."""

from itertools import pairwise

import cv2
import numpy as np
from curves import stabilize_points
from inking import _chains, _continuous
from turns import corners


def skeleton(mask):
    binary = np.pad((mask > 0).astype(np.uint8) * 255, 1)
    return cv2.ximgproc.thinning(binary, thinningType=cv2.ximgproc.THINNING_GUOHALL)[
        1:-1, 1:-1
    ]


def _corners(p, closed):
    """Identify a returning tip at the scale of a few pixels, not raster stairs."""
    n = len(p)
    span = min(10, max(1, n // 4))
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


def coverage(tone, threshold=205):
    """Recover the ink cores without merging neighboring antialiased edges."""
    # Retain the full grayscale ramp until after interpolation. A single
    # absolute cutoff creates alternating bridges and holes in narrow gaps.
    fine = cv2.resize(tone, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    peak = cv2.dilate(fine, np.ones((5, 5), np.uint8))
    seed = 256 - threshold
    support = (fine >= np.maximum(seed * 0.52, peak * 0.63)).astype(np.uint8)
    # Hysteresis keeps a pale continuation when it reaches a solid line.
    n, labels = cv2.connectedComponents(support)
    strong = np.bincount(labels[fine >= seed], minlength=n) > 0
    strong[0] = False
    support = strong[labels].astype(np.uint8)
    # Close only enclosed subpixel pinholes. Never dilate the whole image.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1 - support, connectivity=4)
    holes = stats[:, cv2.CC_STAT_AREA] <= 6
    holes[0] = False
    holes[np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = False
    support[holes[labels]] = 1
    return fine * support


def detect(alpha, tone=None, threshold=205):
    """Stable whole-image IDs, independent of the requested crop and spacing."""
    weight_map = coverage(alpha if tone is None else tone, threshold)
    thin = skeleton(weight_map)
    paths = []
    # Estimate the optical center between samples in the finer grid.
    density = weight_map.astype(np.float32)

    weight = np.maximum(cv2.boxFilter(density, -1, (3, 3), normalize=False), 1)
    horizontal = np.tile(np.array([-1, 0, 1], np.float32), (3, 1))
    dx = cv2.filter2D(density, -1, horizontal) / weight
    dy = cv2.filter2D(density, -1, horizontal.T) / weight
    del density, weight, weight_map
    # A half-pixel spur created at a junction is part of the shared tip.
    # Keep separate taps and short bridges between two different junctions.
    chains = [c for c in _chains(thin) if not (len(c[0]) <= 2 and c[1] != c[2])]
    walks = _continuous(chains)
    for segment in (s for chain, _, _ in walks for s in _open_walks(chain)):
        pixels = np.asarray(segment)
        x, y = pixels.T
        coords = pixels + 0.5 + np.column_stack([dx[y, x], dy[y, x]])
        for arc in _arcs(coords * 0.5):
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
        pos = 0.5 * np.array([x + 0.5 + dx[y, x], y + 0.5 + dy[y, x]])
        paths.append(pos + [[-0.125, 0], [0.125, 0]])
    # Preserve run IDs while transferring complete arms at ambiguous forks.
    return reroute(sorted(paths, key=len, reverse=True))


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


def _direction(path):
    distance = np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))
    index = min(len(path) - 1, 1 + np.searchsorted(distance, 7))
    v = path[index] - path[0]
    return v / max(np.linalg.norm(v), 1e-8)


def _compatible(a, b):
    """The two arms point out of the join, away from each other."""
    direction = -_direction(a)
    other = _direction(b)
    gap = b[0] - a[0]
    size = np.linalg.norm(gap)
    return (
        size <= 3
        and direction @ other >= np.cos(np.pi / 6)
        and (size < 0.5 or min(gap @ direction, gap @ other) >= 0.6 * size)
    )


def continuations(paths):
    """Propose local joins without deciding the artist's part or pen order."""
    grid = {}
    pairs = []
    for name, path in paths.items():
        for side in (path, path[::-1]):
            if np.linalg.norm(side[0] - side[-1]) < 2:
                continue
            x, y = np.floor(side[0] / 4).astype(int)
            for i in range(x - 1, x + 2):
                for j in range(y - 1, y + 2):
                    for prev, arm in grid.get((i, j), []):
                        if prev != name and _compatible(arm, side):
                            pairs.append(
                                {"lines": [prev, name], "at": side[0].round(3).tolist()}
                            )
            grid.setdefault((x, y), []).append((name, side))
    return pairs


def connect(paths):
    """Orient compatible runs in the reviewed order for a single global fit."""
    path = paths[0]
    for i, other in enumerate(paths[1:]):
        choices = []
        for forward in (path, path[::-1]) if i == 0 else (path,):
            for following in (other, other[::-1]):
                if _compatible(forward[::-1], following):
                    choices.append((forward, following))
        if len(choices) != 1:
            raise ValueError(
                "Choose a unique continuation within 3px and 30 degrees. Keep returning tips separate"
            )
        a, b = choices[0]
        if np.linalg.norm(a[-1] - b[0]) < 0.5:
            path = np.vstack([a[:-1], (a[-1] + b[0]) / 2, b[1:]])
        else:
            path = np.vstack([a, b])
    return path


def _outward(p):
    # Ignore the last few mixed pixels at a fork. Use a longer baseline
    # on each arm, ending at the next junction when one is close.
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p[:48], axis=0), axis=1))]
    if d[-1] < 9:
        return None

    def at(x):
        return np.array([np.interp(x, d, axis) for axis in p[: len(d)].T])

    v = at(min(15, d[-1])) - at(2.5)
    return v / max(np.linalg.norm(v), 1e-8)


def reroute(paths):
    """Keep the smooth through-contour at successive T junctions."""
    paths = list(paths)
    endpoints = {tuple(p[j]) for p in paths for j in (0, -1)}
    visits = {}
    for i, p in enumerate(paths):
        for j, xy in enumerate(map(tuple, p)):
            if xy in endpoints:
                visits.setdefault(xy, []).append((i, j))
    for xy in sorted(visits, key=lambda xy: (xy[1], xy[0])):
        rows = visits[xy]
        if len(rows) != 2:
            continue
        (a, i), (b, j) = sorted(
            rows, key=lambda v: v[1] not in (0, len(paths[v[0]]) - 1)
        )
        if a == b or i not in (0, len(paths[a]) - 1) or j in (0, len(paths[b]) - 1):
            continue
        start = i == 0
        arm = paths[a] if start else paths[a][::-1]
        before, after = paths[b][j::-1], paths[b][j:]
        av, bv, cv = map(_outward, (arm, before, after))
        if av is None or bv is None or cv is None:
            continue

        def angle(x, y):
            return np.degrees(np.arccos(np.clip(-x @ y, -1, 1)))

        old = angle(bv, cv)
        options = [angle(av, bv), angle(av, cv)]
        best = min(options)
        if best > 8 or old < 18 or old - best < 13 or corners(arm) or corners(paths[b]):
            continue
        move_before = options[0] < options[1]
        tail = before if move_before else after
        if np.linalg.norm(arm[-1] - tail[-1]) < 3:
            continue
        longer = np.vstack([arm[:0:-1], tail])
        # Transferring an arm must not introduce a revisit or close a loop.
        if len(set(map(tuple, longer))) != len(longer):
            continue
        if corners(longer):
            continue
        paths[a] = longer[::-1] if start else longer
        paths[b] = after if move_before else before[::-1]
        for key, entries in visits.items():
            visits[key] = [(k, v) for k, v in entries if k not in (a, b)]
        for k in (a, b):
            for v, key in enumerate(map(tuple, paths[k])):
                if key in visits:
                    visits[key].append((k, v))
    return paths
