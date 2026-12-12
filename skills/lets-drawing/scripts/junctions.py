"""Solve real intersections of ink curves, including forward continuations."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from bezier import crossings, derivative, evaluate, fit_run, has_loop, samples, subcurve
from curves import path_data, stabilize_points
from linework import _outward
from turns import ReverseBend, check_bends, split_runs


def extend(spans, targets, hint, *, start=False, limit=12):
    """Continue the terminal cubic to the first forward hit, preserving its shape."""
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError("Specify a positive contact radius")
    path = spans[::-1, ::-1] if start else spans
    c = path[-1]
    v = derivative(c, 1)
    speed = np.linalg.norm(v)
    if speed < 1e-5:
        raise ValueError("Unstable end tangent. Choose another interior point")
    distance = np.linalg.norm(c[-1] - hint)
    length = distance + limit
    step = 1.35 * length / speed
    # The hint only limits the search. It never participates in the fit.
    extension = subcurve(c, 1, 1 + step)
    hits = sorted(t for target in targets for t in crossings(extension[None], target))
    if not hits:
        raise ValueError(
            "No forward intersection. The hint may be too far or on another line"
        )
    stop = 1 + step * hits[0]
    result = subcurve(c, 0, stop)
    if np.linalg.norm(result[-1] - hint) > limit:
        raise ValueError("The first intersection is too far from the contact hint")
    for u in np.linspace(1, stop, 9):
        dv = derivative(c, u)
        if dv @ v < 0.6 * speed * np.linalg.norm(dv):
            raise ValueError("The extension turns away. Choose another interior point")
    joined = np.vstack([path[:-1], result[None]])
    if has_loop(np.round(joined, 3)):
        raise ValueError("Loop in contact extension")
    return joined[::-1, ::-1] if start else joined


def _junctions(parts):
    # Only shared skeleton vertices establish topology. Near parallel strands
    # stay independent even when their antialiased edges touch.
    owners = defaultdict(list)
    for name, path in parts.items():
        for index, pt in enumerate(path.round(3).tolist()):
            side = 0 if index == 0 else (-1 if index == len(path) - 1 else None)
            owners[tuple(pt)].append((name, side))
    for xy, entries in owners.items():
        for (a, i), (b, j) in combinations(entries, 2):
            if a == b:
                continue
            if i is None and j is not None:
                yield b, j, a, i, np.asarray(xy)
            else:
                yield a, i, b, j, np.asarray(xy)


def _parallel(branch, side, through, hint):
    arm = _outward(branch if side == 0 else branch[::-1])
    if arm is None:
        return False
    index = np.argmin(np.linalg.norm(through - hint, axis=1))
    others = (_outward(through[index:]), _outward(through[index::-1]))
    return any(v is not None and arm @ v > np.cos(np.radians(20)) for v in others)


# Keep the numbered positions farther out than the mixed ridge samples.
# Both radii are in source pixels, independent of spacing, crop and zoom.
CLEARANCE = 5.0
MIXED_RADIUS = 3.0


def continuation(c, length):
    """Continue the same cubic, limiting curvature on very short terminal spans."""
    tangent = derivative(c, 1)
    speed = np.linalg.norm(tangent)
    if speed < 1e-5:
        raise ValueError("Unstable end tangent. Choose another interior point")
    unit = tangent / speed
    normal = np.array([-unit[1], unit[0]])
    curvature = 6 * (c[-1] - 2 * c[-2] + c[-3]) @ normal / speed**2
    # Preserve the sense of rotation, easing the curvature towards zero.
    # An unbounded polynomial extrapolation can curl back across the lock.
    bend = np.clip(curvature * length, -1.0, 1.0)
    controls = np.arange(4)[:, None] * unit / 3
    controls += np.array([0, 0, 1, 2])[:, None] * normal * bend / 6
    travel = np.diff(evaluate(controls, np.linspace(0, 1, 17)), axis=0)
    return c[-1] + controls * (length / np.linalg.norm(travel, axis=1).sum())


def overdraw(spans, side=None):
    """Add half the visible arc length, directed at the selected tip if any."""
    length = samples(spans)[2][-1]
    extra = length * (0.25 if side is None else 0.5)
    parts = [spans]
    if side != "end":
        parts.insert(0, continuation(spans[0, ::-1], extra)[None, ::-1])
    if side != "start":
        parts.append(continuation(spans[-1], extra)[None])
    return np.concatenate(parts)


def pen_motion(spans, side=None):
    full = overdraw(spans, side)
    return {
        "path": path_data(full),
        "visible": [
            0 if side == "end" else 1 / len(full),
            1 if side == "start" else (len(full) - 1) / len(full),
        ],
    }


def joined_tip(first, second, near=None):
    """Find a transverse intersection near the two reviewed ends, never snap."""
    a, b = (overdraw(c, "end") for c in (first, second))

    def candidates(c, d):
        ts, _, arc = samples(c)
        nominal = np.interp(1 - 1 / len(c), ts, arc)
        for t in crossings(c, d):
            # A crossing deep inside a stroke belongs to a different feature.
            if np.interp(t, ts, arc) < 0.8 * nominal or t >= 1 - 1e-6:
                continue
            part = subcurve(c, 0, t)
            yield part, part[-1, -1], derivative(part[-1], 1)

    matches = []
    right = list(candidates(b, a))
    for left, xy, v in candidates(a, b):
        for other, pt, w in right:
            if np.linalg.norm(xy - pt) > 0.001:
                continue
            # Two tangent curves can touch without changing sides.
            if abs(v[0] * w[1] - v[1] * w[0]) <= 1e-4 * np.linalg.norm(
                v
            ) * np.linalg.norm(w):
                continue
            matches.append((xy, left, other))
    if not matches:
        raise ValueError(
            "No crossing at the selected tips. Keep separate curves or review the points"
        )
    if len(matches) > 1 and near is None:
        raise ValueError("Multiple tip crossings. Select one with near")
    xy, left, right = min(
        matches, key=lambda m: np.linalg.norm(m[0] - near) if near is not None else 0
    )
    if any(has_loop(c.round(3)) for c in (left, right)):
        raise ValueError("Loop in tip extension")
    return xy, left, right


class Junctions:
    """Separate skeleton topology from the positions that can guide the pen."""

    def __init__(self, parts):
        self.pairs = list(_junctions(parts))
        self.zones = defaultdict(list)
        self.ends = {}
        for a, i, b, j, hint in self.pairs:
            if j is not None:
                continue  # Shared tips and intentional corners remain selectable.
            self.zones[a].append(hint)
            self.zones[b].append(hint)
            if i is not None:
                self.ends[a, i] = (b, hint, _parallel(parts[a], i, parts[b], hint))

    def clear(self, points, names, radius=CLEARANCE):
        keep = np.ones(len(points), dtype=bool)
        for name in names:
            for center in self.zones.get(name, ()):
                keep &= np.linalg.norm(points - center, axis=1) > radius
        return keep

    def support(self, path, names):
        """Discard mixed pixels before filtering, including on the through stroke."""
        if not any(name in self.zones for name in names):
            return path
        length = np.linalg.norm(np.diff(path, axis=0), axis=1).sum()
        # Keep evidence for tiny bridges between junctions. The public page
        # always uses the full clearance, even if a bridge has no safe label.
        keep = self.clear(path, names, min(MIXED_RADIUS, length * 0.25))
        for i in (0, -1):
            if self.contact(path[i], names) is None:
                keep[i] = True
        return path[keep] if keep.sum() >= 2 else path[[0, -1]]

    def contact(self, point, names):
        for key in names:
            for side in (0, -1):
                end = self.ends.get((key, side))
                if end and np.linalg.norm(point - end[1]) < 0.001:
                    return end

    def finish(self, shape, path, names, targets, skip=()):
        """Only a terminating arm is cut. Keep the crossing curve intact."""
        solved = {}
        for side in (0, -1):
            contact = self.contact(path[side], names)
            if side in skip or contact is None:
                continue
            target, hint, parallel = contact
            arm = shape[::-1, ::-1] if side == 0 else shape
            c = arm[-1]
            delta = hint - c[-1]
            distance = np.linalg.norm(delta)
            if distance < 0.001:
                continue
            if not parallel and target in targets:
                try:
                    shape = extend(
                        shape, [targets[target]], hint, start=side == 0, limit=2
                    )
                    solved[side] = target
                    continue
                except ValueError:
                    pass
            # No verified crossing. Recover only the reach along the pen's
            # own direction. A grazing arm stops short of the shared pixel.
            v = derivative(c, 1)
            reach = delta @ v / max(np.linalg.norm(v), 1e-5)
            if parallel:
                reach -= min(0.55, reach * 0.3)
            if reach > 0.01:
                tail = continuation(c, reach)
                arm = np.vstack([arm, tail[None]])
                shape = arm[::-1, ::-1] if side == 0 else arm
        if has_loop(shape.round(3)):
            raise ValueError("Loop in contact extension")
        return shape, solved


def prepare(runs, *, split=False, junctions=None):
    """Return fitted candidates, confirmed junctions and unresolved hints."""
    parts = runs if split else split_runs(runs)[0]
    junctions = junctions or Junctions(parts)
    shapes = {}
    unresolved = []
    for name, part in parts.items():
        try:
            interior = junctions.support(part, [name])
            p = stabilize_points(interior, 2.3).round(3)
            shapes[name] = fit_run(p)[0]
        except ValueError as exc:
            unresolved.append(
                {"lines": [name], "at": part[0].round(3).tolist(), "reason": str(exc)}
            )
    extended = {}
    for name, shape in list(shapes.items()):
        if (name, 0) not in junctions.ends and (name, -1) not in junctions.ends:
            continue
        try:
            shapes[name], solved = junctions.finish(shape, parts[name], [name], shapes)
            for side, other in solved.items():
                extended[name, side] = other
        except ValueError as exc:
            del shapes[name]
            unresolved.append(
                {
                    "lines": [name],
                    "at": parts[name][0].round(3).tolist(),
                    "reason": str(exc),
                }
            )
    for name, shape in list(shapes.items()):
        try:
            check_bends(shape.round(3), name)
        except ReverseBend as exc:
            del shapes[name]
            unresolved.append({"lines": [name], **exc.report})
    hits = {}
    for a, i, b, j, hint in junctions.pairs:
        if a not in shapes or b not in shapes:
            continue
        if j is None and i is not None and junctions.ends[a, i][2]:
            unresolved.append(
                {"lines": [a, b], "at": hint.tolist(), "reason": "approach"}
            )
            continue
        c, d = shapes[a], shapes[b]
        if i is not None and j is not None:
            kind = "tip"
            pts = [c[i, i]] if np.linalg.norm(c[i, i] - d[j, j]) < 0.002 else []
        else:
            kind = "cross" if i is None else "T"
            ts = crossings(c, d)
            pts = evaluate(c, ts) if ts else []
        xy = min(pts, key=lambda p: np.linalg.norm(p - hint), default=None)
        if xy is None or np.linalg.norm(xy - hint) > 2:
            unresolved.append(
                {
                    "lines": [a, b],
                    "at": hint.tolist(),
                    "reason": "No local intersection",
                }
            )
            continue
        hits[f"J{len(hits) + 1}"] = {
            "kind": kind,
            "lines": [a, b],
            "at": xy.round(3).tolist(),
            "extended": extended.get((a, i)) == b,
        }
    return shapes, hits, unresolved
