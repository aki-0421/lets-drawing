"""Solve real intersections of ink curves, including forward continuations."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from bezier import crossings, derivative, evaluate, fit_run, has_loop, subcurve
from curves import stabilize_points
from linework import _outward
from turns import split_runs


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


def _fit(p):
    return fit_run(stabilize_points(p, 2.3).round(3))[0]


def _continue(branch, target, side, hint, clearance):
    oriented = branch if side == -1 else branch[::-1]
    arc = np.cumsum(np.linalg.norm(np.diff(oriented[::-1], axis=0), axis=1))
    if len(arc) < 2 or arc[-1] < 2:
        raise ValueError("Short contact")
    # Drop the contaminated end, including nearby samples sitting on the
    # crossing stroke. Keep the remainder as the only evidence of direction.
    count = min(
        len(arc) - 1, 1 + int(np.searchsorted(arc, min(clearance, arc[-1] * 0.3)))
    )
    c = _fit(oriented[:-count])
    c = extend(c, [target], hint, limit=1.5)
    return c if side == -1 else c[::-1, ::-1]


def _parallel(branch, side, through, hint):
    arm = _outward(branch if side == 0 else branch[::-1])
    if arm is None:
        return False
    index = np.argmin(np.linalg.norm(through - hint, axis=1))
    others = (_outward(through[index:]), _outward(through[index::-1]))
    return any(v is not None and arm @ v > np.cos(np.radians(20)) for v in others)


def prepare(runs, *, split=False):
    """Return fitted candidates, confirmed junctions and unresolved hints."""
    parts = runs if split else split_runs(runs)[0]
    junctions = list(_junctions(parts))
    shapes = {}
    unresolved = []
    for name, part in parts.items():
        try:
            shapes[name] = _fit(part)
        except ValueError as exc:
            unresolved.append(
                {"lines": [name], "at": part[0].round(3).tolist(), "reason": str(exc)}
            )
    # Only a branch ends at a T. Never displace the crossing stroke.
    extended = {}
    approaches = set()
    for a, i, b, j, hint in junctions:
        if a not in shapes or b not in shapes or i is None or j is not None:
            continue
        if (a, i) in extended:
            continue
        if _parallel(parts[a], i, parts[b], hint):
            # The last ridge pixel can belong to either arm. Keep separate
            # centerlines up to the last distinct evidence, never a false T.
            approaches.add((a, i, b))
            p = parts[a] if i == -1 else parts[a][::-1]
            if len(p) > 7 and (a, -1 - i) not in extended:
                cut = np.searchsorted(np.linalg.norm(p[-1] - p[-5:][::-1], axis=1), 1.1)
                try:
                    shape = _fit(p[: -max(1, min(cut, 3))])
                    shapes[a] = shape if i == -1 else shape[::-1, ::-1]
                except ValueError:
                    pass
            continue
        for clearance in (2.5, 0.4):
            try:
                if (a, -1 - i) in extended:
                    # Restrict the last span instead of refitting a completed end.
                    path = shapes[a] if i == -1 else shapes[a][::-1, ::-1]
                    length = np.linalg.norm(np.diff(path[-1], axis=0), axis=1).sum()
                    short = path.copy()
                    short[-1] = subcurve(path[-1], 0, 1 - min(0.4, clearance / length))
                    solved = extend(short, [shapes[b]], hint, limit=1.5)
                    shape = solved if i == -1 else solved[::-1, ::-1]
                else:
                    shape = _continue(parts[a], shapes[b], i, hint, clearance)
            except ValueError:
                continue
            shapes[a] = shape
            extended[(a, i)] = b
            break
    hits = {}
    for a, i, b, j, hint in junctions:
        if a not in shapes or b not in shapes:
            continue
        if (a, i, b) in approaches:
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
