"""Find abrupt local turns without mistaking a sustained arc for a corner."""

from itertools import pairwise

import numpy as np
from bezier import samples
from curves import stabilize_points


def corners(path):
    if len(path) < 4:
        return []
    p = stabilize_points(path, 1.2)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if s[-1] < 9:
        return []
    radius = min(3.25, s[-1] / 5)
    probe = np.arange(2 * radius, s[-1] - 2 * radius, 0.5)

    def at(t):
        return np.column_stack([np.interp(t, s, x) for x in p.T])

    vertex = at(probe)

    def turn(r):
        a, b = vertex - at(probe - r), at(probe + r) - vertex
        dot = (a * b).sum(axis=1)
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        return np.degrees(np.arctan2(abs(cross), dot))

    near = turn(radius)
    far = turn(np.minimum(radius * 2.75, np.minimum(probe, s[-1] - probe)))
    # On a smooth arc the rotation grows roughly with the interval. A
    # corner concentrates most of the rotation in the central few pixels.
    found = []
    for i in np.argsort(-near):
        if near[i] < 32:
            break
        if near[i] < 0.76 * far[i] or far[i] < 34:
            continue
        j = int(np.argmin(abs(s - probe[i])))
        if j in (0, len(p) - 1) or any(
            abs(s[j] - s[k["index"]]) < 2 * radius for k in found
        ):
            continue
        found.append(
            {
                "at": path[j].round(3).tolist(),
                "index": j,
                "angle": round(float(near[i]), 1),
            }
        )
    return sorted(found, key=lambda k: k["index"])


class SharpTurn(ValueError):
    def __init__(self, key, bends):
        self.report = {"line": key, "corners": bends, "segments": len(bends) + 1}
        super().__init__(
            f"Sharp turn on {key} at {bends[0]['at']}. Split into {len(bends) + 1} separate strokes"
        )


class ReverseBend(SharpTurn):
    def __init__(self, key, point, before, after):
        self.report = {
            "line": key,
            "reason": "reverse_bend",
            "at": point.round(3).tolist(),
            "incoming": round(float(before), 1),
            "outgoing": round(float(after), 1),
        }
        ValueError.__init__(
            self,
            f"Reverse bend on {key} at {self.report['at']}. "
            "Reselect points clear of the junction or draw the other branch separately",
        )


def check_bends(spans, key):
    """Reject a short contrary turn on the fitted pen, including either tip."""
    _, xy, arc = samples(spans, 0.4)
    if arc[-1] < 10:
        return
    # Uniform arc length makes the test independent of knots and pen speed.
    t = np.linspace(0, arc[-1], int(np.ceil(2 * arc[-1])) + 1)
    p = np.column_stack([np.interp(t, arc, x) for x in xy.T])
    dx, dy = np.gradient(p, axis=0).T
    theta = np.degrees(np.unwrap(np.arctan2(dy, dx)))
    for direction in (1, -1):
        heading = theta[::direction]
        lead = heading - np.interp(t - 24, t, heading)
        turn = np.interp(t + 8, t, heading) - heading
        # A sign change alone is normal for an S. Require an established
        # bend and a concentrated rotation in the opposite direction.
        bad = (
            (t >= 6)
            & (t <= t[-1] - 2.5)
            & (lead * turn < 0)
            & (abs(lead) >= 8)
            & (abs(turn) >= 14)
        )
        if bad.any():
            i = np.argmax(np.where(bad, abs(turn), 0))
            raise ReverseBend(key, p[::direction][i], lead[i], turn[i])


def segment(path, key, part=None):
    bends = breaks(path)
    if part is None:
        if bends:
            raise SharpTurn(key, bends)
        return path
    if type(part) is not int or not 0 <= part <= len(bends):
        raise ValueError(f"{key}: select segment 0 through {len(bends)}")
    stops = [0, *(c["index"] for c in bends), len(path) - 1]
    return path[stops[part] : stops[part + 1] + 1]


def changes(path):
    """Predict outward from the center with independent local quadratic fits."""
    if len(path) < 5:
        return []
    p = stabilize_points(path, 1.4)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if s[-1] < 20:
        return []
    # Once on each side, x(s) and y(s) are functions of arc length. A
    # normal arc changes tangent while retaining a predictable continuation.
    center = s[-1] / 2
    d = np.arange(0, center - 9, 0.5)
    t = np.column_stack((center + d, center - d)).ravel()
    inside = np.tile([1.0, -1.0], len(d))
    window = np.arange(0.5, 9.1, 0.5)
    design = np.column_stack([np.ones_like(window), window, window**2])
    inverse = np.linalg.pinv(design)

    def side(sign):
        u = t[:, None] + (inside * sign)[:, None] * window
        points = np.stack([np.interp(u, s, x) for x in p.T], axis=-1)
        coeff = inverse @ points
        noise = np.sqrt(np.mean(np.sum((design @ coeff - points) ** 2, axis=2), axis=1))
        return points, coeff, noise

    _, a, an = side(-1)
    actual, b, bn = side(1)
    av, bv = -a[:, 1], b[:, 1]
    angle = np.degrees(
        np.arctan2(
            abs(av[:, 0] * bv[:, 1] - av[:, 1] * bv[:, 0]), (av * bv).sum(axis=1)
        )
    )
    prediction = a[:, 0] - 4 * a[:, 1] + 16 * a[:, 2]
    error = np.linalg.norm(prediction - actual[:, 7], axis=1)
    # A displaced knot has two different intercepts. Center the split where
    # the two fitted branches actually meet instead of on an adjacent pixel.
    gap = np.linalg.norm(a[:, 0] - b[:, 0], axis=1)

    def chord_angle(r):
        def at(u):
            return np.column_stack([np.interp(u, s, x) for x in p.T])

        v = at(t)
        x, y = v - at(t - r), at(t + r) - v
        return np.degrees(
            np.arctan2(abs(x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]), (x * y).sum(axis=1))
        )

    short, long = chord_angle(4), chord_angle(9)
    valid = (
        (angle >= 17)
        & (error > 1.15)
        & (an < 0.17)
        & (bn < 0.17)
        & (gap < 0.35)
        & (short > 15)
        & (long > 19)
        & (short > 0.76 * long)
        & (angle > 0.7 * long)
    )
    selected = []
    for i in np.flatnonzero(valid):
        score = angle[i] - 25 * gap[i] - 25 * (an[i] + bn[i])
        if score < 11:
            continue
        j = int(np.argmin(abs(s - t[i])))
        if j == 0 or j == len(p) - 1:
            continue
        item = {
            "at": path[j].round(3).tolist(),
            "index": j,
            "angle": round(float(angle[i]), 1),
            "prediction_error": round(float(error[i]), 3),
        }
        selected.append((score, item))
    result = []
    for _, row in sorted(selected, key=lambda z: -z[0]):
        if all(abs(s[row["index"]] - s[other["index"]]) > 8 for other in result):
            result.append(row)
    return sorted(result, key=lambda z: z["index"])


def breaks(path):
    strong = corners(path)
    extra = changes(path)
    for row in extra:
        if all(np.linalg.norm(np.subtract(row["at"], b["at"])) > 7 for b in strong):
            strong.append(row)
    return sorted(strong, key=lambda b: b["index"])


def split_runs(runs):
    pieces = {}
    cuts = {}
    for name, p in runs.items():
        bends = breaks(p)
        if not bends:
            pieces[name] = p
            continue
        cuts[name] = bends
        stops = [0, *(b["index"] for b in bends), len(p) - 1]
        for i, (a, b) in enumerate(pairwise(stops)):
            pieces[f"{name}.{i}"] = p[a : b + 1]
    return pieces, cuts
