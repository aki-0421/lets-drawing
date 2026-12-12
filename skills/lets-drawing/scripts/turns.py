"""Find abrupt local turns without mistaking a sustained arc for a corner."""

import numpy as np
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


def segment(path, key, part=None):
    bends = corners(path)
    if part is None:
        if bends:
            raise SharpTurn(key, bends)
        return path
    if type(part) is not int or not 0 <= part <= len(bends):
        raise ValueError(f"{key}: select segment 0 through {len(bends)}")
    stops = [0, *(c["index"] for c in bends), len(path) - 1]
    return path[stops[part] : stops[part + 1] + 1]
