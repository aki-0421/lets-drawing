"""Resolve model-selected foreground occlusions without erasing nearby strokes."""

import numpy as np
from bezier import crossings, evaluate, samples, subcurve
from brush import centerline
from curves import path_data


def _controls(event):
    path = centerline(event)
    points = np.array([tuple(p) for p in path.getPoints(path.countPoints())])
    return points[np.arange(0, len(points) - 1, 3)[:, None] + np.arange(4)]


def _pieces(curve, pressure, visible):
    # Parameter t is not proportional to length. Preserve the original
    # pressure position instead of restarting the taper at each cut.
    ts, _, lengths = samples(curve)
    lengths /= lengths[-1]
    for a, b in visible:
        if b - a < 1e-6:
            continue
        c = subcurve(curve, a, b)
        if np.linalg.norm(c[-1, -1] - c[0, 0]) < 0.01:
            continue
        profile = None
        if pressure is not None:
            x, y = np.interp([a, b], ts, lengths)
            profile = (
                np.interp(
                    np.linspace(x, y, 33), np.linspace(0, 1, len(pressure)), pressure
                )
                .round(5)
                .tolist()
            )
        yield {"path": path_data(c), "pressure": profile}


def trim(art, front, spec, near=None):
    marks = {e["pen_id"]: e for e in art.events if "pen_id" in e}
    name = spec["back"]
    if name not in marks or name == front["pen_id"]:
        raise ValueError(f"Draw the complete rear stroke {name} first")
    back = marks[name]
    curve = _controls(back)
    mode = spec["hide"]
    hits = crossings(curve, _controls(front)) if mode != "all" else []
    if "with" in spec:
        previous = marks.get(spec["with"])
        if mode != "between" or not previous or not hits:
            raise ValueError("Use with for two different crossing front strokes")
        earlier = crossings(curve, _controls(previous))
        if not earlier:
            raise ValueError(f"{name} does not cross {spec['with']}")
        hits = sorted(earlier + hits)
    if mode == "all":
        a, b = 0.0, 1.0
    elif mode == "between" and len(hits) == 2:
        a, b = hits
    elif mode in ("start", "end") and hits and (len(hits) == 1 or near is not None):
        if near is not None:
            hit = hits[
                np.argmin(
                    np.linalg.norm(evaluate(curve, np.asarray(hits)) - near, axis=1)
                )
            ]
        else:
            hit = hits[0]
        a, b = (0.0, hit) if mode == "start" else (hit, 1.0)
    else:
        raise ValueError(
            f"{front['pen_id']} / {name}: {len(hits)} crossings for {mode}. Check points or choose near"
        )
    if b - a < 1e-6:
        raise ValueError("Empty trim interval. Choose a visible crossing")
    return remove_interval(art, front, back, a, b)


def remove_interval(art, front, back, a, b):
    """Keep unoccluded intervals on the original cubic, including earlier cuts."""
    name = back["pen_id"]
    curve = _controls(back)
    visible = [[0.0, 1.0]]
    for e in art.events:
        for earlier in e.get("trims", []):
            if earlier["back"] == name:
                visible = earlier["visible"]
    kept = []
    for start, end in visible:
        if start < a:
            kept.append([start, min(a, end)])
        if b < end:
            kept.append([max(b, start), end])
    if kept == visible:
        raise ValueError(f"{name} already hidden there")
    joins = {}
    trigger = front.get("pen_id", f"merge{len(art.events)}")
    for i, t in enumerate(v for v in (a, b) if 0 < v < 1):
        key = f"{name}.{trigger}.{i}"
        while key in art.anchors:
            key += "+"
        xy = np.round(evaluate(curve, np.array([t]))[0], 3).tolist()
        joins[key] = art.anchors[key] = xy
    for side in (".start", ".end"):
        art.anchors.pop(name + side, None)
    if kept:
        ends = evaluate(curve, np.array([kept[0][0], kept[-1][1]]))
        art.anchors[name + ".start"], art.anchors[name + ".end"] = np.round(
            ends, 3
        ).tolist()
    change = {
        "back": name,
        "layer": back["layer"],
        "hidden": [a, b],
        "visible": kept,
        "joins": joins,
        "pieces": list(_pieces(curve, back["pressure"], kept)),
    }
    front.setdefault("trims", []).append(change)
    return {key: value for key, value in change.items() if key != "pieces"}


def boundary(events, sides):
    """Build a fill boundary exclusively from connected, visible pen curves."""
    marks = {e["pen_id"]: [e] for e in events if "pen_id" in e}
    for event in events:
        for cut in event.get("trims", []):
            marks[cut["back"]] = cut["pieces"]
    curves = []
    for side in sides:
        name, index = (side, None) if isinstance(side, str) else side
        visible = marks[name]
        if index is None and len(visible) != 1:
            raise ValueError(
                f"Select a visible segment of {name} ({len(visible)} available)"
            )
        c = _controls(visible[index if index is not None else 0])
        curves.append(c)
    if len(curves) < 2:
        raise ValueError("Use at least two open strokes to enclose a fill")
    # Either end can start the walk. Never silently close a gap with a chord.
    for first in [curves[0], curves[0][::-1, ::-1]]:
        chain = [first]
        for c in curves[1:]:
            if np.linalg.norm(chain[-1][-1, -1] - c[0, 0]) < 0.003:
                chain.append(c)
            elif np.linalg.norm(chain[-1][-1, -1] - c[-1, -1]) < 0.003:
                chain.append(c[::-1, ::-1])
            else:
                break
        if (
            len(chain) == len(curves)
            and np.linalg.norm(chain[-1][-1, -1] - first[0, 0]) < 0.003
        ):
            return path_data(np.concatenate(chain)) + "Z"
    raise ValueError("The visible boundaries do not meet. Review anchors and order")
