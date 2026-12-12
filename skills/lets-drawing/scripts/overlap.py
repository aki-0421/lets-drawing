"""Resolve model-selected foreground occlusions without erasing nearby strokes."""

import numpy as np
from bezier import crossings, evaluate, has_loop, samples, subcurve
from brush import centerline
from curves import path_data
from turns import check_bends


def _controls(event):
    path = centerline(event)
    points = np.array([tuple(p) for p in path.getPoints(path.countPoints())])
    return points[np.arange(0, len(points) - 1, 3)[:, None] + np.arange(4)]


def _pieces(curve, pressure, visible):
    # Parameter t is not proportional to length. Preserve the original
    # pressure position instead of restarting the taper at each cut.
    if pressure is not None:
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


def last_cut(events, name):
    return next(
        (
            cut
            for e in reversed(events)
            for cut in reversed(e.get("trims", []))
            if cut["back"] == name
        ),
        None,
    )


def visible_curves(events, mark):
    cut = last_cut(events, mark["pen_id"])
    return [_controls(piece) for piece in (cut["pieces"] if cut else [mark])]


def _source(events, mark, *, reserve=False):
    """Read the current intervals without rewriting an earlier pen event."""
    cut = last_cut(events, mark["pen_id"])
    visible = cut["visible"] if cut else [[0.0, 1.0]]
    using_motion = bool(cut and cut.get("from_motion"))
    if "motion" in mark and (reserve or using_motion):
        full = mark["motion"]
        if not using_motion and mark["path"] != full["path"]:
            # Existing trims refer to the nominal stroke, between the two
            # extra spans. Map all surviving intervals together exactly once.
            a, b = full["visible"]
            visible = (a + (b - a) * np.asarray(visible)).tolist()
        return _controls(full), visible, True
    return _controls(mark), visible, False


def trim(art, front, spec, near=None):
    marks = {e["pen_id"]: e for e in art.events if "pen_id" in e}
    name = spec["back"]
    if name not in marks or name == front["pen_id"]:
        raise ValueError(f"Draw the complete rear stroke {name} first")
    back = marks[name]
    curve, visible, _ = _source(art.events, back)
    mode = spec["hide"]
    hits = crossings(curve, _controls(front)) if mode != "all" else []
    if mode in ("start", "end") and "with" not in spec:
        hits = [t for t in hits if any(a < t < b for a, b in visible)]
        if not hits and "motion" in back:
            return retrim(art, front, back, mode, near=near)
    if "with" in spec:
        previous = marks.get(spec["with"])
        if mode != "between" or not previous or not hits:
            raise ValueError("Use with for two different crossing front strokes")
        earlier = sorted(
            t for c in visible_curves(art.events, previous) for t in crossings(curve, c)
        )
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


def _transverse(curve, t, target, xy):
    """A grazing contact is not evidence for closing a gap."""

    def tangent(c, u):
        p, q = evaluate(c, np.clip([u - 1e-5, u + 1e-5], 0, 1))
        return (q - p) / max(1e-10, np.linalg.norm(q - p))

    v = tangent(curve, t)
    for u in crossings(target, curve):
        if np.linalg.norm(evaluate(target, [u])[0] - xy) < 0.002:
            return abs(v @ tangent(target, u)) < np.cos(np.radians(20))
    return False


def retrim(art, front, back, end, *, near=None, limit=12, automatic=False, lift=None):
    """Reopen only the requested outer end, retaining any interior occlusions."""
    name = back["pen_id"]
    other = front["pen_id"]
    if end not in ("start", "end") or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Choose start or end and a positive retrim distance")
    if (
        name == other
        or other in back.get("separate", [])
        or name in front.get("separate", [])
    ):
        raise ValueError(f"Cannot retrim {name} against {other}")
    curve, visible, using_motion = _source(art.events, back, reserve=True)
    if not visible:
        raise ValueError(f"Cannot restore a hidden stroke {name}")
    side = 0 if end == "start" else -1
    old = visible[side][side]
    ts, _, arc = samples(curve)
    candidates = []
    for target in visible_curves(art.events, front):
        for t in crossings(curve, target):
            if not (t < visible[0][1] if side == 0 else t > visible[-1][0]):
                continue
            travel = np.interp(t, ts, arc) - np.interp(old, ts, arc)
            outward = -travel if side == 0 else travel
            if abs(travel) > limit or (automatic and outward <= 0.2):
                continue
            xy = evaluate(curve, [t])[0]
            if automatic and not _transverse(curve, t, target, xy):
                continue
            candidates.append(
                (abs(travel) if near is None else np.linalg.norm(xy - near), t)
            )
    if not candidates:
        if automatic:
            return None
        raise ValueError(
            f"No local crossings on the saved motion of {name}.{end} with {other}"
        )
    _, stop = min(candidates)
    kept = [list(interval) for interval in visible]
    kept[side][side] = stop
    part = subcurve(curve, *kept[side])
    if has_loop(part.round(3)):
        raise ValueError(f"Loop in retrim of {name}.{end}")
    check_bends(part.round(3), name)
    a, b = (0.0, stop) if side == 0 else (stop, 1.0)
    trigger = lift or front
    cut = _record_cut(art, trigger, back, curve, kept, a, b, using_motion)
    info = {
        "on": other,
        "end": end,
        "automatic": automatic,
        "previous": old,
        "at": evaluate(curve, [stop])[0].round(3).tolist(),
    }
    trigger["trims"][-1]["retrim"] = cut["retrim"] = info
    return cut


def remove_interval(art, front, back, a, b):
    """Keep unoccluded intervals on the original cubic, including earlier cuts."""
    name = back["pen_id"]
    curve, visible, using_motion = _source(art.events, back)
    kept = []
    for start, end in visible:
        if start < a:
            kept.append([start, min(a, end)])
        if b < end:
            kept.append([max(b, start), end])
    if kept == visible:
        raise ValueError(f"{name} already hidden there")
    return _record_cut(art, front, back, curve, kept, a, b, using_motion)


def _record_cut(art, front, back, curve, kept, a, b, using_motion):
    name = back["pen_id"]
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
    if using_motion:
        change["from_motion"] = True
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
