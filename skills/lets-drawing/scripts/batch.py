"""Turn each reviewed, ordered sequence into one continuous pen action."""

import base64
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import ink_style
import numpy as np
from bezier import crossings, fit_run, reviewed_fit, samples
from brush import stroke_radii
from brush_presets import preset
from curves import path_data, stabilize_points
from drawing import Drawing
from junctions import CLEARANCE, Junctions, extend, joined_tip, pen_motion, prepare
from linework import connect, detect
from merge import PRIORITIES, Conflict, InkMerge, layer_names
from overlap import _controls, last_cut, remove_interval, retrim, trim, visible_curves
from PIL import Image, ImageDraw
from points import check_source, crop_box, enlarge, labels, read_rough
from render import Renderer
from turns import SharpTurn, check_bends, segment, split_runs


def _start(art, alpha, digest, threshold):
    if art.rough_id is not None:
        if any(
            e.get("threshold", threshold) != threshold
            for e in art.events
            if e["op"] == "guide"
        ):
            raise ValueError("Keep the same rough threshold across batches")
        return
    if any(e["op"] == "guide" for e in art.events):
        raise ValueError("Use a blank document or a previous point batch as the base")
    art.rough_id = digest
    art.stage("清書用下絵")
    bottom = next(
        (art[e["layer"]] for e in art.events if e["op"] == "layer" and not e["clip"]),
        None,
    )
    guide = art.layer("清書用下絵", opacity=0.30, folder="資料", below=bottom)
    ok, png = cv2.imencode(".png", alpha)
    if not ok:
        raise ValueError("Failed to encode the underlay")
    # This mask belongs only to the hidden reference layer, never to ink.
    guide._record(
        "guide",
        threshold=threshold,
        rect=[0, 0, art.width, art.height],
        mask=base64.b64encode(png).decode("ascii"),
        color="#46536e",
        opacity=1,
        blur=0,
        erase=False,
    )


def _defer_face(art, plan, pages, group, assigned):
    guide = next(e for e in art.events if e["op"] == "guide")
    current = guide.get(group, {})
    eyes = plan.get(group, current)
    if not isinstance(eyes, dict) or not set(eyes) <= {"left", "right"}:
        raise ValueError(f"Use left and right for {group} as seen on the canvas")
    if current and eyes != current:
        raise ValueError("Keep the same facial detail selection across batches")
    deferred, partial = set(), set()
    for ids in eyes.values():
        if not isinstance(ids, list) or not ids:
            raise ValueError("List the eye detail line IDs for each side")
        for spec in ids:
            key = spec.get("line") if isinstance(spec, dict) else spec
            if not isinstance(key, str) or key in assigned:
                raise ValueError(f"Invalid or repeated eye detail {key}")
            assigned.add(key)
            if not current and not any(
                key in p.get("lines", {}) or key in p.get("splits", {})
                for p in pages.values()
            ):
                raise ValueError(f"Unknown eye detail {key}. Include the full page")
            if isinstance(spec, dict):
                keep = np.asarray(spec.get("keep"), dtype=float)
                if keep.shape != (2, 2) or not np.isfinite(keep).all():
                    raise ValueError("Choose both endpoints of the ink to keep")
                partial.add(key)
            else:
                deferred.add(key)
    if deferred or partial:
        guide[group] = eyes
        for item in [*art.events, *plan["strokes"]]:
            whole = {
                item.get("line"),
                item.get("rough_line"),
                *item.get("lines", []),
                *item.get("rough_lines", []),
                *item.get("source_lines", []),
            }
            whole.update(k.split(".")[0] for k in list(whole) if isinstance(k, str))
            if whole & (deferred | partial) or set(item.get("covers", [])) & deferred:
                raise ValueError(
                    "Keep eye_paint and brow_paint details out of the ink strokes"
                )


def _resolve(ref, pages, anchors, page, *, hint=False):
    if isinstance(ref, list):
        if len(ref) != 2 or not all(math.isfinite(v) for v in ref):
            raise ValueError(f"Bad coordinate: {ref}")
        return [round(v, 3) for v in ref]
    key = str(ref)
    if key.startswith("@"):
        if key[1:] not in anchors:
            raise ValueError(f"Unknown anchor {key}")
        return anchors[key[1:]]
    if ":" in key:
        page, key = key.split(":", 1)
    if page in pages and "#" in key:
        line, sequence = key.split("#", 1)
        row = pages[page].get("lines", {}).get(line)
        if (
            not row
            or not sequence.isdigit()
            or not 0 <= int(sequence) < len(row["points"])
        ):
            raise ValueError(f"Unknown line sample {key}")
        key = str(row["points"][int(sequence)])
    if page in pages and key in pages[page].get("intersections", {}):
        hit = pages[page]["intersections"][key]
        if not hint and hit["kind"] != "tip":
            raise ValueError(f"Use {key} only as a contact or trim hint")
        return hit["at"]
    if page not in pages or key not in pages[page]["points"]:
        raise ValueError(f"Unknown candidate {page}:{key}")
    return pages[page]["points"][key]


def _contact(art, ref, pages, page):
    mark = next((e for e in art.events if e.get("pen_id") == ref["on"]), None)
    if not mark:
        raise ValueError(f"Draw the foreground stroke {ref['on']} first")
    visible = visible_curves(art.events, mark)
    if not visible:
        raise ValueError("The contact target is already hidden")
    near = _resolve(ref["near"], pages, art.anchors, page, hint=True)
    current = layer_names(art.events).get(mark["layer"], mark["layer"])
    return visible, near, current


def _paired_tips(strokes):
    """Decide which end to exclude from each fit before either pen goes down."""
    paired = {}
    for row in strokes:
        if "join" not in row:
            continue
        spec = row["join"]
        if not isinstance(spec, dict) or not spec.get("with"):
            raise ValueError("Name the earlier stroke in join.with")
        for name, side in ((spec["with"], "other"), (row["id"], "self")):
            if not isinstance(name, str) or name in paired:
                raise ValueError("Choose two distinct, unpaired strokes per tip")
            end = spec.get(side, "end")
            if end not in ("start", "end"):
                raise ValueError("Select start or end on each side of a tip join")
            paired[name] = 0 if end == "start" else -1
    return paired


def _join(art, first, second, spec, parts, near):
    part = spec.get("part")
    layers = {first["layer"], second["layer"]}
    if (part is None and len(layers) != 1) or (
        part is not None and not layers.issubset(parts.get(part, []))
    ):
        raise ValueError("Join tips on one layer or name their group in join_parts")
    sides = [spec.get("other", "end"), spec.get("self", "end")]
    pens = (first, second)
    curves = []
    for pen, side in zip(pens, sides):
        if any(
            c["back"] == pen["pen_id"] for e in art.events for c in e.get("trims", [])
        ):
            raise ValueError("Join the original pen strokes before other trims")
        c = _controls(pen)
        curves.append(c if side == "end" else c[::-1, ::-1])
    xy, a, b = joined_tip(*curves, near)
    cuts = []
    for pen, side, curve in zip(pens, sides, (a, b)):
        if side == "start":
            curve = curve[::-1, ::-1]
        check_bends(curve.round(3), pen["pen_id"])
        # The first stroke stays long until the second pen lifts. Record
        # both restrictions on that event for playback and later edits.
        pen["motion"] = pen_motion(curve, side)
        pen["path"] = pen["motion"]["path"]
        left, right = pen["motion"]["visible"]
        interval = (0, left) if side == "start" else (right, 1)
        cut = remove_interval(art, second, pen, *interval)
        second["trims"][-1]["tip"] = cut["tip"] = xy.round(3).tolist()
        cuts.append(cut)
    return cuts


def _edges(events, mark):
    cut = last_cut(events, mark["pen_id"])
    for piece in cut["pieces"] if cut else [mark]:
        curve = _controls(piece)
        _, xy, length = samples(curve, 0.2)
        radius = stroke_radii(mark, xy, length, piece["pressure"])
        yield curve, xy.astype(np.float32), radius


def _clearance(p, r, q, s):
    if not np.ptp(r) and not np.ptp(s):
        distance = cv2.batchDistance(p, q, cv2.CV_32F, normType=cv2.NORM_L2, K=1)[0]
        return float(distance.min() - r[0] - s[0])
    # The closest centerline sample need not have the closest edge for a
    # taper. Bound the temporary arrays when comparing long pressure strokes.
    gap = math.inf
    block = max(1, 262144 // len(q))
    for i in range(0, len(p), block):
        x, y = p[i : i + block].T
        distance = np.hypot(x[:, None] - q[:, 0], y[:, None] - q[:, 1])
        gap = min(gap, float((distance - r[i : i + block, None] - s).min()))
        if gap <= 0:
            break
    return gap


def _separate(art, mark):
    """Measure the two visible contours after any tip trims, before merging."""
    for name in mark["separate"]:
        prior = next(e for e in art.events if e.get("pen_id") == name)
        gap = math.inf
        for a, p, r in _edges(art.events, mark):
            for b, q, s in _edges(art.events, prior):
                clearance = _clearance(p, r, q, s)
                if clearance <= 0 or crossings(a, b):
                    raise ValueError(
                        f"{name} / {mark['pen_id']}: redraw separate edges with a visible gap"
                    )
                gap = min(gap, clearance)
        if not math.isfinite(gap):
            raise ValueError(f"Cannot check separation from a hidden stroke {name}")
        yield {"with": name, "gap": round(gap, 3)}


def _retrim_ends(art, engine, front, item, layers, pages, default):
    """At the new pen lift, revisit selected ends on earlier saved sweeps."""
    lift = art.events[-1]
    for spec in item.get("retrim", []):
        name = spec["back"]
        if name not in engine.marks:
            raise ValueError(f"Draw {name} before retrimming it")
        near = (
            _resolve(
                spec["near"], pages, art.anchors, item.get("page", default), hint=True
            )
            if "near" in spec
            else None
        )
        yield retrim(
            art,
            front,
            engine.marks[name],
            spec["end"],
            near=near,
            limit=spec.get("max_distance", 12),
            lift=lift,
        )

    if front["layer"] not in layers or item.get("auto_retrim") is False:
        return
    # Proximity only narrows the search. A real transverse crossing on
    # the unused part of the stored sweep is required to change any ink.
    radius = 5
    xy = np.vstack([samples(c)[1] for c in visible_curves(art.events, front)])
    lo, hi = xy.min(axis=0) - radius, xy.max(axis=0) + radius
    protected = {cut["back"] for cut in lift.get("trims", [])}
    protected.update(front.get("separate", []))
    anchors = Counter(tuple(p) for p in art.anchors.values())
    for name, mark in engine.marks.items():
        if (
            name in protected
            or name == front["pen_id"]
            or "motion" not in mark
            or engine.names.get(mark["layer"], mark["layer"]) != front["layer"]
        ):
            continue
        for side in ("start", "end"):
            pt = art.anchors.get(f"{name}.{side}")
            if (
                pt is None
                or anchors[tuple(pt)] != 1
                or not np.all((lo <= pt) & (pt <= hi))
            ):
                continue
            if np.linalg.norm(xy - pt, axis=1).min() > radius + 0.1 or engine.attached(
                mark, pt, front["layer"]
            ):
                continue
            cut = retrim(
                art, front, mark, side, limit=radius, automatic=True, lift=lift
            )
            if cut:
                yield cut


def _selection(item, page, runs, junctions, tip):
    if sum(k in item for k in ("line", "lines", "points")) != 1:
        raise ValueError("Use one of line, lines or points per pen action")
    if "segment" in item and "line" not in item:
        raise ValueError("Select a segment of one line")
    if "points" in item:
        return list(item["points"]), None, []
    keys = item["lines"] if "lines" in item else [item["line"]]
    if (
        not page
        or not isinstance(keys, list)
        or not keys
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("Choose unique lines and a single source page")
    paths = []
    names = []
    for name in keys:
        parent, dot, suffix = name.partition(".")
        if dot and ("segment" in item or not suffix.isdigit()):
            raise ValueError("Select one numbered section per stroke")
        if parent not in runs:
            raise ValueError(f"Unknown line {name}")
        part = int(suffix) if dot else item.get("segment")
        raw = segment(runs[parent], parent, part)
        lookup = parent if part is None else f"{parent}.{part}"
        row = page.get("lines", {}).get(lookup)
        if not row or row["partial"]:
            raise ValueError(f"Choose complete line {lookup} from a full page")
        ends = row.get("source_ends")
        if ends is None:
            ends = [page["points"][str(row["points"][i])] for i in (0, -1)]
        if not np.allclose(raw[[0, -1]], ends, atol=0.001):
            raise ValueError(f"Stale selection {lookup}. Run suggest again")
        paths.append(raw)
        names.append(lookup)
    joined = connect(paths)
    if item.get("reverse"):
        joined = joined[::-1]
    interior = junctions.support(joined, names)
    if tip is not None:
        # Neither edge may use the shared skeleton pixel as its destination.
        delta = np.linalg.norm(interior - joined[tip], axis=1)
        interior = interior[delta > min(CLEARANCE, delta.max() / 4)]
        if len(interior) < 2:
            raise ValueError("Select two interior positions for each side of the tip")
    if len(paths) > 1:
        segment(interior, item["id"])
    p = stabilize_points(interior, 2.3)
    return p.round(3).tolist(), joined, names


def _check_chord(points, pages):
    # Two shared tips cannot identify which side of a lock the artist meant.
    # This also catches manual coordinates and @anchors copied from the page.
    if len(points) != 2:
        return
    a, b = points
    hits = set()
    for page in pages.values():
        coords = page["points"]
        for key, row in page.get("lines", {}).items():
            ids = row["points"]
            ends = [i for i, k in enumerate(ids) if coords[str(k)] in (a, b)]
            if len(ends) == 2 and ends[1] > ends[0] + 1:
                u = np.subtract(b, a)
                delta = (
                    np.asarray([coords[str(k)] for k in ids[ends[0] : ends[1] + 1]]) - a
                )
                t = np.clip(delta @ u / max(u @ u, 1e-9), 0, 1)
                if np.linalg.norm(delta - t[:, None] * u, axis=1).max() > 0.55:
                    hits.add(key)
    if hits:
        raise ValueError(
            f"Two endpoints skip a bend. Review separate lines {sorted(hits)}"
        )


def _stroke(art, item, pages, default_page, runs, shapes, junctions, tip):
    name = item["id"]
    if (
        not isinstance(name, str)
        or not name
        or any(e.get("pen_id") == name for e in art.events)
        or any(name + side in art.anchors for side in (".start", ".end"))
    ):
        raise ValueError(f"Each stroke needs a unique id: {name!r}")
    page = item.get("page", default_page)
    refs, raw, names = _selection(item, pages.get(page), runs, junctions, tip)
    for option, side in (("start_on", 0), ("end_on", -1)):
        if option in item:
            ref = item[option]
            if isinstance(ref, str):
                ref = {"on": ref}
            if names and junctions.contact(raw[side], names):
                # The last reliable position is already clear of the contact.
                refs.insert(
                    0 if side == 0 else len(refs), {"near": raw[side].tolist(), **ref}
                )
            else:
                refs[side] = {"near": refs[side], **ref}
    points, contacts, pending_joins, inputs = [], [], [], []
    for i, ref in enumerate(refs):
        if isinstance(ref, dict):
            if i not in (0, len(refs) - 1):
                raise ValueError("A contact must start or end the visible pen stroke")
            targets, near, front = _contact(art, ref, pages, page)
            pending_joins.append((i, ref, targets, near, front))
        else:
            points.append(_resolve(ref, pages, art.anchors, page))
            inputs.append(ref)
    if len(points) == 1 and len(pending_joins) == 1:
        # A legacy two-point straight supplies a direction but no curvature.
        i, _, _, near, _ = pending_joins[0]
        inside = ((np.array(points[0]) * 3 + near) / 4).tolist()
        points.insert(int(i != 0), inside)
        inputs.insert(int(i != 0), inside)
    if len(points) < 2:
        raise ValueError("Specify at least two interior positions for the extension")
    try:
        if names:
            key = names[0] if len(names) == 1 else None
            if (
                key in shapes
                and "fit_error" not in item
                and not pending_joins
                and tip is None
            ):
                spans = shapes[key]
                if item.get("reverse"):
                    spans = spans[::-1, ::-1]
                _, xy, _ = samples(spans)
                errors = cv2.batchDistance(
                    np.array(points, np.float32),
                    xy.astype(np.float32),
                    cv2.CV_32F,
                    normType=cv2.NORM_L2,
                    K=1,
                )[0][:, 0]
            else:
                spans, errors = fit_run(points, item.get("fit_error", 0.65))
                skip = [0 if i == 0 else -1 for i, *_ in pending_joins]
                if tip is not None:
                    skip.append(tip)
                spans, _ = junctions.finish(spans, raw, names, shapes, skip)
            rejected = None
        else:
            _check_chord(points, pages)
            segment(np.asarray(points, dtype=float), name)
            if "fit_error" in item:
                spans, errors = fit_run(points, item["fit_error"])
                rejected = None
            else:
                curve, errors, rejected = reviewed_fit(
                    points, item.get("smoothing", 0.00015), item.get("outlier", 4)
                )
                spans = curve[None]
                if rejected is None and errors.max() > 1:
                    spans, errors = fit_run(points)
        for i, ref, targets, near, front in pending_joins:
            spans = extend(
                spans, targets, near, start=i == 0, limit=ref.get("max_distance", 12)
            )
            at = spans[0, 0] if i == 0 else spans[-1, -1]
            contacts.append(
                {
                    "on": ref["on"],
                    "front": front,
                    "at": at.round(3).tolist(),
                    "near": near,
                    "index": i,
                }
            )
        check_bends(spans.round(3), name)
        if tip is not None and any(
            (0 if i == 0 else -1) == tip for i, *_ in pending_joins
        ):
            raise ValueError("Do not pin a tip to a separate contact")
    except SharpTurn:
        raise
    except ValueError as exc:
        raise ValueError(f"Stroke {name}: {exc}") from exc
    layer_name = item["layer"]
    front = next((art[c["front"]] for c in contacts if c["front"] != layer_name), None)
    try:
        ink = art[layer_name]
    except KeyError:
        ink = art.layer(layer_name, folder=item.get("folder", "線画"), below=front)
    if layer_name == "清書用下絵":
        raise ValueError("Draw on a separate ink layer")
    role = item.get("line_role", "form")
    width = ink_style.positive(item.get("width", art.ink_width(role)), "width")
    style = art.ink_style or {}
    brush = item.get("brush", art.ink_brush(role))
    profile = preset(brush).pressure()
    pressure = item.get(
        "pressure", None if style.get("preset") == "uniform" else profile
    )
    if pressure is not None:
        pressure = list(pressure)
        if (
            len(pressure) < 2
            or any(not math.isfinite(p) or p < 0 for p in pressure)
            or not any(pressure)
        ):
            raise ValueError(f"Stroke {name}: invalid pressure samples")
        # A shared junction must retain ink even when the stroke tapers.
        for j in (0, -1):
            if isinstance(refs[j], dict) or str(refs[j]).startswith("@"):
                pressure[j] = max(pressure[j], min(1, 1.3 / width))
    ink.stroke(
        path_data(spans),
        item.get("color", "#553044"),
        width,
        pressure=pressure,
        brush=brush,
        seed=item.get("seed", 0),
        grain_scale=item.get("grain_scale", 1),
        angle=item.get("angle"),
        opacity=item.get("opacity", 1),
    )
    art.events[-1]["pen_id"] = name
    art.events[-1]["motion"] = pen_motion(spans)
    art.events[-1]["priority"] = item["priority"]
    if art.ink_style is not None:
        art.events[-1]["line_role"] = role
        if "width" not in item and role in art.ink_style["nominal"]:
            art.events[-1]["nominal_width"] = art.ink_style["nominal"][role]
    if "line" in item:
        parent, dot, suffix = item["line"].partition(".")
        art.events[-1]["rough_line"] = parent
        if dot:
            art.events[-1]["segment"] = int(suffix)
        if "segment" in item:
            art.events[-1]["segment"] = item["segment"]
    if "lines" in item:
        art.events[-1]["rough_lines"] = [k.split(".")[0] for k in item["lines"]]
    if "source_lines" in item:
        keys = item["source_lines"]
        if (
            "points" not in item
            or "covers" in item
            or not isinstance(keys, list)
            or not keys
            or not all(isinstance(k, str) for k in keys)
            or len(set(keys)) != len(keys)
        ):
            raise ValueError("Select distinct source_lines for a manual stroke")
        art.events[-1]["rough_lines"] = keys
    if "covers" in item:
        keys = item["covers"]
        if (
            "line" in item
            or "lines" in item
            or not isinstance(keys, list)
            or not keys
            or not all(isinstance(k, str) for k in keys)
        ):
            raise ValueError(
                "Use covers with manual points and one line ID per visible piece"
            )
        art.events[-1]["covers"] = keys
    if contacts:
        art.events[-1]["contacts"] = contacts
    if "edge" in item:
        art.events[-1]["edge"] = item["edge"]
    art.anchors[name + ".start"] = spans[0, 0].round(3).tolist()
    art.anchors[name + ".end"] = spans[-1, -1].round(3).tolist()
    cuts = []
    for spec in item.get("trim", []):
        near = (
            _resolve(spec["near"], pages, art.anchors, page, hint=True)
            if "near" in spec
            else None
        )
        cuts.append(trim(art, art.events[-1], spec, near))
    excluded = []
    if rejected is not None:
        excluded = [
            {
                "candidate": inputs[rejected],
                "at": points[rejected],
                "distance": round(float(errors[rejected]), 3),
            }
        ]
        errors[rejected] = 0
    peak = int(np.argmax(errors))
    return {
        "id": name,
        "width": width,
        "brush": brush,
        "line_role": role,
        "count": len(points),
        "line": item.get("line"),
        "lines": item.get("lines"),
        "segment": item.get("segment"),
        "spans": len(spans),
        "contacts": contacts,
        "trims": cuts,
        "excluded": excluded,
        "rms": round(
            float(np.sqrt(np.sum(errors**2) / (len(errors) - len(excluded)))), 3
        ),
        "max": round(float(errors[peak]), 3),
        "at": points[peak],
        "candidate": inputs[peak],
        "controls": np.round(spans[0] if len(spans) == 1 else spans, 3).tolist(),
    }


def draw_plan(plan, root, allow_merge=False):
    pages = {
        name: json.loads((root / path).read_text(encoding="utf-8"))
        for name, path in plan["pages"].items()
    }
    if not pages or not plan.get("strokes"):
        raise ValueError("Review the point pages and supply a nonempty strokes list")
    threshold = plan.get("threshold", next(iter(pages.values())).get("threshold", 205))
    gray, alpha, digest = read_rough(root / plan["rough"], threshold)
    art = Drawing.load(root / plan["base"]) if plan.get("base") else Drawing(*gray.size)
    check_source(art, digest, gray.size)
    for name, page in pages.items():
        if page["source"] != digest or tuple(page["size"]) != gray.size:
            raise ValueError(f"Page {name} was generated from a different rough")
        if page.get("threshold", threshold) != threshold:
            raise ValueError("Use the same threshold for the page and the plan")
    default = next(iter(pages)) if len(pages) == 1 else None
    _start(art, alpha, digest, threshold)
    checks = {}
    if "ink_style" in plan or (
        art.ink_style is None
        and (
            "line_role" in plan.get("defaults", {})
            or any("line_role" in row for row in plan["strokes"])
        )
    ):
        art.ink_style, checks = ink_style.resolve(plan.get("ink_style", {}), art, root)
    assigned = set()
    for group in ("eye_paint", "brow_paint"):
        _defer_face(art, plan, pages, group, assigned)
    runs, shapes, junctions = {}, {}, None
    if any("line" in row or "lines" in row for row in plan["strokes"]):
        runs = {
            f"L{i}": p
            for i, p in enumerate(detect(alpha, 255 - np.asarray(gray), threshold), 1)
        }
    if runs:
        parts, _ = split_runs(runs)
        junctions = Junctions(parts)
        shapes, _, _ = prepare(parts, split=True, junctions=junctions)
    old = set(art.anchors)
    for key, ref in plan.get("anchors", {}).items():
        if key in art.anchors:
            raise ValueError(f"Anchor {key} already exists. Reference it with @{key}")
        art.anchors[key] = _resolve(ref, pages, art.anchors, default)
    art.stage(plan["stage"], plan.get("weight", 1))
    fits = []
    skipped = []
    # Ownership is explicit: proximity alone cannot establish depth.
    engine = InkMerge(art)
    owners = {
        e["edge"]: engine.names.get(e["layer"], e["layer"])
        for e in art.events
        if "edge" in e
    }
    for key, value in plan.get("owners", {}).items():
        if owners.setdefault(key, value) != value:
            raise ValueError(f"Boundary {key} already belongs to {owners[key]}")
    merged = []
    pending = {
        frozenset([pair["from"], pair["into"]]) for pair in plan.get("merges", [])
    }
    paired = _paired_tips(plan["strokes"])
    layers = plan.get("auto_retrim", [])
    if not isinstance(layers, list) or not all(isinstance(k, str) for k in layers):
        raise ValueError("List the auto_retrim layers by name")
    waiting = {}
    for row in plan["strokes"]:
        if row.get("priority") not in PRIORITIES:
            raise ValueError(
                f"Stroke {row.get('id')}: choose priority new or existing for this stroke"
            )
        if row.get("trim") and row["priority"] != "new":
            raise ValueError(
                f"Stroke {row['id']}: a foreground trim requires priority new"
            )
        item = {**plan.get("defaults", {}), **row}
        if "edge" in item:
            edge = item["edge"]
            if edge not in owners:
                raise ValueError(f"Select the front layer in owners for {edge}")
            if owners[edge] != item["layer"]:
                skipped.append({"id": item["id"], "edge": edge, "owner": owners[edge]})
                continue
        tip = paired.get(item["id"])
        fits.append(_stroke(art, item, pages, default, runs, shapes, junctions, tip))
        event = art.events[-1]
        if "separate" in item:
            others = item["separate"]
            if not isinstance(others, list) or not others:
                raise ValueError("List the earlier strokes to keep separate")
            for name in others:
                if name not in engine.marks and name not in waiting:
                    raise ValueError(f"Draw {name} before checking separate tips")
            event["separate"] = others
        if "join" in item:
            spec = item["join"]
            previous = waiting.pop(spec["with"], None)
            if previous is None:
                raise ValueError(
                    "Choose an earlier, unpaired stroke in this batch for join"
                )
            other, other_fit, other_item = previous
            near = (
                _resolve(
                    spec["near"],
                    pages,
                    art.anchors,
                    item.get("page", default),
                    hint=True,
                )
                if "near" in spec
                else None
            )
            cuts = _join(art, other, event, spec, plan.get("join_parts", {}), near)
            fits[-1]["trims"].extend(cuts)
            fits[-1]["trims"].extend(
                _retrim_ends(art, engine, other, other_item, layers, pages, default)
            )
            if "separate" in other:
                other_fit["separate"] = list(_separate(art, other))
            merged.extend(engine.stroke(other, allow_merge, pending, lift=event))
        elif item["id"] in paired:
            waiting[item["id"]] = event, fits[-1], item
            continue
        fits[-1]["trims"].extend(
            _retrim_ends(art, engine, event, item, layers, pages, default)
        )
        if "separate" in event:
            fits[-1]["separate"] = list(_separate(art, event))
        merged.extend(engine.stroke(event, allow_merge, pending))
    if waiting:
        raise ValueError(f"Missing second stroke for {sorted(waiting)}")
    for join in plan.get("merges", []):
        if join.get("priority") not in PRIORITIES:
            raise ValueError(f"Choose a merge priority for {join['from']}")
        merged.extend(engine.layers(join["from"], join["into"], join["priority"]))
    # A later contact with a third stroke must not close a reviewed gap.
    changed = {c["back"] for f in fits for c in f["trims"] if "retrim" in c}
    if changed:
        reports = {f["id"]: f for f in fits}
        for mark in art.events:
            if "separate" in mark and changed.intersection(
                [mark["pen_id"], *mark["separate"]]
            ):
                gaps = list(_separate(art, mark))
                if mark["pen_id"] in reports:
                    reports[mark["pen_id"]]["separate"] = gaps
    missing = set(owners) - {e["edge"] for e in art.events if "edge" in e}
    if missing:
        raise ValueError(f"Missing foreground strokes for {sorted(missing)}")
    if plan.get("finish"):
        art["清書用下絵"].set(visible=False)
    # Show nearby unmatched endpoints; never guess which hair strands meet.
    near = []
    done = set()
    for key, xy in art.anchors.items():
        if key in old or not key.endswith((".start", ".end")):
            continue
        for other, pt in art.anchors.items():
            if xy == pt or (other, key) in done:
                continue
            distance = math.dist(xy, pt)
            if 0 < distance <= plan.get("join_radius", 4):
                near.append(
                    {"ends": [key, other], "at": xy, "distance": round(distance, 3)}
                )
                done.add((key, other))
    report = {"fits": fits, "near": near, "occluded": skipped, "merged": merged}
    if art.ink_style is not None:
        report["ink_style"] = art.ink_style
    if checks:
        report["samples"] = checks
    return art, report


def batch(args):
    root = args.plan.resolve().parent
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    out = args.out
    sources = [
        args.plan,
        root / plan["rough"],
        *(root / p for p in plan["pages"].values()),
    ]
    if "base" in plan:
        sources.append(root / plan["base"])
    style = plan.get("ink_style")
    if isinstance(style, dict) and "reference" in style:
        sources.append(ink_style.reference_path(style["reference"], root))
    if any(
        f.resolve()
        in {
            (out / n).resolve()
            for n in (
                "ink.json",
                "ink.png",
                "overlay.png",
                "anchors.json",
                "anchors.png",
                "fit.json",
                "conflicts.json",
                "turns.json",
            )
        }
        for f in sources
    ):
        raise ValueError("Use a new output folder for each batch")
    try:
        art, report = draw_plan(plan, root, args.merge)
    except SharpTurn as exc:
        out.mkdir(parents=True, exist_ok=True)
        (out / "turns.json").write_text(
            json.dumps(exc.report, indent=2), encoding="utf-8"
        )
        raise
    except Conflict as exc:
        out.mkdir(parents=True, exist_ok=True)
        (out / "conflicts.json").write_text(
            json.dumps(exc.hits, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        raise
    box = crop_box((art.width, art.height), args.crop)
    zoom = args.zoom or (3 if args.crop else 1)
    renderer = Renderer(art).advance()
    order = {layer.name: i for i, layer in enumerate(renderer.stack())}
    for source, target in layer_names(art.events).items():
        order[source] = order[target]
    for event in art.events:
        for cut in event.get("trims", []):
            if (
                "auto" not in cut
                and "tip" not in cut
                and order[cut["layer"]] > order[event["layer"]]
            ):
                raise ValueError(f"Place {event['layer']} in front of {cut['layer']}")
        for c in event.get("contacts", []):
            if order[c["front"]] < order[event["layer"]]:
                raise ValueError(
                    f"Place {event['layer']} below foreground {c['front']} in the base drawing"
                )
    guide = renderer.layers["清書用下絵"]

    def view(visible):
        guide.visible = visible
        renderer.dirty = renderer.full
        layer = renderer.preview()
        return enlarge(
            Image.alpha_composite(Image.new("RGBA", layer.size, "white"), layer),
            box,
            zoom,
        )

    overlay = view(True)
    ink = view(False)
    checks = ink.copy()
    pen = ImageDraw.Draw(checks)
    for fit in report["fits"]:
        for omission in fit["excluded"]:
            x, y = omission["at"]
            a, b = (x - box[0]) * zoom, (y - box[1]) * zoom
            pen.line((a - 6, b - 6, a + 6, b + 6), fill="#bb2688", width=2)
            pen.line((a - 6, b + 6, a + 6, b - 6), fill="#bb2688", width=2)
        if fit["max"] > args.tolerance:
            x, y = fit["at"]
            a, b = (x - box[0]) * zoom, (y - box[1]) * zoom
            pen.ellipse((a - 8, b - 8, a + 8, b + 8), outline="#d93422", width=2)
    out.mkdir(parents=True, exist_ok=True)
    labels(checks, art.anchors, box, zoom, "#00629c").save(out / "anchors.png")
    overlay.save(out / "overlay.png")
    ink.save(out / "ink.png")
    art.save(out / "ink.json")
    for name, obj in [("fit", report), ("anchors", art.anchors)]:
        (out / f"{name}.json").write_text(
            json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(
        f"{len(report['fits'])} strokes. Review residuals above {args.tolerance}px:",
        [f["id"] for f in report["fits"] if f["max"] > args.tolerance],
    )
    print(f"{len(report['near'])} nearby endpoints; inspect {out / 'fit.json'}")
    if art.ink_style:
        print(f"Pen sizes ({art.ink_style['preset']}, px): {art.ink_style['widths']}")
        for role in report.get("samples", {}):
            if role not in art.ink_style["measured"]:
                print(
                    f"Warning: fewer than two usable {role} samples. Check fit.json and the fallback size."
                )


def register(sub):
    cmd = sub.add_parser(
        "batch", help="fit one pen stroke per reviewed line or landmark sequence"
    )
    cmd.add_argument("plan", type=Path)
    cmd.add_argument(
        "--merge",
        action="store_true",
        help="resolve overlaps with the priority chosen for each stroke",
    )
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    cmd.add_argument("--zoom", type=int)
    cmd.add_argument(
        "--tolerance",
        type=float,
        default=2,
        help="flag residuals above this, never split a stroke",
    )
