"""Turn each reviewed, ordered sequence into one continuous pen action."""

import base64
import json
import math
from pathlib import Path

import cv2
import numpy as np
from bezier import fit_run, nearest_on_curve, reviewed_fit
from curves import path_data, stabilize_points
from drawing import Drawing
from linework import connect, detect
from merge import PRIORITIES, Conflict, InkMerge, layer_names
from overlap import _controls, trim
from PIL import Image, ImageDraw
from points import check_source, crop_box, enlarge, labels, read_rough
from render import Renderer
from turns import SharpTurn, segment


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


def _resolve(ref, pages, anchors, page):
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
    if page not in pages or key not in pages[page]["points"]:
        raise ValueError(f"Unknown candidate {page}:{key}")
    return pages[page]["points"][key]


def _contact(art, ref, pages, page):
    # The front edge stays intact. Only move the end of the rear stroke.
    mark = next((e for e in art.events if e.get("pen_id") == ref["on"]), None)
    if not mark:
        raise ValueError(f"Draw the foreground stroke {ref['on']} first")
    curve = _controls(mark)
    near = np.array(_resolve(ref["near"], pages, art.anchors, page))
    xy = nearest_on_curve(curve, near)
    if np.linalg.norm(xy - near) > ref.get("max_distance", 12):
        raise ValueError(f"Selected contact is too far from {ref['on']}")
    current = layer_names(art.events).get(mark["layer"], mark["layer"])
    return np.round(xy, 3).tolist(), current


def _selection(item, page, runs):
    if sum(k in item for k in ("line", "lines", "points")) != 1:
        raise ValueError("Use one of line, lines or points per pen action")
    if "segment" in item and "line" not in item:
        raise ValueError("Select a segment of one line")
    if "points" in item:
        return item["points"]
    keys = item["lines"] if "lines" in item else [item["line"]]
    if (
        not page
        or not isinstance(keys, list)
        or not keys
        or len(set(keys)) != len(keys)
    ):
        raise ValueError("Choose unique lines and a single source page")
    paths = []
    for name in keys:
        row = page.get("lines", {}).get(name)
        if not row or row["partial"] or name not in runs:
            raise ValueError(f"Choose complete line {name} from a full page")
        raw = runs[name]
        chosen = [page["points"][str(k)] for k in row["points"]]
        if not np.allclose(raw[[0, -1]], [chosen[0], chosen[-1]], atol=0.001):
            raise ValueError(f"Stale selection {name}. Run suggest again")
        paths.append(segment(raw, name, item.get("segment")))
    # Recover the full subpixel evidence after the artist has selected the
    # runs. Filter across joins once, without pinning interior junctions.
    joined = connect(paths)
    if len(paths) > 1:
        segment(joined, item["id"])
    p = stabilize_points(joined, 2.3)
    if item.get("reverse"):
        p = p[::-1]
    return p.round(3).tolist()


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


def _stroke(art, item, pages, default_page, runs):
    name = item["id"]
    if (
        not isinstance(name, str)
        or not name
        or any(e.get("pen_id") == name for e in art.events)
        or any(name + side in art.anchors for side in (".start", ".end"))
    ):
        raise ValueError(f"Each stroke needs a unique id: {name!r}")
    page = item.get("page", default_page)
    refs = _selection(item, pages.get(page), runs)
    points = []
    contacts = []
    for i, ref in enumerate(refs):
        if isinstance(ref, dict):
            if i not in (0, len(refs) - 1):
                raise ValueError("A contact must start or end the visible pen stroke")
            xy, front = _contact(art, ref, pages, page)
            contacts.append({"on": ref["on"], "front": front, "at": xy, "index": i})
            points.append(xy)
        else:
            points.append(_resolve(ref, pages, art.anchors, page))
    try:
        if "line" in item or "lines" in item:
            spans, errors = fit_run(points, item.get("fit_error", 0.65))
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
    except SharpTurn:
        raise
    except ValueError as exc:
        raise ValueError(f"Stroke {name}: {exc}") from exc
    layer_name = item["layer"]
    front = next((art[c["front"]] for c in contacts if c["front"] != layer_name), None)
    try:
        ink = art[layer_name]
    except KeyError:
        ink = art.layer(layer_name, folder=item.get("folder", "人物/線画"), below=front)
    if layer_name == "清書用下絵":
        raise ValueError("Draw on a separate ink layer")
    width = item.get("width", max(1.0, min(art.width, art.height) / 750))
    pressure = item.get("pressure")
    if pressure is not None:
        pressure = list(pressure)
        # A shared junction must retain ink even when the stroke tapers.
        for j in (0, -1):
            if isinstance(refs[j], dict) or str(refs[j]).startswith("@"):
                pressure[j] = max(pressure[j], min(1, 1.3 / width))
    ink.stroke(
        path_data(spans),
        item.get("color", "#553044"),
        width,
        pressure=pressure,
        opacity=item.get("opacity", 1),
    )
    art.events[-1]["pen_id"] = name
    art.events[-1]["priority"] = item["priority"]
    if "line" in item:
        art.events[-1]["rough_line"] = item["line"]
        if "segment" in item:
            art.events[-1]["segment"] = item["segment"]
    if "lines" in item:
        art.events[-1]["rough_lines"] = item["lines"]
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
    art.anchors[name + ".start"] = points[0]
    art.anchors[name + ".end"] = points[-1]
    cuts = []
    for spec in item.get("trim", []):
        near = (
            _resolve(spec["near"], pages, art.anchors, page) if "near" in spec else None
        )
        cuts.append(trim(art, art.events[-1], spec, near))
    excluded = []
    if rejected is not None:
        excluded = [
            {
                "candidate": refs[rejected],
                "at": points[rejected],
                "distance": round(float(errors[rejected]), 3),
            }
        ]
        errors[rejected] = 0
    peak = int(np.argmax(errors))
    return {
        "id": name,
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
        "candidate": refs[peak],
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
    assigned = set()
    for group in ("eye_paint", "brow_paint"):
        _defer_face(art, plan, pages, group, assigned)
    runs = {}
    if any("line" in row or "lines" in row for row in plan["strokes"]):
        runs = {
            f"L{i}": p
            for i, p in enumerate(detect(alpha, 255 - np.asarray(gray), threshold), 1)
        }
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
        fits.append(_stroke(art, item, pages, default, runs))
        event = art.events[-1]
        merged.extend(engine.stroke(event, allow_merge, pending))
    for join in plan.get("merges", []):
        if join.get("priority") not in PRIORITIES:
            raise ValueError(f"Choose a merge priority for {join['from']}")
        merged.extend(engine.layers(join["from"], join["into"], join["priority"]))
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
    return art, {"fits": fits, "near": near, "occluded": skipped, "merged": merged}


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
            if "auto" not in cut and order[cut["layer"]] > order[event["layer"]]:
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
