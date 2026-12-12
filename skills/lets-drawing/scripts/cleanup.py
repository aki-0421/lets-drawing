"""Review and repair ink before creating dependent flat-color masks."""

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from bezier import fit_run, has_loop
from brush import centerline
from curves import path_data, sample_path, smooth_path, stabilize_points
from junctions import pen_motion
from merge import layer_names
from overlap import _controls
from PIL import Image, ImageDraw
from regions import Regions
from turns import check_bends


@dataclass
class Stroke:
    index: int
    width: float
    points: np.ndarray

    def directions(self):
        tangent = np.gradient(self.points, axis=0)
        return tangent / np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-9)


def _duplicate(stroke, other):
    # A short parallel echo can run in either direction. Crossings are not
    # duplicates. Ignore mere proximity where two tips meet.
    p, q = stroke.points, other.points
    if len(p) > len(q) or (len(p) == len(q) and stroke.index < other.index):
        return False
    widths = stroke.width + other.width
    radius = max(2.5, 1.5 * widths)
    low, high = p.min(axis=0) - radius, p.max(axis=0) + radius
    local = np.flatnonzero(np.all((q >= low) & (q <= high), axis=1))
    if len(local) < 2:
        return False
    dsq = np.sum((p[:, None] - q[local]) ** 2, axis=2)
    nearest = local[dsq.argmin(axis=1)]
    parallel = np.abs(np.sum(stroke.directions() * other.directions()[nearest], axis=1))
    distance = np.sqrt(dsq.min(axis=1))
    if np.mean((distance <= max(1.6, 0.7 * widths)) & (parallel > 0.9)) >= 0.85:
        return True
    # A second pen pass can leave a narrow white channel. Require a
    # substantial run along the longer curve, not just two close endpoints.
    return (
        8 <= len(p) <= len(q) * 0.6
        and np.ptp(nearest) >= len(p) * 0.65
        and np.mean((distance <= radius) & (parallel > 0.83)) >= 0.70
    )


def _gap(stroke, others, reverse, gap):
    p = stroke.points[::-1] if reverse else stroke.points
    tip = p[-1]
    tangent = tip - p[max(0, len(p) - 6)]
    tangent /= max(np.linalg.norm(tangent), 1e-9)
    best = None
    for other in others:
        q = other.points
        if other is stroke:
            q = p[: -max(5, int(gap * 2))]
        if not len(q):
            continue
        delta = q - tip
        distance = np.linalg.norm(delta, axis=1)
        if distance.min() <= max(0.7, (stroke.width + other.width) * 0.42):
            return None
        near = np.flatnonzero((distance <= gap) & (delta @ tangent > 0.74 * distance))
        if len(near):
            k = near[distance[near].argmin()]
            if best is None or distance[k] < best[0]:
                best = distance[k], other.index, q[k]
    return best


def _shake(points, radius):
    if len(points) < max(12, 4 * radius):
        return None
    # Count changes of side relative to the smoothed tangent. A single
    # intentional kink or a long gentle bend is not repeated hand shake.
    smooth = stabilize_points(points, radius)
    tangent = np.gradient(smooth, axis=0)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    residual = np.sum((points - smooth) * normal, axis=1) / np.maximum(
        0.001, np.linalg.norm(normal, axis=1)
    )
    peaks = residual[np.abs(residual) > 0.42]
    if np.count_nonzero(peaks[:-1] * peaks[1:] < 0) >= 3:
        return points[np.abs(residual).argmax()]
    return None


def inspect_strokes(events, names, gap, radius):
    strokes = []
    names_map = layer_names(events)
    trimmed = {cut["back"]: cut["pieces"] for e in events for cut in e.get("trims", [])}
    for i, e in enumerate(events):
        if (
            e["op"] == "paint"
            and names_map.get(e["layer"], e["layer"]) in names
            and "width" in e
            and not e["erase"]
            and not e.get("on_mask")
            and e["opacity"]
        ):
            for piece in trimmed.get(e.get("pen_id"), [e]):
                strokes.append(Stroke(i, e["width"], sample_path(centerline(piece))))
    # A tile index keeps each check local even on dense line art.
    grid = defaultdict(set)

    def tiles(stroke, pad=0):
        lo = np.floor((stroke.points.min(axis=0) - pad) / 64).astype(int)
        hi = np.floor((stroke.points.max(axis=0) + pad) / 64).astype(int)
        for y in range(lo[1], hi[1] + 1):
            for x in range(lo[0], hi[0] + 1):
                yield x, y

    for i, s in enumerate(strokes):
        for key in tiles(s):
            grid[key].add(i)
    bridges = set()
    for stroke in strokes:
        ids = set().union(
            *(grid[key] for key in tiles(stroke, max(gap, stroke.width * 2)))
        )
        near = [strokes[i] for i in sorted(ids)]
        index = stroke.index
        points = stroke.points
        if len(points) <= max(48, stroke.width * 16):
            match = next(
                (
                    other
                    for other in near
                    if other is not stroke and _duplicate(stroke, other)
                ),
                None,
            )
            if match:
                yield {
                    "kind": "duplicate",
                    "at": points[len(points) // 2].tolist(),
                    "stroke": index,
                    "other": match.index,
                }
        shake = _shake(points, radius)
        if shake is not None:
            yield {"kind": "jitter", "at": shake.tolist(), "stroke": index}
        if np.linalg.norm(points[0] - points[-1]) <= 0.7:
            continue
        for reverse in (False, True):
            result = _gap(stroke, near, reverse, gap)
            if result:
                distance, other, target = result
                end = points[0 if reverse else -1]
                key = tuple(sorted([tuple(np.rint(end)), tuple(np.rint(target))]))
                if key not in bridges:
                    bridges.add(key)
                    yield {
                        "kind": "gap",
                        "at": end.tolist(),
                        "to": target.tolist(),
                        "stroke": index,
                        "other": other,
                        "distance": round(float(distance), 2),
                    }


def inspect_fills(regions, seeds, colors):
    owners = {}
    for part, points in seeds.items():
        for point in points:
            i = regions.at(*point)
            if not i:
                yield {"kind": "on_ink", "at": point, "part": part}
            elif i in owners and owners[i][0] != part:
                other, start = owners[i]
                yield {
                    "kind": "leak",
                    "at": point,
                    "part": part,
                    "other_part": other,
                    "to": start,
                    "region": i,
                }
            else:
                owners[i] = (part, point)
    if colors:
        warnings = []
        regions.sample(colors, warnings=warnings)
        for warning in warnings:
            yield dict(kind="mixed", **warning)


def _mark(image, issues):
    pen = ImageDraw.Draw(image)
    for issue in issues:
        x, y = issue["at"]
        color = {"gap": "#0071c8", "jitter": "#8a34c4", "duplicate": "#ed5a09"}.get(
            issue["kind"], "#cc0042"
        )
        if "to" in issue:
            pen.line([(x, y), tuple(issue["to"])], fill=color, width=2)
        pen.ellipse((x - 8, y - 8, x + 8, y + 8), outline=color, width=2)
        pen.text(
            (x + 7, y + 4),
            str(issue["id"]),
            fill=color,
            stroke_width=2,
            stroke_fill="white",
        )


def _review(art, args, stem):
    seeds = json.loads(args.seeds.read_text(encoding="utf-8")) if args.seeds else {}
    regions = Regions(art, [art[name] for name in args.ink], close=0)
    issues = [
        *inspect_strokes(art.events, regions.visible_ink, args.gap, args.radius),
        *inspect_fills(regions, seeds, args.colors),
    ]
    names_map = layer_names(art.events)
    for i, issue in enumerate(issues, 1):
        issue["id"] = i
        for key in ("stroke", "other"):
            if key in issue:
                name = art.events[issue[key]]["layer"]
                issue[key + "_layer"] = names_map.get(name, name)
    data = {
        "events": art.events,
        "ink": args.ink,
        "gap": args.gap,
        "radius": args.radius,
        "issues": issues,
    }
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    report = {
        "fingerprint": digest,
        "boundary_only": sorted(set(args.ink) - regions.visible_ink),
        "counts": Counter(i["kind"] for i in issues),
        "issues": issues,
    }
    if stem:
        out = args.out
        image = regions.ink_alpha.point(lambda a: 255 - a).convert("RGB")
        _mark(image, issues)
        image.save(out / f"{stem}.png")
        regions.map(out / f"{stem}-regions.png")
        (out / f"{stem}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(out / f"{stem}.json", dict(report["counts"]))
    return report, regions.ink_alpha


def _comparison(before, after, selection, output):
    """Show the selected corrections at 2x without annotations on the lines."""
    columns = min(2, len(selection))
    sheet = Image.new(
        "L", (columns * 460, ((len(selection) + columns - 1) // columns) * 188), 235
    )
    labels = ImageDraw.Draw(sheet)
    for k, issue in enumerate(selection):
        x, y = map(round, issue["at"])
        left, top = (k % columns) * 460, (k // columns) * 188
        for side, (label, mask) in enumerate((("before", before), ("after", after))):
            crop = mask.crop((x - 56, y - 40, x + 56, y + 40)).point(lambda a: 255 - a)
            origin = left + 4 + side * 228
            sheet.paste(
                crop.resize((224, 160), Image.Resampling.NEAREST), (origin, top + 23)
            )
            labels.text(
                (origin, top + 4), f"#{issue['id']} {issue['kind']} / {label}", fill=30
            )
    sheet.save(output)


def _join_cubic(art, mark, issue):
    # Shift the adjoining handle with the endpoint to preserve its tangent.
    curve = _controls(mark)
    first = math.dist(curve[0, 0], issue["at"]) < math.dist(curve[-1, -1], issue["at"])
    end = 0 if first else -1
    key = mark["pen_id"] + (".start" if first else ".end")
    xy = art.anchors[key]
    if any(name != key and p == xy for name, p in art.anchors.items()):
        raise ValueError(f"Shared endpoint {key}: update its anchor in the plan")
    target = np.round(issue["to"], 3)
    if first:
        curve[0, :2] += target - curve[0, 0]
    else:
        curve[-1, 2:] += target - curve[-1, -1]
    if has_loop(np.round(curve, 3)):
        raise ValueError(f"Moving {key} would create a loop. Reselect the points")
    check_bends(curve.round(3), mark["pen_id"])
    art.anchors[key] = target.tolist()
    mark["path"] = path_data(curve)
    mark["motion"] = pen_motion(curve)
    if mark.get("pressure"):
        mark["pressure"] = list(mark["pressure"])
        mark["pressure"][end] = max(
            mark["pressure"][end], min(1.0, 1.3 / mark["width"])
        )


def repair(art, issues, radius):
    """Apply only selected changes to a copy, preserving order and pen settings."""
    if any("mask" in event and event["op"] == "paint" for event in art.events):
        raise ValueError(
            "Run cleanup before bucket fills. Use --until at the start of flats."
        )
    removed = {issue["stroke"] for issue in issues if issue["kind"] == "duplicate"}
    contacts = {c["on"] for e in art.events for c in e.get("contacts", [])}
    contacts.update(cut["back"] for e in art.events for cut in e.get("trims", []))
    separate = {name for e in art.events for name in e.get("separate", [])}
    bridges = defaultdict(list)
    for issue in issues:
        kind = issue["kind"]
        if kind not in ("duplicate", "jitter", "gap"):
            raise ValueError(
                f"{kind} needs revised seeds or an explicit boundary in the recipe"
            )
        i = issue["stroke"]
        e = art.events[i]
        if e.get("separate") or e.get("pen_id") in separate:
            raise ValueError("Keep separate edges apart. Revise the pair in its batch")
        if issue.get("other") in removed or (i in removed and kind != "duplicate"):
            raise ValueError(
                "Repair duplicates first, then inspect the remaining lines again"
            )
        if (
            e.get("trims")
            or e.get("pen_id") in contacts
            or (kind == "duplicate" and "edge" in e)
        ):
            raise ValueError(
                "Correct the foreground contour in its batch and refit dependent strokes"
            )
        if kind == "duplicate" and "pen_id" in e:
            for side in (".start", ".end"):
                art.anchors.pop(e["pen_id"] + side, None)
        if kind == "jitter":
            points = sample_path(centerline(e))
            if "pen_id" in e:
                spans, _ = fit_run(stabilize_points(points, radius))
                check_bends(spans.round(3), e["pen_id"])
                e["path"] = path_data(spans)
                e["motion"] = pen_motion(spans)
            else:
                e["path"] = smooth_path(points, stabilize=radius)
        elif kind == "gap":
            if "pen_id" in e:
                _join_cubic(art, e, issue)
            else:
                x, y = issue["at"]
                a, b = issue["to"]
                bridges[i].append(dict(e, path=f"M{x} {y}L{a} {b}", pressure=None))
    art.events = [
        mark
        for i, e in enumerate(art.events)
        if i not in removed
        for mark in (e, *bridges[i])
    ]


def cleanup(art, args):
    if args.gap <= 0 or args.radius <= 0:
        raise ValueError("Gap and radius must be positive")
    if args.until is not None:
        if not 0 < args.until <= len(art.events):
            raise ValueError("Invalid history checkpoint")
        art.events = art.events[: args.until]
    known = {e["layer"] for e in art.events if e["op"] == "layer"}
    if not set(args.ink) <= known:
        raise ValueError(f"Unknown ink layers: {set(args.ink) - known}")
    guides = {e["layer"] for e in art.events if e["op"] == "guide"}
    if guides.intersection(args.ink):
        raise ValueError("Underlays cannot be used as ink boundaries")
    artifacts = {
        "report.json",
        "after.json",
        "report.png",
        "after.png",
        "report-regions.png",
        "after-regions.png",
        "clean.json",
        "changes.png",
    }
    paths = {(args.out / name).resolve() for name in artifacts}
    if any(f and f.resolve() in paths for f in (args.source, args.colors, args.seeds)):
        raise ValueError("Use a new review directory to preserve the source")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.fix:
        _review(art, args, "report")
        return
    before = json.loads((args.out / "report.json").read_text(encoding="utf-8"))
    review, old_ink = _review(art, args, None)
    if before["fingerprint"] != review["fingerprint"]:
        raise ValueError(
            "Stale cleanup IDs. Re-run without --fix and review the new report"
        )
    selection = [i for i in review["issues"] if i["id"] in args.fix]
    if len(selection) != len(set(args.fix)):
        raise ValueError("Unknown cleanup ID")
    target = args.out / "clean.json"
    repair(art, selection, args.radius)
    _, new_ink = _review(art, args, "after")
    _comparison(old_ink, new_ink, selection, args.out / "changes.png")
    art.save(target)
    print(target)


def register(sub):
    cmd = sub.add_parser(
        "cleanup", help="check inks before filling, or apply reviewed correction IDs"
    )
    cmd.add_argument("source", type=Path)
    cmd.add_argument("-o", "--out", type=Path, required=True, help="review directory")
    cmd.add_argument(
        "--ink",
        action="append",
        required=True,
        help="ink layer, repeat for multiple layers",
    )
    cmd.add_argument("--until", type=int, help="exclusive end of the ink history")
    cmd.add_argument(
        "--seeds", type=Path, help="JSON mapping part names to interior [x,y] pairs"
    )
    cmd.add_argument("--colors", type=Path, help="optional aligned flat-color guide")
    cmd.add_argument(
        "--gap", type=float, default=5, help="gap search distance in canvas pixels"
    )
    cmd.add_argument("--radius", type=float, default=4, help="stabilization radius")
    cmd.add_argument(
        "--fix", nargs="+", type=int, help="apply only reviewed IDs from report.json"
    )
