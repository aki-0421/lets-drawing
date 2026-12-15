"""Compare every source run with the pen geometry still visible after edits."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from bezier import fit_run, samples
from drawing import Drawing
from linework import detect, simplify
from merge import layer_names
from overlap import _controls
from PIL import Image, ImageDraw
from points import check_source, read_rough
from render import Renderer, rgba


def _distance(points, other):
    if not len(points):
        return np.empty(0)
    if not len(other):
        return np.full(len(points), np.inf)
    d, _ = cv2.batchDistance(
        points.astype(np.float32),
        other.astype(np.float32),
        cv2.CV_32F,
        normType=cv2.NORM_L2,
        K=1,
    )
    return d[:, 0]


def _correct(targets, record, source, size):
    if record.get("source") != source:
        raise ValueError("The corrections belong to a different rough")
    seen = set()
    for edit in record["edits"]:
        name = edit["line"]
        if name in seen or name not in targets or not edit.get("reason", "").strip():
            raise ValueError("Supply one reason and replacement per known line")
        seen.add(name)
        paths = edit.get("paths", [edit.get("points", [])])
        if not paths or ("points" in edit and "paths" in edit):
            raise ValueError("Supply one or more ordered replacement curves")
        replacement = []
        for points in paths:
            xy = np.asarray(points, dtype=float)
            if (
                xy.ndim != 2
                or xy.shape[1] != 2
                or len(xy) < 2
                or not np.isfinite(xy).all()
            ):
                raise ValueError("Each correction needs an ordered replacement curve")
            if np.any(xy < 0) or np.any(xy >= size):
                raise ValueError("The corrected path must be on the canvas")
            spans, _ = fit_run(xy, edit.get("fit_error", 0.65))
            replacement.append(samples(spans)[1])
        targets[name] = np.vstack(replacement)


def _visible(art, targets):
    names = layer_names(art.events)
    visible = {
        cut["back"]: cut["pieces"] for e in art.events for cut in e.get("trims", [])
    }
    render = Renderer(art, solid_ink=True).advance()
    cache = {}
    for mark in art.events:
        if "pen_id" not in mark or not mark["opacity"] or mark["erase"]:
            continue
        name = names.get(mark["layer"], mark["layer"])
        layer = render.layers[name]
        if not layer.visible or not layer.opacity:
            continue
        if layer.clip:
            raise ValueError("Check the independent ink layers before clipping paint")
        if name not in cache:
            cache[name] = np.asarray(rgba(layer.image()).getchannel("A"))
        mask = cache[name]
        pens = visible.get(mark["pen_id"], [mark])
        for i, piece in enumerate(pens):
            _, xy, _ = samples(_controls(piece))
            x, y = np.floor(xy).astype(int).T
            left, top, right, bottom = layer.bounds
            valid = (x >= left) & (x < right) & (y >= top) & (y < bottom)
            valid[valid] = mask[y[valid] - top, x[valid] - left] * layer.opacity >= 8
            if valid.any():
                key = mark.get("rough_line")
                if "covers" in mark:
                    ids = mark["covers"]
                    if len(ids) != len(pens):
                        raise ValueError(
                            f"{mark['pen_id']}: match covers to visible pieces in order"
                        )
                    key = ids[i]
                path = xy[valid]
                if "rough_lines" in mark:
                    # Allocate each sample to exactly one run, even after trims.
                    ids = mark["rough_lines"]
                    closest = np.argmin(
                        [_distance(path, targets[k]) for k in ids], axis=0
                    )
                    for j, k in enumerate(ids):
                        if np.any(closest == j):
                            yield mark["pen_id"], k, path[closest == j]
                else:
                    yield mark["pen_id"], key, path


def _nearest_run(points, keys, bounds, targets):
    # For unlabeled manual strokes, assign each visible piece to ONE contour.
    # A straight chord between two tips cannot claim both edges of a lock.
    lo, hi = points.min(axis=0), points.max(axis=0)
    possible = np.flatnonzero(
        np.all((bounds[:, 0] <= hi + 2) & (bounds[:, 1] >= lo - 2), axis=1)
    )
    if not len(possible):
        possible = np.arange(len(keys))
    return min(
        (keys[i] for i in possible), key=lambda k: _distance(points, targets[k]).mean()
    )


def _peak(distances):
    v = max(distances, default=0)
    return round(float(v), 3) if np.isfinite(v) else None


def inspect(art, rough, tolerance=2, corrections=None):
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Use a positive, finite tolerance in rough pixels")
    guide = next((e for e in art.events if e["op"] == "guide"), None)
    if not guide or not art.rough_id:
        raise ValueError("Use a point-batch ink history with a matching rough")
    threshold = guide.get("threshold", 205)
    gray, alpha, source = read_rough(rough, threshold)
    check_source(art, source, gray.size)
    raw = {
        f"L{i}": p
        for i, p in enumerate(detect(alpha, 255 - np.asarray(gray), threshold), 1)
    }
    if not raw:
        raise ValueError("No lines detected in the rough")
    face = {}
    deferred = []
    assigned = set()
    targets = raw.copy()
    for group in ("eye_paint", "brow_paint"):
        eye_paint = face[group] = {}
        for side, ids in guide.get(group, {}).items():
            eye_paint[side] = {}
            for spec in ids:
                key = spec["line"] if isinstance(spec, dict) else spec
                if key not in targets or key in assigned:
                    raise ValueError(f"Unknown or repeated eye detail {key}")
                assigned.add(key)
                path = targets.pop(key)
                if isinstance(spec, dict):
                    # A brow or eyelash can be detected together with a lock of hair.
                    d = np.linalg.norm(np.asarray(spec["keep"])[:, None] - path, axis=2)
                    a, b = sorted(np.argmin(d, axis=1))
                    if (
                        a == b
                        or d.min(axis=1).max() > 2
                        or (a == 0 and b == len(path) - 1)
                    ):
                        raise ValueError(
                            f"{key}: choose a proper ink interval on the run"
                        )
                    targets[key] = path[a : b + 1]
                    parts = [p for p in (path[: a + 1], path[b:]) if len(p) > 1]
                else:
                    parts = [path]
                deferred.extend(parts)
                eye_paint[side][key] = [simplify(p).round(3).tolist() for p in parts]
    if not targets:
        raise ValueError("No contours left for the ink check")
    if corrections is not None:
        _correct(targets, corrections, source, gray.size)
    keys = list(targets)
    bounds = np.array([[p.min(axis=0), p.max(axis=0)] for p in targets.values()])
    marks = defaultdict(list)
    overlay = Image.fromarray(255 - alpha // 2).convert("RGB")
    pen = ImageDraw.Draw(overlay)
    for part in deferred:
        pen.point(list(map(tuple, part)), fill="#da8a00")
    for name, key, path in _visible(art, targets):
        if key is None:
            key = _nearest_run(path, keys, bounds, targets)
        if key not in targets:
            raise ValueError(f"{name}: unknown rough line {key}")
        marks[key].append((name, path))
        pen.point(list(map(tuple, path)), fill="#365255")
    rows, issues = {}, []
    for key, target in targets.items():
        items = marks[key]
        ids = [name for name, _ in items]
        xy = np.vstack([p for _, p in items]) if items else np.empty((0, 2))
        forward = _distance(target, xy)
        reverse = _distance(xy, target)
        row = rows[key] = {
            "pens": ids,
            "rough_to_ink": _peak(forward),
            "ink_to_rough": _peak(reverse),
        }
        if target is not raw[key]:
            row["original_to_ink"] = _peak(_distance(raw[key], xy))
            pen.point(list(map(tuple, target)), fill="#1c936b")
        for kind, points, distances, color in (
            ("missing", target, forward, "#e32049"),
            ("drift", xy, reverse, "#1552ff"),
        ):
            bad = distances > tolerance
            row[kind] = int(bad.sum())
            if not bad.any():
                continue
            failed = points[bad]
            at = points[distances.argmax()]
            lo = np.maximum(0, np.floor(failed.min(axis=0)).astype(int) - 12)
            hi = np.minimum(gray.size, np.ceil(failed.max(axis=0)).astype(int) + 12)
            issues.append(
                {
                    "kind": kind,
                    "line": key,
                    "pens": ids,
                    "samples": len(failed),
                    "max": _peak(distances),
                    "at": at.round(2).tolist(),
                    "crop": np.r_[lo, hi - lo].tolist(),
                }
            )
            for x, y in failed:
                pen.ellipse((x - 1, y - 1, x + 1, y + 1), fill=color)
            x, y = at
            pen.ellipse((x - 6, y - 6, x + 6, y + 6), outline=color, width=2)
    return {
        "passed": not issues,
        "source": source,
        "threshold": threshold,
        "tolerance": tolerance,
        "detected": len(raw),
        **face,
        "total": len(rows),
        "matched": len(rows) - len({item["line"] for item in issues}),
        "missing": sum(r["missing"] for r in rows.values()),
        "drift": sum(r["drift"] for r in rows.values()),
        "edits": corrections["edits"] if corrections else [],
        "issues": issues,
        "lines": rows,
    }, overlay


def check(args):
    out = args.out
    outputs = {(out / name).resolve() for name in ("report.json", "overlay.png")}
    if any(
        f and f.resolve() in outputs
        for f in (args.source, args.rough, args.corrections)
    ):
        raise ValueError("Choose a separate folder for the ink check")
    edits = (
        json.loads(args.corrections.read_text(encoding="utf-8"))
        if args.corrections
        else None
    )
    report, view = inspect(Drawing.load(args.source), args.rough, args.tolerance, edits)
    report["history"] = hashlib.sha256(args.source.read_bytes()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    view.save(out / "overlay.png")
    print(
        f"{report['matched']}/{report['total']} lines. Missing samples: {report['missing']}. Drift: {report['drift']}. {out / 'report.json'}"
    )
    if not report["passed"]:
        raise SystemExit(1)


def register(sub):
    cmd = sub.add_parser(
        "ink-check", help="check every rough contour against visible ink after cleanup"
    )
    cmd.add_argument("source", type=Path)
    cmd.add_argument("--rough", type=Path, required=True)
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.add_argument("--tolerance", type=float, default=2)
    cmd.add_argument("--corrections", type=Path)
