"""Suggest numbered landmarks along separate, ordered paths in a line rough."""

import hashlib
import json
from pathlib import Path

import numpy as np
from bezier import samples
from drawing import Drawing
from junctions import CLEARANCE, Junctions, clear_mask, overdraw, prepare
from linework import continuations, detect, simplify
from PIL import Image, ImageDraw, ImageFont
from turns import split_runs


def read_rough(path, threshold):
    if not 1 <= threshold <= 255:
        raise ValueError("Threshold must be in 1..255")
    with Image.open(path) as image:
        image = image.convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    gray = Image.alpha_composite(white, image).convert("L")
    # Keep antialiasing and remove the paper texture. This is only a guide.
    alpha = np.array(gray)
    alpha = np.where(alpha < threshold, 255 - alpha, 0).astype(np.uint8)
    return gray, alpha, hashlib.sha256(path.read_bytes()).hexdigest()


def crop_box(size, crop):
    if not crop:
        return (0, 0, *size)
    x, y, w, h = crop
    if x < 0 or y < 0 or min(w, h) <= 0 or x + w > size[0] or y + h > size[1]:
        raise ValueError("Crop must lie inside the rough, in original pixels")
    return x, y, x + w, y + h


def candidates(alpha, box, step=5, tolerance=0.55, *, tone=None, threshold=205):
    runs = {f"L{i}": p for i, p in enumerate(detect(alpha, tone, threshold), 1)}
    return _page(split_runs(runs)[0], box, step, tolerance)


def _landmarks(raw, centers, step, tolerance):
    """Simplify each clear stretch so even a straight has two usable ends."""
    if not centers:
        return simplify(raw, step, tolerance)

    safe = clear_mask(raw.round(3), centers, CLEARANCE)
    edges = np.flatnonzero(np.diff(np.r_[False, safe, False]))
    pieces = []
    for a, b in edges.reshape(-1, 2):
        if b - a >= 2:
            pieces.append(simplify(raw[a:b], step, tolerance))
    if not pieces:
        return raw[:0]
    p = np.concatenate(pieces)
    return p[clear_mask(p.round(3), centers, CLEARANCE)]


def _page(paths, box, step, tolerance, junctions=None, hits=None):
    x0, y0, x1, y1 = box
    junctions = junctions or Junctions(paths)
    coords = {}
    ids = {}
    lines = {}
    cuts = {k: list(v) for k, v in junctions.zones.items()}
    for hit in (hits or {}).values():
        # Keep a deliberately split corner addressable on both sections.
        if len({key.split(".")[0] for key in hit["lines"]}) > 1:
            for name in hit["lines"]:
                cuts.setdefault(name, []).append(hit["at"])
    for name, raw in paths.items():
        if np.any(raw.max(axis=0) < [x0, y0]) or np.any(raw.min(axis=0) >= [x1, y1]):
            continue
        points = _landmarks(raw, cuts.get(name), step, tolerance)
        selected = []
        for x, y in points:
            if x0 <= x < x1 and y0 <= y < y1:
                key = round(float(x), 3), round(float(y), 3)
                point = ids.setdefault(key, len(ids) + 1)
                coords[str(point)] = list(key)
                selected.append(point)
        inside = np.all((raw >= [x0, y0]) & (raw < [x1, y1]), axis=1)
        if selected or inside.any():
            lines[name] = {
                "points": selected,
                "source_ends": raw[[0, -1]].round(3).tolist(),
                "samples": [f"{name}#{i}" for i in range(len(selected))],
                "parent": name.split(".")[0],
                "partial": not inside.all(),
                "box": [
                    *np.floor(raw.min(axis=0)).astype(int).tolist(),
                    *np.ceil(raw.max(axis=0)).astype(int).tolist(),
                ],
            }
    return coords, lines


def landmarks(alpha, box, step):
    return candidates(alpha, box, step)[0]


def line_map(view, coords, lines, box, zoom, shapes, *, number=False):
    draw = ImageDraw.Draw(view)
    tags = {}
    colors = ["#0b7baf", "#cc3b62", "#079871", "#ad5524", "#7752bd"]
    for i, (name, line) in enumerate(lines.items()):
        pts = [coords[str(k)] for k in line["points"]]
        color = colors[i % len(colors)]
        if name in shapes:
            _, path, _ = samples(shapes[name])
            draw.line(
                list(map(tuple, (path - box[:2]) * zoom)),
                fill=color,
                width=max(2, zoom // 2),
            )
        if number:
            for j, xy in enumerate(pts):
                tags[f"{name}#{j}"] = xy
        elif pts:
            tags[name] = pts[len(pts) // 2]
        elif name in shapes:
            tags[name] = path[len(path) // 2]
    return labels(view, tags, box, zoom, "#233653")


def enlarge(image, box, zoom):
    if not 1 <= zoom <= 12:
        raise ValueError("Zoom must be between 1 and 12")
    x, y, r, b = box
    return (
        image.crop(box)
        .resize(((r - x) * zoom, (b - y) * zoom), Image.Resampling.LANCZOS)
        .convert("RGB")
    )


def labels(image, coords, box, zoom, color):
    """Draw leader lines and choose a free label position in crowded regions."""
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=13)
    occupied = Image.new("1", image.size)
    used = ImageDraw.Draw(occupied)
    points = [
        (name, round((x - box[0]) * zoom), round((y - box[1]) * zoom))
        for name, (x, y) in coords.items()
        if box[0] <= x < box[2] and box[1] <= y < box[3]
    ]
    for _, x, y in points:
        used.rectangle((x - 3, y - 3, x + 3, y + 3), fill=1)
    for name, x, y in points:
        w = round(draw.textlength(name, font=font)) + 4
        choices = []
        for off in (5, 17, 32, 50):
            for a, b in (
                (off, -16),
                (off, 1),
                (-w - off, -16),
                (-w - off, 1),
                (0, -off - 16),
                (0, off),
            ):
                l = max(0, min(x + a, image.width - w))
                t = max(0, min(y + b, image.height - 16))
                rect = (l, t, l + w, t + 16)
                choices.append((occupied.crop(rect).getbbox() is not None, off, rect))
            if any(not hit for hit, _, _ in choices):
                break
        _, _, rect = min(choices)
        l, t, r, b = rect
        used.rectangle(rect, fill=1)
        draw.line((x, y, min(max(x, l), r), min(max(y, t), b)), fill=color)
        draw.text(
            (l + 2, t), name, font=font, fill=color, stroke_width=2, stroke_fill="white"
        )
    for _, x, y in points:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline="white")
    return image


def intersection_map(view, shapes, hits, unresolved, box, zoom):
    draw = ImageDraw.Draw(view)
    for spans in shapes.values():
        for extra in overdraw(spans)[[0, -1]]:
            _, p, _ = samples(extra[None])
            draw.line(
                list(map(tuple, (p - box[:2]) * zoom)),
                fill="#d65a31",
                width=max(1, zoom // 2),
            )
    for spans in shapes.values():
        _, p, _ = samples(spans)
        draw.line(
            list(map(tuple, (p - box[:2]) * zoom)),
            fill="#157c89",
            width=max(1, zoom // 2),
        )
    for row in unresolved:
        x, y = (np.array(row["at"]) - box[:2]) * zoom
        draw.ellipse((x - 5, y - 5, x + 5, y + 5), outline="#e47918", width=2)
    return labels(
        view, {name: h["at"] for name, h in hits.items()}, box, zoom, "#b40055"
    )


def suggest(args):
    gray, alpha, digest = read_rough(args.rough, args.threshold)
    box = crop_box(gray.size, args.crop)
    paths = detect(alpha, 255 - np.asarray(gray), args.threshold)
    runs = {f"L{i}": p for i, p in enumerate(paths, 1)}
    runs, splits = split_runs(runs)
    junctions = Junctions(runs)
    shapes, hits, unresolved = prepare(runs, split=True, junctions=junctions)
    coords, lines = _page(runs, box, args.step, args.curve_error, junctions, hits)
    if not lines:
        raise ValueError("No ink found in this crop")
    zoom = args.zoom or (3 if args.crop else 1)
    view = enlarge(gray, box, zoom)
    out = args.out
    if args.rough.resolve() in {
        (out / name).resolve()
        for name in (
            "rough.png",
            "points.png",
            "lines.png",
            "anchors.png",
            "intersections.png",
            "points.json",
        )
    }:
        raise ValueError("Use a new output folder to preserve the original rough")
    if args.base:
        art = Drawing.load(args.base)
        check_source(art, digest, gray.size)
        if args.base.resolve() == (out / "points.json").resolve():
            raise ValueError("Use a new output folder to preserve the ink history")
    if args.line:
        if unknown := set(args.line) - lines.keys():
            raise ValueError(f"Unknown lines in crop: {sorted(unknown)}")
        lines = {k: lines[k] for k in args.line}
        coords = {
            str(i): coords[str(i)] for line in lines.values() for i in line["points"]
        }

    def inside(p):
        return box[0] <= p[0] < box[2] and box[1] <= p[1] < box[3]

    hits = {
        k: v
        for k, v in hits.items()
        if inside(v["at"]) and set(v["lines"]).intersection(lines)
    }
    unresolved = [
        v for v in unresolved if inside(v["at"]) and set(v["lines"]).intersection(lines)
    ]
    shapes = {k: v for k, v in shapes.items() if k in lines}
    out.mkdir(parents=True, exist_ok=True)
    intersection_map(view.copy(), shapes, hits, unresolved, box, zoom).save(
        out / "intersections.png"
    )
    view.save(out / "rough.png")
    line_map(view.copy(), coords, lines, box, zoom, shapes, number=True).save(
        out / "points.png"
    )
    line_map(view.copy(), coords, lines, box, zoom, shapes).save(out / "lines.png")
    data = {
        "source": digest,
        "detector": 4,
        "junction_clearance": CLEARANCE,
        "size": gray.size,
        "box": box,
        "points": coords,
        "lines": lines,
        "splits": {
            k: v
            for k, v in splits.items()
            if f"{k}.0" in lines or any(a["parent"] == k for a in lines.values())
        },
        "intersections": hits,
        "unresolved": unresolved,
        "curves": {k: v.round(3).tolist() for k, v in shapes.items()},
        "continuations": continuations(
            {
                key: runs[key]
                for key, row in lines.items()
                if key in shapes and not row["partial"] and key == row["parent"]
            }
        ),
        "threshold": args.threshold,
        "step": args.step,
        "curve_error": args.curve_error,
    }
    (out / "points.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8"
    )
    if args.base:
        labels(view, art.anchors, box, zoom, "#00629c").save(out / "anchors.png")
    print(
        f"{len(coords)} landmarks on {len(lines)} runs in {out}. Review rough.png, lines.png, points.png and intersections.png."
    )


def check_source(art, digest, size):
    if (art.width, art.height) != size or (art.rough_id and art.rough_id != digest):
        raise ValueError("Rough and drawing must have the same source and dimensions")


def register(sub):
    cmd = sub.add_parser("suggest", help="number points on a local crop of the rough")
    cmd.add_argument("rough", type=Path)
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    cmd.add_argument("--zoom", type=int)
    cmd.add_argument(
        "--line", action="append", help="isolate one run by ID, repeatable"
    )
    cmd.add_argument("--step", type=float, default=5, help="target spacing on bends")
    cmd.add_argument(
        "--curve-error", type=float, default=0.55, help="chord error in rough pixels"
    )
    cmd.add_argument("--threshold", type=int, default=205)
    cmd.add_argument(
        "--base", type=Path, help="previous ink JSON to show shared endpoints"
    )
