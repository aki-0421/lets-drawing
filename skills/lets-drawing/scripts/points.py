"""Suggest numbered landmarks along separate, ordered paths in a line rough."""

import hashlib
import json
from pathlib import Path

import numpy as np
from drawing import Drawing
from linework import continuations, detect, simplify
from PIL import Image, ImageDraw, ImageFont
from turns import corners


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
    x0, y0, x1, y1 = box
    coords = {}
    ids = {}
    lines = {}
    for number, raw in enumerate(detect(alpha, tone, threshold), 1):
        if np.any(raw.max(axis=0) < [x0, y0]) or np.any(raw.min(axis=0) >= [x1, y1]):
            continue
        points = simplify(raw, step, tolerance)
        selected = []
        for x, y in points:
            if x0 <= x < x1 and y0 <= y < y1:
                key = round(float(x), 3), round(float(y), 3)
                point = ids.setdefault(key, len(ids) + 1)
                coords[str(point)] = list(key)
                selected.append(point)
        if selected:
            lines[f"L{number}"] = {
                "points": selected,
                "corners": corners(raw),
                "partial": len(selected) != len(points),
                "box": [
                    *np.floor(raw.min(axis=0)).astype(int).tolist(),
                    *np.ceil(raw.max(axis=0)).astype(int).tolist(),
                ],
            }
    return coords, lines


def landmarks(alpha, box, step):
    return candidates(alpha, box, step)[0]


def line_map(view, coords, lines, box, zoom):
    draw = ImageDraw.Draw(view)
    tags = {}
    colors = ["#0b7baf", "#cc3b62", "#079871", "#ad5524", "#7752bd"]
    for i, (name, line) in enumerate(lines.items()):
        pts = [coords[str(k)] for k in line["points"]]
        if not line["partial"]:
            draw.line(
                [((x - box[0]) * zoom, (y - box[1]) * zoom) for x, y in pts],
                fill=colors[i % len(colors)],
                width=2,
            )
        for turn in line["corners"]:
            x, y = turn["at"]
            u, v = (x - box[0]) * zoom, (y - box[1]) * zoom
            draw.ellipse((u - 6, v - 6, u + 6, v + 6), outline="#e94011", width=2)
        tags[name] = pts[len(pts) // 2]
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


def suggest(args):
    gray, alpha, digest = read_rough(args.rough, args.threshold)
    box = crop_box(gray.size, args.crop)
    coords, lines = candidates(
        alpha,
        box,
        args.step,
        args.curve_error,
        tone=255 - np.asarray(gray),
        threshold=args.threshold,
    )
    if not coords:
        raise ValueError("No ink found in this crop")
    zoom = args.zoom or (3 if args.crop else 1)
    view = enlarge(gray, box, zoom)
    out = args.out
    if args.rough.resolve() in {
        (out / name).resolve()
        for name in ("rough.png", "points.png", "lines.png", "anchors.png")
    }:
        raise ValueError("Use a new output folder to preserve the original rough")
    if args.base:
        art = Drawing.load(args.base)
        check_source(art, digest, gray.size)
        if args.base.resolve() == (out / "points.json").resolve():
            raise ValueError("Use a new output folder to preserve the ink history")
    out.mkdir(parents=True, exist_ok=True)
    view.save(out / "rough.png")
    labels(view.copy(), coords, box, zoom, "#be1340").save(out / "points.png")
    line_map(view.copy(), coords, lines, box, zoom).save(out / "lines.png")
    data = {
        "source": digest,
        "detector": 2,
        "size": gray.size,
        "box": box,
        "points": coords,
        "lines": lines,
        "continuations": continuations(
            {
                key: np.asarray([coords[str(i)] for i in row["points"]])
                for key, row in lines.items()
                if not row["partial"] and not row["corners"]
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
        f"{len(coords)} landmarks on {len(lines)} runs in {out}. Review rough.png, lines.png and points.png."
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
    cmd.add_argument("--step", type=float, default=5, help="target spacing on bends")
    cmd.add_argument(
        "--curve-error", type=float, default=0.55, help="chord error in rough pixels"
    )
    cmd.add_argument("--threshold", type=int, default=205)
    cmd.add_argument(
        "--base", type=Path, help="previous ink JSON to show shared endpoints"
    )
