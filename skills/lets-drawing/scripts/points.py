"""Suggest isolated, numbered landmarks on an enlarged region of a line rough."""

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from drawing import Drawing
from PIL import Image, ImageDraw, ImageFont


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


def landmarks(alpha, box, step):
    """Thin only to find sample locations. Never assign strokes or connections."""
    if not np.isfinite(step) or step < 2:
        raise ValueError("Point spacing must be at least 2 px")
    x0, y0, x1, y1 = box
    # Include a margin so a line crossing the crop does not acquire a false tip.
    left, top = max(x0 - 16, 0), max(y0 - 16, 0)
    tile = alpha[top : y1 + 16, left : x1 + 16]
    skeleton = (
        cv2.ximgproc.thinning(
            (tile > 0).astype(np.uint8) * 255,
            thinningType=cv2.ximgproc.THINNING_GUOHALL,
        )
        // 255
    )
    degree = cv2.filter2D(skeleton, -1, np.ones((3, 3), np.uint8)) - skeleton
    candidates = []
    for y, x in np.argwhere(skeleton):
        px, py = int(x) + left, int(y) + top
        if x0 <= px < x1 and y0 <= py < y1:
            n = degree[y, x]
            candidates.append((0 if n == 1 else 1 if n > 2 else 2, py, px))

    # Prefer tips and junctions, then space independent proposals along ink.
    grid = {}
    coords = []
    for rank, y, x in sorted(candidates):
        col, row = int(x // step), int(y // step)
        if any(
            (x - a) ** 2 + (y - b) ** 2 < step**2
            for i in range(col - 1, col + 2)
            for j in range(row - 1, row + 2)
            for a, b in grid.get((i, j), ())
        ):
            continue
        grid.setdefault((col, row), []).append((x, y))
        # Subpixel center of the dark mark, without pulling endpoints inward.
        dx = dy = 0.0
        if rank == 2 and 0 < x < alpha.shape[1] - 1 and 0 < y < alpha.shape[0] - 1:
            neighborhood = alpha[y - 1 : y + 2, x - 1 : x + 2].astype(float)
            weight = neighborhood.sum()
            dx = (neighborhood[:, 2].sum() - neighborhood[:, 0].sum()) / weight
            dy = (neighborhood[2].sum() - neighborhood[0].sum()) / weight
        coords.append([round(x + 0.5 + dx, 3), round(y + 0.5 + dy, 3)])
    return {
        str(i): point
        for i, point in enumerate(sorted(coords, key=lambda a: (a[1], a[0])), 1)
    }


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
    coords = landmarks(alpha, box, args.step)
    if not coords:
        raise ValueError("No ink found in this crop")
    view = enlarge(gray, box, args.zoom)
    out = args.out
    if args.rough.resolve() in {
        (out / name).resolve() for name in ("rough.png", "points.png", "anchors.png")
    }:
        raise ValueError("Use a new output folder to preserve the original rough")
    if args.base:
        art = Drawing.load(args.base)
        check_source(art, digest, gray.size)
        if args.base.resolve() == (out / "points.json").resolve():
            raise ValueError("Use a new output folder to preserve the ink history")
    out.mkdir(parents=True, exist_ok=True)
    view.save(out / "rough.png")
    labels(view.copy(), coords, box, args.zoom, "#be1340").save(out / "points.png")
    data = {"source": digest, "size": gray.size, "box": box, "points": coords}
    (out / "points.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8"
    )
    if args.base:
        labels(view, art.anchors, box, args.zoom, "#00629c").save(out / "anchors.png")
    print(
        f"{len(coords)} candidates in {out}. Select ordered IDs after viewing rough.png and points.png."
    )


def check_source(art, digest, size):
    if (art.width, art.height) != size or (art.rough_id and art.rough_id != digest):
        raise ValueError("Rough and drawing must have the same source and dimensions")


def register(sub):
    cmd = sub.add_parser("suggest", help="number points on a local crop of the rough")
    cmd.add_argument("rough", type=Path)
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.add_argument(
        "--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"), required=True
    )
    cmd.add_argument("--zoom", type=int, default=3)
    cmd.add_argument("--step", type=float, default=12)
    cmd.add_argument("--threshold", type=int, default=205)
    cmd.add_argument(
        "--base", type=Path, help="previous ink JSON to show shared endpoints"
    )
