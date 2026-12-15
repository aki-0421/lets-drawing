"""Review the shape of painted light and shadow without the palette or ink."""

import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from points import crop_box
from render import Renderer, rgba


def _bases(renderer, requested, default):
    prefix = tuple((requested or default).split("/"))
    layers = [b for b in renderer.bases if b.folder[: len(prefix)] == prefix]
    if requested and not layers:
        raise ValueError(f"Unknown folder: {requested}")
    return [b for b in layers if b.visible and b.opacity > 0]


def _coverage(layers, box):
    # A clipping stack changes color but retains the base's masked alpha.
    x, y, right, bottom = box
    result = Image.new("L", (right - x, bottom - y))
    for layer in layers:
        alpha = rgba(layer.image()).getchannel("A")
        if layer.opacity != 1:
            alpha = alpha.point([round(a * layer.opacity) for a in range(256)])
        result.paste(255, (layer.left - x, layer.top - y), alpha)
    return result


def _marks(art):
    # Report the operations, not a score. Flat cel shading can be intentional.
    counts = defaultdict(Counter)
    for e in art.events:
        if e["op"] not in ("paint", "soften") or not e["opacity"]:
            continue
        row = counts[e["layer"]]
        if e["op"] == "soften":
            row["soften"] += 1
            continue
        if e.get("on_mask"):
            row["mask_cut" if e["erase"] else "mask_restore"] += 1
        elif e["erase"]:
            row["erase"] += 1
        else:
            row["stroke" if "width" in e else "fill"] += 1
            if isinstance(e["color"], dict):
                row["gradient"] += 1
        if e["blur"]:
            row["blur"] += 1
    return counts


def _summary(layers, counts):
    return [
        {
            "folder": "/".join(layer.folder),
            "layer": layer.name,
            "mask_from": layer.mask_from,
            "marks": counts[layer.name],
        }
        for layer in layers
    ]


def _on_white(image, box):
    panel = image.crop(box)
    result = Image.new("RGB", panel.size, "white")
    result.paste(panel, mask=panel.getchannel("A"))
    return result


def check(art, args):
    if args.max_edge < 1:
        raise ValueError("Use a positive panel size")
    box = crop_box((art.width, art.height), args.crop)
    sheet = args.out / "review.png"
    report = args.out / "report.json"
    if args.source.resolve() in (sheet.resolve(), report.resolve()):
        raise ValueError("Choose a separate output folder for the paint check")

    renderer = Renderer(art).advance()
    shadows = _bases(renderer, args.shadow_folder, "影")
    lights = _bases(renderer, args.light_folder, "光")
    ink = _bases(renderer, args.ink_folder, "線画")
    if not shadows and not lights:
        raise ValueError(
            "No visible shadows or lights. Specify --shadow-folder or --light-folder"
        )

    current = _on_white(renderer.preview(), box)
    renderer.hidden.update(layer.name for layer in ink)
    renderer.dirty = renderer.full
    panels = [
        ("Shadows", ImageOps.invert(_coverage(shadows, box))),
        ("Lights", _coverage(lights, box)),
        ("Without ink", _on_white(renderer.preview(), box)),
        ("Current", current),
    ]
    for _, panel in panels:
        panel.thumbnail((args.max_edge, args.max_edge), Image.Resampling.LANCZOS)
    w, h = current.size
    page = Image.new("RGB", (2 * w, 2 * (h + 24)), "#e2e6ec")
    draw = ImageDraw.Draw(page)
    for i, (title, panel) in enumerate(panels):
        x, y = (i % 2) * w, (i // 2) * (h + 24)
        if w >= 88:
            draw.text((x + 6, y + 6), title, "#283442")
        page.paste(panel, (x, y + 24))

    counts = _marks(art)
    data = {
        "hidden_ink": [layer.name for layer in ink],
        "shadows": _summary(shadows, counts),
        "lights": _summary(lights, counts),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    page.save(sheet)
    report.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(sheet, report, sep="\n")


def register(sub):
    cmd = sub.add_parser("paint-check", help="isolate shadow, light and ink for review")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("-o", "--out", type=Path, required=True)
    cmd.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
    cmd.add_argument("--max-edge", type=int, default=800, help="maximum panel edge")
    cmd.add_argument("--shadow-folder", help="shadow folder path (default: 影)")
    cmd.add_argument("--light-folder", help="light folder path (default: 光)")
    cmd.add_argument("--ink-folder", help="ink folder to hide (default: 線画)")
