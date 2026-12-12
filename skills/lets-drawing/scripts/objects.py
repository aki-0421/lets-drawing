"""Prepare scene guides after character completion and combine their drawing histories."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from drawing import Drawing
from PIL import Image, ImageOps
from points import crop_box
from render import Renderer

PLANES = {"background": "背景", "foreground": "前景"}


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finished(art):
    render = Renderer(art).advance()
    guides = {e["layer"] for e in art.events if e["op"] == "guide"}
    if any(render.layers[name].visible for name in guides):
        raise ValueError("Hide all rough guides before placing objects")
    if not render.preview().getbbox():
        raise ValueError("Expected a completed drawing with visible artwork")
    return render


def _rect(values):
    if (
        len(values) != 4
        or any(type(v) is not int for v in values)
        or min(values[2:]) <= 0
    ):
        raise ValueError("Use integer x, y and positive width, height")
    return values


def _source_rect(size, grid, item):
    if ("cell" in item) == ("crop" in item):
        raise ValueError("Choose one cell or crop per object")
    if "crop" in item:
        return crop_box(size, _rect(item["crop"]))
    if not grid:
        raise ValueError("Cell selection requires grid [columns, rows]")
    cols, rows = grid
    x, y = item["cell"]
    if any(type(n) is not int for n in (cols, rows, x, y)) or not (
        0 <= x < cols <= size[0] and 0 <= y < rows <= size[1]
    ):
        raise ValueError("Invalid sheet grid or zero-based cell")
    w, h = size
    return x * w // cols, y * h // rows, (x + 1) * w // cols, (y + 1) * h // rows


def _place(tile, item, canvas):
    # Trim transparent margins only. White fabric and highlights are real paint.
    content = tile.getchannel("A").getbbox()
    if not content:
        raise ValueError(f"Empty sheet selection: {item['name']}")
    tile = tile.crop(content)
    if item.get("flip"):
        tile = ImageOps.mirror(tile)
    if item.get("rotate"):
        tile = tile.rotate(
            item["rotate"], resample=Image.Resampling.BICUBIC, expand=True
        )
        tile = tile.crop(tile.getchannel("A").getbbox())
    x, y, w, h = _rect(item["box"])
    scale = min(w / tile.width, h / tile.height)
    width, height = (
        max(1, round(tile.width * scale)),
        max(1, round(tile.height * scale)),
    )
    left, top = x + (w - width) // 2, y + (h - height) // 2
    if left >= canvas[0] or top >= canvas[1] or left + width <= 0 or top + height <= 0:
        raise ValueError(f"Off-canvas placement: {item['name']}")
    sprite = tile.resize((width, height), Image.Resampling.LANCZOS)
    guide = Image.new("RGBA", canvas)
    guide.alpha_composite(sprite, (left, top))
    if not guide.getbbox():
        raise ValueError(f"No visible pixels: {item['name']}")
    return sprite, guide, [left, top, width, height]


def _name(item):
    value = item["name"]
    if not isinstance(value, str) or not value.strip() or "/" in value:
        raise ValueError("Each family and object needs a nonempty name without /")
    return value


def _prepare(plan, root, out, destination):
    character = (root / plan["character"]).resolve()
    image = _finished(Drawing.load(character)).preview()
    planes = {plane: Image.new("RGBA", image.size) for plane in PLANES}
    entries = []
    families = set()
    for family in plan["families"]:
        name = _name(family)
        if name in families or not family["objects"]:
            raise ValueError("Use one sheet per family with at least one object")
        families.add(name)
        with Image.open(root / family["sheet"]) as source:
            sheet = source.convert("RGBA")
        if sheet.getchannel("A").getextrema()[0] != 0:
            raise ValueError(f"Expected a transparent sheet for {name}")
        names = set()
        for item in family["objects"]:
            label = _name(item)
            if label in names or item["plane"] not in PLANES:
                raise ValueError(
                    "Use a unique object name and background or foreground"
                )
            names.add(label)
            rect = _source_rect(sheet.size, family.get("grid"), item)
            sprite, guide, placed = _place(sheet.crop(rect), item, image.size)
            folder = Path(f"{len(entries) + 1:03d}")
            (out / folder).mkdir()
            sprite.save(out / folder / "sprite.png")
            guide.save(out / folder / "guide.png")
            planes[item["plane"]].alpha_composite(guide)
            entries.append(
                {
                    "family": name,
                    "name": label,
                    "plane": item["plane"],
                    "source_ltrb": rect,
                    "placed_xywh": placed,
                    "guide": (folder / "guide.png").as_posix(),
                    "drawing": (folder / "art.json").as_posix(),
                    "guide_hash": _digest(out / folder / "guide.png"),
                }
            )
    if not entries:
        raise ValueError("Include at least one object family")
    preview = planes["background"]
    preview.alpha_composite(image)
    preview.alpha_composite(planes["foreground"])
    preview.save(out / "placement.png")
    layout = {
        "character": os.path.relpath(character, destination),
        "character_hash": _digest(character),
        "objects": entries,
    }
    (out / "layout.json").write_text(
        json.dumps(layout, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def sheet(args):
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError(
            "Choose a new sheet output directory to keep existing object work"
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        temp = Path(folder) / "result"
        temp.mkdir()
        _prepare(plan, args.plan.resolve().parent, temp, out)
        if out.exists():
            out.rmdir()
        temp.rename(out)
    print(out / "layout.json")


def register(sub):
    cmd = sub.add_parser(
        "sheet", help="crop object sheets and place guides on the completed canvas"
    )
    cmd.add_argument("plan", type=Path)
    cmd.add_argument("-o", "--out", type=Path, required=True)
