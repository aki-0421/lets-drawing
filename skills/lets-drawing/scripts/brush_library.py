"""List brush choices and compare them on the same narrow and broad curves."""

import json
from math import ceil
from pathlib import Path

from brush_presets import DEFAULT_INK, PRESETS
from drawing import Drawing
from PIL import Image, ImageDraw, ImageFont
from render import Renderer


def _label_font():
    for file in (
        "/System/Library/Fonts/ヒラギノ角ゴシック W5.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "YuGothM.ttc",
    ):
        try:
            return ImageFont.truetype(file, 17)
        except OSError:
            pass
    return None


def sheet(names):
    columns = min(4, len(names))
    cell_w, cell_h = 365, 148
    margin = 32
    size = (2 * margin + columns * cell_w, 106 + ceil(len(names) / columns) * cell_h)
    page = Image.new("RGB", size, "#fcfbf8")
    labels = ImageDraw.Draw(page)
    title = ImageFont.load_default(size=27)
    small = ImageFont.load_default(size=15)
    label = _label_font()
    ink = "#20293a"
    labels.text((margin, 22), "Brush samples", ink, font=title)
    labels.text(
        (margin, 58),
        "4 px   /   22 px      ·      default pressure",
        "#536275",
        font=small,
    )
    for i, name in enumerate(names):
        tip = PRESETS[name]
        x = margin + (i % columns) * cell_w
        y = 87 + (i // columns) * cell_h
        primary = name == DEFAULT_INK
        labels.line(
            (x, y, x + cell_w - 18, y),
            "#b64536" if primary else "#d1d6d9",
            width=3 if primary else 1,
        )
        labels.text((x, y + 13), name, "#b64536" if primary else "#265e61", font=small)
        if label:
            labels.text(
                (x + cell_w - 22, y + 9),
                tip.label + ("（線画の既定）" if primary else ""),
                ink,
                font=label,
                anchor="ra",
            )
        # Isolate each swatch so a soft brush cannot touch its neighbors.
        art = Drawing(cell_w - 15, 115)
        sample = art.layer(name)
        sample.stroke("M9 68 C52 -7 81 118 144 44", ink, 4, brush=name)
        sample.stroke("M171 68 C214 -7 243 118 306 44", ink, 22, brush=name)
        result = Renderer(art).advance().preview()
        page.paste(result, (x, y + 31), result)
    return page


def show(args):
    names = args.only or list(PRESETS)
    if args.out:
        if args.out.suffix.lower() != ".png":
            raise ValueError("Brush samples require a .png output")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sheet(names).save(args.out)
    rows = [
        {
            "brush": key,
            "default_ink": key == DEFAULT_INK,
            "family": PRESETS[key].family,
            "label": PRESETS[key].label,
            "use": PRESETS[key].use,
        }
        for key in names
    ]
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
    else:
        for row in rows:
            suffix = "（線画の既定）" if row["default_ink"] else ""
            print("{brush:20} {label}　{use}".format(**row) + suffix)


def register(sub):
    cmd = sub.add_parser(
        "brushes", help="list brush names and optionally draw a sample sheet"
    )
    cmd.add_argument("--only", nargs="+", metavar="NAME", choices=PRESETS)
    cmd.add_argument("--json", action="store_true", help="print the catalog as JSON")
    cmd.add_argument(
        "-o", "--out", type=Path, help="optional PNG of thin and broad samples"
    )
