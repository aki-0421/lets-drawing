"""Place frames, speech balloons and lettering on a lets-drawing page."""

import math
import unicodedata

import skia
from brush import geometry
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.teePen import TeePen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont


def _inside(box, outer, inset=0):
    x, y, w, h = box
    a, b, width, height = outer
    return (
        w > 0
        and h > 0
        and a + inset <= x
        and b + inset <= y
        and x + w <= a + width - inset
        and y + h <= b + height - inset
    )


def _overlap(box, other):
    x, y, w, h = box
    a, b, width, height = other
    return x < a + width and a < x + w and y < b + height and b < y + h


def _rect(box, inset=0):
    x, y, w, h = box
    return f"M{x + inset} {y + inset}H{x + w - inset}V{y + h - inset}H{x + inset}Z"


def _oval(box, tail):
    x, y, w, h = box
    rx, ry = w / 2, h / 2
    cx, cy = x + rx, y + ry
    if tail is None:
        return f"M{x} {cy}A{rx} {ry} 0 1 1 {x + w} {cy}A{rx} {ry} 0 1 1 {x} {cy}Z"
    tx, ty = tail
    dx, dy = (tx - cx) / rx, (ty - cy) / ry
    if math.hypot(dx, dy) <= 1:
        raise ValueError("Place the tail tip outside the balloon")
    # Join the long arc to the tip, leaving no line across the tail's root.
    angle = math.atan2(dy, dx)

    def point(t):
        return f"{cx + rx * math.cos(t)} {cy + ry * math.sin(t)}"

    return f"M{point(angle + 0.12)}A{rx} {ry} 0 1 1 {point(angle - 0.12)}L{tx} {ty}Z"


def _vertical_forms(font):
    """Resolve single-glyph vertical alternates in Japanese OpenType fonts."""
    forms = {}
    if "GSUB" in font:
        table = font["GSUB"].table
        for record in table.FeatureList.FeatureRecord:
            if record.FeatureTag not in ("vert", "vrt2"):
                continue
            for i in record.Feature.LookupListIndex:
                for sub in table.LookupList.Lookup[i].SubTable:
                    sub = getattr(sub, "ExtSubTable", sub)
                    forms.update(getattr(sub, "mapping", {}))
    return forms


class MangaPage:
    """Use page coordinates for all boxes. Panel keys follow reading order."""

    def __init__(self, art, panels, *, font=None, font_index=0, weight=4):
        if not panels or not math.isfinite(weight) or weight <= 0:
            raise ValueError("Use at least one panel and a positive frame weight")
        self.art = art
        self.weight = weight
        self.panels = {}
        self.balloons = {}
        self.canvas = (0, 0, art.width, art.height)
        for key, box in panels.items():
            if not isinstance(key, str) or not key.strip() or "/" in key:
                raise ValueError("Use nonempty panel IDs without slashes")
            if not _inside(box, self.canvas) or min(box[2:]) <= 2 * weight:
                raise ValueError(f"{key}: check frame size and page bounds")
            if any(_overlap(box, other) for other in self.panels.values()):
                raise ValueError(f"{key}: overlapping frames")
            self.panels[key] = tuple(box)
            self.balloons[key] = []
        self.font = TTFont(font, fontNumber=font_index) if font is not None else None
        if self.font is not None:
            self.glyphs = self.font.getGlyphSet()
            self.cmap = self.font.getBestCmap()
            if not self.cmap:
                raise ValueError("Use a font with a Unicode character map")
            self.vertical_forms = _vertical_forms(self.font)

    def frames(self, *, ink="#141414", paper="#ffffff"):
        """Cover the gutters on their own layer. Keep the underlying artwork."""
        gutter = self.art.layer("コマ間の白", folder="コマ枠")
        openings = "".join(_rect(b) for b in self.panels.values())
        gutter.fill(_rect(self.canvas) + openings, paper)
        for key, box in self.panels.items():
            frame = self.art.layer(key + "・枠", folder="コマ枠")
            frame.stroke(_rect(box, self.weight / 2), ink, self.weight, brush="round")

    def _lettering(self, text, size, box, vertical, oval):
        if self.font is None:
            raise ValueError("Pass a local font path to MangaPage for lettering")
        if not math.isfinite(size) or size <= 0:
            raise ValueError("Choose a positive type size")
        lines = unicodedata.normalize("NFC", text).split("\n")
        if not all(line.strip() for line in lines):
            raise ValueError("Use explicit line breaks without empty lines")
        x, y, w, h = box
        cx, cy = x + w / 2, y + h / 2
        scale = size / self.font["head"].unitsPerEm
        metrics = self.font["hhea"]
        baseline = (metrics.ascent + metrics.descent) * scale / 2
        pad = size * 0.25 + self.weight / 2
        # Center the block, keeping the first character of every column level.
        first_row = cy - max(map(len, lines)) * size / 2
        commands = []
        for i, line in enumerate(lines):
            names = []
            for char in line:
                name = self.cmap.get(ord(char))
                if not name or name == ".notdef":
                    raise ValueError(f"Missing glyph {char!r} in selected font")
                names.append(self.vertical_forms.get(name, name) if vertical else name)
            offset = (i - (len(lines) - 1) / 2) * size * 1.25
            advances = [self.font["hmtx"][n][0] * scale for n in names]
            cursor = cx - sum(advances) / 2
            for j, (name, advance) in enumerate(zip(names, advances, strict=True)):
                if vertical:
                    left = cx - offset - advance / 2
                    top = first_row + j * size
                    origin = (
                        self.font["VORG"][name] * scale
                        if "VORG" in self.font
                        else size / 2 + baseline
                    )
                    base = top + origin
                else:
                    left, base = cursor, cy + offset + baseline
                    cursor += advance
                path = SVGPathPen(self.glyphs, precision=3)
                bounds = BoundsPen(self.glyphs)
                pen = TeePen(path, bounds)
                self.glyphs[name].draw(
                    TransformPen(pen, (scale, 0, 0, -scale, left, base))
                )
                if bounds.bounds is None:
                    continue
                x1, y1, x2, y2 = bounds.bounds
                u = (max(cx - x1, x2 - cx) + pad) / (w / 2)
                v = (max(cy - y1, y2 - cy) + pad) / (h / 2)
                if (math.hypot(u, v) if oval else max(u, v)) > 1:
                    raise ValueError(
                        f"Text overflows balloon. Rebreak or enlarge: {text!r}"
                    )
                commands.append(path.getCommands())
        if not commands:
            raise ValueError("No visible glyphs")
        return " ".join(commands)

    def say(
        self,
        panel,
        box,
        text,
        *,
        size,
        tail=None,
        vertical=True,
        caption=False,
        ink="#141414",
        paper="#ffffff",
    ):
        """Add an oval balloon or rectangular caption, and separate text outlines."""
        if panel not in self.panels:
            raise ValueError(f"Unknown panel {panel}")
        area = self.panels[panel]
        if not _inside(box, area, self.weight * 1.5):
            raise ValueError(f"{panel}: balloon outside frame")
        earlier = self.balloons[panel]
        if tail is not None:
            if caption:
                raise ValueError("Captions cannot have tails")
            if not _inside((*tail, 1, 1), area, self.weight * 1.5):
                raise ValueError(f"{panel}: tail outside frame")
        shape = _rect(box) if caption else _oval(box, tail)
        # Test the actual silhouettes, including tails and empty oval corners.
        outline = geometry({"path": shape})
        for number, other in enumerate(earlier, 1):
            if not skia.Op(outline, other, skia.PathOp.kIntersect_PathOp).isEmpty():
                raise ValueError(f"{panel}: overlapping balloon or tail with #{number}")
        letters = self._lettering(text, size, box, vertical, not caption)
        key = f"{panel}・{len(earlier) + 1:02}"
        bubble = self.art.layer(key + "・枠", folder="フキダシ/" + panel)
        bubble.fill(shape, paper)
        bubble.stroke(shape, ink, self.weight * 0.65, brush="round")
        self.art.layer(key + "・文字", folder="写植/" + panel).fill(letters, ink)
        earlier.append(outline)
