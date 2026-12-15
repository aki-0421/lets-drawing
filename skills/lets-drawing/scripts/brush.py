"""Convert drawing actions to Skia paths and paints in document coordinates."""

import math

import skia
from brush_presets import preset
from fontTools.svgLib.path import parse_path
from pigment import textured
from PIL import ImageColor


class _Pen:
    def __init__(self):
        self.path = skia.Path()

    def moveTo(self, point):
        self.path.moveTo(*point)

    def lineTo(self, point):
        self.path.lineTo(*point)

    def curveTo(self, a, b, end):
        self.path.cubicTo(*a, *b, *end)

    def qCurveTo(self, a, end):
        self.path.quadTo(*a, *end)

    def closePath(self):
        self.path.close()

    def endPath(self):
        pass


def _cap(outline, point, tip, angle):
    if tip.cap not in ("round", "pixel"):
        return
    if tip.ratio == 1:
        outline.addCircle(*point, skia.PathDirection.kCCW)
        return
    x, y, radius = point
    ry = radius * tip.ratio
    nib = skia.Path()
    nib.addOval(
        skia.Rect.MakeLTRB(x - radius, y - ry, x + radius, y + ry),
        skia.PathDirection.kCCW,
    )
    nib.transform(skia.Matrix.RotateDeg(angle, skia.Point(x, y)))
    outline.addPath(nib)


def _ribbon(path, width, pressure, progress, tip, angle):
    # Interpolate pressure over arc length rather than over control points.
    measure = skia.PathMeasure(path, False, 4)
    outline = skia.Path()
    cos, sin = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    while True:
        length = measure.getLength()
        if length <= 0:
            raise ValueError("A pressure stroke needs a non-empty path")
        steps = max(2, math.ceil(length / 1.5))
        sections = []
        for i in range(steps + 1):
            t = i / steps
            u = t * progress * (len(pressure) - 1)
            j = min(int(u), len(pressure) - 2)
            radius = (
                width * (pressure[j] + (pressure[j + 1] - pressure[j]) * (u - j)) / 2
            )
            (x, y), (dx, dy) = measure.getPosTan(t * length)
            if i == 0:
                start = (x, y, radius)
            nx, ny = -dy, dx
            if tip.ratio != 1:
                # Support point of a fixed elliptical nib along the path normal.
                u, v = cos * nx + sin * ny, tip.ratio * (cos * ny - sin * nx)
                length_n = math.hypot(u, v) or 1
                nx = (cos * u - sin * tip.ratio * v) / length_n
                ny = (sin * u + cos * tip.ratio * v) / length_n
            sections.append((x, y, nx * radius, ny * radius))
        for lo, hi in tip.tracks or ((-1, 1),):
            x0, y0, a, b = sections[0]
            outline.moveTo(x0 + hi * a, y0 + hi * b)
            for px, py, a, b in sections[1:]:
                outline.lineTo(px + hi * a, py + hi * b)
            for px, py, a, b in reversed(sections):
                outline.lineTo(px + lo * a, py + lo * b)
            outline.close()
        # Round caps would bridge the gaps in a split tip.
        if not tip.tracks:
            _cap(outline, start, tip, angle)
            _cap(outline, (x, y, radius), tip, angle)
        if not measure.nextContour():
            break
    return outline


def centerline(event):
    pen = _Pen()
    parse_path(event["path"], pen)
    path = pen.path
    if path.isEmpty() or not path.isFinite():
        raise ValueError("Empty or non-finite path")
    return path


def stroke_path(event, path, progress=1):
    if progress < 1:
        measure = skia.PathMeasure(path, False, 4)
        partial = skia.Path()
        measure.getSegment(0, measure.getLength() * progress, partial, True)
        path = partial
    tip = preset(event.get("brush", "round"))
    if event.get("pressure") or tip.ratio != 1 or tip.tracks:
        return _ribbon(
            path,
            event["width"],
            event.get("pressure") or (1, 1),
            progress,
            tip,
            event.get("angle", tip.angle),
        )
    return path


def geometry(event):
    path = skia.Path()
    if "ellipse" in event:
        x, y, rx, ry = event["ellipse"]
        path.addOval(skia.Rect.MakeXYWH(x - rx, y - ry, 2 * rx, 2 * ry))
    elif "rect" in event:
        path.addRect(skia.Rect.MakeXYWH(*event["rect"]))
    else:
        path = centerline(event)
        path.setFillType(skia.PathFillType.kEvenOdd)
    return path


def _color(value):
    r, g, b, a = ImageColor.getcolor(value, "RGBA")
    return skia.ColorSetARGB(a, r, g, b)


def brush(event):
    tip = preset(event.get("brush", "round"))
    paint = skia.Paint(AntiAlias=tip.cap != "pixel")
    width = event.get("width", event.get("guide_width"))
    if (
        width is not None
        and not event.get("pressure")
        and tip.ratio == 1
        and not tip.tracks
    ):
        paint.setStyle(skia.Paint.kStroke_Style)
        paint.setStrokeWidth(width)
        paint.setStrokeCap(
            skia.Paint.kButt_Cap if tip.cap == "butt" else skia.Paint.kRound_Cap
        )
        paint.setStrokeJoin(skia.Paint.kRound_Join)
    color = event["color"]
    if isinstance(color, str):
        if tip.grain or tip.pattern:
            paint.setShader(textured(skia.Shaders.Color(_color(color)), tip, event))
        else:
            paint.setColor(_color(color))
    else:
        colors = [_color(c) for c in color["colors"]]
        if color["type"] == "linear":
            shader = skia.GradientShader.MakeLinear(
                [skia.Point(*color["start"]), skia.Point(*color["end"])], colors
            )
        elif color["type"] == "radial":
            shader = skia.GradientShader.MakeRadial(
                skia.Point(*color["center"]), color["radius"], colors
            )
        else:
            raise ValueError(f"Unknown gradient {color['type']}")
        if shader is None:
            raise ValueError(f"Invalid gradient {color}")
        paint.setShader(
            textured(shader, tip, event) if tip.grain or tip.pattern else shader
        )
    paint.setAlpha(round(paint.getAlpha() * event["opacity"] * tip.flow))
    if event["erase"]:
        paint.setBlendMode(skia.BlendMode.kDstOut)
    sigma = brush_blur(event)
    if sigma:
        paint.setMaskFilter(
            skia.MaskFilter.MakeBlur(skia.BlurStyle.kNormal_BlurStyle, sigma)
        )
    return paint


def brush_blur(event):
    tip = preset(event.get("brush", "round"))
    return math.hypot(event["blur"], tip.softness * event.get("width", 0))
