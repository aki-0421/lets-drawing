"""Convert drawing actions to Skia paths and paints in document coordinates."""

import math

import skia
from fontTools.svgLib.path import parse_path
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


def _ribbon(path, width, pressure, progress=1):
    # Interpolate pressure over arc length rather than over control points.
    measure = skia.PathMeasure(path, False, 4)
    outline = skia.Path()
    while True:
        length = measure.getLength()
        if length <= 0:
            raise ValueError("A pressure stroke needs a non-empty path")
        steps = max(2, math.ceil(length / 1.5))
        right = []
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
                outline.moveTo(x - dy * radius, y + dx * radius)
            else:
                outline.lineTo(x - dy * radius, y + dx * radius)
            right.append((x + dy * radius, y - dx * radius))
        for point in reversed(right):
            outline.lineTo(*point)
        outline.close()
        # Match the ribbon winding so the overlaps fill instead of punching holes.
        outline.addCircle(*start, skia.PathDirection.kCCW)
        outline.addCircle(x, y, radius, skia.PathDirection.kCCW)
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
    if event.get("pressure"):
        return _ribbon(path, event["width"], event["pressure"], progress)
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
    paint = skia.Paint(AntiAlias=True)
    width = event.get("width", event.get("guide_width"))
    if width is not None and not event.get("pressure"):
        paint.setStyle(skia.Paint.kStroke_Style)
        paint.setStrokeWidth(width)
        paint.setStrokeCap(skia.Paint.kRound_Cap)
        paint.setStrokeJoin(skia.Paint.kRound_Join)
    color = event["color"]
    if isinstance(color, str):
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
        paint.setShader(shader)
    paint.setAlpha(round(paint.getAlpha() * event["opacity"]))
    if event["erase"]:
        paint.setBlendMode(skia.BlendMode.kDstOut)
    if event["blur"]:
        paint.setMaskFilter(
            skia.MaskFilter.MakeBlur(skia.BlurStyle.kNormal_BlurStyle, event["blur"])
        )
    return paint
