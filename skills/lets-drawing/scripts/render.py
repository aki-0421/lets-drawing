"""Replay the record into cropped raster layers. Composite only damaged pixels."""

import base64
import math
from io import BytesIO

import numpy as np
import skia
from brush import brush, centerline, geometry, stroke_path
from drawing import MODES
from PIL import Image

# A clipping stack is blended against the base's straight RGB. Apply its
# coverage just once after blending, even at partially transparent edges.
OPAQUE = skia.ColorFilters.Matrix(
    [
        1,
        0,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        1,
        0,
        0,
        0,
        0,
        0,
        0,
        1,
    ]
)


def rgba(image):
    return Image.fromarray(image.toarray(colorType=skia.ColorType.kRGBA_8888_ColorType))


def union(a, b):
    if a is None:
        return b
    if b is None:
        return a
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def intersect(a, b):
    left, t, r, btm = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (left, t, r, btm) if left < r and t < btm else None


# Skia Plus clamps premultiplied values after adding. Photoshop linear
# dodge and burn clamp the colors in the overlap before applying opacity.
_LINEAR = skia.RuntimeEffect.MakeForShader("""
uniform shader source;
uniform shader backdrop;
uniform float opacity;
uniform float burn;
half4 main(float2 p) {
    float4 s = source.eval(p) * opacity;
    float4 d = backdrop.eval(p);
    float overlap = s.a * d.a;
    float3 both = clamp(s.rgb * d.a + d.rgb * s.a - burn * overlap, 0.0, overlap);
    return half4(both + s.rgb * (1.0 - d.a) + d.rgb * (1.0 - s.a),
                 s.a + d.a - overlap);
}
""")


def _linear_blend(canvas, image, left, top, box, mode, opacity):
    builder = skia.RuntimeShaderBuilder(_LINEAR)
    matrix = canvas.getTotalMatrix()
    # Clip groups have a translated canvas whose device origin is the
    # upper-left of the currently damaged rectangle.
    builder.setChild(
        "source", image.makeShader(localMatrix=skia.Matrix.Translate(left, top))
    )
    device = matrix.mapRect(skia.Rect.MakeLTRB(*box)).roundOut()
    snapshot = canvas.getSurface().makeImageSnapshot(device)
    builder.setChild(
        "backdrop", snapshot.makeShader(localMatrix=skia.Matrix.Translate(*box[:2]))
    )
    builder.setUniform("opacity", float(opacity))
    builder.setUniform("burn", float(mode == "linear_burn"))
    paint = skia.Paint(Shader=builder.makeShader(), BlendMode=skia.BlendMode.kSrc)
    canvas.drawRect(skia.Rect.MakeLTRB(*box), paint)


class RasterLayer:
    def __init__(self, event, bounds, scale):
        self.name = event["layer"]
        self.clip = event["clip"]
        self.folder = tuple(event["folder"].split("/")) if event.get("folder") else ()
        self.mask_surface = None
        self.masked = None
        self.children = []
        self.bounds = bounds or (0, 0, 1, 1)
        self.left, self.top, right, bottom = self.bounds
        self.surface = skia.Surface(right - self.left, bottom - self.top)
        canvas = self.surface.getCanvas()
        canvas.clear(0)
        canvas.translate(-self.left, -self.top)
        canvas.scale(scale, scale)
        self.update(event)

    def update(self, event):
        for key in ("mode", "opacity", "visible"):
            if key in event:
                setattr(self, key, event[key])

    def paint_target(self, event):
        self.masked = None
        if not event.get("on_mask"):
            return self.surface
        if self.mask_surface is None:
            self.mask_surface = skia.Surface(
                self.surface.width(), self.surface.height()
            )
            canvas = self.mask_surface.getCanvas()
            canvas.clear(skia.ColorWHITE)
            canvas.setMatrix(self.surface.getCanvas().getTotalMatrix())
        return self.mask_surface

    def image(self):
        if self.mask_surface is None:
            return self.surface.makeImageSnapshot()
        if self.masked is None:
            result = skia.Surface(self.surface.width(), self.surface.height())
            canvas = result.getCanvas()
            canvas.drawImage(self.surface.makeImageSnapshot(), 0, 0)
            canvas.drawImage(
                self.mask_surface.makeImageSnapshot(),
                0,
                0,
                paint=skia.Paint(BlendMode=skia.BlendMode.kDstIn),
            )
            self.masked = result.makeImageSnapshot()
        return self.masked

    def composite(self, canvas, dirty, hidden):
        if not self.visible or self.opacity == 0 or self.name in hidden:
            return
        box = intersect(self.bounds, dirty)
        if box is None:
            return
        left, top = self.left, self.top
        image = self.image()
        if self.children:
            left, top, right, bottom = box
            stack = skia.Surface(right - left, bottom - top)
            work = stack.getCanvas()
            work.translate(-left, -top)
            work.drawImage(
                image, self.left, self.top, paint=skia.Paint(ColorFilter=OPAQUE)
            )
            for layer in self.children:
                layer.composite(work, box, hidden)
            work.drawImage(
                image,
                self.left,
                self.top,
                paint=skia.Paint(BlendMode=skia.BlendMode.kDstIn),
            )
            image = stack.makeImageSnapshot()
        if MODES[self.mode] is None:
            _linear_blend(canvas, image, left, top, box, self.mode, self.opacity)
            return
        paint = skia.Paint(
            Alpha=round(255 * self.opacity),
            BlendMode=getattr(skia.BlendMode, "k" + MODES[self.mode]),
        )
        canvas.drawImage(image, left, top, paint=paint)


class Renderer:
    def __init__(self, drawing, scale=1, hidden=()):
        self.drawing = drawing
        self.scale = scale
        self.width = max(1, round(drawing.width * scale))
        self.height = max(1, round(drawing.height * scale))
        self.full = (0, 0, self.width, self.height)
        self.hidden = set(hidden)
        self.dirty = self.full
        self.surface = skia.Surface(self.width, self.height)
        self.layers = {}
        self.bases = []
        self.paths = {}
        self.pen_indices = {}
        self.destination = {}
        self.painted = {}
        self.centers = {}
        self.bounds = {}
        self.cursor = 0
        for index, e in enumerate(drawing.events):
            if e["op"] not in ("paint", "guide"):
                continue
            if "width" in e:
                self.centers[index] = centerline(e)
                path = stroke_path(e, self.centers[index])
            else:
                path = geometry(e)
            left, t, r, b = path.getBounds()
            pad = 2 + (e.get("width", e.get("guide_width", 0)) + 4 * e["blur"]) * scale
            box = intersect(
                self.full,
                (
                    math.floor(left * scale - pad),
                    math.floor(t * scale - pad),
                    math.ceil(r * scale + pad),
                    math.ceil(b * scale + pad),
                ),
            )
            self.paths[index] = path, box
            name = e["layer"]
            self.bounds[name] = union(self.bounds.get(name), box)

        for event in drawing.events:
            if event["op"] == "merge":
                name = event["layer"]
                self.bounds[name] = union(
                    self.bounds.get(name), self.bounds.get(event["source"])
                )

    def stack(self):
        for base in self.bases:
            yield base
            yield from base.children

    def _insert(self, layer, below):
        if below is not None:
            pos = self.bases.index(self.layers[below])
        else:
            # Keep a folder together even if the artist returns to it later.
            pos = len(self.bases)
            for depth in range(len(layer.folder), 0, -1):
                matches = [
                    i
                    for i, item in enumerate(self.bases)
                    if item.folder[:depth] == layer.folder[:depth]
                ]
                if matches:
                    pos = matches[-1] + 1
                    break
        self.bases.insert(pos, layer)

    def _paint(self, layer, index, event):
        path, _ = self.paths[index]
        canvas = layer.paint_target(event).getCanvas()
        if "mask" in event:
            alpha = Image.open(BytesIO(base64.b64decode(event["mask"])))
            mask = skia.Image.fromarray(
                np.asarray(alpha), colorType=skia.ColorType.kAlpha_8_ColorType
            )
            canvas.drawImage(
                mask,
                *event["rect"][:2],
                skia.SamplingOptions(skia.FilterMode.kLinear),
                brush(event),
            )
        else:
            self._draw_path(layer, canvas, index, path, event)

    def _draw_path(self, layer, canvas, index, path, event):
        if "priority" not in event or "pen_id" not in event:
            canvas.drawPath(path, brush(event))
            return
        # Rasterize every reviewed stroke against transparent pixels first.
        # Otherwise Skia rounds coverage differently on already painted ink.
        _, box = self.paths[index]
        if not box or path.isEmpty():
            return
        x, y, r, b = box
        tile = skia.Surface(r - x, b - y)
        local = tile.getCanvas()
        local.clear(0)
        local.translate(-x, -y)
        local.scale(self.scale, self.scale)
        local.drawPath(path, brush(event))
        canvas.save()
        canvas.resetMatrix()
        canvas.drawImage(tile.makeImageSnapshot(), x - layer.left, y - layer.top)
        canvas.restore()

    def _trim(self, cuts):
        # Only the referenced back stroke changes. Rebuild its layer with
        # exact surviving cubic intervals, preserving unrelated crossing ink.
        touched = set()
        for cut in cuts:
            index = self.pen_indices[cut["back"]]
            original = self.drawing.events[index]
            path = skia.Path()
            for interval in cut["pieces"]:
                part = {**original, **interval}
                path.addPath(stroke_path(part, centerline(part)))
            _, box = self.paths[index]
            self.paths[index] = path, box
            self.dirty = union(self.dirty, box)
            touched.add(self.destination[index])
        for name in touched:
            layer = self.layers[name]
            layer.surface.getCanvas().clear(0)
            layer.masked = None
            for index in self.painted[name]:
                event = self.drawing.events[index]
                if not event.get("on_mask"):
                    self._paint(layer, index, event)

    def _apply(self, index, event):
        op = event["op"]
        if op == "stage":
            return
        name = event["layer"]
        if op == "layer":
            layer = RasterLayer(event, self.bounds.get(name), self.scale)
            self.layers[name] = layer
            if layer.clip is None:
                self._insert(layer, event["below"])
            else:
                layer.folder = self.layers[layer.clip].folder
                self.layers[layer.clip].children.append(layer)
            return
        layer = self.layers[name]
        damage = layer.bounds
        if op in ("paint", "guide"):
            _, damage = self.paths[index]
            self._paint(layer, index, event)
            self.painted.setdefault(name, []).append(index)
            self.destination[index] = name
            if "pen_id" in event:
                self.pen_indices[event["pen_id"]] = index
            if event.get("trims"):
                self._trim(event["trims"])
        elif op == "merge":
            self._trim(event.get("trims", []))
            source = self.layers.pop(event["source"])
            # Priority already resolved the geometry. Preserve the original
            # stacking of surviving pixels, including antialiasing at the join.
            above = self.bases.index(source) > self.bases.index(layer)
            mode = skia.BlendMode.kSrcOver if above else skia.BlendMode.kDstOver
            canvas = layer.surface.getCanvas()
            canvas.save()
            canvas.resetMatrix()
            canvas.drawImage(
                source.image(),
                source.left - layer.left,
                source.top - layer.top,
                paint=skia.Paint(BlendMode=mode),
            )
            canvas.restore()
            layer.masked = None
            self.bases.remove(source)
            incoming = self.painted.pop(source.name, [])
            base = self.painted.get(name, [])
            for i in incoming:
                self.destination[i] = name
            self.painted[name] = base + incoming if above else incoming + base
        elif op == "move":
            self.bases.remove(layer)
            self._insert(layer, event["below"])
        elif op == "set":
            layer.update(event)
        else:
            raise ValueError(f"Unknown action: {op}")
        self.dirty = union(self.dirty, damage)

    def advance(self, end=None):
        if end is None:
            end = len(self.drawing.events)
        if not self.cursor <= end <= len(self.drawing.events):
            raise ValueError("History can only advance to an existing event")
        while self.cursor < end:
            self._apply(self.cursor, self.drawing.events[self.cursor])
            self.cursor += 1
        return self

    def in_progress(self, progress):
        """Show a prefix of the current stroke without changing the history."""
        index = self.cursor
        if index not in self.centers or not 0 < progress < 1:
            raise ValueError("Expected a partial pen stroke")
        event = self.drawing.events[index]
        layer = self.layers[event["layer"]]
        _, box = self.paths[index]
        if not box:
            return self.snapshot()
        left, top, right, bottom = box
        x, y = left - layer.left, top - layer.top
        # Undo just this rectangle after compositing the temporary prefix.
        # Overpainting previous prefixes changes translucent ink and erasers.
        bounds = skia.IRect.MakeXYWH(x, y, right - left, bottom - top)
        target = layer.paint_target(event)
        original = target.makeImageSnapshot(bounds)
        canvas = target.getCanvas()
        self_cut = next(
            (
                cut
                for cut in reversed(event.get("trims", []))
                if cut["back"] == event.get("pen_id")
            ),
            None,
        )
        if self_cut:
            from bezier import evaluate
            from overlap import _controls, _pieces

            curve = _controls(event)
            ts = np.linspace(0, 1, 257)
            lengths = np.r_[
                0,
                np.cumsum(np.linalg.norm(np.diff(evaluate(curve, ts), axis=0), axis=1)),
            ]
            end = np.interp(progress * lengths[-1], lengths, ts)
            visible = [(a, min(b, end)) for a, b in self_cut["visible"] if a < end]
            path = skia.Path()
            for piece in _pieces(curve, event["pressure"], visible):
                part = {**event, **piece}
                path.addPath(stroke_path(part, centerline(part)))
        else:
            path = stroke_path(event, self.centers[index], progress)
        self._draw_path(layer, canvas, index, path, event)
        self.dirty = union(self.dirty, box)
        frame = self.snapshot()
        canvas.save()
        canvas.resetMatrix()
        canvas.drawImage(
            original, x, y, paint=skia.Paint(BlendMode=skia.BlendMode.kSrc)
        )
        canvas.restore()
        layer.masked = None
        self.dirty = box
        return frame

    def snapshot(self):
        if self.dirty:
            canvas = self.surface.getCanvas()
            canvas.save()
            canvas.clipRect(skia.Rect.MakeLTRB(*self.dirty))
            canvas.clear(0)
            for layer in self.bases:
                layer.composite(canvas, self.dirty, self.hidden)
            canvas.restore()
            self.dirty = None
        return self.surface.makeImageSnapshot()

    def preview(self):
        return rgba(self.snapshot())
