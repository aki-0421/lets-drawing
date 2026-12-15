"""Replay the record into cropped raster layers. Composite only damaged pixels."""

import base64
import math
from io import BytesIO

import blending
import numpy as np
import skia
from brush import brush, brush_blur, centerline, geometry, stroke_path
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


class RasterLayer:
    def __init__(self, event, bounds, scale):
        self.name = event["layer"]
        self.clip = event["clip"]
        self.mask_from = event.get("mask_from")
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
        return self._mask()

    def _mask(self):
        if self.mask_surface is None:
            self.mask_surface = skia.Surface(
                self.surface.width(), self.surface.height()
            )
            canvas = self.mask_surface.getCanvas()
            canvas.clear(skia.ColorWHITE)
            canvas.setMatrix(self.surface.getCanvas().getTotalMatrix())
        return self.mask_surface

    def copy_mask(self, source, occluders):
        """Snapshot the painted base in canvas coordinates, independent of zoom."""
        canvas = self._mask().getCanvas()
        canvas.save()
        canvas.resetMatrix()
        canvas.clear(0)
        for layer in (source, *occluders):
            mode = skia.BlendMode.kSrc if layer is source else skia.BlendMode.kDstOut
            canvas.drawImage(
                layer.image(),
                layer.left - self.left,
                layer.top - self.top,
                paint=skia.Paint(BlendMode=mode, Alpha=round(layer.opacity * 255)),
            )
        canvas.restore()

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
        blending.composite(canvas, image, left, top, box, self.mode, self.opacity)


class Renderer:
    def __init__(self, drawing, scale=1, hidden=(), *, solid_ink=False):
        self.drawing = drawing
        self.solid_ink = solid_ink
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
        self.pen_previews = {}
        self.bounds = {}
        self.cursor = 0
        for index, e in enumerate(drawing.events):
            if e["op"] not in ("paint", "guide", "soften"):
                continue
            if "width" in e:
                visible = centerline(e)
                path = stroke_path(e, visible)
                self.centers[index] = (
                    centerline(e["motion"]) if "motion" in e else visible
                )
            else:
                path = geometry(e)
            left, t, r, b = path.getBounds()
            if "motion" in e:
                left, t, r, b = union(
                    (left, t, r, b), tuple(self.centers[index].getBounds())
                )
            pad = (
                2
                + (e.get("width", e.get("guide_width", 0)) + 4 * brush_blur(e)) * scale
            )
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
            elif event.get("mask_from"):
                # The PSD mask should cover the whole part even for a small highlight.
                name = event["layer"]
                self.bounds[name] = union(
                    self.bounds.get(name), self.bounds.get(event["mask_from"])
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

    def _soften(self, layer, box, path, event):
        if not box or not event["opacity"]:
            return
        # Read beyond the stroke so the edge of the tile never becomes a seam.
        sigma = event["sigma"] * self.scale
        pad = math.ceil(4 * sigma)
        x, y, r, b = box
        x, y, r, b = intersect(layer.bounds, (x - pad, y - pad, r + pad, b + pad))
        rect = skia.IRect.MakeXYWH(x - layer.left, y - layer.top, r - x, b - y)
        original = layer.surface.makeImageSnapshot(rect)
        tile = skia.Surface(r - x, b - y)
        blur = skia.ImageFilters.Blur(sigma, sigma, skia.TileMode.kClamp)
        tile.getCanvas().drawImage(original, 0, 0, paint=skia.Paint(ImageFilter=blur))

        # Interpolate premultiplied pixels, including alpha. Source-over would
        # darken translucent paint and could never soften an opaque edge inward.
        matrix = skia.Matrix.Translate(x, y)
        matrix.postScale(1 / self.scale, 1 / self.scale)
        shader = skia.Shaders.Lerp(
            event["opacity"],
            original.makeShader(localMatrix=matrix),
            tile.makeImageSnapshot().makeShader(localMatrix=matrix),
        )
        paint = brush(dict(event, color="#fff", opacity=1, erase=False))
        paint.setShader(shader)
        paint.setBlendMode(skia.BlendMode.kSrc)
        layer.surface.getCanvas().drawPath(path, paint)

    def _draw_path(self, layer, canvas, index, path, event, *, before_lift=False):
        if event["op"] == "soften":
            self._soften(layer, self.paths[index][1], path, event)
            return
        preview = self.pen_previews.get(index)
        parts = preview.paths(self.cursor, before_lift=before_lift) if preview else None
        if parts is None:
            parts = [(path, brush(event, solid_ink=self.solid_ink))]
        if "priority" not in event or "pen_id" not in event:
            for piece, paint in parts:
                canvas.drawPath(piece, paint)
            return
        # Rasterize every reviewed stroke against transparent pixels first.
        # Otherwise Skia rounds coverage differently on already painted ink.
        _, box = self.paths[index]
        if not box or all(piece.isEmpty() for piece, _ in parts):
            return
        x, y, r, b = box
        tile = skia.Surface(r - x, b - y)
        local = tile.getCanvas()
        local.clear(0)
        local.translate(-x, -y)
        local.scale(self.scale, self.scale)
        for piece, paint in parts:
            local.drawPath(piece, paint)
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
            if layer.mask_from:
                layer.copy_mask(
                    self.layers[layer.mask_from],
                    [self.layers[key] for key in event.get("mask_exclude", [])],
                )
            self.layers[name] = layer
            if layer.clip is None:
                self._insert(layer, event["below"])
            else:
                layer.folder = self.layers[layer.clip].folder
                self.layers[layer.clip].children.append(layer)
            return
        layer = self.layers[name]
        damage = layer.bounds
        if op in ("paint", "guide", "soften"):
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
        if index not in self.centers or not 0 < progress <= 1:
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
                if cut["back"] == event.get("pen_id") and "tip" not in cut
            ),
            None,
        )
        if index in self.pen_previews:
            # The movie preview styles the complete sweep before the lift.
            path = self.centers[index]
        elif self_cut:
            from bezier import samples
            from overlap import _controls, _pieces

            curve = _controls(event)
            ts, _, lengths = samples(curve)
            end = np.interp(progress * lengths[-1], lengths, ts)
            visible = [(a, min(b, end)) for a, b in self_cut["visible"] if a < end]
            path = skia.Path()
            for piece in _pieces(curve, event["pressure"], visible):
                part = {**event, **piece}
                path.addPath(stroke_path(part, centerline(part)))
        else:
            path = stroke_path(event, self.centers[index], progress)
        self._draw_path(layer, canvas, index, path, event, before_lift=True)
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
