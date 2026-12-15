"""Bucket fills from the drawing's own ink. Never copy a color-guide raster."""

import base64

import cv2
import numpy as np
from brush_presets import paper_ink
from merge import layer_names
from PIL import Image, ImageDraw
from render import Renderer, rgba


def _channels(drawing, names, *, solid_ink=False):
    render = Renderer(drawing, solid_ink=solid_ink).advance()
    for name in names:
        layer = render.layers[name]
        x, y, r, b = layer.bounds
        ink = np.asarray(rgba(layer.image()).getchannel("A"))
        yield layer, np.s_[y:b, x:r], ink


class Regions:
    def __init__(self, drawing, lines, *, close=1, threshold=75):
        # Combine the requested ink silhouettes, including hidden gap guides.
        self.drawing = drawing
        names = set()
        for line in lines:
            if line.drawing is not drawing:
                raise ValueError("Expected an ink layer of this drawing")
            names.add(line.name)
        merged = layer_names(drawing.events)
        textured = any(
            paper_ink(e) and merged.get(e["layer"], e["layer"]) in names
            for e in drawing.events
        )
        barrier = np.zeros((drawing.height, drawing.width), np.uint8)
        self.visible_ink = set()
        visible = np.zeros_like(barrier)
        for layer, box, ink in _channels(drawing, names):
            if not textured:
                np.maximum(barrier[box], ink, out=barrier[box])
            if layer.visible and layer.opacity > 0:
                self.visible_ink.add(layer.name)
                np.maximum(visible[box], ink, out=visible[box])
        self.ink_alpha = Image.fromarray(visible)
        if textured:
            # Keep the textured inspection image, but use the same trimmed nib
            # without paper skips to label buckets. Never join open endpoints.
            for _, box, ink in _channels(drawing, names, solid_ink=True):
                np.maximum(barrier[box], ink, out=barrier[box])
        barrier = (barrier >= threshold).astype(np.uint8)
        if close:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * close + 1, 2 * close + 1)
            )
            barrier = cv2.morphologyEx(barrier, cv2.MORPH_CLOSE, kernel)
        count, self.labels, self.stats, _ = cv2.connectedComponentsWithStats(
            1 - barrier, connectivity=4
        )
        self.ids = sorted(range(1, count), key=self.area, reverse=True)
        if not self.ids:
            raise ValueError("There are no open regions")
        # Extend each fill underneath its half of the ink. A fixed dilation
        # would escape through thin pen lines or leave gaps under thick ones.
        _, indices = cv2.distanceTransformWithLabels(
            barrier, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        ink = barrier.astype(bool)
        self.expanded = self.labels.copy()
        self.expanded[ink] = self.labels[~ink][indices[ink] - 1]
        self.boxes = {}
        ys, xs = np.nonzero(ink)
        for y, x, i in zip(ys.tolist(), xs.tolist(), self.expanded[ink].tolist()):
            if i not in self.boxes:
                self.boxes[i] = self.box(i)
            lft, t, r, b = self.boxes[i]
            self.boxes[i] = min(x, lft), min(y, t), max(r, x + 1), max(b, y + 1)
        self.painted = set()

    def area(self, i):
        return int(self.stats[i, cv2.CC_STAT_AREA])

    def box(self, i):
        x, y, w, h, _ = self.stats[i].tolist()
        return x, y, x + w, y + h

    def at(self, x, y):
        if not (0 <= x < self.drawing.width and 0 <= y < self.drawing.height):
            raise ValueError("Seed is outside the drawing")
        return int(self.labels[int(y), int(x)])

    def parts(self, seeds):
        """Resolve interior points on each run, detecting crossed boundaries."""
        parts = {}
        owners = {}
        for name, points in seeds.items():
            parts[name] = []
            for x, y in points:
                region = self.at(x, y)
                if not region:
                    raise ValueError(f"{name} ({x}, {y}) is on ink")
                if region in owners:
                    other, point = owners[region]
                    if name != other:
                        raise ValueError(
                            f"Region {region} connects {other} {point} to {name} ({x}, {y})"
                        )
                else:
                    owners[region] = name, (x, y)
                    parts[name].append(region)
        return parts

    def fill(self, layer, i, color):
        if layer.drawing is not self.drawing or not 0 < i < len(self.stats):
            raise ValueError(f"Invalid bucket layer or region {i} (0 means ink)")
        x, y, r, b = self.boxes.get(i, self.box(i))
        alpha = (self.expanded[y:b, x:r] == i).astype(np.uint8) * 255
        ok, png = cv2.imencode(".png", alpha)
        if not ok:
            raise ValueError("Could not encode bucket mask")
        layer._paint(
            {
                "rect": [x, y, r - x, b - y],
                "mask": base64.b64encode(png).decode("ascii"),
            },
            color,
        )
        self.painted.add(i)

    def sample(self, guide, *, warnings=None, tolerance=45, min_area=100):
        """Return one median color per region, never a source image."""
        image = np.asarray(
            Image.open(guide)
            .convert("RGB")
            .resize((self.drawing.width, self.drawing.height))
        )
        result = {}
        for i in self.ids:
            x, y, r, b = self.box(i)
            pixels = image[y:b, x:r][self.labels[y:b, x:r] == i]
            rgb = np.median(pixels, axis=0).astype(np.uint8)
            if warnings is not None and self.area(i) >= min_area * 2:
                # Look for a coherent second color, ignoring thin ink and
                # small registration differences between the two guides.
                delta = np.max(np.abs(image[y:b, x:r].astype(np.int16) - rgb), axis=2)
                outliers = ((self.labels[y:b, x:r] == i) & (delta > tolerance)).astype(
                    np.uint8
                )
                distance = cv2.distanceTransform(np.pad(outliers, 1), cv2.DIST_L2, 5)
                count, components, stats, _ = cv2.connectedComponentsWithStats(outliers)
                for j in range(1, count):
                    area = int(stats[j, cv2.CC_STAT_AREA])
                    if area < min_area:
                        continue
                    _, depth, _, (cx, cy) = cv2.minMaxLoc(
                        distance[1:-1, 1:-1], mask=(components == j).astype(np.uint8)
                    )
                    if depth >= 3:
                        warnings.append(
                            {"region": i, "at": (x + cx, y + cy), "area": area}
                        )
            result[i] = "#{:02x}{:02x}{:02x}".format(*tuple(rgb))
        return result

    def map(self, output, *, min_area=40):
        # Stable colors make leaks between adjacent parts easy to find.
        palette = np.random.default_rng(0).integers(
            110, 255, (len(self.stats), 3), dtype=np.uint8
        )
        palette[0] = 45
        image = Image.fromarray(palette[self.labels])
        pen = ImageDraw.Draw(image)
        for i in self.ids:
            if self.area(i) < min_area:
                break
            x, y, r, b = self.box(i)
            mask = (self.labels[y:b, x:r] == i).astype(np.uint8)
            distance = cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 5)
            _, _, _, (cx, cy) = cv2.minMaxLoc(distance)
            pen.text(
                (x + cx - 1, y + cy - 1),
                str(i),
                anchor="mm",
                fill="black",
                stroke_fill="white",
                stroke_width=2,
            )
        image.save(output)
