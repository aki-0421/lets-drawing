"""Propose individual, editable pen strokes along a clean monochrome rough."""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw


@dataclass
class Line:
    path: str
    box: tuple
    pressure: list
    weight: float

    def draw(self, layer, color, width):
        layer.stroke(self.path, color, width * self.weight, pressure=self.pressure)


def _chains(skeleton):
    pixels = {(int(x), int(y)) for y, x in np.argwhere(skeleton)}
    graph = {}
    for x, y in sorted(pixels, key=lambda p: (p[1], p[0])):
        # Suppress diagonal shortcuts at 90-degree corners.
        graph[x, y] = [
            (x + i, y + j)
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
            if (i or j)
            and (x + i, y + j) in pixels
            and not (i and j and ((x + i, y) in pixels or (x, y + j) in pixels))
        ]
    seen = set()
    # Visit branches first, then any isolated closed loops.
    for p in sorted(graph, key=lambda p: len(graph[p]) == 2):
        for q in graph[p]:
            if (p, q) in seen:
                continue
            chain = [p, q]
            seen.update(((p, q), (q, p)))
            while len(graph[q]) == 2 and q != p:
                a, b = graph[q]
                nxt = b if a == chain[-2] else a
                seen.update(((q, nxt), (nxt, q)))
                chain.append(nxt)
                q = nxt
            yield chain, len(graph[p]) == 1, len(graph[q]) == 1


def _smooth(chain, scale, tolerance):
    points = np.array(chain, dtype=np.float32)
    smoothed = cv2.GaussianBlur(points, (1, 9), sigmaX=0, sigmaY=1.45)
    smoothed[[0, -1]] = points[[0, -1]]
    p = cv2.approxPolyDP(smoothed, tolerance, False).reshape(-1, 2)
    if len(p) < 2:
        return None
    if chain[0] == chain[-1] and not np.array_equal(p[0], p[-1]):
        p = np.vstack((p, p[0]))
    p = (p + 0.5) * scale

    def xy(point):
        return f"{point[0]:.2f},{point[1]:.2f}"

    # Limit the handles on short spans between two much longer spans.
    path = ["M" + xy(p[0])]
    lengths = np.maximum(0.001, np.linalg.norm(np.diff(p, axis=0), axis=1))
    tangents = np.zeros_like(p)
    tangents[0], tangents[-1] = (
        (p[1] - p[0]) / lengths[0],
        (p[-1] - p[-2]) / lengths[-1],
    )
    tangents[1:-1] = (p[2:] - p[:-2]) / (lengths[1:] + lengths[:-1])[:, None]
    for i, length in enumerate(lengths):
        a, b = p[i] + tangents[i] * length / 3, p[i + 1] - tangents[i + 1] * length / 3
        path.append(f"C{xy(a)} {xy(b)} {xy(p[i + 1])}")
    return "".join(path)


def trace(rough, drawing, *, threshold=205, min_length=4, tolerance=0.85):
    """Coordinates are scaled to the canvas. Threshold and simplification use source pixels."""
    source = Image.open(rough).convert("RGBA")
    white = Image.new("RGBA", source.size, "white")
    gray = np.asarray(Image.alpha_composite(white, source).convert("L"))
    scale = np.array([drawing.width / source.width, drawing.height / source.height])
    binary = (gray < threshold).astype(np.uint8) * 255
    if not binary.any() or binary.mean() > 127:
        raise ValueError(
            "Expected dark, sparse strokes on a white or transparent background"
        )
    skeleton = cv2.ximgproc.thinning(binary, thinningType=cv2.ximgproc.THINNING_GUOHALL)
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    # Darkness disambiguates hairline strokes with the same pixel thickness.
    weight = distance * (1 - gray.astype(np.float32) / 340)
    norm = max(0.1, float(np.median(weight[skeleton > 0])))
    candidates = []
    for chain, taper_in, taper_out in _chains(skeleton):
        # Even a two-pixel bridge can close two neighboring regions.
        if len(chain) < min_length and (taper_in or taper_out):
            continue
        path = _smooth(chain, scale, tolerance)
        if path is None:
            continue
        x, y = np.array(chain).T
        width = float(np.clip(np.median(weight[y, x]) / norm, 0.55, 1.48))
        box = tuple(
            np.rint(np.array([x.min(), y.min(), x.max(), y.max()]) * np.tile(scale, 2))
            .astype(int)
            .tolist()
        )
        pressure = [
            0.08 if taper_in else 0.98,
            0.92,
            1.04,
            1.08,
            1,
            0.92,
            0.06 if taper_out else 0.98,
        ]
        candidates.append((len(chain), Line(path, box, pressure, width)))
    return [line for _, line in sorted(candidates, key=lambda item: -item[0])]


def line_map(rough, drawing, lines, output, *, start=0, end=None):
    image = Image.open(rough).convert("RGB").resize((drawing.width, drawing.height))
    pen = ImageDraw.Draw(image)
    for i, line in enumerate(lines[start:end], start):
        lft, top, rgt, btm = line.box
        pen.rectangle(line.box, outline="#30a9db")
        pen.text(
            ((lft + rgt) // 2, (top + btm) // 2),
            str(i),
            fill="#cc123b",
            stroke_width=2,
            stroke_fill="white",
        )
    image.save(output)
