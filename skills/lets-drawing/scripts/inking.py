"""Propose individual, editable pen strokes along a clean monochrome rough."""

from dataclasses import dataclass, replace
from itertools import combinations
from math import dist, hypot

import cv2
import numpy as np
from curves import fit_curve, path_data
from PIL import Image, ImageDraw


@dataclass
class Line:
    curves: np.ndarray
    box: tuple
    pressure: list
    weight: float

    @property
    def path(self):
        return path_data(self.curves)

    @property
    def start(self):
        return self.curves[0, 0]

    @property
    def end(self):
        return self.curves[-1, -1]

    def reversed(self):
        return replace(
            self, curves=self.curves[::-1, ::-1], pressure=self.pressure[::-1]
        )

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


def _continuous(chains):
    """Pair opposite arms through a junction, with one visit per graph edge."""
    ends = {}
    for i, (chain, _, _) in enumerate(chains):
        if chain[0] != chain[-1]:
            for side in (0, -1):
                ends.setdefault(chain[side], []).append((i, side))

    def outward(key):
        i, side = key
        line = chains[i][0]
        k = min(len(line) - 1, 8)
        x, y = line[side]
        a, b = line[k if side == 0 else -1 - k]
        norm = hypot(a - x, b - y) or 1
        return (a - x) / norm, (b - y) / norm

    links = {}
    for arms in ends.values():
        candidates = []
        for a, b in combinations(arms, 2):
            ax, ay = outward(a)
            bx, by = outward(b)
            dot = ax * bx + ay * by
            if dot < -0.8:
                candidates.append((dot, a, b))
        for _, a, b in sorted(candidates):
            if a not in links and b not in links:
                links[a], links[b] = b, a

    seen = set()
    starts = [(i, side) for i in range(len(chains)) for side in (0, -1)]
    for i, side in sorted(starts, key=lambda key: key in links):
        if i in seen:
            continue
        points = []
        taper_in = chains[i][1 if side == 0 else 2]
        while i not in seen:
            seen.add(i)
            segment, first, last = chains[i]
            aligned = segment if side == 0 else segment[::-1]
            points.extend(aligned[1:] if points else aligned)
            taper_out = last if side == 0 else first
            exit_key = i, -1 - side
            if exit_key not in links:
                break
            i, side = links[exit_key]
        yield points, taper_in, taper_out


def pen_order(lines, start, flow=(0, 1)):
    """Within one part, place long contours first and travel to nearby details."""
    lines = list(lines)
    tip = start
    for main in (True, False):
        if not lines:
            break
        cutoff = (
            max(dist(line.box[:2], line.box[2:]) for line in lines) * 0.32
            if main
            else 0
        )
        pool = {
            i: line
            for i, line in enumerate(lines)
            if dist(line.box[:2], line.box[2:]) >= cutoff
        }
        done = set(pool)
        while pool:

            def score(k, options=pool, origin=tip):
                item = options[k]
                direction = (item.end - item.start) @ flow
                if direction == 0:
                    return min(dist(origin, item.start), dist(origin, item.end))
                return dist(origin, item.start if direction > 0 else item.end)

            line = pool.pop(min(pool, key=score))
            direction = (line.end - line.start) @ flow
            if direction < 0 or (
                direction == 0 and dist(tip, line.end) < dist(tip, line.start)
            ):
                line = line.reversed()
            yield line
            tip = line.end
        lines = [line for i, line in enumerate(lines) if i not in done]


def trace(rough, drawing, *, threshold=205, min_length=4, tolerance=0.85, stabilize=3):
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
    for chain, taper_in, taper_out in _continuous(list(_chains(skeleton))):
        # Even a two-pixel bridge can close two neighboring regions.
        if len(chain) < min_length and (taper_in or taper_out):
            continue
        curves = (fit_curve(chain, tolerance, stabilize) + 0.5) * scale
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
        candidates.append((len(chain), Line(curves, box, pressure, width)))
    return [line for _, line in sorted(candidates, key=lambda item: -item[0])]


def underlay(
    drawing,
    lines,
    *,
    opacity=0.30,
    color="#46536e",
    width=None,
    name="清書用下絵",
    folder=None,
):
    """Place the cleaned rough in one step, independent of the artist's strokes."""
    if width is None:
        width = max(1, min(drawing.width, drawing.height) * 0.0019)
    paths = [line.path for line in lines]
    if not paths or width <= 0:
        raise ValueError("A guide needs extracted curves and a positive width")
    guide = drawing.layer(name, opacity=opacity, folder=folder)
    guide._record(
        "guide",
        path=" ".join(paths),
        guide_width=width,
        color=color,
        opacity=1,
        blur=0,
        erase=False,
    )
    return guide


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
