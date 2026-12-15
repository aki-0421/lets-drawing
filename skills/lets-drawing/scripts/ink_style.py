"""Select pen sizes from the art direction and optional reference measurements."""

import math
from copy import copy

import cv2
import numpy as np
from brush_presets import DEFAULT_INK
from brush_presets import preset as brush_preset
from overlap import _controls, _pieces
from PIL import Image

# Trial sizes at a 2400 px short edge, in role order. These are design
# starting points, not measurements of a particular artist's brushes.
ROLES = ("outline", "form", "detail", "accent")
PRESETS = {
    "delicate": (2.7, 2.3, 1.6, 3.0),
    "anime": (3.8, 3.2, 2.4, 4.2),
    "comic": (5.6, 4.0, 2.4, 6.4),
    "pop": (8.0, 5.6, 4.0, 8.0),
    "uniform": (3.2, 3.2, 3.2, 3.2),
}


def positive(value, field):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{field} must be a positive finite number")
    return value


def _measure(gray, segment):
    """Measure one dark line between its two local half-contrast edges."""
    coords = np.asarray(segment, dtype=float)
    if coords.shape != (4,) or not np.isfinite(coords).all():
        raise ValueError("Use [x1,y1,x2,y2] across one ink line")
    a, b = coords.reshape(2, 2)
    if (coords < 0).any() or (np.maximum(a, b) >= gray.shape[::-1]).any():
        raise ValueError("Ink sample outside the reference image")
    length = np.linalg.norm(b - a)
    if length < 4:
        raise ValueError("Include clear paper on both sides of the line")
    count = min(16385, math.ceil(length * 8) + 1)
    points = np.linspace(a, b, count, dtype=np.float32)
    values = cv2.remap(
        gray, points[None], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )[0].astype(float)
    # Each side can have a different flat color. Reject filled regions, weak
    # contrast and scans across multiple strands instead of measuring a blob.
    margin = max(2, count // 10)
    sides = np.array([np.median(values[:margin]), np.median(values[-margin:])])
    dark = values.min()
    if sides.min() - dark < 24:
        raise ValueError("No distinct dark line with two lighter sides")
    thresholds = (sides + dark) / 2
    inside = values < np.where(np.arange(count) <= values.argmin(), *thresholds)
    edges = np.flatnonzero(inside[1:] != inside[:-1])
    if len(edges) != 2 or inside[0] or inside[-1]:
        raise ValueError("Cross one isolated stroke, away from joins and texture")
    subpixel = edges + (thresholds - values[edges]) / (
        values[edges + 1] - values[edges]
    )
    # Project an oblique scan onto the local normal at each edge. At a
    # crossing or a corner there is no reliable pair of opposing normals.
    normals = []
    for t in subpixel / (count - 1):
        pos = tuple(a + (b - a) * t)
        patch = cv2.getRectSubPix(gray, (3, 3), pos, patchType=cv2.CV_32F)
        gx = patch[:, 2] - patch[:, 0]
        gy = patch[2, :] - patch[0, :]
        normal = np.array([gx.sum(), gy.sum()])
        normals.append(normal / max(1, np.linalg.norm(normal)))
    direction = (b - a) / length
    cosine = float((normals[1] - normals[0]) @ direction / 2)
    if cosine < 0.65 or normals[0] @ normals[1] > -0.75:
        raise ValueError("Sample across the stroke, perpendicular to both edges")
    return float((subpixel[1] - subpixel[0]) * length * cosine / (count - 1))


def reference_path(ref, root):
    if (
        not isinstance(ref, dict)
        or not isinstance(ref.get("image"), str)
        or not ref["image"]
    ):
        raise ValueError("Set reference.image to the local style reference")
    return root / ref["image"]


def _measure_reference(ref, root):
    source = reference_path(ref, root)
    span = ref.get("span")
    if not isinstance(span, list) or len(span) != 2:
        raise ValueError(
            "Use span [reference length, drawing length] for the same feature"
        )
    ratio = positive(span[1], "drawing length") / positive(span[0], "reference length")
    samples = ref.get("samples")
    if not isinstance(samples, dict) or not samples or set(samples) - set(ROLES):
        raise ValueError(f"Specify reference samples by line role: {ROLES}")
    with Image.open(source) as image:
        rgba = image.convert("RGBA")
        paper = Image.new("RGBA", rgba.size, "white")
        gray = np.asarray(Image.alpha_composite(paper, rgba).convert("L"))
    measured = {}
    checks = {}
    for role, segments in samples.items():
        if not isinstance(segments, list):
            raise TypeError(f"List cross sections for {role}")
        rows = checks[role] = []
        widths = []
        for segment in segments:
            try:
                width = _measure(gray, segment)
            except ValueError as exc:
                rows.append({"segment": segment, "error": str(exc)})
                continue
            widths.append(width)
            rows.append({"segment": segment, "width": round(width, 3)})
        if len(widths) >= 2:
            measured[role] = float(np.median(widths)) * ratio
    return measured, checks


def resolve(spec, art, root):
    """Resolve once. Later batches need only the saved sizes, not the source image."""
    if not isinstance(spec, dict) or set(spec) - {
        "preset",
        "scale",
        "widths",
        "reference",
        "brush",
        "brushes",
    }:
        raise ValueError(
            "Use ink_style with preset, scale, widths, reference, brush or brushes"
        )
    preset = spec.get("preset", "anime")
    if not isinstance(preset, str) or preset not in PRESETS:
        raise ValueError(f"Choose an ink preset from {list(PRESETS)}")
    scale = positive(spec.get("scale", 1), "ink_style.scale")
    selected = spec.get("brushes", {})
    if not isinstance(selected, dict) or set(selected) - set(ROLES):
        raise ValueError(f"Choose brushes by line role: {ROLES}")
    default_tip = spec.get("brush", DEFAULT_INK)
    brush_preset(default_tip)
    brushes = {role: selected.get(role, default_tip) for role in ROLES}
    for tip in brushes.values():
        brush_preset(tip)
    fixed = spec.get("widths", {})
    if not isinstance(fixed, dict) or set(fixed) - set(ROLES):
        raise ValueError(f"Choose fixed widths by line role: {ROLES}")
    measured, checks = {}, {}
    if "reference" in spec:
        measured, checks = _measure_reference(spec["reference"], root)
    defaults = dict(zip(ROLES, PRESETS[preset], strict=True))
    # Preserve size relative to the subject, regardless of margins or cropping.
    anchor = next(
        (k for k in ("form", "outline", "detail", "accent") if k in measured), None
    )
    factor = (
        measured[anchor] / defaults[anchor]
        if anchor
        else min(art.width, art.height) / 2400
    )
    widths = {}
    nominal = {}
    for role, default in defaults.items():
        px = default * factor
        if preset != "uniform":
            px = measured.get(role, px)
        if role not in fixed:
            nominal[role] = positive(scale * px, role)
            widths[role] = max(1.0, round(nominal[role], 3))
    for role, value in fixed.items():
        widths[role] = positive(value, role)
    return {
        "preset": preset,
        "brushes": brushes,
        "scale": scale,
        "widths": widths,
        "nominal": nominal,
        "measured": {k: round(v, 3) for k, v in measured.items()},
    }, checks


def pin_pressure(mark, end):
    """Keep ink at a junction and retain the unmodified sample for width trials."""
    if not mark.get("pressure"):
        return
    samples = list(mark["pressure"])
    if "nominal_width" in mark:
        mark.setdefault("pinned_pressure", {}).setdefault(str(end), samples[end])
    samples[end] = max(samples[end], min(1.0, 1.3 / mark["width"]))
    mark["pressure"] = samples


def _trial_cut(cut, changed):
    mark = changed.get(cut["back"])
    if mark is None:
        return cut
    source = mark["motion"] if cut.get("from_motion") else mark
    pieces = list(_pieces(_controls(source), mark["pressure"], cut["visible"]))
    return dict(cut, pieces=pieces)


def trial(art, factor):
    """Change only style-driven pen sizes on a disposable preview."""
    positive(factor, "width multiplier")
    result = copy(art)
    result.events = []
    changed = {}
    for e in art.events:
        if "nominal_width" in e:
            original = e["pressure"]
            e = dict(e, width=max(1.0, round(e["nominal_width"] * factor, 3)))
            if e.get("auto_pressure"):
                e["pressure"] = brush_preset(e["brush"]).pressure(e["width"])
            for end, value in e.get("pinned_pressure", {}).items():
                if not e.get("auto_pressure"):
                    e["pressure"] = list(e["pressure"])
                    e["pressure"][int(end)] = value
                pin_pressure(e, int(end))
            if e["pressure"] != original:
                changed[e["pen_id"]] = e
        if e.get("trims") and changed:
            e = dict(e, trims=[_trial_cut(cut, changed) for cut in e["trims"]])
        result.events.append(e)
    return result


def brush_trial(art, name):
    """Only replace batch tips. The saved pressure also controls trimmed pieces."""
    brush_preset(name)
    result = copy(art)
    result.events = [dict(e, brush=name) if "pen_id" in e else e for e in art.events]
    return result
