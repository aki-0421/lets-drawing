"""A drawing is an ordered, JSON-serializable record of pen and layer actions."""

import json
import math
from pathlib import Path

from blending import MODES
from brush_presets import DEFAULT_INK, preset, settings


def linear(start, end, *colors):
    return {"type": "linear", "start": start, "end": end, "colors": colors}


def radial(center, radius, *colors):
    return {"type": "radial", "center": center, "radius": radius, "colors": colors}


def _positive(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Expected a positive number, got {value}")
    return value


def _opacity(value):
    if not 0 <= value <= 1:
        raise ValueError("Opacity must be between 0 and 1")
    return value


class Layer:
    def __init__(self, drawing, name, *, folder=None, clip=None):
        self.drawing = drawing
        self.name = name
        self.is_ink = clip is None and (
            name == "線画" or "線画" in (folder or "").split("/")
        )

    def _record(self, op, **params):
        if self.name in self.drawing._retired:
            raise ValueError(f"Layer {self.name} was merged")
        self.drawing.events.append(dict(op=op, layer=self.name, **params))

    def set(self, *, visible=None, opacity=None, mode=None):
        changes = {}
        if visible is not None:
            changes["visible"] = bool(visible)
        if opacity is not None:
            changes["opacity"] = _opacity(opacity)
        if mode is not None:
            if mode not in MODES:
                raise ValueError(f"Unsupported blend mode {mode}")
            changes["mode"] = mode
        self._record("set", **changes)

    def move(self, *, below=None):
        """Move the base and all its clipped layers together."""
        self.drawing._base(self)
        if below is self:
            raise ValueError("A layer cannot be moved below itself")
        self._record("move", below=self.drawing._base(below))

    def _paint(self, geometry, color, opacity=1, blur=0, erase=False, on_mask=False):
        if blur < 0:
            raise ValueError("Blur must be non-negative")
        self._record(
            "paint",
            **geometry,
            color=color,
            opacity=_opacity(opacity),
            blur=blur,
            erase=erase,
            **({"on_mask": True} if on_mask else {}),
        )

    @staticmethod
    def _stroke(path, width, pressure, stabilize=0):
        if path.lower().count("m") != 1:
            raise ValueError(
                "Record each pen-down stroke separately with one move command"
            )
        if stabilize:
            from brush import centerline
            from curves import sample_path, smooth_path

            path = smooth_path(
                sample_path(centerline({"path": path})), stabilize=stabilize
            )
        if pressure is not None and (
            len(pressure) < 2
            or any(not math.isfinite(p) or p < 0 for p in pressure)
            or max(pressure) == 0
        ):
            raise ValueError("Use at least two nonnegative pressure samples")
        return {"path": path, "width": _positive(width), "pressure": pressure}

    def stroke(
        self,
        path,
        color,
        width,
        *,
        brush=...,
        pressure=...,
        stabilize=0,
        seed=0,
        grain_scale=1,
        angle=None,
        **style,
    ):
        """Use the tip's pressure by default, or pass None for a constant stroke."""
        if brush is ...:
            ink = self.is_ink and not style.get("on_mask") and not style.get("erase")
            brush = self.drawing.ink_brush() if ink else "round"
        options = settings(brush, seed, grain_scale, angle)
        if pressure is ...:
            pressure = preset(brush).pressure(_positive(width))
        geometry = self._stroke(path, width, pressure, stabilize)
        self._paint({**geometry, **options}, color, **style)

    def soften(self, path, width, *, sigma, pressure=None, opacity=1):
        """Blend existing paint with a blurred copy along a feathered stroke."""
        self._record(
            "soften",
            **self._stroke(path, width, pressure),
            sigma=_positive(sigma),
            opacity=_opacity(opacity),
            blur=width / 8,
        )

    def fill(self, path, color, **style):
        self._paint({"path": path}, color, **style)

    def fill_contour(self, sides, color, **style):
        """Fill between named strokes without inventing new edges."""
        from overlap import boundary

        self.fill(boundary(self.drawing.events, sides), color, **style)

    def ellipse(self, cx, cy, rx, ry, color, **style):
        self._paint({"ellipse": [cx, cy, _positive(rx), _positive(ry)]}, color, **style)

    def mask(self, path, width=None, *, reveal=False, **style):
        """Conceal or reveal original pixels with a non-destructive mask."""
        if width is None:
            self.fill(path, "#fff", on_mask=True, erase=not reveal, **style)
        else:
            self.stroke(path, "#fff", width, on_mask=True, erase=not reveal, **style)

    def wash(self, color, **style):
        self._paint(
            {"rect": [0, 0, self.drawing.width, self.drawing.height]}, color, **style
        )


class Drawing:
    def __init__(self, width, height):
        if any(type(n) is not int or not 1 <= n <= 30000 for n in (width, height)):
            raise ValueError("PSD dimensions must be integers in 1..30000")
        self.width, self.height = width, height
        self.events = []
        self.anchors = {}
        self.rough_id = None
        self.ink_style = None
        self._bases = set()
        self._layers = {}
        self._retired = set()

    def stage(self, name, weight=1):
        self.events.append({"op": "stage", "name": name, "weight": _positive(weight)})

    def ink_width(self, role="form"):
        """Reuse the chosen pen sizes for expression and finishing strokes."""
        from ink_style import ROLES

        if role not in ROLES:
            raise ValueError(f"Choose a line_role from {ROLES}")
        if self.ink_style is None:
            return max(1.0, min(self.width, self.height) / 750)
        return self.ink_style["widths"][role]

    def ink_brush(self, role="form"):
        """Read the selected tip independently of line width."""
        from ink_style import ROLES

        if role not in ROLES:
            raise ValueError(f"Choose a line_role from {ROLES}")
        return (self.ink_style or {}).get("brushes", {}).get(role, DEFAULT_INK)

    def _base(self, layer):
        if layer is None:
            return None
        if layer not in self._bases:
            raise ValueError("Expected a base layer of this drawing")
        return layer.name

    def layer(
        self,
        name,
        *,
        clip=None,
        below=None,
        mode="normal",
        opacity=1,
        visible=True,
        folder=None,
        mask_from=None,
        mask_exclude=(),
    ):
        if not name or name in self._layers or name in self._retired:
            raise ValueError(f"Layer names must be unique and nonempty: {name!r}")
        if folder is not None:
            if clip is not None:
                raise ValueError("A clipped layer inherits its base folder")
            if not all(part.strip() for part in folder.split("/")):
                raise ValueError("Expected folder names separated by /")
        if clip is not None and below is not None:
            raise ValueError("A clipped layer is placed automatically above its base")
        mask = {}
        if mask_from is not None:
            if clip is not None:
                raise ValueError(
                    "Choose either a clipping base or a separate layer mask"
                )
            mask["mask_from"] = self._base(mask_from)
            if mask_exclude:
                excluded = [self._base(layer) for layer in mask_exclude]
                if (
                    None in excluded
                    or mask_from.name in excluded
                    or len(set(excluded)) != len(excluded)
                ):
                    raise ValueError("Exclude distinct foreground layers from the mask")
                mask["mask_exclude"] = excluded
        elif mask_exclude:
            raise ValueError("mask_exclude requires mask_from")
        if mode not in MODES:
            raise ValueError(f"Unsupported blend mode {mode}")
        layer = Layer(self, name, folder=folder, clip=clip)
        layer._record(
            "layer",
            clip=self._base(clip),
            **({"folder": folder} if folder else {}),
            **mask,
            below=self._base(below),
            mode=mode,
            opacity=_opacity(opacity),
            visible=visible,
        )
        self._layers[name] = layer
        if clip is None:
            self._bases.add(layer)
        return layer

    def face_layers(self, *, below=None, folder="表情"):
        """Create independent left/right eye and brow bases at paint time."""
        return {
            side: {
                key: self.layer(
                    f"{label}・{part}", below=below, folder=f"{folder}/{label}"
                )
                for key, part in (("eye", "目"), ("brow", "眉"))
            }
            for side, label in (("left", "画面左"), ("right", "画面右"))
        }

    def _retire(self, name):
        self._retired.add(name)
        self._bases.discard(self._layers.pop(name))

    def __getitem__(self, name):
        return self._layers[name]

    def save(self, file):
        data = {
            "version": 1,
            "width": self.width,
            "height": self.height,
            "events": self.events,
        }
        if self.rough_id is not None or self.anchors:
            data.update(anchors=self.anchors, rough_id=self.rough_id)
        if self.ink_style is not None:
            data["ink_style"] = self.ink_style
        Path(file).write_text(
            json.dumps(
                data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, file):
        data = json.loads(Path(file).read_text(encoding="utf-8"))
        if data["version"] != 1:
            raise ValueError("Unsupported drawing history version")
        drawing = cls(data["width"], data["height"])
        drawing.events = data["events"]
        drawing.anchors = data.get("anchors", {})
        drawing.rough_id = data.get("rough_id")
        drawing.ink_style = data.get("ink_style")
        for event in drawing.events:
            if event["op"] == "merge":
                drawing._retire(event["source"])
            if event["op"] == "layer":
                name = event["layer"]
                layer = Layer(
                    drawing, name, folder=event.get("folder"), clip=event["clip"]
                )
                drawing._layers[name] = layer
                if event["clip"] is None:
                    drawing._bases.add(layer)
        return drawing
