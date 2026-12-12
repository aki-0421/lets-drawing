"""Inspect a posed 3D mannequin under a directional light. No production ink or paint."""

import json
from pathlib import Path

import numpy as np
from PIL import Image


def _vector(value, field):
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"Expected three finite coordinates for {field}")
    return v


def _ellipsoid(part, joints):
    """Return center and the world-space quadratic form (p-c) Q (p-c) = 1."""
    if "between" in part:
        if any(k in part for k in ("center", "radii", "angle")):
            raise ValueError("Choose either a limb or a positioned ellipsoid")
        a, b = part["between"]
        if a not in joints or b not in joints:
            raise ValueError(f"Unknown joint in {part['name']}")
        v = joints[b] - joints[a]
        length = np.linalg.norm(v)
        r = float(part["radius"])
        if length < 1e-6 or not np.isfinite(r) or r <= 0:
            raise ValueError("Use distinct joints and a positive limb radius")
        # Extend the ends past both joints to keep bent limbs connected.
        axial = np.outer(v, v) / length**2
        q = (np.eye(3) - axial) / r**2 + axial / (length / 2 + 0.6 * r) ** 2
        return (joints[a] + joints[b]) / 2, q
    center = _vector(part["center"], "center")
    radii = _vector(part["radii"], "radii")
    angle = np.radians(float(part.get("angle", 0)))
    if np.any(radii <= 0) or not np.isfinite(angle):
        raise ValueError("Use positive radii and a finite angle")
    c, s = np.cos(angle), np.sin(angle)
    axes = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return center, (axes / radii**2) @ axes.T


def _hits(origin, direction, shape):
    """Intersect parallel rays with one ellipsoid; the parameter may be signed."""
    center, q = shape
    p = origin - center
    a = direction @ q @ direction
    b = p @ (q @ direction)
    c = np.einsum("ij,ij->i", p @ q, p) - 1
    disc = b * b - a * c
    root = np.sqrt(np.maximum(disc, 0))
    return disc >= 0, (-b - root) / a, (-b + root) / a


def _trace(xy, shapes, light):
    # Orthographic camera at +Z. The largest surface Z is visible.
    view = np.array([0.0, 0.0, 1.0])
    depth = np.full(len(xy), -np.inf)
    owner = np.full(len(xy), -1)
    for i, shape in enumerate(shapes):
        hit, _, front = _hits(xy, view, shape)
        take = hit & (front > depth)
        owner[take], depth[take] = i, front[take]
    visible = owner >= 0
    points = xy[visible].copy()
    points[:, 2] = depth[visible]
    normal = np.empty_like(points)
    for i, (center, q) in enumerate(shapes):
        mask = owner[visible] == i
        normal[mask] = (points[mask] - center) @ q
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    facing = normal @ light
    # Only a light-facing surface can lose direct light to a cast shadow.
    active = facing > 0
    origins = points[active]
    nearest = np.full(len(origins), np.inf)
    blocker = np.full(len(origins), -1)
    for i, shape in enumerate(shapes):
        hit, near, _ = _hits(origins, light, shape)
        take = hit & (near > 1e-6) & (near < nearest)
        nearest[take], blocker[take] = near[take], i
    cast = np.full(len(xy), -1)
    cast[np.flatnonzero(visible)[active]] = blocker
    cosine = np.zeros(len(xy))
    cosine[visible] = facing
    half = light + view
    gloss = np.zeros(len(xy))
    if np.linalg.norm(half) > 1e-6:
        gloss[visible] = np.maximum(0, normal @ (half / np.linalg.norm(half))) ** 64
    gloss[(cosine <= 0) | (cast >= 0)] = 0
    return owner, cast, cosine, gloss


def simulate(scene, max_edge=640):
    w, h = scene["size"]
    if any(type(n) is not int or n < 1 for n in (w, h, max_edge)) or max_edge > 4096:
        raise ValueError("Use positive integer dimensions and max-edge up to 4096")
    scale = min(1, max_edge / max(w, h))
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    light = _vector(scene["light"], "light")
    if np.linalg.norm(light) < 1e-6:
        raise ValueError("Specify a nonzero direction towards the light")
    light /= np.linalg.norm(light)
    joints = {k: _vector(v, k) for k, v in scene.get("joints", {}).items()}
    names = [p["name"] for p in scene["forms"]]
    if (
        not names
        or any(not isinstance(n, str) or not n.strip() for n in names)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Give each form a distinct name")
    shapes = [_ellipsoid(p, joints) for p in scene["forms"]]
    # Keep temporary ray buffers bounded even when the guide is full size.
    owner, cast = (np.empty((height, width), np.int32) for _ in range(2))
    cosine, gloss = (np.empty((height, width), np.float32) for _ in range(2))
    for y in range(0, height, 64):
        rows = slice(y, min(y + 64, height))
        iy, ix = np.mgrid[rows, :width]
        xy = np.column_stack(
            (
                (ix.ravel() + 0.5) * w / width,
                (iy.ravel() + 0.5) * h / height,
                np.zeros(ix.size),
            )
        )
        for dst, values in zip(
            (owner, cast, cosine, gloss), _trace(xy, shapes, light), strict=True
        ):
            dst[rows] = values.reshape(ix.shape)
    visible = owner >= 0
    if not visible.any():
        raise ValueError("No mannequin visible in the camera frame")
    blocked = cast >= 0
    lit = (cosine > 0) & ~blocked
    labels = np.where(blocked, 3, np.where(lit, 1, np.where(visible, 2, 0)))
    colors = np.array(
        [[255, 255, 255], [255, 233, 180], [116, 145, 191], [184, 79, 105]], np.uint8
    )
    clay = np.where(visible, 92 + 147 * np.where(lit, cosine, 0), 255)
    images = {
        "clay": Image.fromarray(clay.astype(np.uint8)),
        "shadows": Image.fromarray(colors[labels]),
        "values": Image.fromarray(
            np.where(visible, np.where(lit, 220, 80), 255).astype(np.uint8)
        ),
        "gloss": Image.fromarray(
            np.where(visible, 50 + 205 * gloss, 255).astype(np.uint8)
        ),
    }
    pairs = cast[blocked] * len(names) + owner[blocked]
    ids, counts = np.unique(pairs, return_counts=True)
    report = {
        "size": [width, height],
        "toward_light": light.tolist(),
        "casts": [
            {
                "from": names[i // len(names)],
                "onto": names[i % len(names)],
                "pixels": int(n),
            }
            for i, n in zip(ids, counts, strict=True)
        ],
        "probes": {},
    }
    for key, (x, y) in scene.get("probes", {}).items():
        if not (0 <= x < w and 0 <= y < h):
            raise ValueError(f"Probe outside the canvas: {key}")
        pos = int(y * height / h), int(x * width / w)
        report["probes"][key] = {
            "at": [x, y],
            "surface": names[owner[pos]] if visible[pos] else None,
            "state": ["background", "lit", "form", "cast"][labels[pos]],
            "blocker": names[cast[pos]] if blocked[pos] else None,
            "cosine": round(float(cosine[pos]), 4) if visible[pos] else None,
        }
    return images, report


def register(sub):
    cmd = sub.add_parser(
        "light-guide",
        help="check surface direction and cast shadows on a posed mannequin",
    )
    cmd.add_argument("scene", type=Path)
    cmd.add_argument(
        "--light", nargs=3, type=float, metavar=("RIGHT", "DOWN", "TOWARD_CAMERA")
    )
    cmd.add_argument("--max-edge", type=int, default=640)
    cmd.add_argument("-o", "--out", type=Path, required=True)


def prepare(args):
    try:
        scene = json.loads(args.scene.read_text(encoding="utf-8"))
        if args.light is not None:
            scene["light"] = args.light
        images, report = simulate(scene, args.max_edge)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise SystemExit(f"light-guide: invalid scene: {exc}") from exc
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Choose a new light-guide directory to preserve comparisons")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, image in images.items():
        image.save(args.out / f"{name}.png")
    (args.out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(args.out / "report.json")
