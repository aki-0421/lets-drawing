"""Document-anchored paper, dry pigment and screen masks for Skia paints."""

from functools import lru_cache

import cv2
import numpy as np
import skia


def _noise(rng, size, sx, sy):
    # Extend periodically so fibers continue across all four tile edges.
    noise = rng.standard_normal((size, size), dtype=np.float32)
    border = int(4 * max(sx, sy)) + 1
    smooth = cv2.GaussianBlur(np.pad(noise, border, mode="wrap"), (0, 0), sx, sigmaY=sy)
    field = smooth[border:-border, border:-border]
    return field / field.std()


@lru_cache(maxsize=64)
def _tile(kind, strength, seed):
    size = 256
    rng = np.random.default_rng(seed)
    if kind in ("hatch", "cross", "dots"):
        y, x = np.indices((size, size)) % 8
        if kind == "dots":
            values = 2.3 - np.hypot(x - 3.5, y - 3.5)
        else:
            values = 1.35 - abs(y - 3.5)
            if kind == "cross":
                values = np.maximum(values, 1.35 - abs(x - 3.5))
    elif kind == "spray":
        values = rng.random((size, size)) ** 15
    elif kind == "stipple":
        values = (_noise(rng, size, 0.65, 0.65) - 0.8) * 2.6
    elif kind == "wash":
        pools = _noise(rng, size, 9, 9)
        fine = _noise(rng, size, 1.5, 1.5)
        values = 1 - strength * (0.46 + 0.16 * pools + 0.07 * fine)
    else:
        # Graphite catches the high points of the paper. Wax has larger skips.
        fibers = _noise(rng, size, 1.7, 0.48)
        specks = rng.standard_normal((size, size), dtype=np.float32)
        if kind == "wax":
            values = 1 - strength * np.maximum(0, 0.22 + 0.88 * fibers + 0.4 * specks)
        else:
            values = 1 - strength * (0.48 + 0.31 * fibers + 0.5 * specks)

    alpha = np.round(255 * np.clip(values, 0, 1)).astype(np.uint8)
    return skia.Image.fromarray(alpha, colorType=skia.ColorType.kAlpha_8_ColorType)


def textured(shader, tip, event):
    tile = _tile(tip.pattern, tip.grain, event.get("seed", 0))
    size = tip.tooth * event.get("grain_scale", 1)
    matrix = skia.Matrix.Scale(size, size)
    if tip.pattern in ("hatch", "cross"):
        matrix.postRotate(event.get("angle", tip.angle), 0, 0)
    repeat = skia.TileMode.kRepeat
    mask = tile.makeShader(
        repeat, repeat, skia.SamplingOptions(skia.FilterMode.kLinear), matrix
    )
    return skia.Shaders.Blend(skia.BlendMode.kDstIn, shader, mask)
