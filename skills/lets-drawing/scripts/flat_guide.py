"""Separate narrow dark outlines from a flat reference for landmark review."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image

FLAT_PROMPT = (
    "出力はフラットな塗りの画像のみ。各色面は単一の固有色で均一に塗り、柄・配色の切替と細い暗色の輪郭を明確にする。"
    "資料にある照明は引き継がない。面の陰、落ち影、接触影、ハイライト、反射光、光沢、逆光、発光、"
    "グラデーション、陰影のハッチングを入れない。"
)


def outlines(image, width=8):
    """Use local contrast so a solid dark fill does not become a pen stroke."""
    if not 1 <= width <= 64:
        raise ValueError("Use an outline width in 1..64 pixels")
    rgba = image.convert("RGBA")
    paper = Image.new("RGBA", rgba.size, "white")
    gray = np.array(Image.alpha_composite(paper, rgba).convert("L"))
    size = 2 * width + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    contrast = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    ink = np.clip((contrast.astype(np.int16) - 8) * 2, 0, 255).astype(np.uint8)
    # Preserve the silhouette of a transparent sprite, including pale colors.
    alpha = np.array(rgba.getchannel("A"))
    edge = alpha - cv2.erode(alpha, np.ones((3, 3), np.uint8))
    result = Image.new("RGBA", image.size, "black")
    result.putalpha(Image.fromarray(np.maximum(ink, edge)))
    return result


def register(sub):
    cmd = sub.add_parser("flat-guide", help="isolate dark outlines from flat colors")
    cmd.add_argument("source", type=Path)
    cmd.add_argument("--width", type=int, default=8, help="local radius in pixels")
    cmd.add_argument("-o", "--out", type=Path, required=True)


def prepare(args):
    if args.out.suffix.lower() != ".png" or args.out.resolve() == args.source.resolve():
        raise ValueError("Choose a separate PNG for the outline guide")
    with Image.open(args.source) as image:
        guide = outlines(image, args.width)
    if not guide.getbbox():
        raise ValueError("No outlines found. Review the flat reference or width")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    guide.save(args.out)
    print(f"Review {args.out} against the original flat colors before suggest.")
