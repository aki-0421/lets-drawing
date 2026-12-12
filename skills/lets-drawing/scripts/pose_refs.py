"""Prepare a separate list of local image attachments for each rough."""

import hashlib
import json
from pathlib import Path
from string import ascii_uppercase

from flat_guide import FLAT_PROMPT
from PIL import Image


def _image(path):
    path = path.resolve(strict=True)
    with Image.open(path) as image:
        image.load()
        if image.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError(f"Use a PNG, JPEG or WebP reference: {path}")
    return str(path), hashlib.sha256(path.read_bytes()).digest()


def attachments(settings, poses):
    if not 1 <= len(poses) <= len(ascii_uppercase):
        raise ValueError("Provide one pose per idea (1-26)")
    shared = [_image(path) for path in settings]
    seen = {digest for _, digest in shared}
    result = []
    for label, path in zip(ascii_uppercase, poses):
        pose, digest = _image(path)
        if digest in seen:
            raise ValueError(f"Pose {label} repeats another reference: {pose}")
        seen.add(digest)
        result.append(
            {
                "idea": label,
                "referenced_image_paths": [file for file, _ in shared] + [pose],
            }
        )
    return result


def register(sub):
    cmd = sub.add_parser(
        "pose-refs", help="validate settings and one local pose per rough"
    )
    cmd.add_argument("--settings", type=Path, nargs="+", default=[])
    cmd.add_argument("--poses", type=Path, nargs="+", required=True)
    cmd.add_argument(
        "--prompt",
        action="store_true",
        help="include the flat-color generation instruction",
    )


def prepare(args):
    try:
        rows = attachments(args.settings, args.poses)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"pose-refs: {exc}") from exc
    if args.prompt:
        for row in rows:
            row["prompt"] = (
                "指定の人物と衣装のみ。無地の白背景。最後の画像は姿勢と画角だけの参考。"
                + FLAT_PROMPT
            )
    print(json.dumps(rows, ensure_ascii=False, indent=2))
