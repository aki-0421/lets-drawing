"""Layer-preserving PSD and streamed H.264 export."""

import itertools
import subprocess
from pathlib import Path

import imageio_ffmpeg
import skia
from PIL import Image, ImageCms
from psd_tools import PSDImage
from psd_tools.constants import BlendMode, Resource
from psd_tools.psd.image_resources import ImageResource
from render import Renderer, rgba

SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def save_psd(renderer, target):
    if renderer.scale != 1 or renderer.hidden:
        raise ValueError("Export PSD from a full resolution, unfiltered render")
    psd = PSDImage.new("RGBA", (renderer.width, renderer.height))
    psd.image_resources[Resource.ICC_PROFILE] = ImageResource(
        key=Resource.ICC_PROFILE, data=SRGB
    )
    for layer in renderer.stack():
        image = rgba(layer.image())
        box = image.getbbox() or (0, 0, 1, 1)
        pixel = psd.create_pixel_layer(
            image.crop(box),
            name="Layer",
            left=layer.left + box[0],
            top=layer.top + box[1],
            opacity=round(layer.opacity * 255),
            blend_mode=BlendMode[layer.mode.upper()],
        )
        pixel.name = layer.name
        pixel.visible = layer.visible
        pixel.clipping = layer.clip is not None

    # psd-tools normally recomposites the entire file on save. Use the actual
    # Skia preview, matted on white as required by PSD's merged alpha channel.
    preview = renderer.preview()
    matte = Image.new("RGB", preview.size, "white")
    matte.paste(preview, mask=preview.getchannel("A"))
    planes = [band.tobytes() for band in matte.split()]
    planes.append(preview.getchannel("A").tobytes())
    record = psd._record
    record.image_data.set_data(planes, record.header)
    with Path(target).open("wb") as f:
        record.write(f)


def timeline(events, frames=None):
    """Return exclusive history offsets, distributing optional time by stage."""
    stages = []
    weight = 1
    steps = []
    for i, event in enumerate(events, 1):
        if event["op"] == "stage":
            if steps:
                stages.append((weight, steps))
            weight, steps = event["weight"], []
        elif event["op"] in ("paint", "set", "move"):
            steps.append(i)
    if steps:
        stages.append((weight, steps))
    if not stages:
        raise ValueError("Cannot replay an empty drawing")
    if frames is None:
        return [step for _, steps in stages for step in steps]
    if frames < len(stages):
        raise ValueError("Allow at least one frame per stage")
    total = sum(w for w, _ in stages)
    result = []
    cumulative = 0
    for index, (weight, steps) in enumerate(stages, 1):
        cumulative += weight
        end = index + round((frames - len(stages)) * cumulative / total)
        count = end - len(result)
        for k in range(1, count + 1):
            result.append(steps[(k * len(steps) - 1) // count])
    return result


def save_movie(drawing, target, *, fps=12, edge=1920, seconds=None):
    if not 1 <= fps <= 60 or edge < 2:
        raise ValueError("Use fps 1..60 and max-edge >= 2")
    frames = None if seconds is None else round(seconds * fps)
    offsets = timeline(drawing.events, frames)
    scale = min(1, edge / max(drawing.width, drawing.height))
    r = Renderer(drawing, scale)
    # Pad to even dimensions without stretching the illustration.
    w, h = r.width + r.width % 2, r.height + r.height % 2
    frame = skia.Surface(w, h)
    canvas = frame.getCanvas()

    def pixels(image):
        canvas.clear(skia.ColorWHITE)
        canvas.drawImage(image, 0, 0)
        return (
            frame.makeImageSnapshot()
            .toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
            .tobytes()
        )

    intro = pixels(Renderer(drawing, scale).advance().snapshot())
    cmd = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-f",
        "mp4",
        str(target),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for _ in range(fps):
            proc.stdin.write(intro)
        for end, run in itertools.groupby(offsets):
            data = pixels(r.advance(end).snapshot())
            for _ in run:
                proc.stdin.write(data)
        for _ in range(3 * fps):
            proc.stdin.write(data)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return w, h, len(offsets) + 4 * fps
