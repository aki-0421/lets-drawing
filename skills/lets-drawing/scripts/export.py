"""Layer-preserving PSD and streamed H.264 export."""

import itertools
import subprocess
from copy import copy
from pathlib import Path

import imageio_ffmpeg
import skia
from ink_timeline import pen_previews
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
    folders = {(): psd}
    previous = ()
    for layer in renderer.stack():
        for depth in range(1, len(layer.folder) + 1):
            key = layer.folder[:depth]
            if key not in folders:
                group = folders[key[:-1]].create_group(name="Group")
                group.name = key[-1]
                folders[key] = group
            elif previous[:depth] != key:
                raise ValueError(
                    f"Layer {layer.name} splits PSD folder {'/'.join(key)}. Move the bases together."
                )
        previous = layer.folder
        image = rgba(layer.surface.makeImageSnapshot())
        box = image.getbbox() or (0, 0, 1, 1)
        pixel = folders[layer.folder].create_pixel_layer(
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
        if layer.mask_surface is not None:
            mask = rgba(layer.mask_surface.makeImageSnapshot()).getchannel("A")
            pixel.create_mask(
                mask, left=layer.left, top=layer.top
            ).data.background_color = 0 if layer.mask_from else 255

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


def _allocate(count, weights):
    """Proportionally distribute whole frames without cumulative drift."""
    total = sum(weights)
    cumulative = previous = 0
    for weight in weights:
        cumulative += weight
        end = round(count * cumulative / total)
        yield end - previous
        previous = end


def timeline(events, frames=None, spans=None):
    """Plan frame offsets, reserving a complete exposure for every action."""
    stages = []
    weight, steps = 1, []
    for i, event in enumerate(events, 1):
        if event["op"] == "stage":
            if steps:
                stages.append((weight, steps))
            weight, steps = event["weight"], []
        elif event["op"] in ("guide", "paint", "soften", "set", "move", "merge"):
            steps.append(i)
    if steps:
        stages.append((weight, steps))
    if not stages:
        raise ValueError("Cannot replay an empty drawing")
    spans = spans or {}
    minimum = sum(spans.get(i, 1) for _, steps in stages for i in steps)
    remaining = max(0, (frames or minimum) - minimum)
    offsets = []
    # Extra time belongs to the drawing, not to the initial static guide.
    weights = [
        weight if any(events[i - 1]["op"] != "guide" for i in steps) else 0
        for weight, steps in stages
    ]
    extras = _allocate(remaining, weights) if any(weights) else [0] * len(stages)
    for (_, steps), extra in zip(stages, extras, strict=True):
        durations = [spans.get(i, 1) for i in steps]
        stretch = [
            0 if events[i - 1]["op"] == "guide" else spans.get(i, 1) for i in steps
        ]
        bonus = _allocate(extra, stretch) if extra else [0] * len(steps)
        for i, n, more in zip(steps, durations, bonus, strict=True):
            offsets.extend([i] * (n + more))
    return offsets


def _changes_at_lift(event):
    """Show an extra state only when the lift clips the stroke just drawn."""
    return ("motion" in event and event["motion"]["path"] != event["path"]) or any(
        cut["back"] == event.get("pen_id") for cut in event.get("trims", ())
    )


def playback(renderer, offsets):
    """Expose each whole stroke once, then hold the result for any extra time."""
    renderer.pen_previews = pen_previews(renderer.drawing.events, renderer.scale)
    for end, run in itertools.groupby(offsets):
        count = sum(1 for _ in run)
        if count > 1 and _changes_at_lift(renderer.drawing.events[end - 1]):
            renderer.advance(end - 1)
            yield renderer.in_progress(1), 1
            count -= 1
        yield renderer.advance(end).snapshot(), count


def _without_guides(drawing):
    """Keep layer anchors and all pen events. Drop only underlays and their holds."""
    guides = {e["layer"] for e in drawing.events if e["op"] == "guide"}
    guides.difference_update(e["layer"] for e in drawing.events if e["op"] == "paint")
    replay = copy(drawing)
    replay.events = [
        e
        for e in drawing.events
        if e["op"] != "guide" and not (e["op"] == "set" and e["layer"] in guides)
    ]
    return replay


def save_movie(drawing, target, *, fps=12, edge=1920, seconds=None, hide_guides=False):
    if not 1 <= fps <= 60 or edge < 2:
        raise ValueError("Use fps 1..60 and max-edge >= 2")
    frames = None if seconds is None else round(seconds * fps)
    if frames is not None and frames <= 0:
        raise ValueError("Duration must be positive")
    if hide_guides:
        drawing = _without_guides(drawing)
    scale = min(1, edge / max(drawing.width, drawing.height))
    r = Renderer(drawing, scale)
    # Stroke length and the number of cubic spans never split a pen action.
    spans = {}
    for i, event in enumerate(drawing.events, 1):
        if event["op"] == "guide":
            spans[i] = max(1, round(fps * 0.6))
        elif _changes_at_lift(event):
            spans[i] = 2
    offsets = timeline(drawing.events, frames, spans)
    if frames is not None and len(offsets) > frames:
        print(f"Extended to {len(offsets)} drawing frames to preserve all strokes.")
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
        for snapshot, repeat in playback(r, offsets):
            data = pixels(snapshot)
            for _ in range(repeat):
                proc.stdin.write(data)
        for _ in range(3 * fps):
            proc.stdin.write(data)
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return w, h, len(offsets) + 4 * fps
