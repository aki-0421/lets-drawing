"""Run a trusted drawing recipe or replay its portable history."""

import argparse
import json
import runpy
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import batch
import brush_library
import cleanup
import flat_guide
import ink_check
import ink_style
import light_guide
import merge
import objects
import paint_check
import points
import pose_refs
import stroke_check
from brush_presets import PRESETS
from drawing import MODES, Drawing
from export import SRGB, save_movie, save_psd
from PIL import Image, ImageOps
from render import Renderer


def read_source(path):
    if path.suffix == ".json":
        return Drawing.load(path)
    if path.suffix != ".py":
        raise ValueError("Expected a trusted .py recipe or a .json history")
    sys.path.insert(1, str(path.resolve().parent))
    art = runpy.run_path(str(path)).get("art")
    if not isinstance(art, Drawing):
        raise TypeError("Define art = Drawing(width, height) in the recipe")
    return art


def preview(art, args):
    strip = _trials(art, args)
    if not args.reference:
        return strip

    # The reference occupies one panel regardless of the number of trials.
    count = len(args.try_widths or args.try_brushes or ()) or (
        1 + len(args.try_blend or ()) + args.compare
    )
    width, height = strip.width // count, strip.height
    with Image.open(args.reference) as source:
        ref = ImageOps.exif_transpose(source)
        if args.reference_crop:
            ref = ref.crop(points.crop_box(ref.size, args.reference_crop))
        ref = ref.convert("RGBA")

    scale = min(width / ref.width, height / ref.height)
    size = tuple(max(1, round(n * scale)) for n in ref.size)
    ref = ref.resize(size, Image.Resampling.LANCZOS)
    panel = Image.new("RGBA", (width, height))
    panel.paste(ref, ((width - ref.width) // 2, (height - ref.height) // 2))
    result = Image.new("RGBA", (width + strip.width, height))
    result.paste(_appearance(panel, args))
    result.paste(strip, (width, 0))
    return result


def _trials(art, args):
    if args.try_brushes:
        if not any("pen_id" in e for e in art.events[: args.until]):
            raise ValueError("Brush trials require ink strokes recorded by batch")
        options, trial = args.try_brushes, ink_style.brush_trial
    elif args.try_widths:
        if not any("nominal_width" in e for e in art.events[: args.until]):
            raise ValueError(
                "No adjustable ink. Use ink_style and omit fixed width on trial strokes"
            )
        options, trial = args.try_widths, ink_style.trial
    else:
        return _preview(art, args)
    for i, option in enumerate(options):
        panel = _preview(trial(art, option), args)
        if i == 0:
            strip = Image.new("RGBA", (panel.width * len(options), panel.height))
        strip.paste(panel, (i * panel.width, 0))
    return strip


def _preview(art, args):
    if args.compare and args.until is None and not (args.hide or args.hide_folder):
        raise ValueError(
            "Specify --until, --hide or --hide-folder for the left side of the comparison"
        )
    renderer = Renderer(art, hidden=args.hide).advance(args.until)
    unknown = set(args.hide) - set(renderer.layers)
    if unknown:
        raise ValueError(f"Unknown layers: {sorted(unknown)}")
    for folder in args.hide_folder:
        prefix = tuple(folder.split("/"))
        names = [
            layer.name
            for layer in renderer.stack()
            if layer.folder[: len(prefix)] == prefix
        ]
        if not names:
            raise ValueError(f"Unknown folder: {folder}")
        renderer.hidden.update(names)
    image = transform(renderer.preview(), args)
    if args.try_blend:
        strip = Image.new(
            "RGBA", (image.width * (1 + len(args.try_blend)), image.height)
        )
        strip.paste(image)
        for i, (name, mode, value) in enumerate(args.try_blend, 1):
            if name not in renderer.layers:
                raise ValueError(f"Unknown layer: {name}")
            layer = renderer.layers[name]
            if (
                not layer.visible
                or name in renderer.hidden
                or (
                    layer.clip
                    and (
                        layer.clip in renderer.hidden
                        or not renderer.layers[layer.clip].visible
                        or renderer.layers[layer.clip].opacity == 0
                    )
                )
            ):
                raise ValueError(f"Cannot preview a hidden layer: {name}")
            # The override applies to this panel only, never to a history event.
            original = layer.mode, layer.opacity
            layer.mode, layer.opacity = mode, float(value)
            renderer.dirty = renderer.full
            strip.paste(transform(renderer.preview(), args), (image.width * i, 0))
            layer.mode, layer.opacity = original
        return strip
    if not args.compare:
        return image

    # Reuse the layer surfaces when advancing from the chosen checkpoint.
    renderer.hidden.clear()
    renderer.dirty = renderer.full
    after = transform(renderer.advance().preview(), args)
    pair = Image.new("RGBA", (2 * image.width, image.height))
    pair.paste(image)
    pair.paste(after, (image.width, 0))
    return pair


def transform(image, args):
    if args.crop:
        x, y, w, h = args.crop
        image = image.crop((x, y, x + w, y + h))
    image = _appearance(image, args)
    scale = args.zoom or 1
    if args.max_edge:
        scale = min(1, args.max_edge / max(image.size))
    if scale != 1:
        image = image.resize(
            tuple(max(1, round(n * scale)) for n in image.size),
            Image.Resampling.LANCZOS,
        )
    return image


def _appearance(image, args):
    if args.paper:
        bg = Image.new("RGBA", image.size, args.paper)
        image = Image.alpha_composite(bg, image)
    if args.gray:
        gray = ImageOps.grayscale(image).convert("RGBA")
        gray.putalpha(image.getchannel("A"))
        image = gray
    if args.mirror:
        image = ImageOps.mirror(image)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for action in ["info", "preview", "export", "timelapse"]:
        cmd = sub.add_parser(action)
        cmd.add_argument(
            "source", type=Path, help="trusted .py file or saved .json history"
        )
        if action != "info":
            cmd.add_argument(
                "-o",
                "--out",
                type=Path,
                required=True,
                help="output stem for export, file otherwise",
            )
        if action == "info":
            cmd.add_argument(
                "--layers",
                action="store_true",
                help="list layers in stacking order with blend, opacity and clipping",
            )
        if action == "preview":
            cmd.add_argument("--until", type=int, help="number of events to replay")
            cmd.add_argument("--hide", action="append", default=[])
            cmd.add_argument(
                "--hide-folder",
                action="append",
                default=[],
                help="temporarily hide a folder and its subfolders, repeatable",
            )
            cmd.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "W", "H"))
            cmd.add_argument(
                "--reference", type=Path, help="show a style reference on the left"
            )
            cmd.add_argument(
                "--reference-crop",
                type=int,
                nargs=4,
                metavar=("X", "Y", "W", "H"),
                help="crop the reference in its own upright pixel coordinates",
            )
            cmd.add_argument("--paper", help="temporary background color")
            comparison = cmd.add_mutually_exclusive_group()
            comparison.add_argument(
                "--try-brushes",
                nargs="+",
                choices=PRESETS,
                metavar="NAME",
                help="compare brush tips on batch ink with the same recorded pressure",
            )
            comparison.add_argument(
                "--try-widths",
                type=float,
                nargs="+",
                metavar="FACTOR",
                help="compare ink width multipliers in order without changing fixed sizes",
            )
            comparison.add_argument(
                "--try-blend",
                action="append",
                nargs=3,
                metavar=("LAYER", "MODE", "OPACITY"),
                help="append an independent trial to the original preview (repeatable)",
            )
            comparison.add_argument(
                "--compare",
                action="store_true",
                help="show the selected preview beside the full drawing",
            )
            cmd.add_argument("--gray", action="store_true")
            cmd.add_argument("--mirror", action="store_true")
            size = cmd.add_mutually_exclusive_group()
            size.add_argument("--zoom", type=float)
            size.add_argument("--max-edge", type=int)
        if action == "timelapse":
            cmd.add_argument(
                "--hide-guides",
                action="store_true",
                help="omit rough underlays and their holds from the movie only",
            )
            cmd.add_argument("--fps", type=int, default=12)
            cmd.add_argument("--max-edge", type=int, default=1920)
            cmd.add_argument(
                "--seconds",
                type=float,
                help="target seconds excluding intro and hold, extended to show every stroke",
            )
    objects.register(sub)
    merge.register(sub)
    pose_refs.register(sub)
    flat_guide.register(sub)
    light_guide.register(sub)
    points.register(sub)
    batch.register(sub)
    cleanup.register(sub)
    ink_check.register(sub)
    stroke_check.register(sub)
    paint_check.register(sub)
    brush_library.register(sub)
    args = parser.parse_args()
    if args.command == "brushes":
        return brush_library.show(args)
    if args.command == "preview":
        if args.reference_crop and not args.reference:
            parser.error("--reference-crop requires --reference")
        if args.reference and args.reference.resolve() == args.out.resolve():
            parser.error("Choose a preview output separate from --reference")
    if args.command == "compose":
        return objects.compose(args)
    if args.command == "sheet":
        return objects.sheet(args)
    if args.command == "merge":
        return merge.merge_file(args)
    if args.command == "pose-refs":
        return pose_refs.prepare(args)
    if args.command == "flat-guide":
        return flat_guide.prepare(args)
    if args.command == "light-guide":
        return light_guide.prepare(args)
    if args.command == "suggest":
        return points.suggest(args)
    if args.command == "ink-check":
        return ink_check.check(args)
    if args.command == "batch":
        return batch.batch(args)
    if args.command == "preview" and args.try_blend:
        for _, mode, value in args.try_blend:
            if mode not in MODES:
                parser.error(
                    f"Unknown blend mode {mode!r}. Choose from {', '.join(MODES)}"
                )
            try:
                valid = 0 <= float(value) <= 1
            except ValueError:
                valid = False
            if not valid:
                parser.error("--try-blend opacity must be a number between 0 and 1")
    art = read_source(args.source)
    if args.command == "stroke-check":
        return stroke_check.check(art, args)
    if args.command == "paint-check":
        return paint_check.check(art, args)
    if args.command in ("export", "timelapse"):
        report, _ = stroke_check.inspect(art)
        if report["issues"]:
            first = report["issues"][0]
            message = (
                f"Ink layer {first['layer']} at event {first['event']}: "
                f"{', '.join(first['reasons'])}. Use open batch strokes, trim at "
                "intersections and fill on a separate base. Run stroke-check for details."
            )
            if args.source.suffix == ".py":
                parser.error(message)
            # Keep saved histories replayable while repairing the recipe.
            print(f"Warning: {message}", file=sys.stderr)
    if args.command == "cleanup":
        return cleanup.cleanup(art, args)
    if args.command == "info" and args.layers:
        rows = [
            {
                "name": layer.name,
                "folder": "/".join(layer.folder),
                "mode": layer.mode,
                "opacity": layer.opacity,
                "clip": layer.clip,
                "visible": layer.visible,
                "mask": layer.mask_surface is not None,
            }
            for layer in Renderer(art).advance().stack()
        ]
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return
    if args.command == "info":
        names = merge.layer_names(art.events)
        print(
            json.dumps(
                {
                    "canvas": [art.width, art.height],
                    "events": len(art.events),
                    "stages": [
                        [i, e["name"]]
                        for i, e in enumerate(art.events)
                        if e["op"] == "stage"
                    ],
                    "marks": Counter(
                        names.get(e["layer"], e["layer"])
                        for e in art.events
                        if e["op"] in ("paint", "soften")
                    ),
                    "merges": [
                        [i, e["source"], e["layer"], e["priority"]]
                        for i, e in enumerate(art.events)
                        if e["op"] == "merge"
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder)
        if args.command == "export":
            renderer = Renderer(art).advance()
            renderer.preview().save(tmp / "art.png", icc_profile=SRGB)
            art.save(tmp / "art.json")
            save_psd(renderer, tmp / "art.psd")
            for ext in ("json", "png", "psd"):
                target = Path(f"{out}.{ext}")
                (tmp / f"art.{ext}").replace(target)
                print(target)
        else:
            ext = ".png" if args.command == "preview" else ".mp4"
            if out.suffix.lower() != ext:
                parser.error(f"{args.command} output must end in {ext}")
            file = tmp / out.name
            if args.command == "preview":
                preview(art, args).save(file, icc_profile=SRGB)
            else:
                w, h, count = save_movie(
                    art,
                    file,
                    fps=args.fps,
                    edge=args.max_edge,
                    seconds=args.seconds,
                    hide_guides=args.hide_guides,
                )
                print(f"{w}x{h}, {count} frames at {args.fps} fps")
            file.replace(out)
            print(out)


if __name__ == "__main__":
    main()
