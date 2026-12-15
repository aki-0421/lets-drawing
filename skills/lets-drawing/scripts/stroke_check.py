"""Review the recorded ink in pen order, independently of the PSD stack."""

import json
from collections import Counter
from pathlib import Path

from brush import centerline
from ink_timeline import pen_previews
from PIL import Image, ImageDraw
from render import Renderer


def _closed(path):
    if "z" in path.lower():
        return True
    curve = centerline({"path": path})
    return curve.getPoint(0) == curve.getPoint(curve.countPoints() - 1)


def inspect(art, extra=()):
    layers = {e["layer"]: e for e in art.events if e["op"] == "layer"}
    unknown = set(extra) - layers.keys()
    if unknown:
        raise ValueError(f"Unknown ink layers: {sorted(unknown)}")
    inks = set(extra) | {e["layer"] for e in art.events if "pen_id" in e}
    folders = {name: (e.get("folder") or "").split("/") for name, e in layers.items()}
    inks.update(name for name in layers if name == "線画" or "線画" in folders[name])
    # Color tracing and edits to a mask do not define the contour.
    marks = [
        (i, e)
        for i, e in enumerate(art.events)
        if e["op"] == "paint"
        and not e.get("on_mask")
        and not layers[e["layer"]]["clip"]
    ]
    flats = {
        e["path"]
        for _, e in marks
        if "ベタ" in folders[e["layer"]]
        and "path" in e
        and "width" not in e
        and not e["erase"]
    }
    steps, issues = [], []
    tracked = 0
    for i, mark in marks:
        name = mark["layer"]
        if name not in inks:
            continue
        reasons = []
        if mark["erase"]:
            if "width" not in mark:
                reasons.append("silhouette_erase")
        elif "width" not in mark:
            reasons.append("filled_ink")
        else:
            steps.append(i + 1)
            if _closed(mark["path"]):
                reasons.append("closed_stroke")
            if mark["path"] in flats:
                reasons.append("reused_flat")
            if mark.get("pen_id") and mark.get("motion"):
                tracked += 1
            elif art.rough_id:
                reasons.append("missing_motion")
        if reasons:
            issues.append({"event": i, "layer": name, "reasons": reasons})
    return {
        "passed": bool(steps) and not issues,
        "strokes": len(steps),
        "tracked": tracked,
        "counts": Counter(r for row in issues for r in row["reasons"]),
        "issues": issues,
    }, steps


def _sheet(art, steps):
    # Sample early marks as well as later passes. Keep the original event indices
    # so that trims, joins and changes of layer happen at the recorded pen lift.
    n = len(steps)
    samples = [1, 4, 12] + [round(n * j / 5) for j in range(1, 6)]
    counts = sorted({i for i in samples if 0 < i <= n})
    guides = {e["layer"] for e in art.events if e["op"] == "guide"}
    renderer = Renderer(art, min(1, 480 / max(art.width, art.height)), hidden=guides)
    renderer.pen_previews = pen_previews(art.events, renderer.scale)
    w, h = max(90, renderer.width + 8), renderer.height + 28
    cols = min(4, len(counts))
    page = Image.new(
        "RGB", (cols * w, ((len(counts) + cols - 1) // cols) * h), "#e2e6ec"
    )
    labels = ImageDraw.Draw(page)
    checkpoints = []
    for j, count in enumerate(counts):
        end = steps[count - 1]
        checkpoints.append({"stroke": count, "until": end})
        image = renderer.advance(end).preview()
        x, y = j % cols * w + 4, j // cols * h + 4
        labels.rectangle((x, y, x + image.width - 1, y + image.height - 1), "white")
        page.paste(image, (x, y), image)
        labels.text((x, y + image.height + 2), f"{count} / {n}", "#283442")
    return page, checkpoints


def check(art, args):
    out = args.out
    report, steps = inspect(art, args.ink)
    if not steps and not report["issues"]:
        raise ValueError("No ink strokes found. Specify the contour layer with --ink")
    if args.source.resolve() in {
        (out / n).resolve() for n in ("report.json", "progress.png")
    }:
        raise ValueError("Choose a separate output folder for the stroke check")
    out.mkdir(parents=True, exist_ok=True)
    if steps:
        page, report["checkpoints"] = _sheet(art, steps)
        page.save(out / "progress.png")
    (out / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"{report['strokes']} strokes, {report['tracked']} with motion. {out / 'report.json'}"
    )
    if not report["passed"]:
        raise SystemExit(f"Review the ink strokes: {dict(report['counts'])}")


def register(sub):
    cmd = sub.add_parser(
        "stroke-check", help="review ink order and detect stamped contours"
    )
    cmd.add_argument("source", type=Path)
    cmd.add_argument(
        "--ink", action="append", default=[], help="additional ink layer to check"
    )
    cmd.add_argument("-o", "--out", type=Path, required=True)
