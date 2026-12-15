"""Brush catalog and read-only preview trials."""

import json
import sys

import pytest
from batch import draw_plan
from brush_presets import PRESETS
from drawing import Drawing
from main import main
from PIL import Image
from render import Renderer
from test_junctions import tip_plan


def command(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["main", *map(str, args)])
    main()


def test_brush_names_and_ordered_swatches(tmp_path, monkeypatch, capsys):
    command(monkeypatch, "brushes", "--json")
    rows = json.loads(capsys.readouterr().out)
    assert [r["brush"] for r in rows] == list(PRESETS)
    assert [r["brush"] for r in rows if r["default_ink"]] == ["real_g_pen"]
    assert all(r["label"] and r["use"] for r in rows)
    path = tmp_path / "library/sample.png"
    command(monkeypatch, "brushes", "--only", "pencil", "g_pen", "-o", path)
    names = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    assert names == ["pencil", "g_pen"]
    with Image.open(path) as samples:
        assert samples.width > samples.height
        assert samples.convert("L").getextrema()[0] < 120
    with pytest.raises(SystemExit):
        command(monkeypatch, "brushes", "--only", "misspelled")


def test_brush_trial_keeps_pressure_paint_and_reference(tmp_path, monkeypatch):
    plan = tip_plan(tmp_path, [[14, 42], [152, 42]], [[14, 80], [152, 80]])
    plan["defaults"].update(width=8, pressure=[0.15, 1, 0.35])
    source = tmp_path / "ink.json"
    art, _ = draw_plan(plan, tmp_path)
    art.layer("仕上げ").stroke("M12 104H166", "#556677", 6, brush="hard_pencil")
    art.save(source)
    before = source.read_bytes()
    ref = tmp_path / "reference.png"
    Image.new("RGB", (180, 130), "#cccccc").save(ref)
    names = ["round", "real_g_pen", "pencil", "calligraphy"]
    out = tmp_path / "trials.png"
    command(
        monkeypatch,
        "preview",
        source,
        "--reference",
        ref,
        "--try-brushes",
        *names,
        "-o",
        out,
    )
    with Image.open(out) as strip:
        assert strip.size == (180 * (len(names) + 1), 130)
        assert strip.getpixel((4, 5)) == (204, 204, 204, 255)
        for i, name in enumerate(names, 1):
            plan["defaults"]["brush"] = name
            actual, _ = draw_plan(plan, tmp_path)
            actual.layer("仕上げ").stroke(
                "M12 104H166", "#556677", 6, brush="hard_pencil"
            )
            panel = strip.crop((180 * i, 0, 180 * (i + 1), 130))
            assert panel.tobytes() == Renderer(actual).advance().preview().tobytes()
    assert before == source.read_bytes()


def test_trials_require_batch_ink_in_the_visible_history(tmp_path, monkeypatch):
    art = Drawing(60, 80)
    art.layer("影").stroke("M30 20V60", "#aa7777", 6)
    source = tmp_path / "paint.json"
    art.save(source)
    with pytest.raises(ValueError, match="batch"):
        command(
            monkeypatch,
            "preview",
            source,
            "--try-brushes",
            "pencil",
            "-o",
            tmp_path / "empty.png",
        )
