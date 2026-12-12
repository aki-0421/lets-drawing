import argparse
import json

import pytest
from cleanup import cleanup, register
from drawing import Drawing
from PIL import Image
from regions import Regions


def run(d, tmp_path, *args):
    p = argparse.ArgumentParser()
    register(p.add_subparsers())
    source = tmp_path / "ink.json"
    d.save(source)
    cli = p.parse_args(
        ["cleanup", str(source), "--ink", "線", "-o", str(tmp_path / "inspect"), *args]
    )
    cleanup(Drawing.load(source), cli)
    return json.loads(
        (cli.out / ("after.json" if cli.fix else "report.json")).read_text()
    )


def test_close_gap_and_keep_original_and_intentional_open_lines(tmp_path):
    d = Drawing(120, 100)
    ink = d.layer("線")
    ink.stroke("M19 20H100V80H15V20", "#2c1742", 2)
    ink.stroke("M25 25L28 39", "#222", 1)
    seeds = tmp_path / "seeds.json"
    seeds.write_text(json.dumps({"外": [[4, 4]], "中": [[44, 44]]}))
    args = ["--seeds", str(seeds)]
    report = run(d, tmp_path, *args)
    assert report["counts"]["leak"] == 1
    gap = next(i for i in report["issues"] if i["kind"] == "gap")
    after = run(d, tmp_path, *args, "--fix", str(gap["id"]))
    assert "leak" not in after["counts"]
    assert (tmp_path / "inspect/after.png").exists()
    with Image.open(tmp_path / "inspect/changes.png") as pair:
        assert pair.size == (460, 188)
        # Inspect the upper opening, not a label in the contact sheet.
        x, y = map(round, gap["at"])
        column, row = 116 + 2 * (17 - x), 103 + 2 * (20 - y)
        assert pair.getpixel((column, row)) > pair.getpixel((column + 228, row))
    assert (tmp_path / "inspect/report-regions.png").exists()
    clean = Drawing.load(tmp_path / "inspect/clean.json")
    assert len(clean.events) == len(d.events) + 1
    assert clean.events[-1] == d.events[-1]
    assert Regions(d, [ink], close=0).at(44, 44) == Regions(d, [ink], close=0).at(4, 4)
    assert Regions(clean, [clean["線"]], close=0).at(44, 44) != Regions(
        clean, [clean["線"]], close=0
    ).at(4, 4)


def test_duplicate_at_reverse_direction_and_stale_review(tmp_path):
    d = Drawing(90, 60)
    ink = d.layer("線")
    ink.stroke("M7 20 H76", "#222", 2)
    ink.stroke("M36 21 H16", "#222", 2)
    ink.stroke("M26 8 V36", "#222", 2)
    report = run(d, tmp_path)
    assert report["counts"]["duplicate"] == 1
    selection = str(next(i["id"] for i in report["issues"] if i["kind"] == "duplicate"))
    assert "duplicate" not in run(d, tmp_path, "--fix", selection)["counts"]
    clean = Drawing.load(tmp_path / "inspect/clean.json")
    assert clean.events == [d.events[0], d.events[1], d.events[3]]
    ink.stroke("M50 30 L52 40", "#000", 1)
    with pytest.raises(ValueError, match="Stale"):
        run(d, tmp_path, "--fix", selection)


def test_cleanup_stabilizes_shaky_line_keeps_pressure_and_pen_order(tmp_path):
    d = Drawing(128, 40)
    pen = d.layer("線")
    path = "M5 20" + "".join(f"L{i * 4 + 5} {20 + (-1) ** i * 2}" for i in range(1, 29))
    pen.stroke(path, "#051525", 2, pressure=[0.1, 1, 0.1])
    report = run(d, tmp_path)
    selection = str(next(i["id"] for i in report["issues"] if i["kind"] == "jitter"))
    after = run(d, tmp_path, "--fix", selection)
    assert "jitter" not in after["counts"]
    clean = Drawing.load(tmp_path / "inspect/clean.json")
    assert len(clean.events) == 2
    assert clean.events[-1]["pressure"] == [0.1, 1, 0.1]
    assert "C" in clean.events[-1]["path"]


def test_detect_offset_echo_but_not_crossing_or_adjacent_tip(tmp_path):
    art = Drawing(180, 130)
    pen = art.layer("線")
    pen.stroke("M10 48 Q90 20 170 48", "#321", 2)
    pen.stroke("M68 40 Q90 38 108 40", "#321", 2)
    pen.stroke("M87 19V62", "#321", 2)
    pen.stroke("M171 48L178 50", "#321", 2)
    pen.stroke("M70 55H103", "#321", 2)
    matches = [
        i["stroke"] for i in run(art, tmp_path)["issues"] if i["kind"] == "duplicate"
    ]
    assert matches == [2]


def test_hidden_boundaries_close_regions_without_flagging_duplicate_ink(tmp_path):
    d = Drawing(100, 70)
    ink = d.layer("線")
    ink.stroke("M10 10H90V60H10Z", "#422", 2)
    separator = d.layer("boundary")
    separator.stroke("M45 10V60", "#111", 2)
    separator.stroke("M15 11H33", "#111", 2)
    separator.set(visible=False)
    points = tmp_path / "parts.json"
    points.write_text(json.dumps({"a": [[20, 32]], "b": [[63, 32]]}))
    report = run(d, tmp_path, "--ink", "boundary", "--seeds", str(points))
    assert report["boundary_only"] == ["boundary"]
    assert "leak" not in report["counts"] and "duplicate" not in report["counts"]
    assert "leak" in run(d, tmp_path, "--seeds", str(points))["counts"]
