import json

import pytest
from batch import draw_plan
from drawing import Drawing
from main import main
from PIL import Image, ImageDraw


def command(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["main", *map(str, args)])
    main()


def page(tmp_path, monkeypatch):
    rough = tmp_path / "rough.png"
    im = Image.new("L", (160, 120), 255)
    pen = ImageDraw.Draw(im)
    pen.line([(10, 28), (50, 37), (80, 42), (130, 28)], fill=0, width=2)
    pen.line([(25, 88), (112, 107)], fill=0, width=2)
    im.save(rough)
    command(
        monkeypatch,
        "suggest",
        rough,
        "--crop",
        4,
        10,
        142,
        46,
        "--step",
        10,
        "-o",
        tmp_path / "page",
    )
    data = json.loads((tmp_path / "page/points.json").read_text())
    assert Image.open(tmp_path / "page/points.png").size == (426, 138)
    assert all(4 <= x < 146 and 10 <= y < 56 for x, y in data["points"].values())
    return data


def test_point_review_and_cross_batch_anchors(tmp_path, monkeypatch):
    data = page(tmp_path, monkeypatch)
    ids = sorted(data["points"], key=lambda k: data["points"][k][0])
    plan = {
        "rough": "rough.png",
        "pages": {"hair": "page/points.json"},
        "anchors": {"tip": ids[-1]},
        "stage": "front",
        "defaults": {"layer": "fringe"},
        "strokes": [{"id": "a", "points": [*ids[:-1], "@tip"]}],
    }
    spec = tmp_path / "batch.json"
    spec.write_text(json.dumps(plan))
    command(
        monkeypatch, "batch", spec, "-o", tmp_path / "front", "--crop", 4, 10, 142, 46
    )
    for f in [
        "ink.json",
        "fit.json",
        "anchors.json",
        "overlay.png",
        "ink.png",
        "anchors.png",
    ]:
        assert (tmp_path / "front" / f).exists()
    path = tmp_path / "front/ink.json"
    ink = Drawing.load(path)
    assert [e["op"] for e in ink.events].count("paint") == 1
    assert ink.events[-1]["path"].count("C") == 1
    assert ink.anchors["tip"] == ink.anchors["a.end"]
    plan.update(
        base="front/ink.json",
        stage="next",
        anchors={},
        finish=True,
        strokes=[{"id": "b", "points": ["@a.start", [70, 58], "@tip"]}],
    )
    spec.write_text(json.dumps(plan))
    command(monkeypatch, "batch", spec, "-o", tmp_path / "second")
    new = Drawing.load(tmp_path / "second/ink.json")
    assert new.anchors["a.end"] == new.anchors["b.end"]
    assert new.anchors["a.start"] == new.anchors["b.start"]
    assert new.events[-1]["visible"] is False
    assert new.events[-2]["path"].count("M") == new.events[-2]["path"].count("C") == 1
    with pytest.raises(ValueError, match="new output"):
        command(monkeypatch, "batch", spec, "-o", tmp_path / "front")
    Image.new("L", (160, 120), 254).save(tmp_path / "rough.png")
    with pytest.raises(ValueError, match="source"):
        draw_plan(plan, tmp_path)


def test_foreground_owns_contour_and_rear_stroke_stops_exactly_on_curve(
    tmp_path, monkeypatch
):
    page(tmp_path, monkeypatch)
    cuff = [[10, 30], [70, 45], [130, 30]]
    plan = {
        "rough": "rough.png",
        "pages": {"sleeve": "page/points.json"},
        "stage": "sleeve",
        "owners": {"cuff": "cloth"},
        "strokes": [
            {"id": "front", "layer": "cloth", "edge": "cuff", "points": cuff},
            {"id": "hidden", "layer": "skin", "edge": "cuff", "points": cuff},
            {
                "id": "arm",
                "layer": "skin",
                "points": [[70, 100], [70, 72], {"on": "front", "near": [70, 48]}],
            },
        ],
    }
    art, report = draw_plan(plan, tmp_path)
    assert report["occluded"] == [{"id": "hidden", "edge": "cuff", "owner": "cloth"}]
    assert art.anchors["arm.end"] == [70, 45]
    assert len([e for e in art.events if e["op"] == "paint"]) == 2
    assert art.events[-2]["below"] == "cloth"
    plan["strokes"][-1]["points"][-1]["near"] = [0, 115]
    with pytest.raises(ValueError, match="too far"):
        draw_plan(plan, tmp_path)
