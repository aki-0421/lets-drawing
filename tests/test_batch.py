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
        "strokes": [{"priority": "new", "id": "a", "points": [*ids[:-1], "@tip"]}],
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
    assert ink.events[-1]["path"].count("M") == 1
    assert ink.events[-1]["path"].count("C") > 1
    assert ink.anchors["tip"] == ink.anchors["a.end"]
    plan.update(
        base="front/ink.json",
        stage="next",
        anchors={},
        finish=True,
        strokes=[
            {"priority": "new", "id": "b", "points": ["@a.start", [70, 58], "@tip"]}
        ],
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
            {
                "priority": "new",
                "id": "front",
                "layer": "cloth",
                "edge": "cuff",
                "points": cuff,
            },
            {
                "priority": "new",
                "id": "hidden",
                "layer": "skin",
                "edge": "cuff",
                "points": cuff,
            },
            {
                "priority": "new",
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


def test_cleanup_preserves_shared_foreground_and_single_cubic(tmp_path, monkeypatch):
    from cleanup import repair

    page(tmp_path, monkeypatch)
    plan = {
        "rough": "rough.png",
        "pages": {"a": "page/points.json"},
        "stage": "shoulder",
        "owners": {"sleeve": "cloth"},
        "strokes": [
            {
                "priority": "new",
                "id": "front",
                "layer": "cloth",
                "edge": "sleeve",
                "points": [[10, 30], [50, 40], [130, 30]],
            },
            {
                "priority": "new",
                "id": "detail",
                "layer": "cloth",
                "points": [[10, 54], [30, 59]],
            },
        ],
    }
    art, _ = draw_plan(plan, tmp_path)
    marks = [i for i, e in enumerate(art.events) if "pen_id" in e]
    with pytest.raises(ValueError, match="foreground"):
        repair(art, [{"kind": "duplicate", "stroke": marks[0]}], 4)
    repair(art, [{"kind": "duplicate", "stroke": marks[1]}], 4)
    assert "detail.end" not in art.anchors and "front.end" in art.anchors


def test_suggest_never_overwrites_rough(tmp_path, monkeypatch):
    page(tmp_path, monkeypatch)
    rough = tmp_path / "rough.png"
    original = rough.read_bytes()
    with pytest.raises(ValueError, match="original rough"):
        command(monkeypatch, "suggest", rough, "--crop", 8, 8, 130, 60, "-o", tmp_path)
    assert rough.read_bytes() == original


def test_fix_updates_free_end_without_introducing_a_second_stroke(
    tmp_path, monkeypatch
):
    from cleanup import repair

    page(tmp_path, monkeypatch)
    plan = {
        "rough": "rough.png",
        "pages": {"a": "page/points.json"},
        "stage": "hair",
        "strokes": [
            {
                "priority": "new",
                "id": "lock",
                "layer": "hair",
                "points": [[10, 50], [30, 40], [60, 68]],
            }
        ],
    }
    art, _ = draw_plan(plan, tmp_path)
    last = len(art.events) - 1
    repair(art, [{"kind": "gap", "at": [60, 68], "to": [63, 70], "stroke": last}], 4)
    assert len(art.events) == last + 1
    assert art.anchors["lock.end"] == [63, 70] and art.anchors["lock.start"] == [10, 50]
    assert art.events[-1]["path"].count("C") == 1
    assert art.events[-1]["path"].endswith("63.000,70.000")


def test_trim_on_front_pen_up_keeps_other_ink_and_original_history(
    tmp_path, monkeypatch
):
    from render import Renderer, rgba

    page(tmp_path, monkeypatch)
    plan = {
        "rough": "rough.png",
        "pages": {"s": "page/points.json"},
        "stage": "arm",
        "defaults": {"width": 3, "brush": "round"},
        "strokes": [
            {
                "priority": "new",
                "id": "arm",
                "layer": "skin",
                "points": [[50, 4], [50, 100]],
                "pressure": None,
            },
            {
                "priority": "new",
                "id": "other",
                "layer": "skin",
                "points": [[30, 85], [80, 85]],
                "pressure": None,
            },
            {
                "priority": "new",
                "id": "sleeve",
                "layer": "cloth",
                "points": [[0, 60], [110, 60]],
                "pressure": None,
                "trim": [{"back": "arm", "hide": "end"}],
            },
        ],
        "finish": True,
    }
    art, r = draw_plan(plan, tmp_path, allow_merge=True)
    assert art.anchors["arm.end"] == [50, 60]
    assert len(r["fits"][-1]["trims"]) == 1
    before = next(i for i, e in enumerate(art.events) if e.get("pen_id") == "sleeve")
    renderer = Renderer(art, hidden=["清書用下絵"]).advance(before)
    assert renderer.preview().getpixel((50, 75))[3] > 225
    assert rgba(renderer.in_progress(0.5)).getpixel((50, 75))[3] > 225
    im = renderer.advance().preview()
    assert im.getpixel((50, 75))[3] == 0
    assert im.getpixel((50, 85))[3] > 225
    assert im.getpixel((50, 59))[3] > 225
    assert im.getpixel((50, 60))[3] > 225
    art.save(tmp_path / "trimmed.json")
    assert (
        im.tobytes()
        == Renderer(Drawing.load(tmp_path / "trimmed.json"))
        .advance()
        .preview()
        .tobytes()
    )


def test_middle_trim_between_two_front_strokes_is_one_original_action(
    tmp_path, monkeypatch
):
    from render import Renderer

    page(tmp_path, monkeypatch)
    plan = {
        "rough": "rough.png",
        "pages": {"s": "page/points.json"},
        "stage": "hand",
        "defaults": {"brush": "round"},
        "finish": True,
        "strokes": [
            {
                "priority": "new",
                "id": "fruit",
                "layer": "ink",
                "points": [[10, 40], [70, 50], [130, 40]],
            },
            {
                "priority": "new",
                "id": "left",
                "layer": "ink",
                "points": [[40, 30], [40, 80]],
            },
            {
                "priority": "new",
                "id": "right",
                "layer": "ink",
                "points": [[100, 30], [100, 80]],
                "trim": [{"back": "fruit", "hide": "between", "with": "left"}],
            },
        ],
    }
    art, r = draw_plan(plan, tmp_path, allow_merge=True)
    cut = r["fits"][-1]["trims"][0]
    assert len(cut["joins"]) == 2
    assert len(cut["visible"]) == 2
    assert len([e for e in art.events if "width" in e]) == 3
    im = Renderer(art).advance().preview()
    assert im.getpixel((70, 50))[3] == 0
    assert im.getpixel((20, 43))[3] > 0
    assert im.getpixel((120, 43))[3] > 0


def test_trim_across_batches_keeps_multiple_visible_portions(tmp_path, monkeypatch):
    from render import Renderer

    page(tmp_path, monkeypatch)
    plan = {
        "rough": "rough.png",
        "pages": {"a": "page/points.json"},
        "stage": "back",
        "defaults": {
            "layer": "ink",
            "width": 4,
            "pressure": [0.5, 1, 0.5],
            "brush": "round",
        },
        "strokes": [{"priority": "new", "id": "rear", "points": [[5, 50], [155, 50]]}],
    }
    art, _ = draw_plan(plan, tmp_path)
    art.save(tmp_path / "rear.json")
    plan.update(
        base="rear.json",
        stage="front",
        finish=True,
        strokes=[
            {
                "priority": "new",
                "id": f"arc{i}",
                "points": [[x, 65], [x + 16, 35], [x + 32, 65]],
                "trim": [{"back": "rear", "hide": "between"}],
            }
            for i, x in enumerate((20, 90))
        ],
    )
    result, report = draw_plan(plan, tmp_path)
    assert len(report["fits"][-1]["trims"][0]["visible"]) == 3
    r = Renderer(result).advance()
    im = r.preview()
    assert all(im.getpixel((x, 50))[3] == 0 for x in (36, 106))
    assert all(im.getpixel((x, 50))[3] > 150 for x in (14, 64, 144))
    plan["strokes"][0]["points"] = [[10, 85], [140, 87]]
    with pytest.raises(ValueError, match="crossings"):
        draw_plan(plan, tmp_path)


def test_loop_fails_before_writing_any_batch_output(tmp_path, monkeypatch):
    import numpy as np
    from bezier import evaluate

    page(tmp_path, monkeypatch)
    c = np.array([(15, 5), (160, 150), (-50, 150), (80, 5)])
    plan = {
        "rough": "rough.png",
        "pages": {"a": "page/points.json"},
        "stage": "reject",
        "strokes": [
            {
                "priority": "new",
                "id": "loop",
                "layer": "ink",
                "points": evaluate(c, np.linspace(0, 1, 21)).tolist(),
            }
        ],
    }
    spec = tmp_path / "bad.json"
    spec.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="Stroke loop: Loop"):
        command(monkeypatch, "batch", spec, "-o", tmp_path / "reject")
    assert not (tmp_path / "reject/ink.json").exists()


def test_fill_follows_open_arcs_without_drawing_a_loop_or_edge(tmp_path, monkeypatch):
    from render import Renderer

    page(tmp_path, monkeypatch)
    plan = {
        "rough": "rough.png",
        "pages": {"a": "page/points.json"},
        "stage": "strand",
        "finish": True,
        "defaults": {"layer": "hair"},
        "strokes": [
            {"priority": "new", "id": "a", "points": [[15, 40], [60, 20], [110, 40]]},
            {"priority": "new", "id": "b", "points": ["@a.start", [60, 60], "@a.end"]},
            {"priority": "new", "id": "c", "points": [[15, 40], [80, 88], [110, 72]]},
        ],
    }
    art, _ = draw_plan(plan, tmp_path)
    flat = art.layer("flat", below=art["hair"])
    flat.fill_contour(["a", "b"], "#ff8899")
    path = art.events[-1]["path"]
    assert "L" not in path and path.count("C") == 2
    im = Renderer(art, hidden=["hair"]).advance().preview()
    assert im.getpixel((60, 40)) == (255, 136, 153, 255)
    assert im.getpixel((50, 15))[3] == 0
    with pytest.raises(ValueError, match="do not meet"):
        flat.fill_contour(["a", "c"], "#fff")
