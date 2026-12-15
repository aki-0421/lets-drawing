import json

import pytest
from batch import draw_plan
from drawing import Drawing
from export import save_psd, timeline
from main import main
from merge import Conflict
from PIL import Image, ImageDraw
from psd_tools import PSDImage
from render import Renderer


def call(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["main", *map(str, args)])
    main()


@pytest.fixture()
def plan(tmp_path, monkeypatch):
    rough = tmp_path / "rough.png"
    picture = Image.new("L", (160, 100), 255)
    ImageDraw.Draw(picture).line((15, 35, 135, 35), fill=0, width=3)
    picture.save(rough)
    call(
        monkeypatch, "suggest", rough, "--crop", 0, 0, 160, 100, "-o", tmp_path / "page"
    )
    return {
        "rough": "rough.png",
        "stage": "fringe",
        "pages": {"a": "page/points.json"},
        "finish": True,
        "defaults": {"width": 4, "pressure": None, "brush": "round"},
        "strokes": [
            {
                "id": "a",
                "layer": "ink",
                "priority": "existing",
                "points": [[10, 35], [100, 35]],
                "color": "#ff0000",
            },
            {
                "id": "b",
                "layer": "part",
                "priority": "new",
                "points": [[130, 35], [65, 35]],
                "color": "#0000ff",
            },
        ],
    }


def test_requires_each_decision_even_when_there_is_a_default(plan, tmp_path):
    plan["defaults"]["priority"] = "existing"
    del plan["strokes"][0]["priority"]
    with pytest.raises(ValueError, match="priority"):
        draw_plan(plan, tmp_path, allow_merge=True)


def test_dry_rejection_has_locations_but_no_render(plan, tmp_path, monkeypatch):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    out = tmp_path / "out"
    with pytest.raises(Conflict):
        call(monkeypatch, "batch", path, "-o", out)
    report = json.loads((out / "conflicts.json").read_text())
    assert report[0]["new"] == "b" and report[0]["existing"] == "a"
    assert not (out / "ink.png").exists() and not (out / "ink.json").exists()


@pytest.mark.parametrize(
    "priority,expected", [("new", (0, 0, 255, 255)), ("existing", (255, 0, 0, 255))]
)
def test_layer_and_pen_merge_apply_the_same_coverage(
    plan, tmp_path, priority, expected
):
    plan["strokes"][1]["priority"] = priority
    pen, report = draw_plan(plan, tmp_path, allow_merge=True)
    assert len(report["merged"]) == 1
    direct = Renderer(pen).advance().preview()
    assert direct.getpixel((85, 35)) == expected
    assert direct.getpixel((22, 35)) == (255, 0, 0, 255)
    assert direct.getpixel((110, 35)) == (0, 0, 255, 255)
    plan["merges"] = [{"from": "part", "into": "ink", "priority": priority}]
    art, report = draw_plan(plan, tmp_path)
    assert len(report["merged"]) == 1
    layer = Renderer(art).advance()
    assert direct.tobytes() == layer.preview().tobytes()
    file = tmp_path / "merged.json"
    art.save(file)
    restored = Drawing.load(file)
    assert Renderer(restored).advance().preview().tobytes() == direct.tobytes()
    with pytest.raises(KeyError):
        restored["part"]
    assert "merge" in [art.events[i - 1]["op"] for i in timeline(art.events)]
    psd = tmp_path / "ink.psd"
    save_psd(layer, psd)
    assert [l.name for l in PSDImage.open(psd).descendants() if not l.is_group()] == [
        "清書用下絵",
        "ink",
    ]


def test_shared_endpoint_and_t_are_not_duplicates(plan, tmp_path):
    plan["strokes"][1]["points"] = ["@a.end", [120, 77]]
    plan["strokes"].append(
        {
            "id": "t",
            "layer": "ink",
            "priority": "existing",
            "points": [[40, 35], [40, 76]],
        }
    )
    art, report = draw_plan(plan, tmp_path)
    assert report["merged"] == []
    assert art.anchors["a.end"] == art.anchors["b.start"]


def test_cli_merge_keeps_source_history_and_can_ink_again(plan, tmp_path, monkeypatch):
    plan["strokes"][1]["points"] = [[100, 35], [130, 75]]
    art, _ = draw_plan(plan, tmp_path)
    original = tmp_path / "before.json"
    art.save(original)
    saved = original.read_bytes()
    output = tmp_path / "after.json"
    call(
        monkeypatch,
        "merge",
        original,
        "--from",
        "part",
        "--into",
        "ink",
        "--priority",
        "new",
        "-o",
        output,
    )
    assert original.read_bytes() == saved
    art = Drawing.load(output)
    art.layer("fringe").stroke("M5 90H52", "#000", 2)
    assert Renderer(art).advance().preview().getpixel((30, 90)) == (0, 0, 0, 255)


def test_identical_reverse_is_not_painted_twice(plan, tmp_path):
    plan["strokes"][1].update(points=[[100, 35], [10, 35]], priority="existing")
    art, report = draw_plan(plan, tmp_path, allow_merge=True)
    r = Renderer(art).advance()
    assert report["merged"]
    assert r.layers["part"].image().toarray()[:, :, 3].max() == 0
    assert r.preview().getpixel((50, 35)) == (255, 0, 0, 255)


@pytest.mark.parametrize("priority", ["existing", "new"])
def test_join_no_alpha_seams_and_idempotent_layer_merge(plan, tmp_path, priority):
    from merge import InkMerge

    plan["strokes"][1]["priority"] = priority
    doc, _ = draw_plan(plan, tmp_path, allow_merge=True)
    before = Renderer(doc).advance().preview()
    assert min(before.getpixel((x, 35))[3] for x in range(11, 129)) == 255
    InkMerge(doc).layers("part", "ink", priority)
    assert Renderer(doc).advance().preview().tobytes() == before.tobytes()


def test_unresolved_crossing_rejected_and_prioritized_on_request(plan, tmp_path):
    plan["strokes"][1]["points"] = [[55, 10], [55, 70]]
    with pytest.raises(Conflict):
        draw_plan(plan, tmp_path)
    for priority, expected in [
        ("new", (0, 0, 255, 255)),
        ("existing", (255, 0, 0, 255)),
    ]:
        plan["strokes"][1]["priority"] = priority
        doc, _ = draw_plan(plan, tmp_path, allow_merge=True)
        r = Renderer(doc).advance()
        assert r.preview().getpixel((55, 35)) == expected
        assert r.preview().getpixel((55, 55)) == (0, 0, 255, 255)
        assert r.preview().getpixel((26, 35)) == (255, 0, 0, 255)


def test_later_batch_references_owner_after_folder_merge(tmp_path, plan):
    plan["strokes"][1].update(points=[[10, 70], [130, 70]], edge="cuff")
    plan.update(
        owners={"cuff": "part"},
        merges=[{"from": "part", "into": "ink", "priority": "new"}],
        finish=False,
    )
    art, _ = draw_plan(plan, tmp_path)
    art.save(tmp_path / "cuff.json")
    plan.update(
        base="cuff.json",
        merges=[],
        owners={"cuff": "ink"},
        strokes=[
            {
                "id": "arm",
                "layer": "behind",
                "priority": "existing",
                "points": [[80, 98], {"on": "b", "near": [80, 70]}],
            }
        ],
    )
    art, report = draw_plan(plan, tmp_path)
    assert report["fits"][0]["contacts"][0]["front"] == "ink"
    assert [l.name for l in Renderer(art).advance().stack()] == [
        "清書用下絵",
        "behind",
        "ink",
    ]


@pytest.mark.parametrize("priority", ["existing", "new"])
def test_single_destination_matches_layer_merge_including_antialias(
    plan, tmp_path, priority
):
    plan["defaults"].update(width=3.25, pressure=[0.37, 1, 0.68], opacity=0.73)
    plan["strokes"][0]["points"] = [[11, 35], [50, 16], [117, 52]]
    plan["strokes"][1].update(points=[[20, 60], [55, 35], [127, 16]], priority=priority)
    plan["merges"] = [{"from": "part", "into": "ink", "priority": priority}]
    layered, report = draw_plan(plan, tmp_path)
    assert report["merged"]
    plan["merges"] = []
    plan["strokes"][1]["layer"] = "ink"
    merged, report2 = draw_plan(plan, tmp_path, allow_merge=True)
    assert report["merged"] == report2["merged"]
    assert (
        Renderer(layered).advance().preview().tobytes()
        == Renderer(merged).advance().preview().tobytes()
    )
