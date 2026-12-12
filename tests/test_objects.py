import json

import pytest
from drawing import Drawing
from main import main
from PIL import Image, ImageDraw


def command(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["main", *map(str, args)])
    main()


@pytest.fixture()
def plan(tmp_path):
    d = Drawing(100, 80)
    d.layer("主線", folder="人物").fill("M30 10H70V70H30Z", "#ff0000")
    d.save(tmp_path / "character.json")
    sheet = Image.new("RGBA", (81, 40))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle((10, 15, 29, 24), fill="blue")
    draw.rectangle((55, 5, 64, 34), fill="green")
    sheet.save(tmp_path / "sheet.png")
    return {
        "character": "character.json",
        "families": [
            {
                "name": "葉",
                "sheet": "sheet.png",
                "grid": [2, 1],
                "objects": [
                    {
                        "name": "奥",
                        "plane": "background",
                        "cell": [0, 0],
                        "box": [10, 10, 60, 60],
                    },
                    {
                        "name": "手前",
                        "plane": "foreground",
                        "cell": [1, 0],
                        "box": [45, 10, 60, 60],
                    },
                ],
            }
        ],
    }


def prepare(monkeypatch, tmp_path, plan):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "placed"
    command(monkeypatch, "sheet", path, "-o", out)
    return json.loads((out / "layout.json").read_text(encoding="utf-8"))


def test_sheet_places_both_planes_in_character_coordinates(monkeypatch, tmp_path, plan):
    source = (tmp_path / "character.json").read_bytes()
    layout = prepare(monkeypatch, tmp_path, plan)
    out = tmp_path / "placed"
    assert (out / layout["character"]).resolve() == tmp_path / "character.json"
    assert (tmp_path / "character.json").read_bytes() == source
    assert [e["placed_xywh"] for e in layout["objects"]] == [
        [10, 25, 60, 30],
        [65, 10, 20, 60],
    ]
    assert Image.open(out / "001/sprite.png").size == (60, 30)
    assert Image.open(out / "002/guide.png").size == (100, 80)
    assert Image.open(out / "001/flat.png").getpixel((40, 38)) == (0, 0, 255, 255)
    assert Image.open(out / "001/guide.png").getpixel((40, 38))[3] == 0
    preview = Image.open(out / "placement.png")
    assert preview.getpixel((15, 40)) == (0, 0, 255, 255)
    assert preview.getpixel((55, 40)) == (255, 0, 0, 255)
    assert preview.getpixel((68, 40)) == (0, 128, 0, 255)
    assert preview.getpixel((1, 1))[3] == 0
    with pytest.raises(ValueError, match="new sheet"):
        prepare(monkeypatch, tmp_path, plan)


def test_manual_crop_rotation_and_clipped_placement(monkeypatch, tmp_path, plan):
    family = plan["families"][0]
    family["objects"] = [
        {
            "name": "風",
            "plane": "foreground",
            "crop": [0, 0, 40, 40],
            "box": [-5, 0, 20, 40],
            "rotate": 90,
            "flip": True,
        }
    ]
    prepare(monkeypatch, tmp_path, plan)
    assert Image.open(tmp_path / "placed/001/guide.png").getbbox() == (0, 0, 15, 40)


@pytest.mark.parametrize(
    "update,match",
    [
        ({"cell": [2, 0]}, "grid"),
        ({"plane": "unknown"}, "foreground"),
        ({"box": [100, 150, 20, 20]}, "Off-canvas"),
        ({"cell": [0, 0], "crop": [1, 2, 3, 4]}, "cell"),
    ],
)
def test_invalid_sheet_does_not_leave_partial_guides(
    monkeypatch, tmp_path, plan, update, match
):
    plan["families"][0]["objects"][1].update(update)
    with pytest.raises(ValueError, match=match):
        prepare(monkeypatch, tmp_path, plan)
    assert not (tmp_path / "placed").exists()


def draw_item(monkeypatch, out, item, color):
    folder = out / item["drawing"]
    guide = out / item["guide"]
    x, y, w, h = item["placed_xywh"]
    command(
        monkeypatch,
        "suggest",
        guide,
        "--crop",
        0,
        0,
        100,
        80,
        "--threshold",
        245,
        "--step",
        5,
        "-o",
        folder.parent / "points",
    )
    spec = {
        "rough": "guide.png",
        "pages": {"f": "points/points.json"},
        "stage": "outline",
        "finish": True,
        "strokes": [
            {
                "id": "a",
                "layer": "主線",
                "points": [[x, y], [x + w - 1, y]],
                "priority": "new",
                "color": color,
            }
        ],
    }
    plan = folder.parent / "ink-plan.json"
    plan.write_text(json.dumps(spec), encoding="utf-8")
    command(monkeypatch, "batch", plan, "-o", folder.parent / "ink")
    asset = Drawing.load(folder.parent / "ink/ink.json")
    asset.stage("base")
    flat = asset.layer("下地", below=asset["主線"], folder="塗り")
    flat.fill(f"M{x} {y}h{w}v{h}h{-w}Z", color)
    lit = asset.layer("ハイライト", clip=flat, mode="screen", opacity=0.4)
    lit.stroke(f"M{x} {y + 4} h{w}", "#ffdddd", 3)
    lit.mask(f"M{x} {y + 4}h4", 4)
    asset.save(folder)


def test_compose_preserves_character_stack_masks_and_timing(
    monkeypatch, tmp_path, plan
):
    from export import save_psd, timeline
    from psd_tools import PSDImage
    from render import Renderer

    # Reverse input order to verify the plane determines stacking and timing.
    plan["families"][0]["objects"].reverse()
    layout = prepare(monkeypatch, tmp_path, plan)
    out = tmp_path / "placed"
    for item in layout["objects"]:
        draw_item(
            monkeypatch,
            out,
            item,
            "#0000ff" if item["plane"] == "foreground" else "#00ff00",
        )
    path = tmp_path / "scene.json"
    command(monkeypatch, "compose", out / "layout.json", "-o", path)
    original = Drawing.load(tmp_path / "character.json")
    full = Drawing.load(path)
    assert full.events[: len(original.events)] == original.events
    assert set(full.anchors) == {
        f"{prefix}・a.{end}"
        for prefix in ("背景/葉/奥", "前景/葉/手前")
        for end in ("start", "end")
    }
    r = Renderer(full).advance(len(original.events))
    assert r.preview().tobytes() == Renderer(original).advance().preview().tobytes()
    im = r.advance().preview()
    assert im.getpixel((15, 40)) == (0, 255, 0, 255)
    assert im.getpixel((55, 40)) == (255, 0, 0, 255)
    assert im.getpixel((68, 40)) == (0, 0, 255, 255)
    assert im.getpixel((1, 1))[3] == 0
    assert len(timeline(full.events)) == len(timeline(original.events)) + sum(
        len(timeline(Drawing.load(out / i["drawing"]).events))
        for i in layout["objects"]
    )
    save_psd(r, tmp_path / "scene.psd")
    psd = PSDImage.open(tmp_path / "scene.psd")
    assert [item.name for item in psd] == ["背景", "人物", "前景"]
    assert sum(item.has_mask() and item.clipping for item in psd.descendants()) == 2
    assert [e["visible"] for e in full.events if e["op"] == "set"] == [False, False]
    assert len({e["pen_id"] for e in full.events if "pen_id" in e}) == 2
    # The combined JSON must be portable without the sprite sheet.
    (tmp_path / "sheet.png").unlink()
    assert Renderer(Drawing.load(path)).advance().preview().tobytes() == im.tobytes()


def test_compose_refuses_changed_and_unsuitable_inputs(monkeypatch, tmp_path, plan):
    layout = prepare(monkeypatch, tmp_path, plan)
    out = tmp_path / "placed"
    path = tmp_path / "combined.json"
    character = tmp_path / "character.json"

    def compose():
        command(monkeypatch, "compose", out / "layout.json", "-o", path)

    for item in layout["objects"]:
        drawing = Drawing(100, 80)
        drawing.layer("line").wash("#000")
        drawing.save(out / item["drawing"])
    with pytest.raises(ValueError, match="Wrong placement"):
        compose()
    character.write_bytes(character.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Character changed"):
        compose()
    assert not path.exists()


def test_merged_and_trimmed_object_preserves_its_own_pen_ids(
    monkeypatch, tmp_path, plan
):
    from render import Renderer

    plan["families"][0]["objects"] = plan["families"][0]["objects"][:1]
    layout = prepare(monkeypatch, tmp_path, plan)
    out = tmp_path / "placed"
    folder = out / "001"
    command(
        monkeypatch,
        "suggest",
        folder / "guide.png",
        "--crop",
        0,
        0,
        80,
        65,
        "-o",
        folder / "points",
    )
    data = {
        "rough": "guide.png",
        "pages": {"o": "points/points.json"},
        "stage": "葉",
        "finish": True,
        "defaults": {"width": 3, "pressure": None},
        "strokes": [
            {
                "id": "stem",
                "layer": "base",
                "points": [[20, 26], [20, 50]],
                "priority": "existing",
            },
            {
                "id": "cut",
                "layer": "tip",
                "points": [[12, 40], [27, 40]],
                "priority": "new",
                "trim": [{"back": "stem", "hide": "end"}],
            },
        ],
        "merges": [{"from": "tip", "into": "base", "priority": "new"}],
    }
    spec = folder / "plan.json"
    spec.write_text(json.dumps(data), encoding="utf8")
    command(monkeypatch, "batch", spec, "--merge", "-o", folder / "ink")
    (folder / "art.json").write_bytes((folder / "ink/ink.json").read_bytes())
    command(
        monkeypatch, "compose", out / "layout.json", "-o", tmp_path / "combined.json"
    )
    art = Drawing.load(tmp_path / "combined.json")
    r = Renderer(art)
    frame = next(i for i, e in enumerate(art.events) if e.get("trims"))
    assert r.advance(frame).preview().getpixel((20, 47))[3] > 200
    assert r.advance().preview().getpixel((20, 47))[3] == 0
    assert "背景/葉/奥・base" in r.layers and "背景/葉/奥・tip" not in r.layers
    assert art.anchors["背景/葉/奥・stem.end"] == [20, 40]
    assert len(layout["objects"]) == 1


def test_rejects_visible_guides_and_opaque_sheets(tmp_path, monkeypatch, plan):
    art = Drawing.load(tmp_path / "character.json")
    guide = art.layer("reference")
    guide._record(
        "guide",
        path="M10 12L30 48",
        guide_width=1,
        color="#111",
        opacity=1,
        blur=0,
        erase=False,
    )
    art.save(tmp_path / "character.json")
    with pytest.raises(ValueError, match="Hide"):
        prepare(monkeypatch, tmp_path, plan)
    guide.set(visible=False)
    art.save(tmp_path / "character.json")
    Image.new("RGB", (81, 40), "white").save(tmp_path / "sheet.png")
    with pytest.raises(ValueError, match="transparent"):
        prepare(monkeypatch, tmp_path, plan)


def test_prepare_requests_groups_by_family_after_character(monkeypatch, tmp_path, plan):
    from copy import deepcopy

    (tmp_path / "sheet.png").unlink()
    other = deepcopy(plan["families"][0])
    other.update(
        name="花", references=["flower.png"], sheet="flowers.png", brief="丸い花弁。"
    )
    other["objects"] = other["objects"][:1]
    other["objects"][0]["subject"] = "蕾"
    plan["families"].append(other)
    Image.new("RGB", (6, 8), "pink").save(tmp_path / "flower.png")
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf8")
    out = tmp_path / "inputs"
    command(monkeypatch, "sheet", path, "--prepare", "-o", out)
    requests = json.loads((out / "requests.json").read_text(encoding="utf-8"))
    assert [row["family"] for row in requests] == ["葉", "花"]
    assert all(row["input"]["transparent_background"] for row in requests)
    assert all("フラット" in row["input"]["prompt"] for row in requests)
    assert requests[0]["input"]["referenced_image_paths"] == [
        str(out / "character.png")
    ]
    assert requests[1]["input"]["referenced_image_paths"] == [
        str(out / "character.png"),
        str(tmp_path / "flower.png"),
    ]
    assert (
        "蕾" in requests[1]["input"]["prompt"]
        and "丸い花弁" in requests[1]["input"]["prompt"]
    )
    assert Image.open(out / "character.png").getpixel((1, 1))[3] == 0
    assert not (out / "layout.json").exists() and not (tmp_path / "sheet.png").exists()


def test_shared_cell_produces_one_subject_with_two_placement_hints(
    monkeypatch, tmp_path, plan
):
    for entry in plan["families"][0]["objects"]:
        entry.update(cell=[0, 0], subject="桜の花")
    path = tmp_path / "scene.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    out = tmp_path / "input"
    command(monkeypatch, "sheet", path, "--prepare", "-o", out)
    results = json.loads((out / "requests.json").read_text(encoding="utf-8"))
    assert len(results) == 1
    prompt = results[0]["input"]["prompt"]
    assert (
        prompt.count("桜の花") == 1
        and "背景の左上(10,10)" in prompt
        and "前景の左上(45,10)" in prompt
    )
