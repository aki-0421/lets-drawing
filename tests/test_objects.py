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
