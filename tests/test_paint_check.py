"""Paint diagnostics isolate masked coverage, independent of pigment and blend."""

import json
import sys

import pytest
from drawing import Drawing, linear
from main import main
from PIL import Image
from render import Renderer


def _check(monkeypatch, source, out, *args):
    monkeypatch.setattr(
        sys, "argv", ["main", "paint-check", str(source), "-o", str(out), *args]
    )
    main()
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


def test_sheet_isolates_masks_clipping_and_visible_ink(tmp_path, monkeypatch):
    art = Drawing(150, 90)
    skin = art.layer("額", folder="ベタ/肌")
    skin.fill("M20 20H130V84H20Z", "#cc9988")
    hair = art.layer("前髪", folder="ベタ/髪")
    hair.fill("M70 10H90V80H70Z", "#663355")
    shadow = art.layer(
        "投影",
        folder="影/肌",
        mask_from=skin,
        mask_exclude=[hair],
        mode="multiply",
        opacity=0.5,
    )
    shadow.fill("M5 10H140V54H5Z", "#ff00cc")
    shadow.mask("M30 30H50V42H30Z")
    shadow.soften("M94 54H120", 14, sigma=3)
    art.layer("隠した影", folder="影", visible=False).wash("#333")
    light = art.layer("艶", folder="光/髪", mask_from=hair, mode="screen")
    light.stroke("M60 30H100", linear((60, 30), (100, 30), "#111", "#012"), 8)
    art.layer("艶の色", clip=light).wash("#fff")
    art.layer("消した光", folder="光", opacity=0).wash("#fff")
    art.layer("対象外", folder="影絵").stroke("M56 22V50", "#442211", 2)
    ink = art.layer("線", folder="線画/髪")
    ink.stroke("M70 10V80", "#000", 4, brush="round")
    art.layer("色トレス", clip=ink).wash("#566688")

    source = tmp_path / "art.json"
    art.save(source)
    before = source.read_bytes()
    out = tmp_path / "review"
    report = _check(monkeypatch, source, out, "--crop", "10", "5", "120", "80")
    assert source.read_bytes() == before
    assert report["hidden_ink"] == ["線"]
    assert report["shadows"] == [
        {
            "layer": "投影",
            "folder": "影/肌",
            "mask_from": "額",
            "marks": {"fill": 1, "mask_cut": 1, "soften": 1},
        }
    ]
    assert [r["marks"] for r in report["lights"]] == [{"stroke": 1, "gradient": 1}]
    with Image.open(out / "review.png") as page:
        assert page.size == (240, 208)

        def pixel(col, row, x, y):
            return page.getpixel((col * 120 + x - 10, row * 104 + 24 + y - 5))

        for x in (15, 35, 80):
            assert pixel(0, 0, x, 32) == (255, 255, 255)
        assert pixel(0, 0, 60, 32) == (127, 127, 127)
        assert 128 < pixel(0, 0, 110, 55)[0] < 255
        assert pixel(1, 0, 80, 30) == (255, 255, 255)
        assert pixel(1, 0, 68, 30) == (0, 0, 0)
        assert pixel(0, 1, 70, 64) == (102, 51, 85)
        assert pixel(1, 1, 70, 64) == (86, 102, 136)
        assert pixel(0, 1, 56, 40) == pixel(1, 1, 56, 40)
        assert (
            pixel(1, 1, 56, 40)
            == Renderer(art).advance().preview().getpixel((56, 40))[:3]
        )


def test_custom_folder_and_shadow_only_checkpoint(tmp_path, monkeypatch):
    source = tmp_path / "work.py"
    source.write_text(
        "from drawing import Drawing\nart = Drawing(100, 80)\n"
        'art.layer("cloth", folder="tone/sleeve").wash("#333")\n'
    )
    with pytest.raises(ValueError, match="No visible"):
        _check(monkeypatch, source, tmp_path)
    with pytest.raises(ValueError, match="Unknown folder"):
        _check(monkeypatch, source, tmp_path, "--shadow-folder", "tone/arm")
    assert not (tmp_path / "report.json").exists()
    result = _check(
        monkeypatch,
        source,
        tmp_path,
        "--shadow-folder",
        "tone/sleeve",
        "--max-edge",
        "50",
    )
    assert result["shadows"][0]["layer"] == "cloth"
    assert result["lights"] == result["hidden_ink"] == []
    with Image.open(tmp_path / "review.png") as page:
        assert page.size == (100, 128)


def test_rejects_collision_with_history(tmp_path, monkeypatch):
    source = tmp_path / "report.json"
    Drawing(60, 60).save(source)
    before = source.read_bytes()
    with pytest.raises(ValueError, match="separate output"):
        _check(monkeypatch, source, tmp_path)
    assert source.read_bytes() == before
