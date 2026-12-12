import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from psd_tools import PSDImage
from psd_tools.constants import Resource

SCRIPT = Path(__file__).resolve().parents[1] / "skills/lets-drawing/scripts/main.py"


def test_recipe_export_and_filtered_history_preview(tmp_path):
    source = tmp_path / "test file.py"
    source.write_text(
        """from drawing import Drawing
art = Drawing(20,24)
art.layer("bg").wash("#ffffff")
art.stage("paint")
art.layer("red").wash("#ff0000")
""",
        encoding="utf-8",
    )

    def run(*args):
        subprocess.run([sys.executable, SCRIPT, *args], cwd=tmp_path, check=True)

    run("export", source, "-o", "v1.0/picture")
    psd = PSDImage.open(tmp_path / "v1.0/picture.psd")
    with Image.open(tmp_path / "v1.0/picture.png") as png:
        assert (
            psd.image_resources.get_data(Resource.ICC_PROFILE)
            == png.info["icc_profile"]
        )
    run(
        "preview",
        "v1.0/picture.json",
        "-o",
        "check.png",
        "--hide",
        "red",
        "--mirror",
        "--gray",
        "--crop",
        "1",
        "1",
        "15",
        "10",
        "--zoom",
        "2",
    )
    with Image.open(tmp_path / "check.png") as im:
        assert im.size == (30, 20)
        assert im.getpixel((2, 2)) == (255, 255, 255, 255)
    assert Image.open(tmp_path / "v1.0/picture.png").getpixel((2, 2)) == (
        255,
        0,
        0,
        255,
    )
    for change in (["--until", "2"], ["--hide", "red"]):
        run("preview", "v1.0/picture.json", "-o", "pair.png", "--compare", *change)
        with Image.open(tmp_path / "pair.png") as im:
            assert im.size == (40, 24)
            assert im.getpixel((2, 2)) == (255, 255, 255, 255)
            assert im.getpixel((25, 2)) == (255, 0, 0, 255)


def test_blend_preview_independent_trials_and_layer_inspection(tmp_path):
    recipe = tmp_path / "art.py"
    recipe.write_text(
        """from drawing import Drawing
art = Drawing(18,12)
base = art.layer("髪",folder="人物/髪")
base.wash("#cc9966")
shine = art.layer("髪の艶",clip=base)
shine.wash("#808080")
shine.mask("M0 0H5V12H0Z")
art.layer("色線",opacity=.5).wash("#000000")
""",
        encoding="utf8",
    )

    def run(*args):
        return subprocess.run(
            [sys.executable, SCRIPT, *args],
            cwd=tmp_path,
            check=True,
            text=True,
            capture_output=True,
        )

    run("export", recipe, "-o", "art")
    original = (tmp_path / "art.json").read_bytes()
    rows = json.loads(run("info", "art.json", "--layers").stdout)
    assert [r["name"] for r in rows] == ["髪", "髪の艶", "色線"]
    assert rows[1] == {
        "name": "髪の艶",
        "folder": "人物/髪",
        "mode": "normal",
        "opacity": 1,
        "clip": "髪",
        "visible": True,
        "mask": True,
    }
    run(
        "preview",
        "art.json",
        "--crop",
        "0",
        "0",
        "16",
        "10",
        "--zoom",
        "2",
        "--try-blend",
        "髪の艶",
        "linear_light",
        "1",
        "--try-blend",
        "色線",
        "multiply",
        "0",
        "-o",
        "trial.png",
    )
    with Image.open(tmp_path / "trial.png") as im:
        assert im.size == (96, 20)
        assert im.getpixel((20, 8)) == pytest.approx((64, 64, 64, 255), abs=1)
        assert im.getpixel((52, 8)) == pytest.approx((102, 77, 51, 255), abs=1)
        assert im.getpixel((84, 8)) == (128, 128, 128, 255)
        assert im.getpixel((4, 8)) == im.getpixel((36, 8))
    assert (tmp_path / "art.json").read_bytes() == original


@pytest.mark.parametrize(
    "mode,opacity",
    [("invalid", "1"), ("multiply", "nan"), ("color", "-0.1"), ("hue", "2")],
)
def test_invalid_blend_trials_fail_before_loading_recipe(mode, opacity, tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            SCRIPT,
            "preview",
            "no-file.py",
            "--try-blend",
            "effect",
            mode,
            opacity,
            "-o",
            "test.png",
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "no-file.py" not in result.stderr
    assert not (tmp_path / "test.png").exists()
