import subprocess
import sys
from pathlib import Path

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
