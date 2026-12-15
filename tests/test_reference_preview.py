"""A style reference stays outside the drawing and its comparison trials."""

import sys

import pytest
from drawing import Drawing
from main import main
from PIL import Image


def run(monkeypatch, source, out, *options):
    monkeypatch.setattr(
        sys, "argv", ["main", "preview", str(source), "-o", str(out), *options]
    )
    main()


def test_reference_and_work_have_independent_crops_and_matching_scale(
    tmp_path, monkeypatch
):
    source, reference = tmp_path / "art.json", tmp_path / "ref.png"
    art = Drawing(60, 35)
    art.layer("肌").wash("#ffeedd")
    art.layer("影").fill("M20 10H30V20H20Z", "#ee88aa")
    art.save(source)
    ref = Image.new("RGBA", (12, 16), "red")
    ref.paste("#660033", (2, 6, 6, 10))
    ref.save(reference)
    before = source.read_bytes(), reference.read_bytes()
    out = tmp_path / "review.png"
    run(
        monkeypatch,
        source,
        out,
        "--reference",
        str(reference),
        "--reference-crop",
        "2",
        "6",
        "4",
        "4",
        "--crop",
        "20",
        "10",
        "20",
        "10",
        "--compare",
        "--until",
        "2",
        "--paper",
        "white",
        "--max-edge",
        "16",
    )
    with Image.open(out) as result:
        assert result.size == (48, 8)
        # The square sample is centered inside the same 16 x 8 view.
        assert result.getpixel((3, 4)) == (255, 255, 255, 255)
        assert result.getpixel((4, 4)) == (102, 0, 51, 255)
        assert result.getpixel((12, 4)) == (255, 255, 255, 255)
        assert result.getpixel((20, 4)) == (255, 238, 221, 255)
        assert result.getpixel((36, 4)) == (238, 136, 170, 255)
        assert result.getpixel((45, 4)) == (255, 238, 221, 255)
    assert before == (source.read_bytes(), reference.read_bytes())


@pytest.mark.parametrize(
    "trials, count",
    [
        ([], 1),
        (["--try-widths", "0.75", "1", "1.2"], 3),
        (["--try-blend", "線", "multiply", ".3"], 2),
    ],
)
def test_reference_appears_once_and_preserves_existing_panels(
    tmp_path, monkeypatch, trials, count
):
    art = Drawing(12, 10)
    art.layer("線").stroke("M2 2V8", "#309966", 2)
    art.events[-1]["nominal_width"] = 2
    source = tmp_path / "ink.json"
    art.save(source)
    ref = Image.new("RGBA", (12, 10))
    ref.paste("#00ff0080", (0, 0, 6, 10))
    reference = tmp_path / "ref.png"
    ref.save(reference)
    options = ["--gray", "--mirror", "--zoom", "2", *trials]
    run(monkeypatch, source, tmp_path / "before.png", *options)
    run(
        monkeypatch,
        source,
        tmp_path / "after.png",
        *options,
        "--reference",
        str(reference),
    )
    with (
        Image.open(tmp_path / "before.png") as before,
        Image.open(tmp_path / "after.png") as result,
    ):
        assert result.size == (24 * (count + 1), 20)
        assert result.getpixel((2, 10))[3] == 0
        r, g, b, a = result.getpixel((21, 10))
        assert r == g == b and a == 128
        assert result.crop((24, 0, result.width, 20)).tobytes() == before.tobytes()


def test_reject_invalid_reference_options_without_overwriting_inputs(
    tmp_path, monkeypatch
):
    ref = tmp_path / "ref.png"
    Image.new("RGB", (8, 8), "pink").save(ref)
    saved = ref.read_bytes()
    source = tmp_path / "art.json"
    Drawing(16, 16).save(source)
    out = tmp_path / "result.png"
    crop = ["--reference-crop", "1", "2", "8", "6"]
    with pytest.raises(SystemExit):
        run(monkeypatch, source, ref, "--reference", str(ref))
    with pytest.raises(SystemExit):
        run(monkeypatch, source, out, *crop)
    with pytest.raises(ValueError, match="Crop"):
        run(monkeypatch, source, out, "--reference", str(ref), *crop)
    assert ref.read_bytes() == saved
    assert not out.exists()
