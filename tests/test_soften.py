"""Selective softening of previously painted edges."""

import pytest
from drawing import Drawing
from export import playback, save_psd, timeline
from psd_tools import PSDImage
from render import Renderer, rgba


def shadow():
    art = Drawing(260, 200)
    layer = art.layer("投影", folder="影/肌")
    layer.fill("M80 30H200V172H80Z", "#e66488")
    return art, layer


@pytest.mark.parametrize("scale", [1, 0.5])
def test_only_brushed_segment_softens_on_both_sides_of_the_edge(scale):
    art, layer = shadow()
    layer.soften("M200 97V139", 28, sigma=5, pressure=[0.2, 1, 1])
    renderer = Renderer(art, scale).advance(2)
    before = renderer.preview()
    preview = rgba(renderer.in_progress(0.5))
    assert renderer.preview().tobytes() == before.tobytes()
    after = renderer.advance().preview()

    def pixel(image, x, y):
        return image.getpixel((round(scale * x), round(scale * y)))

    assert pixel(before, 202, 112)[3] == 0
    assert 0 < pixel(preview, 202, 112)[3] < 128
    assert pixel(preview, 202, 146)[3] == 0
    assert 128 < pixel(after, 196, 130)[3] < 255
    assert 0 < pixel(after, 202, 130)[3] < 128
    assert pixel(after, 202, 130)[:3] == pytest.approx((230, 100, 136), abs=6)
    assert pixel(after, 198, 66)[3] == 255
    assert pixel(after, 202, 66)[3] == 0
    assert after.tobytes() == Renderer(art, scale).advance().preview().tobytes()


def test_strength_mixes_color_without_changing_uniform_translucency():
    def sample(strength):
        art = Drawing(80, 80)
        layer = art.layer("布")
        layer.fill("M0 0H40V80H0Z", "#ff000080")
        layer.fill("M40 0H80V80H40Z", "#0000ff80")
        layer.soften("M40 10V70", 20, sigma=4, opacity=strength)
        return Renderer(art).advance().preview().getpixel((40, 40))

    assert sample(0) == (0, 0, 255, 128)
    red, _, blue, alpha = sample(1)
    assert 80 < red < blue < 180
    assert alpha == pytest.approx(128, abs=1)
    assert sample(0.5) == pytest.approx((red / 2, 0, (blue + 255) / 2, 128), abs=3)


def test_history_masks_and_later_paint_survive_replay_and_export(tmp_path):
    art = Drawing(120, 100)
    base = art.layer("肌")
    base.fill("M20 10H100V90H20Z", "#ffeeee")
    hair = art.layer("前髪")
    hair.fill("M50 10H60V90H50Z", "#aaaaaa")
    cast = art.layer("影", mask_from=base, mask_exclude=[hair])
    cast.fill("M0 0H120V50H0Z", "#331122")
    cast.soften("M10 50H110", 26, sigma=4)
    cast.mask("M72 45H80V60H72Z")
    cast.stroke("M25 53H46", "#ff0000", 2)
    art.save(tmp_path / "work.json")
    saved = Drawing.load(tmp_path / "work.json")
    frames = timeline(saved.events)
    assert frames == [2, 4, 6, 7, 8, 9]
    movie = [rgba(image) for image, _ in playback(Renderer(saved), frames)]
    assert movie[2].getpixel((30, 52)) != movie[3].getpixel((30, 52))
    renderer = Renderer(art).advance()
    image = renderer.preview()
    assert image.tobytes() == movie[-1].tobytes()
    assert image.getpixel((15, 48))[3] == 0
    assert image.getpixel((55, 48)) == (170, 170, 170, 255)
    assert image.getpixel((77, 48)) == (255, 238, 238, 255)
    assert image.getpixel((30, 52)) == (255, 0, 0, 255)
    save_psd(renderer, tmp_path / "work.psd")
    layer = PSDImage.open(tmp_path / "work.psd")[-1]
    assert layer.has_mask()
    assert 0 < layer.topil().getpixel((55 - layer.left, 52 - layer.top))[3] < 128


def test_invalid_brush_does_not_append_events():
    art, layer = shadow()
    for settings in [
        {"sigma": 0},
        {"sigma": float("inf")},
        {"sigma": 3, "pressure": [1, -1]},
        {"sigma": 3, "opacity": 2},
    ]:
        with pytest.raises(ValueError):
            layer.soften("M80 50H130", 10, **settings)
    with pytest.raises(ValueError, match="pen-down"):
        layer.soften("M10 10H20 M20 20H30", 10, sigma=1)
    assert len(art.events) == 2
