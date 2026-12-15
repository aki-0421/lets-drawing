"""Procedural brush coverage, pressure and compatibility with saved drawings."""

import numpy as np
import pytest
from brush_presets import PRESETS
from drawing import Drawing, linear
from export import playback, save_psd, timeline
from psd_tools import PSDImage
from render import Renderer, rgba


def stroke(name, *, width=18, **options):
    art = Drawing(244, 102)
    layer = art.layer("test")
    layer.stroke(
        "M20 54 C53 8 92 88 130 53 S205 24 227 56",
        "#634770",
        width,
        brush=name,
        **options,
    )
    return art


def alpha(art, scale=1):
    return np.asarray(Renderer(art, scale).advance().preview().getchannel("A"))


def test_all_brushes_have_distinct_marks_and_preserve_legacy_round(tmp_path):
    samples = {}
    for name in PRESETS:
        art = stroke(name)
        art.save(tmp_path / "brush.json")
        result = alpha(art)
        assert result.max() > 0 and not result[0].any(), name
        assert np.array_equal(result, alpha(Drawing.load(tmp_path / "brush.json")))
        assert result.tobytes() not in samples, (name, samples.get(result.tobytes()))
        samples[result.tobytes()] = name
    assert "brush" not in stroke("round").events[-1]
    assert stroke("round").events[-1]["pressure"] is None


def test_paper_grain_is_local_and_repeatable_at_different_scales():
    art = stroke("pencil", pressure=None, seed=6)
    same = alpha(art)
    assert np.array_equal(same, alpha(art))
    assert not np.array_equal(same, alpha(stroke("pencil", pressure=None, seed=9)))
    assert not np.array_equal(
        same, alpha(stroke("pencil", pressure=None, seed=6, grain_scale=2))
    )
    for scale in (1, 0.5):
        field = alpha(art, scale)
        assert len(np.unique(field)) > 30
        assert field[: round(10 * scale)].max() == 0
    # Increasing the layer extent must not translate an existing texture.
    art["test"].stroke("M0 90H8", "#000", 2)
    assert np.array_equal(same[:82], alpha(art)[:82])


def test_pressure_and_nib_angle_are_independent():
    art = Drawing(240, 100)
    layer = art.layer("pen")
    layer.stroke("M15 20H220", "#080808", 12, brush="g_pen")
    layer.stroke("M15 50H220", "#080808", 12, brush="g_pen", pressure=None)
    layer.stroke("M15 78H220", "#080808", 12, brush="calligraphy", angle=0)
    assert art.events[1]["pressure"] and art.events[2]["pressure"] is None
    img = alpha(art)
    assert img[:34, 120].sum() > img[:34, 216].sum() * 2
    assert img[35:65, 120].sum() == img[35:65, 216].sum()
    art.events[-1]["angle"] = 90
    assert alpha(art)[65:, 120].sum() > img[65:, 120].sum() * 3
    assert set(np.unique(alpha(stroke("pixel")))) == {0, 255}


def test_grain_gradient_mask_eraser_and_replay(tmp_path):
    art = Drawing(240, 120)
    paint = art.layer("ink")
    paint.stroke(
        "M20 40H220",
        linear((20, 40), (220, 40), "#ff0000", "#0000ff"),
        30,
        brush="colored_pencil",
        pressure=None,
        opacity=0.7,
    )
    paint.mask("M100 14V66", 12, brush="chalk")
    paint.stroke("M35 84H200", "#00bbff", 22, brush="bristle")
    paint.stroke("M160 15V65", "#000", 16, brush="pencil", erase=True)
    art.save(tmp_path / "ink.json")
    renderer = Renderer(Drawing.load(tmp_path / "ink.json"))
    for i in range(1, len(art.events)):
        renderer.advance(i)
        before = renderer.preview().tobytes()
        renderer.in_progress(0.6)
        assert renderer.preview().tobytes() == before
    image = renderer.advance().preview()
    arr = np.asarray(image).astype(float)
    assert arr[30:50, 30:80, 0].mean() > arr[30:50, 30:80, 2].mean()
    assert arr[30:50, 180:210, 0].mean() < arr[30:50, 180:210, 2].mean()
    assert arr[25:55, :, 3].max() <= 145
    assert image.tobytes() == Renderer(art).advance().preview().tobytes()
    last = list(playback(Renderer(art), timeline(art.events)))[-1][0]
    assert rgba(last).tobytes() == image.tobytes()
    save_psd(renderer, tmp_path / "ink.psd")
    assert PSDImage.open(tmp_path / "ink.psd")[0].has_mask()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"brush": "bogus"},
        {"brush": []},
        {"seed": -1},
        {"seed": True},
        {"grain_scale": 0},
        {"grain_scale": float("inf")},
        {"angle": float("nan")},
    ],
)
def test_invalid_brush_does_not_add_an_event(kwargs):
    art = Drawing(20, 20)
    layer = art.layer("pen")
    with pytest.raises(ValueError):
        layer.stroke("M1 2H15", "#202020", 3, **kwargs)
    assert len(art.events) == 1
