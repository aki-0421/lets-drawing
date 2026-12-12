import numpy as np
import pytest
from drawing import MODES, Drawing
from psd_tools.constants import BlendMode
from render import Renderer


@pytest.mark.parametrize("mode", MODES)
def test_palette_including_extremes_and_midpoint(mode):
    blend = pytest.importorskip("psd_tools.composite.blend")
    # Include 0/0, pure channels, complementary pairs, gray and clipped colors.
    colors = [
        "#000000",
        "#ffffff",
        "#ff00ff",
        "#00ff00",
        "#ff0000",
        "#737373",
        "#ff682f",
        "#abadff",
        "#18ff2a",
        "#77ff00",
        "#782ee1",
        "#fe0102",
        "#7f7f7f",
        "#808080",
    ]
    n = len(colors)
    art = Drawing(n, n)
    base = art.layer("base")
    layer = art.layer("blend", mode=mode)
    for i, color in enumerate(colors):
        base.fill(f"M{i} 0h1v{n}h-1Z", color)
        layer.fill(f"M0 {i}h{n}v1H0Z", color)
    actual = np.asarray(Renderer(art).advance().preview())
    samples = (
        np.array([list(bytes.fromhex(c[1:])) for c in colors], dtype=np.float32) / 255
    )
    bg = np.tile(samples[None], (n, 1, 1))
    fg = bg.transpose(1, 0, 2).copy()
    expected = blend.BLEND_FUNC[BlendMode[mode.upper()]](bg, fg)
    np.testing.assert_allclose(actual[:, :, :3], np.rint(expected * 255), atol=1)
    assert (actual[:, :, 3] == 255).all()


@pytest.mark.parametrize("mode", MODES)
def test_masked_clip_respects_partial_alpha_and_replay(mode, tmp_path):
    art = Drawing(100, 72)
    base = art.layer("下地", opacity=0.75)
    base.fill("M20 15H52V44H20Z", "#d8604280")
    layer = art.layer("色", clip=base, mode=mode, opacity=0.7)
    layer.fill("M28 20H68V40H28Z", "#775ae4")
    layer.mask("M32 30H38", 6)
    layer.set(opacity=0.4)
    file = tmp_path / "layers.json"
    art.save(file)
    replay = Renderer(Drawing.load(file))
    for i in range(1, len(art.events) + 1):
        assert (
            replay.advance(i).preview().tobytes()
            == Renderer(art).advance(i).preview().tobytes()
        )
    image = replay.preview()
    assert image.getpixel((35, 30)) == image.getpixel((23, 18))
    assert image.getpixel((42, 30))[3] == 96
    assert image.getpixel((60, 28))[3] == 0


@pytest.mark.parametrize("mode", MODES)
def test_painting_over_transparency_preserves_straight_source(mode):
    d = Drawing(16, 16)
    d.layer("spot", mode=mode, opacity=0.5).wash("#be6040c0")
    assert Renderer(d).advance().preview().getpixel((6, 6)) == pytest.approx(
        (190, 96, 64, 96), abs=2
    )
