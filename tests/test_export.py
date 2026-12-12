import imageio_ffmpeg
import pytest
from drawing import MODES, Drawing
from export import save_movie, save_psd, timeline
from psd_tools import PSDImage
from psd_tools.constants import BlendMode
from render import Renderer


def test_psd_preserves_native_clip_and_pixels(tmp_path):
    d = Drawing(65, 41)
    base = d.layer("肌")
    base.fill("M4 4H22V24H4Z", "#ff8844")
    shadow = d.layer("頬", clip=base, mode="multiply", opacity=0.5)
    shadow.wash("#0088ff")
    d.layer("下描き", visible=False).wash("#00ff00")
    r = Renderer(d).advance()
    path = tmp_path / "layers.psd"
    save_psd(r, path)
    psd = PSDImage.open(path)
    assert psd.size == (65, 41)
    assert [layer.name for layer in psd] == ["肌", "頬", "下描き"]
    assert psd[0].bbox == (4, 4, 22, 24)
    assert not psd[0].clipping and psd[1].clipping and not psd[2].visible
    assert psd[1].blend_mode == BlendMode.MULTIPLY and psd[1].opacity == 128
    assert psd[1].topil().getpixel((60, 30)) == (0, 136, 255, 255)
    assert psd.topil().getpixel((5, 5)) == r.preview().getpixel((5, 5))
    assert psd.topil().getpixel((60, 30))[3] == 0


def test_weighted_timeline_keeps_final_state():
    d = Drawing(20, 20)
    layer = d.layer("ink")
    d.stage("lines")
    for _ in range(8):
        layer.wash("#ff0000")
    d.stage("paint", weight=3)
    layer.wash("#0000ff")
    assert timeline(d.events) == [*range(3, 11), 12]
    assert timeline(d.events, 6) == [6, 10, 12, 12, 12, 12]
    with pytest.raises(ValueError):
        timeline(d.events, 1)


def test_mp4_contains_intro_brush_order_and_hold(tmp_path):
    d = Drawing(33, 23)
    layer = d.layer("color")
    layer.wash("#ff0000")
    layer.wash("#0000ff")
    path = tmp_path / "movie.mp4"
    assert save_movie(d, path, fps=2) == (34, 24, 10)
    stream = imageio_ffmpeg.read_frames(str(path))
    meta = next(stream)
    assert meta["size"] == (34, 24)
    frames = list(stream)
    assert len(frames) == 10
    assert frames[0][2] > 230 and frames[2][0] > 230
    assert frames[3][2] > 230 and frames[-1][2] > 230


@pytest.mark.parametrize("mode", MODES)
def test_recomposite_native_layers_without_merged_preview(tmp_path, mode):
    pytest.importorskip("psd_tools.composite")
    d = Drawing(16, 16)
    d.layer("背景").wash("#50a053")
    base = d.layer("下地", opacity=0.75)
    base.fill("M2 2H13V13H2Z", "#f2847e90")
    d.layer("反射", mode=mode, clip=base, opacity=0.66).wash("#462fe0")
    d.layer("陰", mode="multiply", clip=base, opacity=0.32).wash("#fe5f70")
    path = tmp_path / "mix.psd"
    rendered = Renderer(d).advance()
    save_psd(rendered, path)
    recomposed = PSDImage.open(path).composite(force=True)
    for pos in [(5, 5), (0, 0)]:
        assert recomposed.getpixel(pos) == pytest.approx(
            rendered.preview().getpixel(pos), abs=2
        )
