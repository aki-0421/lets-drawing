import imageio_ffmpeg
import pytest
from drawing import MODES, Drawing
from export import playback, save_movie, save_psd, timeline
from psd_tools import PSDImage
from psd_tools.constants import BlendMode
from render import Renderer, rgba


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
    assert timeline(d.events, 1) == timeline(d.events)
    stretched = timeline(d.events, 21)
    assert len(stretched) == 21
    assert stretched.count(12) == 10
    assert sorted(set(stretched)) == timeline(d.events)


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


def test_pen_prefix_follows_curve_without_overpainting():
    art = Drawing(120, 60)
    ink = art.layer("curve")
    ink.stroke(
        "M10 10 Q60 90 110 10", "#ff3508", 8, pressure=[1, 1.3, 0.2], opacity=0.5
    )
    end = len(art.events)
    offsets = timeline(art.events, 1, {end: 4})
    assert offsets == [end] * 4
    r = Renderer(art)
    frames = [rgba(s) for s, _ in playback(r, offsets)]
    assert frames[1].getpixel((57, 50))[3] > 100
    assert frames[1].getpixel((94, 32))[3] == 0
    assert frames[-1].tobytes() == Renderer(art).advance().preview().tobytes()
    assert frames[0].getpixel((11, 11)) == frames[-1].getpixel((11, 11))
    assert len(art.events) == end


def test_pen_up_requires_new_action():
    art = Drawing(30, 30)
    with pytest.raises(ValueError, match="pen-down"):
        art.layer("two").stroke("M1 1L10 1 M15 1L25 1", "#000", 2)


def test_short_mp4_target_keeps_every_pen_lift_and_motion(tmp_path):
    art = Drawing(120, 60)
    ink = art.layer("ink")
    ink.stroke("M10 15H110", "#111111", 8, pressure=[0.75, 1, 0.8])
    ink.stroke("M110 45H10", "#111111", 8)
    path = tmp_path / "sweep.mp4"
    width, height, count = save_movie(art, path, fps=4, seconds=0.5)
    stream = imageio_ffmpeg.read_frames(str(path))
    next(stream)
    frames = list(stream)
    assert (width, height, count) == (120, 60, len(frames))
    # Five exposures per stroke even though the request budget is two frames.
    motion = frames[4:-12]
    assert len(motion) == 10

    def ink_at(frame, x, y):
        return frame[3 * (y * width + x)] < 90

    assert ink_at(motion[0], 15, 15) and not ink_at(motion[0], 90, 15)
    assert ink_at(motion[4], 105, 15) and not ink_at(motion[4], 105, 45)
    assert ink_at(motion[5], 105, 45) and not ink_at(motion[5], 15, 45)
    assert ink_at(motion[-1], 15, 45)


def test_nested_folders_and_brushed_masks_survive_psd(tmp_path):
    art = Drawing(56, 52)
    ink = art.layer("線", folder="人物/線画")
    base = art.layer("前髪", folder="人物/髪", below=ink)
    base.ellipse(26, 25, 18, 16, "#e497b7")
    art.layer("目", folder="人物/線画")
    shadow = art.layer("一影", clip=base)
    shadow.fill("M10 10 H40 V42 H10Z", "#926095")
    shadow.mask("M14 18H38", width=8)
    shadow.mask("M22 11H29V29H22Z", reveal=True)
    art.layer("紙", below=base, folder="背景").wash("#fff")
    art.save(tmp_path / "a.json")
    rendered = Renderer(Drawing.load(tmp_path / "a.json")).advance()
    im = rendered.preview()
    assert im.getpixel((16, 18)) == (228, 151, 183, 255)
    assert im.getpixel((25, 18)) == (146, 96, 149, 255)
    path = tmp_path / "masked.psd"
    save_psd(rendered, path)
    psd = PSDImage.open(path)
    assert [layer.name for layer in psd] == ["背景", "人物"]
    assert [layer.name for layer in psd[1]] == ["髪", "線画"]
    layer = psd[1][0][1]
    assert layer.name == "一影" and layer.clipping and layer.has_mask()
    assert layer.topil().getpixel((6, 8)) == (146, 96, 149, 255)
    pytest.importorskip("psd_tools.composite")
    recomposed = psd.composite(force=True)
    for pos in [(16, 18), (25, 18), (4, 4)]:
        assert recomposed.getpixel(pos) == pytest.approx(im.getpixel(pos), abs=2)


def test_mask_prefix_does_not_affect_replay():
    art = Drawing(96, 48)
    base = art.layer("test")
    base.wash("#000")
    base.mask("M4 20H90", 12, opacity=0.8)
    r = Renderer(art).advance(2)
    assert rgba(r.in_progress(0.5)).getpixel((18, 20))[3] < 100
    assert r.preview().getpixel((18, 20))[3] == 255
    assert (
        r.advance().preview().tobytes() == Renderer(art).advance().preview().tobytes()
    )
