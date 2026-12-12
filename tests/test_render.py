import pytest
from drawing import Drawing, linear, radial
from PIL import ImageChops
from render import Renderer


def test_clip_is_a_stack_and_base_alpha_is_applied_once():
    d = Drawing(30, 30)
    base = d.layer("下地", opacity=0.5)
    base.fill("M0 0 H20 V25 H0Z", "#80808080")
    other = d.layer("other")
    other.ellipse(28, 28, 2, 2, "#000")
    d.layer("影", clip=base, mode="multiply").wash("#ff0000")
    d.layer("光", clip=base, mode="screen").wash("#0000ff")
    r = Renderer(d).advance()
    assert [layer.name for layer in r.stack()] == ["下地", "影", "光", "other"]
    im = r.preview()
    assert im.getpixel((10, 10)) == pytest.approx((128, 0, 255, 64), abs=2)
    assert im.getpixel((21, 10))[3] == 0
    assert im.getpixel((28, 28)) == (0, 0, 0, 255)
    assert Renderer(d, hidden=["下地"]).advance().preview().getpixel((10, 10))[3] == 0


def test_pressure_and_eraser():
    d = Drawing(120, 60)
    layer = d.layer("ink")
    layer.stroke("M10 20 Q60 20 110 20", "#123456", 14, pressure=[0, 1, 0])
    layer.stroke("M10 40 C30 40 90 40 110 40", "#000", 10)
    layer.ellipse(60, 40, 4, 4, "#000", erase=True)
    a = Renderer(d).advance().preview().getchannel("A")
    assert a.getpixel((13, 24)) == a.getpixel((60, 40)) == 0
    assert a.getpixel((60, 24)) == a.getpixel((30, 40)) == 255


def test_incremental_frames_match_full_replay(tmp_path):
    d = Drawing(72, 90)
    ink = d.layer("pen")
    ink.stroke("M12 20 q25 40 52 1", "#35223d", 3)
    base = d.layer("髪", below=ink)
    base.ellipse(40, 44, 20, 28, linear((0, 0), (0, 70), "#ffffff", "#ffaabb"))
    d.stage("light")
    light = d.layer("shine", clip=base, mode="soft_light")
    light.ellipse(40, 30, 24, 6, radial((40, 23), 30, "#ffeaff", "#ffffff00"), blur=3)
    light.set(opacity=0.5)
    ink.set(visible=False)
    ink.set(visible=True)
    base.move()
    file = tmp_path / "art.json"
    d.save(file)
    r = Renderer(Drawing.load(file))
    for i in range(1, len(d.events) + 1):
        diff = ImageChops.difference(
            r.advance(i).preview(), Renderer(d).advance(i).preview()
        )
        assert not diff.getbbox(alpha_only=False)


def test_invalid_layers():
    d = Drawing(20, 20)
    base = d.layer("base")
    child = d.layer("clip", clip=base)
    with pytest.raises(ValueError):
        d.layer("base")
    with pytest.raises(ValueError):
        d.layer("nested", clip=child)
    with pytest.raises(ValueError):
        child.set(opacity=-1)


def test_resume_by_layer_name(tmp_path):
    d = Drawing(6, 6)
    d.layer("skin").wash("#ff8800")
    d.save(tmp_path / "work.json")
    other = Drawing.load(tmp_path / "work.json")
    other.layer("shadow", mode="multiply", clip=other["skin"]).wash("#8800ff")
    assert Renderer(other).advance().preview().getpixel((2, 2)) == (136, 0, 0, 255)


def test_pressure_caps_match_round_brush():
    d = Drawing(48, 32)
    layer = d.layer("ink")
    layer.stroke("M10 16L36 16", "#232323", 10, pressure=[1, 1])
    alpha = Renderer(d).advance().preview().getchannel("A")
    assert min(alpha.getpixel((x, 16)) for x in range(6, 40)) == 255


@pytest.mark.parametrize(
    "mode, expected",
    [("linear_dodge", (228, 160, 144, 255)), ("linear_burn", (121, 64, 32, 255))],
)
def test_linear_blend_clamps_before_opacity_and_tracks_dirty_bounds(mode, expected):
    d = Drawing(70, 56)
    base = d.layer("髪")
    base.fill("M5 10H61V51H5Z", "#c84020")
    child = d.layer("面", clip=base, mode=mode, opacity=0.5)
    child.fill("M14 21H38V39H14Z", "#60ffff")
    child.fill("M42 16H56V25H42Z", "#60ffff")
    r = Renderer(d).advance(4)
    actual = r.preview()
    assert actual.getpixel((22, 27)) == pytest.approx(expected, abs=1)
    assert actual.getpixel((52, 20)) == (200, 64, 32, 255)
    actual = r.advance().preview()
    assert actual.getpixel((52, 20)) == pytest.approx(expected, abs=1)
    assert actual.tobytes() == Renderer(d).advance().preview().tobytes()
