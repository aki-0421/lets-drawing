"""Page furniture is recorded by lets-drawing and replays without a font."""

import pytest
from drawing import Drawing
from export import save_psd
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from manga_page import MangaPage
from psd_tools import PSDImage
from render import Renderer
from stroke_check import inspect


@pytest.fixture()
def font(tmp_path):
    # Different silhouettes make reading order and vertical substitution testable.
    shapes = {
        ".notdef": None,
        "wide": (100, -100, 900, 700),
        "narrow": (400, -100, 600, 700),
        "bar": (100, 200, 900, 400),
        "bar.vert": (400, -100, 600, 700),
    }
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(list(shapes))
    fb.setupCharacterMap({ord("猫"): "wide", ord("雨"): "narrow", ord("ー"): "bar"})
    glyphs = {}
    for name, box in shapes.items():
        pen = TTGlyphPen(None)
        if box:
            x, y, r, b = box
            pen.moveTo((x, y))
            pen.lineTo((x, b))
            pen.lineTo((r, b))
            pen.lineTo((r, y))
            pen.closePath()
        glyphs[name] = pen.glyph()
    fb.setupGlyf(glyphs)
    fb.setupHorizontalMetrics(
        {n: (1000, box[0] if box else 0) for n, box in shapes.items()}
    )
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "Test", "styleName": "Regular"})
    fb.setupOS2(
        sTypoAscender=800, sTypoDescender=-200, usWinAscent=800, usWinDescent=200
    )
    fb.setupPost()
    addOpenTypeFeaturesFromString(
        fb.font, "feature vert { sub bar by bar.vert; } vert;"
    )
    path = tmp_path / "sample.ttf"
    fb.save(path)
    return path


def test_frames_and_tail_preserve_page_art_and_editable_layers(tmp_path, font):
    art = Drawing(500, 300)
    art.layer("舞台", folder="背景").wash("#999999")
    page = MangaPage(
        art, {"c1": (270, 10, 220, 280), "c2": (10, 10, 240, 280)}, font=font
    )
    page.frames()
    page.say("c1", (290, 30, 160, 160), "猫雨\n雨猫", size=30, tail=(465, 110))
    page.say("c2", (20, 50, 200, 100), "雨ー", size=30, vertical=False, caption=True)
    assert not inspect(art)[0]["issues"]
    r = Renderer(art).advance()
    image = r.preview()
    assert image.getpixel((260, 100)) == (255, 255, 255, 255)
    assert image.getpixel((272, 100)) == (20, 20, 20, 255)
    assert image.getpixel((285, 220)) == (153, 153, 153, 255)
    assert image.getpixel((450, 110)) == (255, 255, 255, 255)
    assert image.getpixel((460, 80)) == (153, 153, 153, 255)
    # First column on the right, first glyph on top.
    assert image.getpixel((380, 95))[0] == image.getpixel((342, 125))[0] == 20
    assert image.getpixel((342, 95))[0] == image.getpixel((380, 125))[0] == 255
    assert image.getpixel((145, 100))[0] == 20
    assert image.getpixel((135, 91))[0] == 255
    hidden = Renderer(art, hidden=["c1・01・文字", "コマ間の白"]).advance().preview()
    assert hidden.getpixel((380, 95))[0] == 255
    assert hidden.getpixel((260, 100))[0] == 153
    art.save(tmp_path / "page.json")
    font.unlink()
    replay = Renderer(Drawing.load(tmp_path / "page.json")).advance()
    assert replay.preview().tobytes() == image.tobytes()
    save_psd(replay, tmp_path / "page.psd")
    psd = PSDImage.open(tmp_path / "page.psd")
    assert [layer.name for layer in psd] == ["背景", "コマ枠", "フキダシ", "写植"]
    assert [layer.name for layer in psd[-1]] == ["c1", "c2"]


def test_vertical_alternate_and_multiple_balloons(font):
    art = Drawing(260, 180)
    page = MangaPage(art, {"c": (0, 0, 260, 180)}, font=font)
    page.say("c", (140, 20, 100, 140), "ー", size=40)
    page.say("c", (20, 20, 100, 140), "猫", size=40)
    image = Renderer(art).advance().preview()
    assert image.getpixel((190, 80))[0] == 20
    assert image.getpixel((180, 90))[0] == 255
    assert art["c・02・文字"]


def test_short_first_column_starts_level_with_longer_reply(font):
    art = Drawing(180, 200)
    page = MangaPage(art, {"a": (0, 0, 180, 200)}, font=font)
    page.say("a", (10, 10, 160, 180), "猫\n雨雨雨", size=32)
    image = Renderer(art).advance().preview()
    assert image.getpixel((110, 68))[0] == image.getpixel((70, 68))[0] == 20
    assert image.getpixel((110, 100))[0] == 255


def test_tail_crossing_fails_before_paint_and_empty_corners_are_allowed(font):
    art = Drawing(400, 300)
    page = MangaPage(art, {"a": (0, 0, 400, 300)}, font=font)
    page.say("a", (20, 20, 100, 100), "猫", size=24, tail=(290, 255))
    before = len(art.events)
    with pytest.raises(ValueError, match="overlapping balloon or tail"):
        page.say("a", (280, 20, 100, 100), "猫", size=24, tail=(110, 255))
    assert len(art.events) == before
    # These ovals have overlapping bounding boxes, but their outlines are clear.
    page.say("a", (280, 20, 100, 100), "雨", size=24)
    page.say("a", (190, 88, 100, 100), "雨", size=24)


@pytest.mark.parametrize(
    "panels",
    [
        {},
        {"p": (0, 0, 101, 100)},
        {"p": (0, 0, 0, 30)},
        {"p": (0, 0, 70, 70), "q": (60, 60, 40, 40)},
    ],
)
def test_reject_invalid_frames_without_adding_marks(panels):
    art = Drawing(100, 100)
    with pytest.raises(ValueError):
        MangaPage(art, panels)
    assert not art.events


def test_bad_lettering_and_collisions_leave_history_unchanged(font):
    art = Drawing(300, 180)
    page = MangaPage(art, {"c1": (0, 0, 300, 180)}, font=font)
    page.say("c1", (180, 15, 100, 120), "猫", size=29)
    count = len(art.events)
    for box, text, options, reason in [
        ((10, 10, 100, 140), "犬", {}, "Missing glyph"),
        ((10, 10, 100, 140), "猫猫猫猫猫猫猫", {}, "overflows"),
        ((10, 10, 100, 140), "猫", {"tail": (40, 50)}, "outside the balloon"),
        ((10, 10, 100, 140), "猫", {"tail": (-10, 90)}, "outside frame"),
        ((-20, 10, 100, 140), "猫", {}, "outside frame"),
        ((155, 20, 100, 140), "猫", {}, "overlapping"),
        ((10, 10, 100, 140), "  ", {}, "empty lines"),
    ]:
        with pytest.raises(ValueError, match=reason):
            page.say("c1", box, text, size=30, **options)
        assert len(art.events) == count


def test_silent_panels_need_no_font():
    art = Drawing(120, 120)
    page = MangaPage(art, {"c": (10, 10, 100, 100)})
    page.frames()
    assert Renderer(art).advance().preview().getpixel((50, 50))[3] == 0
    with pytest.raises(ValueError, match="font"):
        page.say("c", (30, 30, 60, 60), "猫", size=20)
