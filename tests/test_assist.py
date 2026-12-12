import pytest
from drawing import Drawing
from inking import line_map, trace
from PIL import Image, ImageDraw
from regions import Regions
from render import Renderer


def test_stroke_candidates_crossing_and_loop(tmp_path):
    rough = Image.new("RGB", (128, 100), "white")
    pen = ImageDraw.Draw(rough)
    pen.ellipse((10, 10, 50, 50), outline="black", width=2)
    pen.line([(70, 40), (115, 40)], "black", width=2)
    pen.line([(90, 15), (90, 75)], "black", width=2)
    path = tmp_path / "rough.png"
    rough.save(path)
    art = Drawing(256, 200)
    lines = trace(path, art)
    assert len(lines) == 3
    line_map(path, art, lines, tmp_path / "plan.png")
    layer = art.layer("test")
    for line in lines:
        line.draw(layer, "#336699", 4)
    assert len(art.events) == 4
    regions = Regions(art, [layer])
    assert regions.at(60, 60) != regions.at(4, 4)


def test_bucket_fill_does_not_escape_or_copy_reference(tmp_path):
    art = Drawing(100, 80)
    ink = art.layer("ink")
    ink.stroke("M10 10H89V69H10Z", "#000", 4)
    ink.stroke("M45 10V69", "#000", 2)
    regions = Regions(art, [ink])
    assert len(regions.ids) == 3
    assert regions.at(45, 34) == 0
    regions.map(tmp_path / "map.png")
    colors = regions.sample(tmp_path / "map.png")
    assert len(colors) == 3
    fill = art.layer("base", below=ink)
    with pytest.raises(ValueError):
        regions.fill(fill, 0, "#f00")
    regions.fill(fill, regions.at(20, 20), "#ff0000")
    regions.fill(fill, regions.at(60, 20), "#00ff00")
    file = tmp_path / "drawing.json"
    art.save(file)
    r = Renderer(Drawing.load(file), hidden=["ink"]).advance()
    im = r.preview()
    assert im.getpixel((1, 1))[3] == 0
    assert im.getpixel((20, 25)) == (255, 0, 0, 255)
    assert im.getpixel((60, 25)) == (0, 255, 0, 255)
    assert all(im.getpixel((x, 25))[3] == 255 for x in range(12, 87))


def test_short_link_between_junctions_survives_noise_filter(tmp_path):
    rough = Image.new("RGB", (40, 28), "white")
    pen = ImageDraw.Draw(rough)
    pen.line([(1, 14), (38, 14)], fill="black")
    pen.line([(18, 2), (18, 14)], fill="black")
    pen.line([(21, 14), (21, 26)], fill="black")
    pen.line([(2, 2), (4, 2)], fill="black")
    path = tmp_path / "junction.png"
    rough.save(path)
    art = Drawing(80, 56)
    layer = art.layer("ink")
    for line in trace(path, art, min_length=6):
        line.draw(layer, "#000000", 2.5)
    alpha = Renderer(art).advance().preview().getchannel("A")
    assert alpha.getpixel((40, 29)) == 255
    assert alpha.getpixel((6, 5)) == 0


def test_anchor_check_and_mixed_colors_locate_a_leak(tmp_path):
    d = Drawing(50, 50)
    line = d.layer("ink")
    line.stroke("M5 5H45V45H5Z", "#000", 2)
    r = Regions(d, [line])
    with pytest.raises(ValueError, match=r"connects hair .* skin"):
        r.parts({"hair": [(11, 11)], "skin": [(30, 30)]})
    with pytest.raises(ValueError, match="on ink"):
        r.parts({"face": [(5, 5)]})
    guide = Image.new("RGB", (50, 50), "#ffe4ca")
    ImageDraw.Draw(guide).rectangle((8, 8, 22, 40), fill="#853f55")
    path = tmp_path / "colors.png"
    guide.save(path)
    notes = []
    r.sample(path, warnings=notes)
    assert len(notes) == 1
    assert notes[0]["region"] == r.at(30, 30)
    assert 8 < notes[0]["at"][0] < 22
    line.stroke("M23 5V45", "#000", 2)
    r = Regions(d, [line])
    parts = r.parts({"hair": [(11, 11), (11, 30)], "skin": [(30, 30)]})
    assert len(parts["hair"]) == 1 and parts["hair"] != parts["skin"]


def test_clean_rough_is_a_single_faint_guide_then_hidden_for_psd(tmp_path):
    from export import save_psd, timeline
    from inking import underlay
    from psd_tools import PSDImage

    source = tmp_path / "guide.png"
    rough = Image.new("L", (80, 80), 255)
    pen = ImageDraw.Draw(rough)
    pen.line([(12, 20), (65, 20)], fill=0)
    pen.line([(12, 60), (65, 60)], fill=0)
    rough.save(source)
    d = Drawing(80, 80)
    lines = trace(source, d)
    d.stage("下絵")
    guide = underlay(d, lines, width=4, folder="資料")
    d.stage("清書")
    ink = d.layer("主線")
    lines[0].draw(ink, "#000", 4)
    guide.set(visible=False)
    d.save(tmp_path / "record.json")
    source.unlink()
    art = Drawing.load(tmp_path / "record.json")
    offsets = timeline(art.events)
    assert timeline(art.events, 180, {offsets[0]: 18}).count(offsets[0]) == 18
    assert [art.events[i - 1]["op"] for i in offsets] == ["guide", "paint", "set"]
    r = Renderer(art)
    start = r.advance(offsets[0]).preview()
    assert all(start.getpixel((40, y))[3] == pytest.approx(76, abs=1) for y in (20, 60))
    assert r.advance(offsets[1]).preview().getpixel((40, 20))[3] == 255
    assert r.advance().preview().getpixel((40, 60))[3] == 0
    save_psd(r, tmp_path / "layers.psd")
    psd = PSDImage.open(tmp_path / "layers.psd")
    assert psd[0].name == "資料"
    assert psd[0][0].opacity == 76 and not psd[0][0].visible
    assert psd[0][0].name == "清書用下絵"
