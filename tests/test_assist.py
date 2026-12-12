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
    assert len(lines) == 5
    line_map(path, art, lines, tmp_path / "plan.png")
    layer = art.layer("test")
    for line in lines:
        line.draw(layer, "#336699", 4)
    assert len(art.events) == 6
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
