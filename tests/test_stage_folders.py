"""Process folders, editable part masks, and preview isolation."""

import pytest
from drawing import Drawing
from export import save_psd
from main import main
from PIL import Image
from psd_tools import PSDImage
from psd_tools.constants import BlendMode
from render import Renderer


def portrait():
    art = Drawing(100, 72)
    art.stage("線画")
    ink = art.layer("髪の線", folder="線画/髪")
    ink.stroke("M54 8V64", "#000000", 2, brush="round")
    art.layer("襟の線", folder="線画/衣装").stroke("M10 40H39", "#111111", 2)
    art.layer("色トレス", clip=ink).wash("#412235")

    art.stage("ベタ")
    skin = art.layer("顔の地色", folder="ベタ/肌", below=ink)
    skin.fill("M12 12H74V64H12Z", "#fac89a")
    skin.mask("M12 20H20V30H12Z")
    hair = art.layer("前髪の地色", folder="ベタ/髪")
    hair.fill("M54 8H90V64H54Z", "#8c8fea")

    art.stage("陰影")
    shade = art.layer(
        "額の落ち影",
        folder="影/肌",
        below=ink,
        mask_from=skin,
        mask_exclude=[hair],
        mode="multiply",
        opacity=0.5,
    )
    shade.fill("M0 0H96V48H0Z", "#808080")
    shade.mask("M28 18H34V28H28Z")
    art.layer("毛束の陰", folder="影/髪", mask_from=hair, mode="multiply").wash(
        "#808080"
    )
    art.layer("艶", folder="光/髪", mask_from=hair, below=ink, mode="screen").fill(
        "M45 50H70V56H45Z", "#808080"
    )
    art.stage("仕上げ")
    art.layer("遊び毛", folder="仕上げ/髪").stroke("M84 40H95", "#812255", 2)
    return art


def test_process_groups_keep_blends_masks_and_clipping_in_export(tmp_path):
    art = portrait()
    art.save(tmp_path / "art.json")
    replay = Renderer(Drawing.load(tmp_path / "art.json")).advance()
    view = replay.preview()
    assert view.tobytes() == Renderer(art).advance().preview().tobytes()
    assert view.getpixel((6, 17))[3] == 0
    assert view.getpixel((15, 25))[3] == 0
    assert view.getpixel((30, 22)) == (250, 200, 154, 255)
    assert view.getpixel((24, 22)) == pytest.approx((188, 150, 115, 255), abs=1)
    assert view.getpixel((60, 22)) == view.getpixel((82, 22))
    assert view.getpixel((54, 35)) == (65, 34, 53, 255)
    assert view.getpixel((52, 52)) == (250, 200, 154, 255)
    assert view.getpixel((62, 52)) != view.getpixel((62, 46))

    path = tmp_path / "art.psd"
    save_psd(replay, path)
    psd = PSDImage.open(path)
    assert [g.name for g in psd] == ["ベタ", "影", "光", "線画", "仕上げ"]
    assert [[g.name for g in folder] for folder in psd] == [
        ["肌", "髪"],
        ["肌", "髪"],
        ["髪"],
        ["髪", "衣装"],
        ["髪"],
    ]
    assert psd[3][0][1].clipping
    shadow = psd[1][0][0]
    assert not shadow.clipping and shadow.has_mask()
    assert shadow.blend_mode == BlendMode.MULTIPLY
    assert shadow.topil().getpixel((6, 17))[3] == 255
    assert psd[2][0][0].blend_mode == BlendMode.SCREEN
    pytest.importorskip("psd_tools.composite")
    result = psd.composite(force=True)
    for point in [
        (6, 17),
        (15, 25),
        (30, 22),
        (24, 22),
        (60, 22),
        (82, 22),
        (54, 35),
        (52, 52),
        (62, 52),
    ]:
        assert result.getpixel(point)[3] == view.getpixel(point)[3]
        if view.getpixel(point)[3]:
            assert result.getpixel(point) == pytest.approx(view.getpixel(point), abs=2)


def test_folder_preview_hides_only_selected_subtree(tmp_path, monkeypatch):
    art = portrait()
    path = tmp_path / "art.json"
    art.save(path)
    saved = path.read_bytes()

    def show(*folders):
        output = tmp_path / "preview.png"
        args = [arg for folder in folders for arg in ("--hide-folder", folder)]
        monkeypatch.setattr(
            "sys.argv",
            ["main", "preview", str(path), "--compare", *args, "-o", str(output)],
        )
        main()
        return Image.open(output)

    pair = show("影/肌")
    assert pair.getpixel((24, 22)) != pair.getpixel((124, 22))
    assert pair.getpixel((60, 22)) == pair.getpixel((160, 22))
    both = show("影", "線画")
    for x, y in [(24, 22), (60, 22), (54, 35)]:
        assert both.getpixel((x, y)) != both.getpixel((100 + x, y))
    assert both.getpixel((92, 40)) == both.getpixel((192, 40))
    with pytest.raises(ValueError, match="Unknown folder"):
        show("影/腕")
    assert saved == path.read_bytes()


def test_new_stage_masks_align_at_reduced_scale_and_survive_new_paint():
    art = portrait()
    small = Renderer(art, 0.5).advance().preview()
    assert small.getpixel((12, 11)) == pytest.approx((188, 150, 115, 255), abs=1)
    assert small.getpixel((30, 11)) == small.getpixel((41, 11))
    art["顔の地色"].fill("M0 0H8V27H0Z", "#ffffff")
    assert Renderer(art).advance().preview().getpixel((3, 19)) == (255, 255, 255, 255)


def test_mask_sources_must_be_distinct_bases_in_this_drawing():
    art = Drawing(30, 30)
    base = art.layer("地色", folder="ベタ/髪")
    child = art.layer("柄", clip=base)
    other = Drawing(30, 30).layer("他の絵")
    for kwargs in [
        {"mask_from": base, "clip": base},
        {"mask_from": child},
        {"mask_exclude": [base]},
        {"mask_from": base, "mask_exclude": [base]},
        {"mask_from": base, "mask_exclude": [other]},
        {"mask_from": base, "mask_exclude": [None]},
    ]:
        with pytest.raises(ValueError):
            art.layer("影", **kwargs)


def test_batch_uses_process_folders_and_keeps_explicit_parts(tmp_path):
    from batch import draw_plan
    from test_junctions import tip_plan

    plan = tip_plan(
        tmp_path,
        [[10, 20], [120, 20]],
        [[10, 50], [120, 50]],
        layer="前髪の線",
        folder="線画/髪",
    )
    art, _ = draw_plan(plan, tmp_path)
    art.face_layers(below=art["hair"])
    r = Renderer(art).advance()
    assert r.layers["hair"].folder == ("線画",)
    assert r.layers["前髪の線"].folder == ("線画", "髪")
    assert r.layers["画面左・目"].folder == ("表情", "画面左")
    assert r.layers["画面右・眉"].folder == ("表情", "画面右")
    save_psd(r, tmp_path / "ink.psd")
    assert [g.name for g in PSDImage.open(tmp_path / "ink.psd")] == [
        "資料",
        "表情",
        "線画",
    ]


def test_adding_foreground_namespaces_cross_folder_masks():
    from objects import _append

    art = Drawing(100, 72)
    obj = portrait()
    _append(art, obj, "前景/花/A", None)
    rendered = Renderer(art).advance()
    assert rendered.layers["前景/花/A・額の落ち影"].folder == (
        "前景",
        "花",
        "A",
        "影",
        "肌",
    )
    assert rendered.preview().tobytes() == Renderer(obj).advance().preview().tobytes()
