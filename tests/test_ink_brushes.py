"""Brush choices in point batches, geometric checks and region filling."""

from copy import deepcopy

import numpy as np
import pytest
from batch import draw_plan
from drawing import Drawing
from export import playback, timeline
from regions import Regions
from render import Renderer, rgba
from test_junctions import tip_plan


def _pens(art):
    return [e for e in art.events if "pen_id" in e]


def test_brush_follows_roles_until_overridden_or_replaced(tmp_path):
    plan = tip_plan(tmp_path, [[10, 25], [142, 25]], [[10, 63], [120, 63]])
    plan["ink_style"] = {"brush": "pencil", "brushes": {"detail": "maru_pen"}}
    plan["strokes"][0].update(line_role="detail")
    plan["strokes"][1].update(seed=37, grain_scale=1.5)
    art, report = draw_plan(plan, tmp_path)
    assert [r["brush"] for r in report["fits"]] == ["maru_pen", "pencil"]
    first, second = _pens(art)
    assert first["pressure"] and second["pressure"]
    assert (second["brush"], second["seed"], second["grain_scale"]) == (
        "pencil",
        37,
        1.5,
    )
    art.save(tmp_path / "ink.json")
    del plan["ink_style"]
    plan.update(
        base="ink.json",
        strokes=[
            {"id": "c", "points": [[15, 80], [130, 80]], "priority": "new"},
            {
                "id": "d",
                "points": [[15, 98], [130, 98]],
                "priority": "new",
                "brush": "round",
            },
        ],
    )
    resumed, _ = draw_plan(plan, tmp_path)
    assert resumed.ink_brush("detail") == "maru_pen"
    assert _pens(resumed)[-2]["brush"] == "pencil"
    assert "brush" not in _pens(resumed)[-1]
    plan["defaults"].update(brush="brush_pen", pressure=None)
    override, _ = draw_plan(plan, tmp_path)
    assert _pens(override)[-2]["brush"] == "brush_pen"
    assert _pens(override)[-2]["pressure"] is None
    assert _pens(override)[:2] == _pens(resumed)[:2]


@pytest.mark.parametrize(
    "style",
    [
        {"brush": "unknown"},
        {"brushes": {"outline": "missing"}},
        {"brushes": {"arm": "round"}},
        {"brushes": []},
    ],
)
def test_invalid_tip_settings_are_rejected(tmp_path, style):
    plan = tip_plan(tmp_path, [[10, 25], [142, 25]], [[10, 63], [120, 63]])
    plan["ink_style"] = style
    with pytest.raises(ValueError, match="brush"):
        draw_plan(plan, tmp_path)


def test_directional_width_for_separated_parallel_pens(tmp_path):
    plan = tip_plan(
        tmp_path, [[15, 21], [95, 21]], [[15, 24], [95, 24]], separate=["a"]
    )
    plan["defaults"].update(brush="calligraphy", angle=0, width=6)
    _, report = draw_plan(plan, tmp_path)
    assert report["fits"][1]["separate"][0]["gap"] == pytest.approx(
        3 - 6 * 0.16, abs=0.02
    )
    plan["defaults"]["angle"] = 90
    with pytest.raises(ValueError, match="visible gap"):
        draw_plan(plan, tmp_path)


@pytest.mark.parametrize(
    "name", ["pencil", "real_g_pen", "sketch_pencil", "charcoal", "colored_pencil"]
)
def test_paper_holes_do_not_open_a_bucket_or_seal_an_intentional_gap(name):
    art = Drawing(100, 80)
    layer = art.layer("contour")
    for line in ("M12 10H88", "M88 10V70", "M88 70H12", "M12 70V10"):
        layer.stroke(line, "#333", 3, pressure=None, brush=name, grain_scale=3)
    original = deepcopy(art.events)
    regions = Regions(art, [layer], close=0)
    assert regions.at(28, 30) != regions.at(5, 5)
    assert np.array_equal(
        np.asarray(regions.ink_alpha),
        np.asarray(Renderer(art).advance().preview())[:, :, 3],
    )
    assert art.events == original
    layer.mask("M52 3V18", 9)
    opened = Regions(art, [layer], close=0)
    assert opened.at(28, 30) == opened.at(5, 5)


@pytest.mark.parametrize("name", ["pencil", "brush_pen", "calligraphy", "dry_brush"])
def test_brush_survives_cuts_replay_and_partial_previews(tmp_path, name):
    plan = tip_plan(
        tmp_path, [[20, 60], [90, 60]], [[100, 10], [100, 52]], join={"with": "a"}
    )
    plan["defaults"].update(width=8, brush=name)
    art, _ = draw_plan(plan, tmp_path)
    art.save(tmp_path / "brush.json")
    loaded = Drawing.load(tmp_path / "brush.json")
    for scale in (1, 0.5):
        render = Renderer(loaded, scale)
        renderer = Renderer(loaded, scale)
        steps = timeline(art.events, spans={i + 1: 2 for i in renderer.centers})
        movie = list(playback(renderer, steps))
        image = render.advance().preview()
        assert rgba(movie[-1][0]).tobytes() == image.tobytes()
        assert np.asarray(image)[..., 3].max() > 0
        assert not np.asarray(image)[:, round(110 * scale) :, 3].any()
        assert image.tobytes() == Renderer(art, scale).advance().preview().tobytes()


def test_new_ink_defaults_to_textured_g_pen_and_respects_overrides(tmp_path):
    plan = tip_plan(tmp_path, [[10, 32], [150, 32]], [[10, 68], [130, 68]])
    plan["defaults"].pop("brush", None)
    art, report = draw_plan(plan, tmp_path)
    assert art.ink_brush() == "real_g_pen"
    assert all(p["brush"] == "real_g_pen" and p["pressure"] for p in _pens(art))
    assert {f["brush"] for f in report["fits"]} == {"real_g_pen"}
    expected = Renderer(art).advance().preview().tobytes()
    plan["defaults"]["brush"] = "real_g_pen"
    explicit, _ = draw_plan(plan, tmp_path)
    assert Renderer(explicit).advance().preview().tobytes() == expected
    del plan["defaults"]["brush"]
    plan["ink_style"] = {"preset": "anime", "brushes": {"detail": "pencil"}}
    plan["strokes"][1]["line_role"] = "detail"
    styled, _ = draw_plan(plan, tmp_path)
    assert [e["brush"] for e in _pens(styled)] == ["real_g_pen", "pencil"]
    assert styled.ink_brush("accent") == "real_g_pen"
    plan["defaults"]["brush"] = "round"
    plan["strokes"][1]["brush"] = "charcoal"
    override, _ = draw_plan(plan, tmp_path)
    assert [e.get("brush", "round") for e in _pens(override)] == ["round", "charcoal"]


def test_default_applies_only_to_new_ink_not_fill_mask_or_saved_round(tmp_path):
    art = Drawing(88, 80)
    ink = art.layer("main", folder="線画/顔")
    ink.stroke("M12 10H75", "#112233", 4, brush="round")
    legacy = Renderer(art).advance().preview().tobytes()
    art.save(tmp_path / "old.json")
    loaded = Drawing.load(tmp_path / "old.json")
    assert "brush" not in loaded.events[1]
    assert Renderer(loaded).advance().preview().tobytes() == legacy
    ink = loaded["main"]
    ink.stroke("M12 32H75", "#112233", 4)
    assert loaded.events[-1]["brush"] == "real_g_pen"
    ink.mask("M40 20V38", 3)
    ink.stroke("M20 20V40", "#000", 3, erase=True)
    loaded.layer("色トレス", clip=ink).stroke("M21 27H63", "#778899", 12)
    loaded.layer("明部", folder="光/髪").stroke("M15 72H75", "#fff", 3)
    assert all(
        "brush" not in e and e["pressure"] is None
        for e in loaded.events[3:]
        if e["op"] == "paint"
    )


@pytest.mark.parametrize("case", ["trim", "join", "anchor", "manual", "retrim"])
def test_default_brush_width_trials_update_cuts_and_anchors(tmp_path, case):
    from ink_style import trial

    second = [[100, 10], [100, 110]]
    first = [[14, 60], [164, 60]]
    if case == "join":
        plan = tip_plan(
            tmp_path, [[20, 60], [90, 60]], [[100, 10], [100, 52]], join={"with": "a"}
        )
    elif case in ("anchor", "manual"):
        plan = tip_plan(tmp_path, [[14, 60], [90, 60]], ["@a.end", [125, 97]])
        if case == "manual":
            plan["strokes"][1]["pressure"] = [0.06, 1, 0.08]
    elif case == "retrim":
        plan = tip_plan(
            tmp_path, [[12, 60], [95, 60]], second, retrim=[{"back": "a", "end": "end"}]
        )
    else:
        plan = tip_plan(tmp_path, first, second, trim=[{"back": "a", "hide": "end"}])
    plan["ink_style"] = {"preset": "anime", "scale": 12}
    del plan["defaults"]["width"]
    art, _ = draw_plan(plan, tmp_path)
    art.save(tmp_path / "before.json")
    loaded = Drawing.load(tmp_path / "before.json")
    original = deepcopy(loaded.events)
    for factor in (0.8, 1.25, 2):
        scaled = trial(loaded, factor)
        plan["ink_style"]["scale"] = 12 * factor
        fresh, _ = draw_plan(plan, tmp_path)
        assert (
            Renderer(scaled).advance().preview().tobytes()
            == Renderer(fresh).advance().preview().tobytes()
        )
        assert loaded.events == original
