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
