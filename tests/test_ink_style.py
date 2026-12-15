"""Style-driven pen sizes, reference calibration and width trial renders."""

from copy import deepcopy

import numpy as np
import pytest
from batch import draw_plan
from drawing import Drawing
from ink_style import resolve, trial
from PIL import Image, ImageDraw
from render import Renderer
from test_batch import command
from test_junctions import tip_plan


def _plan(tmp_path):
    plan = tip_plan(tmp_path, [[10, 30], [170, 30]], [[10, 65], [170, 65]])
    del plan["defaults"]["width"]
    plan["defaults"]["line_role"] = "outline"
    plan["strokes"][1]["line_role"] = "detail"
    return plan


def _pens(art):
    return [e for e in art.events if "pen_id" in e]


def _reference(tmp_path):
    im = Image.new("RGBA", (90, 72))
    pen = ImageDraw.Draw(im)
    pen.rectangle((40, 0, 89, 71), fill="#cb8a6f")
    pen.rectangle((36, 0, 39, 71), fill="#242424")
    pen.rectangle((60, 0, 61, 71), fill="#242424")
    im.save(tmp_path / "sample.png")
    return {
        "image": "sample.png",
        "span": [60, 90],
        "samples": {
            "outline": [[25, 12, 52, 12], [48, 55, 27, 41]],
            "detail": [[54, 20, 70, 20], [55, 55, 68, 55]],
        },
    }


def test_presets_preserve_style_proportions_and_explicit_widths(tmp_path):
    def sizes(preset, short=2400):
        style, _ = resolve({"preset": preset}, Drawing(3200, short), tmp_path)
        return style["widths"]

    fine, anime, comic, pop = map(sizes, ["delicate", "anime", "comic", "pop"])
    assert fine["outline"] < anime["outline"] < comic["outline"] < pop["outline"]
    assert anime["detail"] < anime["form"] < anime["outline"] < anime["accent"]
    assert comic["accent"] / comic["detail"] > anime["accent"] / anime["detail"]
    assert set(sizes("uniform").values()) == {3.2}
    assert sizes("anime", 1200)["outline"] == anime["outline"] / 2
    assert sizes("anime", 80)["detail"] == 1
    plan = _plan(tmp_path)
    plan["ink_style"] = {"preset": "pop", "widths": {"outline": 7, "detail": 2}}
    plan["defaults"]["width"] = 3.5
    plan["strokes"][1]["width"] = 0.9
    art, report = draw_plan(plan, tmp_path)
    assert [f["width"] for f in report["fits"]] == [3.5, 0.9]
    assert _pens(trial(art, 3)) == _pens(art)


def test_reference_samples_scale_to_subject_and_survive_resume(tmp_path):
    plan = _plan(tmp_path)
    plan["ink_style"] = {"preset": "anime", "reference": _reference(tmp_path)}
    art, report = draw_plan(plan, tmp_path)
    assert [p["width"] for p in _pens(art)] == pytest.approx([6, 3], abs=0.04)
    assert art.ink_width("form") == pytest.approx(6 * 3.2 / 3.8, abs=0.04)
    assert [s["width"] for s in report["samples"]["outline"]] == pytest.approx(
        [4, 4], abs=0.03
    )
    art.save(tmp_path / "ink.json")
    (tmp_path / "sample.png").unlink()
    del plan["ink_style"]
    plan.update(
        base="ink.json",
        strokes=[{"id": "c", "points": [[10, 84], [130, 84]], "priority": "new"}],
    )
    resumed, report = draw_plan(plan, tmp_path)
    assert report["ink_style"] == art.ink_style
    assert _pens(resumed)[-1]["width"] == art.ink_width("outline")
    assert _pens(resumed)[-1]["line_role"] == "outline"
    assert "sample.png" not in (tmp_path / "ink.json").read_text()


def test_ambiguous_or_incomplete_samples_are_reported_and_fall_back(tmp_path):
    ref = _reference(tmp_path)
    ref["samples"]["detail"] = [
        [54, 20, 70, 20],
        [2, 22, 84, 22],
        [38, 13, 50, 13],
        [5, 35, 25, 35],
        [-1, 0, 12, 0],
    ]
    style, checks = resolve({"reference": ref}, Drawing(2400, 3200), tmp_path)
    assert set(style["measured"]) == {"outline"}
    assert sum("error" in s for s in checks["detail"]) == 4
    assert style["widths"]["detail"] == pytest.approx(6 * 2.4 / 3.8, abs=0.04)
    ref["samples"].pop("outline")
    style, _ = resolve({"reference": ref}, Drawing(2400, 3200), tmp_path)
    assert not style["measured"]
    assert style["widths"]["form"] == 3.2


def test_preview_trials_match_rebatch_and_keep_fixed_sizes(tmp_path, monkeypatch):
    plan = _plan(tmp_path)
    plan["ink_style"] = {"reference": _reference(tmp_path), "widths": {"detail": 2.5}}
    art, _ = draw_plan(plan, tmp_path)
    saved = tmp_path / "ink.json"
    art.save(saved)
    original = saved.read_bytes()
    image = tmp_path / "trial.png"
    command(monkeypatch, "preview", saved, "--try-widths", 0.8, 1, 1.25, "-o", image)
    assert saved.read_bytes() == original
    with Image.open(image) as view:
        assert view.size == (art.width * 3, art.height)
        for i, mult in enumerate((0.8, 1, 1.25)):
            plan["ink_style"]["scale"] = mult
            other, _ = draw_plan(plan, tmp_path)
            assert _pens(other)[1]["width"] == 2.5
            assert _pens(other)[0]["width"] == pytest.approx(6 * mult, abs=0.04)
            panel = view.crop((i * art.width, 0, (i + 1) * art.width, art.height))
            assert panel.tobytes() == Renderer(other).advance().preview().tobytes()
    with pytest.raises(ValueError, match="positive finite"):
        command(monkeypatch, "preview", saved, "--try-widths", 0, "-o", image)


def test_legacy_width_and_shared_tip_geometry_are_preserved(tmp_path):
    plan = tip_plan(
        tmp_path, [[20, 60], [90, 60]], [[100, 10], [100, 52]], join={"with": "a"}
    )
    del plan["defaults"]["width"]
    legacy, _ = draw_plan(plan, tmp_path)
    assert [p["width"] for p in _pens(legacy)] == [1, 1]
    assert legacy.ink_style is None
    plan["ink_style"] = {"preset": "comic", "scale": 14}
    plan["strokes"][0]["line_role"] = "outline"
    plan["strokes"][1]["line_role"] = "detail"
    styled, _ = draw_plan(plan, tmp_path)
    a, b = _pens(styled)
    assert a["width"] > b["width"]
    assert styled.anchors == legacy.anchors
    assert [p["motion"] for p in _pens(legacy)] == [a["motion"], b["motion"]]
    assert b["trims"][0]["tip"] == b["trims"][1]["tip"] == [100, 60]
    before = deepcopy(styled.events)
    Renderer(trial(styled, 1.25)).advance()
    assert styled.events == before


def test_separation_measures_actual_width_including_pressure(tmp_path):
    plan = tip_plan(
        tmp_path, [[15, 21], [95, 21]], [[15, 24], [95, 24]], separate=["a"]
    )
    plan["defaults"]["brush"] = "round"
    plan["strokes"][0]["pressure"] = [1, 2.1, 1]
    with pytest.raises(ValueError, match="visible gap"):
        draw_plan(plan, tmp_path)
    plan["defaults"]["width"] = 4
    plan["strokes"][0]["pressure"] = [0.25, 0.4, 0.3]
    _, report = draw_plan(plan, tmp_path)
    assert report["fits"][1]["separate"][0]["gap"] == pytest.approx(0.2, abs=0.01)


@pytest.mark.parametrize(
    "spec",
    [
        {"preset": "unknown"},
        {"scale": -1},
        {"widths": {"detail": np.nan}},
        {"widths": {"outer": 2}},
        {"reference": {"image": "a", "span": [0, 20]}},
    ],
)
def test_rejects_invalid_pen_settings(tmp_path, spec):
    with pytest.raises(ValueError):
        resolve(spec, Drawing(20, 30), tmp_path)
