import json
import sys

import numpy as np
import pytest
from batch import draw_plan
from bezier import evaluate
from junctions import extend, prepare
from linework import reroute
from main import main
from PIL import Image, ImageDraw
from turns import breaks, split_runs


def straight(start, end, n=60):
    return np.linspace(start, end, n)


def test_ownership_of_a_long_contour_survives_two_nearby_forks():
    trunk = straight([40, 0], [40, 60])
    a = straight([68, 15], [40, 60])
    b = straight([64, 31], [40, 75])
    first = np.vstack([a, straight([40, 60], [40, 75])[1:]])
    second = np.vstack([b, straight([40, 75], [40, 119])[1:]])
    result = reroute([trunk, first, second])
    assert np.ptp(result[0][:, 0]) == 0
    assert result[0][-1, 1] == 119
    assert result[1][-1, 1] == 60 and result[2][-1, 1] == 75
    assert sum(len(p) for p in result) == sum(len(p) for p in (trunk, first, second))


def test_center_out_prediction_distinguishes_a_shallow_fold_from_an_arc():
    p = np.vstack([straight([5, 2], [5, 34]), straight([5, 34], [17, 65])[1:]])
    (cut,) = breaks(p)
    assert cut["prediction_error"] > 1 and abs(cut["at"][1] - 34) < 1
    parts, _ = split_runs({"L6": p})
    assert list(parts) == ["L6.0", "L6.1"]
    assert np.array_equal(parts["L6.0"][-1], parts["L6.1"][0])
    u = np.linspace(0, np.pi, 220)
    assert not breaks(28 * np.column_stack([np.cos(u), np.sin(u)]))


def test_near_tangent_convergence_is_not_a_crossing():
    stem = straight([10.0, 35.0], [125.0, 35.0], 116)
    branch = straight([10.0, 20.0], [95.0, 35.0], 86)
    shapes, hits, uncertain = prepare({"L1": stem, "L2": branch})
    assert not hits
    assert uncertain[0]["reason"] == "approach"
    assert shapes["L2"][-1, -1, 1] < 35
    assert np.allclose(shapes["L1"][:, :, 1], 35)


def test_extend_changes_only_the_domain_of_the_cubic():
    c = np.array([[[10, 20], [20, 10], [30, 10], [40, 20]]], float)
    d = straight([45, 0], [45, 90], 4)[None]
    # The hint deliberately lies far from the real contact.
    result = extend(c, [d], [44, 32])
    assert result[-1, -1, 0] == pytest.approx(45)
    assert result[-1, -1, 1] != pytest.approx(32)
    t = np.linspace(0, 1, 50)
    assert np.allclose(evaluate(c, t), evaluate(result, t * 30 / 35), atol=1e-5)
    with pytest.raises(ValueError, match="intersection"):
        extend(c, [d - [40, 0]], [40, 21])


def test_suggestion_solves_junctions_before_batch_and_can_select_one_line(
    tmp_path, monkeypatch
):
    pic = Image.new("L", (155, 100), 255)
    pen = ImageDraw.Draw(pic)
    pen.line((12, 32, 143, 32), 0, 2)
    pen.line((68, 32, 68, 90), 0, 2)
    rough = tmp_path / "rough.png"
    pic.save(rough)

    def suggest(folder, *args):
        monkeypatch.setattr(
            sys,
            "argv",
            ["main", "suggest", str(rough), "-o", str(tmp_path / folder), *args],
        )
        main()
        assert (tmp_path / folder / "intersections.png").exists()
        return json.loads((tmp_path / folder / "points.json").read_text())

    data = suggest("page")
    assert len(data["intersections"]) == 1
    hit = data["intersections"]["J1"]
    assert hit["kind"] == "T" and hit["extended"]
    assert np.linalg.norm(np.subtract(hit["at"], [68.5, 33])) < 1
    key = hit["lines"][0]
    selected = suggest("single", "--line", key)
    assert list(selected["lines"]) == [key]
    assert selected["lines"][key]["samples"][0] == key + "#0"
    plan = {
        "rough": "rough.png",
        "stage": "ink",
        "pages": {"p": "page/points.json"},
        "strokes": [
            {"id": k, "line": k, "layer": "ink", "priority": "new"}
            for k in data["lines"]
        ],
    }
    art, report = draw_plan(plan, tmp_path)
    assert hit["at"] in [art.anchors[key + suffix] for suffix in (".start", ".end")]
    for row in report["fits"]:
        assert np.array_equal(
            np.array(row["controls"]).reshape(-1, 4, 2), data["curves"][row["line"]]
        )


@pytest.mark.parametrize("through", [False, True])
def test_junction_landmarks_are_clear_even_in_an_isolated_crop(
    tmp_path, monkeypatch, through
):
    from points import candidates

    pic = Image.new("L", (125, 100), 255)
    pen = ImageDraw.Draw(pic)
    pen.line((10, 40, 110, 40), 0)
    pen.line((60, 10 if through else 40, 60, 90), 0)
    pic.save(tmp_path / "guide.png")
    coords, _ = candidates(255 - np.asarray(pic), (0, 0, *pic.size), step=2)
    assert all(
        np.linalg.norm(np.subtract(p, [60.5, 40.5])) > 5 for p in coords.values()
    )

    def suggest(*options):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "main",
                "suggest",
                str(tmp_path / "guide.png"),
                "--step",
                "2",
                "-o",
                str(tmp_path / "page"),
                *options,
            ],
        )
        main()
        return json.loads((tmp_path / "page/points.json").read_text())

    page = suggest()
    hit = page["intersections"]["J1"]
    assert hit["kind"] == ("cross" if through else "T")
    for key in hit["lines"]:
        row = page["lines"][key]
        assert row["points"] and not row["partial"]
        assert all(
            np.linalg.norm(np.subtract(page["points"][str(i)], hit["at"])) > 5
            for i in row["points"]
        )
    sparse = suggest("--step", "30")
    for key in hit["lines"]:
        row = sparse["lines"][key]
        # The terminating arm and each visible side of a crossing must
        # still supply a direction when only the chord endpoints are kept.
        arms = 1 if not through and key == hit["lines"][0] else 2
        assert len(row["points"]) >= 2 * arms
        distances = [
            np.linalg.norm(np.subtract(sparse["points"][str(i)], hit["at"]))
            for i in row["points"]
        ]
        assert min(distances) > 5
        assert sum(d < 7 for d in distances) >= arms
    selected = suggest("--line", hit["lines"][0], "--crop", "57", "37", "7", "7")
    assert not selected["points"]
    assert selected["lines"][hit["lines"][0]]["partial"]


def tip_plan(tmp_path, first, second, **options):
    from points import read_rough

    rough = tmp_path / "ink.png"
    pic = Image.new("L", (180, 130), 255)
    ImageDraw.Draw(pic).line((10, 60, 120, 60), 0)
    pic.save(rough)
    page = {"size": pic.size, "source": read_rough(rough, 205)[2], "points": {}}
    (tmp_path / "page.json").write_text(json.dumps(page))
    return {
        "stage": "locks",
        "rough": "ink.png",
        "pages": {"p": "page.json"},
        "defaults": {"layer": "hair", "width": 2, "color": "#000000"},
        "strokes": [
            {"id": "a", "points": first, "priority": "new"},
            {"id": "b", "points": second, "priority": "new", **options},
        ],
        "finish": True,
    }


@pytest.mark.parametrize("side", ["start", "end"])
def test_long_sweeps_are_cut_together_at_actual_hit_on_second_lift(tmp_path, side):
    from bezier import samples
    from drawing import Drawing
    from overlap import _controls
    from render import Renderer, rgba

    a = [[20, 60], [90, 60]]
    b = [[100, 10], [100, 52]]
    if side == "start":
        a.reverse()
    plan = tip_plan(tmp_path, a, b, join={"with": "a", "other": side, "near": [95, 72]})
    plan["defaults"]["brush"] = "round"
    art, report = draw_plan(plan, tmp_path)
    assert art.anchors["a." + side] == art.anchors["b.end"] == [100, 60]
    assert not report["merged"]
    assert len(report["fits"][-1]["trims"]) == 2
    pens = [e for e in art.events if "pen_id" in e]
    assert not pens[0].get("trims")
    for pen, cut in zip(pens, pens[-1]["trims"], strict=True):
        assert cut["back"] == pen["pen_id"]
        assert cut["tip"] == [100, 60]
        assert samples(_controls(pen))[2][-1] == pytest.approx(
            1.5 * samples(_controls(cut["pieces"][0]))[2][-1], abs=0.01
        )
    pos = art.events.index(pens[1])
    r = Renderer(art, hidden=["清書用下絵"]).advance(pos)
    assert r.preview().getpixel((125, 60))[3] > 200
    frame = rgba(r.in_progress(1))
    assert frame.getpixel((100, 76))[3] > 200 and frame.getpixel((125, 60))[3] > 200
    result = r.advance().preview()
    assert result.getpixel((125, 60))[3] == result.getpixel((100, 76))[3] == 0
    assert result.getpixel((100, 60))[3] > 200
    art.save(tmp_path / "out.json")
    assert (
        Renderer(Drawing.load(tmp_path / "out.json")).advance().preview().tobytes()
        == result.tobytes()
    )


def test_no_join_by_proximity_and_no_merge_for_separate_arms(tmp_path):
    from bezier import samples, subcurve
    from overlap import _controls

    plan = tip_plan(
        tmp_path,
        [[10, 20], [50, 27], [100, 31]],
        [[10, 24], [50, 31], [100, 35]],
        separate=["a"],
    )
    art, _ = draw_plan(plan, tmp_path)
    for mark in (e for e in art.events if "pen_id" in e):
        assert "trims" not in mark
        a = _controls(mark)
        full = _controls(mark["motion"])
        assert np.allclose(subcurve(full, *mark["motion"]["visible"]), a)
        assert samples(full)[2][-1] / samples(a)[2][-1] == pytest.approx(1.5, abs=0.001)
    row = plan["strokes"][1]
    row["points"] = [[10, 21], [50, 28], [100, 32]]
    with pytest.raises(ValueError, match="visible gap"):
        draw_plan(plan, tmp_path, allow_merge=True)
    row.pop("separate")
    row["join"] = {"with": "a"}
    with pytest.raises(ValueError, match="No crossing"):
        draw_plan(plan, tmp_path, allow_merge=True)


def test_reverse_fold_fails_before_output_but_gentle_s_survives(tmp_path, monkeypatch):
    from bezier import fit_run
    from turns import ReverseBend, check_bends

    x = np.arange(0, 136, 2)
    check_bends(fit_run(np.column_stack([x, 16 * np.sin(x / 24)]))[0], "gentle")
    points = [
        [25, 10],
        [26, 25],
        [30, 40],
        [37, 53],
        [47, 64],
        [50, 69],
        [50, 75],
        [48, 80],
    ]
    plan = tip_plan(tmp_path, points, [[0, 4], [90, 4]])
    plan["strokes"][0]["fit_error"] = 0.35
    file = tmp_path / "plan.json"
    out = tmp_path / "fail"
    for _ in range(2):
        file.write_text(json.dumps(plan))
        monkeypatch.setattr(
            sys, "argv", ["main", "batch", str(file), "-o", str(out), "--merge"]
        )
        with pytest.raises(ReverseBend, match="Reverse bend on a"):
            main()
        info = json.loads((out / "turns.json").read_text())
        assert (
            info["reason"] == "reverse_bend" and info["incoming"] * info["outgoing"] < 0
        )
        assert not (out / "ink.json").exists()
        points.reverse()


def test_separation_survives_a_saved_batch_and_protects_both_edges(tmp_path):
    from cleanup import repair
    from drawing import Drawing

    plan = tip_plan(
        tmp_path, [[15, 21], [95, 21]], [[15, 24], [95, 24]], separate=["a"]
    )
    plan["defaults"]["brush"] = "round"
    art, report = draw_plan(plan, tmp_path)
    assert report["fits"][-1]["separate"] == [{"with": "a", "gap": 1.0}]
    path = tmp_path / "separate.json"
    art.save(path)
    replay = Drawing.load(path)
    for i, mark in enumerate(replay.events):
        if "pen_id" in mark:
            with pytest.raises(ValueError, match="Keep separate edges"):
                repair(replay, [{"kind": "duplicate", "stroke": i}], 4)


def test_approaching_curves_remain_separate_even_when_sweeps_cross(tmp_path):
    from bezier import crossings
    from overlap import _controls

    plan = tip_plan(
        tmp_path,
        [[10, 10], [44, 20], [90, 30]],
        [[10, 40], [45, 38], [90, 34]],
        separate=["a"],
    )
    art, _ = draw_plan(plan, tmp_path)
    a, b = (e for e in art.events if "pen_id" in e)
    assert not crossings(_controls(a), _controls(b))
    assert crossings(_controls(a["motion"]), _controls(b["motion"]))
    assert "trims" not in b
    plan["strokes"][1].pop("separate")
    plan["strokes"][1]["join"] = {"with": "a", "part": "locks"}
    plan["strokes"][1]["layer"] = "side"
    with pytest.raises(ValueError, match="join_parts"):
        draw_plan(plan, tmp_path)
    plan["join_parts"] = {"locks": ["hair", "side"]}
    art, report = draw_plan(plan, tmp_path)
    end = art.anchors["a.end"]
    assert end == art.anchors["b.end"] and end[0] > 90
    assert all(c["tip"] == end for c in report["fits"][-1]["trims"])


def test_later_batch_retrims_saved_sweep_without_altering_the_old_frame(tmp_path):
    from drawing import Drawing
    from render import Renderer

    plan = tip_plan(tmp_path, [[12, 60], [95, 60]], [[99, 12], [99, 110]])
    plan["defaults"]["brush"] = "round"
    second = plan["strokes"].pop()
    old, _ = draw_plan(plan, tmp_path)
    path = tmp_path / "old.json"
    old.save(path)
    original = path.read_bytes()
    plan.update(base=path.name, strokes=[second], auto_retrim=["hair"])
    art, report = draw_plan(plan, tmp_path)
    (cut,) = report["fits"][0]["trims"]
    assert cut["from_motion"] and cut["retrim"]["end"] == "end"
    assert art.anchors["a.end"] == [99, 60]
    assert path.read_bytes() == original and art.events[: len(old.events)] == old.events
    at = next(i for i, e in enumerate(art.events) if e.get("pen_id") == "b")
    r = Renderer(art).advance(at)
    assert r.preview().getpixel((97, 60))[3] == 0
    assert r.advance().preview().getpixel((97, 60))[3] > 200
    assert r.preview().getpixel((103, 60))[3] == 0
    art.save(tmp_path / "later.json")
    assert (
        Renderer(Drawing.load(tmp_path / "later.json")).advance().preview().tobytes()
        == r.preview().tobytes()
    )


def test_retrim_preserves_hidden_middle_and_can_shorten_again(tmp_path):
    from render import Renderer

    plan = tip_plan(tmp_path, [[10, 60], [140, 60]], [[40, 20], [63, 95], [85, 20]])
    plan["defaults"]["brush"] = "round"
    plan["strokes"][1]["trim"] = [{"back": "a", "hide": "between"}]

    def crossing(name, x, action):
        return {"id": name, "priority": "new", "points": [[x, 15], [x, 110]], **action}

    plan["strokes"].extend(
        [
            crossing("c", 130, {"trim": [{"back": "a", "hide": "end"}]}),
            crossing("d", 138, {"retrim": [{"back": "a", "end": "end"}]}),
            crossing("e", 146, {"retrim": [{"back": "a", "end": "end"}]}),
            crossing("f", 142, {"retrim": [{"back": "a", "end": "end"}]}),
        ]
    )
    art, report = draw_plan(plan, tmp_path)
    assert art.anchors["a.end"] == [142, 60]
    for row, x in zip(report["fits"][3:], [138, 146, 142], strict=True):
        (cut,) = row["trims"]
        assert cut["retrim"]["at"] == [x, 60] and len(cut["visible"]) == 2
    result = Renderer(art).advance().preview()
    assert result.getpixel((63, 60))[3] == result.getpixel((144, 60))[3] == 0
    assert result.getpixel((140, 60))[3] > 200


def test_automatic_retrim_respects_separate_and_ignores_shallow_approach(tmp_path):
    plan = tip_plan(
        tmp_path, [[10, 50], [95, 50]], [[99, 10], [99, 85]], separate=["a"]
    )
    plan["auto_retrim"] = ["hair"]
    art, _ = draw_plan(plan, tmp_path)
    assert art.anchors["a.end"] == [95, 50]
    assert not any(e.get("trims") for e in art.events)
    plan["strokes"][1].update(retrim=[{"back": "a", "end": "end"}])
    with pytest.raises(ValueError, match="Cannot retrim"):
        draw_plan(plan, tmp_path)
    plan = tip_plan(tmp_path, [[10, 50], [95, 50]], [[97, 49.8], [147, 54.8]])
    plan["auto_retrim"] = ["hair"]
    art, _ = draw_plan(plan, tmp_path)
    assert art.anchors["a.end"] == [95, 50]


def test_retrim_against_first_side_of_a_pair_uses_the_final_tip(tmp_path):
    plan = tip_plan(
        tmp_path, [[20, 60], [90, 60]], [[100, 10], [100, 52]], join={"with": "a"}
    )
    plan["strokes"][0]["retrim"] = [{"back": "rear", "end": "end"}]
    plan["strokes"].insert(
        0, {"id": "rear", "points": [[55, 10], [55, 55]], "priority": "new"}
    )
    art, report = draw_plan(plan, tmp_path)
    assert art.anchors["rear.end"] == [55, 60]
    assert art.anchors["a.end"] == art.anchors["b.end"] == [100, 60]
    assert report["fits"][-1]["trims"][-1]["retrim"]["on"] == "a"
    # The overshoot beyond the tip is hidden when the pair is complete.
    plan["strokes"][0]["points"] = [[112, 10], [112, 55]]
    with pytest.raises(ValueError, match="No local crossings"):
        draw_plan(plan, tmp_path)


def test_auto_retrim_leaves_a_tip_that_already_meets_a_through_stroke(tmp_path):
    plan = tip_plan(tmp_path, [[20, 60], [91, 60]], [[91, 10], [91, 100]])
    plan["auto_retrim"] = ["hair"]
    plan["strokes"].append(
        {"id": "c", "priority": "new", "points": [[95, 10], [95, 100]]}
    )
    art, _ = draw_plan(plan, tmp_path)
    assert art.anchors["a.end"] == [91, 60]
    assert not art.events[-2].get("trims")
    plan["strokes"][-1]["retrim"] = [{"back": "a", "end": "end"}]
    art, _ = draw_plan(plan, tmp_path)
    assert art.anchors["a.end"] == [95, 60]


def test_another_stroke_cannot_reopen_a_path_across_a_protected_gap(tmp_path):
    plan = tip_plan(
        tmp_path, [[15, 45], [80, 45]], [[85, 5], [85, 100]], separate=["a"]
    )
    plan["strokes"].append(
        {
            "id": "c",
            "priority": "new",
            "points": [[90, 20], [90, 90]],
            "retrim": [{"back": "a", "end": "end"}],
        }
    )
    with pytest.raises(ValueError, match="visible gap"):
        draw_plan(plan, tmp_path)
