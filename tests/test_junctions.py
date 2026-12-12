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
