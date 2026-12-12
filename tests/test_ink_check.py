import json
import sys

import numpy as np
import pytest
from batch import draw_plan
from cleanup import repair
from ink_check import inspect
from main import main
from PIL import Image
from test_linework import lens, reviewed


def command(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["main", "ink-check", *map(str, args)])
    main()


def test_missing_arc_fails_even_with_visible_guide_then_passes_after_redraw(
    tmp_path, monkeypatch
):
    plan, page = reviewed(tmp_path, lens())
    guide = tmp_path / "rough.png"
    source, out = tmp_path / "ink.json", tmp_path / "check"
    row = plan["strokes"].pop()
    plan["finish"] = False
    art, _ = draw_plan(plan, tmp_path)
    art.save(source)
    args = (source, "--rough", guide, "-o", out)
    with pytest.raises(SystemExit) as exc:
        command(monkeypatch, *args)
    assert exc.value.code == 1
    report = json.loads((out / "report.json").read_text())
    assert not report["passed"]
    assert report["matched"] == 1 and report["total"] == 2
    assert report["issues"][0]["line"] == row["line"]
    assert report["issues"][0]["kind"] == "missing"
    assert report["issues"][0]["pens"] == []
    assert Image.open(out / "overlay.png").size == (170, 90)
    assert report["source"] == page["source"]
    plan.update(strokes=[row], base="ink.json", finish=True)
    final, _ = draw_plan(plan, tmp_path)
    final.save(tmp_path / "repaired.json")
    command(monkeypatch, tmp_path / "repaired.json", *args[1:])
    passed = json.loads((out / "report.json").read_text())
    assert passed["passed"] and passed["matched"] == 2
    assert passed["history"] != report["history"]
    assert not passed["drift"] and not passed["missing"]


def test_a_single_shortcut_never_accounts_for_two_arcs(tmp_path):
    plan, _ = reviewed(tmp_path, lens())
    plan["strokes"] = [
        {"id": "chord", "points": [[12, 45], [149, 45]], "priority": "new"}
    ]
    art, _ = draw_plan(plan, tmp_path)
    report, _ = inspect(art, tmp_path / "rough.png")
    assert report["missing"] and report["drift"] and not report["matched"]
    assert {r["line"] for r in report["issues"] if r["kind"] == "missing"} == {
        "L1",
        "L2",
    }
    assert any(
        r["kind"] == "drift" and r["pens"] == ["chord"] for r in report["issues"]
    )


def parallel(tmp_path):
    alpha = np.zeros((52, 140), np.uint8)
    alpha[[11, 14], 10:130] = 255
    return reviewed(tmp_path, alpha)


def test_corrections_replace_only_the_named_run_and_require_new_geometry(tmp_path):
    plan, page = parallel(tmp_path)
    move = [[10.9, 21.5], [129.1, 21.5]]
    plan["strokes"][0] = {
        "id": "new",
        "points": move,
        "covers": ["L1"],
        "priority": "new",
    }
    plan["strokes"][1]["layer"] = "other"
    art, _ = draw_plan(plan, tmp_path)
    guide = tmp_path / "rough.png"
    record = {
        "source": page["source"],
        "edits": [{"line": "L1", "reason": "Adjust spacing", "points": move}],
    }
    before, _ = inspect(art, guide)
    assert before["drift"] and before["missing"]
    after, _ = inspect(art, guide, corrections=record)
    assert after["passed"] and after["lines"]["L1"]["original_to_ink"] > 9
    art["other"].set(visible=False)
    assert inspect(art, guide, corrections=record)[0]["issues"][0]["line"] == "L2"
    with pytest.raises(ValueError, match="different rough"):
        inspect(art, guide, corrections=dict(record, source="x"))
    record["edits"][0]["points"] = []
    with pytest.raises(ValueError, match="replacement"):
        inspect(art, guide, corrections=record)
    with pytest.raises(ValueError, match="tolerance"):
        inspect(art, guide, tolerance=float("nan"))


def test_post_merge_visibility_masks_erasures_and_cleanup_are_rechecked(tmp_path):
    plan, _ = parallel(tmp_path)
    plan["strokes"][1]["layer"] = "part"
    plan["merges"] = [{"from": "part", "into": "ink", "priority": "new"}]
    guide = tmp_path / "rough.png"
    art, _ = draw_plan(plan, tmp_path)
    assert inspect(art, guide)[0]["passed"]
    # Even a generous geometric tolerance cannot replace a missing pen by
    # its labeled neighbor. A fill or hidden helper is never counted.
    art.layer("flat", below=art["ink"]).wash("#fff000")
    art.layer("helper", visible=False).stroke("M10 11H130", "#000", 2)
    index = next(i for i, e in enumerate(art.events) if e.get("pen_id") == "L1")
    repair(art, [{"stroke": index, "kind": "duplicate"}], 3)
    assert not inspect(art, guide, tolerance=5)[0]["passed"]
    art["ink"].stroke("M50 5V24", "#000", 18, erase=True)
    art["ink"].mask("M90 5V24", width=15)
    report, _ = inspect(art, guide)
    assert report["lines"]["L2"]["missing"] >= 20


def test_trimmed_tail_is_detected_even_if_a_layer_was_merged(tmp_path):
    plan, _ = parallel(tmp_path)
    plan["strokes"][1].update(trim=[{"back": "L1", "hide": "all"}])
    art, _ = draw_plan(plan, tmp_path)
    results, _ = inspect(art, tmp_path / "rough.png")
    assert results["matched"] == 1 and results["issues"][0]["line"] == "L1"


def test_overwrite_and_wrong_rough_are_rejected(tmp_path, monkeypatch):
    plan, _ = parallel(tmp_path)
    art, _ = draw_plan(plan, tmp_path)
    guide = tmp_path / "rough.png"
    art.save(tmp_path / "report.json")
    with pytest.raises(ValueError, match="separate"):
        command(monkeypatch, tmp_path / "report.json", "--rough", guide, "-o", tmp_path)
    Image.new("L", (140, 52), 255).save(guide)
    with pytest.raises(ValueError, match="source"):
        inspect(art, guide)


def test_eye_interiors_are_saved_for_paint_and_nearby_locks_remain_required(tmp_path):
    from drawing import Drawing

    plan, page = parallel(tmp_path)
    eye = plan["strokes"].pop()
    guide = tmp_path / "rough.png"
    plan["eye_paint"] = {"left": ["L2"]}
    art, _ = draw_plan(plan, tmp_path)
    art.save(tmp_path / "eyes.json")
    report, _ = inspect(Drawing.load(tmp_path / "eyes.json"), guide)
    assert report["passed"] and report["detected"] == 2 and report["total"] == 1
    assert list(report["lines"]) == ["L1"]
    assert report["eye_paint"]["left"]["L2"][0] == [
        page["points"][str(k)] for k in page["lines"]["L2"]["points"]
    ]
    plan.update(base="eyes.json", strokes=[eye])
    del plan["eye_paint"]
    with pytest.raises(ValueError, match="eye_paint"):
        draw_plan(plan, tmp_path)
    art["ink"].set(visible=False)
    assert inspect(art, guide)[0]["issues"][0]["line"] == "L1"


@pytest.mark.parametrize(
    "eyes", [{"left": ["L1"], "right": ["L1"]}, {"face": ["L1"]}, {"right": ["L99"]}]
)
def test_eye_paint_needs_unique_identifiable_runs(tmp_path, eyes):
    plan, _ = parallel(tmp_path)
    plan["eye_paint"] = eyes
    with pytest.raises(ValueError, match="eye"):
        draw_plan(plan, tmp_path)


def test_lower_lid_stays_mandatory_when_iris_shares_its_run(tmp_path):
    plan, _ = parallel(tmp_path)
    plan["eye_paint"] = {"left": [{"line": "L2", "keep": [[31, 14.5], [100, 14.5]]}]}
    plan["strokes"][1] = {
        "id": "lid",
        "points": [[31, 14.5], [100, 14.5]],
        "covers": ["L2"],
        "priority": "new",
    }
    art, _ = draw_plan(plan, tmp_path)
    report, _ = inspect(art, tmp_path / "rough.png")
    assert report["passed"] and len(report["eye_paint"]["left"]["L2"]) == 2
    plan["strokes"].pop()
    art, _ = draw_plan(plan, tmp_path)
    assert not inspect(art, tmp_path / "rough.png")[0]["passed"]


def test_eyelid_and_brow_stay_out_of_ink_until_paint(tmp_path):
    alpha = np.zeros((90, 160), np.uint8)
    alpha[[20, 39, 61], 10:145] = 255
    plan, _ = reviewed(tmp_path, alpha)
    plan.update(
        eye_paint={"left": ["L2"]},
        brow_paint={"left": ["L1"]},
        strokes=plan["strokes"][2:],
    )
    art, _ = draw_plan(plan, tmp_path)
    report, _ = inspect(art, tmp_path / "rough.png")
    assert report["passed"] and report["total"] == 1
    assert "L2" in report["eye_paint"]["left"] and "L1" in report["brow_paint"]["left"]
    assert all(e.get("rough_line") not in ("L1", "L2") for e in art.events)
    art.stage("paint")
    face = art.face_layers(below=art["ink"])
    assert face["left"]["eye"].name != face["left"]["brow"].name
    assert face["left"]["eye"].name != face["right"]["eye"].name
    plan["brow_paint"]["left"] = ["L2"]
    with pytest.raises(ValueError, match="repeated"):
        draw_plan(plan, tmp_path)
