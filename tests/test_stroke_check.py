"""Regression coverage for part-shaped stamps and independent pen order."""

import json
import sys
from copy import deepcopy

import imageio_ffmpeg
import pytest
from batch import draw_plan
from drawing import Drawing
from export import save_movie
from main import main
from PIL import Image
from render import Renderer
from stroke_check import inspect
from test_junctions import tip_plan


def test_detects_closed_parts_flat_reuse_and_cutouts(tmp_path, monkeypatch):
    art = Drawing(100, 80)
    art.rough_id = "guide"
    back = art.layer("後ろ髪", folder="線画/髪")
    face = art.layer("顔の線", folder="線画/顔")
    base = art.layer("肌", folder="ベタ/肌", below=back)
    shape = "M10 40 Q50 100 90 40 Q50 0 10 40"
    back.stroke("M15 20v30h50z", "#321", 2, brush="round")
    face.stroke(shape, "#321", 2, brush="round")
    back.fill(shape, "#fff", erase=True)
    base.fill(shape, "#ffeeee")
    face.ellipse(30, 28, 2, 1, "#abc")
    path = tmp_path / "history.json"
    art.save(path)
    out = tmp_path / "check"
    monkeypatch.setattr(
        sys, "argv", ["draw", "stroke-check", str(path), "-o", str(out)]
    )
    with pytest.raises(SystemExit, match="closed_stroke"):
        main()
    report = json.loads((out / "report.json").read_text())
    assert not report["passed"]
    assert report["counts"] == {
        "closed_stroke": 2,
        "missing_motion": 2,
        "reused_flat": 1,
        "filled_ink": 1,
        "silhouette_erase": 1,
    }
    assert [r["event"] for r in report["issues"]] == [3, 4, 5, 7]
    assert report["issues"][1]["layer"] == face.name
    assert report["checkpoints"] == [
        {"stroke": 1, "until": 4},
        {"stroke": 2, "until": 5},
    ]
    with Image.open(out / "progress.png") as img:
        assert img.getpixel((4 + 15, 4 + 25))[0] < 100
        assert img.getpixel((4 + 50, 4 + 70)) == (255, 255, 255)
        assert img.getpixel((108 + 4 + 50, 4 + 70))[0] < 100


def _locks(tmp_path):
    plan = tip_plan(
        tmp_path, [[20, 60], [90, 60]], [[100, 10], [100, 52]], join={"with": "a"}
    )
    plan["defaults"]["brush"] = "round"
    plan["strokes"].append(
        {"id": "root", "points": ["@a.start", "@b.start"], "priority": "existing"}
    )
    return draw_plan(plan, tmp_path)[0]


def test_joined_open_lines_allow_bucket_boundaries_and_painting(tmp_path):
    art = _locks(tmp_path)
    ink = art["hair"]
    hair = art.layer("髪", folder="ベタ/髪", below=ink)
    hair.fill_contour(["a", "b", "root"], "#ec918b")
    art.layer("色トレス", clip=ink).wash("#85283b")
    ink.mask("M0 0H2V2Z")
    spot = art.layer("光", mask_from=hair, folder="光/髪", below=ink)
    spot.stroke("M50 35H65V42H50Z", "#fff", 4)
    spot.fill("M15 25H28V68Z", "#fff", erase=True)
    report, steps = inspect(art)
    assert report["passed"]
    assert report["tracked"] == report["strokes"] == 3
    assert [art.events[i - 1]["pen_id"] for i in steps] == ["a", "b", "root"]
    assert Renderer(art).advance().preview().getpixel((85, 51))[3] == 255


def test_detects_mixed_batches_without_rejecting_freehand_paint():
    art = Drawing(120, 80)
    art.layer("輪郭", folder="線画").stroke("M10 70Q54 8 80 30T110 5", "#123", 2)
    extra = art.layer("detail")
    extra.stroke("M10 20h3v2z", "#321", 1)
    assert inspect(art)[0]["passed"]
    assert inspect(art, ["detail"])[0]["counts"] == {"closed_stroke": 1}
    art.rough_id = "used-a-batch"
    assert inspect(art)[0]["counts"] == {"missing_motion": 1}
    with pytest.raises(ValueError, match="Unknown ink"):
        inspect(art, ["typo"])


@pytest.mark.parametrize("action", ["export", "timelapse"])
def test_cli_stops_new_stamps_but_replays_saved_histories(
    tmp_path, monkeypatch, action
):
    recipe = tmp_path / "art.py"
    recipe.write_text(
        "from drawing import Drawing\nart = Drawing(32, 32)\n"
        'art.layer("顔", folder="線画/顔").stroke("M5 6h20v20z", "#112", 2)\n'
    )
    path = tmp_path / "result.mp4" if action == "timelapse" else tmp_path / "result"
    argv = ["draw", action, str(recipe), "-o", str(path)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert not list(tmp_path.glob("result*"))
    art = Drawing(32, 32)
    art.layer("顔", folder="線画/顔").stroke("M5 6h20v20z", "#112", 2)
    history = tmp_path / "old.json"
    art.save(history)
    argv[2] = str(history)
    main()
    assert path.with_suffix(".mp4" if action == "timelapse" else ".psd").is_file()


def test_guide_free_movie_keeps_every_lift_and_the_original_history(tmp_path):
    art = _locks(tmp_path)
    before = deepcopy(art.events)
    path = tmp_path / "lifts.mp4"
    # The first stroke waits for the second to trim both. Only two lifts clip ink.
    width, _, frames = save_movie(art, path, fps=4, hide_guides=True)
    assert frames == 4 + 5 + 12
    video = imageio_ffmpeg.read_frames(str(path))
    next(video)
    body = list(video)[4:-12]
    assert body[0][3 * (60 * width + 12)] > 225
    assert body[0][3 * (60 * width + 70)] < 80
    assert body[0][3 * (30 * width + 100)] > 225
    assert body[2][3 * (30 * width + 100)] < 80
    assert art.events == before
