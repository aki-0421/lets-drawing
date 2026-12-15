import numpy as np
from linework import detect, simplify
from PIL import Image, ImageDraw
from points import candidates


def lens():
    image = Image.new("L", (170, 90))
    x = np.arange(10, 151)
    for sign in (-1, 1):
        y = np.rint(45 + sign * 25 * np.sin(np.pi * (x - 10) / 140))
        ImageDraw.Draw(image).line(list(zip(x.tolist(), y.tolist())), 255)
    return np.asarray(image)


def test_both_sides_of_a_closed_lock_have_independent_landmarks_and_shared_tips():
    alpha = lens()
    points, lines = candidates(alpha, (0, 0, 170, 90))
    assert len(lines) == 2
    a, b = (row["points"] for row in lines.values())
    assert {a[0], a[-1]} == {b[0], b[-1]}
    assert len(set(a) & set(b)) == 2
    assert min(y for _, y in points.values()) < 22
    assert max(y for _, y in points.values()) > 68
    _, part = candidates(alpha, (55, 5, 65, 27), step=3)
    assert len(part) == 1
    key = next(iter(part))
    assert part[key]["partial"] and lines[key]["box"] == part[key]["box"]


def test_parallel_lines_and_isolated_dot_survive_the_same_neighborhood():
    alpha = np.zeros((24, 120), np.uint8)
    alpha[[3, 6], 3:116] = 255
    alpha[19, 5] = 255
    for step in (3, 12):
        points, lines = candidates(alpha, (0, 0, 120, 24), step)
        assert len(lines) == 3
        assert {y for _, y in points.values()} == {3.5, 6.5, 19.5}
        assert not set(lines["L1"]["points"]) & set(lines["L2"]["points"])


def test_bends_get_more_landmarks_and_stabilization_retains_tips():
    x = np.arange(141)
    straight = np.column_stack((x, 30 + 0.2 * (-1) ** x))
    arc = detect(lens())[0]
    s, c = simplify(straight), simplify(arc)
    assert 2 < len(s) <= 7 and len(c) > 2 * len(s)
    assert np.array_equal(c[[0, -1]], arc[[0, -1]])
    assert np.max(np.abs(s[1:-1, 1] - 30)) < 0.1
    assert len(simplify(arc, step=2)) > len(c)


def test_crossing_arms_continue_and_tight_tip_turns_are_separate():
    image = Image.new("L", (110, 100))
    draw = ImageDraw.Draw(image)
    draw.line((10, 20, 90, 20), 255)
    draw.line((30, 5, 30, 40), 255)
    draw.line((20, 55, 90, 72, 20, 90), 255)
    paths = detect(np.asarray(image))
    assert len(paths) == 4
    assert any(np.ptp(p[:, 1]) < 1 for p in paths)
    assert any(np.ptp(p[:, 0]) < 1 for p in paths)


def reviewed(tmp_path, alpha):
    import json

    from points import read_rough

    file = tmp_path / "rough.png"
    Image.fromarray(255 - alpha).save(file)
    gray, data, source = read_rough(file, 205)
    coords, lines = candidates(data, (0, 0, *gray.size))
    page = {"source": source, "size": gray.size, "points": coords, "lines": lines}
    (tmp_path / "page.json").write_text(json.dumps(page))
    return {
        "stage": "ink",
        "pages": {"p": "page.json"},
        "rough": "rough.png",
        "finish": True,
        "defaults": {"width": 2, "layer": "ink"},
        "strokes": [{"id": name, "line": name, "priority": "new"} for name in lines],
    }, page


def test_lens_is_two_pen_actions_two_timeline_steps_and_one_fill(tmp_path):
    import pytest
    from batch import draw_plan
    from export import timeline
    from render import Renderer

    plan, page = reviewed(tmp_path, lens())
    plan["defaults"]["brush"] = "round"
    plan["strokes"][1]["reverse"] = True
    art, report = draw_plan(plan, tmp_path)
    pens = [e for e in art.events if "pen_id" in e]
    assert [e["rough_line"] for e in pens] == ["L1", "L2"]
    assert all(e["path"].count("M") == 1 and e["path"].count("C") >= 2 for e in pens)
    assert all(f["max"] <= 0.65 and not f["excluded"] for f in report["fits"])
    assert not report["merged"]
    assert all(e["pressure"] is None for e in pens)
    assert art.anchors["L1.start"] == art.anchors["L2.start"]
    frames = [i for i in timeline(art.events) if "pen_id" in art.events[i - 1]]
    assert len(frames) == 2
    pen = Renderer(art, hidden=["清書用下絵"])

    def rows():
        return np.flatnonzero(np.array(pen.preview())[:, 80, 3])

    pen.advance(frames[0])
    first = rows()
    assert np.ptp(first) < 5
    pen.advance()
    assert np.ptp(rows()) >= 48 and 45 not in rows()
    flat = art.layer("flat", below=art["ink"])
    flat.fill_contour(["L1", "L2"], "#aa1122")
    assert Renderer(art).advance().preview().getpixel((80, 45)) == (170, 17, 34, 255)
    ids = page["lines"]["L1"]["points"]
    plan["strokes"] = [{"id": "bad", "points": [ids[0], ids[-1]], "priority": "new"}]
    with pytest.raises(ValueError, match="skip a bend.*L1.*L2"):
        draw_plan(plan, tmp_path)


def test_close_edges_survive_merge_but_same_run_is_still_a_conflict(tmp_path):
    import pytest
    from batch import draw_plan
    from merge import Conflict

    alpha = np.zeros((30, 160), np.uint8)
    alpha[[10, 13], 10:-10] = 255
    plan, _ = reviewed(tmp_path, alpha)
    plan["defaults"]["width"] = 4
    plan["strokes"][1].update(layer="part", reverse=True)
    plan["merges"] = [{"from": "part", "into": "ink", "priority": "existing"}]
    art, report = draw_plan(plan, tmp_path)
    assert not report["merged"] and not any(e.get("trims") for e in art.events)
    plan["strokes"].append(dict(plan["strokes"][0], id="repeat"))
    with pytest.raises(Conflict):
        draw_plan(plan, tmp_path)


def test_edit_later_span_preserves_initial_curve_and_pressure(tmp_path):
    import pytest
    from batch import draw_plan
    from cleanup import repair
    from overlap import _controls

    alpha = np.zeros((100, 180), np.uint8)
    x = np.arange(8, 170)
    alpha[np.rint(46 + 14 * np.sin(x / 25)).astype(int), x] = 255
    plan, _ = reviewed(tmp_path, alpha)
    art, _ = draw_plan(plan, tmp_path)
    i = next(i for i, e in enumerate(art.events) if "pen_id" in e)
    c = _controls(art.events[i])
    assert len(c) > 1
    to = c[-1, -1] + [1, 0]
    repair(
        art,
        [{"kind": "gap", "stroke": i, "at": c[-1, -1].tolist(), "to": to.tolist()}],
        3,
    )
    assert np.allclose(_controls(art.events[i])[0], c[0])
    assert np.allclose(_controls(art.events[i])[-1, -1], to)
    plan["defaults"]["pressure"] = [0.55, 1, 0.55]
    plan["strokes"].append(
        {
            "id": "clip",
            "points": [[140, 1], [140, 99]],
            "priority": "new",
            "trim": [{"back": "L1", "hide": "end"}],
        }
    )
    art, _ = draw_plan(plan, tmp_path)
    piece = next(e["trims"][0]["pieces"][0] for e in art.events if "trims" in e)
    assert piece["path"].count("C") >= 2
    assert _controls(piece)[-1, -1, 0] == pytest.approx(140, abs=0.001)
    assert piece["pressure"][-1] > plan["defaults"].get("pressure", [0.55])[-1]


def test_slanted_antialiased_edges_do_not_form_a_ladder_of_loops():
    y, x = np.indices((100, 160))
    height = 0.28 * x + 17.43
    gap = 3
    tone = np.maximum.reduce(
        [230 * np.exp(-0.5 * ((y - height - k) / 0.83) ** 2) for k in (0, gap)]
    ).astype(np.uint8)
    # Their partially transparent edges cross the threshold repeatedly.
    old = (tone > 50).astype(np.uint8)
    assert len(np.unique(old.sum(axis=0))) > 1
    paths = detect(np.where(tone > 50, tone, 0), tone)
    assert len(paths) == 2
    for path, offset in zip(sorted(paths, key=lambda p: p[:, 1].mean()), (0, gap)):
        inside = path[8:-8]
        error = inside[:, 1] - 0.5 - (0.28 * (inside[:, 0] - 0.5) + 17.43 + offset)
        assert np.std(error) < 0.14 and abs(error.mean()) < 0.11


def test_pale_continuation_uses_original_tone_but_isolated_paper_noise_does_not_seed_a_stroke():
    tone = np.zeros((66, 90), np.uint8)
    tone[20, 8:83] = 125
    tone[20, 16:32] = np.linspace(125, 38, 16)
    tone[20, 32:56] = 38
    tone[20, 56:72] = np.linspace(38, 125, 16)
    tone[48, 15:65] = 30
    paths = detect(np.where(tone > 50, tone, 0), tone)
    assert len(paths) == 1 and np.ptp(paths[0][:, 0]) > 70


def test_reviewed_continuation_is_one_pen_action_with_two_checked_runs(tmp_path):
    import pytest
    from batch import draw_plan
    from ink_check import inspect
    from linework import connect, continuations

    alpha = np.zeros((36, 130), np.uint8)
    alpha[20, 10:72] = 255
    alpha[20, 73:115] = 255
    plan, _ = reviewed(tmp_path, alpha)
    a, b = detect(alpha)
    assert continuations({"L1": a, "L2": b})[0]["lines"] == ["L1", "L2"]
    assert np.allclose(connect([a, b[::-1]])[:, 1], 20.5, atol=0.1)
    plan.update(
        strokes=[
            {"id": "long", "priority": "new", "lines": ["L1", "L2"], "reverse": True}
        ]
    )
    art, _ = draw_plan(plan, tmp_path)
    assert art.anchors["long.start"][0] > 110 and art.anchors["long.end"][0] < 11
    assert sum("pen_id" in e for e in art.events) == 1
    report, _ = inspect(art, tmp_path / "rough.png")
    assert report["matched"] == 2 and report["passed"]
    with pytest.raises(ValueError, match="continuation"):
        connect(detect(lens()))
    with pytest.raises(ValueError, match="continuation"):
        connect([a, b + [0, 7]])


def test_abrupt_bend_is_rejected_before_render_and_both_segments_are_required(
    tmp_path, monkeypatch
):
    import json
    import sys

    import pytest
    from batch import draw_plan
    from ink_check import inspect
    from main import main
    from turns import SharpTurn

    im = Image.new("L", (104, 64))
    ImageDraw.Draw(im).line((8, 55, 54, 15, 94, 15), 255)
    plan, page = reviewed(tmp_path, np.asarray(im))
    assert list(page["lines"]) == ["L1.0", "L1.1"]
    shared = page["lines"]["L1.0"]["points"][-1]
    assert shared == page["lines"]["L1.1"]["points"][0]
    assert np.linalg.norm(np.subtract(page["points"][str(shared)], [54, 15])) < 2
    plan["strokes"] = [{"id": "L1", "line": "L1", "priority": "new"}]
    file = tmp_path / "plan.json"
    file.write_text(json.dumps(plan))
    folder = tmp_path / "batch"
    monkeypatch.setattr(sys, "argv", ["main", "batch", str(file), "-o", str(folder)])
    with pytest.raises(SharpTurn, match="L1"):
        main()
    assert json.loads((folder / "turns.json").read_text())["segments"] == 2
    assert not (folder / "ink.json").exists()
    part = plan["strokes"][0]
    part["segment"] = 0
    art, _ = draw_plan(plan, tmp_path)
    assert not inspect(art, tmp_path / "rough.png")[0]["passed"]
    plan["strokes"].append(dict(part, id="next", segment=1))
    art, _ = draw_plan(plan, tmp_path)
    assert art.anchors["L1.end"] == art.anchors["next.start"]
    assert inspect(art, tmp_path / "rough.png")[0]["passed"]


def test_smooth_tight_arcs_are_not_concentrated_turns():
    from turns import corners

    for radius in (4, 9, 24):
        t = np.linspace(0, np.pi, 90)
        assert not corners(np.column_stack((radius * np.cos(t), radius * np.sin(t))))
