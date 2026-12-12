from itertools import pairwise

import numpy as np
from curves import fit_curve, smooth_path
from drawing import Drawing
from inking import pen_order, trace
from PIL import Image, ImageDraw


def test_long_arc_is_a_single_tangent_continuous_stroke():
    t = np.linspace(0, np.pi * 1.5, 240)
    points = np.rint(np.column_stack((80 * np.cos(t), 80 * np.sin(t))))
    spans = fit_curve(points)
    assert np.array_equal(spans[0, 0], points[0])
    assert np.array_equal(spans[-1, -1], points[-1])
    assert len(spans) < len(points) // 8
    for a, b in pairwise(spans):
        assert np.array_equal(a[-1], b[0])
        left, right = a[-1] - a[-2], b[1] - b[0]
        assert np.dot(left, right) > 0
        assert np.allclose(left / np.linalg.norm(left), right / np.linalg.norm(right))
    path = smooth_path(points)
    assert path.count("M") == 1 and "L" not in path
    art = Drawing(300, 300)
    art.layer("arc").stroke(path, "#000", 2)
    assert len(art.events) == 2


def test_t_junction_continues_through_main_stroke_and_lifts_for_branch(tmp_path):
    im = Image.new("L", (80, 90), 255)
    p = ImageDraw.Draw(im)
    p.line([(12, 40), (72, 40)], fill=0)
    p.line([(44, 40), (44, 80)], fill=0)
    f = tmp_path / "t.png"
    im.save(f)
    art = Drawing(80, 90)
    lines = trace(f, art)
    assert len(lines) == 2
    ordered = list(pen_order(lines, (72, 40), flow=(-1, 0)))
    assert ordered[0].start[0] > 70 and ordered[0].end[0] < 14
    assert ordered[1].end[1] > 79
    assert ordered[0].path.count("M") == 1
    assert np.allclose(ordered[0].reversed().reversed().curves, ordered[0].curves)


def test_stabilization_reduces_hand_shake_without_drifting_off_a_bend():
    from curves import stabilize_points

    x = np.arange(180)
    arc = 50 + 20 * np.sin(x / 40)
    noisy = np.column_stack((x, arc + 1.25 * np.sin(2 * np.pi * x / 7)))
    stable = stabilize_points(noisy, 4)
    assert np.std(stable[:, 1] - arc) < 0.25 * np.std(noisy[:, 1] - arc)
    assert np.allclose(stable[[0, -1]], noisy[[0, -1]])
    assert np.array_equal(stabilize_points(noisy, 0), noisy)
    corner = [(0, 0), (10, 0), (20, 0), (20, 10), (20, 20)]
    assert np.allclose(stabilize_points(corner, 5)[2], (20, 0))


def test_opt_in_stabilizer_keeps_one_pressure_event():
    d = Drawing(64, 64)
    path = "M3 20 L8 22 L11 19 L16 21 L22 19 L31 21 L43 19 L54 21 L61 20"
    d.layer("手直し").stroke(path, "#30223f", 3, pressure=[0.1, 1, 0.2], stabilize=5)
    mark = d.events[-1]
    assert len(d.events) == 2 and mark["path"].count("M") == 1
    assert mark["pressure"] == [0.1, 1, 0.2] and "C" in mark["path"]
