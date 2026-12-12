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
