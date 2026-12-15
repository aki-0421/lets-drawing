"""Movie-only styling of the provisional portions of reviewed strokes."""

from copy import deepcopy

import numpy as np
import pytest
from batch import draw_plan
from export import playback, timeline
from render import Renderer, rgba
from test_junctions import tip_plan


def _round_plan(*args, **kwargs):
    # Fixed alpha assertions require opaque strokes all the way to each end.
    plan = tip_plan(*args, **kwargs)
    plan["defaults"]["brush"] = "round"
    return plan


def _frames(art, frames=2, scale=1):
    renderer = Renderer(art, scale, hidden=["清書用下絵"])
    spans = {i + 1: frames for i in renderer.centers}
    offsets = timeline(art.events, spans=spans)
    result = {}
    cursor = 0
    for snapshot, n in playback(renderer, offsets):
        end = offsets[cursor]
        assert offsets[cursor : cursor + n] == [end] * n
        cursor += n
        event = art.events[end - 1]
        key = event.get("pen_id", event["op"])
        result.setdefault(key, []).extend([np.asarray(rgba(snapshot))] * n)
    assert cursor == len(offsets)
    return result


def _orange(im):
    r, g, b, a = im.astype(int).T
    return ((r > 210) & (g > 60) & (g < 180) & (b < 45) & (a > 60)).T


def _dotted(row):
    assert _orange(row).any()
    assert (row[..., 3] == 0).any()
    assert np.all(row[row[..., 3] > 60, 0] > 200)


@pytest.mark.parametrize("other", ["start", "end"])
def test_only_tip_overruns_are_dotted_until_second_lift(tmp_path, other):
    first = [[20, 60], [90, 60]]
    if other == "start":
        first.reverse()
    plan = _round_plan(
        tmp_path, first, [[100, 10], [100, 52]], join={"with": "a", "other": other}
    )
    art, _ = draw_plan(plan, tmp_path)
    original = deepcopy(art.events)
    f = _frames(art)
    for frame in [*f["a"], f["b"][0]]:
        _dotted(frame[60, 104:138])
        assert np.all(frame[60, 26:97, :3] == 0)
        assert np.all(frame[60, 26:97, 3] > 200)
    _dotted(f["b"][0][64:84, 100])
    assert not _orange(f["b"][1]).any()
    assert not f["b"][1][60, 105:140, 3].any()
    assert art.events == original
    assert np.array_equal(f["b"][1], Renderer(art).advance().preview())
    # Ordinary previews keep the same full stroke as the original recipe.
    end = next(i for i, e in enumerate(art.events) if e.get("pen_id") == "b")
    assert Renderer(art, hidden=["清書用下絵"]).advance(end).preview().getpixel(
        (120, 60)
    ) == (0, 0, 0, 255)


def test_full_stroke_and_both_dotted_ends_appear_at_once(tmp_path):
    plan = _round_plan(tmp_path, [[40, 50], [120, 50]], [[15, 15], [25, 15]])
    art, _ = draw_plan(plan, tmp_path)
    f = _frames(art, 5)
    first, *held = f["a"]
    _dotted(first[50, 20:39])
    assert np.all(first[50, 40:120, 3] > 200)
    _dotted(first[50, 122:140])
    lift = held[0]
    assert all(np.array_equal(frame, lift) for frame in held)
    assert not _orange(lift).any()
    assert not lift[50, :37, 3].any()
    end = next(i for i, e in enumerate(art.events) if e.get("pen_id") == "b")
    assert np.array_equal(
        lift, Renderer(art, hidden=["清書用下絵"]).advance(end).preview()
    )


def test_multi_span_curve_is_complete_on_its_first_exposure(tmp_path):
    points = [[x, 63 + 15 * np.sin(x / 22)] for x in range(24, 157, 4)]
    plan = tip_plan(tmp_path, points, [[10, 10], [50, 10]])
    plan["strokes"][0]["fit_error"] = 0.4
    art, report = draw_plan(plan, tmp_path)
    assert report["fits"][0]["spans"] > 1
    first, *held = _frames(art, 10)["a"]
    # Compare all of the ink between the two caps, including every cubic join.
    assert np.array_equal(first[:, 27:153], held[-1][:, 27:153])
    assert all(np.array_equal(frame, held[0]) for frame in held)


def test_backward_visibility_keeps_each_future_cut_pending_until_its_own_lift(tmp_path):
    plan = _round_plan(
        tmp_path,
        [[10, 60], [155, 60]],
        [[35, 20], [55, 105], [75, 20]],
        trim=[{"back": "a", "hide": "between"}],
    )
    plan["strokes"].append(
        {
            "id": "c",
            "points": [[110, 10], [110, 102]],
            "priority": "new",
            "trim": [{"back": "a", "hide": "end"}],
        }
    )
    art, _ = draw_plan(plan, tmp_path)
    f = _frames(art)
    _dotted(f["a"][-1][60, 53:59])
    _dotted(f["a"][-1][60, 117:155])
    assert not f["b"][-1][60, 53:59, 3].any()
    _dotted(f["b"][-1][60, 117:155])
    assert not f["c"][-1][60, 117:155, 3].any()
    assert np.all(f["b"][-1][60, 80:100, 3] > 200)
    assert not _orange(f["c"][-1]).any()
    assert np.array_equal(f["c"][-1], Renderer(art).advance().preview())


def test_retrimmed_segment_is_solid_only_after_restoration(tmp_path):
    plan = _round_plan(
        tmp_path,
        [[10, 60], [130, 60]],
        [[80, 10], [80, 100]],
        trim=[{"back": "a", "hide": "end"}],
    )
    plan["strokes"].append(
        {
            "id": "c",
            "points": [[115, 10], [115, 102]],
            "priority": "new",
            "retrim": [{"back": "a", "end": "end", "max_distance": 40}],
        }
    )
    art, _ = draw_plan(plan, tmp_path)
    f = _frames(art)
    _dotted(f["a"][-1][60, 85:110])
    assert not f["b"][-1][60, 85:110, 3].any()
    assert np.all(f["c"][-1][60, 85:110, 3] > 200)
    assert not _orange(f["c"][-1]).any()
    assert np.array_equal(f["c"][-1], Renderer(art).advance().preview())


def test_legacy_stroke_with_future_layer_merge(tmp_path):
    plan = tip_plan(tmp_path, [[15, 55], [140, 55]], [[95, 55], [160, 55]])
    plan["strokes"][1].update(layer="cover")
    plan["merges"] = [{"from": "cover", "into": "hair", "priority": "new"}]
    art, _ = draw_plan(plan, tmp_path)
    for e in art.events:
        e.pop("motion", None)
    f = _frames(art, scale=0.5)
    _dotted(f["a"][-1][27, 50:69])
    assert not _orange(f["merge"][-1]).any()
    assert np.array_equal(f["merge"][-1], Renderer(art, 0.5).advance().preview())


def test_confirmed_pressure_and_color_stay_on_the_original_curve(tmp_path):
    plan = tip_plan(tmp_path, [[35, 55], [120, 55]], [[10, 15], [20, 15]])
    plan["strokes"][0].update(
        pressure=[0.2, 1.4, 0.5], width=10, color="#2874a9", opacity=0.7
    )
    art, _ = draw_plan(plan, tmp_path)
    sweep, lift = _frames(art)["a"]
    # Exclude the round joins between the pressure stroke and the orange dots.
    assert np.array_equal(sweep[:, 41:112], lift[:, 41:112])
    assert _orange(sweep).any() and not _orange(lift).any()


def test_self_trim_is_dotted_over_the_first_pen_only_while_drawing(tmp_path):
    plan = tip_plan(tmp_path, [[20, 60], [120, 60]], [[120, 60], [20, 60]])
    plan["strokes"][1]["priority"] = "existing"
    art, _ = draw_plan(plan, tmp_path, allow_merge=True)
    before, after = _frames(art)["b"]
    assert _orange(before[60, 25:110]).any()
    assert not _orange(after).any()
    assert np.array_equal(after, Renderer(art).advance().preview())


def test_encoded_movie_dots_disappear_at_pen_lift(tmp_path):
    import imageio_ffmpeg
    from export import save_movie

    plan = _round_plan(
        tmp_path, [[20, 60], [90, 60]], [[100, 10], [100, 52]], join={"with": "a"}
    )
    plan["defaults"]["width"] = 4
    art, _ = draw_plan(plan, tmp_path)
    video = tmp_path / "join.mp4"
    w, h, count = save_movie(art, video, fps=5)
    stream = imageio_ffmpeg.read_frames(str(video))
    next(stream)
    frames = np.stack([np.frombuffer(f, np.uint8).reshape(h, w, 3) for f in stream])
    assert len(frames) == count
    # H.264 subsamples chroma, so use relative red dominance on the white paper.
    r, g, b = np.moveaxis(frames[:, :, 106:137].astype(int), -1, 0)
    orange = ((r - g > 45) & (r - b > 80)).any(axis=(1, 2))
    assert orange.any() and not orange[:5].any() and not orange[-15:].any()
    assert np.max(frames[-1, 60, 40:90]) < 70
    assert np.min(frames[-1, 60, 110:130]) > 210
