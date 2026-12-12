import json
from pathlib import Path

import numpy as np
import pytest
from light_guide import simulate
from main import main


def sphere():
    return {
        "size": [101, 101],
        "light": [1, 0, 0],
        "forms": [{"name": "face", "center": [50.5, 50.5, 0], "radii": [40, 40, 40]}],
        "probes": {"left": [28, 50], "right": [72, 50], "air": [2, 3]},
    }


def test_moving_light_changes_the_shadow_and_reflection_without_moving_the_pose():
    scene = sphere()
    images, report = simulate(scene)
    assert report["probes"]["left"]["state"] == "form"
    assert report["probes"]["right"]["state"] == "lit"
    assert report["probes"]["air"]["surface"] is None
    assert report["casts"] == []
    other, mirrored = simulate(dict(scene, light=[-8, 0, 0]))
    assert mirrored["probes"]["left"]["state"] == "lit"
    for key, im in images.items():
        assert np.array_equal(np.array(im)[:, ::-1], np.array(other[key]))
    assert np.argmax(np.array(images["gloss"])[50, 12:89]) + 12 == pytest.approx(
        79, abs=1
    )
    back, report = simulate(dict(scene, light=[0, 0, -1]))
    assert back["gloss"].getpixel((50, 50)) == 50
    assert not report["casts"]


def test_cast_shadow_requires_a_blocker_between_receiver_and_light():
    scene = sphere()
    scene.update(light=[-1, 0, 1], probes={"nose": [50, 50]})
    scene["forms"].append(
        {"name": "hand", "center": [30.5, 50.5, 60], "radii": [6, 6, 6]}
    )
    images, report = simulate(scene)
    point = report["probes"]["nose"]
    assert point["surface"] == "face" and point["cosine"] > 0
    assert point["state"] == "cast" and point["blocker"] == "hand"
    assert report["casts"][0]["pixels"] > 0
    assert images["gloss"].getpixel((50, 50)) == 50
    scene["forms"][1]["center"][2] = -60
    _, behind = simulate(scene)
    assert behind["probes"]["nose"]["state"] == "lit"
    assert not behind["casts"]


def test_manipulating_joint_moves_cast_while_camera_stays_fixed():
    scene = sphere()
    scene.update(
        light=[-1, 0, 1],
        probes={"nose": [50, 50]},
        joints={"a": [30, 33, 60], "b": [30, 69, 60]},
    )
    scene["forms"].append({"name": "arm", "between": ["a", "b"], "radius": 5})
    _, raised = simulate(scene)
    assert raised["probes"]["nose"]["blocker"] == "arm"
    scene["joints"]["b"] = [30, 15, 60]
    _, lowered = simulate(scene)
    assert lowered["probes"]["nose"]["state"] == "lit"


def test_standalone_guide_outputs_only_review_material(tmp_path, monkeypatch):
    sample = (
        Path(__file__).resolve().parents[1]
        / "skills/lets-drawing/assets/mannequin.json"
    )
    original = sample.read_bytes()
    out = tmp_path / "guide"
    monkeypatch.setattr(
        "sys.argv",
        [
            "main",
            "light-guide",
            str(sample),
            "--light",
            "-0.8",
            "-1",
            "0.8",
            "--max-edge",
            "280",
            "-o",
            str(out),
        ],
    )
    main()
    report = json.loads((out / "report.json").read_text())
    assert report["size"] == [240, 280]
    assert report["probes"]["顎下"]["blocker"] == "顎"
    assert report["probes"]["襟元"]["blocker"] == "手"
    assert {p.name for p in out.iterdir()} == {
        "gloss.png",
        "clay.png",
        "shadows.png",
        "values.png",
        "report.json",
    }
    with pytest.raises(ValueError, match="new light-guide"):
        main()
    assert sample.read_bytes() == original


@pytest.mark.parametrize(
    "change",
    [
        {"light": [0, 0, 0]},
        {"light": [0, np.nan, 0]},
        {"probes": {"off": [120, 0]}},
        {"forms": [{"name": "arm", "between": ["a", "b"], "radius": 3}]},
        {"forms": [{"name": "face", "center": [3, 4, 0], "radii": [-4, 5, 3]}]},
    ],
)
def test_invalid_guide_rejected(change):
    with pytest.raises(ValueError):
        simulate(dict(sphere(), **change))
