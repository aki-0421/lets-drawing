import json

import pytest
from main import main
from PIL import Image


def test_pose_lists_isolate_each_idea(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    files = ["設定 1.png", "expression.jpg", "A.webp", "B.png", "C.png"]
    for i, file in enumerate(files):
        Image.new("RGB", (12, 14), (i * 30, 0, 0)).save(file)
    monkeypatch.setattr(
        "sys.argv",
        ["main", "pose-refs", "--settings", *files[:2], "--poses", *files[2:]],
    )
    main()
    result = json.loads(capsys.readouterr().out)
    assert [row["idea"] for row in result] == list("ABC")
    for row, pose in zip(result, files[2:], strict=True):
        assert row["referenced_image_paths"] == [
            str((tmp_path / f).resolve()) for f in [*files[:2], pose]
        ]


def test_pose_lists_reject_unusable_references_before_output(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    Image.new("RGB", (12, 14), "red").save("character.png")
    Image.new("RGB", (12, 14), "blue").save("A.png")
    monkeypatch.setattr(
        "sys.argv",
        [
            "main",
            "pose-refs",
            "--settings",
            "character.png",
            "--poses",
            "A.png",
            "B.png",
        ],
    )
    for contents in [
        None,
        b"<html>403</html>",
        (tmp_path / "A.png").read_bytes(),
        (tmp_path / "character.png").read_bytes(),
    ]:
        if contents is not None:
            (tmp_path / "B.png").write_bytes(contents)
        with pytest.raises(SystemExit, match="pose-refs"):
            main()
        assert not capsys.readouterr().out


def test_text_only_character_brief_can_use_one_fixed_pose(
    tmp_path, monkeypatch, capsys
):
    pose = tmp_path / "fixed.png"
    Image.new("RGB", (32, 48), "blue").save(pose)
    monkeypatch.setattr("sys.argv", ["main", "pose-refs", "--poses", str(pose)])
    main()
    assert json.loads(capsys.readouterr().out) == [
        {"idea": "A", "referenced_image_paths": [str(pose.resolve())]}
    ]
