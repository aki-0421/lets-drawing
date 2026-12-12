import json

import numpy as np
import pytest
from main import main
from PIL import Image, ImageDraw
from points import read_rough


def test_flat_color_guide_preserves_alignment_without_inking_dark_fills(
    tmp_path, monkeypatch
):
    source = tmp_path / "flat.png"
    guide = tmp_path / "review/line.png"
    im = Image.new("RGB", (140, 90), "white")
    pen = ImageDraw.Draw(im)
    pen.rectangle((15, 15, 125, 75), fill="#6d5265", outline="#141421", width=2)
    pen.line((28, 45, 94, 45), fill="#141421", width=2)
    im.save(source)
    saved = source.read_bytes()
    monkeypatch.setattr(
        "sys.argv", ["main", "flat-guide", str(source), "-o", str(guide)]
    )
    main()
    _, alpha, _ = read_rough(guide, 205)
    assert alpha.shape == (90, 140)
    assert alpha[45, 50] > 0 and alpha[16, 50] > 0
    assert not np.any(alpha[25:39, 30:112])
    assert source.read_bytes() == saved
    monkeypatch.setattr(
        "sys.argv", ["main", "flat-guide", str(source), "-o", str(source)]
    )
    with pytest.raises(ValueError, match="separate PNG"):
        main()


def test_pose_prompt_covers_generated_ideas(tmp_path, monkeypatch, capsys):
    pose = tmp_path / "pose.png"
    Image.new("RGB", (10, 10), "white").save(pose)
    monkeypatch.setattr(
        "sys.argv", ["main", "pose-refs", "--poses", str(pose), "--prompt"]
    )
    main()
    (idea,) = json.loads(capsys.readouterr().out)
    assert idea["referenced_image_paths"] == [str(pose.resolve())]
    assert "フラット" in idea["prompt"] and "ハイライト" in idea["prompt"]
