import json

import pytest

import main
from tests.conftest import make_image


def test_predict_command_json(tiny_checkpoint, tmp_path, capsys):
    img = tmp_path / "a.png"
    make_image((50, 50)).save(img)
    with pytest.raises(SystemExit) as exc:
        main.main(["--model-path", str(tiny_checkpoint), "predict", "--json", str(img)])
    assert exc.value.code == 0
    line = json.loads(capsys.readouterr().out.strip())
    assert line["file"] == str(img) and line["verdict"] in ("real", "inconclusive", "ai_generated")


def test_predict_command_reports_bad_files_and_continues(tiny_checkpoint, tmp_path, capsys):
    good = tmp_path / "good.png"
    make_image((50, 50)).save(good)
    with pytest.raises(SystemExit) as exc:
        main.main(["--model-path", str(tiny_checkpoint), "predict", str(tmp_path / "missing.png"), str(good)])
    assert exc.value.code == 1
    out = capsys.readouterr()
    assert "missing.png: ERROR" in out.err and "good.png:" in out.out


def test_train_requires_a_command():
    with pytest.raises(SystemExit):
        main.main([])
