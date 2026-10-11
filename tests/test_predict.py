import pytest

from src.predict import VERDICT_AI, VERDICT_INCONCLUSIVE, VERDICT_REAL, Predictor, classify_score
from tests.conftest import make_image


@pytest.mark.parametrize("score,expected", [
    (0.0, VERDICT_REAL), (0.35, VERDICT_REAL), (0.3501, VERDICT_INCONCLUSIVE),
    (0.5, VERDICT_INCONCLUSIVE), (0.6499, VERDICT_INCONCLUSIVE), (0.65, VERDICT_AI), (1.0, VERDICT_AI),
])
def test_classify_score_bands(score, expected):
    assert classify_score(score, 0.5, 0.15) == expected


def test_classify_score_custom_threshold():
    assert classify_score(0.5, threshold=0.3, margin=0.1) == VERDICT_AI


@pytest.mark.parametrize("bad", [-0.01, 1.01])
def test_classify_score_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        classify_score(bad)


def test_predict_result_schema(predictor):
    r = predictor.predict(make_image((200, 120)))
    assert set(r) >= {"verdict", "label", "probability_ai", "risk_level", "risk_pct", "is_fake",
                      "threshold", "uncertainty_band", "inference_ms"}
    assert 0 <= r["probability_ai"] <= 1
    assert r["verdict"] == classify_score(r["probability_ai"])
    assert r["risk_pct"] == round(r["probability_ai"] * 100, 1)
    assert r["is_fake"] == (r["probability_ai"] >= r["threshold"])
    assert r["uncertainty_band"] == [0.35, 0.65]


def test_predict_accepts_file_path(predictor, tmp_path):
    path = tmp_path / "x.png"
    make_image((40, 40)).save(path)
    by_path = predictor.predict(str(path))
    by_image = predictor.predict(make_image((40, 40)))
    assert by_path["probability_ai"] == by_image["probability_ai"]


def test_predict_is_deterministic(predictor):
    img = make_image((64, 64), seed=5)
    assert predictor.predict(img)["probability_ai"] == predictor.predict(img)["probability_ai"]


def test_info_exposes_model_card(predictor):
    info = predictor.info
    assert info["input_size"] == 64 and info["source_size"] == 32
    assert info["dataset"]["name"] == "unit-test" and info["is_demo_model"] is False
    assert info["metrics"]["accuracy"] == 0.9


def test_model_view_size(predictor):
    assert predictor.model_view(make_image((300, 200))).size == (32, 32)


def test_missing_model_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        Predictor(tmp_path / "missing.pth")
