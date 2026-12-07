import pytest

from f1_strategy.predictor import FEATURES, WinPredictor


@pytest.fixture(scope="module")
def predictor() -> WinPredictor:
    return WinPredictor.load()


def first_option(predictor: WinPredictor, feature: str) -> str:
    return predictor.options(feature)[0]


def test_prediction_is_a_probability(predictor):
    args = {f: first_option(predictor, f) for f in ("Weather", "Track_Type", "Tyre_Strategy", "Style")}
    prob = predictor.predict(1, args["Weather"], args["Track_Type"], args["Tyre_Strategy"], args["Style"])
    assert 0.0 <= prob <= 1.0


def test_grid_curve_has_twenty_positions(predictor):
    curve = predictor.grid_curve(
        "Sunny", "High Speed", first_option(predictor, "Tyre_Strategy"), "Aggressive"
    )
    assert curve.shape == (20,)


def test_unknown_category_rejected(predictor):
    with pytest.raises(ValueError):
        predictor.predict(1, "Snow", "High Speed", first_option(predictor, "Tyre_Strategy"), "Aggressive")


def test_feature_importances_cover_all_features(predictor):
    importances = predictor.feature_importances()
    assert set(importances.index) == set(FEATURES)
    assert importances.sum() == pytest.approx(1.0)
