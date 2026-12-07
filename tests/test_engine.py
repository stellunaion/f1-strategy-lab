from itertools import combinations

import numpy as np
import pytest

from f1_strategy import CIRCUITS, Conditions, RaceModel, RaceSetup, find_strategies, simulate_safety_car
from f1_strategy.optimizer import best_pit_laps, is_valid
from f1_strategy.tyres import HARD, MEDIUM, SOFT


@pytest.fixture(scope="module")
def silverstone() -> RaceModel:
    return RaceModel(RaceSetup.from_circuit(CIRCUITS["Silverstone"]))


def brute_force_best_time(model: RaceModel, compounds: tuple[str, ...], min_stint: int) -> float:
    best = np.inf
    for pits in combinations(range(1, model.laps), len(compounds) - 1):
        bounds = [0, *pits, model.laps]
        if any(b - a < min_stint for a, b in zip(bounds[:-1], bounds[1:])):
            continue
        best = min(best, model.race_time(compounds, pits))
    return best


def test_tyres_degrade_with_age(silverstone):
    times = silverstone.lap_time(SOFT, 20, np.arange(1, 30))
    assert np.all(np.diff(times) > 0)


def test_fresh_soft_is_fastest(silverstone):
    soft, medium, hard = (silverstone.lap_time(c, 30, 1) for c in (SOFT, MEDIUM, HARD))
    assert soft < medium < hard


def test_car_gets_faster_as_fuel_burns(silverstone):
    assert silverstone.lap_time(HARD, 50, 1) < silverstone.lap_time(HARD, 1, 1)


def test_race_time_matches_sum_of_lap_times(silverstone):
    compounds, pits = ("Medium", "Hard"), (22,)
    assert silverstone.race_time(compounds, pits) == pytest.approx(
        silverstone.lap_times(compounds, pits).sum()
    )


def test_hotter_track_increases_wear():
    cool = RaceSetup.from_circuit(CIRCUITS["Bahrain"], track_temp=25)
    hot = RaceSetup.from_circuit(CIRCUITS["Bahrain"], track_temp=50)
    assert hot.wear_multiplier > cool.wear_multiplier


@pytest.mark.parametrize(
    "kwargs",
    [dict(laps=5), dict(base_lap_time=-1), dict(overtaking=1.5), dict(sc_probability=-0.1)],
)
def test_invalid_setup_rejected(kwargs):
    params = dict(laps=50, base_lap_time=90.0, pit_loss=20.0) | kwargs
    with pytest.raises(ValueError):
        RaceSetup(**params)


def test_slicks_not_available_in_the_wet():
    model = RaceModel(RaceSetup.from_circuit(CIRCUITS["Spa-Francorchamps"], Conditions.WET))
    assert set(model.compounds) == {"Wet", "Intermediate"}


@pytest.mark.parametrize("compounds", [("Medium", "Hard"), ("Soft", "Medium", "Soft"), ("Hard", "Soft")])
def test_dp_matches_brute_force(silverstone, compounds):
    total, pits = best_pit_laps(silverstone, compounds, min_stint=5)
    assert total == pytest.approx(brute_force_best_time(silverstone, compounds, 5))
    assert total == pytest.approx(silverstone.race_time(compounds, pits))


def test_dry_race_needs_two_compounds():
    assert not is_valid(("Soft", "Soft"), Conditions.DRY)
    assert is_valid(("Soft", "Hard"), Conditions.DRY)
    assert is_valid(("Wet",), Conditions.WET)


def test_strategies_sorted_and_legal(silverstone):
    strategies = find_strategies(silverstone, top_n=None)
    times = [s.total_time for s in strategies]
    assert times == sorted(times)
    assert all(len(set(s.compounds)) >= 2 for s in strategies)
    assert all(st.laps >= 5 for s in strategies for st in s.stints)
    assert all(sum(st.laps for st in s.stints) == silverstone.laps for s in strategies)


def test_monaco_prefers_one_stop():
    model = RaceModel(RaceSetup.from_circuit(CIRCUITS["Monaco"]))
    assert find_strategies(model, top_n=1)[0].stops == 1


def test_high_wear_favours_more_stops():
    low = RaceModel(RaceSetup(laps=60, base_lap_time=90, pit_loss=20, deg_factor=0.6))
    high = RaceModel(RaceSetup(laps=60, base_lap_time=90, pit_loss=20, deg_factor=1.7))
    assert find_strategies(high, top_n=1)[0].stops > find_strategies(low, top_n=1)[0].stops


def test_impossible_min_stint_returns_none(silverstone):
    assert best_pit_laps(silverstone, ("Soft", "Medium", "Hard"), min_stint=40) is None


def test_simulation_without_safety_car_is_deterministic():
    model = RaceModel(RaceSetup(laps=50, base_lap_time=90, pit_loss=20, sc_probability=0.0))
    strategies = find_strategies(model, top_n=3)
    result = simulate_safety_car(model, strategies, n_sims=200)
    for j, s in enumerate(strategies):
        assert np.allclose(result.times[:, j], s.total_time)
    assert result.win_rates()[0] == 1.0


def test_safety_car_never_makes_a_strategy_slower(silverstone):
    strategies = find_strategies(silverstone, top_n=5)
    result = simulate_safety_car(silverstone, strategies, n_sims=500, seed=1)
    nominal = np.array([s.total_time for s in strategies])
    assert np.all(result.times <= nominal + 1e-9)
    assert result.win_rates().sum() == pytest.approx(1.0)


def test_simulation_is_reproducible(silverstone):
    strategies = find_strategies(silverstone, top_n=3)
    a = simulate_safety_car(silverstone, strategies, n_sims=300, seed=7)
    b = simulate_safety_car(silverstone, strategies, n_sims=300, seed=7)
    assert np.array_equal(a.times, b.times)
