from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from f1_strategy.model import RaceModel
from f1_strategy.optimizer import Strategy


@dataclass
class SimulationResult:
    strategies: list[Strategy]
    times: np.ndarray
    sc_laps: np.ndarray

    @property
    def n_sims(self) -> int:
        return self.times.shape[0]

    def win_rates(self) -> np.ndarray:
        winners = np.argmin(self.times, axis=1)
        return np.bincount(winners, minlength=len(self.strategies)) / self.n_sims

    def summary(self) -> pd.DataFrame:
        best_nominal = min(s.total_time for s in self.strategies)
        return pd.DataFrame(
            {
                "Strategy": [s.label for s in self.strategies],
                "Stops": [s.stops for s in self.strategies],
                "Nominal gap (s)": [s.total_time - best_nominal for s in self.strategies],
                "Expected time (s)": self.times.mean(axis=0),
                "Std dev (s)": self.times.std(axis=0),
                "P10 (s)": np.percentile(self.times, 10, axis=0),
                "P90 (s)": np.percentile(self.times, 90, axis=0),
                "Win rate": self.win_rates(),
            }
        ).sort_values("Expected time (s)", ignore_index=True)


def race_time_with_safety_car(
    model: RaceModel,
    strategy: Strategy,
    sc_start: int,
    sc_end: int,
    flex_laps: int,
    min_stint: int,
    sc_pit_factor: float,
) -> float:
    if not strategy.pit_laps:
        return strategy.total_time

    saving = (1.0 - sc_pit_factor) * model.setup.stop_cost
    best = strategy.total_time
    pits = list(strategy.pit_laps)
    for i, planned in enumerate(pits):
        moved = min(max(planned, sc_start), sc_end)
        if abs(moved - planned) > flex_laps:
            continue
        new_pits = pits.copy()
        new_pits[i] = moved
        bounds = [0, *new_pits, model.laps]
        if any(b - a < min_stint for a, b in zip(bounds[:-1], bounds[1:])):
            continue
        best = min(best, model.race_time(strategy.compounds, new_pits) - saving)
    return best


def simulate_safety_car(
    model: RaceModel,
    strategies: Sequence[Strategy],
    n_sims: int = 2000,
    seed: int | None = 42,
    flex_laps: int = 8,
    min_stint: int = 3,
    sc_pit_factor: float = 0.45,
) -> SimulationResult:
    if not strategies:
        raise ValueError("need at least one strategy to simulate")
    rng = np.random.default_rng(seed)
    n = model.laps

    has_sc = rng.random(n_sims) < model.setup.sc_probability
    sc_start = rng.integers(2, n - 3, size=n_sims)
    sc_length = rng.integers(3, 6, size=n_sims)
    sc_end = np.minimum(sc_start + sc_length - 1, n - 1)

    times = np.empty((n_sims, len(strategies)))
    cache: dict[tuple[int, int, int], float] = {}
    for j, strat in enumerate(strategies):
        times[:, j] = strat.total_time
        for i in np.flatnonzero(has_sc):
            key = (j, int(sc_start[i]), int(sc_end[i]))
            if key not in cache:
                cache[key] = race_time_with_safety_car(
                    model, strat, key[1], key[2], flex_laps, min_stint, sc_pit_factor
                )
            times[i, j] = cache[key]

    return SimulationResult(list(strategies), times, np.where(has_sc, sc_start, 0))
