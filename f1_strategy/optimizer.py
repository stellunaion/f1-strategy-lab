from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import product

import numpy as np

from f1_strategy.model import RaceModel
from f1_strategy.tyres import Conditions


@dataclass(frozen=True)
class Stint:
    compound: str
    start_lap: int
    end_lap: int

    @property
    def laps(self) -> int:
        return self.end_lap - self.start_lap + 1


@dataclass(frozen=True)
class Strategy:
    compounds: tuple[str, ...]
    pit_laps: tuple[int, ...]
    total_time: float
    race_laps: int

    @property
    def stops(self) -> int:
        return len(self.pit_laps)

    @property
    def stints(self) -> tuple[Stint, ...]:
        bounds = [0, *self.pit_laps, self.race_laps]
        return tuple(
            Stint(name, start + 1, end) for name, start, end in zip(self.compounds, bounds[:-1], bounds[1:])
        )

    @property
    def label(self) -> str:
        return " → ".join(self.compounds)

    @property
    def short_label(self) -> str:
        return "-".join(c[0] for c in self.compounds)

    def describe(self) -> str:
        parts = [f"{s.compound} (L{s.start_lap}–{s.end_lap})" for s in self.stints]
        return " → ".join(parts)


def is_valid(compounds: Iterable[str], conditions: Conditions) -> bool:
    compounds = tuple(compounds)
    if conditions is Conditions.DRY:
        return len(set(compounds)) >= 2
    return len(compounds) >= 1


def best_pit_laps(
    model: RaceModel, compounds: tuple[str, ...], min_stint: int = 5
) -> tuple[float, tuple[int, ...]] | None:
    n = model.laps
    if len(compounds) * min_stint > n:
        return None

    starts = np.arange(1, n + 1)[:, None]
    ends = np.arange(1, n + 1)[None, :]
    too_short = (ends - starts + 1) < min_stint

    best = np.full(n + 1, np.inf)
    best[0] = 0.0
    back_pointers = []
    for name in compounds:
        candidates = best[:n, None] + model.stint_table(name)
        candidates[too_short] = np.inf
        arg = np.argmin(candidates, axis=0)
        new_best = np.full(n + 1, np.inf)
        new_best[1:] = candidates[arg, np.arange(n)]
        best = new_best
        back_pointers.append(arg)

    if not np.isfinite(best[n]):
        return None

    pit_laps = []
    end = n
    for arg in reversed(back_pointers[1:]):
        end = int(arg[end - 1])
        pit_laps.append(end)
    pit_laps.reverse()

    stops = len(compounds) - 1
    return float(best[n]) + stops * model.setup.stop_cost, tuple(pit_laps)


def find_strategies(
    model: RaceModel,
    max_stops: int = 3,
    min_stint: int = 5,
    top_n: int | None = 10,
) -> list[Strategy]:
    names = list(model.compounds)
    results: list[Strategy] = []
    for stops in range(max_stops + 1):
        for seq in product(names, repeat=stops + 1):
            if not is_valid(seq, model.setup.conditions):
                continue
            best = best_pit_laps(model, seq, min_stint)
            if best is None:
                continue
            total, pits = best
            results.append(Strategy(seq, pits, total, model.laps))

    results.sort(key=lambda s: s.total_time)
    return results if top_n is None else results[:top_n]
