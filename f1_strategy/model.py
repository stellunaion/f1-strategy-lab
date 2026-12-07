from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from f1_strategy.tracks import Circuit
from f1_strategy.tyres import CONDITION_PACE_FACTOR, Compound, Conditions, available_compounds

FUEL_LOAD_KG = 100.0
FUEL_TIME_PER_KG = 0.03
FUEL_DEG_SENSITIVITY = 0.30
TRAFFIC_COST_PER_STOP = 6.0
REFERENCE_TRACK_TEMP = 35.0
TEMP_DEG_SENSITIVITY = 0.015


@dataclass(frozen=True)
class RaceSetup:
    laps: int
    base_lap_time: float
    pit_loss: float
    deg_factor: float = 1.0
    overtaking: float = 0.5
    sc_probability: float = 0.4
    conditions: Conditions = Conditions.DRY
    track_temp: float = REFERENCE_TRACK_TEMP

    def __post_init__(self) -> None:
        if not 10 <= self.laps <= 100:
            raise ValueError(f"laps must be between 10 and 100, got {self.laps}")
        if self.base_lap_time <= 0:
            raise ValueError("base_lap_time must be positive")
        if self.pit_loss < 0:
            raise ValueError("pit_loss cannot be negative")
        if self.deg_factor <= 0:
            raise ValueError("deg_factor must be positive")
        if not 0 <= self.overtaking <= 1:
            raise ValueError("overtaking must be between 0 and 1")
        if not 0 <= self.sc_probability <= 1:
            raise ValueError("sc_probability must be between 0 and 1")

    @classmethod
    def from_circuit(
        cls,
        circuit: Circuit,
        conditions: Conditions = Conditions.DRY,
        track_temp: float = REFERENCE_TRACK_TEMP,
    ) -> RaceSetup:
        return cls(
            laps=circuit.laps,
            base_lap_time=circuit.base_lap_time,
            pit_loss=circuit.pit_loss,
            deg_factor=circuit.deg_factor,
            overtaking=circuit.overtaking,
            sc_probability=circuit.sc_probability,
            conditions=conditions,
            track_temp=track_temp,
        )

    @property
    def wear_multiplier(self) -> float:
        temp_effect = 1.0 + TEMP_DEG_SENSITIVITY * (self.track_temp - REFERENCE_TRACK_TEMP)
        return self.deg_factor * max(0.5, temp_effect)

    @property
    def stop_cost(self) -> float:
        return self.pit_loss + self.overtaking * TRAFFIC_COST_PER_STOP


@dataclass
class RaceModel:
    setup: RaceSetup
    compounds: dict[str, Compound] = field(init=False)
    _stints: dict[str, np.ndarray] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.compounds = {c.name: c for c in available_compounds(self.setup.conditions)}
        self._stints = {name: self._build_stint_table(c) for name, c in self.compounds.items()}

    @property
    def laps(self) -> int:
        return self.setup.laps

    def lap_time(self, compound: Compound, lap: np.ndarray | int, age: np.ndarray | int) -> np.ndarray:
        s = self.setup
        lap = np.asarray(lap, dtype=float)
        age = np.asarray(age, dtype=float)

        fuel_fraction = 1.0 - (lap - 1.0) / s.laps
        fuel_time = FUEL_TIME_PER_KG * FUEL_LOAD_KG * fuel_fraction
        base = s.base_lap_time * CONDITION_PACE_FACTOR[s.conditions]

        wear = s.wear_multiplier
        linear = compound.deg_rate * wear * (1.0 + FUEL_DEG_SENSITIVITY * fuel_fraction) * age
        cliff_age = compound.cliff_lap / wear
        cliff = compound.cliff_rate * wear * np.maximum(0.0, age - cliff_age) ** 2

        return base + fuel_time + compound.pace_offset + linear + cliff

    def _build_stint_table(self, compound: Compound) -> np.ndarray:
        n = self.laps
        table = np.full((n, n), np.inf)
        for start in range(1, n + 1):
            laps = np.arange(start, n + 1)
            ages = laps - start + 1
            table[start - 1, start - 1 :] = np.cumsum(self.lap_time(compound, laps, ages))
        return table

    def stint_table(self, compound_name: str) -> np.ndarray:
        return self._stints[compound_name]

    def stint_time(self, compound_name: str, start_lap: int, end_lap: int) -> float:
        return float(self._stints[compound_name][start_lap - 1, end_lap - 1])

    def race_time(self, compounds: Sequence[str], pit_laps: Sequence[int]) -> float:
        if len(pit_laps) != len(compounds) - 1:
            raise ValueError("need exactly one pit lap between consecutive stints")
        bounds = [0, *pit_laps, self.laps]
        total = 0.0
        for name, start, end in zip(compounds, bounds[:-1], bounds[1:]):
            if end <= start:
                raise ValueError(f"invalid stint: laps {start + 1}..{end}")
            total += self.stint_time(name, start + 1, end)
        return total + len(pit_laps) * self.setup.stop_cost

    def lap_times(self, compounds: Sequence[str], pit_laps: Sequence[int]) -> np.ndarray:
        bounds = [0, *pit_laps, self.laps]
        times = np.empty(self.laps)
        for name, start, end in zip(compounds, bounds[:-1], bounds[1:]):
            laps = np.arange(start + 1, end + 1)
            times[start:end] = self.lap_time(self.compounds[name], laps, laps - start)
        for pit in pit_laps:
            times[pit - 1] += self.setup.stop_cost
        return times
