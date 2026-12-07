from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum


class Conditions(str, Enum):
    DRY = "Dry"
    DAMP = "Damp"
    WET = "Wet"


@dataclass(frozen=True)
class Compound:
    name: str
    short: str
    color: str
    pace_offset: float
    deg_rate: float
    cliff_lap: int
    cliff_rate: float
    wet: bool = False


SOFT = Compound("Soft", "S", "#E10600", 0.00, 0.085, 16, 0.060)
MEDIUM = Compound("Medium", "M", "#FFD12E", 0.55, 0.050, 28, 0.050)
HARD = Compound("Hard", "H", "#EDEDED", 1.00, 0.032, 42, 0.040)
INTERMEDIATE = Compound("Intermediate", "I", "#39B54A", 0.00, 0.060, 30, 0.050, wet=True)
FULL_WET = Compound("Wet", "W", "#0067AD", 0.00, 0.040, 40, 0.040, wet=True)

COMPOUNDS: dict[str, Compound] = {c.name: c for c in (SOFT, MEDIUM, HARD, INTERMEDIATE, FULL_WET)}

CONDITION_PACE_FACTOR: dict[Conditions, float] = {
    Conditions.DRY: 1.00,
    Conditions.DAMP: 1.08,
    Conditions.WET: 1.15,
}


def available_compounds(conditions: Conditions) -> list[Compound]:
    if conditions is Conditions.DRY:
        return [SOFT, MEDIUM, HARD]
    if conditions is Conditions.DAMP:
        return [INTERMEDIATE, replace(FULL_WET, pace_offset=3.0)]
    return [FULL_WET, replace(INTERMEDIATE, pace_offset=2.5, deg_rate=0.12, cliff_lap=18)]
