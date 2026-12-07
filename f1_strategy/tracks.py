from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Circuit:
    name: str
    country: str
    laps: int
    base_lap_time: float
    pit_loss: float
    deg_factor: float
    overtaking: float
    sc_probability: float


CIRCUITS: dict[str, Circuit] = {
    c.name: c
    for c in (
        Circuit("Bahrain", "Bahrain", 57, 96.0, 23.0, 1.25, 0.35, 0.40),
        Circuit("Jeddah", "Saudi Arabia", 50, 91.0, 20.0, 0.80, 0.45, 0.65),
        Circuit("Albert Park", "Australia", 58, 80.0, 19.0, 0.90, 0.55, 0.55),
        Circuit("Suzuka", "Japan", 53, 93.0, 22.5, 1.20, 0.60, 0.40),
        Circuit("Shanghai", "China", 56, 96.5, 22.5, 1.05, 0.40, 0.40),
        Circuit("Miami", "USA", 57, 90.0, 20.0, 0.95, 0.50, 0.45),
        Circuit("Imola", "Italy", 63, 79.0, 28.0, 0.90, 0.80, 0.40),
        Circuit("Monaco", "Monaco", 78, 74.5, 20.0, 0.50, 0.98, 0.60),
        Circuit("Barcelona", "Spain", 66, 77.0, 22.0, 1.25, 0.65, 0.30),
        Circuit("Montreal", "Canada", 70, 75.0, 18.5, 0.90, 0.40, 0.70),
        Circuit("Red Bull Ring", "Austria", 71, 67.0, 20.0, 1.00, 0.35, 0.35),
        Circuit("Silverstone", "Great Britain", 52, 89.0, 20.5, 1.20, 0.45, 0.45),
        Circuit("Hungaroring", "Hungary", 70, 80.0, 20.5, 1.05, 0.75, 0.35),
        Circuit("Spa-Francorchamps", "Belgium", 44, 107.0, 21.0, 1.05, 0.30, 0.45),
        Circuit("Zandvoort", "Netherlands", 72, 73.0, 21.5, 1.00, 0.80, 0.45),
        Circuit("Monza", "Italy", 53, 82.0, 24.0, 0.85, 0.30, 0.40),
        Circuit("Baku", "Azerbaijan", 51, 105.0, 20.5, 0.75, 0.30, 0.65),
        Circuit("Marina Bay", "Singapore", 62, 95.0, 28.0, 0.85, 0.85, 0.85),
        Circuit("COTA", "USA", 56, 97.0, 21.0, 1.10, 0.45, 0.40),
        Circuit("Mexico City", "Mexico", 71, 80.0, 23.0, 0.85, 0.55, 0.45),
        Circuit("Interlagos", "Brazil", 71, 72.0, 21.5, 1.00, 0.40, 0.55),
        Circuit("Las Vegas", "USA", 50, 95.0, 21.0, 0.90, 0.35, 0.50),
        Circuit("Lusail", "Qatar", 57, 85.0, 25.0, 1.30, 0.50, 0.35),
        Circuit("Yas Marina", "Abu Dhabi", 58, 86.0, 21.0, 0.85, 0.50, 0.30),
    )
}
