# 🏁 F1 Strategy Lab

[![CI](https://github.com/stellunaion/f1-strategy-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/stellunaion/f1-strategy-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/built%20with-Streamlit-FF4B4B)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Find the fastest pit stop strategy for any Formula 1 race, then stress-test it against safety cars.**

F1 Strategy Lab models tyre wear, fuel burn and pit stop losses lap by lap. It searches every legal
0 to 3 stop strategy to find the exact best pit laps. Then it replays the race thousands of times with
random safety cars to show which plan is the safest bet, not just the fastest on paper.

![Best strategies](docs/screenshots/best-strategies.png)

| Safety car simulation | Race pace |
|---|---|
| ![Safety car simulation](docs/screenshots/safety-car.png) | ![Race pace](docs/screenshots/race-pace.png) |

## Features

- **Optimal strategy search.** Dynamic programming finds the exact best pit laps for every legal compound
  sequence (Soft, Medium, Hard, Intermediate, Wet) in milliseconds.
- **24 circuit presets.** Each has its lap count, pit lane loss, tyre severity, overtaking difficulty and
  safety car likelihood. You can also enter a fully custom circuit.
- **Realistic lap time model.** It includes fuel burn-off, compound pace, wear that grows with fuel load and
  track temperature, the tyre "cliff" and a traffic penalty after each stop.
- **Safety car Monte Carlo.** See how often each strategy wins, its expected race time and its P10–P90 spread.
- **Sporting rules.** Dry races must use two different dry compounds, and slicks are unavailable in the wet.
- **Interactive charts.** Compare stint timelines, lap time traces, gaps to the leader and tyre degradation curves.
- **Win predictor.** A pre-trained Random Forest estimates win probability from grid position and race conditions.
- **Export.** Download the lap-by-lap plan as CSV or all strategies as JSON.

## Quick start

```bash
git clone https://github.com/stellunaion/f1-strategy-lab.git
cd f1-strategy-lab
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at <http://localhost:8501>.

## Using the engine from Python

```python
from f1_strategy import CIRCUITS, RaceModel, RaceSetup, find_strategies, simulate_safety_car

model = RaceModel(RaceSetup.from_circuit(CIRCUITS["Silverstone"], track_temp=42))
strategies = find_strategies(model, max_stops=3, top_n=5)

for s in strategies:
    print(f"{s.describe():<55} +{s.total_time - strategies[0].total_time:.1f}s")

result = simulate_safety_car(model, strategies, n_sims=5000)
print(result.summary())
```

## How it works

Each lap time is computed as:

```
lap time = base × conditions + fuel + compound offset + degradation + cliff
```

| Term | Model |
|---|---|
| Fuel | 100 kg at the start, 0.03 s per kg, burned linearly |
| Compound offset | Soft is the reference; Medium is +0.55 s and Hard +1.0 s |
| Degradation | Linear per lap of tyre age, 30% stronger on a full tank, scaled by circuit severity and track temperature |
| Cliff | Quadratic penalty once the tyre passes its useful life |
| Pit stop | Pit lane loss + `overtaking difficulty × 6 s` traffic penalty |

**Optimisation.** For a compound sequence with *k* stints, `best[i][lap]` is the fastest time to complete
`lap` laps using the first *i* stints. Pre-computed stint time tables make every step a vectorised
NumPy minimum, so a full search over 117 sequences takes about 20 ms.

**Safety car simulation.** In each simulated race, a safety car appears with the circuit's probability,
on a random lap, for 3–5 laps. A team may move one planned stop into that window if it is within 8 laps of
the plan. A stop under the safety car costs 45% of a normal one.

## Project structure

```
├── app.py                  # Streamlit app
├── f1_strategy/
│   ├── tyres.py            # Compounds and track conditions
│   ├── tracks.py           # Circuit presets
│   ├── model.py            # Lap time model and stint time tables
│   ├── optimizer.py        # Dynamic programming strategy search
│   ├── simulation.py       # Safety car Monte Carlo
│   ├── predictor.py        # Random Forest win predictor wrapper
│   └── charts.py           # Plotly figures
├── models/                 # Pre-trained model + label encoders (scikit-learn 1.6.1)
├── tests/                  # pytest suite
├── docs/screenshots/       # README images
└── .github/workflows/      # CI: lint + tests on every push
```

## Development

```bash
pip install -r requirements-dev.txt
pytest            # run the tests
ruff check .      # lint
ruff format .     # format
```

The tests check the dynamic programming results against brute force, the sporting rules and the model's
physical behaviour, such as tyres slowing with age and cars speeding up as fuel burns. They also make sure
the simulation is reproducible.

> **Note on the model files.** `models/*.pkl` are joblib pickles, which can execute code when loaded. Only
> load model files from sources you trust. scikit-learn is pinned to 1.6.1 because the model was saved with
> that version.

## Limitations

The circuit figures are approximations for modelling, not official timing data. The engine does not simulate
other cars, tyre allocation limits, weather changes during the race, or the undercut and overcut. Contributions
are welcome.

## Disclaimer

This is an unofficial fan project. It is not associated with Formula 1, the FIA or any team. F1 and
FORMULA 1 are trademarks of Formula One Licensing B.V.

## License

[MIT](LICENSE)
