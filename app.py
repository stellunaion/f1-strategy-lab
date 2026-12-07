from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from f1_strategy import (
    CIRCUITS,
    Conditions,
    RaceModel,
    RaceSetup,
    Strategy,
    charts,
    find_strategies,
    simulate_safety_car,
)
from f1_strategy.predictor import WinPredictor

st.set_page_config(page_title="F1 Strategy Lab", page_icon="🏁", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem;}
    .hero h1 {font-size: 2.6rem; margin-bottom: 0; letter-spacing: -0.02em;}
    .hero h1 span {color: #E10600;}
    .hero p {color: #9A9AA8; margin-top: 0.25rem; font-size: 1.05rem;}
    .plan {border-left: 4px solid #E10600; background: #1E1E28; padding: 1rem 1.25rem;
           border-radius: 0 8px 8px 0; margin-bottom: 1rem;}
    .plan .title {font-size: 1.4rem; font-weight: 700;}
    .plan .detail {color: #B8B8C4;}
    </style>
    """,
    unsafe_allow_html=True,
)

CUSTOM = "Custom circuit"


def format_race_time(seconds: float) -> str:
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{int(hours)}:{int(minutes):02d}:{secs:06.3f}"


def plot(fig) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


@st.cache_resource(show_spinner=False)
def get_model(setup: RaceSetup) -> RaceModel:
    return RaceModel(setup)


@st.cache_data(show_spinner=False)
def get_strategies(setup: RaceSetup, max_stops: int, min_stint: int) -> list[Strategy]:
    return find_strategies(get_model(setup), max_stops=max_stops, min_stint=min_stint, top_n=10)


@st.cache_data(show_spinner=False)
def run_simulation(setup: RaceSetup, strategies: list[Strategy], n_sims: int):
    return simulate_safety_car(get_model(setup), strategies, n_sims=n_sims)


@st.cache_resource(show_spinner=False)
def load_predictor() -> WinPredictor | None:
    try:
        return WinPredictor.load()
    except (FileNotFoundError, ValueError, ImportError):
        return None


with st.sidebar:
    st.header("🏁 Race setup")
    circuit_name = st.selectbox("Circuit", [*CIRCUITS, CUSTOM], index=list(CIRCUITS).index("Silverstone"))
    conditions = Conditions(st.radio("Track conditions", [c.value for c in Conditions], horizontal=True))
    track_temp = st.slider("Track temperature (°C)", 15, 60, 35, help="Hotter tracks wear tyres faster.")

    if circuit_name == CUSTOM:
        laps = st.number_input("Race laps", 10, 100, 55)
        base_lap = st.number_input("Base lap time (s)", 50.0, 150.0, 90.0, step=0.5)
        defaults = dict(pit_loss=21.0, deg_factor=1.0, overtaking=0.5, sc_probability=0.45)
    else:
        c = CIRCUITS[circuit_name]
        laps, base_lap = c.laps, c.base_lap_time
        defaults = dict(
            pit_loss=c.pit_loss,
            deg_factor=c.deg_factor,
            overtaking=c.overtaking,
            sc_probability=c.sc_probability,
        )

    with st.expander("Circuit characteristics", expanded=circuit_name == CUSTOM):
        pit_loss = st.slider("Pit lane time loss (s)", 12.0, 35.0, defaults["pit_loss"], 0.5)
        deg_factor = st.slider("Tyre wear severity", 0.4, 1.8, defaults["deg_factor"], 0.05)
        overtaking = st.slider(
            "Overtaking difficulty", 0.0, 1.0, defaults["overtaking"], 0.05, help="0 = easy, 1 = Monaco"
        )
        sc_probability = st.slider("Safety car probability", 0.0, 1.0, defaults["sc_probability"], 0.05)

    with st.expander("Search & simulation"):
        max_stops = st.slider("Max pit stops", 1, 3, 3)
        min_stint = st.slider("Minimum stint length (laps)", 3, 15, 5)
        n_sims = st.select_slider("Monte Carlo runs", [500, 1000, 2000, 5000], value=2000)

    st.caption("Unofficial fan project. Not affiliated with Formula 1 or the FIA.")

setup = RaceSetup(
    laps=int(laps),
    base_lap_time=float(base_lap),
    pit_loss=pit_loss,
    deg_factor=deg_factor,
    overtaking=overtaking,
    sc_probability=sc_probability,
    conditions=conditions,
    track_temp=float(track_temp),
)
model = get_model(setup)
strategies = get_strategies(setup, max_stops, min_stint)

st.markdown(
    """
    <div class="hero">
      <h1>F1 Strategy <span>Lab</span></h1>
      <p>Find the fastest pit strategy, then stress-test it against safety cars.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Race laps", setup.laps)
m2.metric("Pit stop cost", f"{setup.stop_cost:.1f}s", help="Pit lane loss + traffic penalty")
m3.metric("Tyre wear", f"{setup.wear_multiplier:.2f}×", help="Circuit severity × temperature effect")
m4.metric("Safety car chance", f"{setup.sc_probability:.0%}")

if not strategies:
    st.error("No legal strategy fits these settings. Try a shorter minimum stint or more stops.")
    st.stop()

best = strategies[0]
tab_best, tab_pace, tab_sc, tab_ml, tab_about = st.tabs(
    ["🏆 Best strategies", "📈 Race pace", "🚨 Safety car risk", "🤖 Win predictor", "ℹ️ How it works"]
)

with tab_best:
    runner_up = strategies[1] if len(strategies) > 1 else None
    margin = (
        f"{runner_up.total_time - best.total_time:.1f}s faster than {runner_up.label}" if runner_up else ""
    )
    pits = ", ".join(f"lap {p}" for p in best.pit_laps) or "no stop"
    st.markdown(
        f"""
        <div class="plan">
          <div class="detail">Recommended plan · {best.stops}-stop</div>
          <div class="title">{best.label}</div>
          <div class="detail">Pit on {pits} · race time {format_race_time(best.total_time)} · {margin}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    plot(charts.stint_timeline(strategies))

    table = pd.DataFrame(
        {
            "Rank": range(1, len(strategies) + 1),
            "Strategy": [s.label for s in strategies],
            "Stops": [s.stops for s in strategies],
            "Pit laps": [", ".join(map(str, s.pit_laps)) or "–" for s in strategies],
            "Race time": [format_race_time(s.total_time) for s in strategies],
            "Gap (s)": [s.total_time - best.total_time for s in strategies],
        }
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={"Gap (s)": st.column_config.NumberColumn(format="+%.2f")},
    )

    lap_plan = pd.DataFrame({"lap": range(1, setup.laps + 1)})
    lap_plan["compound"] = [s.compound for s in best.stints for _ in range(s.laps)]
    lap_plan["tyre_age"] = [age for s in best.stints for age in range(1, s.laps + 1)]
    lap_plan["lap_time_s"] = model.lap_times(best.compounds, best.pit_laps).round(3)
    lap_plan["pit"] = lap_plan["lap"].isin(best.pit_laps)

    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Lap-by-lap plan (CSV)",
        lap_plan.to_csv(index=False),
        file_name=f"strategy_{circuit_name.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        width="stretch",
    )
    d2.download_button(
        "⬇️ All strategies (JSON)",
        json.dumps(
            {
                "circuit": circuit_name,
                "setup": {
                    k: (v.value if isinstance(v, Conditions) else v) for k, v in setup.__dict__.items()
                },
                "strategies": [
                    {"compounds": s.compounds, "pit_laps": s.pit_laps, "race_time_s": round(s.total_time, 3)}
                    for s in strategies
                ],
            },
            indent=2,
        ),
        file_name="strategies.json",
        mime="application/json",
        width="stretch",
    )

with tab_pace:
    options = {f"#{i + 1} {s.label}": s for i, s in enumerate(strategies)}
    picked = st.multiselect("Compare strategies", list(options), default=list(options)[:3], max_selections=5)
    chosen = [options[k] for k in picked] or [best]

    left, right = st.columns(2)
    with left:
        st.subheader("Lap times")
        plot(charts.lap_time_trace(model, chosen))
    with right:
        st.subheader("Gap to first selection")
        plot(charts.gap_trace(model, chosen))

    st.subheader("Tyre degradation")
    st.caption("Lap time against tyre age at half-race fuel load. Watch for the cliff.")
    plot(charts.tyre_degradation(model))

with tab_sc:
    candidates = strategies[:6]
    with st.spinner("Simulating races..."):
        result = run_simulation(setup, candidates, n_sims)
    summary = result.summary()
    robust = summary.iloc[0]

    if robust["Strategy"] == best.label:
        st.success(
            f"**{best.label}** is both the fastest on paper and the best bet once safety cars are "
            f"included (fastest in {robust['Win rate']:.0%} of {n_sims:,} races)."
        )
    else:
        st.warning(
            f"With safety cars factored in, **{robust['Strategy']}** has the best expected race time, "
            f"even though **{best.label}** is fastest on paper."
        )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("How often each plan wins")
        plot(charts.win_rate_bar(summary))
    with c2:
        st.subheader("Race time spread")
        plot(charts.simulation_distribution(result))

    st.dataframe(
        summary,
        hide_index=True,
        width="stretch",
        column_config={
            "Nominal gap (s)": st.column_config.NumberColumn(format="+%.2f"),
            "Expected time (s)": st.column_config.NumberColumn(format="%.2f"),
            "Std dev (s)": st.column_config.NumberColumn(format="%.2f"),
            "P10 (s)": st.column_config.NumberColumn(format="%.2f"),
            "P90 (s)": st.column_config.NumberColumn(format="%.2f"),
            "Win rate": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1),
        },
    )
    sc_races = int((result.sc_laps > 0).sum())
    st.caption(f"{sc_races:,} of {n_sims:,} simulated races had a safety car.")

with tab_ml:
    predictor = load_predictor()
    if predictor is None:
        st.error("Model files not found in `models/`. See the README to restore them.")
    else:
        st.caption(
            "A pre-trained Random Forest classifier (scikit-learn). It is separate from the strategy "
            "engine and uses its own input categories. Treat its output as a rough indicator."
        )
        weather_default = "Sunny" if conditions is Conditions.DRY else "Rainy"

        def select_option(label: str, feature: str, default: str | None = None) -> str:
            opts = predictor.options(feature)
            idx = opts.index(default) if default in opts else 0
            return st.selectbox(label, opts, index=idx, key=f"ml_{feature}")

        col_in, col_out = st.columns([1, 2])
        with col_in:
            position = st.slider("Starting grid position", 1, 20, 5)
            weather = select_option("Weather", "Weather", weather_default)
            track_type = select_option("Track type", "Track_Type")
            tyre = select_option("Tyre strategy", "Tyre_Strategy")
            style = select_option("Driving style", "Style", "Balanced")
        with col_out:
            prob = predictor.predict(position, weather, track_type, tyre, style)
            st.metric("Win probability", f"{prob:.0%}")
            plot(charts.grid_curve(predictor.grid_curve(weather, track_type, tyre, style), position))
        st.subheader("What drives the prediction")
        plot(charts.feature_importance(predictor.feature_importances()))

with tab_about:
    st.markdown(
        """
### The lap time model
Every lap is simulated as:

`lap time = base × conditions + fuel + compound offset + degradation + cliff`

| Term | What it represents |
|---|---|
| **Fuel** | 100 kg at the start, 0.03 s per kg, burning linearly to zero |
| **Compound offset** | Softs are fastest when new; Mediums ≈ 0.55 s and Hards ≈ 1.0 s slower |
| **Degradation** | Linear wear per lap, 30% stronger on a full tank, scaled by circuit severity and track temperature |
| **Cliff** | Quadratic drop-off once a tyre passes its useful life |
| **Pit stop** | Pit lane loss plus a traffic penalty that grows with overtaking difficulty |

### Finding the optimum
For every legal compound sequence with up to the chosen number of stops, the exact best pit laps
are found with **dynamic programming** over laps completed. Dry races must use at least two
different dry compounds, as the sporting regulations require.

### Safety car simulation
Each race is replayed thousands of times. A safety car appears with the circuit's probability,
on a random lap, for 3–5 laps. A team may move one planned stop into that window if it's within
8 laps of the plan, and a stop under the safety car costs only 45% of a normal one.

### Limitations
Circuit figures are approximations for modelling, not official timing data. The model doesn't simulate
other cars, tyre allocation limits, weather changes during the race, or the undercut and overcut.
        """
    )
