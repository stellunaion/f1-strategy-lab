from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from f1_strategy.model import RaceModel
from f1_strategy.optimizer import Strategy
from f1_strategy.simulation import SimulationResult
from f1_strategy.tyres import COMPOUNDS

LINE_COLORS = ["#E10600", "#00D2BE", "#FF8700", "#9B5DE5", "#3671C6"]
LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=10, r=10, t=40, b=10),
    font=dict(family="Inter, sans-serif"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
)


def _compound_color(name: str) -> str:
    return COMPOUNDS[name].color if name in COMPOUNDS else "#888888"


def stint_timeline(strategies: Sequence[Strategy]) -> go.Figure:
    fig = go.Figure()
    labels = [f"#{i + 1}  {s.short_label}" for i, s in enumerate(strategies)]
    shown: set[str] = set()
    for label, strat in zip(labels, strategies):
        for stint in strat.stints:
            fig.add_trace(
                go.Bar(
                    y=[label],
                    x=[stint.laps],
                    base=[stint.start_lap - 1],
                    orientation="h",
                    name=stint.compound,
                    legendgroup=stint.compound,
                    showlegend=stint.compound not in shown,
                    marker=dict(color=_compound_color(stint.compound), line=dict(color="#15151E", width=2)),
                    text=f"{stint.compound[0]} · {stint.laps}",
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(color="#15151E"),
                    hovertemplate=(
                        f"{stint.compound}<br>Laps {stint.start_lap}–{stint.end_lap}"
                        f" ({stint.laps} laps)<extra></extra>"
                    ),
                )
            )
            shown.add(stint.compound)
    fig.update_layout(
        **LAYOUT,
        barmode="overlay",
        height=70 + 42 * len(strategies),
        xaxis=dict(title="Lap", range=[0, strategies[0].race_laps], dtick=5),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def lap_time_trace(model: RaceModel, strategies: Sequence[Strategy]) -> go.Figure:
    fig = go.Figure()
    laps = np.arange(1, model.laps + 1)
    for i, strat in enumerate(strategies):
        times = model.lap_times(strat.compounds, strat.pit_laps)
        times[np.asarray(strat.pit_laps, dtype=int) - 1] = np.nan
        fig.add_trace(
            go.Scatter(
                x=laps,
                y=times,
                mode="lines",
                name=strat.short_label,
                line=dict(color=LINE_COLORS[i % len(LINE_COLORS)], width=2),
                connectgaps=False,
                hovertemplate="Lap %{x}<br>%{y:.3f}s<extra>" + strat.short_label + "</extra>",
            )
        )
    fig.update_layout(**LAYOUT, height=380, xaxis_title="Lap", yaxis_title="Lap time (s)")
    return fig


def gap_trace(model: RaceModel, strategies: Sequence[Strategy]) -> go.Figure:
    reference = np.cumsum(model.lap_times(strategies[0].compounds, strategies[0].pit_laps))
    fig = go.Figure()
    laps = np.arange(1, model.laps + 1)
    for i, strat in enumerate(strategies):
        cumulative = np.cumsum(model.lap_times(strat.compounds, strat.pit_laps))
        fig.add_trace(
            go.Scatter(
                x=laps,
                y=cumulative - reference,
                mode="lines",
                name=strat.short_label,
                line=dict(color=LINE_COLORS[i % len(LINE_COLORS)], width=2),
                hovertemplate="Lap %{x}<br>%{y:+.2f}s<extra>" + strat.short_label + "</extra>",
            )
        )
    fig.add_hline(y=0, line=dict(color="#666", dash="dot"))
    fig.update_layout(
        **LAYOUT,
        height=380,
        xaxis_title="Lap",
        yaxis=dict(title=f"Gap to {strategies[0].short_label} (s)", autorange="reversed"),
    )
    return fig


def tyre_degradation(model: RaceModel, max_age: int = 45) -> go.Figure:
    fig = go.Figure()
    ages = np.arange(1, max_age + 1)
    mid_lap = model.laps // 2
    for compound in model.compounds.values():
        fig.add_trace(
            go.Scatter(
                x=ages,
                y=model.lap_time(compound, mid_lap, ages),
                mode="lines",
                name=compound.name,
                line=dict(color=compound.color, width=3),
                hovertemplate="Age %{x}<br>%{y:.3f}s<extra>" + compound.name + "</extra>",
            )
        )
    fig.update_layout(**LAYOUT, height=360, xaxis_title="Tyre age (laps)", yaxis_title="Lap time (s)")
    return fig


def simulation_distribution(result: SimulationResult) -> go.Figure:
    best = min(s.total_time for s in result.strategies)
    fig = go.Figure()
    for i, strat in enumerate(result.strategies):
        fig.add_trace(
            go.Box(
                x=result.times[:, i] - best,
                name=strat.short_label,
                marker_color=LINE_COLORS[i % len(LINE_COLORS)],
                boxmean=True,
                hoverinfo="x",
            )
        )
    fig.update_layout(
        **LAYOUT,
        height=60 + 55 * len(result.strategies),
        showlegend=False,
        xaxis_title="Race time vs best plan without safety car (s)",
        yaxis=dict(autorange="reversed"),
    )
    return fig


def win_rate_bar(summary: pd.DataFrame) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=summary["Win rate"] * 100,
            y=summary["Strategy"],
            orientation="h",
            marker_color="#E10600",
            text=[f"{v:.0%}" for v in summary["Win rate"]],
            textposition="outside",
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        **LAYOUT,
        height=60 + 45 * len(summary),
        xaxis=dict(title="Fastest in % of simulations", range=[0, 110]),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def grid_curve(probabilities: np.ndarray, highlight: int) -> go.Figure:
    positions = np.arange(1, len(probabilities) + 1)
    colors = ["#E10600" if p == highlight else "#3A3A48" for p in positions]
    fig = go.Figure(
        go.Bar(
            x=positions,
            y=probabilities * 100,
            marker_color=colors,
            hovertemplate="P%{x}: %{y:.0f}%<extra></extra>",
        )
    )
    fig.update_layout(
        **LAYOUT,
        height=300,
        xaxis=dict(title="Starting position", dtick=1),
        yaxis=dict(title="Win probability (%)", range=[0, 100]),
    )
    return fig


def feature_importance(importances: pd.Series) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=importances.values,
            y=[name.replace("_", " ") for name in importances.index],
            orientation="h",
            marker_color="#00D2BE",
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(**LAYOUT, height=260, xaxis_title="Importance")
    return fig
