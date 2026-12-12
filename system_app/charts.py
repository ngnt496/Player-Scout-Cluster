"""Interactive raw-attribute comparisons. Group summaries are for display only."""

import pandas as pd
import plotly.graph_objects as go

from system_app.schema import ATTRIBUTE_GROUPS, ATTRIBUTE_LABELS, FEATURE_COLUMNS

COLORS = ("#53e3ae", "#74a9ff")


def radar_chart(target: dict, candidate: dict) -> go.Figure:
    figure = go.Figure()
    groups = list(ATTRIBUTE_GROUPS)
    for player, color in zip((target, candidate), COLORS, strict=True):
        values = [
            sum(player[feature] for feature in features) / len(features)
            for features in ATTRIBUTE_GROUPS.values()
        ]
        figure.add_trace(
            go.Scatterpolar(
                r=[*values, values[0]],
                theta=[*groups, groups[0]],
                fill="toself",
                name=player["name"],
                line={"color": color},
                hovertemplate="%{theta}: %{r:.1f}<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        polar={"bgcolor": "rgba(0,0,0,0)", "radialaxis": {"range": [0, 100]}},
        margin={"l": 55, "r": 55, "t": 30, "b": 65},
        height=440,
        legend={"orientation": "h", "y": -0.15},
    )
    return figure


def attribute_bar_chart(target: dict, candidate: dict) -> go.Figure:
    figure = go.Figure()
    for player, color in zip((target, candidate), COLORS, strict=True):
        figure.add_trace(
            go.Bar(
                x=[player[feature] for feature in FEATURE_COLUMNS],
                y=[ATTRIBUTE_LABELS[feature] for feature in FEATURE_COLUMNS],
                orientation="h",
                name=player["name"],
                marker_color=color,
                hovertemplate="%{y}: %{x}<extra>%{fullData.name}</extra>",
            )
        )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        barmode="group",
        height=1080,
        xaxis={"range": [0, 100], "title": "Chỉ số gốc"},
        yaxis={"autorange": "reversed"},
        margin={"l": 10, "r": 10, "t": 35, "b": 30},
        legend={"orientation": "h", "y": 1.04},
    )
    return figure


def comparison_table(target: dict, candidate: dict) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Chỉ số": [ATTRIBUTE_LABELS[feature] for feature in FEATURE_COLUMNS],
            "Mã feature": FEATURE_COLUMNS,
            "Mục tiêu": [target[feature] for feature in FEATURE_COLUMNS],
            "Ứng viên": [candidate[feature] for feature in FEATURE_COLUMNS],
            "Chênh lệch": [candidate[feature] - target[feature] for feature in FEATURE_COLUMNS],
        }
    )
