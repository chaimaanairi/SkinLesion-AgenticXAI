"""Charts of the Stage 5 judge results, shared by Research Results and the Presentation."""

import altair as alt
import pandas as pd
import streamlit as st

from app.ui.components import _chart_theme
from app.ui.theme import AMBER, MUTED, TEAL, VIOLET


def judge_rates(t7: pd.DataFrame, height: int = 300) -> None:
    d = t7.copy()
    d["System"] = d["system"].str.upper()
    pts = alt.Chart(d).mark_point(filled=True, size=120, color=VIOLET).encode(
        x=alt.X("System:N", title=None),
        y=alt.Y("supported_weighted:Q", title="Judge-supported rate (S)", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        tooltip=["System", alt.Tooltip("supported_weighted:Q", format=".1%", title="rate"),
                 alt.Tooltip("ci_low:Q", format=".1%"), alt.Tooltip("ci_high:Q", format=".1%"), "labelled"])
    bars = alt.Chart(d).mark_rule(color=VIOLET, strokeWidth=2).encode(x="System:N", y="ci_low:Q", y2="ci_high:Q")
    lbl = alt.Chart(d).mark_text(dx=30, color="#1F2430").encode(
        x="System:N", y="supported_weighted:Q", text=alt.Text("supported_weighted:Q", format=".1%"))
    st.altair_chart(_chart_theme((bars + pts + lbl).properties(height=height, title="Supported claims per system (95% CI)")),
                    use_container_width=True)


def judge_differences(t10: pd.DataFrame, height: int = 300) -> list[str]:
    d = t10.copy()
    d["sig"] = (d["ci_low"] > 0) | (d["ci_high"] < 0)
    scale = alt.Scale(domain=[True, False], range=[TEAL, AMBER])
    base = alt.Chart(d).encode(y=alt.Y("comparison:N", sort=list(d["comparison"]), title=None))
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=MUTED, strokeDash=[4, 4]).encode(x="x:Q")
    rule = base.mark_rule(strokeWidth=2).encode(
        x=alt.X("ci_low:Q", title="Difference in supported rate", axis=alt.Axis(format="%")), x2="ci_high:Q",
        color=alt.Color("sig:N", scale=scale, legend=None))
    dot = base.mark_point(filled=True, size=110).encode(
        x="difference:Q", color=alt.Color("sig:N", scale=scale, legend=None),
        tooltip=["comparison", alt.Tooltip("difference:Q", format="+.1%"), alt.Tooltip("ci_low:Q", format="+.1%"),
                 alt.Tooltip("ci_high:Q", format="+.1%")])
    st.altair_chart(_chart_theme((zero + rule + dot).properties(height=height, title="Differences between systems (95% CI)")),
                    use_container_width=True)
    return d[~d["sig"]]["comparison"].tolist()
