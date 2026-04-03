"""
100 Data Visualisations — recreated with Plotly
Reference: https://100.datavizproject.com/

Charts reproduced:
  1. Dumbbell / Connected Dot Plot  — change between two points in time
  2. Heatmap                        — colour-encoded matrix
  3. Treemap                        — hierarchical area chart
  4. Radial / Polar Bar Chart       — bars arranged in a circle
  5. Waterfall Chart                — cumulative flow of values
"""

import gradio as gr
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# ── shared colour palette matching datavizproject pastels ──────────────────
PALETTE = px.colors.qualitative.Pastel

# ── 1. Dumbbell Chart ──────────────────────────────────────────────────────
def chart_dumbbell():
    df = px.data.gapminder()
    countries = [
        "Afghanistan", "Brazil", "China", "France", "Germany",
        "India", "Japan", "Mexico", "Nigeria", "United States",
    ]
    d1952 = df[df["year"] == 1952].set_index("country")["lifeExp"]
    d2007 = df[df["year"] == 2007].set_index("country")["lifeExp"]

    # keep only countries that exist in both years
    valid = [c for c in countries if c in d1952.index and c in d2007.index]

    fig = go.Figure()

    # draw connecting lines first (so dots render on top)
    for country in valid:
        fig.add_shape(
            type="line",
            x0=d1952[country], x1=d2007[country],
            y0=country,        y1=country,
            line=dict(color="#CCCCCC", width=2),
        )

    fig.add_trace(go.Scatter(
        x=[d1952[c] for c in valid], y=valid,
        mode="markers",
        marker=dict(size=14, color="#E74C3C"),
        name="1952",
    ))
    fig.add_trace(go.Scatter(
        x=[d2007[c] for c in valid], y=valid,
        mode="markers",
        marker=dict(size=14, color="#2ECC71"),
        name="2007",
    ))

    fig.update_layout(
        title="Life Expectancy — 1952 vs 2007  (Dumbbell Chart)",
        xaxis_title="Life Expectancy (years)",
        template="plotly_white",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ── 2. Heatmap ─────────────────────────────────────────────────────────────
def chart_heatmap():
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    days   = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    rng = np.random.default_rng(42)
    # simulate average °C: cold in winter, warm in summer, slight weekend dip
    base = np.array([3, 4, 9, 14, 18, 22, 24, 23, 19, 13, 7, 4], dtype=float)
    weekend_offset = np.array([0, 0, 0, 0, 0, -1.5, -1.5])
    z = base[None, :] + weekend_offset[:, None] + rng.uniform(-1, 1, (7, 12))

    fig = go.Figure(data=go.Heatmap(
        z=z,
        x=months,
        y=days,
        colorscale="RdBu_r",
        text=np.round(z, 1),
        texttemplate="%{text}°",
        colorbar=dict(title="°C"),
    ))
    fig.update_layout(
        title="Average Temperature by Month & Day of Week  (Heatmap)",
        template="plotly_white",
        height=400,
    )
    return fig


# ── 3. Treemap ─────────────────────────────────────────────────────────────
def chart_treemap():
    data = dict(
        region=[
            "Asia", "Asia", "Asia", "Asia",
            "Europe", "Europe", "Europe",
            "Americas", "Americas", "Americas",
            "Africa", "Africa",
            "Oceania",
        ],
        country=[
            "China", "India", "Indonesia", "Pakistan",
            "Germany", "France", "United Kingdom",
            "United States", "Brazil", "Mexico",
            "Nigeria", "Ethiopia",
            "Australia",
        ],
        population=[1400, 1380, 275, 225, 84, 68, 67, 331, 213, 129, 218, 125, 26],
    )
    df = pd.DataFrame(data)

    fig = px.treemap(
        df,
        path=[px.Constant("World"), "region", "country"],
        values="population",
        color="population",
        color_continuous_scale="Viridis",
        title="World Population by Region & Country (millions)  (Treemap)",
    )
    fig.update_traces(textinfo="label+value+percent root")
    fig.update_layout(height=600, margin=dict(t=50, l=10, r=10, b=10))
    return fig


# ── 4. Radial / Polar Bar Chart ────────────────────────────────────────────
def chart_radial_bar():
    months   = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    rainfall = [45, 38, 52, 62, 75, 68, 55, 60, 72, 68, 55, 48]

    fig = go.Figure(go.Barpolar(
        r=rainfall,
        theta=months,
        width=1,
        marker_color=rainfall,
        marker_colorscale="Blues",
        marker_line_color="white",
        marker_line_width=1,
        opacity=0.9,
    ))
    fig.update_layout(
        title="Monthly Rainfall (mm)  (Radial Bar Chart)",
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 90]),
            angularaxis=dict(direction="clockwise"),
        ),
        template="plotly_white",
        height=520,
    )
    return fig


# ── 5. Waterfall Chart ─────────────────────────────────────────────────────
def chart_waterfall():
    labels  = ["Budget", "Salaries", "Marketing", "R&D", "Operations", "Revenue", "Final"]
    measures = ["absolute", "relative", "relative", "relative", "relative", "relative", "total"]
    values   = [500_000, -180_000, -60_000, -90_000, -45_000, 320_000, 0]
    texts    = ["€500 k", "−€180 k", "−€60 k", "−€90 k", "−€45 k", "+€320 k", ""]

    fig = go.Figure(go.Waterfall(
        name="P&L",
        orientation="v",
        measure=measures,
        x=labels,
        y=values,
        text=texts,
        textposition="outside",
        connector=dict(line=dict(color="#888", width=1, dash="dot")),
        increasing=dict(marker_color="#2ECC71"),
        decreasing=dict(marker_color="#E74C3C"),
        totals=dict(marker_color="#3498DB"),
    ))
    fig.update_layout(
        title="Annual P&L Breakdown  (Waterfall Chart)",
        yaxis_title="Amount (€)",
        template="plotly_white",
        height=500,
        showlegend=False,
    )
    return fig


# ── Gradio UI ──────────────────────────────────────────────────────────────
CHARTS = {
    "1. Dumbbell Chart":       chart_dumbbell,
    "2. Heatmap":              chart_heatmap,
    "3. Treemap":              chart_treemap,
    "4. Radial Bar Chart":     chart_radial_bar,
    "5. Waterfall Chart":      chart_waterfall,
}


def update_chart(name):
    return CHARTS[name]()


with gr.Blocks() as app:
    gr.Markdown("# 📊 100 Data Visualisations — recreated with Plotly")
    gr.Markdown("Five chart types inspired by [100.datavizproject.com](https://100.datavizproject.com/)")

    selector = gr.Radio(
        choices=list(CHARTS.keys()),
        value=list(CHARTS.keys())[0],
        label="Select a chart type",
        interactive=True,
    )
    plot = gr.Plot(value=chart_dumbbell())
    selector.change(fn=update_chart, inputs=selector, outputs=plot)

app.launch()
