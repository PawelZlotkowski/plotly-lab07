"""
Motor Amplification — Range-of-Motion Visualisation
=====================================================
Loads one of the XRehab motor amplification JSON files (479379.json,
005774.json, 926818.json from the lab's data/ folder).

If no real file is found it falls back to synthetic data that mirrors the
expected format, so the visualisation still runs out-of-the-box.

Expected JSON structure
-----------------------
{
  "id": "MotorAmp-479379",
  "amplification": 1.5,
  "handData": [
    {"x": float, "y": float, "z": float, "time": float_ms},
    ...
  ],
  "adaptedHandData": [
    {"x": float, "y": float, "z": float, "time": float_ms},
    ...
  ]
}

Visualisations produced
-----------------------
  • Horizontal (X)  movement over time — actual vs amplified
  • Vertical   (Y)  movement over time — actual vs amplified
  • 2-D path   (X vs Y) — hand trajectory in the horizontal / vertical plane
  • 3-D path         — full world-space trajectory
"""

import json
import pathlib

import gradio as gr
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Try to load real data; fall back to synthetic ─────────────────────────
_DATA_DIR = pathlib.Path(__file__).parent / "data"
_CANDIDATES = ["479379.json", "005774.json", "926818.json"]


def _load_data():
    for name in _CANDIDATES:
        p = _DATA_DIR / name
        if p.exists():
            with p.open() as f:
                return json.load(f), name
    return _generate_sample(), "sample (synthetic)"


def _generate_sample():
    """Return a realistic synthetic dataset when the real files are absent."""
    rng = np.random.default_rng(0)
    n   = 400                           # ~40 s at 10 Hz
    t   = np.linspace(0, 40_000, n)    # ms

    # Simulate a reach-and-retract exercise — slow sinusoid + noise
    freq_h, freq_v = 0.12, 0.09        # Hz
    amp_h_real,  amp_v_real  = 0.18, 0.14   # metres — patient's actual range
    amp_h_adapt, amp_v_adapt = 0.27, 0.21   # metres — amplified target (×1.5)

    t_s = t / 1000.0
    hand_x = amp_h_real  * np.sin(2 * np.pi * freq_h * t_s) + rng.normal(0, 0.005, n)
    hand_y = amp_v_real  * np.sin(2 * np.pi * freq_v * t_s + 0.9) + rng.normal(0, 0.005, n)
    hand_z = 0.55 * np.ones(n)         + rng.normal(0, 0.002, n)

    adpt_x = amp_h_adapt * np.sin(2 * np.pi * freq_h * t_s)
    adpt_y = amp_v_adapt * np.sin(2 * np.pi * freq_v * t_s + 0.9)
    adpt_z = hand_z.copy()

    def _pack(xs, ys, zs):
        return [{"x": float(xs[i]), "y": float(ys[i]),
                 "z": float(zs[i]), "time": float(t[i])}
                for i in range(n)]

    return {
        "id": "MotorAmp-SAMPLE",
        "amplification": 1.5,
        "handData":        _pack(hand_x, hand_y, hand_z),
        "adaptedHandData": _pack(adpt_x, adpt_y, adpt_z),
    }


DATA, SOURCE = _load_data()


# ── Build arrays ───────────────────────────────────────────────────────────
def _arrays(records):
    t = np.array([r["time"] / 1000 for r in records])   # seconds
    x = np.array([r["x"]           for r in records])
    y = np.array([r["y"]           for r in records])
    z = np.array([r["z"]           for r in records])
    return t, x, y, z


# ── 1. Horizontal + Vertical over time ────────────────────────────────────
def plot_time_series(data):
    th, hx, hy, hz = _arrays(data["handData"])
    ta, ax, ay, az = _arrays(data["adaptedHandData"])

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        subplot_titles=("Horizontal movement (X)", "Vertical movement (Y)"),
        vertical_spacing=0.12,
    )

    # -- Horizontal --
    fig.add_trace(go.Scatter(
        x=th, y=hx, mode="lines",
        line=dict(color="#3498DB", width=1.5),
        name="Hand (actual)"), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=ta, y=ax, mode="lines",
        line=dict(color="#E74C3C", width=1.5, dash="dash"),
        name="Adapted (amplified)"), row=1, col=1)

    # -- Vertical --
    fig.add_trace(go.Scatter(
        x=th, y=hy, mode="lines",
        line=dict(color="#2ECC71", width=1.5),
        name="Hand (actual)", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=ta, y=ay, mode="lines",
        line=dict(color="#E67E22", width=1.5, dash="dash"),
        name="Adapted (amplified)", showlegend=False), row=2, col=1)

    fig.update_yaxes(title_text="X position (m)", row=1, col=1)
    fig.update_yaxes(title_text="Y position (m)", row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)

    _add_range_annotation(fig, hx, ax, row=1, label="H range")
    _add_range_annotation(fig, hy, ay, row=2, label="V range")

    fig.update_layout(
        title=f"Range of Motion over Time — {data['id']}  (source: {SOURCE})",
        height=600,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _add_range_annotation(fig, hand_vals, adpt_vals, row, label):
    h_range = hand_vals.max() - hand_vals.min()
    a_range = adpt_vals.max() - adpt_vals.min()
    fig.add_annotation(
        xref="paper", yref=f"y{row if row > 1 else ''}",
        x=1.01, y=hand_vals.mean(),
        text=f"{label}<br>actual:  {h_range*100:.1f} cm<br>adapted: {a_range*100:.1f} cm",
        showarrow=False, align="left",
        font=dict(size=10), bordercolor="gray", borderwidth=1,
        bgcolor="white",
    )


# ── 2. 2-D Path (X vs Y) ──────────────────────────────────────────────────
def plot_2d_path(data):
    _, hx, hy, _ = _arrays(data["handData"])
    _, ax, ay, _ = _arrays(data["adaptedHandData"])

    fig = go.Figure()

    # convex hull to show range envelope
    _add_hull(fig, hx, hy,  "#3498DB", "Actual range hull")
    _add_hull(fig, ax, ay, "#E74C3C", "Adapted range hull")

    fig.add_trace(go.Scatter(
        x=hx, y=hy, mode="lines",
        line=dict(color="#3498DB", width=1.5, dash="dot"),
        opacity=0.5, name="Hand path (actual)"))
    fig.add_trace(go.Scatter(
        x=ax, y=ay, mode="lines",
        line=dict(color="#E74C3C", width=1.5, dash="dot"),
        opacity=0.5, name="Adapted path"))

    # start / end markers
    for xs, ys, colour, prefix in [
        (hx, hy, "#3498DB", "Actual"),
        (ax, ay, "#E74C3C", "Adapted"),
    ]:
        fig.add_trace(go.Scatter(
            x=[xs[0]], y=[ys[0]],
            mode="markers+text", marker=dict(size=12, color=colour, symbol="circle"),
            text=[f"{prefix} start"], textposition="top center",
            showlegend=False))

    fig.update_layout(
        title=f"Hand Trajectory (X vs Y) — {data['id']}",
        xaxis_title="Horizontal position X (m)",
        yaxis_title="Vertical position Y (m)",
        xaxis=dict(scaleanchor="y", scaleratio=1),
        height=560,
        template="plotly_white",
    )
    return fig


def _add_hull(fig, xs, ys, colour, name):
    """Draw the convex hull of the scatter as a filled shape."""
    from scipy.spatial import ConvexHull  # only needed here
    pts = np.column_stack([xs, ys])
    try:
        hull = ConvexHull(pts)
        hx_h = np.append(pts[hull.vertices, 0], pts[hull.vertices[0], 0])
        hy_h = np.append(pts[hull.vertices, 1], pts[hull.vertices[0], 1])
        fig.add_trace(go.Scatter(
            x=hx_h, y=hy_h, mode="lines",
            fill="toself", fillcolor=colour,
            line=dict(color=colour, width=1.5),
            opacity=0.15, name=name))
    except Exception:
        pass   # too few points, skip hull


# ── 3. 3-D Path ────────────────────────────────────────────────────────────
def plot_3d_path(data):
    th, hx, hy, hz = _arrays(data["handData"])
    _,  ax, ay, az = _arrays(data["adaptedHandData"])

    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=hx, y=hy, z=hz,
        mode="lines", line=dict(color="#3498DB", width=3),
        name="Hand (actual)"))
    fig.add_trace(go.Scatter3d(
        x=ax, y=ay, z=az,
        mode="lines", line=dict(color="#E74C3C", width=3, dash="dash"),
        name="Adapted (amplified)"))

    fig.update_layout(
        title=f"3-D Hand Trajectory — {data['id']}",
        scene=dict(
            xaxis_title="X (horizontal, m)",
            yaxis_title="Y (vertical, m)",
            zaxis_title="Z (depth, m)",
        ),
        height=650,
    )
    return fig


# ── Gradio UI ──────────────────────────────────────────────────────────────
VIEWS = {
    "Time series  (X & Y over time)":  lambda: plot_time_series(DATA),
    "2-D path  (X vs Y trajectory)":   lambda: plot_2d_path(DATA),
    "3-D path  (full trajectory)":     lambda: plot_3d_path(DATA),
}


def update_view(name):
    return VIEWS[name]()


with gr.Blocks() as app:
    gr.Markdown("# 💪 Motor Amplification — Range of Motion")
    gr.Markdown(
        "**Blue** = patient's actual hand movement.  "
        "**Red / dashed** = the amplified target position the VR app projected.  \n"
        f"Data source: `{SOURCE}`"
    )

    selector = gr.Radio(
        choices=list(VIEWS.keys()),
        value=list(VIEWS.keys())[0],
        label="Select view",
        interactive=True,
    )
    plot_out = gr.Plot(value=plot_time_series(DATA))
    selector.change(fn=update_view, inputs=selector, outputs=plot_out)

app.launch()
