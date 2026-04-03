"""
Hemianopsia Visual Field Test — Data Visualisation
===================================================
Loads the JSON produced by the XRehab VR application and renders two views:
  • 2-D  — Visual field scatter (like a Goldman perimetry chart)
  • 3-D  — Full 3-D scatter preserving the original world-space coordinates

Data fields used
  seenPoints    – stimuli the patient reacted to (list of {x, y, z})
  unSeenPoints  – stimuli the patient missed      (list of {x, y, z})
  reactionTimes – reaction time in ms for each seenPoint (same order)
  settings      – metadata describing the session
"""

import json
import pathlib
import math

import gradio as gr
import plotly.graph_objects as go
import numpy as np

# ── Load data ──────────────────────────────────────────────────────────────
DATA_PATH = pathlib.Path(__file__).parent / "data" / "hemianopsia_data.json"
with DATA_PATH.open() as f:
    DATA = json.load(f)


# ── Helper: convert world-space (x, y, z) → visual-field angle (°) ────────
def to_angle(coord, z_ref=None):
    """Return (h_deg, v_deg) from a point dict {x, y, z}."""
    z = coord["z"] if z_ref is None else z_ref
    h = math.degrees(math.atan2(coord["x"], z))
    v = math.degrees(math.atan2(coord["y"], z))
    return h, v


# ── 2-D Visual Field Plot ──────────────────────────────────────────────────
def plot_2d(data):
    seen        = data["seenPoints"]
    unseen      = data["unSeenPoints"]
    rt          = np.asarray(data["reactionTimes"], dtype=float)
    h_fov       = data["settings"]["horizontalFOV"]
    v_fov       = data["settings"]["verticalFOV"]
    patient_id  = data["id"]
    fix_pct     = data["fixationPercent"]

    # project to degrees
    seen_h,   seen_v   = zip(*[to_angle(p) for p in seen])
    unseen_h, unseen_v = zip(*[to_angle(p) for p in unseen])

    # size: larger dot = slower reaction time
    rt_norm = (rt - rt.min()) / (rt.max() - rt.min() + 1e-9)
    sizes   = 12 + 20 * rt_norm

    fig = go.Figure()

    # ---- FOV boundary rings ----
    theta = np.linspace(0, 2 * math.pi, 300)
    for r in [10, 20]:
        fig.add_trace(go.Scatter(
            x=r * np.cos(theta),
            y=r * np.sin(theta),
            mode="lines",
            line=dict(color="lightgray", width=1, dash="dot"),
            showlegend=False,
            hoverinfo="skip",
        ))

    # ---- Quadrant labels ----
    for lx, ly, label in [
        ( 22,  0, "RIGHT →"), (-22,  0, "← LEFT"),
        (  0, 22, "UP ↑"),    (  0, -22, "↓ DOWN"),
    ]:
        fig.add_annotation(x=lx, y=ly, text=label,
                           showarrow=False, font=dict(size=9, color="gray"))

    # ---- Unseen stimuli ----
    fig.add_trace(go.Scatter(
        x=list(unseen_h), y=list(unseen_v),
        mode="markers",
        marker=dict(
            size=18, color="#E74C3C", symbol="x",
            line=dict(color="#C0392B", width=2),
        ),
        name=f"Not Seen ({len(unseen)})",
        hovertemplate="<b>NOT SEEN</b><br>H: %{x:.1f}°  V: %{y:.1f}°<extra></extra>",
    ))

    # ---- Seen stimuli (colour = reaction time) ----
    fig.add_trace(go.Scatter(
        x=list(seen_h), y=list(seen_v),
        mode="markers",
        marker=dict(
            size=sizes,
            color=rt,
            colorscale="RdYlGn_r",
            cmin=rt.min(), cmax=rt.max(),
            colorbar=dict(title="Reaction<br>Time (ms)", len=0.6),
            showscale=True,
            opacity=0.85,
            line=dict(color="white", width=0.5),
        ),
        name=f"Seen ({len(seen)})",
        hovertemplate=(
            "<b>SEEN</b><br>H: %{x:.1f}°  V: %{y:.1f}°"
            "<br>RT: %{marker.color:.0f} ms<extra></extra>"
        ),
    ))

    # ---- Fixation cross ----
    fig.add_trace(go.Scatter(
        x=[0], y=[0],
        mode="markers+text",
        marker=dict(size=14, color="black", symbol="cross-thin", line=dict(width=3)),
        text=["Fixation"], textposition="top center",
        textfont=dict(size=9),
        name="Fixation point",
        hoverinfo="skip",
    ))

    fig.update_layout(
        title=(
            f"Visual Field Test — {patient_id}<br>"
            f"<sup>Fixation: {fix_pct}%  |  Seen: {len(seen)}  |  Unseen: {len(unseen)}  "
            f"|  Avg RT: {rt.mean():.0f} ms</sup>"
        ),
        xaxis=dict(
            title="Horizontal (°)",
            range=[-h_fov / 2 - 5, h_fov / 2 + 5],
            zeroline=True, zerolinecolor="lightgray",
            scaleanchor="y", scaleratio=1,
        ),
        yaxis=dict(
            title="Vertical (°)",
            range=[-v_fov / 2 - 5, v_fov / 2 + 5],
            zeroline=True, zerolinecolor="lightgray",
        ),
        height=620,
        template="plotly_white",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    return fig


# ── 3-D Scatter ────────────────────────────────────────────────────────────
def plot_3d(data):
    seen   = data["seenPoints"]
    unseen = data["unSeenPoints"]
    rt     = data["reactionTimes"]

    fig = go.Figure()

    fig.add_trace(go.Scatter3d(
        x=[p["x"] for p in unseen],
        y=[p["y"] for p in unseen],
        z=[p["z"] for p in unseen],
        mode="markers",
        marker=dict(size=8, color="#E74C3C", symbol="x"),
        name=f"Not Seen ({len(unseen)})",
    ))
    fig.add_trace(go.Scatter3d(
        x=[p["x"] for p in seen],
        y=[p["y"] for p in seen],
        z=[p["z"] for p in seen],
        mode="markers",
        marker=dict(
            size=7, color=rt,
            colorscale="RdYlGn_r",
            colorbar=dict(title="RT (ms)"),
            showscale=True,
        ),
        name=f"Seen ({len(seen)})",
        hovertemplate="x: %{x:.1f}  y: %{y:.1f}  z: %{z:.1f}<br>RT: %{marker.color:.0f} ms<extra></extra>",
    ))
    # origin / fixation ray
    fig.add_trace(go.Scatter3d(
        x=[0, 0], y=[0, 0], z=[0, 60],
        mode="lines",
        line=dict(color="black", width=2, dash="dash"),
        name="Gaze direction",
    ))

    fig.update_layout(
        title=f"3-D Visual Field — {data['id']}",
        scene=dict(
            xaxis_title="X (horizontal)",
            yaxis_title="Y (vertical)",
            zaxis_title="Z (depth)",
        ),
        height=700,
    )
    return fig


# ── Gradio UI ──────────────────────────────────────────────────────────────
def update_view(view_name):
    if view_name == "2-D Visual Field":
        return plot_2d(DATA)
    return plot_3d(DATA)


with gr.Blocks() as app:
    gr.Markdown("# 👁️ Hemianopsia — Visual Field Test Visualisation")
    gr.Markdown(
        "Each dot represents a **stimulus** shown inside the 40° × 40° visual field.  \n"
        "🔴 Cross = stimulus **not seen** by the patient.  \n"
        "🟢→🔴 Circle = stimulus **seen** — colour and size encode reaction time "
        "(green/small = fast, red/large = slow)."
    )

    view_selector = gr.Radio(
        choices=["2-D Visual Field", "3-D Scatter"],
        value="2-D Visual Field",
        label="Visualisation mode",
        interactive=True,
    )
    plot_out = gr.Plot(value=plot_2d(DATA))
    view_selector.change(fn=update_view, inputs=view_selector, outputs=plot_out)

    with gr.Accordion("Session metadata", open=False):
        gr.JSON(value=DATA["settings"])

app.launch()
