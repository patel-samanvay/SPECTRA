"""Public, read-only SPECTRA results viewer. No model, packet or account access."""

import gzip
import json
import time
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="SPECTRA | Wi-Fi occupancy", page_icon="📶", layout="wide"
)
AQUA, VIOLET = "#13b6b4", "#9774ed"
LABELS = {
    "Mean": "Training mean",
    "Dummy": "Class prior",
    "ExtraReg": "Extra Trees regression",
    "Linear": "Linear regression",
    "ForestReg": "Random forest regression",
    "Forest": "Random forest",
    "Extra": "Extra Trees",
    "Tree": "Decision tree",
    "Dual": "Dual branch",
    "Late": "Late fusion",
    "Ridge": "Ridge regression",
    "Logistic": "Logistic regression",
    "Ordinal": "Ordinal classification",
}
MODES = ["RSSI", "CSI", "Hybrid"]


@st.cache_resource
def load_results():
    with gzip.open(Path(__file__).with_name("predictions.json.gz"), "rt") as file:
        records = json.load(file)
    traces = {r["group"]: r.pop("series") for r in records}
    df = pd.DataFrame(records).set_index("group")
    for key in ["width", "mae", "accuracy", "within1", "A", "B", "C"]:
        df[key] = df[key].astype(float)
    df["model"] = df.algorithm.map(lambda a: LABELS.get(a, a))
    df["input"] = df.apply(lambda r: f"{r.method} / {r.subset} / {r.reduction}", axis=1)
    return df.sort_values("mae"), traces


def card_row(values):
    for column, (label, value) in zip(st.columns(len(values)), values):
        column.metric(label, value, border=True)


def line_chart(t, actual, pred, elapsed):
    fig = go.Figure()
    fig.add_scatter(
        x=t,
        y=[actual] * len(t),
        mode="lines",
        name="Recorded",
        line={"color": VIOLET, "width": 2, "dash": "dash"},
    )
    fig.add_scatter(
        x=t[: len(pred)],
        y=pred,
        mode="lines+markers",
        name="Predicted",
        line={"color": AQUA, "width": 2, "shape": "hv"},
        marker={"size": 5},
    )
    fig.add_vline(x=elapsed, line_width=1, line_color="#8594a8")
    fig.update_layout(
        height=310,
        hovermode="x unified",
        margin={"l": 0, "r": 15, "t": 30, "b": 10},
        legend={"orientation": "h", "y": 1.16},
        xaxis_title="Recording time (s)",
        yaxis_title="People",
        yaxis={"range": [-0.35, 7.35], "dtick": 1},
    )
    st.plotly_chart(fig, width="stretch", key="trace")


df, traces = load_results()
st.markdown("**SPECTRA**　 /　 Wi-Fi sensing")
st.title("How well does Wi-Fi count people?")
st.caption(
    "RECORDED DATA　 •　 Three rooms　 •　 Counts 0–7　 •　 Saved test predictions"
)
st.write(
    "Choose a recording to see what a model predicted after training on the other two rooms. "
    "Each point represents one non-overlapping window. This demo has no live sensor or training service."
)
with st.sidebar:
    st.header("Recording")
    room = st.segmented_control(
        "Held-out room", list("ABC"), default="C", selection_mode="single"
    )
    if room is None:
        room = "C"
    actual = st.select_slider("Recorded occupancy", options=list(range(8)), value=3)
    st.header("Experiment")
    mode = st.radio("Signal", MODES, index=2, horizontal=True)
    width = st.selectbox(
        "Window length",
        sorted(df.width.unique()),
        index=2,
        format_func=lambda x: f"{x:g} s",
    )
    candidates = df[(df["mode"] == mode) & (df.width == width)]
    ids = list(candidates.index)
    group = st.selectbox(
        "Model and inputs",
        ids,
        format_func=lambda g: (
            f"{df.loc[g, 'model']} · {df.loc[g, 'profile']} · {df.loc[g, 'input']} · {g[:4]}"
        ),
    )
    st.caption(
        "Input labels show the filter, feature subset and dimensionality reduction. "
        "Neural models use sequences. Calibrated hybrid inputs use RSSI scaling."
    )
    st.divider()
    st.markdown(
        "**RSSI** measures received signal strength. **CSI** describes the channel across "
        "antenna links and frequencies. **Hybrid** combines both."
    )

row = df.loc[group]
key = room + str(actual)
data = traces[group][key]
t, counts = map(list, zip(*data))
st.subheader(f"Room {room} · {mode} · {row.model}")
st.caption(
    f"Trained on rooms {' and '.join(r for r in 'ABC' if r != room)}. "
    f"{len(t)} windows of {width:g} s. Playback waits at most 2 seconds between estimates."
)
s = st.session_state
if s.get("selection") != (group, key):
    s.selection = (group, key)
    s.position, s.playing = 1, False
    s.pop("next_position", None)
elif "next_position" in s:
    nxt = s.pop("next_position")
    if s.playing:
        s.position = nxt


def toggle():
    if s.position == len(t):
        s.position = 1
    s.playing = not s.playing


def reset():
    s.position, s.playing = 1, False


def pause():
    s.playing = False


a, b, c, d = st.columns([1, 1, 1, 4], vertical_alignment="bottom")
a.button(
    "Pause" if s.playing else "Play", on_click=toggle, type="primary", width="stretch"
)
b.button("Restart", on_click=reset, width="stretch")
speed = c.selectbox(
    "Speed", [0.5, 1, 2, 5, 10], index=2, format_func=lambda x: f"{x:g}×"
)
pos = d.slider("Window", 1, len(t), key="position", on_change=pause)
estimate = counts[pos - 1]
card_row(
    [
        ("Predicted", estimate),
        ("Recorded", actual),
        ("Absolute error", abs(estimate - actual)),
        ("Window end", f"{t[pos - 1]:.1f} s"),
    ]
)
line_chart(t, actual, counts[:pos], t[pos - 1])
st.subheader("Performance across unseen rooms")
st.caption(
    "The scores below cover all counts and all recordings for this configuration. "
    "Each room has equal weight. Lower mean absolute error (MAE) is better."
)
card_row(
    [
        ("MAE in people", f"{row.mae:.3f}"),
        ("Exact count", f"{row.accuracy:.1%}"),
        ("Within one person", f"{row.within1:.1%}"),
        ("Worst room MAE", f"{max(row.A, row.B, row.C):.3f}"),
    ]
)
scores = go.Figure(
    go.Bar(
        x=["Room A", "Room B", "Room C"],
        y=[row.A, row.B, row.C],
        texttemplate="%{y:.3f}",
        textposition="outside",
        cliponaxis=False,
        marker_color=[AQUA if r == room else VIOLET for r in "ABC"],
    )
)
scores.update_layout(
    height=230,
    yaxis_title="MAE (people)",
    bargap=0.58,
    margin={"t": 26, "b": 0, "l": 0, "r": 0},
)
st.plotly_chart(scores, width="stretch", key="rooms")
st.subheader("Compare models")
signal = st.selectbox("Compare signals", ["All signals"] + MODES)
profile = st.selectbox(
    "Experiment profile", ["All profiles", "standard", "quick", "full", "custom"]
)
show = df if signal == "All signals" else df[df["mode"] == signal]
if profile != "All profiles":
    show = show[show.profile == profile]
table = show[
    [
        "model",
        "mode",
        "width",
        "mae",
        "accuracy",
        "within1",
        "A",
        "B",
        "C",
        "input",
        "profile",
    ]
].copy()
table.columns = [
    "Model",
    "Signal",
    "Seconds",
    "MAE",
    "Exact %",
    "Within 1 %",
    "A",
    "B",
    "C",
    "Inputs",
    "Profile",
]
table[["Exact %", "Within 1 %"]] *= 100
if table.empty:
    st.info("No saved results match these filters.")
else:
    st.dataframe(table.round(3), width="stretch", hide_index=True)
    st.download_button(
        "Download comparison CSV",
        table.to_csv(index=False),
        "spectra-comparison.csv",
        "text/csv",
    )
with st.expander("Interpretation and data attribution"):
    st.write(
        "There is one recording for each room and count. Nearby windows are correlated. "
        "The 152 configurations share test recordings. Rankings are exploratory. "
        "Results on these three rooms cannot establish performance in a new building."
    )
    st.markdown(
        "Measurements from [RadioPoints WiFi-CrowdCounting](https://github.com/RadioPoints/Device-free_RF_Human_Sensing_Datasets). "
        "For non-commercial research. Original work by Di Domenico and colleagues, "
        "[WiMob 2016](https://doi.org/10.1109/WiMOB.2016.7763227) and "
        "[WPA 2016](https://doi.org/10.1145/2935651.2935657)."
    )
if s.playing:
    if pos == len(t):
        s.playing = False
        st.rerun()
    else:
        time.sleep(min((t[pos] - t[pos - 1]) / speed, 2.0))
        s.next_position = pos + 1
        st.rerun()
