
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="Excel Sensor Visualizer & Trend Analyzer", layout="wide")

# -------------------------
# Data Loading Helpers
# -------------------------
def load_excel(file):
    return pd.ExcelFile(file)

def load_sheet(file, sheet_name):
    df = pd.read_excel(file, sheet_name=sheet_name)
    df.columns = df.columns.str.strip()
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    if "Date/Time" in df.columns:
        df["Date/Time"] = pd.to_datetime(df["Date/Time"], errors="coerce", dayfirst=True)
        df = df.dropna(subset=["Date/Time"]).sort_values("Date/Time").reset_index(drop=True)
    return df

# -------------------------
# Utilities
# -------------------------
def shorten_label(name: str, max_len: int = 18, smart: bool = True) -> str:
    if not isinstance(name, str):
        name = str(name)
    if smart:
        for sep in ["/", "\\", "_", "-"]:
            if sep in name:
                name = name.split(sep)[-1]
    if len(name) <= max_len:
        return name
    if max_len <= 1:
        return name[:max_len]
    return name[: max_len - 1] + "…"

def make_tickvals_texts(t0, t1, unit, step, label_style="Both (compact)"):
    """Build tick positions & labels.

    'Both (compact)' -> two-line label: 'Day X' on first row, 'HH:MM AM/PM' on second row.
    'Both' -> two-line label with full timestamp (date + time).
    """
    step = max(1, int(step))
    vals, texts = [], []
    cur = t0
    delta = pd.to_timedelta(step, unit='h' if unit == "Hours" else 'm')
    while cur <= t1:
        day_idx = (cur.normalize() - t0.normalize()).days
        if label_style == "Days only":
            text = f"Day {day_idx}"
        elif label_style == "Timestamp only":
            # Shorter timestamp: DD/MM HH:MM AM/PM (no seconds)
            text = f"{cur.strftime('%d/%m %I:%M %p')}"
        elif label_style == "Both (compact)":
            # Two rows: Day on first, time (HH:MM AM/PM) on second — compact and readable
            text = f"Day {day_idx}<br>{cur.strftime('%I:%M %p')}"
        else:  # "Both" (original verbose format)
            text = f"Day {day_idx}<br>{cur.strftime('%d/%m/%Y %I:%M:%S %p')}"
        vals.append(cur)
        texts.append(text)
        cur += delta
    return vals, texts

def _scaled_margins(base_top=120, base_bottom=150, base_left=40, base_right=20, height=650):
    h = max(1, int(height))
    scale = h / 650.0
    top = int(np.clip(base_top * scale, 40, 2000))
    bottom = int(np.clip(base_bottom * scale, 80, 2000))
    left, right = base_left, base_right
    return dict(l=left, r=right, t=top, b=bottom)

# -------------------------
# Plotting
# -------------------------
def plot_graph(
    df,
    threshold_vals,
    tick_unit,
    tick_interval_value,
    title,
    show_line,
    selected_hour,
    selected_loggers,
    legend_font_size,
    legend_shorten,
    legend_max_len,
    x_label_style,
    fig_width_px,
    fig_height_px,
    axis_font_size,
    title_font_size,
    tick_font_size,
    hour_line_width,
    hour_box_font_size,
    hour_box_border_pad,
    base_trace_line_width,
    autoscale_trace_width,
    legend_spacing,
):
    fig = go.Figure()

    if len(df.columns) > 3:
        sensor_cols = [c for c in df.columns[3:] if c != "Day"]
    else:
        sensor_cols = [c for c in df.columns if c not in ["Date/Time", "Day"] and pd.api.types.is_numeric_dtype(df[c])]

    if selected_loggers:
        sensor_cols = [c for c in sensor_cols if c in selected_loggers]

    height = int(fig_height_px) if fig_height_px else 650
    trace_w = float(base_trace_line_width)
    if autoscale_trace_width:
        trace_w = max(1.0, base_trace_line_width * (height / 650.0))

    for col in sensor_cols:
        yvals = pd.to_numeric(df[col], errors="coerce")
        name = shorten_label(str(col), max_len=legend_max_len, smart=True) if legend_shorten else str(col)
        fig.add_trace(go.Scatter(
            x=df["Date/Time"], y=yvals,
            mode="lines", name=name, connectgaps=True,
            line=dict(width=trace_w),
        ))

    if threshold_vals:
        for t in threshold_vals:
            try:
                t_val = float(t)
                fig.add_hline(y=t_val, line_color="red",
                              line_width=max(2, trace_w*0.7),
                              line_dash="solid", layer="above")
            except Exception:
                continue

    t0 = df["Date/Time"].min()
    t1 = df["Date/Time"].max()
    tickvals, ticktext = make_tickvals_texts(t0, t1, tick_unit, int(tick_interval_value), x_label_style)

    axis_color = "#111111"
    grid_color = "rgba(0,0,0,0.12)"

    fig.update_xaxes(
        tickmode="array", tickvals=tickvals, ticktext=ticktext,
        tickangle=0, showgrid=True, gridcolor=grid_color,
        title_text="", tickfont=dict(size=tick_font_size, color=axis_color),
        showline=True, linecolor=axis_color, linewidth=1, mirror=True,
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True, gridcolor=grid_color,
        title_text="Value",
        title_font=dict(size=axis_font_size, color=axis_color),
        tickfont=dict(size=tick_font_size, color=axis_color),
        showline=True, linecolor=axis_color, linewidth=1, mirror=True,
        zeroline=False,
    )

    if show_line and selected_hour is not None:
        x_at = t0 + pd.to_timedelta(int(selected_hour), unit="h")
        fig.add_vline(x=x_at, line=dict(width=hour_line_width), line_color="red")
        fig.add_shape(
            type="line", x0=x_at, x1=x_at, xref="x",
            y0=1.0, y1=1.03, yref="paper",
            line=dict(color="red", width=hour_line_width),
            layer="above",
        )
        label_text = f"{int(selected_hour)} Hours"
        fig.add_annotation(
            x=x_at, y=1.03, xref="x", yref="paper",
            text=label_text, showarrow=False,
            font=dict(size=hour_box_font_size, color="#b00020"),
            bgcolor="rgba(255,0,0,0.10)", bordercolor="red",
            borderwidth=1, borderpad=hour_box_border_pad,
            align="center", xanchor="center", yanchor="bottom", yshift=0,
        )

    margins = _scaled_margins(height=height)
    fig.update_layout(
        title=title or "Excel Sensor Visualizer & Trend Analyzer",
        title_font=dict(size=title_font_size, color="#111111"),
        font=dict(family="Arial, sans-serif", size=axis_font_size, color="#111111"),
        legend=dict(
            orientation="h",
            yanchor="top", y=-legend_spacing,
            xanchor="center", x=0.5,
            font=dict(size=legend_font_size, color="#111111"),
            itemwidth=80,
        ),
        margin=margins,
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", font_size=max(10, tick_font_size-1), font_color="#111111"),
        width=int(fig_width_px) if fig_width_px else None,
        height=height,
        paper_bgcolor="white", plot_bgcolor="white",
    )
    return fig

# -------------------------
# UI
# -------------------------
def main():
    st.title("Excel Sensor Visualizer & Trend Analyzer")

    if "fig_width_px" not in st.session_state:
        st.session_state.fig_width_px = 1200
    if "fig_height_px" not in st.session_state:
        st.session_state.fig_height_px = 650

    with st.sidebar:
        st.header("1) Upload Excel")
        uploaded_file = st.file_uploader("Choose an Excel file", type=["xlsx", "xls"])
        st.header("2) View Mode")
        _ = st.radio("Pick a view", ["Graph"], horizontal=True)

    if not uploaded_file:
        st.info("Upload an Excel file to begin.")
        return

    xls = load_excel(uploaded_file)
    sheet = st.selectbox("Sheet", xls.sheet_names)
    df = load_sheet(uploaded_file, sheet)
    if df.empty or "Date/Time" not in df.columns:
        st.error("Couldn't find a valid 'Date/Time' column after parsing. Please check your sheet.")
        return

    if len(df.columns) > 3:
        all_sensor_cols = [c for c in df.columns[3:] if c != "Day"]
    else:
        all_sensor_cols = [c for c in df.columns if c not in ["Date/Time", "Day"] and pd.api.types.is_numeric_dtype(df[c])]

    with st.expander("Thresholds (solid red lines)", expanded=False):
        c1, c2 = st.columns(2)
        show_t1 = c1.checkbox("Show Threshold 1", value=False)
        t1 = c1.number_input("Threshold 1 value", value=0.0, step=0.1, format="%.3f")
        show_t2 = c2.checkbox("Show Threshold 2", value=False)
        t2 = c2.number_input("Threshold 2 value", value=0.0, step=0.1, format="%.3f")
        threshold_vals = []
        if show_t1: threshold_vals.append(t1)
        if show_t2: threshold_vals.append(t2)

    with st.expander("X-axis Interval & Labels", expanded=True):
        c1, c2 = st.columns([1,1])
        tick_unit = c1.selectbox("Tick unit", ["Hours", "Minutes"], index=0)
        tick_interval_value = c1.number_input("Tick every", min_value=1, value=6 if tick_unit=="Hours" else 30, step=1)
        # Default to the new compact two-row style requested: Day on first row, time on second row
        x_label_style = c2.selectbox("X-axis label style", ["Both (compact)", "Both", "Days only", "Timestamp only"], index=0)

    with st.expander("Hour Marker (Red Vertical Line)", expanded=True):
        show_line = st.checkbox("Enable red vertical line for hour marker", value=False)
        selected_hour = None
        c1, c2, c3 = st.columns(3)
        hour_line_width = c1.slider("Hour line width", min_value=1, max_value=8, value=3, step=1)
        hour_box_font_size = c2.slider("Hour box font", min_value=10, max_value=48, value=24, step=1)
        hour_box_border_pad = c3.slider("Hour box padding", min_value=0, max_value=16, value=2, step=1)
        if show_line:
            min_time = df["Date/Time"].min()
            max_time = df["Date/Time"].max()
            total_hours = int((max_time - min_time).total_seconds() // 3600)
            selected_hour = st.slider("Hour since start", 0, max(0, total_hours), value=0)

    with st.expander("Series & Legend", expanded=True):
        c1, c2 = st.columns([1,1])
        selected_loggers = c1.multiselect("Select loggers to include", options=all_sensor_cols, default=all_sensor_cols)
        legend_font_size = c2.slider("Legend font size", min_value=8, max_value=36, value=14, step=1)
        c3, c4 = st.columns([1,1])
        legend_shorten = c3.checkbox("Shorten legend labels", value=False)
        legend_max_len = c4.slider("Max legend length", min_value=8, max_value=30, value=18, step=1)
        legend_spacing = st.slider("Legend spacing (outside gap)", min_value=0.1, max_value=1.0, value=0.25, step=0.05)

    with st.expander("Fonts (Axis & Ticks)", expanded=True):
        c1, c2 = st.columns([1,1])
        axis_font_size = c1.slider("Axis title font size", min_value=10, max_value=36, value=16, step=1)
        tick_font_size = c2.slider("Tick label font size", min_value=8, max_value=36, value=14, step=1)
        title_font_size = st.slider("Chart title font size", min_value=12, max_value=40, value=18, step=1)

    with st.expander("Layout", expanded=True):
        c1, c2 = st.columns([1,1])
        st.session_state.fig_width_px = c1.number_input("Figure width (px)", min_value=600, max_value=2400,
                                                       value=st.session_state.fig_width_px, step=50)
        st.session_state.fig_height_px = c2.number_input("Figure height (px)", min_value=400, max_value=1800,
                                                        value=st.session_state.fig_height_px, step=25)
        c3, c4 = st.columns([1,1])
        base_trace_line_width = c3.slider("Trace line width (base)", min_value=1.0, max_value=10.0, value=3.0, step=0.5)
        autoscale_trace_width = c4.checkbox("Auto-scale trace width with height", value=True)

    fig = plot_graph(
        df=df,
        threshold_vals=threshold_vals,
        tick_unit=tick_unit,
        tick_interval_value=int(tick_interval_value),
        title=uploaded_file.name,
        show_line=show_line,
        selected_hour=selected_hour,
        selected_loggers=selected_loggers,
        legend_font_size=legend_font_size,
        legend_shorten=legend_shorten,
        legend_max_len=legend_max_len,
        x_label_style=x_label_style,
        fig_width_px=st.session_state.fig_width_px,
        fig_height_px=st.session_state.fig_height_px,
        axis_font_size=axis_font_size,
        title_font_size=title_font_size,
        tick_font_size=tick_font_size,
        hour_line_width=hour_line_width,
        hour_box_font_size=hour_box_font_size,
        hour_box_border_pad=hour_box_border_pad,
        base_trace_line_width=base_trace_line_width,
        autoscale_trace_width=autoscale_trace_width,
        legend_spacing=legend_spacing,
    )
    st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()
