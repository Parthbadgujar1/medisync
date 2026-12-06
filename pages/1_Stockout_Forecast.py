"""Page 1: Predictive Stockout Intelligence."""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.forecasting import forecast_detail_series
from core.ui_state import get_pipeline, inject_theme_css, render_sidebar_controls

st.set_page_config(page_title="Stockout Forecast | MediSync AI", page_icon="📉", layout="wide")
inject_theme_css()
render_sidebar_controls()

st.title("Predictive Stockout Intelligence")
st.caption("30-day Ridge demand forecasting with 95% confidence intervals, stock depletion curves, and lead-time alerts.")

pipeline = get_pipeline()
forecast_df = pipeline["forecast"]
consumption_df = pipeline["consumption"]
batches_df = pipeline["inventory_batches"]

# Heatmap: Facility x Medicine days_until_stockout
st.subheader("Network Days-Until-Stockout Heatmap")
pivot_days = forecast_df.pivot(
    index="facility_id", columns="medicine_name", values="days_until_stockout"
).clip(upper=45)

fig_heat = px.imshow(
    pivot_days,
    text_auto=".1f",
    aspect="auto",
    color_continuous_scale=["#DC2626", "#F59E0B", "#16A34A"],
    labels={"color": "Days Cover (capped 45d)", "x": "Medicine", "y": "Facility"},
)
fig_heat.update_layout(title="Days Until Stockout by Facility and Medicine", height=340, margin=dict(l=20, r=20, t=40, b=20))
st.plotly_chart(fig_heat, width="stretch")

st.divider()

# Interactive Forecast Line Chart with CI & Depletion Curve
st.subheader("Facility-Medicine Demand Forecast & Stock Depletion")
col_f, col_m = st.columns(2)
with col_f:
    fac_options = forecast_df["facility_id"].unique().tolist()
    sel_fac = st.selectbox("Select Facility", fac_options, index=0)
with col_m:
    med_options = forecast_df["medicine_id"].unique().tolist()
    med_labels = (
        forecast_df[["medicine_id", "medicine_name", "demo_alias"]]
        .drop_duplicates()
        .set_index("medicine_id")
        .to_dict("index")
    )
    sel_med = st.selectbox(
        "Select Medicine",
        med_options,
        format_func=lambda m: f"{m} — {med_labels[m]['medicine_name']}"
        + (f" ({med_labels[m]['demo_alias']})" if med_labels[m]["demo_alias"] else ""),
    )

detail_df = forecast_detail_series(consumption_df, batches_df, sel_fac, sel_med)
hist_part = detail_df[detail_df["kind"] == "Historical"]
fore_part = detail_df[detail_df["kind"] == "Forecast"]

fig_line = go.Figure()
fig_line.add_trace(
    go.Scatter(
        x=hist_part["date"],
        y=hist_part["demand"],
        mode="lines",
        name="Historical Demand",
        line=dict(color="#64748B", width=2),
    )
)
fig_line.add_trace(
    go.Scatter(
        x=fore_part["date"],
        y=fore_part["ci_upper"],
        mode="lines",
        line=dict(width=0),
        showlegend=False,
    )
)
fig_line.add_trace(
    go.Scatter(
        x=fore_part["date"],
        y=fore_part["ci_lower"],
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(2, 132, 199, 0.18)",
        name="95% Confidence Band",
    )
)
fig_line.add_trace(
    go.Scatter(
        x=fore_part["date"],
        y=fore_part["demand"],
        mode="lines+markers",
        name="Forecast Daily Demand",
        line=dict(color="#0284C7", width=2.5),
    )
)
fig_line.add_trace(
    go.Scatter(
        x=fore_part["date"],
        y=fore_part["projected_stock"],
        mode="lines",
        name="Projected Stock Level",
        yaxis="y2",
        line=dict(color="#0F766E", width=2.5, dash="dot"),
    )
)
fig_line.update_layout(
    title=f"30-Day Demand Forecast & Stock Depletion ({sel_fac} / {sel_med})",
    height=380,
    yaxis=dict(title="Daily Demand (units)"),
    yaxis2=dict(title="Projected Stock (units)", overlaying="y", side="right"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    margin=dict(l=20, r=20, t=50, b=20),
)
st.plotly_chart(fig_line, width="stretch")

st.subheader("Sortable Risk Table")
risk_filter = st.multiselect(
    "Filter by Risk Level",
    ["Critical", "High", "Medium", "Low"],
    default=["Critical", "High", "Medium", "Low"],
)
filtered = forecast_df[forecast_df["risk_level"].isin(risk_filter)]
st.dataframe(
    filtered[
        [
            "facility_id",
            "medicine_id",
            "medicine_name",
            "demo_alias",
            "current_stock",
            "forecast_daily_demand",
            "days_until_stockout",
            "predicted_stockout_date",
            "lead_time_days",
            "lead_time_alert",
            "risk_level",
            "risk_score",
        ]
    ],
    width="stretch",
    hide_index=True,
)
