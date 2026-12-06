"""Page 2: Medicine Expiry Intelligence (FEFO)."""

import plotly.express as px
import streamlit as st

from core.ui_state import get_pipeline, inject_theme_css, render_sidebar_controls

st.set_page_config(page_title="Expiry Intelligence | MediSync AI", page_icon="⏳", layout="wide")
inject_theme_css()
render_sidebar_controls()

st.title("Medicine Expiry Intelligence (FEFO)")
st.caption("First-Expired-First-Out consumption simulation identifying batches at risk of wastage.")

pipeline = get_pipeline()
expiry_df = pipeline["expiry"]

at_risk_df = expiry_df[expiry_df["at_risk_of_wastage"]] if not expiry_df.empty else expiry_df
total_unused = int(at_risk_df["projected_unused"].sum()) if not at_risk_df.empty else 0
total_val = float(at_risk_df["wastage_risk_value"].sum()) if not at_risk_df.empty else 0.0
exp_30 = int(expiry_df[expiry_df["expiry_window"] == "0-30 days"]["quantity"].sum()) if not expiry_df.empty else 0
exp_60 = int(expiry_df[expiry_df["expiry_window"] == "31-60 days"]["quantity"].sum()) if not expiry_df.empty else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Units at Wastage Risk", f"{total_unused:,}")
c2.metric("Wastage Risk Value", f"${total_val:,.2f}")
c3.metric("Batches Expiring <=30d", f"{exp_30:,} units")
c4.metric("Batches Expiring 31-60d", f"{exp_60:,} units")

st.divider()

col_l, col_r = st.columns(2)
with col_l:
    st.subheader("Wastage Risk by Expiry Window")
    if not expiry_df.empty:
        win_agg = (
            expiry_df.groupby("expiry_window", as_index=False)[["projected_unused", "wastage_risk_value"]]
            .sum()
        )
        fig_bar = px.bar(
            win_agg,
            x="expiry_window",
            y="wastage_risk_value",
            text="projected_unused",
            color="expiry_window",
            labels={"wastage_risk_value": "Wastage Risk ($)", "expiry_window": "Expiry Window"},
        )
        fig_bar.update_layout(title="Wastage Risk Value by Expiry Window", height=340, showlegend=False)
        st.plotly_chart(fig_bar, width="stretch")

with col_r:
    st.subheader("Batch Expiry Timeline (Top At-Risk Batches)")
    if not at_risk_df.empty:
        top_risk = at_risk_df.head(15).copy()
        top_risk["label"] = top_risk["facility_id"] + " | " + top_risk["medicine_name"] + " (" + top_risk["batch_id"] + ")"
        fig_tl = px.bar(
            top_risk,
            y="label",
            x="days_to_expiry",
            color="wastage_risk_value",
            orientation="h",
            color_continuous_scale="OrRd",
            labels={"days_to_expiry": "Days Until Expiry", "label": "Batch"},
        )
        fig_tl.update_layout(title="Days Until Expiry for Top At-Risk Batches", height=340, yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_tl, width="stretch")

st.subheader("Batch-Level FEFO Expiry & Action Table")
only_risk = st.checkbox("Show only batches with wastage risk (>0 unused units)", value=True)
display_df = at_risk_df if only_risk else expiry_df
st.dataframe(
    display_df[
        [
            "batch_id",
            "facility_id",
            "medicine_id",
            "medicine_name",
            "quantity",
            "expiry_date",
            "days_to_expiry",
            "expiry_window",
            "daily_demand",
            "projected_unused",
            "wastage_risk_value",
            "recommended_action",
        ]
    ],
    width="stretch",
    hide_index=True,
)
