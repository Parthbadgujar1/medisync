"""Page 4: Intelligent Procurement Planning."""

import plotly.express as px
import streamlit as st

from core.procurement import generate_procurement_plan
from core.ui_state import get_pipeline, inject_theme_css, render_sidebar_controls

st.set_page_config(page_title="Procurement | MediSync AI", page_icon="🛒", layout="wide")
inject_theme_css()
render_sidebar_controls()

st.title("Intelligent Procurement Planning")
st.caption("Reorder points, EOQ/target-cover order quantities, and order-by dates net of proposed inter-facility transfers.")

pipeline = get_pipeline()
forecast_df = pipeline["forecast"]
proposals_df = pipeline["proposals"]

st.subheader("What-If Stress Testing")
col_s1, col_s2 = st.columns(2)
with col_s1:
    lead_mult = st.slider("Lead Time Multiplier", min_value=0.5, max_value=2.0, value=1.0, step=0.1)
with col_s2:
    demand_growth = st.slider("Demand Growth (%)", min_value=-20, max_value=50, value=0, step=5)

proc_df = generate_procurement_plan(
    forecast_df=forecast_df,
    proposals_df=proposals_df,
    lead_time_multiplier=lead_mult,
    demand_growth_pct=float(demand_growth),
)

total_orders = len(proc_df)
immediate_cnt = int((proc_df["urgency"] == "Immediate").sum()) if not proc_df.empty else 0
total_cost = float(proc_df["estimated_cost"].sum()) if not proc_df.empty else 0.0
inbound_saved = int(proc_df["inbound_transfers"].sum()) if not proc_df.empty else 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Purchase Orders Needed", total_orders)
c2.metric("Immediate Orders", immediate_cnt)
c3.metric("Estimated Purchase Cost", f"${total_cost:,.2f}")
c4.metric("Units Offset by Transfers", f"{inbound_saved:,}")

st.divider()

if proc_df.empty:
    st.success("No procurement orders needed under current parameters.")
else:
    col_ch, col_tbl = st.columns([1, 2])
    with col_ch:
        st.subheader("Cost by Urgency")
        urg_agg = proc_df.groupby("urgency", as_index=False)["estimated_cost"].sum()
        fig = px.bar(
            urg_agg,
            x="urgency",
            y="estimated_cost",
            color="urgency",
            color_discrete_map={"Immediate": "#DC2626", "Urgent": "#EA580C", "Planned": "#0284C7"},
            labels={"estimated_cost": "Estimated Cost ($)", "urgency": "Urgency"},
        )
        fig.update_layout(title="Estimated Purchase Cost by Urgency", height=320, showlegend=False)
        st.plotly_chart(fig, width="stretch")

    with col_tbl:
        st.subheader("Recommended Purchase Orders")
        st.dataframe(
            proc_df[
                [
                    "facility_id",
                    "medicine_name",
                    "criticality",
                    "current_stock",
                    "inbound_transfers",
                    "reorder_point",
                    "recommended_order_qty",
                    "estimated_cost",
                    "order_by_date",
                    "urgency",
                ]
            ],
            width="stretch",
            hide_index=True,
        )
