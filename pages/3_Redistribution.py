"""Page 3: Smart Resource Redistribution."""

import plotly.graph_objects as go
import streamlit as st

from core.ui_state import get_pipeline, inject_theme_css, render_sidebar_controls

st.set_page_config(page_title="Redistribution | MediSync AI", page_icon="🚚", layout="wide")
inject_theme_css()
render_sidebar_controls()

st.title("Smart Resource Redistribution")
st.caption("Greedy scored matching of expiring/surplus batches to deficit facilities with hard constraint validation.")

pipeline = get_pipeline()
facilities_df = pipeline["facilities"]
proposals_df = pipeline["proposals"]
checks = pipeline["checks"]

col_map, col_chk = st.columns([2, 1])

with col_map:
    st.subheader("Facility Network & Proposed Transfer Routes")
    fac_coords = facilities_df.set_index("facility_id")[["latitude", "longitude", "name"]].to_dict("index")
    fig_map = go.Figure()

    # Draw transfer arrows/lines
    if not proposals_df.empty:
        for row in proposals_df.itertuples(index=False):
            src = fac_coords.get(row.from_facility)
            dst = fac_coords.get(row.to_facility)
            if not src or not dst:
                continue
            color = "#0284C7" if row.status == "Proposed" else "#94A3B8"
            fig_map.add_trace(
                go.Scatter(
                    x=[src["longitude"], dst["longitude"]],
                    y=[src["latitude"], dst["latitude"]],
                    mode="lines",
                    line=dict(width=2.5, color=color),
                    hoverinfo="text",
                    text=f"{row.proposal_id}: {row.from_facility} -> {row.to_facility} ({row.quantity} {row.medicine_name})",
                    showlegend=False,
                )
            )
            # Arrowhead marker at midpoint
            fig_map.add_trace(
                go.Scatter(
                    x=[(src["longitude"] + dst["longitude"]) / 2],
                    y=[(src["latitude"] + dst["latitude"]) / 2],
                    mode="text",
                    text=[f"➜ {row.quantity}"],
                    textfont=dict(size=10, color="#0F172A"),
                    showlegend=False,
                )
            )

    fig_map.add_trace(
        go.Scatter(
            x=facilities_df["longitude"],
            y=facilities_df["latitude"],
            mode="markers+text",
            text=facilities_df["facility_id"],
            textposition="top center",
            hovertext=facilities_df["name"] + " (Cap: " + facilities_df["storage_capacity"].astype(str) + ")",
            marker=dict(size=16, color="#0F766E", line=dict(width=2, color="#FFFFFF")),
            name="Facilities",
        )
    )
    fig_map.update_layout(
        title="Facility Network & Proposed Transfer Routes",
        height=420,
        xaxis_title="Longitude",
        yaxis_title="Latitude",
        plot_bgcolor="#F1F5F9",
        margin=dict(l=20, r=20, t=40, b=20),
    )
    st.plotly_chart(fig_map, width="stretch")

with col_chk:
    st.subheader("Constraint Validation Checklist")
    for chk in checks:
        icon = "✅" if chk["passed"] else "❌"
        with st.container(border=True):
            st.markdown(f"{icon} **{chk['check']}**")
            st.caption(chk["detail"])

st.subheader("Proposed Inter-Facility Transfers")
if proposals_df.empty:
    st.info("No redistribution transfers currently proposed.")
else:
    st.dataframe(
        proposals_df[
            [
                "proposal_id",
                "from_facility",
                "to_facility",
                "medicine_name",
                "batch_id",
                "quantity",
                "distance_km",
                "eta_hours",
                "shortage_days_avoided",
                "wastage_avoided_units",
                "wastage_avoided_value",
                "transfer_cost",
                "priority_score",
                "status",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
