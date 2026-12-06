"""MediSync AI — Executive Supply Intelligence Dashboard."""

import streamlit as st

import config
from core.explain import explain_facility_medicine_risk
from core.security import escape_html
from core.ui_state import (
    approve_transfer,
    get_pipeline,
    inject_theme_css,
    render_sidebar_controls,
)

st.set_page_config(
    page_title="MediSync AI | Supply Intelligence",
    page_icon="🏥",
    layout="wide",
)

inject_theme_css()
render_sidebar_controls()

st.title("MediSync AI — Medicine Supply Intelligence")
st.caption("Predictive stockout detection, FEFO expiry prevention, and smart inter-facility redistribution (Simulated Data)")

with st.expander("How MediSync AI Works — Quick Guide", expanded=False):
    g1, g2, g3 = st.columns(3)
    with g1:
        st.markdown("**1. Predict Stockouts**")
        st.write("Forecasts 30-day demand per facility and flags critical shortages before supplier lead times expire.")
    with g2:
        st.markdown("**2. Catch Expiring Surplus**")
        st.write("Simulates FEFO (First-Expired-First-Out) batch usage to spot medicines that will expire unused.")
    with g3:
        st.markdown("**3. Redistribute & Approve**")
        st.write("Matches expiring surplus to deficit clinics with safety checks, ready for one-click officer approval.")

nav_cols = st.columns(6)
nav_cols[0].page_link("pages/1_Stockout_Forecast.py", label="Stockout Forecast", icon="📉")
nav_cols[1].page_link("pages/2_Expiry_Intelligence.py", label="Expiry (FEFO)", icon="⏳")
nav_cols[2].page_link("pages/3_Redistribution.py", label="Redistribution", icon="🚚")
nav_cols[3].page_link("pages/4_Procurement.py", label="Procurement", icon="🛒")
nav_cols[4].page_link("pages/5_AI_Insights.py", label="AI Insights", icon="🧠")
nav_cols[5].page_link("pages/6_Transfer_Approvals.py", label="Approvals", icon="✅")

pipeline = get_pipeline()
forecast_df = pipeline["forecast"]
expiry_df = pipeline["expiry"]
proposals_df = pipeline["proposals"]
checks = pipeline["checks"]

# KPI Row
crit_count = int((forecast_df["risk_level"] == "Critical").sum())
stockouts_7d = int((forecast_df["days_until_stockout"] <= 7).sum())
exp_units = int(expiry_df["projected_unused"].sum()) if not expiry_df.empty else 0
exp_val = float(expiry_df["wastage_risk_value"].sum()) if not expiry_df.empty else 0.0
active_props = proposals_df[proposals_df["status"] == "Proposed"] if not proposals_df.empty else proposals_df
trf_count = len(active_props)
est_savings = float(active_props["wastage_avoided_value"].sum()) if not active_props.empty else 0.0
shortages_prevented = float(active_props["shortage_days_avoided"].sum()) if not active_props.empty else 0.0

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Critical Risk Items", crit_count, help="Facility-medicine pairs with <= 5 days cover")
c2.metric("Stockouts (Next 7d)", stockouts_7d)
c3.metric("Units at Expiry Risk", f"{exp_units:,}", delta=f"${exp_val:,.2f} risk", delta_color="inverse")
c4.metric("Transfers Proposed", trf_count)
c5.metric("Est. Wastage Saved", f"${est_savings:,.2f}")
c6.metric("Shortage-Days Avoided", f"{shortages_prevented:.1f}d")

st.divider()

# Interactive Demo Walkthrough
st.subheader("Interactive Demo Walkthrough (Facility A / Medicine X Story)")
col_btn, col_info = st.columns([1, 3])
with col_btn:
    if st.button("Run Demo Walkthrough", type="primary", width="stretch", help="Step through the Facility A / Medicine X shortage and redistribution demo."):
        st.session_state["demo_active"] = True
with col_info:
    st.caption("Guides through the seeded scenario: Facility A runs out of Medicine X (Amoxicillin 500mg) in ~4 days while Facility B holds expiring surplus.")

if st.session_state.get("demo_active", False):
    ax_row = forecast_df[
        (forecast_df["facility_id"] == "FAC-A") & (forecast_df["medicine_id"] == "MED-01")
    ]
    bx_exp = expiry_df[
        (expiry_df["facility_id"] == "FAC-B")
        & (expiry_df["medicine_id"] == "MED-01")
        & (expiry_df["projected_unused"] > 0)
    ]
    ax_prop = (
        proposals_df[
            (proposals_df["from_facility"] == "FAC-B")
            & (proposals_df["to_facility"] == "FAC-A")
            & (proposals_df["medicine_id"] == "MED-01")
            & (proposals_df["status"] == "Proposed")
        ]
        if not proposals_df.empty
        else proposals_df
    )

    with st.container(border=True):
        s1, s2, s3, s4 = st.columns(4)
        with s1:
            st.markdown("**1. Stockout Alert**")
            if not ax_row.empty:
                r = ax_row.iloc[0]
                st.write(
                    f"FAC-A holds **{int(r['current_stock'])} units** of Medicine X "
                    f"(**{r['days_until_stockout']}d** cover). Lead time is **{int(r['lead_time_days'])}d**!"
                )
        with s2:
            st.markdown("**2. Expiring Surplus**")
            if not bx_exp.empty:
                b = bx_exp.iloc[0]
                st.write(
                    f"FAC-B batch `{b['batch_id']}` has **{int(b['projected_unused'])} unused units** "
                    f"expiring in **{int(b['days_to_expiry'])}d**."
                )
            else:
                st.write("FAC-B expiring surplus has been reallocated.")
        with s3:
            st.markdown("**3. AI Transfer Proposal**")
            if not ax_prop.empty:
                p = ax_prop.iloc[0]
                passed = sum(1 for c in checks if c["passed"])
                st.write(
                    f"`{p['proposal_id']}`: Move **{int(p['quantity'])} units** B → A "
                    f"({p['distance_km']} km, {passed}/{len(checks)} checks passed)."
                )
            else:
                st.write("Transfer already executed or not required.")
        with s4:
            st.markdown("**4. Approve & Resolve**")
            if not ax_prop.empty:
                p = ax_prop.iloc[0]
                if st.button("Approve Demo Transfer Now", type="primary", width="stretch"):
                    approve_transfer(p, "Dr. A. Sharma (Demo)", "Approved via Demo Walkthrough")
                    st.success("Transfer approved! Inventory updated and risk recomputed.")
                    st.rerun()
            else:
                if not ax_row.empty and ax_row.iloc[0]["days_until_stockout"] > 10:
                    st.success(f"Resolved! FAC-A now has {ax_row.iloc[0]['days_until_stockout']}d cover.")
                else:
                    st.info("Click 'Reset / Regenerate Data' in sidebar to replay.")

st.divider()

# Severity-Sorted Alert Feed
st.subheader("Live Supply Risk Alert Feed")
alerts = forecast_df[forecast_df["risk_level"].isin(["Critical", "High", "Medium"])].head(12)
if alerts.empty:
    st.success("All facilities and medicines are currently in Low risk status (>20 days cover).")
else:
    for row in alerts.itertuples(index=False):
        color = config.RISK_COLORS.get(row.risk_level, "#64748B")
        alias_txt = f" ({row.demo_alias})" if row.demo_alias else ""
        lt_tag = " | Lead time exceeds cover" if row.lead_time_alert else ""
        safe_risk = escape_html(row.risk_level)
        safe_fac = escape_html(row.facility_name)
        safe_med = escape_html(f"{row.medicine_name}{alias_txt}")
        safe_lt = escape_html(lt_tag)
        exp_info = explain_facility_medicine_risk(
            forecast_df.loc[
                (forecast_df["facility_id"] == row.facility_id)
                & (forecast_df["medicine_id"] == row.medicine_id)
            ].iloc[0],
            proposals_df,
            expiry_df,
        )
        with st.container(border=True):
            top_l, top_r = st.columns([4, 1])
            with top_l:
                st.markdown(
                    f"<span class='risk-badge' role='status' aria-label='Risk level {safe_risk}' style='background:{color};'>{safe_risk}</span> "
                    f"<strong>{safe_fac}</strong> — <strong>{safe_med}</strong>{safe_lt}",
                    unsafe_allow_html=True,
                )
                st.caption(exp_info["summary"])
                st.markdown(f"**Recommended:** {exp_info['recommended_action']}")
            with top_r:
                st.metric("Days Left", f"{row.days_until_stockout:.1f}d", f"Score {row.risk_score:.0f}/100")
