"""Page 6: Human-in-the-Loop Transfer Approvals & Audit Log."""

import streamlit as st

from core.security import sanitize_dataframe_for_csv
from core.ui_state import (
    approve_transfer,
    get_pipeline,
    inject_theme_css,
    load_audit_log,
    reject_transfer,
    render_sidebar_controls,
)

st.set_page_config(page_title="Transfer Approvals | MediSync AI", page_icon="✅", layout="wide")
inject_theme_css()
render_sidebar_controls()

st.title("Transfer Approvals & Audit Log")
st.caption("Human-in-the-loop authorization. Approving a transfer updates simulated inventory and recomputes network risk.")

pipeline = get_pipeline()
proposals_df = pipeline["proposals"]

col_auth, col_dl = st.columns([2, 1])
with col_auth:
    officer_name = st.text_input("Authorised Personnel Name", value="Dr. A. Sharma (Supply Officer)", max_chars=80, help="Name of the officer authorizing or rejecting transfers.")
with col_dl:
    if not proposals_df.empty:
        csv_bytes = sanitize_dataframe_for_csv(proposals_df).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Proposals CSV",
            data=csv_bytes,
            file_name="medisync_transfer_proposals.csv",
            mime="text/csv",
            width="stretch",
        )

st.divider()

st.subheader("Pending Transfer Proposals")
pending = (
    proposals_df[proposals_df["status"] == "Proposed"]
    if not proposals_df.empty
    else proposals_df
)

if pending.empty:
    st.success("No pending transfer proposals. All recommended transfers have been processed.")
else:
    for row in pending.itertuples(index=False):
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([2.5, 1.5, 1.5, 1.5])
            with c1:
                st.markdown(
                    f"**{row.proposal_id}** | **{row.from_facility} → {row.to_facility}**  \n"
                    f"{row.medicine_name} (`{row.batch_id}`) — **{row.quantity} units**"
                )
                st.caption(
                    f"Distance: {row.distance_km} km | ETA: {row.eta_hours}h | "
                    f"Avoids {row.shortage_days_avoided}d shortage & {row.wastage_avoided_units} wasted units"
                )
            with c2:
                st.metric("Priority Score", f"{row.priority_score}/100")
            with c3:
                note = st.text_input(
                    "Decision Note",
                    value="Verified stock & cold-chain capacity",
                    max_chars=200,
                    key=f"note_{row.proposal_id}",
                )
            with c4:
                prop_series = pending[pending["proposal_id"] == row.proposal_id].iloc[0]
                if st.button("Approve", key=f"app_{row.proposal_id}", type="primary", width="stretch"):
                    approve_transfer(prop_series, officer_name, note)
                    st.success(f"{row.proposal_id} approved & executed.")
                    st.rerun()
                if st.button("Reject", key=f"rej_{row.proposal_id}", width="stretch"):
                    reject_transfer(prop_series, officer_name, note)
                    st.warning(f"{row.proposal_id} rejected.")
                    st.rerun()

st.divider()
st.subheader("Approval Audit Log")
audit_df = load_audit_log()
if audit_df.empty:
    st.info("No approval or rejection actions logged yet.")
else:
    st.dataframe(audit_df.iloc[::-1], width="stretch", hide_index=True)
    st.download_button(
        "Download Audit Log CSV",
        data=sanitize_dataframe_for_csv(audit_df).to_csv(index=False).encode("utf-8"),
        file_name="medisync_audit_log.csv",
        mime="text/csv",
    )
