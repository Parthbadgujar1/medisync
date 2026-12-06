"""Shared Streamlit state, caching, theme, and approval persistence helpers."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

import config
from core.data_generator import generate_all_data, load_all_data
from core.expiry import analyze_expiry_fefo
from core.forecasting import run_stockout_forecast
from core.procurement import generate_procurement_plan
from core.redistribution import generate_redistribution_proposals
from core.security import sanitize_csv_cell, sanitize_text

AUDIT_LOG_PATH: Path = config.DATA_DIR / "audit_log.csv"


def inject_theme_css() -> None:
    """Apply accessible, high-contrast healthcare blue/teal styling across all pages."""
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: #F8FAFC;
            color: #0F172A;
        }}
        h1, h2, h3 {{
            color: #0F172A;
        }}
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0F766E 0%, #0E7490 100%);
        }}
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] p,
        [data-testid="stSidebar"] .stCaption {{
            color: #FFFFFF !important;
        }}
        [data-testid="stSidebar"] [data-baseweb="select"] * {{
            color: #0F172A !important;
        }}
        [data-testid="stSidebar"] button {{
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 2px solid #0F172A !important;
            font-weight: 600 !important;
        }}
        button:focus-visible,
        input:focus-visible,
        select:focus-visible,
        [tabindex]:focus-visible {{
            outline: 3px solid #0284C7 !important;
            outline-offset: 2px !important;
        }}
        [data-testid="stMetric"] {{
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 4px solid {config.PRIMARY_COLOR};
            border-radius: 8px;
            padding: 12px 16px;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
        }}
        [data-testid="stMetricLabel"] {{
            color: #334155 !important;
            font-weight: 600;
        }}
        .risk-badge {{
            display: inline-block;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #FFFFFF;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_controls() -> None:
    """Render shared sidebar scenario selector and Reset/Regenerate button."""
    with st.sidebar:
        st.markdown("## MediSync AI")
        st.caption("Simulated Medicine Supply Intelligence")
        scenario = st.selectbox(
            "Demo Scenario",
            ["Default Demo", "Outbreak Surge", "Supply Chain Delay"],
            index=["Default Demo", "Outbreak Surge", "Supply Chain Delay"].index(
                st.session_state.get("scenario", "Default Demo")
            ),
            help="Switch between seeded scenarios and regenerate simulated data.",
        )
        if scenario != st.session_state.get("scenario", "Default Demo"):
            st.session_state["scenario"] = scenario
            generate_all_data(seed=config.RANDOM_SEED, scenario=scenario)
            st.session_state["rejected_ids"] = set()
            st.cache_data.clear()
            st.rerun()

        if st.button("Reset / Regenerate Data", width="stretch"):
            generate_all_data(seed=config.RANDOM_SEED, scenario=scenario)
            if AUDIT_LOG_PATH.exists():
                AUDIT_LOG_PATH.unlink()
            st.session_state["rejected_ids"] = set()
            st.session_state["demo_step"] = 0
            st.cache_data.clear()
            st.rerun()


@st.cache_data(show_spinner="Running AI forecasting, FEFO & redistribution...")
def load_and_compute_pipeline(
    cache_bust: int = 0,
) -> dict[str, Any]:
    """Load CSV data and compute forecast, expiry, redistribution, and procurement."""
    data = load_all_data()
    forecast_df = run_stockout_forecast(
        consumption_df=data["consumption"],
        batches_df=data["inventory_batches"],
        medicines_df=data["medicines"],
        facilities_df=data["facilities"],
    )
    expiry_df = analyze_expiry_fefo(
        batches_df=data["inventory_batches"],
        forecast_df=forecast_df,
        medicines_df=data["medicines"],
        facilities_df=data["facilities"],
    )
    proposals_df, checks = generate_redistribution_proposals(
        forecast_df=forecast_df,
        expiry_df=expiry_df,
        facilities_df=data["facilities"],
        distances_df=data["distances"],
    )
    procurement_df = generate_procurement_plan(
        forecast_df=forecast_df,
        proposals_df=proposals_df,
    )
    return {
        **data,
        "forecast": forecast_df,
        "expiry": expiry_df,
        "proposals": proposals_df,
        "checks": checks,
        "procurement": procurement_df,
    }


def get_pipeline() -> dict[str, Any]:
    """Get current pipeline results, respecting rejected proposals in session state."""
    bust = st.session_state.get("pipeline_bust", 0)
    res = load_and_compute_pipeline(cache_bust=bust)
    rejected = st.session_state.get("rejected_ids", set())
    if rejected and not res["proposals"].empty:
        props = res["proposals"].copy()
        props.loc[props["proposal_id"].isin(rejected), "status"] = "Rejected"
        res = {**res, "proposals": props}
    return res


def load_audit_log() -> pd.DataFrame:
    """Load transfer approval audit log."""
    cols = [
        "timestamp",
        "proposal_id",
        "action",
        "from_facility",
        "to_facility",
        "medicine_id",
        "batch_id",
        "quantity",
        "authorized_by",
        "note",
    ]
    if not AUDIT_LOG_PATH.exists():
        return pd.DataFrame(columns=cols)
    return pd.read_csv(AUDIT_LOG_PATH)


def _append_audit_entry(entry: dict[str, Any]) -> None:
    """Append one row to the persistent CSV audit log."""
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    existing = load_audit_log()
    updated = pd.concat([existing, pd.DataFrame([entry])], ignore_index=True)
    updated.to_csv(AUDIT_LOG_PATH, index=False)


def approve_transfer(proposal: pd.Series, authorized_by: str, note: str) -> None:
    """Execute an approved transfer by updating inventory_batches.csv and logging the decision."""
    batches_path = config.DATA_DIR / "inventory_batches.csv"
    batches_df = pd.read_csv(batches_path)

    batch_id = str(proposal["batch_id"])
    qty = int(proposal["quantity"])
    to_fac = str(proposal["to_facility"])
    med_id = str(proposal["medicine_id"])

    mask = batches_df["batch_id"] == batch_id
    if mask.any():
        idx = batches_df[mask].index[0]
        cur_qty = int(batches_df.loc[idx, "quantity"])
        exp_date = str(batches_df.loc[idx, "expiry_date"])
        actual_qty = min(qty, cur_qty)
        if actual_qty > 0:
            batches_df.loc[idx, "quantity"] = cur_qty - actual_qty
            new_batch = {
                "batch_id": f"{batch_id}-T{to_fac.split('-')[-1]}",
                "facility_id": to_fac,
                "medicine_id": med_id,
                "quantity": actual_qty,
                "expiry_date": exp_date,
            }
            batches_df = batches_df[batches_df["quantity"] > 0].reset_index(drop=True)
            batches_df = pd.concat([batches_df, pd.DataFrame([new_batch])], ignore_index=True)
            batches_df.to_csv(batches_path, index=False)

    safe_officer = sanitize_csv_cell(sanitize_text(authorized_by, max_length=80, default="Authorised Officer"))
    safe_note = sanitize_csv_cell(sanitize_text(note, max_length=200, default="Approved via MediSync AI"))

    _append_audit_entry(
        {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "proposal_id": str(proposal["proposal_id"]),
            "action": "Approved",
            "from_facility": str(proposal["from_facility"]),
            "to_facility": to_fac,
            "medicine_id": med_id,
            "batch_id": batch_id,
            "quantity": qty,
            "authorized_by": safe_officer,
            "note": safe_note,
        }
    )
    st.session_state["pipeline_bust"] = st.session_state.get("pipeline_bust", 0) + 1
    st.cache_data.clear()


def reject_transfer(proposal: pd.Series, authorized_by: str, note: str) -> None:
    """Record a rejected transfer proposal in session state and audit log."""
    rejected = set(st.session_state.get("rejected_ids", set()))
    rejected.add(str(proposal["proposal_id"]))
    st.session_state["rejected_ids"] = rejected

    safe_officer = sanitize_csv_cell(sanitize_text(authorized_by, max_length=80, default="Authorised Officer"))
    safe_note = sanitize_csv_cell(sanitize_text(note, max_length=200, default="Rejected by reviewer"))

    _append_audit_entry(
        {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "proposal_id": str(proposal["proposal_id"]),
            "action": "Rejected",
            "from_facility": str(proposal["from_facility"]),
            "to_facility": str(proposal["to_facility"]),
            "medicine_id": str(proposal["medicine_id"]),
            "batch_id": str(proposal["batch_id"]),
            "quantity": int(proposal["quantity"]),
            "authorized_by": safe_officer,
            "note": safe_note,
        }
    )
