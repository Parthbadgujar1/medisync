"""Unit tests for security sanitization, procurement what-if, and AI explanations."""

from datetime import date

import pandas as pd

from core.data_generator import generate_all_data
from core.expiry import analyze_expiry_fefo
from core.explain import answer_supply_question, compare_scenarios, explain_facility_medicine_risk
from core.forecasting import run_stockout_forecast
from core.procurement import generate_procurement_plan
from core.redistribution import generate_redistribution_proposals
from core.security import escape_html, sanitize_csv_cell, sanitize_dataframe_for_csv, sanitize_text


def test_security_sanitization() -> None:
    """Verify HTML escaping, control-char stripping, and CSV injection neutralization."""
    assert escape_html("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"
    assert sanitize_text("  Dr.\x00 Sharma  ", max_length=10) == "Dr. Sharma"
    assert sanitize_csv_cell("=CMD|'/C calc'!A0") == "'=CMD|'/C calc'!A0"
    assert sanitize_csv_cell("+1234") == "'+1234"
    df = pd.DataFrame([{"note": "@SUM(A1:A2)", "qty": 5}])
    safe = sanitize_dataframe_for_csv(df)
    assert safe.iloc[0]["note"] == "'@SUM(A1:A2)"
    assert safe.iloc[0]["qty"] == 5


def test_procurement_what_if_and_explain(tmp_path) -> None:
    """Verify procurement what-if sensitivity and offline Q&A / scenario comparison."""
    ref = date(2026, 12, 6)
    data = generate_all_data(output_dir=tmp_path, ref_date=ref)
    forecast_df = run_stockout_forecast(
        data["consumption"], data["inventory_batches"], data["medicines"], data["facilities"], ref_date=ref
    )
    expiry_df = analyze_expiry_fefo(
        data["inventory_batches"], forecast_df, data["medicines"], data["facilities"], ref_date=ref
    )
    proposals_df, _ = generate_redistribution_proposals(
        forecast_df, expiry_df, data["facilities"], data["distances"]
    )

    base_proc = generate_procurement_plan(forecast_df, proposals_df, ref_date=ref)
    surge_proc = generate_procurement_plan(
        forecast_df, proposals_df, lead_time_multiplier=1.5, demand_growth_pct=30.0, ref_date=ref
    )
    assert float(surge_proc["estimated_cost"].sum()) >= float(base_proc["estimated_cost"].sum())

    ax = forecast_df[(forecast_df["facility_id"] == "FAC-A") & (forecast_df["medicine_id"] == "MED-01")].iloc[0]
    exp = explain_facility_medicine_risk(ax, proposals_df, expiry_df)
    assert "summary" in exp and len(exp["top_factors"]) > 0

    comp = compare_scenarios(forecast_df, expiry_df, proposals_df)
    assert len(comp) == 5

    ans = answer_supply_question("Which facilities will run out of X?", forecast_df, expiry_df, proposals_df)
    assert "FAC-A" in ans
