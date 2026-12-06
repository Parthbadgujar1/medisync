"""Unit tests for smart redistribution and procurement constraints."""

from datetime import date

from core.data_generator import generate_all_data
from core.expiry import analyze_expiry_fefo
from core.forecasting import run_stockout_forecast
from core.procurement import generate_procurement_plan
from core.redistribution import generate_redistribution_proposals


def test_demo_redistribution_and_constraints(tmp_path) -> None:
    """Verify B -> A transfer for MED-01 is proposed and all hard constraints pass."""
    ref = date(2026, 12, 6)
    data = generate_all_data(output_dir=tmp_path, ref_date=ref)
    forecast_df = run_stockout_forecast(
        consumption_df=data["consumption"],
        batches_df=data["inventory_batches"],
        medicines_df=data["medicines"],
        facilities_df=data["facilities"],
        ref_date=ref,
    )
    expiry_df = analyze_expiry_fefo(
        batches_df=data["inventory_batches"],
        forecast_df=forecast_df,
        medicines_df=data["medicines"],
        facilities_df=data["facilities"],
        ref_date=ref,
    )
    proposals_df, checks = generate_redistribution_proposals(
        forecast_df=forecast_df,
        expiry_df=expiry_df,
        facilities_df=data["facilities"],
        distances_df=data["distances"],
    )

    assert not proposals_df.empty
    b_to_a = proposals_df[
        (proposals_df["from_facility"] == "FAC-B")
        & (proposals_df["to_facility"] == "FAC-A")
        & (proposals_df["medicine_id"] == "MED-01")
    ]
    assert not b_to_a.empty
    assert int(b_to_a.iloc[0]["quantity"]) > 0
    assert all(c["passed"] for c in checks)

    proc_df = generate_procurement_plan(forecast_df, proposals_df, ref_date=ref)
    assert "inbound_transfers" in proc_df.columns
