"""Unit tests for FEFO expiry intelligence."""

from datetime import date

import pandas as pd

from core.data_generator import generate_all_data
from core.expiry import analyze_expiry_fefo
from core.forecasting import run_stockout_forecast


def test_demo_facility_b_medicine_x_wastage_risk(tmp_path) -> None:
    """Verify Facility B's expiring Medicine X batch shows projected unused units."""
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
    bx = expiry_df[
        (expiry_df["facility_id"] == "FAC-B")
        & (expiry_df["medicine_id"] == "MED-01")
        & (expiry_df["days_to_expiry"] <= 30)
    ]
    assert not bx.empty
    assert int(bx.iloc[0]["projected_unused"]) > 0
    assert bool(bx.iloc[0]["at_risk_of_wastage"]) is True


def test_fefo_consumes_earliest_batch_first() -> None:
    """Verify FEFO depletes earliest-expiring batch before later batches."""
    ref = date(2026, 12, 6)
    facilities = pd.DataFrame([{"facility_id": "FAC-1", "name": "Test"}])
    medicines = pd.DataFrame([{"medicine_id": "MED-1", "name": "TestMed", "demo_alias": "", "unit_cost": 2.0}])
    forecast_df = pd.DataFrame([{"facility_id": "FAC-1", "medicine_id": "MED-1", "forecast_daily_demand": 2.0}])
    batches = pd.DataFrame(
        [
            {"batch_id": "B-EARLY", "facility_id": "FAC-1", "medicine_id": "MED-1", "quantity": 20, "expiry_date": "2026-12-26"},
            {"batch_id": "B-LATE", "facility_id": "FAC-1", "medicine_id": "MED-1", "quantity": 30, "expiry_date": "2027-03-01"},
        ]
    )
    res = analyze_expiry_fefo(batches, forecast_df, medicines, facilities, ref_date=ref)
    early = res[res["batch_id"] == "B-EARLY"].iloc[0]
    late = res[res["batch_id"] == "B-LATE"].iloc[0]

    assert early["projected_consumed"] == 20
    assert early["projected_unused"] == 0
    assert late["projected_unused"] == 0
