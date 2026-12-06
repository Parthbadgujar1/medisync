"""Unit tests for predictive stockout forecasting."""

from datetime import date

import pandas as pd

from core.data_generator import generate_all_data
from core.forecasting import run_stockout_forecast


def test_demo_facility_a_medicine_x_stockout(tmp_path) -> None:
    """Verify Facility A runs out of Medicine X (MED-01) in ~4 days with lead-time alert."""
    data = generate_all_data(output_dir=tmp_path, ref_date=date(2026, 12, 6))
    forecast_df = run_stockout_forecast(
        consumption_df=data["consumption"],
        batches_df=data["inventory_batches"],
        medicines_df=data["medicines"],
        facilities_df=data["facilities"],
        ref_date=date(2026, 12, 6),
    )
    ax = forecast_df[
        (forecast_df["facility_id"] == "FAC-A") & (forecast_df["medicine_id"] == "MED-01")
    ].iloc[0]

    assert 2.5 <= ax["days_until_stockout"] <= 6.0
    assert ax["risk_level"] == "Critical"
    assert bool(ax["lead_time_alert"]) is True


def test_zero_consumption_edge_case() -> None:
    """Verify forecasting handles zero historical consumption gracefully."""
    facilities = pd.DataFrame(
        [{"facility_id": "FAC-1", "name": "Test", "facility_type": "Clinic", "latitude": 0.0, "longitude": 0.0, "storage_capacity": 100}]
    )
    medicines = pd.DataFrame(
        [{"medicine_id": "MED-1", "name": "TestMed", "demo_alias": "", "unit_cost": 1.0, "shelf_life_days": 365, "lead_time_days": 5, "criticality": "normal"}]
    )
    batches = pd.DataFrame(
        [{"batch_id": "B1", "facility_id": "FAC-1", "medicine_id": "MED-1", "quantity": 10, "expiry_date": "2027-06-01"}]
    )
    consumption = pd.DataFrame(
        [{"date": f"2026-11-{d:02d}", "facility_id": "FAC-1", "medicine_id": "MED-1", "quantity_consumed": 0} for d in range(1, 20)]
    )
    res = run_stockout_forecast(consumption, batches, medicines, facilities, ref_date=date(2026, 12, 6))
    assert res.iloc[0]["days_until_stockout"] == 999.0
    assert res.iloc[0]["risk_level"] == "Low"
