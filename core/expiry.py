"""Medicine expiry intelligence using FEFO (First-Expired-First-Out) simulation."""

from datetime import date
from typing import Optional

import pandas as pd

import config


def _classify_expiry_window(days_to_expiry: int) -> str:
    """Classify batch into expiry urgency buckets."""
    if days_to_expiry <= 0:
        return "Expired"
    if days_to_expiry <= config.EXPIRY_CRITICAL_DAYS:
        return "0-30 days"
    if days_to_expiry <= config.EXPIRY_WARNING_DAYS:
        return "31-60 days"
    if days_to_expiry <= config.EXPIRY_WATCH_DAYS:
        return "61-90 days"
    return "90+ days"


def _recommend_action(days_to_expiry: int, projected_unused: int) -> str:
    """Recommend operational action for a batch based on expiry window and wastage risk."""
    if days_to_expiry <= 0:
        return "Quarantine & Dispose"
    if projected_unused > 0:
        if days_to_expiry <= config.EXPIRY_CRITICAL_DAYS:
            return "Redistribute to High-Demand Facility"
        if days_to_expiry <= config.EXPIRY_WARNING_DAYS:
            return "Prioritize Usage / Redistribute"
        return "Return to Supplier / Donate"
    if days_to_expiry <= config.EXPIRY_CRITICAL_DAYS:
        return "Prioritize Usage (FEFO)"
    return "Monitor"


def analyze_expiry_fefo(
    batches_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    ref_date: Optional[date] = None,
) -> pd.DataFrame:
    """Simulate FEFO consumption across batches and compute wastage risk."""
    base_date = ref_date or date.today()
    demand_map = (
        forecast_df.set_index(["facility_id", "medicine_id"])["forecast_daily_demand"]
        .to_dict()
    )
    med_lookup = medicines_df.set_index("medicine_id").to_dict("index")
    fac_lookup = facilities_df.set_index("facility_id").to_dict("index")

    batches = batches_df.copy()
    batches["expiry_dt"] = pd.to_datetime(batches["expiry_date"]).dt.date
    batches = batches.sort_values(["facility_id", "medicine_id", "expiry_dt"])

    rows = []
    for (fac_id, med_id), grp in batches.groupby(["facility_id", "medicine_id"]):
        daily_demand = float(demand_map.get((fac_id, med_id), 0.0))
        med_info = med_lookup.get(med_id, {})
        fac_info = fac_lookup.get(fac_id, {})
        unit_cost = float(med_info.get("unit_cost", 1.0))

        cum_days_consumed = 0.0
        for row in grp.itertuples(index=False):
            qty = int(row.quantity)
            days_to_exp = (row.expiry_dt - base_date).days

            if days_to_exp <= 0:
                consumed = 0.0
                unused = qty
            elif daily_demand <= 1e-6:
                consumed = 0.0
                unused = qty
            else:
                # FEFO: this batch starts being consumed only after earlier batches are depleted
                avail_days = max(0.0, float(days_to_exp) - cum_days_consumed)
                consumed = min(float(qty), avail_days * daily_demand)
                unused = max(0, int(round(qty - consumed)))
                cum_days_consumed += consumed / daily_demand

            at_risk = unused > 0
            wastage_val = round(unused * unit_cost, 2)
            rows.append(
                {
                    "batch_id": row.batch_id,
                    "facility_id": fac_id,
                    "facility_name": fac_info.get("name", fac_id),
                    "medicine_id": med_id,
                    "medicine_name": med_info.get("name", med_id),
                    "demo_alias": med_info.get("demo_alias", ""),
                    "quantity": qty,
                    "expiry_date": row.expiry_dt.isoformat(),
                    "days_to_expiry": days_to_exp,
                    "expiry_window": _classify_expiry_window(days_to_exp),
                    "daily_demand": round(daily_demand, 2),
                    "projected_consumed": int(round(consumed)),
                    "projected_unused": unused,
                    "at_risk_of_wastage": at_risk,
                    "wastage_risk_value": wastage_val,
                    "recommended_action": _recommend_action(days_to_exp, unused),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.sort_values(["wastage_risk_value", "days_to_expiry"], ascending=[False, True]).reset_index(drop=True)
