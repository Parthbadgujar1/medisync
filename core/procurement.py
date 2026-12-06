"""Intelligent procurement planning engine accounting for inbound transfers."""

from datetime import date, timedelta
import math
from typing import Optional

import pandas as pd

import config


def generate_procurement_plan(
    forecast_df: pd.DataFrame,
    proposals_df: pd.DataFrame,
    lead_time_multiplier: float = 1.0,
    demand_growth_pct: float = 0.0,
    target_cover_days: int = config.TARGET_COVER_DAYS,
    ref_date: Optional[date] = None,
) -> pd.DataFrame:
    """Compute reorder points, EOQ/cover order quantities, and order-by dates net of transfers."""
    base_date = ref_date or date.today()
    demand_factor = 1.0 + (demand_growth_pct / 100.0)

    inbound_map: dict[tuple[str, str], int] = {}
    if not proposals_df.empty:
        active = proposals_df[proposals_df["status"].isin(["Proposed", "Approved"])]
        inbound_map = active.groupby(["to_facility", "medicine_id"])["quantity"].sum().to_dict()

    rows = []
    for row in forecast_df.itertuples(index=False):
        adj_daily = max(0.05, float(row.forecast_daily_demand) * demand_factor)
        adj_std = float(row.demand_std) * demand_factor
        adj_lead = max(1, int(round(row.lead_time_days * lead_time_multiplier)))

        z_val = config.SERVICE_LEVEL_Z.get(str(row.criticality), 1.28)
        safety_stock = z_val * adj_std * math.sqrt(adj_lead)
        reorder_point = int(math.ceil(adj_daily * adj_lead + safety_stock))

        inbound_qty = int(inbound_map.get((row.facility_id, row.medicine_id), 0))
        effective_stock = int(row.current_stock) + inbound_qty

        if effective_stock > reorder_point:
            continue

        # Target-cover order quantity blended with EOQ lower bound
        target_stock = adj_daily * (target_cover_days + adj_lead) + safety_stock
        cover_qty = max(0, int(math.ceil(target_stock - effective_stock)))
        annual_demand = adj_daily * 365.0
        holding_cost = max(0.01, float(row.unit_cost) * config.HOLDING_COST_RATE)
        eoq = int(math.ceil(math.sqrt((2.0 * annual_demand * config.ORDER_FIXED_COST) / holding_cost)))
        order_qty = max(cover_qty, min(eoq, int(math.ceil(adj_daily * 60))))

        days_cover_eff = effective_stock / adj_daily
        days_until_order = max(0, int(math.floor(days_cover_eff - adj_lead)))
        order_by_date = (base_date + timedelta(days=days_until_order)).isoformat()

        if days_cover_eff <= adj_lead:
            urgency = "Immediate"
        elif days_until_order <= 5:
            urgency = "Urgent"
        else:
            urgency = "Planned"

        rows.append(
            {
                "facility_id": row.facility_id,
                "facility_name": row.facility_name,
                "medicine_id": row.medicine_id,
                "medicine_name": row.medicine_name,
                "criticality": row.criticality,
                "current_stock": int(row.current_stock),
                "inbound_transfers": inbound_qty,
                "effective_stock": effective_stock,
                "adjusted_daily_demand": round(adj_daily, 2),
                "adjusted_lead_time_days": adj_lead,
                "reorder_point": reorder_point,
                "recommended_order_qty": order_qty,
                "estimated_cost": round(order_qty * float(row.unit_cost), 2),
                "order_by_date": order_by_date,
                "urgency": urgency,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    urgency_rank = {"Immediate": 0, "Urgent": 1, "Planned": 2}
    df["_rank"] = df["urgency"].map(urgency_rank).fillna(3)
    return df.sort_values(["_rank", "estimated_cost"], ascending=[True, False]).drop(columns=["_rank"]).reset_index(drop=True)
