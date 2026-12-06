"""Smart resource redistribution engine with constraint validation."""

import math
from typing import Any

import numpy as np
import pandas as pd

import config


def generate_redistribution_proposals(
    forecast_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    distances_df: pd.DataFrame,
    transport_capacity: int = config.DEFAULT_TRANSPORT_CAPACITY_UNITS,
    max_distance_km: float = config.MAX_TRANSFER_DISTANCE_KM,
    safety_stock_days: int = config.DONOR_SAFETY_STOCK_DAYS,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Match surplus/expiring stock with deficit facilities using greedy scored optimization."""
    dist_lookup = (
        distances_df.set_index(["from_facility", "to_facility"])[["distance_km", "transport_hours"]]
        .to_dict("index")
    )
    fac_cap = facilities_df.set_index("facility_id")["storage_capacity"].to_dict()
    fac_total_stock = (
        forecast_df.groupby("facility_id")["current_stock"].sum().to_dict()
    )
    fac_avail_cap = {
        fid: max(0, int(cap) - int(fac_total_stock.get(fid, 0)))
        for fid, cap in fac_cap.items()
    }

    # Track remaining donor stock per (facility_id, medicine_id) and per batch_id
    fac_med_stock = (
        forecast_df.set_index(["facility_id", "medicine_id"])["current_stock"]
        .to_dict()
    )
    batch_rem = expiry_df.set_index("batch_id")["quantity"].to_dict()
    batch_unused_rem = expiry_df.set_index("batch_id")["projected_unused"].to_dict()

    proposals: list[dict[str, Any]] = []
    prop_counter = 1

    # Process medicines in criticality order (critical -> high -> normal)
    crit_rank = {"critical": 0, "high": 1, "normal": 2}
    med_ids = sorted(
        forecast_df["medicine_id"].unique(),
        key=lambda m: crit_rank.get(
            str(forecast_df.loc[forecast_df["medicine_id"] == m, "criticality"].iloc[0]), 2
        ),
    )

    for med_id in med_ids:
        med_rows = forecast_df[forecast_df["medicine_id"] == med_id].copy()
        med_name = str(med_rows["medicine_name"].iloc[0])
        criticality = str(med_rows["criticality"].iloc[0])
        unit_cost = float(med_rows["unit_cost"].iloc[0])
        crit_weight = config.CRITICALITY_WEIGHTS.get(criticality, 1.0)

        # Receivers: facilities with days_until_stockout <= RISK_MEDIUM_DAYS or deficit over 30d
        receivers = []
        for row in med_rows.itertuples(index=False):
            target_stock = row.forecast_30d_total + row.forecast_daily_demand * safety_stock_days
            deficit = max(0, int(math.ceil(target_stock - row.current_stock)))
            if deficit >= 3 and row.days_until_stockout <= config.RISK_MEDIUM_DAYS:
                receivers.append(
                    {
                        "facility_id": row.facility_id,
                        "facility_name": row.facility_name,
                        "daily_demand": max(0.1, float(row.forecast_daily_demand)),
                        "days_until_stockout": float(row.days_until_stockout),
                        "deficit_rem": deficit,
                    }
                )
        # Prioritize most urgent receivers first
        receivers.sort(key=lambda r: r["days_until_stockout"])
        receiver_ids = {r["facility_id"] for r in receivers}

        # Candidate donor batches for this medicine (prioritize expiring/unused batches first)
        med_batches = expiry_df[expiry_df["medicine_id"] == med_id].copy()
        med_batches = med_batches.sort_values(
            ["projected_unused", "days_to_expiry"], ascending=[False, True]
        )

        for rec in receivers:
            rec_id = rec["facility_id"]
            while rec["deficit_rem"] >= 3 and fac_avail_cap.get(rec_id, 0) >= 3:
                best_cand = None
                best_score = -1.0

                for b in med_batches.itertuples(index=False):
                    don_id = b.facility_id
                    if don_id == rec_id or don_id in receiver_ids:
                        continue
                    b_qty = int(batch_rem.get(b.batch_id, 0))
                    if b_qty < 3:
                        continue

                    # Donor safety stock check
                    don_row = med_rows[med_rows["facility_id"] == don_id]
                    if don_row.empty:
                        continue
                    don_demand = float(don_row["forecast_daily_demand"].iloc[0])
                    don_min_keep = int(math.ceil(don_demand * safety_stock_days))
                    don_total_rem = int(fac_med_stock.get((don_id, med_id), 0))
                    don_avail_total = max(0, don_total_rem - don_min_keep)
                    if don_avail_total < 3:
                        continue

                    # Also check donor doesn't drop below 30d demand unless batch is expiring unused
                    don_30d_need = int(math.ceil(don_demand * config.FORECAST_HORIZON_DAYS))
                    b_unused = int(batch_unused_rem.get(b.batch_id, 0))
                    don_surplus = max(0, don_total_rem - max(don_min_keep, don_30d_need))
                    max_from_donor = max(don_surplus, min(don_avail_total, b_unused))
                    if max_from_donor < 3:
                        continue

                    dist_info = dist_lookup.get((don_id, rec_id))
                    if not dist_info:
                        continue
                    dist_km = float(dist_info["distance_km"])
                    eta_hours = float(dist_info["transport_hours"])
                    if dist_km > max_distance_km:
                        continue

                    # Expiry feasibility at receiver
                    eta_days = eta_hours / 24.0
                    usable_days = int(b.days_to_expiry) - int(math.ceil(eta_days)) - config.MIN_EXPIRY_BUFFER_DAYS
                    if usable_days <= 1:
                        continue
                    max_consumable = int(math.floor(usable_days * rec["daily_demand"]))
                    if max_consumable < 3:
                        continue

                    qty = min(
                        rec["deficit_rem"],
                        b_qty,
                        max_from_donor,
                        transport_capacity,
                        fac_avail_cap.get(rec_id, 0),
                        max_consumable,
                    )
                    if qty < 3:
                        continue

                    shortage_avoided = round(qty / rec["daily_demand"], 1)
                    wastage_avoided = min(qty, b_unused)
                    score = (
                        crit_weight * (shortage_avoided * 2.5 + wastage_avoided * 1.8)
                        - 0.15 * dist_km
                    )
                    if score > best_score:
                        best_score = score
                        best_cand = (b, don_id, qty, dist_km, eta_hours, shortage_avoided, wastage_avoided)

                if best_cand is None:
                    break

                b, don_id, qty, dist_km, eta_hours, shortage_avoided, wastage_avoided = best_cand
                batch_rem[b.batch_id] -= qty
                batch_unused_rem[b.batch_id] = max(0, int(batch_unused_rem.get(b.batch_id, 0)) - wastage_avoided)
                fac_med_stock[(don_id, med_id)] -= qty
                fac_med_stock[(rec_id, med_id)] = fac_med_stock.get((rec_id, med_id), 0) + qty
                fac_avail_cap[rec_id] -= qty
                rec["deficit_rem"] -= qty

                priority_score = round(
                    float(np.clip(45.0 + best_score * 0.6, 10.0, 99.5)), 1
                )
                proposals.append(
                    {
                        "proposal_id": f"TRF-{prop_counter:03d}",
                        "from_facility": don_id,
                        "to_facility": rec_id,
                        "medicine_id": med_id,
                        "medicine_name": med_name,
                        "batch_id": b.batch_id,
                        "quantity": int(qty),
                        "distance_km": round(dist_km, 1),
                        "eta_hours": round(eta_hours, 2),
                        "shortage_days_avoided": shortage_avoided,
                        "wastage_avoided_units": int(wastage_avoided),
                        "wastage_avoided_value": round(wastage_avoided * unit_cost, 2),
                        "transfer_cost": round(dist_km * config.TRANSPORT_COST_PER_KM, 2),
                        "priority_score": priority_score,
                        "status": "Proposed",
                    }
                )
                prop_counter += 1

    proposals_df = pd.DataFrame(proposals)
    if not proposals_df.empty:
        proposals_df = proposals_df.sort_values("priority_score", ascending=False).reset_index(drop=True)

    checks = validate_proposals(
        proposals_df=proposals_df,
        forecast_df=forecast_df,
        expiry_df=expiry_df,
        facilities_df=facilities_df,
        transport_capacity=transport_capacity,
        max_distance_km=max_distance_km,
        safety_stock_days=safety_stock_days,
    )
    return proposals_df, checks


def validate_proposals(
    proposals_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    transport_capacity: int = config.DEFAULT_TRANSPORT_CAPACITY_UNITS,
    max_distance_km: float = config.MAX_TRANSFER_DISTANCE_KM,
    safety_stock_days: int = config.DONOR_SAFETY_STOCK_DAYS,
) -> list[dict[str, Any]]:
    """Run hard constraint validation checks on all proposed transfers."""
    if proposals_df.empty:
        return [
            {"check": "No Negative Donor Stock", "passed": True, "detail": "No transfers proposed."},
            {"check": "Donor Safety Stock Preserved", "passed": True, "detail": "No transfers proposed."},
            {"check": "Receiver Storage Capacity", "passed": True, "detail": "No transfers proposed."},
            {"check": "Expiry Feasibility (FEFO)", "passed": True, "detail": "No transfers proposed."},
            {"check": "Transport Capacity Limit", "passed": True, "detail": "No transfers proposed."},
            {"check": "Max Distance Threshold", "passed": True, "detail": "No transfers proposed."},
        ]

    stock_map = forecast_df.set_index(["facility_id", "medicine_id"])["current_stock"].to_dict()
    demand_map = forecast_df.set_index(["facility_id", "medicine_id"])["forecast_daily_demand"].to_dict()
    fac_cap = facilities_df.set_index("facility_id")["storage_capacity"].to_dict()
    fac_stock = forecast_df.groupby("facility_id")["current_stock"].sum().to_dict()
    batch_exp = expiry_df.set_index("batch_id")["days_to_expiry"].to_dict()

    out_by_fac_med = proposals_df.groupby(["from_facility", "medicine_id"])["quantity"].sum().to_dict()
    in_by_fac = proposals_df.groupby("to_facility")["quantity"].sum().to_dict()
    out_by_fac = proposals_df.groupby("from_facility")["quantity"].sum().to_dict()

    neg_ok = all(
        stock_map.get(k, 0) - qty >= 0 for k, qty in out_by_fac_med.items()
    )
    safety_ok = all(
        (stock_map.get(k, 0) - qty) >= math.floor(demand_map.get(k, 0.0) * safety_stock_days)
        for k, qty in out_by_fac_med.items()
    )
    cap_ok = all(
        (fac_stock.get(fid, 0) + in_by_fac.get(fid, 0) - out_by_fac.get(fid, 0)) <= cap
        for fid, cap in fac_cap.items()
    )
    exp_ok = all(
        batch_exp.get(row.batch_id, 0) > (row.eta_hours / 24.0)
        for row in proposals_df.itertuples(index=False)
    )
    trans_ok = bool((proposals_df["quantity"] <= transport_capacity).all())
    dist_ok = bool((proposals_df["distance_km"] <= max_distance_km).all())

    return [
        {
            "check": "No Negative Donor Stock",
            "passed": bool(neg_ok),
            "detail": f"Verified across {len(out_by_fac_med)} donor allocations.",
        },
        {
            "check": f"Donor Safety Stock (>= {safety_stock_days}d)",
            "passed": bool(safety_ok),
            "detail": "All donors retain minimum safety buffer.",
        },
        {
            "check": "Receiver Storage Capacity",
            "passed": bool(cap_ok),
            "detail": "Post-transfer stock within facility storage limits.",
        },
        {
            "check": "Expiry Feasibility (FEFO)",
            "passed": bool(exp_ok),
            "detail": "All batches arrive with usable shelf life remaining.",
        },
        {
            "check": f"Transport Capacity (<= {transport_capacity} units)",
            "passed": trans_ok,
            "detail": f"Max proposed shipment: {int(proposals_df['quantity'].max())} units.",
        },
        {
            "check": f"Max Distance (<= {int(max_distance_km)} km)",
            "passed": dist_ok,
            "detail": f"Max proposed distance: {float(proposals_df['distance_km'].max()):.1f} km.",
        },
    ]
