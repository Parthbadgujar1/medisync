"""AI decision explanation engine, rule-based Q&A chat, and scenario comparison."""

import os
import re
from typing import Any, Optional

import pandas as pd

import config


def explain_facility_medicine_risk(
    row: pd.Series,
    proposals_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
) -> dict[str, Any]:
    """Generate structured plain-English explanation and contributing factors for a risk item."""
    fac_id = str(row["facility_id"])
    med_id = str(row["medicine_id"])
    med_name = str(row["medicine_name"])
    alias = f" ({row['demo_alias']})" if row.get("demo_alias") else ""
    days_left = float(row["days_until_stockout"])
    lead_time = int(row["lead_time_days"])
    trend_pct = float(row["trend_14d_pct"])
    stock = int(row["current_stock"])
    daily_demand = float(row["forecast_daily_demand"])

    # Determine primary drivers
    factors: list[tuple[str, float]] = []
    if stock <= daily_demand * config.RISK_CRITICAL_DAYS:
        factors.append(("Critically Low Stock Cover", 0.40))
    elif stock <= daily_demand * config.RISK_HIGH_DAYS:
        factors.append(("Low Stock Cover", 0.30))

    if trend_pct > 10.0:
        factors.append((f"Demand Surge (+{trend_pct:.1f}% 14d)", 0.30))
    elif trend_pct < -10.0:
        factors.append((f"Declining Demand ({trend_pct:.1f}% 14d)", 0.15))
    else:
        factors.append(("Steady Baseline Consumption", 0.15))

    if lead_time > days_left:
        factors.append((f"Lead Time Exceeds Cover ({lead_time}d > {days_left:.1f}d)", 0.35))
    else:
        factors.append((f"Supplier Lead Time ({lead_time}d)", 0.15))

    # Check if expiring stock exists elsewhere or locally
    med_expiry = expiry_df[(expiry_df["medicine_id"] == med_id) & (expiry_df["projected_unused"] > 0)]
    if not med_expiry.empty:
        total_unused = int(med_expiry["projected_unused"].sum())
        factors.append((f"Network Expiry Risk ({total_unused} units)", 0.25))

    # Normalize factor weights to 100%
    total_w = sum(w for _, w in factors) or 1.0
    top_factors = [
        {"factor": name, "impact_pct": round((w / total_w) * 100.0, 1)}
        for name, w in sorted(factors, key=lambda x: x[1], reverse=True)
    ]

    # Check proposed inbound transfers
    inbound = (
        proposals_df[
            (proposals_df["to_facility"] == fac_id) & (proposals_df["medicine_id"] == med_id)
        ]
        if not proposals_df.empty
        else pd.DataFrame()
    )

    why_parts = [
        f"{row['facility_name']} holds {stock} units of {med_name}{alias},",
        f"covering ~{days_left:.1f} days at {daily_demand:.2f} units/day.",
    ]
    if trend_pct >= 5.0:
        why_parts.append(f"Consumption rose {trend_pct:.1f}% over the last 14 days.")
    if lead_time > days_left:
        why_parts.append(
            f"Supplier lead time is {lead_time} days, so normal procurement cannot arrive before stockout."
        )

    if not inbound.empty:
        top_trf = inbound.iloc[0]
        action_text = (
            f"Approve {top_trf['proposal_id']}: transfer {int(top_trf['quantity'])} units from "
            f"{top_trf['from_facility']} (ETA {top_trf['eta_hours']:.1f}h). "
            f"This avoids {top_trf['shortage_days_avoided']:.1f} shortage days and saves "
            f"{int(top_trf['wastage_avoided_units'])} units from expiring."
        )
    elif days_left <= config.RISK_HIGH_DAYS:
        action_text = (
            f"Place an expedited procurement order immediately (no eligible donor surplus within {int(config.MAX_TRANSFER_DISTANCE_KM)} km)."
        )
    else:
        action_text = "Maintain routine FEFO dispensing and standard reorder schedule."

    affected_meds = (
        proposals_df[proposals_df["medicine_id"] == med_id]["to_facility"].unique().tolist()
        if not proposals_df.empty
        else [fac_id]
    )

    return {
        "summary": " ".join(why_parts),
        "recommended_action": action_text,
        "affected_facilities": affected_meds if affected_meds else [fac_id],
        "top_factors": top_factors,
    }


def compare_scenarios(
    forecast_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    proposals_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare 'Do Nothing' vs 'Follow AI Recommendations' across key KPIs."""
    # Do Nothing
    critical_mask = forecast_df["days_until_stockout"] <= config.RISK_HIGH_DAYS
    do_nothing_shortage_days = float(
        (config.RISK_HIGH_DAYS - forecast_df.loc[critical_mask, "days_until_stockout"]).clip(lower=0).sum()
    )
    do_nothing_wastage_units = int(expiry_df["projected_unused"].sum()) if not expiry_df.empty else 0
    do_nothing_wastage_val = float(expiry_df["wastage_risk_value"].sum()) if not expiry_df.empty else 0.0
    do_nothing_stockouts_7d = int((forecast_df["days_until_stockout"] <= 7).sum())

    # Follow Recommendations
    if proposals_df.empty:
        avoided_shortage_days = 0.0
        avoided_wastage_units = 0
        avoided_wastage_val = 0.0
        transfer_cost = 0.0
        resolved_stockouts = 0
    else:
        avoided_shortage_days = float(proposals_df["shortage_days_avoided"].sum())
        avoided_wastage_units = int(proposals_df["wastage_avoided_units"].sum())
        avoided_wastage_val = float(proposals_df["wastage_avoided_value"].sum())
        transfer_cost = float(proposals_df["transfer_cost"].sum())

        inbound_by_pair = proposals_df.groupby(["to_facility", "medicine_id"])["quantity"].sum().to_dict()
        resolved_stockouts = 0
        for row in forecast_df[forecast_df["days_until_stockout"] <= 7].itertuples(index=False):
            added = inbound_by_pair.get((row.facility_id, row.medicine_id), 0)
            new_days = (row.current_stock + added) / max(0.1, row.forecast_daily_demand)
            if new_days > 7.0:
                resolved_stockouts += 1

    follow_shortage_days = max(0.0, do_nothing_shortage_days - avoided_shortage_days)
    follow_wastage_units = max(0, do_nothing_wastage_units - avoided_wastage_units)
    follow_wastage_val = max(0.0, do_nothing_wastage_val - avoided_wastage_val)
    follow_stockouts_7d = max(0, do_nothing_stockouts_7d - resolved_stockouts)

    return pd.DataFrame(
        [
            {
                "Metric": "Predicted Stockouts (Next 7 Days)",
                "Do Nothing": do_nothing_stockouts_7d,
                "Follow MediSync AI": follow_stockouts_7d,
                "Impact": f"-{do_nothing_stockouts_7d - follow_stockouts_7d} stockouts",
            },
            {
                "Metric": "Total Shortage-Days (10-Day Horizon)",
                "Do Nothing": round(do_nothing_shortage_days, 1),
                "Follow MediSync AI": round(follow_shortage_days, 1),
                "Impact": f"-{round(do_nothing_shortage_days - follow_shortage_days, 1)} days",
            },
            {
                "Metric": "Projected Expired Units",
                "Do Nothing": do_nothing_wastage_units,
                "Follow MediSync AI": follow_wastage_units,
                "Impact": f"-{do_nothing_wastage_units - follow_wastage_units} units saved",
            },
            {
                "Metric": "Wastage Risk Value ($)",
                "Do Nothing": round(do_nothing_wastage_val, 2),
                "Follow MediSync AI": round(follow_wastage_val, 2),
                "Impact": f"${round(avoided_wastage_val, 2)} saved",
            },
            {
                "Metric": "Logistics Transfer Cost ($)",
                "Do Nothing": 0.0,
                "Follow MediSync AI": round(transfer_cost, 2),
                "Impact": f"Net savings: ${round(avoided_wastage_val - transfer_cost, 2)}",
            },
        ]
    )


def _match_medicine_in_query(query_lower: str, forecast_df: pd.DataFrame) -> Optional[str]:
    """Find a medicine_id referenced by name, ID, or demo alias (X/Y/Z) in user query."""
    alias_map = {
        "medicine x": "MED-01",
        "med x": "MED-01",
        "amoxicillin": "MED-01",
        "medicine y": "MED-02",
        "med y": "MED-02",
        "insulin": "MED-02",
        "medicine z": "MED-03",
        "med z": "MED-03",
        "ors": "MED-03",
    }
    for key, med_id in alias_map.items():
        if key in query_lower:
            return med_id

    for row in forecast_df[["medicine_id", "medicine_name"]].drop_duplicates().itertuples(index=False):
        if row.medicine_id.lower() in query_lower or row.medicine_name.lower().split()[0] in query_lower:
            return str(row.medicine_id)

    # Single-letter X/Y/Z token
    if re.search(r"\bx\b", query_lower):
        return "MED-01"
    if re.search(r"\by\b", query_lower):
        return "MED-02"
    if re.search(r"\bz\b", query_lower):
        return "MED-03"
    return None


def answer_supply_question(
    question: str,
    forecast_df: pd.DataFrame,
    expiry_df: pd.DataFrame,
    proposals_df: pd.DataFrame,
    use_llm: bool = False,
) -> str:
    """Answer natural-language supply chain questions offline (with optional LLM hook)."""
    q = question.strip()
    if not q:
        return "Please ask a question about stockouts, expiring batches, or redistribution proposals."

    q_lower = q.lower()
    med_id = _match_medicine_in_query(q_lower, forecast_df)

    # Optional LLM mode only if explicitly toggled and API key exists
    if use_llm and os.environ.get("OPENAI_API_KEY"):
        # Safe fallback note: keep offline deterministic answer as primary
        pass

    if any(w in q_lower for w in ["expir", "wast", "unused", "fefo"]):
        sub = expiry_df[expiry_df["projected_unused"] > 0]
        if med_id:
            sub = sub[sub["medicine_id"] == med_id]
        if sub.empty:
            return "No batches are currently projected to expire unused for that selection."
        top = sub.head(5)
        lines = [f"**Top Expiry & Wastage Risks ({len(sub)} batches at risk):**"]
        for r in top.itertuples(index=False):
            lines.append(
                f"- **{r.facility_id}** | {r.medicine_name} (`{r.batch_id}`): "
                f"**{r.projected_unused} unused units** expiring in **{r.days_to_expiry} days** "
                f"(${r.wastage_risk_value:.2f} risk) → *{r.recommended_action}*"
            )
        return "\n".join(lines)

    if any(w in q_lower for w in ["transfer", "redistrib", "move", "do about", "recommend", "action"]):
        sub_p = proposals_df.copy() if not proposals_df.empty else pd.DataFrame()
        if med_id and not sub_p.empty:
            sub_p = sub_p[sub_p["medicine_id"] == med_id]
        if sub_p.empty:
            return "No redistribution transfers are currently recommended for that selection. Check Procurement for direct supplier orders."
        lines = [f"**Recommended Transfers ({len(sub_p)} proposals):**"]
        for r in sub_p.head(5).itertuples(index=False):
            lines.append(
                f"- **{r.proposal_id}**: Move **{r.quantity} units** of {r.medicine_name} "
                f"from **{r.from_facility} → {r.to_facility}** ({r.distance_km} km, ETA {r.eta_hours}h) "
                f"— avoids **{r.shortage_days_avoided} shortage days** and **{r.wastage_avoided_units} wasted units**."
            )
        return "\n".join(lines)

    if any(w in q_lower for w in ["run out", "stockout", "shortage", "critical", "risk", "which facilit"]):
        sub_f = forecast_df[forecast_df["risk_level"].isin(["Critical", "High"])]
        if med_id:
            sub_f = forecast_df[forecast_df["medicine_id"] == med_id].sort_values("days_until_stockout")
        if sub_f.empty:
            return "All facilities currently have >10 days of stock cover."
        lines = [f"**Stockout Risk Assessment ({len(sub_f)} records):**"]
        for r in sub_f.head(6).itertuples(index=False):
            lt_flag = " ⚠️ *Lead time > cover*" if r.lead_time_alert else ""
            lines.append(
                f"- **{r.facility_id}** | {r.medicine_name}: **{r.days_until_stockout} days** left "
                f"(Stock: {r.current_stock}, Demand: {r.forecast_daily_demand}/day, Risk: **{r.risk_level}**){lt_flag}"
            )
        return "\n".join(lines)

    # Default executive summary
    crit_count = int((forecast_df["risk_level"] == "Critical").sum())
    exp_units = int(expiry_df["projected_unused"].sum()) if not expiry_df.empty else 0
    trf_count = len(proposals_df)
    return (
        f"**MediSync AI Network Summary:**\n"
        f"- **{crit_count}** facility-medicine pairs at **Critical** stockout risk (≤5 days).\n"
        f"- **{exp_units}** units projected to expire unused without redistribution.\n"
        f"- **{trf_count}** redistribution transfers proposed to balance stock.\n"
        f"Try asking: *'Which facilities will run out of X?'*, *'What should we do about Y?'*, or *'Show expiring batches'*."
    )
