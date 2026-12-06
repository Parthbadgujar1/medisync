"""Predictive stockout intelligence and demand forecasting engine."""

from datetime import date, timedelta
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import config


def _fit_predict_series(
    history: np.ndarray,
    dates: pd.DatetimeIndex,
    horizon: int = config.FORECAST_HORIZON_DAYS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Forecast daily demand using Ridge regression on trend + day-of-week + lag features."""
    n = len(history)
    if n == 0 or float(np.sum(history)) == 0.0:
        zeros = np.zeros(horizon, dtype=float)
        return zeros, zeros, zeros, 0.0

    recent_window = history[-min(30, n):]
    recent_mean = float(np.mean(recent_window))
    if n < 21 or float(np.std(history)) < 1e-6:
        preds = np.full(horizon, recent_mean, dtype=float)
        std = max(0.1 * recent_mean, float(np.std(recent_window)))
        ci_low = np.maximum(0.0, preds - 1.96 * std)
        ci_high = preds + 1.96 * std
        return preds, ci_low, ci_high, std

    # Build supervised feature matrix from lags and day-of-week
    dows = dates.dayofweek.to_numpy()
    rows_x = []
    rows_y = []
    for i in range(7, n):
        dow_oh = [1.0 if dows[i] == k else 0.0 for k in range(7)]
        lag1 = float(history[i - 1])
        lag7 = float(history[i - 7])
        roll7 = float(np.mean(history[i - 7 : i]))
        t_norm = i / float(n)
        rows_x.append(dow_oh + [lag1, lag7, roll7, t_norm])
        rows_y.append(float(history[i]))

    x_mat = np.array(rows_x, dtype=float)
    y_vec = np.array(rows_y, dtype=float)

    model = Ridge(alpha=5.0)
    model.fit(x_mat, y_vec)
    residuals = y_vec - model.predict(x_mat)
    resid_std = max(0.1 * recent_mean, float(np.std(residuals)))

    # Iterative multi-step forecast
    buf = list(history.astype(float))
    last_date = dates[-1]
    preds = []
    for step in range(1, horizon + 1):
        f_date = last_date + timedelta(days=step)
        dow = f_date.weekday()
        dow_oh = [1.0 if dow == k else 0.0 for k in range(7)]
        lag1 = buf[-1]
        lag7 = buf[-7]
        roll7 = float(np.mean(buf[-7:]))
        t_norm = (n + step) / float(n)
        x_next = np.array([dow_oh + [lag1, lag7, roll7, t_norm]], dtype=float)
        y_hat = float(model.predict(x_next)[0])
        # Anchor gently toward recent 30-day mean to avoid runaway extrapolation
        y_hat = max(0.0, 0.75 * y_hat + 0.25 * recent_mean)
        preds.append(y_hat)
        buf.append(y_hat)

    preds_arr = np.array(preds, dtype=float)
    # Uncertainty widens slightly with horizon
    horizon_scale = np.sqrt(1.0 + np.arange(horizon) / float(horizon))
    margin = 1.96 * resid_std * horizon_scale
    ci_low = np.maximum(0.0, preds_arr - margin)
    ci_high = preds_arr + margin
    return preds_arr, ci_low, ci_high, resid_std


def _classify_risk(days_until_stockout: float) -> str:
    """Map days until stockout to a discrete risk level."""
    if days_until_stockout <= config.RISK_CRITICAL_DAYS:
        return "Critical"
    if days_until_stockout <= config.RISK_HIGH_DAYS:
        return "High"
    if days_until_stockout <= config.RISK_MEDIUM_DAYS:
        return "Medium"
    return "Low"


def _compute_risk_score(
    days_until_stockout: float,
    lead_time_days: int,
    criticality: str,
) -> float:
    """Compute a 0-100 risk score factoring urgency, lead time gap, and criticality."""
    urgency = max(0.0, 100.0 - days_until_stockout * 3.5)
    lead_gap = max(0.0, lead_time_days - days_until_stockout) * 3.0
    weight = config.CRITICALITY_WEIGHTS.get(criticality, 1.0)
    raw = (0.75 * urgency + lead_gap) * (0.7 + 0.3 * weight)
    return round(float(np.clip(raw, 0.0, 100.0)), 1)


def _compute_days_to_stockout(current_stock: float, daily_preds: np.ndarray) -> float:
    """Compute fractional days until stock reaches zero under forecasted daily demand."""
    if current_stock <= 0:
        return 0.0
    mean_daily = float(np.mean(daily_preds)) if len(daily_preds) > 0 else 0.0
    if mean_daily <= 1e-6:
        return 999.0

    remaining = float(current_stock)
    for idx, demand in enumerate(daily_preds):
        d = float(demand)
        if d <= 0:
            continue
        if remaining <= d:
            return round(idx + (remaining / d), 1)
        remaining -= d

    # Extrapolate beyond horizon
    extra_days = remaining / mean_daily
    return round(min(999.0, len(daily_preds) + extra_days), 1)


def run_stockout_forecast(
    consumption_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    facilities_df: pd.DataFrame,
    horizon_days: int = config.FORECAST_HORIZON_DAYS,
    ref_date: Optional[date] = None,
) -> pd.DataFrame:
    """Generate 30-day demand forecasts and stockout risk metrics for all facility-medicine pairs."""
    base_date = ref_date or date.today()
    stock_map = (
        batches_df.groupby(["facility_id", "medicine_id"])["quantity"]
        .sum()
        .to_dict()
    )
    med_lookup = medicines_df.set_index("medicine_id").to_dict("index")
    fac_lookup = facilities_df.set_index("facility_id").to_dict("index")

    cons = consumption_df.copy()
    cons["date_dt"] = pd.to_datetime(cons["date"])
    cons = cons.sort_values("date_dt")

    results = []
    for (fac_id, med_id), grp in cons.groupby(["facility_id", "medicine_id"]):
        hist = grp["quantity_consumed"].to_numpy(dtype=float)
        dates = pd.DatetimeIndex(grp["date_dt"])
        preds, ci_low, ci_high, resid_std = _fit_predict_series(hist, dates, horizon=horizon_days)

        current_stock = int(stock_map.get((fac_id, med_id), 0))
        days_to_out = _compute_days_to_stockout(current_stock, preds)
        med_info = med_lookup.get(med_id, {})
        fac_info = fac_lookup.get(fac_id, {})
        lead_time = int(med_info.get("lead_time_days", 7))
        criticality = str(med_info.get("criticality", "normal"))

        recent_14 = float(np.mean(hist[-14:])) if len(hist) >= 14 else float(np.mean(hist))
        prior_30 = float(np.mean(hist[-44:-14])) if len(hist) >= 44 else float(np.mean(hist))
        trend_pct = round(((recent_14 - prior_30) / max(0.1, prior_30)) * 100.0, 1)

        stockout_date_str = (
            (base_date + timedelta(days=int(round(days_to_out)))).isoformat()
            if days_to_out < 180
            else "180+ days"
        )

        results.append(
            {
                "facility_id": fac_id,
                "facility_name": fac_info.get("name", fac_id),
                "medicine_id": med_id,
                "medicine_name": med_info.get("name", med_id),
                "demo_alias": med_info.get("demo_alias", ""),
                "criticality": criticality,
                "lead_time_days": lead_time,
                "unit_cost": float(med_info.get("unit_cost", 1.0)),
                "current_stock": current_stock,
                "forecast_daily_demand": round(float(np.mean(preds)), 2),
                "forecast_30d_total": round(float(np.sum(preds)), 1),
                "demand_std": round(resid_std, 2),
                "ci_lower_daily": round(float(np.mean(ci_low)), 2),
                "ci_upper_daily": round(float(np.mean(ci_high)), 2),
                "days_until_stockout": days_to_out,
                "predicted_stockout_date": stockout_date_str,
                "risk_level": _classify_risk(days_to_out),
                "risk_score": _compute_risk_score(days_to_out, lead_time, criticality),
                "lead_time_alert": bool(lead_time > days_to_out),
                "trend_14d_pct": trend_pct,
            }
        )

    df = pd.DataFrame(results)
    return df.sort_values(["risk_score", "days_until_stockout"], ascending=[False, True]).reset_index(drop=True)


def forecast_detail_series(
    consumption_df: pd.DataFrame,
    batches_df: pd.DataFrame,
    facility_id: str,
    medicine_id: str,
    horizon_days: int = config.FORECAST_HORIZON_DAYS,
    ref_date: Optional[date] = None,
) -> pd.DataFrame:
    """Return daily forecast + confidence interval + stock depletion curve for one facility-medicine."""
    base_date = ref_date or date.today()
    sub = consumption_df[
        (consumption_df["facility_id"] == facility_id)
        & (consumption_df["medicine_id"] == medicine_id)
    ].copy()
    sub["date_dt"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date_dt")

    hist = sub["quantity_consumed"].to_numpy(dtype=float)
    dates = pd.DatetimeIndex(sub["date_dt"])
    preds, ci_low, ci_high, _ = _fit_predict_series(hist, dates, horizon=horizon_days)

    current_stock = int(
        batches_df[
            (batches_df["facility_id"] == facility_id)
            & (batches_df["medicine_id"] == medicine_id)
        ]["quantity"].sum()
    )

    rows = []
    # Last 30 days of history
    hist_tail = sub.tail(30)
    for row in hist_tail.itertuples(index=False):
        rows.append(
            {
                "date": str(row.date),
                "kind": "Historical",
                "demand": float(row.quantity_consumed),
                "ci_lower": float(row.quantity_consumed),
                "ci_upper": float(row.quantity_consumed),
                "projected_stock": None,
            }
        )

    stock_rem = float(current_stock)
    for idx in range(horizon_days):
        f_date = (base_date + timedelta(days=idx + 1)).isoformat()
        stock_rem = max(0.0, stock_rem - float(preds[idx]))
        rows.append(
            {
                "date": f_date,
                "kind": "Forecast",
                "demand": round(float(preds[idx]), 2),
                "ci_lower": round(float(ci_low[idx]), 2),
                "ci_upper": round(float(ci_high[idx]), 2),
                "projected_stock": round(stock_rem, 1),
            }
        )
    return pd.DataFrame(rows)
