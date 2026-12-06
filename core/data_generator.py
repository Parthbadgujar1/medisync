"""Synthetic data generator for MediSync AI."""

from datetime import date, timedelta
import math
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import config


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in km with a 1.25x road-network factor."""
    r_earth = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return round(r_earth * c * 1.25, 2)


def _build_facilities() -> pd.DataFrame:
    """Create the 6 healthcare facilities."""
    rows = [
        ("FAC-A", "Facility A - Metro District Hospital", "District Hospital", 19.0760, 72.8777, 5000),
        ("FAC-B", "Facility B - North Community Health Centre", "Community Health Centre", 19.2183, 72.9781, 3000),
        ("FAC-C", "Facility C - East Primary Clinic", "Clinic", 19.1136, 72.8697, 2000),
        ("FAC-D", "Facility D - West District Hospital", "District Hospital", 19.0596, 72.8295, 4500),
        ("FAC-E", "Facility E - South Community Health Centre", "Community Health Centre", 18.9220, 72.8347, 2800),
        ("FAC-F", "Facility F - Suburban Primary Clinic", "Clinic", 19.2813, 73.0483, 1800),
    ]
    return pd.DataFrame(
        rows,
        columns=["facility_id", "name", "facility_type", "latitude", "longitude", "storage_capacity"],
    )


def _build_distances(facilities_df: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise distance (km) and transport time (hours) between facilities."""
    records = []
    facs = facilities_df.to_dict("records")
    for src in facs:
        for dst in facs:
            if src["facility_id"] == dst["facility_id"]:
                dist = 0.0
            else:
                dist = max(2.5, _haversine_km(src["latitude"], src["longitude"], dst["latitude"], dst["longitude"]))
            eta_hours = round(dist / config.TRANSPORT_SPEED_KMH, 2)
            records.append(
                {
                    "from_facility": src["facility_id"],
                    "to_facility": dst["facility_id"],
                    "distance_km": dist,
                    "transport_hours": eta_hours,
                }
            )
    return pd.DataFrame(records)


def _build_medicines(scenario: str = "Default Demo") -> pd.DataFrame:
    """Create 15 essential medicines with unit cost, shelf life, lead time, and criticality."""
    lead_boost = 4 if scenario == "Supply Chain Delay" else 0
    rows = [
        ("MED-01", "Amoxicillin 500mg", "Medicine X", 0.45, 365, 7 + lead_boost, "critical"),
        ("MED-02", "Insulin Glargine", "Medicine Y", 12.50, 180, 10 + lead_boost, "critical"),
        ("MED-03", "ORS Sachets", "Medicine Z", 0.25, 540, 5 + lead_boost, "high"),
        ("MED-04", "Paracetamol 500mg", "", 0.08, 730, 4 + lead_boost, "normal"),
        ("MED-05", "Metformin 500mg", "", 0.15, 730, 6 + lead_boost, "high"),
        ("MED-06", "Amlodipine 5mg", "", 0.12, 730, 6 + lead_boost, "high"),
        ("MED-07", "Salbutamol Inhaler", "", 4.20, 365, 8 + lead_boost, "critical"),
        ("MED-08", "Azithromycin 250mg", "", 0.65, 540, 7 + lead_boost, "high"),
        ("MED-09", "Ceftriaxone 1g", "", 2.80, 365, 9 + lead_boost, "critical"),
        ("MED-10", "Paracetamol Syrup", "", 1.10, 365, 5 + lead_boost, "normal"),
        ("MED-11", "Omeprazole 20mg", "", 0.18, 730, 5 + lead_boost, "normal"),
        ("MED-12", "Atorvastatin 10mg", "", 0.22, 730, 6 + lead_boost, "normal"),
        ("MED-13", "Ciprofloxacin 500mg", "", 0.35, 540, 7 + lead_boost, "high"),
        ("MED-14", "Ibuprofen 400mg", "", 0.10, 730, 4 + lead_boost, "normal"),
        ("MED-15", "Zinc Sulfate 20mg", "", 0.14, 540, 5 + lead_boost, "normal"),
    ]
    return pd.DataFrame(
        rows,
        columns=[
            "medicine_id",
            "name",
            "demo_alias",
            "unit_cost",
            "shelf_life_days",
            "lead_time_days",
            "criticality",
        ],
    )


def _demo_base_rate(facility_id: str, medicine_id: str) -> Optional[float]:
    """Return calibrated daily consumption rate for the seeded demo pairs."""
    calibrated = {
        ("FAC-A", "MED-01"): 1.25,  # 5 / 1.25 = 4.0 days until stockout
        ("FAC-B", "MED-01"): 1.20,  # 100 units, 70 expiring in 18d -> ~48 unused
        ("FAC-C", "MED-01"): 1.50,
        ("FAC-A", "MED-02"): 1.10,  # 80 units, 55 expiring in 22d -> surplus
        ("FAC-B", "MED-02"): 2.20,  # 10 / 2.20 = ~4.5 days until stockout
        ("FAC-C", "MED-02"): 1.40,
        ("FAC-A", "MED-03"): 2.00,
        ("FAC-B", "MED-03"): 3.20,  # 15 / 3.20 = ~4.7 days until stockout
        ("FAC-C", "MED-03"): 1.50,  # 120 units, 85 expiring in 24d -> surplus
    }
    return calibrated.get((facility_id, medicine_id))


def _build_consumption(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    rng: np.random.Generator,
    ref_date: date,
    scenario: str = "Default Demo",
) -> pd.DataFrame:
    """Generate 365 days of daily consumption with seasonality, trend, noise, and outbreak spikes."""
    days = config.HISTORY_DAYS
    dates = [ref_date - timedelta(days=days - i) for i in range(days)]
    day_idx = np.arange(days, dtype=float)
    dow = np.array([d.weekday() for d in dates])
    # Lower clinic/OPD volume on weekends
    weekly_factor = np.where(dow >= 5, 0.78, 1.06)

    records = []
    for fac in facilities_df.itertuples(index=False):
        fac_scale = 1.3 if fac.facility_type == "District Hospital" else (1.0 if fac.facility_type == "Community Health Centre" else 0.75)
        for med in medicines_df.itertuples(index=False):
            calibrated = _demo_base_rate(fac.facility_id, med.medicine_id)
            if calibrated is not None:
                base = calibrated
                # Keep recent trend mild so calibrated stockout days stay exact
                trend = np.linspace(0.95, 1.0, days)
                noise_scale = 0.12
            else:
                base = float(rng.uniform(1.5, 6.5)) * fac_scale
                slope = float(rng.uniform(-0.10, 0.25))
                trend = np.linspace(1.0 - slope / 2, 1.0 + slope / 2, days)
                noise_scale = 0.22

            series = base * trend * weekly_factor
            # Add occasional outbreak spike (especially in Outbreak Surge scenario)
            spike_prob = 0.015 if scenario == "Outbreak Surge" else 0.004
            if calibrated is None:
                spike_days = rng.random(days) < spike_prob
                series = np.where(spike_days, series * rng.uniform(1.6, 2.4, size=days), series)
            elif scenario == "Outbreak Surge" and fac.facility_id == "FAC-A":
                # Amplify last 14 days in Outbreak Surge
                series[-14:] *= 1.35

            noise = rng.normal(0.0, noise_scale * base, size=days)
            qty = np.maximum(0, np.round(series + noise)).astype(int)

            # Ensure calibrated pairs have non-zero recent average matching calibrated rate
            if calibrated is not None and scenario != "Outbreak Surge":
                qty[-30:] = np.maximum(0, np.round(rng.normal(calibrated, 0.15 * calibrated, size=30))).astype(int)
                # Adjust last 14 days mean very close to calibrated
                mean_14 = float(np.mean(qty[-14:]))
                if abs(mean_14 - calibrated) > 0.15:
                    qty[-14:] = np.maximum(0, np.round(calibrated * weekly_factor[-14:])).astype(int)

            for d_str, q in zip([d.isoformat() for d in dates], qty):
                records.append(
                    {
                        "date": d_str,
                        "facility_id": fac.facility_id,
                        "medicine_id": med.medicine_id,
                        "quantity_consumed": int(q),
                    }
                )
    return pd.DataFrame(records)


def _build_inventory_batches(
    facilities_df: pd.DataFrame,
    medicines_df: pd.DataFrame,
    consumption_df: pd.DataFrame,
    rng: np.random.Generator,
    ref_date: date,
) -> pd.DataFrame:
    """Generate batch-level inventory including exact seeded demo scenario."""
    recent_avg = (
        consumption_df.sort_values("date")
        .groupby(["facility_id", "medicine_id"])["quantity_consumed"]
        .apply(lambda s: max(0.5, float(s.tail(30).mean())))
        .to_dict()
    )

    # Exact seeded demo scenario batches
    demo_batches: dict[tuple[str, str], list[tuple[int, int]]] = {
        ("FAC-A", "MED-01"): [(5, 180)],
        ("FAC-B", "MED-01"): [(70, 18), (30, 150)],
        ("FAC-C", "MED-01"): [(20, 120)],
        ("FAC-A", "MED-02"): [(55, 22), (25, 140)],
        ("FAC-B", "MED-02"): [(10, 120)],
        ("FAC-C", "MED-02"): [(15, 110)],
        ("FAC-A", "MED-03"): [(20, 150)],
        ("FAC-B", "MED-03"): [(15, 130)],
        ("FAC-C", "MED-03"): [(85, 24), (35, 200)],
    }

    records = []
    batch_counter = 1001
    for fac in facilities_df.itertuples(index=False):
        for med in medicines_df.itertuples(index=False):
            key = (fac.facility_id, med.medicine_id)
            if key in demo_batches:
                batches = demo_batches[key]
            else:
                avg_d = recent_avg.get(key, 2.0)
                # Mix of tight, normal, and surplus stock across network
                regime = rng.choice(["tight", "normal", "surplus"], p=[0.20, 0.55, 0.25])
                if regime == "tight":
                    cover_days = float(rng.uniform(3.0, 9.0))
                    total_qty = max(2, int(round(avg_d * cover_days)))
                    batches = [(total_qty, int(rng.integers(60, min(240, med.shelf_life_days))))]
                elif regime == "surplus":
                    cover_days = float(rng.uniform(45.0, 85.0))
                    total_qty = max(20, int(round(avg_d * cover_days)))
                    b1 = int(round(total_qty * 0.65))
                    b2 = total_qty - b1
                    batches = [
                        (b1, int(rng.integers(20, 45))),
                        (b2, int(rng.integers(90, min(300, med.shelf_life_days)))),
                    ]
                else:
                    cover_days = float(rng.uniform(15.0, 35.0))
                    total_qty = max(10, int(round(avg_d * cover_days)))
                    b1 = int(round(total_qty * 0.5))
                    b2 = total_qty - b1
                    batches = [
                        (b1, int(rng.integers(45, 110))),
                        (b2, int(rng.integers(115, min(320, med.shelf_life_days)))),
                    ]

            for qty, exp_days in batches:
                if qty <= 0:
                    continue
                records.append(
                    {
                        "batch_id": f"BAT-{batch_counter}",
                        "facility_id": fac.facility_id,
                        "medicine_id": med.medicine_id,
                        "quantity": int(qty),
                        "expiry_date": (ref_date + timedelta(days=int(exp_days))).isoformat(),
                    }
                )
                batch_counter += 1

    return pd.DataFrame(records)


def generate_all_data(
    seed: int = config.RANDOM_SEED,
    scenario: str = "Default Demo",
    output_dir: Optional[Path] = None,
    ref_date: Optional[date] = None,
) -> dict[str, pd.DataFrame]:
    """Generate all simulated datasets and persist them as CSVs in data/."""
    target_dir = output_dir or config.DATA_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    base_date = ref_date or date.today()
    rng = np.random.default_rng(seed)

    facilities_df = _build_facilities()
    distances_df = _build_distances(facilities_df)
    medicines_df = _build_medicines(scenario=scenario)
    consumption_df = _build_consumption(facilities_df, medicines_df, rng, base_date, scenario=scenario)
    batches_df = _build_inventory_batches(facilities_df, medicines_df, consumption_df, rng, base_date)

    facilities_df.to_csv(target_dir / "facilities.csv", index=False)
    distances_df.to_csv(target_dir / "distances.csv", index=False)
    medicines_df.to_csv(target_dir / "medicines.csv", index=False)
    consumption_df.to_csv(target_dir / "consumption.csv", index=False)
    batches_df.to_csv(target_dir / "inventory_batches.csv", index=False)

    return {
        "facilities": facilities_df,
        "distances": distances_df,
        "medicines": medicines_df,
        "consumption": consumption_df,
        "inventory_batches": batches_df,
    }


def load_all_data(data_dir: Optional[Path] = None) -> dict[str, pd.DataFrame]:
    """Load datasets from CSVs, generating them if any required file is missing."""
    target_dir = data_dir or config.DATA_DIR
    files = {
        "facilities": "facilities.csv",
        "distances": "distances.csv",
        "medicines": "medicines.csv",
        "consumption": "consumption.csv",
        "inventory_batches": "inventory_batches.csv",
    }
    if not all((target_dir / fname).exists() for fname in files.values()):
        return generate_all_data(output_dir=target_dir)

    return {key: pd.read_csv(target_dir / fname) for key, fname in files.items()}


if __name__ == "__main__":
    data = generate_all_data()
    for k, df in data.items():
        print(f"{k}: {len(df)} rows")
