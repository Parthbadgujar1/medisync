"""Centralized configuration constants for MediSync AI."""

from pathlib import Path

# Paths
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"

# Reproducibility & Simulation
RANDOM_SEED: int = 42
HISTORY_DAYS: int = 365
FORECAST_HORIZON_DAYS: int = 30
NUM_FACILITIES: int = 6
NUM_MEDICINES: int = 15

# Risk Classification Thresholds (days until stockout)
RISK_CRITICAL_DAYS: int = 5
RISK_HIGH_DAYS: int = 10
RISK_MEDIUM_DAYS: int = 20

CRITICALITY_WEIGHTS: dict[str, float] = {
    "critical": 1.5,
    "high": 1.2,
    "normal": 1.0,
}

SERVICE_LEVEL_Z: dict[str, float] = {
    "critical": 2.05,  # ~98% service level
    "high": 1.65,      # ~95% service level
    "normal": 1.28,    # ~90% service level
}

# Expiry Classification Windows (days)
EXPIRY_CRITICAL_DAYS: int = 30
EXPIRY_WARNING_DAYS: int = 60
EXPIRY_WATCH_DAYS: int = 90

# Redistribution Constraints & Scoring
DEFAULT_TRANSPORT_CAPACITY_UNITS: int = 150
DONOR_SAFETY_STOCK_DAYS: int = 7
MAX_TRANSFER_DISTANCE_KM: float = 250.0
TRANSPORT_SPEED_KMH: float = 40.0
TRANSPORT_COST_PER_KM: float = 1.5
MIN_TRANSFER_QTY: int = 5
MIN_EXPIRY_BUFFER_DAYS: int = 3

# Procurement Parameters
TARGET_COVER_DAYS: int = 30
ORDER_FIXED_COST: float = 25.0
HOLDING_COST_RATE: float = 0.20

# UI Theme
PRIMARY_COLOR: str = "#0F766E"
SECONDARY_COLOR: str = "#0284C7"
RISK_COLORS: dict[str, str] = {
    "Critical": "#DC2626",
    "High": "#EA580C",
    "Medium": "#D97706",
    "Low": "#16A34A",
}

# Demo Aliases
DEMO_MEDICINE_ALIASES: dict[str, str] = {
    "MED-01": "Medicine X (Amoxicillin 500mg)",
    "MED-02": "Medicine Y (Insulin Glargine)",
    "MED-03": "Medicine Z (ORS Sachets)",
}

DEMO_FACILITY_ALIASES: dict[str, str] = {
    "FAC-A": "Facility A",
    "FAC-B": "Facility B",
    "FAC-C": "Facility C",
}
