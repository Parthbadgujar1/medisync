"""Typed data schemas for MediSync AI."""

from dataclasses import dataclass
from datetime import date
from typing import Optional


@dataclass(frozen=True)
class Facility:
    """Represents a healthcare facility in the supply network."""
    facility_id: str
    name: str
    facility_type: str
    latitude: float
    longitude: float
    storage_capacity: int


@dataclass(frozen=True)
class Medicine:
    """Represents an essential medicine tracked in the network."""
    medicine_id: str
    name: str
    demo_alias: str
    unit_cost: float
    shelf_life_days: int
    lead_time_days: int
    criticality: str  # "critical", "high", "normal"


@dataclass
class InventoryBatch:
    """Represents a physical batch of medicine at a facility."""
    batch_id: str
    facility_id: str
    medicine_id: str
    quantity: int
    expiry_date: date


@dataclass
class TransferProposal:
    """Represents a recommended stock redistribution between facilities."""
    proposal_id: str
    from_facility: str
    to_facility: str
    medicine_id: str
    medicine_name: str
    batch_id: str
    quantity: int
    distance_km: float
    eta_hours: float
    shortage_days_avoided: float
    wastage_avoided_units: int
    wastage_avoided_value: float
    transfer_cost: float
    priority_score: float
    status: str = "Proposed"
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None
    review_note: Optional[str] = None
