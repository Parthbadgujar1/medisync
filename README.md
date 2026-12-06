# MediSync AI — Medicine Supply Intelligence Platform

AI-powered medicine supply intelligence platform that predicts facility-level stockouts, detects expiring surplus via FEFO simulation, and recommends constraint-validated stock redistribution between healthcare facilities. Runs 100% offline on simulated data.

## Problem Statement
Public and regional healthcare networks suffer simultaneously from **critical medicine stockouts** at high-demand clinics and **silent expiry wastage** at neighboring facilities holding surplus inventory. Normal supplier procurement often cannot react in time when lead times exceed remaining stock cover.

## Architecture
```mermaid
flowchart LR
    DG[Simulated Data Generator] --> FC[Forecasting Engine<br/>Ridge + Lags + DOW]
    DG --> EX[FEFO Expiry Engine]
    FC --> EX
    FC --> RD[Redistribution Optimizer<br/>Greedy Scored Matching]
    EX --> RD
    RD --> PR[Procurement Planner<br/>Net of Transfers]
    FC & EX & RD --> AI[Explainability & Q&A]
    RD --> AP[Human-in-the-Loop<br/>Approvals & Audit Log]
```

## Core Algorithms
1. **Predictive Stockout (`core/forecasting.py`)**: Ridge regression with day-of-week one-hot encoding, lag-1/lag-7, 7-day rolling mean, and linear trend over 365 days of history. Outputs 30-day daily demand, 95% confidence intervals, fractional `days_until_stockout`, 0–100 risk score, and `lead_time_alert` when supplier lead time exceeds cover.
2. **FEFO Expiry Intelligence (`core/expiry.py`)**: Simulates First-Expired-First-Out consumption across batches to compute `projected_unused` units, 30/60/90-day expiry buckets, wastage-risk value, and batch-level actions.
3. **Smart Redistribution (`core/redistribution.py`)**: Greedy scored matching prioritizing critical medicines and expiring-unused batches, enforcing donor safety stock (≥7 days), receiver storage capacity, transport capacity (≤150 units), max distance (≤250 km), and expiry feasibility.
4. **Intelligent Procurement (`core/procurement.py`)**: Computes service-level safety stock, reorder points, EOQ/target-cover order quantities, and order-by dates after subtracting approved/proposed inbound transfers.
5. **AI Decision Intelligence (`core/explain.py`)**: Offline template-based root-cause explanations, contributing factor breakdown, Do-Nothing vs. Follow-AI scenario comparison, and rule-based Q&A chat.

## How to Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

Run unit tests:
```bash
pytest -q
```

## 3-Minute Demo Pitch Flow
1. **Executive Dashboard (`app.py`)**: Highlight KPIs (Critical risks, expiry value at risk, shortages prevented) and click **Run Demo Walkthrough**.
2. **The A/X Story**: Show Facility A has only 5 units of Medicine X (Amoxicillin 500mg) — ~4 days cover, less than its 7-day supplier lead time. Meanwhile Facility B has 70 units expiring in 18 days.
3. **Redistribution Map (`3_Redistribution.py`)**: Show the `FAC-B -> FAC-A` transfer arrow and 6/6 green constraint validation checks.
4. **Human-in-the-Loop Approval (`6_Transfer_Approvals.py` or Dashboard button)**: Click **Approve**, showing inventory immediately updates, risk resolves, and the decision is recorded in the audit log.
5. **AI Insights (`5_AI_Insights.py`)**: Show the Do-Nothing vs. Follow-AI savings table and ask *"Which facilities will run out of X?"*.

## Assumptions, Limitations & Future Scope
- **Assumptions**: Simulated 6-facility regional network, uniform daily consumption within weekly seasonality, road distance approximated as 1.25× Haversine.
- **Limitations**: Single-echelon transfers (no multi-hop routing) and simulated cold-chain constraints.
- **Future Scope**: Live HMIS/ERP & HL7 FHIR inventory feeds, IoT cold-chain telemetry, multi-echelon MILP routing, and federated demand forecasting across hospital networks.
