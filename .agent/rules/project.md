# MediSync AI - Project Rules
Goal: hackathon demo of AI medicine supply intelligence on SIMULATED data.
Stack: Python, Streamlit, pandas, numpy, scikit-learn, plotly. No API keys, runs offline.
Run: pip install -r requirements.txt && streamlit run app.py

STRUCTURE:
app.py, config.py, requirements.txt, README.md, PROGRESS.md
core/: models.py, data_generator.py, forecasting.py, expiry.py, redistribution.py, procurement.py, explain.py
pages/: 1_Stockout_Forecast.py, 2_Expiry_Intelligence.py, 3_Redistribution.py, 4_Procurement.py, 5_AI_Insights.py, 6_Transfer_Approvals.py
tests/: test_forecasting.py, test_expiry.py, test_redistribution.py
