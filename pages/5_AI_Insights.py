"""Page 5: AI Decision Intelligence & Chat."""

import os

import plotly.express as px
import streamlit as st

from core.explain import (
    answer_supply_question,
    compare_scenarios,
    explain_facility_medicine_risk,
)
from core.security import sanitize_text
from core.ui_state import get_pipeline, inject_theme_css, render_sidebar_controls

st.set_page_config(page_title="AI Insights | MediSync AI", page_icon="🧠", layout="wide")
inject_theme_css()
render_sidebar_controls()

st.title("AI Decision Intelligence")
st.caption("Plain-English root-cause explanations, scenario impact comparison, and interactive supply Q&A.")

pipeline = get_pipeline()
forecast_df = pipeline["forecast"]
expiry_df = pipeline["expiry"]
proposals_df = pipeline["proposals"]

# Scenario Comparison
st.subheader("Scenario Comparison: Do Nothing vs. Follow MediSync AI")
comp_df = compare_scenarios(forecast_df, expiry_df, proposals_df)
st.dataframe(comp_df, width="stretch", hide_index=True)

st.divider()

col_exp, col_chat = st.columns([1.1, 1])

with col_exp:
    st.subheader("Root-Cause Explanation Explorer")
    top_risks = forecast_df.head(15)
    options = [f"{r.facility_id} | {r.medicine_id} — {r.medicine_name} ({r.risk_level})" for r in top_risks.itertuples(index=False)]
    sel_idx = st.selectbox("Select Risk Item to Explain", range(len(options)), format_func=lambda i: options[i])
    sel_row = top_risks.iloc[sel_idx]
    exp = explain_facility_medicine_risk(sel_row, proposals_df, expiry_df)

    with st.container(border=True):
        st.markdown("**Why This Risk Exists**")
        st.write(exp["summary"])
        st.markdown("**Recommended Action**")
        st.info(exp["recommended_action"])

        factors_df = exp["top_factors"]
        fig_f = px.bar(
            factors_df,
            x="impact_pct",
            y="factor",
            orientation="h",
            labels={"impact_pct": "Contribution (%)", "factor": "Driver"},
            color_discrete_sequence=["#0F766E"],
        )
        fig_f.update_layout(title="Top Risk Contributing Factors", height=240, yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=35, b=10))
        st.plotly_chart(fig_f, width="stretch")

with col_chat:
    st.subheader("Ask MediSync")
    has_key = bool(os.environ.get("OPENAI_API_KEY"))
    use_llm = st.toggle("Use LLM API (if env key set)", value=False, disabled=not has_key)
    if not has_key:
        st.caption("Running in 100% offline rule-based intelligence mode (no API key required).")

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = [
            {
                "role": "assistant",
                "content": "Ask me about stockouts, expiring batches, or transfer recommendations (e.g., *'Which facilities will run out of X?'*).",
            }
        ]

    q_cols = st.columns(3)
    quick_q = None
    if q_cols[0].button("Run out of X?", width="stretch"):
        quick_q = "Which facilities will run out of X?"
    if q_cols[1].button("Action for Y?", width="stretch"):
        quick_q = "What should we do about Y?"
    if q_cols[2].button("Expiring stock?", width="stretch"):
        quick_q = "Show expiring batches"

    user_input = st.chat_input("Ask MediSync about supply risks...", max_chars=250)
    raw_prompt = quick_q or user_input
    prompt = sanitize_text(raw_prompt, max_length=250) if raw_prompt else ""
    if prompt:
        st.session_state["chat_history"].append({"role": "user", "content": prompt})
        reply = answer_supply_question(prompt, forecast_df, expiry_df, proposals_df, use_llm=use_llm)
        st.session_state["chat_history"].append({"role": "assistant", "content": reply})

    for msg in st.session_state["chat_history"][-6:]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
