# app.py

import streamlit as st
import json
from datetime import datetime

from utils.data_loader import load_clustering_results
from utils.visualizer import MarketVisualizer

from agents.regime_agent import RegimeAgent
from agents.technical_agent import TechnicalAgent
from agents.explanation_agent import ExplanationAgent

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Agentic Market Regime Demo",
    layout="wide"
)

st.title("Agentic Market Regime Analysis")
st.caption("Autoencoder → Fuzzy Clustering → Multi-Agent → LLM Explanation")

# -----------------------------
# LOAD DATA
# -----------------------------
@st.cache_data
def load_data():
    return load_clustering_results("data/market_regimes_fcm.pkl")

data = load_data()

# -----------------------------
# JSON SAFETY (EXPORT ONLY)
# -----------------------------
def make_json_safe(obj):
    import pandas as pd
    import numpy as np

    if isinstance(obj, pd.DataFrame):
        return obj.reset_index().to_dict(orient="records")

    if isinstance(obj, pd.Series):
        return obj.reset_index().to_dict(orient="records")

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}

    if isinstance(obj, list):
        return [make_json_safe(v) for v in obj]

    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)

    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)

    return obj

# -----------------------------
# SIDEBAR CONTROLS
# -----------------------------
st.sidebar.header("Analysis Controls")

cluster_id = st.sidebar.selectbox(
    "Select Regime (Cluster)",
    range(data["optimal_clusters"])
)

ticker = st.sidebar.text_input("Ticker for Technical Validation", "SPY")

# -----------------------------
# GLOBAL VISUALIZATIONS
# -----------------------------
st.subheader("Clustering Overview")

col1, col2 = st.columns(2)

with col1:
    st.pyplot(
        MarketVisualizer.plot_cluster_distribution(data)
    )

with col2:
    st.plotly_chart(
        MarketVisualizer.plot_latent_space(data, interactive=True),
        use_container_width=True
    )

st.subheader("Feature Correlations")
st.pyplot(
    MarketVisualizer.plot_feature_correlations(data)
)

# -----------------------------
# AGENT EXECUTION
# -----------------------------
st.subheader("Agentic Interpretation")

if st.button("Run Agent Pipeline"):
    with st.spinner("Running agents..."):

        regime_agent = RegimeAgent()
        regime_output = regime_agent.analyze({
            "cluster_id": cluster_id,
            "cluster_assignments": data["cluster_assignments"],
            "confidence_scores": data["confidence_scores"],
            "membership_matrix": data["membership_probs"]
        })

        technical_agent = TechnicalAgent()
        technical_output = technical_agent.analyze({
            "regime": regime_output,
            "ticker": ticker
        })

        explanation_agent = ExplanationAgent()
        explanation_output = explanation_agent.analyze({
            "regime": regime_output,
            "technical": technical_output
        })

        st.session_state["agent_results"] = {
            "regime": regime_output,
            "technical": technical_output,
            "explanation": explanation_output
        }

# -----------------------------
# AGENT OUTPUT DISPLAY (RAW)
# -----------------------------
if "agent_results" in st.session_state:
    results = st.session_state["agent_results"]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Regime Agent")
        st.json(results["regime"])

        st.markdown("### Technical Agent")
        st.json(results["technical"])

        if "price_data" in results["technical"]:
            st.markdown("#### Live Technical Validation")
            fig = MarketVisualizer.plot_technical_validation(
                price_data=results["technical"]["price_data"],
                volatility=results["technical"]["rolling_volatility"],
                ticker=results["technical"]["ticker"]
            )
            st.pyplot(fig)

    with col2:
        st.markdown("### Explanation Agent")

        st.markdown("**Base explanation:**")
        st.write(results["explanation"]["base_explanation"])

        if st.button("Generate LLM Explanation"):
            agent = ExplanationAgent()
            llm_text = agent._call_llm(results["explanation"]["llm_prompt"])

            st.markdown("**LLM explanation:**")
            st.write(llm_text)

# -----------------------------
# EXPORTS (JSON ONLY HERE)
# -----------------------------
st.subheader("Exports")

if "agent_results" not in st.session_state:
    st.info("Run the agent pipeline to enable exports.")
else:
    results = st.session_state["agent_results"]

    col_a, col_b = st.columns(2)

    # -------- EXPORT 1: STRUCTURED AGENT JSON --------
    with col_a:
        st.markdown("### Structured Agent Output")

        if st.button("Generate Agent JSON"):
            export_agent = {
                "metadata": {
                    "generated_at": datetime.utcnow().isoformat(),
                    "cluster_id": cluster_id,
                    "ticker": ticker
                },
                "regime": {
                    "cluster_id": results["regime"]["cluster_id"],
                    "regime_type": results["regime"]["regime_type"],
                    "avg_confidence": results["regime"]["avg_confidence"],
                    "interpretation": results["regime"]["interpretation"],
                    "needs_discussion": results["regime"]["needs_discussion"]
                },
                "technical_validation": {
                    "ticker": results["technical"]["ticker"],
                    "current_volatility": results["technical"]["current_volatility"],
                    "price_change_pct": results["technical"]["price_change_pct"],
                    "agrees_with_regime": results["technical"]["agrees_with_regime"],
                    "agreement_score": results["technical"]["agreement_score"]
                },
                "explanation": {
                    "base": results["explanation"]["base_explanation"]
                }
            }

            safe_export = make_json_safe(export_agent)

            st.download_button(
                "Download Agent JSON",
                data=json.dumps(safe_export, indent=2),
                file_name=f"agent_output_cluster_{cluster_id}.json",
                mime="application/json"
            )

    # -------- EXPORT 2: LLM CONTEXT JSON --------
    with col_b:
        st.markdown("### LLM Context Export")

        if st.button("Generate LLM JSON"):
            export_llm = {
                "metadata": {
                    "generated_at": datetime.utcnow().isoformat(),
                    "use_case": "Market regime explanation"
                },
                "llm_prompt": results["explanation"]["llm_prompt"],
                "context": {
                    "regime_type": results["regime"]["regime_type"],
                    "avg_confidence": results["regime"]["avg_confidence"],
                    "technical_agreement": results["technical"]["agrees_with_regime"]
                }
            }

            safe_export = make_json_safe(export_llm)

            st.download_button(
                "Download LLM JSON",
                data=json.dumps(safe_export, indent=2),
                file_name=f"llm_context_cluster_{cluster_id}.json",
                mime="application/json"
            )
