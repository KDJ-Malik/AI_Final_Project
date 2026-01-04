import os
import sys
import pickle
import json
import numpy as np
from datetime import datetime
import importlib.util

print("=" * 60)
print("📊 MULTI-AGENT POST-FCM INTERPRETATION PIPELINE")
print("=" * 60)

# Load FCM results
with open("data/market_regimes_fcm.pkl", "rb") as f:
    data = pickle.load(f)

cluster_assignments = np.array(data["cluster_assignments"])
confidence_scores = np.array(data["confidence_scores"])
membership_matrix = np.array(
    data.get("membership_probs", [])
)
sequence_info = data["sequence_info"]
unique_clusters = np.unique(cluster_assignments)

# Load agents
agents_dir = os.path.join(os.getcwd(), "agents")
sys.path.insert(0, agents_dir)

agent_classes = [
    ("regime_agent.py", "RegimeAgent"),
    ("technical_agent.py", "TechnicalAgent"),
    ("explanation_agent.py", "ExplanationAgent"),
    ("synthesis_agent.py", "SynthesisAgent")
]

agents = {}
for fname, cname in agent_classes:
    spec = importlib.util.spec_from_file_location(cname, os.path.join(agents_dir, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    agents[cname] = getattr(mod, cname)()
    print(f"✅ Loaded agent: {cname}")

results = {
    "timestamp": datetime.now().isoformat(),
    "data_source": "data/market_regimes_fcm.pkl",
    "clusters": []
}

for cid in unique_clusters:
    mask = cluster_assignments == cid
    tickers = list({s["ticker"] for s in np.array(sequence_info)[mask]})[:1]

    cluster_result = {"cluster_id": int(cid)}

    regime = agents["RegimeAgent"].analyze({
        "cluster_id": cid,
        "cluster_assignments": cluster_assignments,
        "confidence_scores": confidence_scores,
        "membership_matrix": membership_matrix
    })

    technical = agents["TechnicalAgent"].analyze({
        "regime": regime,
        "ticker": tickers[0],
        "lookback_days": 90
    })

    explanation = agents["ExplanationAgent"].analyze({
        "regime": regime,
        "technical": technical
    })

    synthesis = agents["SynthesisAgent"].analyze({
        "regime": regime,
        "technical": technical
    })

    cluster_result.update({
        "regime": regime,
        "technical_validation": technical,
        "explanation": explanation,
        "synthesis": synthesis
    })

    results["clusters"].append(cluster_result)

with open("research_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("✅ research_results.json generated")
