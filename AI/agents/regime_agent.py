# C:\Users\Dell\OneDrive\Documents\AI\agents\regime_agent.py

#LEAD AGENT
import numpy as np
from .base_agent import BaseAgent

class RegimeAgent(BaseAgent):
    """
    Interprets fuzzy clusters as market regimes at the CLUSTER level.
    """

    def __init__(self):
        super().__init__("Regime Detective", "Interprets fuzzy clusters as market regimes")

    def analyze(self, context: dict) -> dict:
        cluster_id = context["cluster_id"]
        cluster_assignments = context["cluster_assignments"]
        confidence_scores = context["confidence_scores"]
        membership_matrix = context["membership_matrix"]

        mask = cluster_assignments == cluster_id
        confidences = confidence_scores[mask]

        avg_conf = float(np.mean(confidences))
        std_conf = float(np.std(confidences))

        membership_dist = np.mean(membership_matrix[mask], axis=0).tolist()

        # Simple regime labeling logic (extensible)
        if avg_conf < 0.55:
            regime_type = "CALM_MARKET"
            interpretation = "Low volatility, stable regime detected"
        else:
            regime_type = "VOLATILE_MARKET"
            interpretation = "High volatility, unstable regime detected"

        needs_discussion = avg_conf < 0.45

        return {
            "agent": self.name,
            "cluster_id": int(cluster_id),
            "regime_type": regime_type,
            "avg_confidence": avg_conf,
            "std_confidence": std_conf,
            "membership_distribution": membership_dist,
            "interpretation": interpretation,
            "needs_discussion": bool(needs_discussion),
            "reason": f"{int(mask.sum())} sequences aggregated"
        }
