# C:\Users\Dell\OneDrive\Documents\AI\agents\regime_agent.py

import numpy as np
from .base_agent import BaseAgent

class RegimeAgent(BaseAgent):
    """
    Interprets fuzzy clusters as market regimes at the CLUSTER level.
    Uses volatility (if available) for regime type and confidence for ambiguity.
    """

    def __init__(self):
        super().__init__(
            "Regime Detective",
            "Interprets fuzzy clusters using volatility and fuzzy confidence"
        )

    def analyze(self, context: dict) -> dict:
        cluster_id = context["cluster_id"]
        cluster_assignments = context["cluster_assignments"]
        confidence_scores = context["confidence_scores"]
        membership_matrix = context["membership_matrix"]

        # OPTIONAL (preferred): cluster-level volatility from backend
        cluster_volatility = context.get("cluster_volatility", None)

        mask = cluster_assignments == cluster_id
        confidences = confidence_scores[mask]

        avg_conf = float(np.mean(confidences))
        std_conf = float(np.std(confidences))

        membership_dist = np.mean(membership_matrix[mask], axis=0)
        membership_dist = membership_dist.tolist()

        # Regime type logic
        if cluster_volatility is not None:
            if cluster_volatility < 0.02:
                regime_type = "CALM_MARKET"
                interpretation = "Low realized volatility regime"
            elif cluster_volatility < 0.05 & cluster_volatility > 0.02:
                regime_type = "TRANSITIONAL_MARKET"
                interpretation = "Moderate volatility, transitional regime"
            else:
                regime_type = "VOLATILE_MARKET"
                interpretation = "High volatility regime detected"
        else:
            entropy = -np.sum(
                np.array(membership_dist) * np.log(np.array(membership_dist) + 1e-8)
            )

            if entropy > 0.65:
                regime_type = "TRANSITIONAL_MARKET"
                interpretation = "High regime overlap detected (fuzzy memberships)"
            else:
                regime_type = "STABLE_MARKET"
                interpretation = "Distinct regime structure detected"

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
