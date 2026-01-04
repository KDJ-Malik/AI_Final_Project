# C:\Users\Dell\OneDrive\Documents\AI\agents\synthesis_agent.py

from .base_agent import BaseAgent

class SynthesisAgent(BaseAgent):
    """
    Optional meta-agent that summarizes agreement/conflict across agents.
    """

    def __init__(self):
        super().__init__("SynthesisAgent", "Synthesizes multi-agent consensus")

    def analyze(self, context: dict) -> dict:
        regime = context["regime"]
        technical = context["technical"]

        consensus = regime["regime_type"]
        conflict = not technical["agrees_with_regime"]

        return {
            "agent": self.name,
            "cluster_id": regime["cluster_id"],
            "final_assessment": consensus,
            "conflict_detected": bool(conflict),
            "confidence": (
                regime["avg_confidence"] * technical["agreement_score"]
            )
        }
