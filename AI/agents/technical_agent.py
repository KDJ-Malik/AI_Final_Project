# C:\Users\Dell\OneDrive\Documents\AI\agents\technical_agent.py
import yfinance as yf
import numpy as np
from .base_agent import BaseAgent

class TechnicalAgent(BaseAgent):
    """
    Validates regime hypotheses using fresh market data from yfinance.
    """

    def __init__(self):
        super().__init__("Market Validator", "Validates regimes using technical indicators")

    def analyze(self, context: dict) -> dict:
        regime = context["regime"]
        ticker = context["ticker"]
        lookback_days = context.get("lookback_days", 90)

        data = yf.download(ticker, period=f"{lookback_days}d", progress=False)

        if data.empty:
            return {
                "agent": self.name,
                "ticker": ticker,
                "error": "No market data available"
            }

        returns = data["Close"].pct_change().dropna()
        volatility = float(returns.std())
        price_change = float((data["Close"].iloc[-1] / data["Close"].iloc[0]) - 1)

        agrees = (
            volatility < 0.15 if regime["regime_type"] == "CALM_MARKET"
            else volatility >= 0.15
        )

        agreement_score = 0.8 if agrees else 0.3
        rolling_vol = returns.rolling(10).std()
        return {
            "agent": self.name,
            "ticker": ticker,
            "current_volatility": volatility,
            "price_change_pct": price_change * 100,
            "agrees_with_regime": bool(agrees),
            "agreement_score": agreement_score,
            "suggests_discussion": bool(not agrees),
            "reason": f"Volatility {volatility:.2%} vs {regime['regime_type']}",
            "price_data": data[["Close"]],
            "rolling_volatility": rolling_vol
        }
