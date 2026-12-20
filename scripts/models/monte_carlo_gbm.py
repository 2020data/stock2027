import numpy as np
import pandas as pd
from .registry import register_model


@register_model("monte_carlo_gbm")
def analyze_monte_carlo(df: pd.DataFrame, params: dict) -> dict:
    """幾何布朗運動 (GBM) 蒙地卡羅路徑模擬。"""
    days = int(params.get("days", 60))
    sims = int(params.get("simulations", 2000))

    close = df.tail(252)["Close"]
    log_ret = np.log(close / close.shift(1)).dropna()
    mu = float(log_ret.mean())
    sigma = float(log_ret.std())
    s0 = float(close.iloc[-1])

    rng = np.random.default_rng(seed=42)
    dt = 1.0
    drift = (mu - 0.5 * sigma**2) * dt
    shocks = rng.normal(0, 1, size=(days, sims)) * sigma * np.sqrt(dt)
    end_prices = s0 * np.exp(np.sum(drift + shocks, axis=0))

    p10, p50, p90 = np.percentile(end_prices, [10, 50, 90])
    median_chg = ((p50 / s0) - 1.0) * 100.0

    tone = "positive" if median_chg >= 2.0 else ("negative" if median_chg <= -2.0 else "neutral")
    badge = {"text": f"GBM {days}日中位 {median_chg:+.1f}%", "tone": tone}

    return {
        "module": "monte_carlo_gbm",
        "title": f"蒙地卡羅模擬 ({days}日)",
        "badge": badge,
        "metrics": {
            "保守區間 P10": round(float(p10), 2),
            "中位數 P50": round(float(p50), 2),
            "樂觀區間 P90": round(float(p90), 2),
            "中位預期報酬(%)": round(float(median_chg), 2),
        },
    }
