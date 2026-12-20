import numpy as np
import pandas as pd
from .registry import register_model


@register_model("volatility_mdd")
def analyze_volatility_mdd(df: pd.DataFrame, params: dict) -> dict:
    """風險與回撤模型：年化波動、夏普值與近一年最大回撤。"""
    rf = float(params.get("risk_free_rate", 0.015))
    sub = df.tail(252)["Close"]
    ret = sub.pct_change().dropna()

    ann_ret = float(ret.mean() * 252)
    ann_vol = float(ret.std() * np.sqrt(252))
    sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else 0.0
    mdd = float(((sub / sub.cummax()) - 1.0).min() * 100.0)

    if sharpe >= 1.2:
        badge = {"text": f"夏普優良 {sharpe:.2f}", "tone": "positive"}
    elif sharpe < 0:
        badge = {"text": f"風險報酬偏弱 {sharpe:.2f}", "tone": "negative"}
    else:
        badge = {"text": f"夏普中性 {sharpe:.2f}", "tone": "neutral"}

    return {
        "module": "volatility_mdd",
        "title": "風險與回撤",
        "badge": badge,
        "metrics": {
            "年化報酬(%)": round(ann_ret * 100, 2),
            "年化波動(%)": round(ann_vol * 100, 2),
            "夏普值": round(sharpe, 2),
            "近1年MDD(%)": round(mdd, 2),
        },
    }
