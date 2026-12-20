import pandas as pd
from .registry import register_model


@register_model("trend_ma")
def analyze_trend_ma(df: pd.DataFrame, params: dict) -> dict:
    """趨勢動能模型：多週期均線排列與乖離率。"""
    close = df["Close"]
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])
    ma120 = float(close.rolling(120).mean().iloc[-1]) if len(close) >= 120 else ma60
    last = float(close.iloc[-1])

    bias_20 = ((last / ma20) - 1.0) * 100.0

    if last > ma20 > ma60:
        badge = {"text": "均線多頭", "tone": "positive"}
    elif last < ma20 < ma60:
        badge = {"text": "均線空頭", "tone": "negative"}
    else:
        badge = {"text": "均線糾結", "tone": "neutral"}

    return {
        "module": "trend_ma",
        "title": "趨勢動能 (MA)",
        "badge": badge,
        "metrics": {
            "MA20": round(ma20, 2),
            "MA60": round(ma60, 2),
            "MA120": round(ma120, 2),
            "MA20乖離率(%)": round(bias_20, 2),
        },
    }
