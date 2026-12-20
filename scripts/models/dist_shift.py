import pandas as pd
from scipy.stats import wasserstein_distance
from .registry import register_model


@register_model("dist_shift")
def analyze_dist_shift(df: pd.DataFrame, params: dict) -> dict:
    """以 Wasserstein 距離比較近期 (60日) 與過去 (前180日) 報酬分佈是否偏移。"""
    ret = df["Close"].pct_change().dropna()
    recent = ret.tail(60)
    baseline = ret.iloc[-240:-60] if len(ret) >= 240 else ret.iloc[:-60]

    if len(baseline) < 30:
        return {
            "module": "dist_shift",
            "title": "報酬分佈偏移",
            "badge": {"text": "樣本不足", "tone": "neutral"},
            "metrics": {},
        }

    w_dist = float(wasserstein_distance(recent, baseline)) * 100.0  # 轉為百分比尺度

    if w_dist >= 0.65:
        badge = {"text": "分佈顯著偏移", "tone": "warning"}
    else:
        badge = {"text": "分佈結構穩定", "tone": "neutral"}

    return {
        "module": "dist_shift",
        "title": "報酬分佈偏移 (OT)",
        "badge": badge,
        "metrics": {
            "Wasserstein距離(bps)": round(w_dist * 100, 1),
            "近60日均報酬(%)": round(float(recent.mean() * 100), 3),
            "基準期均報酬(%)": round(float(baseline.mean() * 100), 3),
        },
    }
