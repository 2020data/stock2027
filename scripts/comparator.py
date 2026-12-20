import numpy as np
import pandas as pd


def _calc_window_metrics(window_df: pd.DataFrame) -> dict:
    """計算單一時間視窗內的報酬、位階百分位、年化波動與最大回撤。"""
    close = window_df["Close"]
    last_price = float(close.iloc[-1])
    start_price = float(close.iloc[0])
    high_price = float(close.max())
    low_price = float(close.min())

    ret_pct = ((last_price / start_price) - 1.0) * 100.0
    if high_price > low_price:
        percentile = ((last_price - low_price) / (high_price - low_price)) * 100.0
    else:
        percentile = 50.0

    daily_ret = close.pct_change().dropna()
    ann_vol_pct = float(daily_ret.std() * np.sqrt(252) * 100.0) if len(daily_ret) > 1 else 0.0

    cum_max = close.cummax()
    drawdown = (close / cum_max) - 1.0
    mdd_pct = float(drawdown.min() * 100.0)
    from_high_pct = ((last_price / high_price) - 1.0) * 100.0

    return {
        "days": int(len(window_df)),
        "start_date": window_df.index[0].strftime("%Y-%m-%d"),
        "high": round(high_price, 2),
        "low": round(low_price, 2),
        "return_pct": round(ret_pct, 2),
        "percentile": round(percentile, 1),
        "ann_vol_pct": round(ann_vol_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "from_high_pct": round(from_high_pct, 2),
    }


def compare_6m_1y(df: pd.DataFrame) -> dict:
    """與過去半年 (6M) 及過去一年 (1Y) 資料進行多維度比對。"""
    last_date = df.index[-1]
    df_6m = df[df.index >= (last_date - pd.DateOffset(months=6))]
    df_1y = df[df.index >= (last_date - pd.DateOffset(years=1))]

    m6 = _calc_window_metrics(df_6m)
    m1y = _calc_window_metrics(df_1y)

    vol_ratio = round(m6["ann_vol_pct"] / m1y["ann_vol_pct"], 2) if m1y["ann_vol_pct"] > 0 else 1.0
    if vol_ratio >= 1.15:
        vol_status = {"label": "波動升溫", "tone": "warning"}
    elif vol_ratio <= 0.85:
        vol_status = {"label": "波動收斂", "tone": "positive"}
    else:
        vol_status = {"label": "波動穩定", "tone": "neutral"}

    return {
        "6M": m6,
        "1Y": m1y,
        "vol_ratio_6m_1y": vol_ratio,
        "vol_status": vol_status,
    }
