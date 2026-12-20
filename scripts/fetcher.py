import pandas as pd
import yfinance as yf


def fetch_stock_history(symbol: str, period: str = "2y") -> pd.DataFrame:
    """抓取指定股票歷史行情，回傳清理後的 DataFrame。"""
    ticker = yf.Ticker(symbol)
    df = ticker.history(period=period, auto_adjust=True)

    if df is None or df.empty:
        raise ValueError(f"無法取得 {symbol} 的行情資料")

    # 移除時區資訊並確保日期遞增排序
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    if len(df) < 30:
        raise ValueError(f"{symbol} 有效交易日數不足（僅 {len(df)} 筆）")

    return df
