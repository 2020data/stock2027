import pandas as pd
from .registry import register_model


@register_model("macd_backtest")
def analyze_macd_backtest(df: pd.DataFrame, params: dict) -> dict:
    """MACD 黃金／死亡交叉買賣點偵測與近一年策略收益率回測。"""
    fast = int(params.get("fast", 12))
    slow = int(params.get("slow", 26))
    signal_span = int(params.get("signal", 9))
    fee_rate = float(params.get("fee_rate", 0.0))

    work = df.copy()
    ema_fast = work["Close"].ewm(span=fast, adjust=False).mean()
    ema_slow = work["Close"].ewm(span=slow, adjust=False).mean()
    work["dif"] = ema_fast - ema_slow
    work["dea"] = work["dif"].ewm(span=signal_span, adjust=False).mean()

    sub = work.tail(252).dropna(subset=["dif", "dea"])
    if len(sub) < 10:
        return {
            "module": "macd_backtest",
            "title": "MACD 回測",
            "badge": {"text": "樣本不足", "tone": "neutral"},
            "metrics": {},
            "signals": [],
            "trades": [],
        }

    position = 0
    entry_price = 0.0
    entry_date = ""
    equity = 1.0
    signals = []
    trades = []

    prev_dif = None
    prev_dea = None

    for dt, row in sub.iterrows():
        date_str = dt.strftime("%Y-%m-%d")
        price = float(row["Close"])
        dif = float(row["dif"])
        dea = float(row["dea"])

        if prev_dif is not None and prev_dea is not None:
            # 黃金交叉：買進
            if position == 0 and prev_dif <= prev_dea and dif > dea:
                position = 1
                entry_price = price
                entry_date = date_str
                signals.append({"date": date_str, "type": "BUY", "price": round(price, 2)})

            # 死亡交叉：賣出
            elif position == 1 and prev_dif >= prev_dea and dif < dea:
                net_ret = ((price * (1 - fee_rate)) / (entry_price * (1 + fee_rate))) - 1.0
                equity *= (1.0 + net_ret)
                signals.append({"date": date_str, "type": "SELL", "price": round(price, 2)})
                trades.append({
                    "buy_date": entry_date,
                    "buy_price": round(entry_price, 2),
                    "sell_date": date_str,
                    "sell_price": round(price, 2),
                    "return_pct": round(net_ret * 100.0, 2),
                    "status": "已實現",
                })
                position = 0

        prev_dif, prev_dea = dif, dea

    last_close = float(sub["Close"].iloc[-1])
    last_date = sub.index[-1].strftime("%Y-%m-%d")
    final_equity = equity

    if position == 1:
        unrealized_ret = ((last_close * (1 - fee_rate)) / (entry_price * (1 + fee_rate))) - 1.0
        final_equity = equity * (1.0 + unrealized_ret)
        trades.append({
            "buy_date": entry_date,
            "buy_price": round(entry_price, 2),
            "sell_date": last_date,
            "sell_price": round(last_close, 2),
            "return_pct": round(unrealized_ret * 100.0, 2),
            "status": "持有中",
        })

    total_ret_pct = (final_equity - 1.0) * 100.0
    buy_hold_pct = ((last_close / float(sub["Close"].iloc[0])) - 1.0) * 100.0
    win_trades = [t for t in trades if t["return_pct"] > 0]
    win_rate = (len(win_trades) / len(trades) * 100.0) if trades else 0.0

    tone = "positive" if total_ret_pct > 0 else ("negative" if total_ret_pct < 0 else "neutral")
    badge = {"text": f"MACD收益 {total_ret_pct:+.1f}%", "tone": tone}

    return {
        "module": "macd_backtest",
        "title": f"MACD 回測 ({fast},{slow},{signal_span})",
        "badge": badge,
        "metrics": {
            "策略最終收益率(%)": round(total_ret_pct, 2),
            "買進持有報酬(%)": round(buy_hold_pct, 2),
            "超額報酬(%)": round(total_ret_pct - buy_hold_pct, 2),
            "交易次數": len(trades),
            "勝率(%)": round(win_rate, 1),
            "目前部位": "持有中" if position == 1 else "空手",
        },
        "signals": signals,
        "trades": trades,
    }
