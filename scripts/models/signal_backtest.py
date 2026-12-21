import pandas as pd
from .registry import register_model


@register_model("signal_backtest")
def analyze_signal_backtest(df: pd.DataFrame, params: dict) -> dict:
    """均線交叉買賣點偵測與近一年策略收益率回測。"""
    fast = int(params.get("fast_ma", 5))
    slow = int(params.get("slow_ma", 20))
    fee_rate = float(params.get("fee_rate", 0.0))  # 單邊手續費率，預設 0 方便核對價差

    work = df.copy()
    work["fast_ma"] = work["Close"].rolling(fast).mean()
    work["slow_ma"] = work["Close"].rolling(slow).mean()

    # 切出近 1 年（與前端走勢圖區間一致）
    sub = work.tail(252).dropna(subset=["fast_ma", "slow_ma"])
    if len(sub) < 10:
        return {
            "module": "signal_backtest",
            "title": "買賣點與回測",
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

    prev_fast = None
    prev_slow = None

    for dt, row in sub.iterrows():
        date_str = dt.strftime("%Y-%m-%d")
        price = float(row["Close"])
        f_val = float(row["fast_ma"])
        s_val = float(row["slow_ma"])

        if prev_fast is not None and prev_slow is not None:
            # 黃金交叉：買進
            if position == 0 and prev_fast <= prev_slow and f_val > s_val:
                position = 1
                entry_price = price
                entry_date = date_str
                signals.append({"date": date_str, "type": "BUY", "price": round(price, 2)})

            # 死亡交叉：賣出
            elif position == 1 and prev_fast >= prev_slow and f_val < s_val:
                gross_ret = (price / entry_price) - 1.0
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

        prev_fast, prev_slow = f_val, s_val

    # 若期末仍持有部位，以最新收盤價計算未實現損益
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
    badge = {"text": f"策略收益 {total_ret_pct:+.1f}%", "tone": tone}

    return {
        "module": "signal_backtest",
        "title": f"買賣點回測 (MA{fast}/{slow})",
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
