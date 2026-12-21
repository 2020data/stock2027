import json
import math
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path
import pandas as pd

# 確保無論從根目錄或 scripts/ 執行皆能正確匯入
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.fetcher import fetch_stock_history
from scripts.comparator import compare_6m_1y
from scripts.correlation import compute_correlation_matrix
from scripts.models import registry  # noqa: F401 - 確保載入 __init__ 註冊模型
from scripts.models.registry import run_model

CONFIG_PATH = ROOT_DIR / "config" / "stocks.json"
DATA_DIR = ROOT_DIR / "docs" / "data"
DETAILS_DIR = DATA_DIR / "details"
SUMMARY_PATH = DATA_DIR / "summary.json"


def load_previous_summary() -> dict:
    if not SUMMARY_PATH.exists():
        return {}
    try:
        with open(SUMMARY_PATH, "r", encoding="utf-8") as f:
            old = json.load(f)
        return {row["symbol"]: row for row in old.get("stocks", [])}
    except Exception:
        return {}


def _to_num_list(series: pd.Series, digits: int = 2) -> list:
    """將 Series 轉為前端 JSON 安全的數值陣列（NaN / Inf 轉為 None）。"""
    out = []
    for v in series:
        if v is None or pd.isna(v):
            out.append(None)
        else:
            f = float(v)
            out.append(round(f, digits) if math.isfinite(f) else None)
    return out


def build_overlays(df: pd.DataFrame, tail_len: int, custom_params: dict) -> dict:
    """依據各股設定參數在完整歷史資料上計算指標，再對齊近 1 年區間輸出。"""
    close = df["Close"]

    sb_params = custom_params.get("signal_backtest", {})
    fast_ma = int(sb_params.get("fast_ma", 5))
    slow_ma = int(sb_params.get("slow_ma", 20))
    ma_fast = close.rolling(fast_ma).mean().tail(tail_len)
    ma_slow = close.rolling(slow_ma).mean().tail(tail_len)

    bb_params = custom_params.get("bollinger_backtest", {})
    bb_win = int(bb_params.get("window", 20))
    bb_std = float(bb_params.get("num_std", 2.0))
    bb_mid_full = close.rolling(bb_win).mean()
    bb_std_full = close.rolling(bb_win).std()
    bb_upper = (bb_mid_full + bb_std * bb_std_full).tail(tail_len)
    bb_mid = bb_mid_full.tail(tail_len)
    bb_lower = (bb_mid_full - bb_std * bb_std_full).tail(tail_len)

    mc_params = custom_params.get("macd_backtest", {})
    mc_fast = int(mc_params.get("fast", 12))
    mc_slow = int(mc_params.get("slow", 26))
    mc_sig = int(mc_params.get("signal", 9))
    ema_fast = close.ewm(span=mc_fast, adjust=False).mean()
    ema_slow = close.ewm(span=mc_slow, adjust=False).mean()
    dif_full = ema_fast - ema_slow
    dea_full = dif_full.ewm(span=mc_sig, adjust=False).mean()
    hist_full = dif_full - dea_full

    return {
        "ma": {
            "fast_label": f"MA{fast_ma}",
            "slow_label": f"MA{slow_ma}",
            "fast": _to_num_list(ma_fast, 2),
            "slow": _to_num_list(ma_slow, 2),
        },
        "bollinger": {
            "label": f"布林({bb_win}日, {bb_std:g}σ)",
            "upper": _to_num_list(bb_upper, 2),
            "mid": _to_num_list(bb_mid, 2),
            "lower": _to_num_list(bb_lower, 2),
        },
        "macd": {
            "label": f"MACD({mc_fast},{mc_slow},{mc_sig})",
            "dif": _to_num_list(dif_full.tail(tail_len), 3),
            "dea": _to_num_list(dea_full.tail(tail_len), 3),
            "hist": _to_num_list(hist_full.tail(tail_len), 3),
        },
    }


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    DETAILS_DIR.mkdir(parents=True, exist_ok=True)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    settings = config.get("settings", {})
    watchlist = config.get("watchlist", [])
    prev_map = load_previous_summary()

    tz_tw = timezone(timedelta(hours=8))
    now_str = datetime.now(tz_tw).strftime("%Y-%m-%d %H:%M:%S (UTC+8)")

    summary_rows = []
    fetched_map = {}

    for item in watchlist:
        symbol = item["symbol"]
        name = item["name"]
        group = item.get("group", "未分類")
        modules = item.get("modules", [])
        custom_params = item.get("params", {})

        print(f"Processing {symbol} ({name})...")
        try:
            df = fetch_stock_history(symbol, period=settings.get("history_period", "2y"))
            fetched_map[symbol] = {
                "symbol": symbol,
                "name": name,
                "group": group,
                "df": df,
            }

            last_close = float(df["Close"].iloc[-1])
            prev_close = float(df["Close"].iloc[-2])
            daily_chg_pct = ((last_close / prev_close) - 1.0) * 100.0
            last_date = df.index[-1].strftime("%Y-%m-%d")

            comparison = compare_6m_1y(df)

            module_results = []
            for mod_name in modules:
                mod_params = {**settings, **custom_params.get(mod_name, {})}
                module_results.append(run_model(mod_name, df, mod_params))

            df_1y = df.tail(252)
            overlays = build_overlays(df, len(df_1y), custom_params)

            detail_payload = {
                "symbol": symbol,
                "name": name,
                "group": group,
                "last_date": last_date,
                "last_close": round(last_close, 2),
                "daily_chg_pct": round(daily_chg_pct, 2),
                "comparison": comparison,
                "models": module_results,
                "history_1y": {
                    "dates": [d.strftime("%Y-%m-%d") for d in df_1y.index],
                    "closes": [round(float(v), 2) for v in df_1y["Close"]],
                },
                "overlays": overlays,
            }
            with open(DETAILS_DIR / f"{symbol}.json", "w", encoding="utf-8") as f:
                json.dump(detail_payload, f, ensure_ascii=False, indent=2)

            summary_rows.append({
                "symbol": symbol,
                "name": name,
                "group": group,
                "status": "ok",
                "last_date": last_date,
                "last_close": round(last_close, 2),
                "daily_chg_pct": round(daily_chg_pct, 2),
                "comparison": comparison,
                "badges": [m["badge"] for m in module_results],
            })

        except Exception as e:
            print(f"[WARN] {symbol} 更新失敗：{e}")
            if symbol in prev_map:
                fallback = dict(prev_map[symbol])
                fallback["status"] = "stale"
                summary_rows.append(fallback)
            else:
                summary_rows.append({
                    "symbol": symbol,
                    "name": name,
                    "group": group,
                    "status": "error",
                    "error": str(e),
                })

    # 計算跨標的 6M / 1Y 報酬相關係數矩陣
    print("Computing cross-asset correlation matrix (6M / 1Y)...")
    correlation_data = compute_correlation_matrix(fetched_map)

    summary_payload = {
        "updated_at": now_str,
        "color_mode": settings.get("color_mode", "TW"),
        "stocks": summary_rows,
        "correlation": correlation_data,
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print(f"Done! Summary written to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
