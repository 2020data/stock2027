import json
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

# 確保無論從根目錄或 scripts/ 執行皆能正確匯入
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.fetcher import fetch_stock_history
from scripts.comparator import compare_6m_1y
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

    for item in watchlist:
        symbol = item["symbol"]
        name = item["name"]
        group = item.get("group", "未分類")
        modules = item.get("modules", [])
        custom_params = item.get("params", {})

        print(f"Processing {symbol} ({name})...")
        try:
            df = fetch_stock_history(symbol, period=settings.get("history_period", "2y"))
            last_close = float(df["Close"].iloc[-1])
            prev_close = float(df["Close"].iloc[-2])
            daily_chg_pct = ((last_close / prev_close) - 1.0) * 100.0
            last_date = df.index[-1].strftime("%Y-%m-%d")

            comparison = compare_6m_1y(df)

            module_results = []
            for mod_name in modules:
                mod_params = {**settings, **custom_params.get(mod_name, {})}
                module_results.append(run_model(mod_name, df, mod_params))

            # 輸出單股完整明細（含近 1 年收盤序列供前端畫圖）
            df_1y = df.tail(252)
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

    summary_payload = {
        "updated_at": now_str,
        "color_mode": settings.get("color_mode", "TW"),
        "stocks": summary_rows,
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, ensure_ascii=False, indent=2)

    print(f"Done! Summary written to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
