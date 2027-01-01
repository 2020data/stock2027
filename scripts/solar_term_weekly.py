import argparse
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from lunar_python import Lunar

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

CONFIG_PATH = ROOT_DIR / "config" / "stocks.json"
RAW_CSV_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "docs" / "data" / "solar_terms"
INDEX_PATH = OUTPUT_DIR / "index.json"

TERM_MAP = {
    "立春": "立春", "雨水": "雨水", "惊蛰": "驚蟄", "春分": "春分",
    "清明": "清明", "谷雨": "穀雨", "立夏": "立夏", "小满": "小滿",
    "芒种": "芒種", "夏至": "夏至", "小暑": "小暑", "大暑": "大暑",
    "立秋": "立秋", "处暑": "處暑", "白露": "白露", "秋分": "秋分",
    "寒露": "寒露", "霜降": "霜降", "立冬": "立冬", "小雪": "小雪",
    "大雪": "大雪", "冬至": "冬至", "小寒": "小寒", "大寒": "大寒",
}

TERM_ORDER = [
    "立春", "雨水", "驚蟄", "春分", "清明", "穀雨",
    "立夏", "小滿", "芒種", "夏至", "小暑", "大暑",
    "立秋", "處暑", "白露", "秋分", "寒露", "霜降",
    "立冬", "小雪", "大雪", "冬至", "小寒", "大寒",
]
TERM_RANK = {name: i + 1 for i, name in enumerate(TERM_ORDER)}

DETAIL_COLS = [
    "節氣序", "年份", "節氣", "週次序", "週次",
    "起始日", "結束日", "交易日數", "期初基準價", "期末收盤價", "漲跌幅(%)",
]
SUMMARY_COLS = [
    "節氣序", "節氣", "週次序", "週次", "樣本數", "平均交易日數",
    "平均漲跌幅", "中位數", "上漲勝率", "最大漲幅", "最大跌幅", "標準差",
]


def sanitize_for_json(obj):
    """遞迴清理 NaN / Inf / NumPy 型別，確保符合標準 JSON。"""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if pd.isna(obj):
        return None
    return obj


def build_solar_term_timeline(start_year: int, end_year: int) -> pd.DataFrame:
    """利用 lunar-python 建立涵蓋邊界的二十四節氣時間表（以公曆日期切分）。"""
    seen = set()
    rows = []
    for y in range(start_year - 1, end_year + 2):
        table = Lunar.fromYmd(y, 6, 1).getJieQiTable()
        for k, tw_name in TERM_MAP.items():
            solar = table.get(k)
            if solar is None:
                continue
            ymd = solar.toYmd()
            key = (ymd, tw_name)
            if key not in seen:
                seen.add(key)
                rows.append((pd.Timestamp(ymd), tw_name))

    rows.sort(key=lambda x: x[0])
    return pd.DataFrame(rows, columns=["term_start", "term_name"])


def load_from_csv(csv_path: Path) -> pd.DataFrame:
    """讀取本地 CSV（支援 UTF-8/BOM，自動辨識常見中英文欄名）。"""
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    date_col = next((c for c in ["Date", "date", "日期"] if c in df.columns), None)
    close_col = next((c for c in ["Adj Close", "Close", "close", "收盤價"] if c in df.columns), None)
    if not date_col or not close_col:
        raise ValueError(f"{csv_path.name} 找不到日期或收盤價欄位：{list(df.columns)}")
    out = pd.DataFrame({
        "Date": pd.to_datetime(df[date_col], errors="coerce"),
        "Close": pd.to_numeric(df[close_col], errors="coerce"),
    }).dropna().set_index("Date").sort_index()
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out


def calc_solar_term_weekly(df: pd.DataFrame, week_mode: str = "term") -> tuple[pd.DataFrame, pd.DataFrame]:
    """計算指定切週模式的歷年每週明細與跨年度彙整表。"""
    work = df[["Close"]].copy().sort_index()
    work.index = pd.to_datetime(work.index).tz_localize(None)
    work["prev_close"] = work["Close"].shift(1)

    if len(work) < 2:
        return pd.DataFrame(columns=DETAIL_COLS), pd.DataFrame(columns=SUMMARY_COLS)

    terms_df = build_solar_term_timeline(int(work.index.min().year), int(work.index.max().year))
    term_dates = terms_df["term_start"].to_numpy().astype("datetime64[ns]")
    term_names = terms_df["term_name"].to_numpy()
    idx_dates = work.index.to_numpy().astype("datetime64[ns]")

    idx = np.searchsorted(term_dates, idx_dates, side="right") - 1
    valid_mask = (idx >= 0) & (idx < len(term_dates) - 1)
    work = work[valid_mask].copy()
    idx = idx[valid_mask]

    if work.empty:
        return pd.DataFrame(columns=DETAIL_COLS), pd.DataFrame(columns=SUMMARY_COLS)

    work["term_start"] = pd.to_datetime(term_dates[idx])
    work["term_name"] = term_names[idx]
    work["term_year"] = work["term_start"].dt.year

    if week_mode == "term":
        day_offset = (work.index - work["term_start"]).dt.days
        work["week_num"] = (day_offset // 7) + 1
        work["week_label"] = "W" + work["week_num"].astype(str)
        group_cols = ["term_year", "term_name", "week_num", "week_label"]
    elif week_mode == "iso":
        iso = work.index.isocalendar()
        work["iso_year"] = iso.year.astype(int)
        work["iso_week"] = iso.week.astype(int)
        # 以該自然週首個交易日所屬節氣歸類
        first_term = work.groupby(["iso_year", "iso_week"])[["term_year", "term_name"]].transform("first")
        work["term_year"] = first_term["term_year"]
        work["term_name"] = first_term["term_name"]
        work["week_num"] = 0
        work["week_label"] = work["iso_year"].astype(str) + "-W" + work["iso_week"].astype(str).str.zfill(2)
        group_cols = ["iso_year", "iso_week", "term_year", "term_name", "week_num", "week_label"]
    else:
        raise ValueError("week_mode 僅支援 'term' 或 'iso'")

    detail_rows = []
    for _, grp in work.groupby(group_cols, sort=True):
        base_close = grp["prev_close"].iloc[0]
        end_close = grp["Close"].iloc[-1]
        if pd.isna(base_close) or float(base_close) == 0.0:
            continue
        ret_pct = (float(end_close) / float(base_close) - 1.0) * 100.0
        term_year = int(grp["term_year"].iloc[0])
        term_name = str(grp["term_name"].iloc[0])
        week_num = int(grp["week_num"].iloc[0])
        week_label = str(grp["week_label"].iloc[0])
        detail_rows.append({
            "節氣序": TERM_RANK[term_name],
            "年份": term_year,
            "節氣": term_name,
            "週次序": week_num,
            "週次": week_label,
            "起始日": grp.index[0].strftime("%Y-%m-%d"),
            "結束日": grp.index[-1].strftime("%Y-%m-%d"),
            "交易日數": int(len(grp)),
            "期初基準價": round(float(base_close), 2),
            "期末收盤價": round(float(end_close), 2),
            "漲跌幅(%)": round(float(ret_pct), 2),
        })

    if not detail_rows:
        return pd.DataFrame(columns=DETAIL_COLS), pd.DataFrame(columns=SUMMARY_COLS)

    detail_df = (
        pd.DataFrame(detail_rows, columns=DETAIL_COLS)
        .sort_values(["年份", "節氣序", "週次序", "起始日"])
        .reset_index(drop=True)
    )

    agg_keys = ["節氣序", "節氣", "週次序", "週次"] if week_mode == "term" else ["節氣序", "節氣"]
    summary_df = (
        detail_df.groupby(agg_keys, as_index=False)
        .agg(
            樣本數=("漲跌幅(%)", "count"),
            平均交易日數=("交易日數", "mean"),
            平均漲跌幅=("漲跌幅(%)", "mean"),
            中位數=("漲跌幅(%)", "median"),
            上漲勝率=("漲跌幅(%)", lambda s: (s > 0).mean() * 100.0),
            最大漲幅=("漲跌幅(%)", "max"),
            最大跌幅=("漲跌幅(%)", "min"),
            標準差=("漲跌幅(%)", "std"),
        )
        .sort_values(agg_keys)
        .reset_index(drop=True)
    )
    if week_mode == "iso":
        summary_df["週次序"] = 0
        summary_df["週次"] = "自然週彙整"
        summary_df = summary_df[SUMMARY_COLS]

    for col in ["平均交易日數", "平均漲跌幅", "中位數", "上漲勝率", "最大漲幅", "最大跌幅", "標準差"]:
        summary_df[col] = summary_df[col].round(2)

    return detail_df, summary_df


def pick_highlight(summary_rows: list[dict], is_term_mode: bool) -> dict:
    """挑選最強／最弱節氣週（過濾樣本 < 3 或平均交易日 < 2 的殘週，避免極端雜訊）。"""
    candidates = [
        r for r in summary_rows
        if (r.get("樣本數") or 0) >= 3
        and (not is_term_mode or (r.get("平均交易日數") or 0) >= 2.0)
        and r.get("平均漲跌幅") is not None
    ]
    if not candidates:
        candidates = [
            r for r in summary_rows
            if (r.get("樣本數") or 0) >= 1 and r.get("平均漲跌幅") is not None
        ]
    if not candidates:
        return {"best": None, "worst": None}

    def _fmt(r: dict) -> dict:
        label = f"{r['節氣']} {r['週次']}" if is_term_mode else r["節氣"]
        return {
            "label": label,
            "avg_ret": r["平均漲跌幅"],
            "median_ret": r["中位數"],
            "win_rate": r["上漲勝率"],
            "samples": r["樣本數"],
            "avg_days": r["平均交易日數"],
        }

    best = max(candidates, key=lambda x: x["平均漲跌幅"])
    worst = min(candidates, key=lambda x: x["平均漲跌幅"])
    return {"best": _fmt(best), "worst": _fmt(worst)}


def load_previous_index() -> dict:
    if not INDEX_PATH.exists():
        return {}
    try:
        with open(INDEX_PATH, "r", encoding="utf-8") as f:
            old = json.load(f)
        return {row["symbol"]: row for row in old.get("stocks", [])}
    except Exception:
        return {}


def main():
    parser = argparse.ArgumentParser(description="自動計算觀察清單二十四節氣歷年每週漲跌幅")
    parser.add_argument(
        "--source",
        choices=["auto", "yfinance", "csv-dir", "csv"],
        default="auto",
        help="auto=優先讀 data/raw/{symbol}.csv，否則以 yfinance 抓取",
    )
    parser.add_argument("--symbol", type=str, default="", help="僅跑單一標的（空白則跑全部）")
    parser.add_argument("--period", type=str, default="", help="覆蓋預設抓取期間（如 5y / 10y / max）")
    parser.add_argument("--csv", type=str, default="", help="--source csv 時指定檔案路徑")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prev_map = load_previous_index()

    settings = {}
    watchlist = []
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        settings = cfg.get("settings", {})
        watchlist = cfg.get("watchlist", [])

    period = args.period or settings.get("solar_term_period", "10y")
    default_mode = settings.get("solar_term_week_mode", "term")
    if default_mode not in ("term", "iso"):
        default_mode = "term"

    tz_tw = timezone(timedelta(hours=8))
    now_str = datetime.now(tz_tw).strftime("%Y-%m-%d %H:%M:%S (UTC+8)")

    if args.source == "csv":
        if not args.csv:
            raise ValueError("使用 --source csv 時請提供 --csv 路徑")
        csv_path = Path(args.csv)
        targets = [{"symbol": csv_path.stem, "name": csv_path.stem, "group": "本地CSV", "csv": csv_path}]
    else:
        if args.symbol:
            matched = [x for x in watchlist if x["symbol"] == args.symbol]
            targets = matched if matched else [{"symbol": args.symbol, "name": args.symbol, "group": "自訂標的"}]
        else:
            targets = watchlist

    index_rows = []
    for item in targets:
        symbol = item["symbol"]
        name = item.get("name", symbol)
        group = item.get("group", "未分類")
        print(f"Processing solar terms for {symbol} ({name})...")

        try:
            local_csv = item.get("csv") or (RAW_CSV_DIR / f"{symbol}.csv")
            if args.source == "csv":
                df = load_from_csv(Path(local_csv))
                data_origin = f"CSV ({Path(local_csv).name})"
            elif args.source == "csv-dir":
                if not Path(local_csv).exists():
                    raise FileNotFoundError(f"找不到 {local_csv}")
                df = load_from_csv(Path(local_csv))
                data_origin = f"CSV ({Path(local_csv).name})"
            elif args.source == "auto" and Path(local_csv).exists():
                df = load_from_csv(Path(local_csv))
                data_origin = f"CSV ({Path(local_csv).name})"
            else:
                from scripts.fetcher import fetch_stock_history
                df = fetch_stock_history(symbol, period=period)
                data_origin = f"yfinance ({period})"

            term_detail, term_summary = calc_solar_term_weekly(df, week_mode="term")
            iso_detail, iso_summary = calc_solar_term_weekly(df, week_mode="iso")

            if term_detail.empty:
                raise ValueError("有效節氣週資料為空")

            start_date = df.index.min().strftime("%Y-%m-%d")
            end_date = df.index.max().strftime("%Y-%m-%d")
            trading_days = int(len(df))
            years_list = sorted(int(y) for y in term_detail["年份"].unique())

            # 輸出 UTF-8-BOM CSV 供 Excel 下載檢視
            term_detail.drop(columns=["週次序"]).to_csv(
                OUTPUT_DIR / f"{symbol}_detail.csv", index=False, encoding="utf-8-sig"
            )
            term_summary.drop(columns=["週次序"]).to_csv(
                OUTPUT_DIR / f"{symbol}_summary.csv", index=False, encoding="utf-8-sig"
            )
            pivot_df = (
                term_detail.pivot_table(
                    index=["節氣序", "節氣", "週次序", "週次"],
                    columns="年份",
                    values="漲跌幅(%)",
                    aggfunc="mean",
                )
                .round(2)
                .reset_index()
                .sort_values(["節氣序", "週次序"])
                .drop(columns=["週次序"])
            )
            pivot_df.to_csv(OUTPUT_DIR / f"{symbol}_matrix.csv", index=False, encoding="utf-8-sig")

            term_summary_rows = sanitize_for_json(term_summary.to_dict(orient="records"))
            iso_summary_rows = sanitize_for_json(iso_summary.to_dict(orient="records"))
            term_detail_rows = sanitize_for_json(term_detail.to_dict(orient="records"))
            iso_detail_rows = sanitize_for_json(iso_detail.to_dict(orient="records"))

            payload = sanitize_for_json({
                "symbol": symbol,
                "name": name,
                "group": group,
                "updated_at": now_str,
                "data_origin": data_origin,
                "start_date": start_date,
                "end_date": end_date,
                "trading_days": trading_days,
                "years": years_list,
                "modes": {
                    "term": {
                        "label": "節氣起算週 (W1/W2/W3)",
                        "summary": term_summary_rows,
                        "detail": term_detail_rows,
                        "highlights": pick_highlight(term_summary_rows, is_term_mode=True),
                    },
                    "iso": {
                        "label": "自然週 (週一～週五)",
                        "summary": iso_summary_rows,
                        "detail": iso_detail_rows,
                        "highlights": pick_highlight(iso_summary_rows, is_term_mode=False),
                    },
                },
            })

            with open(OUTPUT_DIR / f"{symbol}.json", "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

            last_row = term_detail_rows[-1]
            highlights_term = payload["modes"]["term"]["highlights"]
            index_rows.append(sanitize_for_json({
                "symbol": symbol,
                "name": name,
                "group": group,
                "status": "ok",
                "data_origin": data_origin,
                "start_date": start_date,
                "end_date": end_date,
                "year_count": len(years_list),
                "trading_days": trading_days,
                "latest_term": {
                    "year": last_row["年份"],
                    "term": last_row["節氣"],
                    "week": last_row["週次"],
                    "start": last_row["起始日"],
                    "end": last_row["結束日"],
                    "days": last_row["交易日數"],
                    "ret": last_row["漲跌幅(%)"],
                },
                "best_term": highlights_term["best"],
                "worst_term": highlights_term["worst"],
            }))
            print(f"  -> OK: {len(years_list)} years, {len(term_detail_rows)} term-week rows")

        except Exception as e:
            print(f"[WARN] {symbol} 節氣分析失敗：{e}")
            if symbol in prev_map and (OUTPUT_DIR / f"{symbol}.json").exists():
                fallback = dict(prev_map[symbol])
                fallback["status"] = "stale"
                fallback["error"] = str(e)
                index_rows.append(fallback)
            else:
                index_rows.append({
                    "symbol": symbol,
                    "name": name,
                    "group": group,
                    "status": "error",
                    "error": str(e),
                })

    index_payload = sanitize_for_json({
        "updated_at": now_str,
        "default_mode": default_mode,
        "period": period,
        "stocks": index_rows,
    })
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(index_payload, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"Done! Solar term index written to {INDEX_PATH}")


if __name__ == "__main__":
    main()
