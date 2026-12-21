import math
import pandas as pd


SPOTLIGHT_PAIRS = [
    ("0050.TW", "00679B.TWO", "股債核心對照"),
    ("2330.TW", "00679B.TWO", "權值股 vs 長債"),
    ("0050.TW", "2330.TW", "大盤 vs 權值王"),
]


def _safe_round(val, digits: int = 3):
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return round(f, digits) if math.isfinite(f) else None


def _corr_to_matrix(corr_df: pd.DataFrame, symbols: list[str]) -> list[list]:
    matrix = []
    for r_sym in symbols:
        row = []
        for c_sym in symbols:
            if r_sym == c_sym:
                row.append(1.0)
            else:
                val = corr_df.loc[r_sym, c_sym] if (r_sym in corr_df.index and c_sym in corr_df.columns) else None
                row.append(_safe_round(val, 3))
        matrix.append(row)
    return matrix


def _classify_corr(val: float | None) -> dict:
    if val is None:
        return {"label": "樣本不足", "tone": "neutral"}
    if val >= 0.7:
        return {"label": "高度同向連動", "tone": "negative"}
    if val >= 0.3:
        return {"label": "中度正相關", "tone": "warning"}
    if val > -0.2:
        return {"label": "低相關分散", "tone": "neutral"}
    return {"label": "負相關避險", "tone": "positive"}


def compute_correlation_matrix(fetched_map: dict[str, dict]) -> dict:
    """
    計算觀察清單所有標的在近 6M 與近 1Y 的日報酬 Pearson 相關係數矩陣。
    fetched_map: { symbol: {"symbol": str, "name": str, "group": str, "df": pd.DataFrame} }
    """
    symbols = list(fetched_map.keys())
    if len(symbols) < 2:
        return {
            "available": False,
            "reason": "有效標的少於 2 檔，無法計算相關係數矩陣。",
            "assets": [],
        }

    close_series = {sym: fetched_map[sym]["df"]["Close"] for sym in symbols}
    close_df = pd.DataFrame(close_series).sort_index()

    # 先在完整歷史計算日報酬，再切出 6M 與 1Y，避免視窗首日缺值
    ret_full = close_df.pct_change(fill_method=None)
    end_date = close_df.index.max()

    ret_6m = ret_full[ret_full.index >= (end_date - pd.DateOffset(months=6))].dropna(how="all")
    ret_1y = ret_full[ret_full.index >= (end_date - pd.DateOffset(years=1))].dropna(how="all")

    corr_6m_df = ret_6m.corr(method="pearson", min_periods=20)
    corr_1y_df = ret_1y.corr(method="pearson", min_periods=20)

    mat_6m = _corr_to_matrix(corr_6m_df, symbols)
    mat_1y = _corr_to_matrix(corr_1y_df, symbols)

    # 計算 6M - 1Y 變化量（觀察近期相關性是否升溫或轉負）
    mat_delta = []
    for i in range(len(symbols)):
        row = []
        for j in range(len(symbols)):
            if i == j:
                row.append(0.0)
            else:
                v6, v1 = mat_6m[i][j], mat_1y[i][j]
                row.append(_safe_round(v6 - v1, 3) if (v6 is not None and v1 is not None) else None)
        mat_delta.append(row)

    idx_map = {sym: idx for idx, sym in enumerate(symbols)}

    # 1. 建立焦點配對（特別標出 0050、台積電與元大美債20年）
    spotlight = []
    for sym_a, sym_b, desc in SPOTLIGHT_PAIRS:
        if sym_a in idx_map and sym_b in idx_map:
            ia, ib = idx_map[sym_a], idx_map[sym_b]
            v6 = mat_6m[ia][ib]
            v1 = mat_1y[ia][ib]
            dv = mat_delta[ia][ib]
            spotlight.append({
                "tag": desc,
                "a": sym_a,
                "a_name": fetched_map[sym_a]["name"],
                "b": sym_b,
                "b_name": fetched_map[sym_b]["name"],
                "corr_6m": v6,
                "corr_1y": v1,
                "delta": dv,
                "status_6m": _classify_corr(v6),
                "status_1y": _classify_corr(v1),
            })

    # 2. 找出全清單最高正相關與最低（最佳分散）配對
    pairs = []
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            v6, v1, dv = mat_6m[i][j], mat_1y[i][j], mat_delta[i][j]
            if v6 is None and v1 is None:
                continue
            pairs.append({
                "a": symbols[i],
                "a_name": fetched_map[symbols[i]]["name"],
                "b": symbols[j],
                "b_name": fetched_map[symbols[j]]["name"],
                "corr_6m": v6,
                "corr_1y": v1,
                "delta": dv,
            })

    valid_6m = [p for p in pairs if p["corr_6m"] is not None]
    valid_1y = [p for p in pairs if p["corr_1y"] is not None]

    extremes = {
        "highest_6m": max(valid_6m, key=lambda x: x["corr_6m"]) if valid_6m else None,
        "lowest_6m": min(valid_6m, key=lambda x: x["corr_6m"]) if valid_6m else None,
        "highest_1y": max(valid_1y, key=lambda x: x["corr_1y"]) if valid_1y else None,
        "lowest_1y": min(valid_1y, key=lambda x: x["corr_1y"]) if valid_1y else None,
    }

    assets = [
        {
            "symbol": sym,
            "name": fetched_map[sym]["name"],
            "group": fetched_map[sym]["group"],
        }
        for sym in symbols
    ]

    return {
        "available": True,
        "as_of": end_date.strftime("%Y-%m-%d"),
        "days_6m": int(len(ret_6m)),
        "days_1y": int(len(ret_1y)),
        "assets": assets,
        "matrix_6m": mat_6m,
        "matrix_1y": mat_1y,
        "matrix_delta": mat_delta,
        "spotlight": spotlight,
        "extremes": extremes,
    }
