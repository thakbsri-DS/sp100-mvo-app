import datetime as dt
import io
import json
import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import ParameterGrid
from xgboost import XGBRegressor

# --- ตั้งค่าหลัก ---
YEARS = 10
MAX_MISSING = 0.005
FIELDS = ["Open", "High", "Low", "Close", "Volume"]
PRICE = ["Open", "High", "Low", "Close"]
RSI_N, ATR_N, MTM_N = 14, 14, 10

FALLBACK = [
    "AAPL", "ABBV", "ABT", "ACN", "ADBE", "AIG", "AMD", "AMGN", "AMT", "AMZN", "AVGO", "AXP", "BA", "BAC",
    "BK", "BKNG", "BLK", "BMY", "BRK-B", "C", "CAT", "CL", "CMCSA", "COF", "COP", "COST", "CRM", "CSCO",
    "CVS", "CVX", "DE", "DHR", "DIS", "DUK", "EMR", "FDX", "GD", "GE", "GILD", "GM", "GOOG", "GOOGL", "GS",
    "HD", "HON", "IBM", "INTC", "INTU", "ISRG", "JNJ", "JPM", "KO", "LIN", "LLY", "LMT", "LOW", "MA", "MCD",
    "MDLZ", "MDT", "MET", "META", "MMM", "MO", "MRK", "MS", "MSFT", "NEE", "NFLX", "NKE", "NVDA", "ORCL",
    "PEP", "PFE", "PG", "PLTR", "PM", "PYPL", "QCOM", "RTX", "SBUX", "SCHW", "SO", "SPG", "T", "TGT", "TMO",
    "TMUS", "TSLA", "TXN", "UBER", "UNH", "UNP", "UPS", "USB", "V", "VZ", "WFC", "WMT", "XOM",
]


def retry(fn, tries=3, wait=10):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            print(f"ครั้งที่ {i + 1} ไม่สำเร็จ: {e}")
            if i < tries - 1:
                time.sleep(wait)
    return None


def get_sp100_tickers():
    try:
        url = "https://en.wikipedia.org/wiki/S%26P_100"
        html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
        tables = pd.read_html(io.StringIO(html))
        comp = next(t for t in tables if {"Symbol", "Name"}.issubset(set(map(str, t.columns))))
        tickers = (
            comp["Symbol"]
            .astype(str)
            .str.strip()
            .str.replace(".", "-", regex=False)
            .drop_duplicates()
            .tolist()
        )
        print(f"ดึงรายชื่อหุ้นจาก Wikipedia สำเร็จ: {len(tickers)} ตัว")
        return tickers
    except Exception as e:
        print(f"ดึงจาก Wikipedia ไม่สำเร็จ ({e}) ใช้รายชื่อสำรองแทน")
        return FALLBACK


def flatten(df):
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
    return df


def clean_frame(df):
    df = flatten(df)
    if not set(FIELDS).issubset(df.columns):
        return None
    df = df[FIELDS].dropna(how="all")
    return df if len(df) else None


def to_monthly(d, end_ts):
    try:
        g = d.resample("ME")
    except ValueError:
        g = d.resample("M")
    m = pd.DataFrame({
        "Open": g["Open"].first(),
        "High": g["High"].max(),
        "Low": g["Low"].min(),
        "Close": g["Close"].last(),
        "Volume": g["Volume"].sum(),
    })
    if len(m) and m.index[-1].to_period("M") == end_ts.to_period("M"):
        m = m.iloc[:-1]
    return m


def lag_features(m):
    o, h, l, c = m["Open"], m["High"], m["Low"], m["Close"]
    f = {}
    cc_ret = np.log(c / c.shift(1))
    for k in range(4):
        f[f"ret_cc_lag{k}"] = cc_ret.shift(k)

    co_ret = np.log(c / o)
    for k in range(4):
        f[f"ret_co_lag{k}"] = co_ret.shift(k)

    ho_ret = np.log(h / o)
    for k in range(3):
        f[f"ret_ho_lag{k}"] = ho_ret.shift(k)

    lo_ret = np.log(l / o)
    for k in range(4):
        f[f"ret_lo_lag{k}"] = lo_ret.shift(k)

    return pd.DataFrame(f, index=m.index)


def tech_indicators(df, rsi_n=14, atr_n=14, mtm_n=10):
    h, l, c = df["High"], df["Low"], df["Close"]
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    mtm = c - c.shift(mtm_n)

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / rsi_n, min_periods=rsi_n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / rsi_n, min_periods=rsi_n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return pd.DataFrame({"TR": tr, "ATR": atr, "MTM": mtm, "RSI": rsi}, index=df.index)


def main():
    end_ts = pd.Timestamp(dt.date.today())
    start_ts = end_ts - pd.DateOffset(years=YEARS)
    print(f"ช่วงข้อมูล: {start_ts.date()} ถึง {end_ts.date()}")

    tickers = get_sp100_tickers()

    idx_raw = retry(lambda: yf.download("^OEX", start=start_ts, end=end_ts, auto_adjust=True, progress=False))
    index_df = clean_frame(idx_raw)
    assert index_df is not None, "ดึงดัชนี ^OEX ไม่สำเร็จ"
    ref_days = index_df.index

    raw = retry(lambda: yf.download(
        tickers, start=start_ts, end=end_ts, interval="1d",
        auto_adjust=True, group_by="ticker", progress=False, threads=True,
    ))
    assert raw is not None, "ดึงราคาหุ้นไม่สำเร็จ"

    top = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()
    kept = {}
    for t in tickers:
        if t not in top:
            continue
        d = clean_frame(raw[t])
        if d is None:
            continue
        d = d.reindex(ref_days)
        if d["Close"].isna().mean() > MAX_MISSING:
            continue
        d[PRICE] = d[PRICE].ffill(limit=3)
        d["Volume"] = d["Volume"].fillna(0)
        if not d[PRICE].isna().any().any():
            kept[t] = d

    print(f"หุ้นที่ข้อมูลครบ: {len(kept)} ตัว")

    # สร้างฟีเจอร์ 19 ตัว
    panel_list = []
    for t, d in kept.items():
        m = to_monthly(d, end_ts)
        feat = pd.concat([lag_features(m), tech_indicators(m, RSI_N, ATR_N, MTM_N)], axis=1)
        feat["Ticker"] = t
        feat["target_next_ret"] = m["Close"].pct_change().shift(-1)
        panel_list.append(feat.rename_axis("Date").reset_index())

    panel = pd.concat(panel_list, ignore_index=True)
    feature_cols = [c for c in panel.columns if c not in ["Date", "Ticker", "target_next_ret"]]
    panel_clean = panel.dropna(subset=feature_cols + ["target_next_ret"]).reset_index(drop=True)

    # แบ่ง 60:20:20 ตามเวลาเพื่อจูน Hyperparameter
    unique_dates = np.sort(panel_clean["Date"].unique())
    n_dates = len(unique_dates)
    val_start = unique_dates[int(n_dates * 0.6)]
    test_start = unique_dates[int(n_dates * 0.8)]

    train_df = panel_clean[panel_clean["Date"] < val_start]
    val_df = panel_clean[(panel_clean["Date"] >= val_start) & (panel_clean["Date"] < test_start)]

    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [2, 3, 4],
        "learning_rate": [0.03, 0.05],
        "min_child_weight": [20, 50],
        "reg_lambda": [5.0, 10.0, 20.0],
    }

    best_rmse = np.inf
    best_params = None
    for params in ParameterGrid(param_grid):
        model = XGBRegressor(
            **params, subsample=0.7, colsample_bytree=0.7, random_state=42, n_jobs=-1
        )
        model.fit(train_df[feature_cols], train_df["target_next_ret"])
        pred_val = model.predict(val_df[feature_cols])
        rmse_val = float(np.sqrt(mean_squared_error(val_df["target_next_ret"], pred_val)))
        if rmse_val < best_rmse:
            best_rmse = rmse_val
            best_params = params

    print(f"Best Params: {best_params} | Val RMSE: {best_rmse:.4f}")

    # เทรนโมเดลสุดท้ายด้วยข้อมูล 100%
    final_model = XGBRegressor(
        **best_params, subsample=0.7, colsample_bytree=0.7, random_state=42, n_jobs=-1
    )
    final_model.fit(panel_clean[feature_cols], panel_clean["target_next_ret"])
    final_model.save_model("xgb_model.json")

    meta = {
        "trained_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "data_start": str(panel_clean["Date"].min().date()),
        "data_end": str(panel_clean["Date"].max().date()),
        "n_rows": int(len(panel_clean)),
        "feature_cols": feature_cols,
        "tickers": sorted(kept.keys()),
        "best_params": best_params,
        "val_rmse": round(best_rmse, 5),
    }
    with open("model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("บันทึกไฟล์ xgb_model.json และ model_meta.json เรียบร้อยแล้ว")


if __name__ == "__main__":
    main()