import datetime as dt
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from scipy.optimize import minimize
from xgboost import XGBRegressor

# --- ตั้งค่าหน้าเว็บ ---
st.set_page_config(
    page_title="S&P 100 ML Portfolio Optimizer",
    page_icon="📈",
    layout="wide",
)

FIELDS = ["Open", "High", "Low", "Close", "Volume"]
PRICE = ["Open", "High", "Low", "Close"]
RSI_N, ATR_N, MTM_N = 14, 14, 10
LOOKBACK_COV = 24
MODEL_PATH = Path("xgb_model.json")
META_PATH = Path("model_meta.json")

# --- แบบประเมินความเหมาะสมในการลงทุน TISCO (ส่วนที่ 1 ข้อ 1-10) ---
SINGLE_QUESTIONS = [
    (
        1,
        "1. ปัจจุบันท่านอายุ",
        [
            "ตั้งแต่ 60 ปีขึ้นไป",
            "45–59 ปี",
            "35–44 ปี",
            "น้อยกว่า 35 ปี",
        ],
    ),
    (
        2,
        "2. ภาระทางการเงินและค่าใช้จ่ายประจำ (เช่น ค่าผ่อนบ้าน รถ ส่วนตัว ครอบครัว) คิดเป็นสัดส่วนเท่าใดของรายได้ทั้งหมด",
        [
            "มากกว่าร้อยละ 75 ของรายได้ทั้งหมด",
            "ระหว่างร้อยละ 50 ถึงร้อยละ 75 ของรายได้ทั้งหมด",
            "ตั้งแต่ร้อยละ 25 ถึงร้อยละ 50 ของรายได้ทั้งหมด",
            "น้อยกว่าร้อยละ 25 ของรายได้ทั้งหมด",
        ],
    ),
    (
        3,
        "3. สถานภาพทางการเงินในปัจจุบันของท่านเป็นอย่างไร",
        [
            "มีทรัพย์สินน้อยกว่าหนี้สิน",
            "มีทรัพย์สินเท่ากับหนี้สิน",
            "มีทรัพย์สินมากกว่าหนี้สิน",
            "มีความมั่นใจว่ามีเงินออมหรือเงินลงทุนเพียงพอสำหรับใช้ชีวิตหลังเกษียณอายุแล้ว",
        ],
    ),
    # ข้อ 4 เป็นแบบเลือกได้หลายข้อ (จัดการแยกด้านล่าง)
    (
        5,
        "5. ระยะเวลาที่ท่านคาดว่าจะไม่มีความจำเป็นต้องใช้เงินลงทุนนี้",
        [
            "ไม่เกิน 1 ปี",
            "ตั้งแต่ 1 ปีแต่น้อยกว่า 3 ปี",
            "ตั้งแต่ 3 ถึง 5 ปี",
            "มากกว่า 5 ปี",
        ],
    ),
    (
        6,
        "6. ความสามารถในการรับความเสี่ยงของท่าน คือ",
        [
            "เน้นเงินต้นต้องปลอดภัยและได้รับผลตอบแทนสม่ำเสมอแต่ต่ำได้",
            "เน้นโอกาสได้รับผลตอบแทนที่สม่ำเสมอ แต่อาจเสี่ยงที่จะสูญเสียเงินต้นได้บ้าง",
            "เน้นโอกาสได้รับผลตอบแทนที่สูงขึ้น แต่อาจเสี่ยงที่จะสูญเสียเงินต้นได้มากขึ้น",
            "เน้นผลตอบแทนสูงสุดในระยะยาว แต่อาจเสี่ยงที่จะสูญเสียเงินต้นส่วนใหญ่ได้",
        ],
    ),
    (
        7,
        "7. เมื่อพิจารณารูปแสดงตัวอย่างผลตอบแทนของกลุ่มการลงทุนด้านล่าง ท่านเต็มใจที่จะลงทุนในกลุ่มใดมากที่สุด",
        [
            "กลุ่มการลงทุนที่ 1: กำไรสูงสุด 2.5% และไม่ขาดทุนเลย",
            "กลุ่มการลงทุนที่ 2: กำไรสูงสุด 7% แต่อาจขาดทุนได้ถึง -1%",
            "กลุ่มการลงทุนที่ 3: กำไรสูงสุด 15% แต่อาจขาดทุนได้ถึง -5%",
            "กลุ่มการลงทุนที่ 4: กำไรสูงสุด 25% แต่อาจขาดทุนได้ถึง -15%",
        ],
    ),
    (
        8,
        "8. ถ้าท่านเลือกลงทุนในทรัพย์สินที่มีโอกาสได้รับผลตอบแทนมาก แต่มีโอกาสขาดทุนสูงด้วยเช่นกัน ท่านจะรู้สึกอย่างไร",
        [
            "กังวลและตื่นตระหนกกลัวขาดทุน",
            "ไม่สบายใจแต่พอเข้าใจได้บ้าง",
            "เข้าใจและรับความผันผวนได้ในระดับหนึ่ง",
            "ไม่กังวลกับโอกาสขาดทุนสูง และหวังกับผลตอบแทนที่อาจจะได้รับสูงขึ้น",
        ],
    ),
    (
        9,
        "9. ท่านจะรู้สึกกังวล/รับไม่ได้ เมื่อมูลค่าเงินลงทุนของท่านปรับตัวลดลงในสัดส่วนเท่าใด",
        [
            "5% หรือน้อยกว่า",
            "มากกว่า 5% – 10%",
            "มากกว่า 10% – 20%",
            "มากกว่า 20% ขึ้นไป",
        ],
    ),
    (
        10,
        "10. หากปีที่แล้วท่านลงทุนไป 100,000 บาท ปีนี้มูลค่าเงินลงทุนลดลงเหลือ 85,000 บาท ท่านจะทำอย่างไร",
        [
            "ตกใจ และต้องการขายการลงทุนที่เหลือทิ้ง",
            "กังวลใจ และจะปรับเปลี่ยนการลงทุนบางส่วนไปในทรัพย์สินที่เสี่ยงน้อยลง",
            "อดทนถือต่อไปได้ และรอผลตอบแทนปรับตัวกลับมา",
            "ยังมั่นใจ เพราะเข้าใจว่าต้องลงทุนระยะยาว และจะเพิ่มเงินลงทุนเพื่อเฉลี่ยต้นทุน",
        ],
    ),
]

Q4_OPTIONS = [
    ("เงินฝากธนาคาร", 1),
    ("พันธบัตรรัฐบาล หรือกองทุนรวมพันธบัตรรัฐบาล", 2),
    ("หุ้นกู้ หรือกองทุนรวมตราสารหนี้", 3),
    ("หุ้นสามัญ หรือกองทุนรวมหุ้น หรือสินทรัพย์อื่นที่มีความเสี่ยงสูง", 4),
]


def classify_risk_group(score: int):
    if score < 15:
        return "กลุ่ม 1: เสี่ยงต่ำ (Low)"
    elif score <= 21:
        return "กลุ่ม 2: เสี่ยงปานกลางค่อนข้างต่ำ (Low to Moderate)"
    elif score <= 29:
        return "กลุ่ม 3: เสี่ยงปานกลางค่อนข้างสูง (Moderate to High)"
    elif score <= 36:
        return "กลุ่ม 4: เสี่ยงสูง (High)"
    else:
        return "กลุ่ม 5: เสี่ยงสูงมาก (Very High)"


def score_to_lambda(score: int) -> float:
    # Normalize ผกผัน: คะแนน 10 -> lambda 10.0 | คะแนน 40 -> lambda 0.1
    lam = 10.0 - ((score - 10.0) / 30.0) * 9.9
    return float(np.clip(round(lam, 2), 0.1, 10.0))


def plot_q7_chart():
    fig, ax = plt.subplots(figsize=(5.5, 2.8))
    groups = ["1", "2", "3", "4"]
    gains = [2.5, 7, 15, 25]
    losses = [0, -1, -5, -15]
    x = np.arange(len(groups))

    b_gain = ax.bar(x, gains, width=0.5, color="#facc15", label="Profit (%)")
    b_loss = ax.bar(x, losses, width=0.5, color="#0ea5e9", label="Loss (%)")
    ax.bar_label(b_gain, fmt="%g%%", padding=2, fontsize=8.5)
    for bar, val in zip(b_loss, losses):
        if val < 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val - 1.2,
                f"{val}%",
                ha="center",
                va="top",
                fontsize=8.5,
            )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Portfolio {g}" for g in groups], fontsize=9)
    ax.set_ylim(-21, 31)
    ax.set_ylabel("Return (%)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


# --- ฟังก์ชันโหลดโมเดลและเตรียมข้อมูลตลาด ---
@st.cache_resource
def load_model_and_meta():
    if not MODEL_PATH.exists() or not META_PATH.exists():
        return None, None
    with open(META_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    model = XGBRegressor()
    model.load_model(str(MODEL_PATH))
    return model, meta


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
    m = pd.DataFrame(
        {
            "Open": g["Open"].first(),
            "High": g["High"].max(),
            "Low": g["Low"].min(),
            "Close": g["Close"].last(),
            "Volume": g["Volume"].sum(),
        }
    )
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


@st.cache_data(ttl=86400, show_spinner="กำลังดึงข้อมูลตลาดล่าสุดจาก Yahoo Finance...")
def fetch_latest_market_data(tickers: tuple, feature_cols: tuple):
    end_ts = pd.Timestamp(dt.date.today())
    start_ts = end_ts - pd.DateOffset(years=4)  # เพียงพอสำหรับสร้างฟีเจอร์ + cov 24 เดือน

    idx_raw = yf.download("^OEX", start=start_ts, end=end_ts, auto_adjust=True, progress=False)
    idx_df = clean_frame(idx_raw)
    if idx_df is None:
        raise RuntimeError("ดึงดัชนี ^OEX ไม่สำเร็จ กรุณาลองใหม่อีกครั้ง")
    ref_days = idx_df.index

    # คำนวณค่าเฉลี่ย/ความผันผวนของ ^OEX ย้อนหลัง 24 เดือน
    oex_m = to_monthly(idx_df, end_ts)
    oex_m_ret = oex_m["Close"].pct_change().dropna().tail(LOOKBACK_COV)
    oex_mu = float(oex_m_ret.mean())
    oex_sd = float(oex_m_ret.std())

    raw = yf.download(
        list(tickers),
        start=start_ts,
        end=end_ts,
        interval="1d",
        auto_adjust=True,
        group_by="ticker",
        progress=False,
        threads=True,
    )
    top = set(raw.columns.get_level_values(0)) if isinstance(raw.columns, pd.MultiIndex) else set()

    latest_rows = []
    close_dict = {}
    for t in tickers:
        if t not in top:
            continue
        d = clean_frame(raw[t])
        if d is None:
            continue
        d = d.reindex(ref_days)
        d[PRICE] = d[PRICE].ffill(limit=3)
        d["Volume"] = d["Volume"].fillna(0)
        if d["Close"].isna().mean() > 0.05:
            continue

        m = to_monthly(d, end_ts)
        if len(m) < 18:
            continue
        close_dict[t] = m["Close"]
        feat = pd.concat([lag_features(m), tech_indicators(m, RSI_N, ATR_N, MTM_N)], axis=1)
        valid_feat = feat.dropna(subset=list(feature_cols))
        if len(valid_feat):
            last_row = valid_feat.iloc[-1].copy()
            last_row["Ticker"] = t
            last_row["Date"] = valid_feat.index[-1]
            latest_rows.append(last_row)

    latest_feat_df = pd.DataFrame(latest_rows).reset_index(drop=True)
    monthly_close = pd.DataFrame(close_dict)
    monthly_ret = monthly_close.pct_change().dropna(how="all")
    latest_date = latest_feat_df["Date"].max()
    return latest_feat_df, monthly_ret, latest_date, oex_mu, oex_sd


def optimize_portfolio(mu, cov, risk_aversion_lambda, max_weight=0.15):
    n = len(mu)
    init_w = np.ones(n) / n

    def neg_utility(w):
        port_ret = w @ mu
        port_var = w @ cov @ w
        return -(port_ret - (risk_aversion_lambda / 2.0) * port_var)

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = tuple((0.0, max_weight) for _ in range(n))
    res = minimize(neg_utility, init_w, method="SLSQP", bounds=bounds, constraints=constraints)
    return res.x if res.success else init_w


# --- โหลดโมเดล ---
model, meta = load_model_and_meta()
if model is None or meta is None:
    st.error("ไม่พบไฟล์ `xgb_model.json` หรือ `model_meta.json` กรุณารัน `train.py` ก่อนเปิดแอป")
    st.stop()

feature_cols = meta["feature_cols"]
tickers = meta["tickers"]

# --- ส่วนหัว ---
st.title("📈 ระบบคัดเลือกหุ้นและจัดพอร์ต S&P 100 (XGBoost + MVO)")
st.caption(
    f"โมเดลอัปเดตล่าสุด: **{meta['trained_at']}** | "
    f"ช่วงข้อมูลที่สอน: {meta['data_start']} ถึง {meta['data_end']} | "
    f"หุ้นที่รองรับ: {len(tickers)} ตัว"
)

# --- Sidebar: ตั้งค่าพารามิเตอร์ร่วม + ปุ่มรีเฟรชข้อมูลตลาด ---
with st.sidebar:
    st.header("⚙️ ตั้งค่าพอร์ตโฟลิโอ")
    mode = st.radio(
        "เลือกโหมดกำหนดระดับความเสี่ยง",
        ["ทำแบบสอบถามประเมินความเสี่ยง (TISCO)", "กำหนดค่า λ เอง (Manual)"],
    )

    budget_val = st.number_input(
        "เงินลงทุนทั้งหมด (ใส่ 0 หากต้องการดูเฉพาะ %)",
        min_value=0.0,
        value=100000.0,
        step=10000.0,
    )
    user_budget = budget_val if budget_val > 0 else None

    with st.expander("ตั้งค่าขั้นสูง (Advanced)"):
        top_k = st.slider("จำนวนหุ้นที่คัดเลือก (Top-K)", min_value=5, max_value=30, value=15, step=1)
        max_weight_pct = st.slider("น้ำหนักสูงสุดต่อหุ้น (%)", min_value=10, max_value=40, value=15, step=5)
        max_weight = max_weight_pct / 100.0

    st.divider()
    if st.button("🔄 รีเฟรชข้อมูลตลาดล่าสุด"):
        fetch_latest_market_data.clear()
        st.rerun()
    st.caption("ข้อมูลราคาตลาดจะแคชไว้อัตโนมัติ 24 ชั่วโมง และไม่เทรนโมเดลใหม่บนเว็บ")

# --- รับค่า lambda ตามโหมดที่เลือก ---
user_lambda = None
total_score = None
risk_group_label = None

if mode == "ทำแบบสอบถามประเมินความเสี่ยง (TISCO)":
    st.subheader("📝 แบบประเมินความเหมาะสมในการลงทุน (ส่วนที่ 1 ข้อ 1–10)")
    st.write("ตอบครบทั้ง 10 ข้อเพื่อแปลงคะแนน (10–40) เป็นค่า λ (0.1–10.0) สำหรับจัดพอร์ตหุ้น S&P 100")

    with st.form("suitability_form"):
        answers = {}
        for q_num, q_text, options in SINGLE_QUESTIONS:
            if q_num == 5:
                # แทรกข้อ 4 ก่อนข้อ 5
                st.markdown("**4. ท่านเคยมีประสบการณ์หรือมีความรู้ในการลงทุนในทรัพย์สินกลุ่มใดต่อไปนี้บ้าง (เลือกได้มากกว่า 1 ข้อ)**")
                q4_selected = []
                for opt_label, opt_score in Q4_OPTIONS:
                    if st.checkbox(opt_label, key=f"q4_{opt_score}"):
                        q4_selected.append(opt_score)
                answers[4] = max(q4_selected) if q4_selected else 0
                st.write("")

            if q_num == 7:
                st.markdown(f"**{q_text}**")
                st.pyplot(plot_q7_chart())
                choice = st.radio(
                    "เลือกกลุ่มการลงทุนข้อ 7",
                    options,
                    index=None,
                    label_visibility="collapsed",
                    key="q_7",
                )
            else:
                choice = st.radio(
                    f"**{q_text}**",
                    options,
                    index=None,
                    key=f"q_{q_num}",
                )
            answers[q_num] = (options.index(choice) + 1) if choice is not None else 0
            st.write("")

        submitted = st.form_submit_button("✅ คำนวณคะแนนและจัดพอร์ต", type="primary")

    if submitted:
        missing = [q for q in range(1, 11) if answers.get(q, 0) == 0]
        if missing:
            st.warning(f"กรุณาตอบให้ครบทุกข้อ (ยังไม่ครบข้อ: {', '.join(map(str, missing))})")
        else:
            total_score = sum(answers[q] for q in range(1, 11))
            risk_group_label = classify_risk_group(total_score)
            user_lambda = score_to_lambda(total_score)
            st.session_state["last_result"] = (total_score, risk_group_label, user_lambda)

    if "last_result" in st.session_state:
        total_score, risk_group_label, user_lambda = st.session_state["last_result"]

else:
    st.subheader("🎛️ โหมดกำหนดค่าความเสี่ยง (λ) เอง")
    user_lambda = st.slider(
        "ค่า Risk Aversion (λ) — ค่าน้อย = รับความเสี่ยงสูง / ค่ามาก = เน้นปลอดภัย",
        min_value=0.1,
        max_value=10.0,
        value=3.0,
        step=0.1,
    )
    risk_group_label = (
        "เน้นผลตอบแทนสูง (Aggressive)" if user_lambda < 2.0
        else ("สมดุล (Balanced)" if user_lambda <= 6.0 else "เน้นความนิ่ง (Conservative)")
    )

# --- คำนวณและแสดงผลลัพธ์พอร์ต ---
if user_lambda is not None:
    st.divider()
    try:
        latest_feat_df, monthly_ret, latest_date, oex_mu, oex_sd = fetch_latest_market_data(
            tuple(tickers), tuple(feature_cols)
        )
    except Exception as e:
        st.error(f"เกิดข้อผิดพลาดในการดึงข้อมูลตลาด: {e}")
        st.stop()

    latest_feat_df = latest_feat_df.copy()
    latest_feat_df["pred_next_ret"] = model.predict(latest_feat_df[feature_cols])

    top_candidates = (
        latest_feat_df.sort_values("pred_next_ret", ascending=False)
        .head(top_k)
        .set_index("Ticker")
    )
    selected_tickers = top_candidates.index.tolist()
    mu = top_candidates["pred_next_ret"].values

    hist_ret = monthly_ret.loc[monthly_ret.index <= latest_date, selected_tickers].tail(LOOKBACK_COV)
    cov = hist_ret.cov().fillna(0).values

    weights = optimize_portfolio(mu, cov, risk_aversion_lambda=user_lambda, max_weight=max_weight)
    port_mu = float(weights @ mu)
    port_sd = float(np.sqrt(weights @ cov @ weights))

    # การ์ดสรุปผล
    c1, c2, c3, c4 = st.columns(4)
    if total_score is not None:
        c1.metric("คะแนนแบบประเมิน", f"{total_score} / 40", risk_group_label)
    else:
        c1.metric("โหมดการจัดพอร์ต", "Manual", risk_group_label)
    c2.metric("ค่า λ ที่ใช้งาน", f"{user_lambda:.2f}")
    c3.metric("ผลตอบแทนคาดหวัง / เดือน", f"{port_mu * 100:+.2f}%")
    c4.metric("ความผันผวนคาดหวัง (SD) / เดือน", f"{port_sd * 100:.2f}%")

    if total_score is not None:
        st.info(
            "หมายเหตุ: เกณฑ์กลุ่มความเสี่ยงของแบบประเมิน TISCO อ้างอิงสินทรัพย์หลากหลายประเภท "
            "ในระบบนี้ค่า λ ถูกนำมาใช้จัดสัดส่วนความเสี่ยงเฉพาะภายในกลุ่มหุ้นสามัญ S&P 100 เท่านั้น"
        )

    # ตาราง + กราฟสัดส่วนพอร์ต
    rec_df = pd.DataFrame(
        {
            "Ticker": selected_tickers,
            "Predicted Next Month (%)": mu * 100,
            "Weight (%)": weights * 100,
        }
    )
    if user_budget is not None:
        rec_df["Investment Amount"] = weights * user_budget

    rec_df = rec_df[rec_df["Weight (%)"] > 0.1].sort_values("Weight (%)", ascending=False).reset_index(drop=True)

    st.subheader(f"📊 คำแนะนำพอร์ตโฟลิโอ (ข้อมูลสิ้นเดือนล่าสุด ณ {latest_date.date()})")
    col_tbl, col_bar = st.columns([1.15, 1])

    with col_tbl:
        st.dataframe(rec_df.round(2), use_container_width=True, hide_index=True)

    with col_bar:
        fig_w, ax_w = plt.subplots(figsize=(7, max(3.5, len(rec_df) * 0.38)))
        plot_df = rec_df.sort_values("Weight (%)", ascending=True)
        bars = ax_w.barh(plot_df["Ticker"], plot_df["Weight (%)"], color="#2563eb")
        ax_w.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8.5)
        ax_w.set_title(f"Allocation (lambda={user_lambda:.2f}, Top-{top_k}, Max {max_weight_pct}%)")
        ax_w.set_xlabel("Weight (%)")
        ax_w.set_xlim(0, max(plot_df["Weight (%)"]) * 1.2)
        ax_w.grid(axis="x", alpha=0.3)
        fig_w.tight_layout()
        st.pyplot(fig_w)

    # กราฟคาดการณ์ 1 เดือน และ 12 เดือน
    w_eq = np.ones(len(mu)) / len(mu)
    eq_mu = float(w_eq @ mu)
    eq_sd = float(np.sqrt(w_eq @ cov @ w_eq))

    start_capital = user_budget if (user_budget is not None and user_budget > 1) else 100.0
    unit_label = "Budget" if start_capital != 100.0 else "Start = 100"

    months = np.arange(0, 13)
    path_port = start_capital * (1 + port_mu) ** months
    path_eq = start_capital * (1 + eq_mu) ** months
    path_oex = start_capital * (1 + oex_mu) ** months
    port_upper = start_capital * np.exp((port_mu - 0.5 * port_sd**2) * months + port_sd * np.sqrt(months))
    port_lower = start_capital * np.exp((port_mu - 0.5 * port_sd**2) * months - port_sd * np.sqrt(months))

    fig_fc, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8))
    labels = [f"Your Portfolio\n(λ={user_lambda:.2f})", f"Equal-Weight\n(Top-{top_k})", "S&P 100 (^OEX)\n(Hist. Avg)"]
    x = np.arange(len(labels))
    w_bar = 0.35

    b1 = ax1.bar(x - w_bar / 2, [port_mu * 100, eq_mu * 100, oex_mu * 100], w_bar, label="Expected Return (%/mo)", color="#2563eb")
    b2 = ax1.bar(x + w_bar / 2, [port_sd * 100, eq_sd * 100, oex_sd * 100], w_bar, label="Expected Risk SD (%/mo)", color="#f97316")
    ax1.bar_label(b1, fmt="%+.2f%%", padding=3, fontsize=8)
    ax1.bar_label(b2, fmt="%.2f%%", padding=3, fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_title("1-Month Forecast: Return vs Risk", fontweight="bold")
    ax1.set_ylabel("Percentage (%)")
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.plot(months, path_port, color="#2563eb", linewidth=2.3, marker="o", markersize=4, label=f"Your Portfolio: {path_port[-1]:,.1f}")
    ax2.fill_between(months, port_lower, port_upper, color="#2563eb", alpha=0.14, label="Your Portfolio ±1 SD")
    ax2.plot(months, path_eq, color="#dc2626", linewidth=1.8, linestyle="--", marker="s", markersize=3.5, label=f"Equal-Weight: {path_eq[-1]:,.1f}")
    ax2.plot(months, path_oex, color="#7c3aed", linewidth=1.8, linestyle=":", marker="^", markersize=3.5, label=f"S&P 100 (^OEX): {path_oex[-1]:,.1f}")
    ax2.set_xticks(months)
    ax2.set_xticklabels([f"M{m}" for m in months], fontsize=8)
    ax2.set_title(f"Illustrative 12-Month Projection ({unit_label})", fontweight="bold")
    ax2.set_xlabel("Months Ahead (M0 = Now, M1 = Model Target)")
    ax2.set_ylabel(f"Projected Value ({unit_label})")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8, loc="upper left")

    fig_fc.tight_layout()
    st.pyplot(fig_fc)