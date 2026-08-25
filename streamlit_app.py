import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from bot.backtest import run_backtest, summarize
from bot.config import StrategyConfig
from bot.indicators import compute_rsi

st.set_page_config(page_title="بوت التداول: نموذج القمة/القاع المزدوج + تباعد RSI", layout="wide")
st.title("📉 بوت اكتشاف نموذج القمة/القاع المزدوج مع تباعد RSI")
st.caption(
    "أداة اكتشاف وباك-تست فقط (لا تنفذ صفقات حقيقية). ارفع بيانات شموع (OHLC) وسيقوم البوت "
    "باكتشاف النموذج، محاكاة الدخول والخروج، وعرض الإحصائيات."
)

# ----------------------------- تحميل البيانات -----------------------------
st.sidebar.header("١. مصدر البيانات")
data_source = st.sidebar.radio("اختر مصدر البيانات", ["رفع ملف CSV", "جلب عبر yfinance"])

df = None
if data_source == "رفع ملف CSV":
    st.sidebar.caption("الأعمدة المطلوبة: time, open, high, low, close (volume اختياري)")
    uploaded = st.sidebar.file_uploader("ملف CSV", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
else:
    symbol = st.sidebar.text_input("الرمز (مثال: BTC-USD أو EURUSD=X أو AAPL)", value="BTC-USD")
    interval = st.sidebar.selectbox("الفريم الزمني", ["15m", "30m", "1h", "4h", "1d"], index=2)
    period = st.sidebar.selectbox("المدة التاريخية", ["7d", "30d", "60d", "180d", "1y", "2y"], index=2)
    if st.sidebar.button("جلب البيانات"):
        try:
            import yfinance as yf
            raw = yf.download(symbol, interval=interval, period=period, progress=False, auto_adjust=True)
            if raw.empty:
                raise ValueError("لم يتم إرجاع أي بيانات (تأكد من صحة الرمز، أو أن Yahoo Finance حدّ عدد الطلبات مؤقتًا - أعد المحاولة بعد دقيقة)")
            raw = raw.reset_index()
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = [str(c[0]).lower() for c in raw.columns]
            else:
                raw.columns = [str(c).lower() for c in raw.columns]
            time_col = "datetime" if "datetime" in raw.columns else "date"
            keep = ["time", "open", "high", "low", "close"] + (["volume"] if "volume" in raw.columns else [])
            df = raw.rename(columns={time_col: "time"})[keep]
            st.session_state["df"] = df
        except Exception as e:
            st.sidebar.error(f"فشل الجلب: {e}")
    if "df" in st.session_state:
        df = st.session_state["df"]

# ----------------------------- إعدادات الاستراتيجية -----------------------------
st.sidebar.header("٢. إعدادات النموذج")
cfg = StrategyConfig()

with st.sidebar.expander("مؤشر RSI", expanded=True):
    cfg.rsi_period = st.number_input("فترة RSI", 2, 100, cfg.rsi_period)
    cfg.rsi_overbought = st.number_input("عتبة ذروة الشراء (نموذج القمة M)", 50.0, 100.0, cfg.rsi_overbought)
    cfg.rsi_oversold = st.number_input("عتبة ذروة البيع (نموذج القاع W)", 0.0, 50.0, cfg.rsi_oversold)

with st.sidebar.expander("اكتشاف القمم/القيعان وقوة الشموع"):
    cfg.swing_lookback = st.number_input("نافذة اكتشاف القمة/القاع (شموع يمين ويسار)", 2, 20, cfg.swing_lookback)
    cfg.strong_body_ratio = st.slider("حد جسم الشمعة القوية (جسم/مدى)", 0.1, 1.0, cfg.strong_body_ratio)
    cfg.strong_leg_min_fraction = st.slider("نسبة الشموع القوية المطلوبة بالساق", 0.1, 1.0, cfg.strong_leg_min_fraction)

with st.sidebar.expander("شروط تطابق النموذج"):
    cfg.peak_tolerance_pct = st.number_input("هامش تساوي القمة/القاع الثاني %", 0.0, 5.0, cfg.peak_tolerance_pct)
    cfg.require_context_filter = st.checkbox("شرط السياق: القمة/القاع الأول أعلى/أدنى من السابق له", cfg.require_context_filter)
    cfg.context_lookback = st.number_input("نافذة البحث عن القمة/القاع السابق (شموع)", 5, 200, cfg.context_lookback)
    cfg.require_close_break = st.checkbox("اعتماد الكسر بإغلاق الشمعة (وليس الفتيل فقط)", cfg.require_close_break)

with st.sidebar.expander("التوقيت"):
    cfg.max_pattern_bars = st.number_input("أقصى عدد شموع لتكوّن النموذج كاملاً", 5, 300, cfg.max_pattern_bars)
    cfg.pending_order_expiry_bars = st.number_input("صلاحية أمر الدخول المعلق (شموع)", 1, 200, cfg.pending_order_expiry_bars)

with st.sidebar.expander("إدارة الصفقة (بوحدة R)"):
    cfg.risk_reward_target = st.number_input("الهدف الجزئي الأول (R)", 0.5, 10.0, cfg.risk_reward_target)
    cfg.partial_close_pct = st.slider("نسبة الإغلاق الجزئي عند الهدف %", 0.0, 100.0, cfg.partial_close_pct)
    cfg.trail_lock_r = st.number_input("قفل الوقف المتحرك بعد الجزئي (R)", 0.5, 10.0, cfg.trail_lock_r)
    cfg.final_close_r = st.number_input("الهدف النهائي لإغلاق الباقي (R)", 0.5, 20.0, cfg.final_close_r)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    required = {"open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"أعمدة ناقصة في البيانات: {missing}")
    if "time" not in df.columns:
        df["time"] = range(len(df))
    else:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.sort_values("time").reset_index(drop=True)
    return df


if df is None:
    st.info("ارفع ملف CSV أو اجلب بيانات عبر yfinance من الشريط الجانبي للبدء.")
    st.stop()

try:
    df = normalize_columns(df)
except ValueError as e:
    st.error(str(e))
    st.stop()

if len(df) < cfg.swing_lookback * 2 + cfg.rsi_period + 10:
    st.warning("عدد الشموع قليل جدًا لاكتشاف النموذج بشكل موثوق. أضف المزيد من البيانات.")

rsi = compute_rsi(df["close"], cfg.rsi_period)
results = run_backtest(df, rsi, cfg)
stats = summarize(results)

# ----------------------------- عرض الإحصائيات -----------------------------
st.subheader("📊 ملخص الأداء")
cols = st.columns(len(stats))
for col, (k, v) in zip(cols, stats.items()):
    col.metric(k, v)

# ----------------------------- الرسم البياني -----------------------------
fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.72, 0.28], vertical_spacing=0.03)

fig.add_trace(go.Candlestick(
    x=df["time"], open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="السعر",
), row=1, col=1)

for res in results:
    sig = res.signal
    color = "crimson" if sig.kind == "double_top" else "seagreen"
    xs = [df["time"].iloc[sig.extreme1.idx], df["time"].iloc[sig.neckline.idx], df["time"].iloc[sig.extreme2.idx]]
    ys = [sig.extreme1.price, sig.neckline.price, sig.extreme2.price]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers+lines", line=dict(color=color, dash="dot"),
                              marker=dict(size=9), name=f"{sig.kind} @ {sig.neckline.idx}",
                              showlegend=False), row=1, col=1)
    if res.status in ("filled_win", "filled_loss"):
        entry_x = df["time"].iloc[res.entry_idx]
        exit_x = df["time"].iloc[res.exit_idx]
        fig.add_trace(go.Scatter(x=[entry_x, exit_x], y=[sig.entry_price, sig.entry_price],
                                  mode="lines", line=dict(color=color, width=2),
                                  showlegend=False), row=1, col=1)

fig.add_trace(go.Scatter(x=df["time"], y=rsi, name="RSI", line=dict(color="royalblue")), row=2, col=1)
fig.add_hline(y=cfg.rsi_overbought, line_dash="dash", line_color="crimson", row=2, col=1)
fig.add_hline(y=cfg.rsi_oversold, line_dash="dash", line_color="seagreen", row=2, col=1)

fig.update_layout(height=750, xaxis_rangeslider_visible=False, legend=dict(orientation="h"))
st.plotly_chart(fig, use_container_width=True)

# ----------------------------- جدول الصفقات -----------------------------
st.subheader("📋 النماذج المكتشفة والصفقات")
rows = []
for res in results:
    sig = res.signal
    rows.append({
        "النوع": "بيع (M)" if sig.kind == "double_top" else "شراء (W)",
        "وقت خط الرقبة": df["time"].iloc[sig.neckline.idx],
        "الدخول": round(sig.entry_price, 5),
        "وقف الخسارة": round(sig.stop_loss, 5),
        "هدف جزئي (R)": cfg.risk_reward_target,
        "قفل بعد الجزئي (R)": cfg.trail_lock_r,
        "هدف نهائي (R)": cfg.final_close_r,
        "الحالة": res.status,
        "R المحقق": round(res.r_realized, 2),
        "ملاحظات": res.notes,
    })

if rows:
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
else:
    st.info("لم يتم اكتشاف أي نموذج مطابق للشروط ضمن البيانات الحالية. جرّب تخفيف الشروط من الشريط الجانبي.")

st.divider()
st.caption(
    "⚠️ هذه الأداة للاكتشاف والباك-تست فقط ولا تنفّذ أوامر حقيقية على أي منصة أو بورصة. "
    "لربطها بالتنفيذ الحي (MT5 / Binance / أي بورصة) يلزم دمج منفصل مع مفاتيح API الخاصة بالمنصة، "
    "ويُفضّل اختبارها جيدًا على حساب تجريبي (Demo) أولاً."
)
