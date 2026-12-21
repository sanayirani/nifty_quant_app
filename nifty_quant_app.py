import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from arch import arch_model
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import IterationLimitWarning
import streamlit as st
import plotly.graph_objects as go

warnings.simplefilter("ignore", IterationLimitWarning)

st.set_page_config(page_title="NIFTY GJR-GARCH-QR Terminal", layout="centered", initial_sidebar_state="collapsed")

CSS = """
<style>
.stApp { background-color: #f8fafc; color: #0f172a; }
.block-container { padding-top: 0.8rem; padding-bottom: 1.5rem; padding-left: 0.9rem; padding-right: 0.9rem; max-width: 520px; }
.term-title { font-size: 1.40rem; font-weight: 800; color: #0f172a; margin-bottom: 0.35rem; }
.meta-line { font-size: 0.80rem; color: #475569; margin-top: 0.35rem; margin-bottom: 0.75rem; }
.banner-standby { background-color: #dbeafe; color: #1e40af; padding: 0.85rem; border-radius: 10px; text-align: center; font-weight: 800; font-size: 0.90rem; margin-bottom: 0.8rem; border: 1px solid #bfdbfe; }
.banner-call { background-color: #dcfce7; color: #166534; padding: 0.85rem; border-radius: 10px; text-align: center; font-weight: 800; font-size: 0.90rem; margin-bottom: 0.8rem; border: 1px solid #bbf7d0; }
.banner-put { background-color: #fee2e2; color: #991b1b; padding: 0.85rem; border-radius: 10px; text-align: center; font-weight: 800; font-size: 0.90rem; margin-bottom: 0.8rem; border: 1px solid #fecaca; }
.state-card { background-color: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 0.85rem 1rem; margin-bottom: 0.75rem; }
.card-hdr-neutral { font-weight: 800; font-size: 0.84rem; color: #334155; margin-bottom: 0.3rem; }
.card-hdr-ce { font-weight: 800; font-size: 0.88rem; color: #059669; margin-bottom: 0.35rem; }
.card-hdr-pe { font-weight: 800; font-size: 0.88rem; color: #dc2626; margin-bottom: 0.35rem; }
.mono-block { font-family: monospace; font-size: 0.81rem; line-height: 1.55; color: #1e293b; }
.strike-tag { display: inline-block; margin-top: 0.35rem; font-family: monospace; font-size: 0.84rem; font-weight: 700; color: #0f172a; border-bottom: 1.5px solid #94a3b8; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

@st.cache_data(ttl=300, show_spinner="Calibrating GJR-GARCH-QR + CQR Engine...")
def run_quant_backend():
    nifty_60m = yf.download("^NSEI", period="60d", interval="60m", auto_adjust=True, progress=False)
    nifty_5m = yf.download("^NSEI", period="2d", interval="5m", auto_adjust=True, progress=False)
    vix_df = yf.download("^INDIAVIX", period="15d", interval="1d", auto_adjust=True, progress=False)

    for d in (nifty_60m, nifty_5m, vix_df):
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)

    nifty_60m.index = nifty_60m.index.tz_convert("Asia/Kolkata")
    nifty_5m.index = nifty_5m.index.tz_convert("Asia/Kolkata")

    nifty_60m["date"] = nifty_60m.index.date
    nifty_60m["hour"] = nifty_60m.index.hour
    nifty_60m["log_ret"] = np.log(nifty_60m["Close"] / nifty_60m["Close"].shift(1)) * 100.0
    nifty_60m["is_open_bar"] = nifty_60m["date"] != nifty_60m["date"].shift(1)
    nifty_60m["intraday_ret"] = np.where(nifty_60m["is_open_bar"], np.nan, nifty_60m["log_ret"])
    nifty_60m = nifty_60m.dropna(subset=["log_ret"]).copy()

    feed_spot = float(nifty_5m["Close"].iloc[-1]) if len(nifty_5m) > 0 else float(nifty_60m["Close"].iloc[-1])
    hour_close = float(nifty_60m["Close"].iloc[-1])
    last_ts = nifty_5m.index[-1].strftime("%Y-%m-%d %H:%M") if len(nifty_5m) > 0 else nifty_60m.index[-1].strftime("%Y-%m-%d %H:%M")
    india_vix = float(vix_df["Close"].dropna().iloc[-1])
    vix_5d_avg = float(vix_df["Close"].dropna().iloc[-5:].mean())

    curr_hr = nifty_5m.index[-1].hour if len(nifty_5m) > 0 else 10
    target_hr = int(np.clip(curr_hr if curr_hr >= 10 else 10, 10, 15))

    s_intra = nifty_60m["intraday_ret"].fillna(0.0) * 10.0
    g_fit = arch_model(s_intra, vol="Garch", p=1, o=1, q=1, dist="t").fit(disp="off")

    nifty_60m["g_vol"] = g_fit.conditional_volatility / 10.0
    nifty_60m["neg"] = (nifty_60m["log_ret"] < 0).astype(int)
    nifty_60m["nxt_hr"] = nifty_60m["hour"].shift(-1)
    nifty_60m["nxt_open"] = nifty_60m["is_open_bar"].shift(-1, fill_value=True)
    nifty_60m["tgt"] = nifty_60m["log_ret"].shift(-1)

    train_intra = nifty_60m.loc[~nifty_60m["nxt_open"]].dropna(subset=["tgt", "g_vol", "nxt_hr"]).copy()
    train_intra["nxt_hr"] = train_intra["nxt_hr"].astype(int)

    next_g_vol = np.sqrt(g_fit.forecast(horizon=1).variance.iloc[-1, 0]) / 10.0
    x_live = pd.DataFrame({
        "g_vol": [next_g_vol],
        "neg": [int(nifty_60m["log_ret"].iloc[-1] < 0)],
        "nxt_hr": [target_hr],
    })

    fit_intra = train_intra.iloc[:-50]
    cal_50 = train_intra.iloc[-50:]
    fml = "tgt ~ g_vol + g_vol:neg + C(nxt_hr)"

    m90_lo = smf.quantreg(fml, fit_intra).fit(q=0.05, max_iter=1000)
    m90_hi = smf.quantreg(fml, fit_intra).fit(q=0.95, max_iter=1000)
    recent_breaches = ((cal_50["tgt"].iloc[-10:] < m90_lo.predict(cal_50.iloc[-10:])) |
                       (cal_50["tgt"].iloc[-10:] > m90_hi.predict(cal_50.iloc[-10:]))).sum()

    shock_mode = (recent_breaches >= 2) or (india_vix > vix_5d_avg * 1.15)
    cal_window = 15 if shock_mode else 50
    cal_slice = train_intra.iloc[-cal_window:]

    raw_lo_ret, raw_hi_ret = [], []
    tiers = [("50%", 0.50), ("68%", 0.32), ("90%", 0.10), ("95%", 0.05)]
    for _, alpha in tiers:
        m_lo = smf.quantreg(fml, fit_intra).fit(q=alpha / 2.0, max_iter=1000)
        m_hi = smf.quantreg(fml, fit_intra).fit(q=1.0 - alpha / 2.0, max_iter=1000)
        cal_err = np.maximum(m_lo.predict(cal_slice) - cal_slice["tgt"],
                             cal_slice["tgt"] - m_hi.predict(cal_slice))
        c_adj = float(np.quantile(cal_err, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / len(cal_err)))))
        raw_lo_ret.append(float(m_lo.predict(x_live).iloc[0]) - c_adj)
        raw_hi_ret.append(float(m_hi.predict(x_live).iloc[0]) + c_adj)

    locked_lo_ret = np.minimum.accumulate(raw_lo_ret)
    locked_hi_ret = np.maximum.accumulate(raw_hi_ret)
    ret_bands = {lbl: (lo_r, hi_r) for (lbl, _), lo_r, hi_r in zip(tiers, locked_lo_ret, locked_hi_ret)}

    return {
        "feed_spot": feed_spot,
        "hour_close": hour_close,
        "last_ts": last_ts,
        "vix": india_vix,
        "g_vol": next_g_vol,
        "target_hr": target_hr,
        "shock_mode": shock_mode,
        "cal_window": cal_window,
        "ret_bands": ret_bands,
        "chart_5m": nifty_5m.iloc[-40:].copy(),
    }
st.markdown('<div class="term-title">GJR-GARCH-QR Mobile Terminal</div>', unsafe_allow_html=True)

manual_spot = st.number_input("Hourly Close / Live NIFTY Spot (0 = Auto Feed)", min_value=0.0, value=0.0, step=5.0, format="%.2f")

if st.button("Refresh Data", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

res = run_quant_backend()
anchor_spot = manual_spot if manual_spot > 0 else res["hour_close"]
live_spot = manual_spot if manual_spot > 0 else res["feed_spot"]

bands = {
    lbl: (anchor_spot * np.exp(lo_r / 100.0), anchor_spot * np.exp(hi_r / 100.0))
    for lbl, (lo_r, hi_r) in res["ret_bands"].items()
}

vix_90_pts = 2.0 * 1.645 * ((res["vix"] / np.sqrt(252.0 * 6.25)) / 100.0) * anchor_spot
mod_90_pts = bands["90%"][1] - bands["90%"][0]
vrp_pts = vix_90_pts - mod_90_pts
vrp_short = "SCALP BIAS" if vrp_pts > 25 else "RUNNER BIAS"

ce_strike = int(round(bands["50%"][1] / 50.0) * 50)
pe_strike = int(round(bands["50%"][0] / 50.0) * 50)

st.markdown(f'<div class="meta-line">Last Feed: {res["last_ts"]} ({live_spot:.2f}) | VIX: {res["vix"]:.2f} | VRP: {vrp_pts:+.0f} pts</div>', unsafe_allow_html=True)

if live_spot > bands["50%"][1]:
    st.markdown(f'<div class="banner-call">CALL BREAKOUT ACTIVE - SPOT ABOVE {bands["50%"][1]:.1f} (GATE: {bands["68%"][1]:.1f})</div>', unsafe_allow_html=True)
    port_msg = f"ACTIVE LONG CE ZONE - Hard Spot SL: {bands['50%'][1] - 20:.1f} | Gate: {bands['68%'][1]:.1f}"
elif live_spot < bands["50%"][0]:
    st.markdown(f'<div class="banner-put">PUT BREAKDOWN ACTIVE - SPOT BELOW {bands["50%"][0]:.1f} (GATE: {bands["68%"][0]:.1f})</div>', unsafe_allow_html=True)
    port_msg = f"ACTIVE LONG PE ZONE - Hard Spot SL: {bands['50%'][0] + 20:.1f} | Gate: {bands['68%'][0]:.1f}"
else:
    st.markdown(f'<div class="banner-standby">STANDBY - INSIDE 50% CHOP BOX ({bands["50%"][0]:.1f} to {bands["50%"][1]:.1f})</div>', unsafe_allow_html=True)
    port_msg = f"FLAT - Waiting for 5m Close Outside {bands['50%'][0]:.1f} / {bands['50%'][1]:.1f} ({vrp_short})"

lock_txt = f"SHOCK ADAPT ({res['cal_window']}-bar)" if res["shock_mode"] else "NORMAL (50-bar Stable)"

def render_card(hdr_cls, title, lines, strike_line=""):
    body = "<br>".join(lines)
    st.markdown(f'<div class="state-card"><div class="{hdr_cls}">{title}</div><div class="mono-block">{body}</div>{strike_line}</div>', unsafe_allow_html=True)

render_card("card-hdr-neutral", "PORTFOLIO & REGIME STATE", [
    port_msg,
    f"Regime: {lock_txt} | Hour {res['target_hr']}:15 IST"
])

render_card("card-hdr-ce", "CALL ENGINE (GJR-GARCH + CQR | Upside)", [
    f"Lock Status : Hour {res['target_hr']}:15 ({lock_txt})",
    f"Vol / VRP   : GARCH {res['g_vol']:.3f}% | VRP {vrp_pts:+.1f} pts",
    f"BUY CE (+50%): > {bands['50%'][1]:.2f} (5m Close)",
    f"GATE (+68%) : {bands['68%'][1]:.2f} ({vrp_short})",
    f"TARG (+90%) : {bands['90%'][1]:.2f} | Max 95%: {bands['95%'][1]:.2f}"
], f'<div class="strike-tag">NIFTY WEEKLY {ce_strike} CE (ATM / 1-OTM)</div>')

render_card("card-hdr-pe", "PUT ENGINE (GJR-GARCH + CQR | Downside)", [
    f"Lock Status : Hour {res['target_hr']}:15 ({lock_txt})",
    f"Vol / VRP   : GARCH {res['g_vol']:.3f}% | VRP {vrp_pts:+.1f} pts",
    f"BUY PE (-50%): < {bands['50%'][0]:.2f} (5m Close)",
    f"GATE (-68%) : {bands['68%'][0]:.2f} ({vrp_short})",
    f"TARG (-90%) : {bands['90%'][0]:.2f} | Max 95%: {bands['95%'][0]:.2f}"
], f'<div class="strike-tag">NIFTY WEEKLY {pe_strike} PE (ATM / 1-OTM)</div>')
import json
import streamlit.components.v1 as components

df_c = res["chart_5m"].copy()
# Convert IST timestamps to Unix seconds adjusted so Lightweight Charts displays IST clock labels
ist_epoch = (df_c.index.tz_localize(None) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")

candles_data = [
    {
        "time": int(t),
        "open": round(float(o), 2),
        "high": round(float(h), 2),
        "low": round(float(l), 2),
        "close": round(float(c), 2),
    }
    for t, o, h, l, c in zip(ist_epoch, df_c["Open"], df_c["High"], df_c["Low"], df_c["Close"])
]

levels_data = [
    {"price": round(bands["90%"][1], 2), "color": "#9333ea", "title": "90% H", "width": 2, "style": 2},
    {"price": round(bands["68%"][1], 2), "color": "#0284c7", "title": "68% H", "width": 2, "style": 2},
    {"price": round(bands["50%"][1], 2), "color": "#0f172a", "title": "50% H", "width": 2, "style": 0},
    {"price": round(live_spot, 2),       "color": "#16a34a", "title": "SPOT",  "width": 1, "style": 1},
    {"price": round(bands["50%"][0], 2), "color": "#0f172a", "title": "50% L", "width": 2, "style": 0},
    {"price": round(bands["68%"][0], 2), "color": "#0284c7", "title": "68% L", "width": 2, "style": 2},
    {"price": round(bands["90%"][0], 2), "color": "#9333ea", "title": "90% L", "width": 2, "style": 2},
]

st.caption("Purple: 90% Band | Blue: 68% Band | Black: 50% Chop Box | Pinch to Zoom")

tv_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<script src="https://unpkg.com"></script>
<style>
  body {{ margin: 0; padding: 0; background: #f8fafc; overflow: hidden; }}
  #tvchart {{ width: 100%; height: 420px; border-radius: 10px; border: 1px solid #cbd5e1; }}
</style>
</head>
<body>
<div id="tvchart"></div>
<script>
  const chart = LightweightCharts.createChart(document.getElementById('tvchart'), {{
    layout: {{ background: {{ type: 'solid', color: '#f1f5f9' }}, textColor: '#1e293b', fontSize: 11 }},
    grid: {{ vertLines: {{ color: 'rgba(148,163,184,0.2)' }}, horzLines: {{ color: 'rgba(148,163,184,0.25)' }} }},
    rightPriceScale: {{ borderColor: '#cbd5e1', scaleMargins: {{ top: 0.12, bottom: 0.12 }} }},
    timeScale: {{ borderColor: '#cbd5e1', timeVisible: true, secondsVisible: false, rightOffset: 4 }},
    handleScroll: {{ vertTouchDrag: false, horzTouchDrag: true, pressedMouseMove: true }},
    handleScale: {{ pinch: true, axisPressedMouseMove: true }}
  }});

  const candleSeries = chart.addCandlestickSeries({{
    upColor: '#16a34a', downColor: '#ef4444',
    borderUpColor: '#16a34a', borderDownColor: '#ef4444',
    wickUpColor: '#16a34a', wickDownColor: '#ef4444',
    priceLineVisible: false
  }});

  candleSeries.setData({json.dumps(candles_data)});

  const levels = {json.dumps(levels_data)};
  levels.forEach(lvl => {{
    candleSeries.createPriceLine({{
      price: lvl.price,
      color: lvl.color,
      lineWidth: lvl.width,
      lineStyle: lvl.style,
      axisLabelVisible: true,
      title: lvl.title
    }});
  }});

  chart.timeScale().fitContent();
</script>
</body>
</html>
"""

components.html(tv_html, height=430)

  levels.forEach(lvl => {{
    candleSeries.createPriceLine({{
      price: lvl.price,
      color: lvl.color,
      lineWidth: lvl.width,
      lineStyle: lvl.style,
      axisLabelVisible: true,
      title: lvl.title
    }});
  }});

  chart.timeScale().fitContent();
</script>
</body>
</html>
"""

components.html(tv_html, height=430)

    upColor: '#16a34a', downColor: '#ef4444',
    borderUpColor: '#16a34a', borderDownColor: '#ef4444',
    wickUpColor: '#16a34a', wickDownColor: '#ef4444',
    priceLineVisible: false
  }});

  candleSeries.setData({json.dumps(candles_data)});

  const levels = {json.dumps(levels_data)};
  levels.forEach(lvl => {{
    candleSeries.createPriceLine({{
      price: lvl.price,
      color: lvl.color,
      lineWidth: lvl.width,
      lineStyle: lvl.style,
      axisLabelVisible: true,
      title: lvl.title
    }});
  }});

  chart.timeScale().fitContent();
</script>
</body>
</html>
"""

components.html(tv_html, height=430)
["chart_5m"]
x_vals = list(range(len(df_c)))
x_text = df_c.index.strftime("%H:%M")

fig = go.Figure()
fig.add_hrect(y0=bands["90%"][0], y1=bands["90%"][1], fillcolor="rgba(168, 85, 247, 0.10)", line_width=0)
fig.add_hrect(y0=bands["68%"][0], y1=bands["68%"][1], fillcolor="rgba(59, 130, 246, 0.14)", line_width=0)

fig.add_trace(go.Candlestick(
    x=x_vals, open=df_c["Open"], high=df_c["High"], low=df_c["Low"], close=df_c["Close"],
    increasing_line_color="#16a34a", increasing_fillcolor="#16a34a",
    decreasing_line_color="#ef4444", decreasing_fillcolor="#ef4444",
    showlegend=False
))
import json
import streamlit.components.v1 as components

df_c = res["chart_5m"].copy()
# Convert IST timestamps to Unix seconds adjusted so Lightweight Charts displays IST clock labels
ist_epoch = (df_c.index.tz_localize(None) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")

candles_data = [
    {
        "time": int(t),
        "open": round(float(o), 2),
        "high": round(float(h), 2),
        "low": round(float(l), 2),
        "close": round(float(c), 2),
    }
    for t, o, h, l, c in zip(ist_epoch, df_c["Open"], df_c["High"], df_c["Low"], df_c["Close"])
]

levels_data = [
    {"price": round(bands["90%"][1], 2), "color": "#9333ea", "title": "90% H", "width": 2, "style": 2},
    {"price": round(bands["68%"][1], 2), "color": "#0284c7", "title": "68% H", "width": 2, "style": 2},
    {"price": round(bands["50%"][1], 2), "color": "#0f172a", "title": "50% H", "width": 2, "style": 0},
    {"price": round(live_spot, 2),       "color": "#16a34a", "title": "SPOT",  "width": 1, "style": 1},
    {"price": round(bands["50%"][0], 2), "color": "#0f172a", "title": "50% L", "width": 2, "style": 0},
    {"price": round(bands["68%"][0], 2), "color": "#0284c7", "title": "68% L", "width": 2, "style": 2},
    {"price": round(bands["90%"][0], 2), "color": "#9333ea", "title": "90% L", "width": 2, "style": 2},
]

st.caption("Purple: 90% Band | Blue: 68% Band | Black: 50% Chop Box | Pinch to Zoom")

tv_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<script src="https://unpkg.com"></script>
<style>
  body {{ margin: 0; padding: 0; background: #f8fafc; overflow: hidden; }}
  #tvchart {{ width: 100%; height: 420px; border-radius: 10px; border: 1px solid #cbd5e1; }}
</style>
</head>
<body>
<div id="tvchart"></div>
<script>
  const chart = LightweightCharts.createChart(document.getElementById('tvchart'), {{
    layout: {{ background: {{ type: 'solid', color: '#f1f5f9' }}, textColor: '#1e293b', fontSize: 11 }},
    grid: {{ vertLines: {{ color: 'rgba(148,163,184,0.2)' }}, horzLines: {{ color: 'rgba(148,163,184,0.25)' }} }},
    rightPriceScale: {{ borderColor: '#cbd5e1', scaleMargins: {{ top: 0.12, bottom: 0.12 }} }},
    timeScale: {{ borderColor: '#cbd5e1', timeVisible: true, secondsVisible: false, rightOffset: 4 }},
    handleScroll: {{ vertTouchDrag: false, horzTouchDrag: true, pressedMouseMove: true }},
    handleScale: {{ pinch: true, axisPressedMouseMove: true }}
  }});

  const candleSeries = chart.addCandlestickSeries({{
    upColor: '#16a34a', downColor: '#ef4444',
    borderUpColor: '#16a34a', borderDownColor: '#ef4444',
    wickUpColor: '#16a34a', wickDownColor: '#ef4444',
    priceLineVisible: false
  }});

  candleSeries.setData({json.dumps(candles_data)});

  const levels = {json.dumps(levels_data)};
  levels.forEach(lvl => {{
    candleSeries.createPriceLine({{
      price: lvl.price,
      color: lvl.color,
      lineWidth: lvl.width,
      lineStyle: lvl.style,
      axisLabelVisible: true,
      title: lvl.title
    }});
  }});

  chart.timeScale().fitContent();
</script>
</body>
</html>
"""

components.html(tv_html, height=430)
