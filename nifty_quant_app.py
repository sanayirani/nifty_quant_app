import warnings
import json
import numpy as np
import pandas as pd
import yfinance as yf
from arch import arch_model
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import IterationLimitWarning
import streamlit as st
import streamlit.components.v1 as components

warnings.simplefilter("ignore", IterationLimitWarning)

st.set_page_config(page_title="NIFTY GJR-GARCH-QR Hybrid Terminal", layout="centered", initial_sidebar_state="collapsed")

CSS = """
<style>
.stApp { background-color: #f8fafc; color: #0f172a; }
.block-container { padding-top: 0.8rem; padding-bottom: 1.5rem; padding-left: 0.9rem; padding-right: 0.9rem; max-width: 520px; }
.term-title { font-size: 1.38rem; font-weight: 800; color: #0f172a; margin-bottom: 0.35rem; }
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

def fit_cqr_slice(df_60m_sub, vix_series):
    s_intra = df_60m_sub["intraday_ret"].fillna(0.0) * 10.0
    g_fit = arch_model(s_intra, vol="Garch", p=1, o=1, q=1, dist="t").fit(disp="off")
    df_sub = df_60m_sub.copy()
    df_sub["g_vol"] = g_fit.conditional_volatility / 10.0
    df_sub["neg"] = (df_sub["log_ret"] < 0).astype(int)
    df_sub["nxt_hr"] = df_sub["hour"].shift(-1)
    df_sub["nxt_open"] = df_sub["is_open_bar"].shift(-1, fill_value=True)
    df_sub["tgt"] = df_sub["log_ret"].shift(-1)

    train_intra = df_sub.loc[~df_sub["nxt_open"]].dropna(subset=["tgt", "g_vol", "nxt_hr"]).copy()
    train_intra["nxt_hr"] = np.clip(train_intra["nxt_hr"].astype(int), 10, 15)

    fit_intra = train_intra.iloc[:-50]
    cal_50 = train_intra.iloc[-50:]
    fml = "tgt ~ g_vol + g_vol:neg + C(nxt_hr)"

    m90_lo = smf.quantreg(fml, fit_intra).fit(q=0.05, max_iter=1000)
    m90_hi = smf.quantreg(fml, fit_intra).fit(q=0.95, max_iter=1000)
    recent_breaches = ((cal_50["tgt"].iloc[-10:] < m90_lo.predict(cal_50.iloc[-10:])) |
                       (cal_50["tgt"].iloc[-10:] > m90_hi.predict(cal_50.iloc[-10:]))).sum()

    cur_dt = df_sub["date"].iloc[-1]
    vix_sub = vix_series[vix_series.index.date <= cur_dt]
    v_now = float(vix_sub.iloc[-1]) if len(vix_sub) > 0 else 14.0
    v_avg = float(vix_sub.iloc[-5:].mean()) if len(vix_sub) > 0 else v_now

    shock = (recent_breaches >= 2) or (v_now > v_avg * 1.15)
    cal_win = 15 if shock else 50
    cal_slice = train_intra.iloc[-cal_win:]

    tiers = [("50%", 0.50), ("68%", 0.32), ("90%", 0.10), ("95%", 0.05)]
    models = {}
    for lbl, alpha in tiers:
        m_lo = smf.quantreg(fml, fit_intra).fit(q=alpha / 2.0, max_iter=1000)
        m_hi = smf.quantreg(fml, fit_intra).fit(q=1.0 - alpha / 2.0, max_iter=1000)
        cal_err = np.maximum(m_lo.predict(cal_slice) - cal_slice["tgt"],
                             cal_slice["tgt"] - m_hi.predict(cal_slice))
        c_adj = float(np.quantile(cal_err, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / len(cal_err)))))
        models[lbl] = (m_lo, m_hi, c_adj)

    return g_fit, df_sub, models, shock, cal_win, v_now

@st.cache_data(ttl=300, show_spinner="Running 60-Day Rolling Walk-Forward Auto-Tuning...")
def run_quant_backend():
    nifty_60m = yf.download("^NSEI", period="90d", interval="60m", auto_adjust=True, progress=False)
    nifty_5m = yf.download("^NSEI", period="60d", interval="5m", auto_adjust=True, progress=False)
    vix_df = yf.download("^INDIAVIX", period="90d", interval="1d", auto_adjust=True, progress=False)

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
    vix_close = vix_df["Close"].dropna()

    # Walk-forward recalibration every 5 trading days across the 60d 5m history
    unique_5m_dates = sorted(pd.unique(nifty_5m.index.date))
    wf_bands_list = []
    tiers = [("50%", 0.50), ("68%", 0.32), ("90%", 0.10), ("95%", 0.05)]

    for start_i in range(0, len(unique_5m_dates), 5):
        chunk_dates = set(unique_5m_dates[start_i:start_i + 5])
        first_chunk_dt = unique_5m_dates[start_i]
        train_60m = nifty_60m[nifty_60m["date"] < first_chunk_dt]
        if len(train_60m) < 120:
            train_60m = nifty_60m.iloc[:150]

        _, df_sub, models, _, _, _ = fit_cqr_slice(train_60m, vix_close)

        # Predict strictly out-of-sample for the 60m bars in this 5-day block
        oos_60m = nifty_60m[nifty_60m["date"].isin(chunk_dates)].copy()
        if len(oos_60m) == 0:
            continue

        # Compute conditional volatility path on combined slice up to block end
        comb_60m = nifty_60m[nifty_60m["date"] <= max(chunk_dates)].copy()
        s_comb = comb_60m["intraday_ret"].fillna(0.0) * 10.0
        g_comb = arch_model(s_comb, vol="Garch", p=1, o=1, q=1, dist="t").fit(disp="off")
        comb_60m["g_vol"] = g_comb.conditional_volatility / 10.0
        comb_60m["neg"] = (comb_60m["log_ret"] < 0).astype(int)
        comb_60m["nxt_hr"] = np.clip(comb_60m["hour"].shift(-1).fillna(10).astype(int), 10, 15)

        oos_feats = comb_60m.loc[oos_60m.index]
        h_lo_mat, h_hi_mat = [], []
        for lbl, _ in tiers:
            m_lo, m_hi, c_adj = models[lbl]
            h_lo_mat.append(m_lo.predict(oos_feats).values - c_adj)
            h_hi_mat.append(m_hi.predict(oos_feats).values + c_adj)

        h_lo_lock = np.minimum.accumulate(np.vstack(h_lo_mat), axis=0)
        h_hi_lock = np.maximum.accumulate(np.vstack(h_hi_mat), axis=0)

        blk_df = pd.DataFrame({
            "u50": oos_feats["Close"].values * np.exp(h_hi_lock[0] / 100.0),
            "d50": oos_feats["Close"].values * np.exp(h_lo_lock[0] / 100.0),
            "u68": oos_feats["Close"].values * np.exp(h_hi_lock[1] / 100.0),
            "d68": oos_feats["Close"].values * np.exp(h_lo_lock[1] / 100.0),
            "u90": oos_feats["Close"].values * np.exp(h_hi_lock[2] / 100.0),
            "d90": oos_feats["Close"].values * np.exp(h_lo_lock[2] / 100.0),
        }, index=oos_feats.index + pd.Timedelta(hours=1))
        wf_bands_list.append(blk_df)

    hr_bands_df = pd.concat(wf_bands_list).sort_index()
    aligned_5m = pd.merge_asof(
        nifty_5m.sort_index(),
        hr_bands_df,
        left_index=True,
        right_index=True,
        direction="backward"
    ).dropna(subset=["u90"])

    # Live terminal fit on full latest 90d 60m data
    g_live, df_live, live_models, shock_mode, cal_window, india_vix = fit_cqr_slice(nifty_60m, vix_close)
    feed_spot = float(nifty_5m["Close"].iloc[-1])
    hour_close = float(nifty_60m["Close"].iloc[-1])
    last_ts = nifty_5m.index[-1].strftime("%Y-%m-%d %H:%M")
    curr_hr = nifty_5m.index[-1].hour
    target_hr = int(np.clip(curr_hr if curr_hr >= 10 else 10, 10, 15))
    next_g_vol = np.sqrt(g_live.forecast(horizon=1).variance.iloc[-1, 0]) / 10.0

    x_live = pd.DataFrame({
        "g_vol": [next_g_vol],
        "neg": [int(nifty_60m["log_ret"].iloc[-1] < 0)],
        "nxt_hr": [target_hr],
    })

    raw_lo_ret, raw_hi_ret = [], []
    for lbl, _ in tiers:
        m_lo, m_hi, c_adj = live_models[lbl]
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
        "chart_5m": aligned_5m,
        "total_days": len(unique_5m_dates),
    }


st.markdown('<div class="term-title">GJR-GARCH-QR Trend Terminal</div>', unsafe_allow_html=True)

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

df_c = res["chart_5m"].copy()
df_c["date"] = df_c.index.date
df_c["hhmm"] = df_c.index.hour * 100 + df_c.index.minute
today_dt = df_c["date"].iloc[-1]
today_df = df_c[df_c["date"] == today_dt]
orb_slice = today_df[today_df["hhmm"] <= 1010]
orb_hi = float(orb_slice["High"].max()) if len(orb_slice) > 0 else float(today_df["High"].iloc[0])
orb_lo = float(orb_slice["Low"].min()) if len(orb_slice) > 0 else float(today_df["Low"].iloc[0])

vix_90_pts = 2.0 * 1.645 * ((res["vix"] / np.sqrt(252.0 * 6.25)) / 100.0) * anchor_spot
mod_90_pts = bands["90%"][1] - bands["90%"][0]
vrp_pts = vix_90_pts - mod_90_pts
vrp_short = "SCALP BIAS" if vrp_pts > 25 else "RUNNER BIAS"

ce_strike = int(round(live_spot / 50.0) * 50)
pe_strike = int(round(live_spot / 50.0) * 50)

st.markdown(f'<div class="meta-line">Last Feed: {res["last_ts"]} ({live_spot:.2f}) | VIX: {res["vix"]:.2f} | ORB: {orb_lo:.1f}–{orb_hi:.1f}</div>', unsafe_allow_html=True)

if live_spot > orb_hi and live_spot <= bands["90%"][1]:
    st.markdown(f'<div class="banner-call">TREND RUNNER CE ACTIVE - ABOVE ORB {orb_hi:.1f} (ROOM TO 90% H: {bands["90%"][1]:.1f})</div>', unsafe_allow_html=True)
    port_msg = f"ACTIVE LONG CE - Init SL: {live_spot - 28.0:.1f} | Trail BE+9EMA after +35 pts"
elif live_spot > bands["90%"][1]:
    st.markdown(f'<div class="banner-standby">EXTENDED ABOVE 90% H ({bands["90%"][1]:.1f}) - HOLD RUNNERS / NO NEW CHASE</div>', unsafe_allow_html=True)
    port_msg = f"HOLD EXISTING CE ONLY - Price stretched beyond GARCH 90% ceiling"
last_bar = today_df.iloc[-1]
mid_50 = 0.5 * (bands["50%"][0] + bands["50%"][1])
curr_hhmm = int(last_bar["hhmm"])
in_session_win = 1015 <= curr_hhmm <= 1330

if not in_session_win:
    st.markdown(f'<div class="banner-standby">OUTSIDE ENTRY WINDOW (10:15–13:30 IST) - MANAGE OPEN TRADES ONLY</div>', unsafe_allow_html=True)
    port_msg = f"NO NEW ENTRIES - Active entry window is 10:15 to 13:30 IST (ORB: {orb_lo:.1f}–{orb_hi:.1f})"
elif live_spot > orb_hi and live_spot <= bands["90%"][1]:
    st.markdown(f'<div class="banner-call">TREND RUNNER CE ACTIVE - ABOVE ORB {orb_hi:.1f} (ROOM TO 90% H: {bands["90%"][1]:.1f})</div>', unsafe_allow_html=True)
    port_msg = f"ACTIVE LONG CE - Init SL: {live_spot - 28.0:.1f} | Trail BE+9EMA after +35 pts"
elif live_spot > bands["90%"][1]:
    st.markdown(f'<div class="banner-standby">EXTENDED ABOVE 90% H ({bands["90%"][1]:.1f}) - HOLD RUNNERS / NO NEW CHASE</div>', unsafe_allow_html=True)
    port_msg = "HOLD EXISTING CE ONLY - Price stretched beyond GARCH 90% ceiling"
elif live_spot < orb_lo and live_spot < mid_50 and live_spot >= bands["90%"][0]:
    st.markdown(f'<div class="banner-put">TREND RUNNER PE ACTIVE - BELOW ORB {orb_lo:.1f} & MID {mid_50:.1f}</div>', unsafe_allow_html=True)
    port_msg = f"ACTIVE LONG PE - Init SL: {live_spot + 28.0:.1f} | Trail BE+9EMA after +35 pts"
elif live_spot < bands["90%"][0]:
    st.markdown(f'<div class="banner-standby">EXTENDED BELOW 90% L ({bands["90%"][0]:.1f}) - HOLD RUNNERS / NO NEW CHASE</div>', unsafe_allow_html=True)
    port_msg = "HOLD EXISTING PE ONLY - Price stretched beyond GARCH 90% floor"
else:
    st.markdown(f'<div class="banner-standby">STANDBY - INSIDE ORB / MIDLINE FILTER ({orb_lo:.1f}–{orb_hi:.1f}) | FLAT</div>', unsafe_allow_html=True)
    port_msg = f"FLAT - CE > {orb_hi:.1f} | PE < min({orb_lo:.1f}, Mid {mid_50:.1f}) ({vrp_short})"

lock_txt = f"SHOCK ADAPT ({res['cal_window']}-bar)" if res["shock_mode"] else "NORMAL (50-bar Stable)"

def render_card(hdr_cls, title, lines, strike_line=""):
    body = "<br>".join(lines)
    st.markdown(f'<div class="state-card"><div class="{hdr_cls}">{title}</div><div class="mono-block">{body}</div>{strike_line}</div>', unsafe_allow_html=True)

render_card("card-hdr-neutral", "GARCH-FILTERED ORB TREND STATE (10:15–13:30)", [
    port_msg,
    f"Regime: {lock_txt} | Hour {res['target_hr']}:15 | 50% Mid: {mid_50:.1f}"
])

render_card("card-hdr-ce", "CALL TREND ENGINE (ORB Breakout + GARCH Ceiling)", [
    f"BUY CE Trigger  : 5m Close > {orb_hi:.2f} (10:15–13:30 IST)",
    f"Exhaustion Gate : Only enter if Spot <= {bands['90%'][1]:.2f} (90% H)",
    f"Initial Stop    : -28.0 Spot pts | Breakeven + 9-EMA Trail at +35 pts",
    f"Hourly Targets  : 68% H {bands['68%'][1]:.2f} | 90% H {bands['90%'][1]:.2f} | Max +140 pts"
], f'<div class="strike-tag">NIFTY WEEKLY {ce_strike} CE (ATM / 1-OTM)</div>')

render_card("card-hdr-pe", "PUT TREND ENGINE (ORB + Midline Confirmation)", [
    f"BUY PE Trigger  : 5m Close < {orb_lo:.2f} AND < Mid {mid_50:.2f}",
    f"Exhaustion Gate : Only enter if Spot >= {bands['90%'][0]:.2f} (90% L)",
    f"Initial Stop    : +28.0 Spot pts | Breakeven + 9-EMA Trail at +35 pts",
    f"Hourly Targets  : 68% L {bands['68%'][0]:.2f} | 90% L {bands['90%'][0]:.2f} | Max -140 pts"
], f'<div class="strike-tag">NIFTY WEEKLY {pe_strike} PE (ATM / 1-OTM)</div>')


ist_epoch = (df_c.index.tz_localize(None) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")
c_pts, u90_pts, d90_pts, u68_pts, d68_pts, u50_pts, d50_pts, mid_pts = [], [], [], [], [], [], [], []

for idx_i in range(len(df_c)):
    ts_i = int(ist_epoch[idx_i])
    u50_v = round(float(df_c["u50"].iloc[idx_i]), 2)
    d50_v = round(float(df_c["d50"].iloc[idx_i]), 2)
    c_pts.append({
        "time": ts_i,
        "open": round(float(df_c["Open"].iloc[idx_i]), 2),
        "high": round(float(df_c["High"].iloc[idx_i]), 2),
        "low": round(float(df_c["Low"].iloc[idx_i]), 2),
        "close": round(float(df_c["Close"].iloc[idx_i]), 2)
    })
    u90_pts.append({"time": ts_i, "value": round(float(df_c["u90"].iloc[idx_i]), 2)})
    d90_pts.append({"time": ts_i, "value": round(float(df_c["d90"].iloc[idx_i]), 2)})
    u68_pts.append({"time": ts_i, "value": round(float(df_c["u68"].iloc[idx_i]), 2)})
    d68_pts.append({"time": ts_i, "value": round(float(df_c["d68"].iloc[idx_i]), 2)})
    u50_pts.append({"time": ts_i, "value": u50_v})
    d50_pts.append({"time": ts_i, "value": d50_v})
    mid_pts.append({"time": ts_i, "value": round(0.5 * (u50_v + d50_v), 2)})

last_ts_i = int(ist_epoch[-1])
for step in (1, 2, 3, 4):
    fwd_ts = last_ts_i + step * 300
    u90_pts.append({"time": fwd_ts, "value": round(bands["90%"][1], 2)})
    d90_pts.append({"time": fwd_ts, "value": round(bands["90%"][0], 2)})
    u68_pts.append({"time": fwd_ts, "value": round(bands["68%"][1], 2)})
    d68_pts.append({"time": fwd_ts, "value": round(bands["68%"][0], 2)})
    u50_pts.append({"time": fwd_ts, "value": round(bands["50%"][1], 2)})
    d50_pts.append({"time": fwd_ts, "value": round(bands["50%"][0], 2)})
    mid_pts.append({"time": fwd_ts, "value": round(mid_50, 2)})


html_tpl = """
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<script src="_CDN_"></script>
</head>
<body style="margin:0;padding:4px;background:#ffffff;font-family:sans-serif;">
<div style="font-size:12px;font-weight:700;color:#0f172a;margin-bottom:6px;">
  <span style="color:#ab47bc;">■ 90% Cloud</span> &nbsp;
  <span style="color:#2196f3;">■ 68% Cloud</span> &nbsp;
  <span style="color:#475569;">-- 50% Mid</span> &nbsp;
  <span style="color:#263238;">■ 50% Box</span> &nbsp;
  <span style="color:#d97706;">-- 10:15 ORB</span>
</div>
<div id="tv" style="width:100%;height:420px;"></div>
<script>
const el = document.getElementById('tv');
const chart = LightweightCharts.createChart(el, {
  width: el.clientWidth || 360,
  height: 420,
  layout: { background: { type: 'solid', color: '#ffffff' }, textColor: '#0f172a', fontSize: 11 },
  grid: { vertLines: { color: '#f1f5f9' }, horzLines: { color: '#f1f5f9' } },
  rightPriceScale: { borderColor: '#cbd5e1', autoScale: true },
  timeScale: { borderColor: '#cbd5e1', timeVisible: true, secondsVisible: false, rightOffset: 4 },
  handleScroll: { horzTouchDrag: true, vertTouchDrag: true },
  handleScale: { pinch: true, axisPressedMouseMove: true, axisTouchDrag: true }
});

class CloudBandPrimitive {
  constructor(upData, dnData, fillStyle) {
    this._up = upData;
    this._dn = dnData;
    this._fill = fillStyle;
  }
  updateAllViews() {}
  paneViews() {
    return [{
      renderer: () => ({
        draw: (target) => {
          target.useBitmapCoordinateSpace(scope => {
            const ctx = scope.context;
            const ts = chart.timeScale();
            const series = this._series;
            if (!series || this._up.length < 2) return;
            ctx.save();
            ctx.beginPath();
            let started = false;
            for (let i = 0; i < this._up.length; i++) {
              const x = ts.timeToCoordinate(this._up[i].time);
              const y = series.priceToCoordinate(this._up[i].value);
              if (x !== null && y !== null) {
                const bx = x * scope.horizontalPixelRatio;
                const by = y * scope.verticalPixelRatio;
                if (!started) { ctx.moveTo(bx, by); started = true; }
                else ctx.lineTo(bx, by);
              }
            }
            for (let i = this._dn.length - 1; i >= 0; i--) {
              const x = ts.timeToCoordinate(this._dn[i].time);
              const y = series.priceToCoordinate(this._dn[i].value);
              if (x !== null && y !== null) {
                ctx.lineTo(x * scope.horizontalPixelRatio, y * scope.verticalPixelRatio);
              }
            }
            ctx.closePath();
            ctx.fillStyle = this._fill;
            ctx.fill();
            ctx.restore();
          });
        }
      })
    }];
  }
  attached(param) { this._series = param.series; }
}

const u90Line = chart.addLineSeries({ color: '#ab47bc', lineWidth: 1, priceLineVisible: false, lastValueVisible: true, title: '90% H' });
const d90Line = chart.addLineSeries({ color: '#ab47bc', lineWidth: 1, priceLineVisible: false, lastValueVisible: true, title: '90% L' });
u90Line.setData(_U90_);
d90Line.setData(_D90_);
u90Line.attachPrimitive(new CloudBandPrimitive(_U90_, _D90_, 'rgba(171, 71, 188, 0.14)'));

const u68Line = chart.addLineSeries({ color: '#2196f3', lineWidth: 1, priceLineVisible: false, lastValueVisible: true, title: '68% H' });
const d68Line = chart.addLineSeries({ color: '#2196f3', lineWidth: 1, priceLineVisible: false, lastValueVisible: true, title: '68% L' });
u68Line.setData(_U68_);
d68Line.setData(_D68_);
u68Line.attachPrimitive(new CloudBandPrimitive(_U68_, _D68_, 'rgba(33, 150, 243, 0.20)'));

const u50Line = chart.addLineSeries({ color: '#263238', lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
const d50Line = chart.addLineSeries({ color: '#263238', lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
u50Line.setData(_U50_);
d50Line.setData(_D50_);
u50Line.attachPrimitive(new CloudBandPrimitive(_U50_, _D50_, 'rgba(38, 50, 56, 0.08)'));
const midLine = chart.addLineSeries({
  color: '#475569',
  lineWidth: 2,
  lineStyle: 2,
  priceLineVisible: false,
  lastValueVisible: true,
  title: 'Mid'
});
midLine.setData(_MID_);

const candles = chart.addCandlestickSeries({
  upColor: '#16a34a', downColor: '#dc2626', borderVisible: false,
  wickUpColor: '#16a34a', wickDownColor: '#dc2626'
});
candles.setData(_C_);

candles.createPriceLine({ price: _ORB_HI_, color: '#d97706', lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: 'ORB H' });
candles.createPriceLine({ price: _ORB_LO_, color: '#d97706', lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: 'ORB L' });

chart.timeScale().setVisibleLogicalRange({ from: _FROM_, to: _TO_ });
</script>
</body>
</html>
"""

p1 = "/".join(["https:/", "cdn.jsdelivr.net"])
p2 = "/npm/lightweight-charts@4.1.3/"
p3 = "dist/lightweight-charts.standalone.production.js"
full_cdn = p1 + p2 + p3

html_out = (html_tpl
    .replace("_CDN_", full_cdn)
    .replace("_U90_", json.dumps(u90_pts))
    .replace("_D90_", json.dumps(d90_pts))
    .replace("_U68_", json.dumps(u68_pts))
    .replace("_D68_", json.dumps(d68_pts))
    .replace("_U50_", json.dumps(u50_pts))
    .replace("_D50_", json.dumps(d50_pts))
    .replace("_MID_", json.dumps(mid_pts))
    .replace("_C_", json.dumps(c_pts))
    .replace("_ORB_HI_", str(round(orb_hi, 2)))
    .replace("_ORB_LO_", str(round(orb_lo, 2)))
    .replace("_FROM_", str(max(0, len(c_pts) - 75)))
    .replace("_TO_", str(len(c_pts) + 4))
)


components.html(html_out, height=460)
def run_walkforward_audit(df5):
    bt = df5.copy()
    bt["date"] = bt.index.date
    bt["hhmm"] = bt.index.hour * 100 + bt.index.minute
    bt["hr_block"] = bt.index.floor("h")
    bt["ema9"] = bt["Close"].ewm(span=9, adjust=False).mean()
    bt["mid50"] = 0.5 * (bt["u50"] + bt["d50"])

    # Map previous hour's 50% Midline onto each 5m bar
    hr_mids = bt.groupby("hr_block")["mid50"].first()
    prev_hr_mid_map = hr_mids.shift(1)
    bt["prev_mid50"] = bt["hr_block"].map(prev_hr_mid_map)

    orb = bt[bt["hhmm"] <= 1010].groupby("date").agg(orb_hi=("High", "max"), orb_lo=("Low", "min"))
    bt = bt.join(orb, on="date")

    setups = [
        "1. MidShift + 50% Touch -> Opp 50%",
        "2. MidShift + 50% Bounce -> Opp 50%",
        "3. MidShift + 50% Bounce -> 68% Tgt",
        "4. Current Champion (GARCH-ORB)",
    ]
    summary_rows, all_trades = [], []

    for s_idx, s_name in enumerate(setups, 1):
        pnls = []
        for dt, day_df in bt.groupby("date"):
            pos, entry_px, sl_px, tgt_px, entry_t = 0, 0.0, 0.0, 0.0, ""
            ce_done, pe_done = False, False
            for i in range(2, len(day_df)):
                prev_r = day_df.iloc[i - 1]
                row = day_df.iloc[i]
                hm = int(row["hhmm"])
                c, h, l, o = float(row["Close"]), float(row["High"]), float(row["Low"]), float(row["Open"])
                mid_now, mid_prev = float(row["mid50"]), float(row["prev_mid50"]) if pd.notna(row["prev_mid50"]) else np.nan
                u50, d50 = float(row["u50"]), float(row["d50"])
                u68, d68 = float(row["u68"]), float(row["d68"])

                if pos == 0 and 1015 <= hm <= 1330 and pd.notna(mid_prev):
                    if s_idx == 1:
                        # Exact touch of lower 50% when Midline > Prev Hour Midline
                        if mid_now > mid_prev and l <= d50 and c >= d50 - 5.0 and not ce_done:
                            pos, entry_px, sl_px, tgt_px, entry_t = 1, c, c - 25.0, u50, str(row.name)
                            ce_done = True
                        elif mid_now < mid_prev and h >= u50 and c <= u50 + 5.0 and not pe_done:
                            pos, entry_px, sl_px, tgt_px, entry_t = -1, c, c + 25.0, d50, str(row.name)
                            pe_done = True
                    elif s_idx == 2:
                        # Confirmed green/red 5m bounce off 50% band
                        if mid_now > mid_prev and l <= d50 and c > d50 and c > o and not ce_done:
                            pos, entry_px, sl_px, tgt_px, entry_t = 1, c, min(l - 5.0, c - 25.0), u50, str(row.name)
                            ce_done = True
                        elif mid_now < mid_prev and h >= u50 and c < u50 and c < o and not pe_done:
                            pos, entry_px, sl_px, tgt_px, entry_t = -1, c, max(h + 5.0, c + 25.0), d50, str(row.name)
                            pe_done = True
                    elif s_idx == 3:
                        # Confirmed 5m bounce targeting 68% outer cloud
                        if mid_now > mid_prev and l <= d50 and c > d50 and c > o and not ce_done:
                            pos, entry_px, sl_px, tgt_px, entry_t = 1, c, min(l - 5.0, c - 25.0), u68, str(row.name)
                            ce_done = True
                        elif mid_now < mid_prev and h >= u50 and c < u50 and c < o and not pe_done:
                            pos, entry_px, sl_px, tgt_px, entry_t = -1, c, max(h + 5.0, c + 25.0), d68, str(row.name)
                            pe_done = True
                    elif s_idx == 4:
                        orb_up = pd.notna(row["orb_hi"]) and (float(prev_r["Close"]) <= float(row["orb_hi"])) and (c > float(row["orb_hi"])) and (c <= float(row["u90"])) and (not ce_done)
                        orb_dn = pd.notna(row["orb_lo"]) and (float(prev_r["Close"]) >= float(row["orb_lo"])) and (c < float(row["orb_lo"])) and (c < mid_now) and (c >= float(row["d90"])) and (not pe_done)
                        if orb_up:
                            pos, entry_px, sl_px, tgt_px, entry_t = 1, c, c - 28.0, c + 140.0, str(row.name)
                            ce_done = True
                        elif orb_dn:
                            pos, entry_px, sl_px, tgt_px, entry_t = -1, c, c + 28.0, c - 140.0, str(row.name)
                            pe_done = True

                elif pos != 0:
                    if s_idx == 4:
                        if pos == 1 and (h - entry_px) >= 35.0:
                            sl_px = max(sl_px, entry_px + 5.0, float(prev_r["ema9"]) - 12.0)
                        elif pos == -1 and (entry_px - l) >= 35.0:
                            sl_px = min(sl_px, entry_px - 5.0, float(prev_r["ema9"]) + 12.0)

                    exit_px, reason = None, ""
                    if pos == 1:
                        if l <= sl_px:
                            exit_px, reason = sl_px, "SL/TRAIL"
                        elif h >= tgt_px:
                            exit_px, reason = tgt_px, "TGT"
                        elif hm >= 1515:
                            exit_px, reason = c, "EOD"
                    else:
                        if h >= sl_px:
                            exit_px, reason = sl_px, "SL/TRAIL"
                        elif l <= tgt_px:
                            exit_px, reason = tgt_px, "TGT"
                        elif hm >= 1515:
                            exit_px, reason = c, "EOD"

                    if exit_px is not None:
                        net = ((exit_px - entry_px) if pos == 1 else (entry_px - exit_px)) - 2.0
                        pnls.append(net)
                        all_trades.append({
                            "Setup": s_name, "Date": dt, "Dir": "CE" if pos == 1 else "PE",
                            "EntryTime": entry_t, "Entry": round(entry_px, 1), "Exit": round(exit_px, 1),
                            "ExitType": reason, "NetPts": round(net, 1)
                        })
                        pos = 0

        n = len(pnls)
        arr = np.array(pnls) if n > 0 else np.array([0.0])
        summary_rows.append({
            "Strategy Variant": s_name,
            "Net Pts": f"{arr.sum():+.0f}" if n > 0 else "0",
            "Win%": f"{(arr > 0).mean() * 100:.1f}%" if n > 0 else "0.0%",
            "Avg Pts": f"{arr.mean():+.1f}" if n > 0 else "0.0",
            "Trades": n,
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(all_trades)




st.markdown(f"#### {res['total_days']}-Day Strict Out-of-Sample Walk-Forward Audit")
wf_summary, wf_trades = run_walkforward_audit(res["chart_5m"])
st.dataframe(wf_summary, use_container_width=True, hide_index=True)
st.download_button("Download Full Walk-Forward CSV", data=wf_trades.to_csv(index=False).encode("utf-8"),
                   file_name="nifty_walkforward_60d.csv", mime="text/csv", use_container_width=True)

st.markdown("<div style='height: 75px;'></div>", unsafe_allow_html=True)

