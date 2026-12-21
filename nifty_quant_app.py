import warnings
import json
import numpy as np
import pandas as pd
import yfinance as yf
from scipy import stats
from arch import arch_model
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import IterationLimitWarning
import streamlit as st
import streamlit.components.v1 as components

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

@st.cache_data(ttl=300, show_spinner="Calibrating 20-Day GJR-GARCH-QR + CQR Clouds...")
def run_quant_backend():
    nifty_60m = yf.download("^NSEI", period="60d", interval="60m", auto_adjust=True, progress=False)
    nifty_5m = yf.download("^NSEI", period="20d", interval="5m", auto_adjust=True, progress=False)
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

    # Historical features across all 60m bars for dynamic multi-day cloud mapping
    hist_x = pd.DataFrame({
        "g_vol": nifty_60m["g_vol"].values,
        "neg": nifty_60m["neg"].values,
        "nxt_hr": np.clip(nifty_60m["nxt_hr"].fillna(10).astype(int).values, 10, 15),
    }, index=nifty_60m.index)

    raw_lo_ret, raw_hi_ret = [], []
    hist_lo_mat, hist_hi_mat = [], []
    tiers = [("50%", 0.50), ("68%", 0.32), ("90%", 0.10), ("95%", 0.05)]

    for _, alpha in tiers:
        m_lo = smf.quantreg(fml, fit_intra).fit(q=alpha / 2.0, max_iter=1000)
        m_hi = smf.quantreg(fml, fit_intra).fit(q=1.0 - alpha / 2.0, max_iter=1000)
        cal_err = np.maximum(m_lo.predict(cal_slice) - cal_slice["tgt"],
                             cal_slice["tgt"] - m_hi.predict(cal_slice))
        c_adj = float(np.quantile(cal_err, min(1.0, (1.0 - alpha) * (1.0 + 1.0 / len(cal_err)))))

        raw_lo_ret.append(float(m_lo.predict(x_live).iloc[0]) - c_adj)
        raw_hi_ret.append(float(m_hi.predict(x_live).iloc[0]) + c_adj)

        hist_lo_mat.append(m_lo.predict(hist_x).values - c_adj)
        hist_hi_mat.append(m_hi.predict(hist_x).values + c_adj)

    locked_lo_ret = np.minimum.accumulate(raw_lo_ret)
    locked_hi_ret = np.maximum.accumulate(raw_hi_ret)
    ret_bands = {lbl: (lo_r, hi_r) for (lbl, _), lo_r, hi_r in zip(tiers, locked_lo_ret, locked_hi_ret)}

    # Monotonic envelope lock across all historical 60m bars
    h_lo_lock = np.minimum.accumulate(np.vstack(hist_lo_mat), axis=0)
    h_hi_lock = np.maximum.accumulate(np.vstack(hist_hi_mat), axis=0)

    hr_bands_df = pd.DataFrame({
        "u50": nifty_60m["Close"].values * np.exp(h_hi_lock[0] / 100.0),
        "d50": nifty_60m["Close"].values * np.exp(h_lo_lock[0] / 100.0),
        "u68": nifty_60m["Close"].values * np.exp(h_hi_lock[1] / 100.0),
        "d68": nifty_60m["Close"].values * np.exp(h_lo_lock[1] / 100.0),
        "u90": nifty_60m["Close"].values * np.exp(h_hi_lock[2] / 100.0),
        "d90": nifty_60m["Close"].values * np.exp(h_lo_lock[2] / 100.0),
    }, index=nifty_60m.index + pd.Timedelta(hours=1))

    # Align each 5-minute candle with its active hourly forecast cloud
    aligned_5m = pd.merge_asof(
        nifty_5m.sort_index(),
        hr_bands_df.sort_index(),
        left_index=True,
        right_index=True,
        direction="backward"
    ).dropna(subset=["u90"])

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

# --- 20-DAY STRATEGY DIAGNOSTIC BACKTEST (10:15 to 14:45 IST) ---
def run_20d_diagnostic(df5):
    bt = df5.copy()
    bt["date"] = bt.index.date
    bt["hhmm"] = bt.index.hour * 100 + bt.index.minute
    bt["hr_block"] = bt.index.floor("h")

    # Compute 09:15 - 10:10 Opening Range (ORB) per day
    orb = bt[bt["hhmm"] <= 1010].groupby("date").agg(orb_hi=("High", "max"), orb_lo=("Low", "min"))
    bt = bt.join(orb, on="date")

    # Derive unbuffered 35% inner trigger (~0.55x of 50% CQR half-width) & midpoint
    bt["mid"] = 0.5 * (bt["u50"] + bt["d50"])
    bt["u35"] = bt["mid"] + 0.55 * (bt["u50"] - bt["mid"])
    bt["d35"] = bt["mid"] - 0.55 * (bt["mid"] - bt["d50"])

    strategies = {
        "1. Current 50% Breakout": [],
        "2. Early 35% Breakout": [],
        "3. 35% Break + ORB Trend": [],
        "4. 68%-90% Reversal Fade": [],
    }

    for (_, hr_grp) in bt[(bt["hhmm"] >= 1015) & (bt["hhmm"] <= 1445)].groupby(["date", "hr_block"]):
        if len(hr_grp) < 4:
            continue
        for strat_name in strategies:
            pos, entry_px, sl_px, tgt_px = 0, 0.0, 0.0, 0.0
            for i in range(len(hr_grp) - 1):
                row = hr_grp.iloc[i]
                c, h, l = float(row["Close"]), float(row["High"]), float(row["Low"])
                if pos == 0:
                    if strat_name == "1. Current 50% Breakout":
                        if c > row["u50"]:
                            pos, entry_px, sl_px, tgt_px = 1, c, c - 20.0, float(row["u68"])
                        elif c < row["d50"]:
                            pos, entry_px, sl_px, tgt_px = -1, c, c + 20.0, float(row["d68"])
                    elif strat_name == "2. Early 35% Breakout":
                        if c > row["u35"]:
                            pos, entry_px, sl_px, tgt_px = 1, c, c - 20.0, float(row["u68"])
                        elif c < row["d35"]:
                            pos, entry_px, sl_px, tgt_px = -1, c, c + 20.0, float(row["d68"])
                    elif strat_name == "3. 35% Break + ORB Trend":
                        if pd.notna(row["orb_hi"]) and c > row["u35"] and c > row["orb_hi"]:
                            pos, entry_px, sl_px, tgt_px = 1, c, c - 20.0, float(row["u68"])
                        elif pd.notna(row["orb_lo"]) and c < row["d35"] and c < row["orb_lo"]:
                            pos, entry_px, sl_px, tgt_px = -1, c, c + 20.0, float(row["d68"])
                    elif strat_name == "4. 68%-90% Reversal Fade":
                        if h >= row["u68"] and c < row["u68"]:
                            pos, entry_px, sl_px, tgt_px = -1, c, c + 20.0, float(row["mid"])
                        elif l <= row["d68"] and c > row["d68"]:
                            pos, entry_px, sl_px, tgt_px = 1, c, c - 20.0, float(row["mid"])
                else:
                    if pos == 1:
                        if l <= sl_px:
                            strategies[strat_name].append((sl_px - entry_px) - 2.0)
                            pos = 0
                            break
                        elif h >= tgt_px:
                            strategies[strat_name].append((tgt_px - entry_px) - 2.0)
                            pos = 0
                            break
                    elif pos == -1:
                        if h >= sl_px:
                            strategies[strat_name].append((entry_px - sl_px) - 2.0)
                            pos = 0
                            break
                        elif l <= tgt_px:
                            strategies[strat_name].append((entry_px - tgt_px) - 2.0)
                            pos = 0
                            break
            if pos != 0:
                last_c = float(hr_grp["Close"].iloc[-1])

# --- 20-DAY CONTINUOUS MULTI-HOUR BACKTEST + WORKING CSV EXPORT ---

def run_20d_diagnostic(df5):
    bt = df5.copy()
    bt["date"] = bt.index.date
    bt["hhmm"] = bt.index.hour * 100 + bt.index.minute
    orb = bt[bt["hhmm"] <= 1010].groupby("date").agg(orb_hi=("High", "max"), orb_lo=("Low", "min"))
    bt = bt.join(orb, on="date")
    bt["mid"] = 0.5 * (bt["u50"] + bt["d50"])

    setups = [
        "1. 50% Fade -> Midline",
        "2. 50% Fade -> Opposite 50%",
        "3. 50% Fade (Inside ORB Only)",
        "4. Combo: ORB 50% + 90% Extr",
    ]
    summary_rows, all_trades = [], []

    for s_idx, s_name in enumerate(setups, 1):
        pnls = []
        for dt, day_df in bt.groupby("date"):
            pos, entry_px, sl_px, tgt_px, entry_t = 0, 0.0, 0.0, 0.0, ""
            for i in range(1, len(day_df)):
                row = day_df.iloc[i]
                hm = int(row["hhmm"])
                c, h, l, o = float(row["Close"]), float(row["High"]), float(row["Low"]), float(row["Open"])

                in_orb = pd.notna(row["orb_hi"]) and (c <= float(row["orb_hi"])) and (c >= float(row["orb_lo"]))
                rej_up50 = (h >= float(row["u50"])) and (c < float(row["u50"])) and (c < o)
                rej_dn50 = (l <= float(row["d50"])) and (c > float(row["d50"])) and (c > o)
                rej_up90 = (h >= float(row["u90"])) and (c < float(row["u90"])) and (c < o)
                rej_dn90 = (l <= float(row["d90"])) and (c > float(row["d90"])) and (c > o)

                if pos == 0 and 1015 <= hm <= 1430:
                    if s_idx == 1:
                        if rej_up50:
                            pos, entry_px, sl_px, tgt_px, entry_t = -1, c, float(row["u68"]) + 3.0, float(row["mid"]), str(row.name)
                        elif rej_dn50:
                            pos, entry_px, sl_px, tgt_px, entry_t = 1, c, float(row["d68"]) - 3.0, float(row["mid"]), str(row.name)
                    elif s_idx == 2:
                        if rej_up50:
                            pos, entry_px, sl_px, tgt_px, entry_t = -1, c, float(row["u68"]) + 3.0, float(row["d50"]), str(row.name)
                        elif rej_dn50:
                            pos, entry_px, sl_px, tgt_px, entry_t = 1, c, float(row["d68"]) - 3.0, float(row["u50"]), str(row.name)
                    elif s_idx == 3 and in_orb:
                        if rej_up50:
                            pos, entry_px, sl_px, tgt_px, entry_t = -1, c, float(row["u68"]) + 3.0, float(row["d50"]), str(row.name)
                        elif rej_dn50:
                            pos, entry_px, sl_px, tgt_px, entry_t = 1, c, float(row["d68"]) - 3.0, float(row["u50"]), str(row.name)
                    elif s_idx == 4:
                        if rej_up90:
                            pos, entry_px, sl_px, tgt_px, entry_t = -1, c, c + 25.0, float(row["mid"]), str(row.name)
                        elif rej_dn90:
                            pos, entry_px, sl_px, tgt_px, entry_t = 1, c, c - 25.0, float(row["mid"]), str(row.name)
                        elif in_orb and rej_up50:
                            pos, entry_px, sl_px, tgt_px, entry_t = -1, c, float(row["u68"]) + 3.0, float(row["d50"]), str(row.name)
                        elif in_orb and rej_dn50:
                            pos, entry_px, sl_px, tgt_px, entry_t = 1, c, float(row["d68"]) - 3.0, float(row["u50"]), str(row.name)

                elif pos != 0:
                    exit_px, reason = None, ""
                    if pos == 1:
                        if l <= sl_px:
                            exit_px, reason = sl_px, "SL"
                        elif h >= tgt_px:
                            exit_px, reason = tgt_px, "TGT"
                        elif hm >= 1515:
                            exit_px, reason = c, "EOD"
                    else:
                        if h >= sl_px:
                            exit_px, reason = sl_px, "SL"
                        elif l <= tgt_px:
                            exit_px, reason = tgt_px, "TGT"
                        elif hm >= 1515:
                            exit_px, reason = c, "EOD"

                    if exit_px is not None:
                        net = ((exit_px - entry_px) if pos == 1 else (entry_px - exit_px)) - 2.0
                        pnls.append(net)
                        all_trades.append({
                            "Setup": s_name, "EntryTime": entry_t, "Dir": "CE" if pos == 1 else "PE",
                            "Entry": round(entry_px, 1), "Exit": round(exit_px, 1),
                            "ExitType": reason, "NetPts": round(net, 1)
                        })
                        pos = 0

        n = len(pnls)
        arr = np.array(pnls) if n > 0 else np.array([0.0])
        win_pct = (arr > 0).mean() * 100.0 if n > 0 else 0.0
        summary_rows.append({
            "Setup": s_name,
            "Net Pts": f"{arr.sum():+.0f}" if n > 0 else "0",
            "Win%": f"{win_pct:.1f}%",
            "Avg Pts": f"{arr.mean():+.1f}" if n > 0 else "0.0",
            "Trades": n,
        })

    return pd.DataFrame(summary_rows), pd.DataFrame(all_trades)

st.markdown("#### 20-Day Multi-Hour Diagnostic (-2 Pt Slippage)")
bt_summary, bt_trades = run_20d_diagnostic(res["chart_5m"])
st.dataframe(bt_summary, use_container_width=True, hide_index=True)

csv_bytes = bt_trades.to_csv(index=False).encode("utf-8")
st.download_button("Download Full Trade Log CSV", data=csv_bytes, file_name="nifty_20d_trades.csv", mime="text/csv", use_container_width=True)

df_c = res["chart_5m"].copy()
ist_epoch = (df_c.index.tz_localize(None) - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")

c_pts, u90_pts, d90_pts, u68_pts, d68_pts, u50_pts, d50_pts = [], [], [], [], [], [], []

for idx_i in range(len(df_c)):
    ts_i = int(ist_epoch[idx_i])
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
    u50_pts.append({"time": ts_i, "value": round(float(df_c["u50"].iloc[idx_i]), 2)})
    d50_pts.append({"time": ts_i, "value": round(float(df_c["d50"].iloc[idx_i]), 2)})

last_ts_i = int(ist_epoch[-1])
for step in (1, 2, 3, 4):
    fwd_ts = last_ts_i + step * 300
    u90_pts.append({"time": fwd_ts, "value": round(bands["90%"][1], 2)})
    d90_pts.append({"time": fwd_ts, "value": round(bands["90%"][0], 2)})
    u68_pts.append({"time": fwd_ts, "value": round(bands["68%"][1], 2)})
    d68_pts.append({"time": fwd_ts, "value": round(bands["68%"][0], 2)})
    u50_pts.append({"time": fwd_ts, "value": round(bands["50%"][1], 2)})
    d50_pts.append({"time": fwd_ts, "value": round(bands["50%"][0], 2)})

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
  <span style="color:#263238;">■ 50% Chop Box</span> &nbsp;
  <span style="color:#16a34a;">— 20D 5m Candles</span>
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

const u50Line = chart.addLineSeries({ color: '#263238', lineWidth: 2, priceLineVisible: false, lastValueVisible: true, title: '50% H' });
const d50Line = chart.addLineSeries({ color: '#263238', lineWidth: 2, priceLineVisible: false, lastValueVisible: true, title: '50% L' });
u50Line.setData(_U50_);
d50Line.setData(_D50_);
u50Line.attachPrimitive(new CloudBandPrimitive(_U50_, _D50_, 'rgba(38, 50, 56, 0.10)'));

const candles = chart.addCandlestickSeries({
  upColor: '#16a34a', downColor: '#dc2626', borderVisible: false,
  wickUpColor: '#16a34a', wickDownColor: '#dc2626'
});
candles.setData(_C_);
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
    .replace("_C_", json.dumps(c_pts))
    .replace("_FROM_", str(max(0, len(c_pts) - 75)))
    .replace("_TO_", str(len(c_pts) + 4))
)

components.html(html_out, height=460)
st.markdown("<div style='height: 75px;'></div>", unsafe_allow_html=True)
