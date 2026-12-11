import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone

st.set_page_config(page_title="Greenlight Scanner", page_icon="🟢", layout="wide")

FX = {
    "EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "JPY=X",
    "AUD/USD": "AUDUSD=X", "USD/CAD": "CAD=X", "USD/CHF": "CHF=X",
    "NZD/USD": "NZDUSD=X",
}
CRYPTO = {"BTC/USD": "BTC-USD", "ETH/USD": "ETH-USD", "SOL/USD": "SOL-USD", "XRP/USD": "XRP-USD"}
ALL_SYMBOLS = {**FX, **CRYPTO}
STRATEGY = "Trend Pullback Confirmation"

st.title("🟢 Greenlight — Trend Pullback Scanner")
st.caption("One strategy • 11 instruments • completed-candle signals • fixed-expiry research test")

with st.sidebar:
    st.header("Scan settings")
    interval_label = st.selectbox("Candle timeframe", ["1 minute", "5 minutes", "15 minutes", "1 hour", "1 day"], index=1)
    interval = {"1 minute":"1m", "5 minutes":"5m", "15 minutes":"15m", "1 hour":"60m", "1 day":"1d"}[interval_label]
    if interval == "1m": periods = ["7 days"]
    elif interval in ("5m", "15m"): periods = ["60 days"]
    elif interval == "60m": periods = ["60 days", "1 year", "2 years"]
    else: periods = ["1 year", "2 years", "5 years", "10 years"]
    period_label = st.selectbox("Historical data window", periods, index=len(periods)-1)
    period = {"7 days":"7d", "60 days":"60d", "1 year":"1y", "2 years":"2y", "5 years":"5y", "10 years":"10y"}[period_label]
    expiry = st.selectbox("Simulated expiry (candles)", [1, 2, 3, 5], index=1)
    payout = st.number_input("Pocket Option payout assumption (%)", min_value=1.0, max_value=99.0, value=92.0, step=1.0)
    run_scan = st.button("RUN 11-INSTRUMENT SCAN", type="primary", use_container_width=True)
    st.caption("Yahoo Finance history limits apply. The feed is regular-market data, not Pocket Option OTC prices.")


def flatten_yahoo(raw, tickers):
    result = {}
    if raw is None or raw.empty: return result
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(map(str, raw.columns.get_level_values(0)))
        ohlc = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        for ticker in tickers:
            if lvl0 & ohlc:
                cols = [c for c in raw.columns if str(c[1]) == ticker]
                if cols:
                    f = raw.loc[:, cols].copy(); f.columns = [str(c[0]) for c in cols]; result[ticker] = f
            else:
                cols = [c for c in raw.columns if str(c[0]) == ticker]
                if cols:
                    f = raw.loc[:, cols].copy(); f.columns = [str(c[1]) for c in cols]; result[ticker] = f
    else: result[tickers[0]] = raw.copy()
    for ticker, frame in list(result.items()):
        frame = frame.rename(columns=lambda x: str(x).title())
        if not {"Open", "High", "Low", "Close"}.issubset(frame.columns):
            result.pop(ticker, None); continue
        cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in frame]
        frame = frame[cols].copy()
        for c in cols: frame[c] = pd.to_numeric(frame[c], errors="coerce")
        if "Volume" not in frame: frame["Volume"] = 0.0
        frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        # Drop the newest bar because Yahoo may still be building the current candle.
        if len(frame) > 1: frame = frame.iloc[:-1]
        result[ticker] = frame
    return result


def add_indicators(frame):
    d = frame.copy()
    c, h, l = d.Close, d.High, d.Low
    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()
    d["EMA200"] = c.ewm(span=200, adjust=False).mean()
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI14"] = 100 - 100/(1+rs)
    d.loc[(loss == 0) & (gain > 0), "RSI14"] = 100
    d.loc[(gain == 0) & (loss > 0), "RSI14"] = 0
    prev_close = c.shift(1)
    tr = pd.concat([(h-l), (h-prev_close).abs(), (l-prev_close).abs()], axis=1).max(axis=1)
    plus_dm = h.diff(); minus_dm = -l.diff()
    plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
    atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan)
    dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
    d["ADX14"] = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    d["ATR14"] = atr
    return d


def generate_signals(d):
    bullish_trend = (d.Close > d.EMA200) & (d.EMA20 > d.EMA50)
    bearish_trend = (d.Close < d.EMA200) & (d.EMA20 < d.EMA50)
    # Pullback must touch the 20/50 EMA zone, then close back across EMA20.
    touched_zone = (d.Low <= d.EMA20) & (d.High >= d.EMA50)
    touched_zone_short = (d.High >= d.EMA20) & (d.Low <= d.EMA50)
    bullish_candle = d.Close > d.Open
    bearish_candle = d.Close < d.Open
    rsi_up = d.RSI14 > 50
    rsi_down = d.RSI14 < 50
    adx_ok = d.ADX14 >= 20
    # Reject oversized confirmation candles (> 1.5 ATR range).
    normal_range = (d.High-d.Low) <= 1.5*d.ATR14
    call = bullish_trend & touched_zone & (d.Close > d.EMA20) & bullish_candle & rsi_up & (d.RSI14 > d.RSI14.shift(1)) & adx_ok & normal_range
    put = bearish_trend & touched_zone_short & (d.Close < d.EMA20) & bearish_candle & rsi_down & (d.RSI14 < d.RSI14.shift(1)) & adx_ok & normal_range
    return pd.Series(np.select([call, put], [1, -1], default=0), index=d.index, dtype=int)


def backtest_expiry(frame, signals, expiry_candles, payout_pct):
    rows = []
    sig = pd.Series(signals, index=frame.index).fillna(0).astype(int)
    i = 0
    while i < len(frame)-expiry_candles-1:
        direction = int(sig.iloc[i])
        if direction == 0:
            i += 1; continue
        entry_i = i+1
        exit_i = entry_i+expiry_candles-1
        entry = float(frame.Open.iloc[entry_i])
        exit_price = float(frame.Close.iloc[exit_i])
        move = (exit_price-entry)*direction
        result = "Tie" if np.isclose(move, 0.0) else ("Win" if move > 0 else "Loss")
        # Binary payout model: win earns payout%; loss loses 1 stake; ties are excluded from win rate and net units.
        net_units = payout_pct/100 if result == "Win" else (-1.0 if result == "Loss" else 0.0)
        rows.append({"signal_time":frame.index[i], "entry_time":frame.index[entry_i], "expiry_time":frame.index[exit_i],
                     "direction":"CALL" if direction==1 else "PUT", "entry":entry, "expiry_price":exit_price,
                     "result":result, "net_units_per_1_unit":net_units})
        # Do not count overlapping trades on the same instrument.
        i = exit_i+1
    return pd.DataFrame(rows)


def metrics(trades):
    if trades.empty:
        return {"Trades":0,"Wins":0,"Losses":0,"Ties":0,"Win rate %":np.nan,"Net units / 1-unit stake":0.0}
    wl = trades[trades.result.isin(["Win","Loss"])]
    wins = int((wl.result=="Win").sum()); losses = int((wl.result=="Loss").sum())
    return {"Trades":len(trades),"Wins":wins,"Losses":losses,"Ties":int((trades.result=="Tie").sum()),
            "Win rate %":(100*wins/len(wl)) if len(wl) else np.nan,
            "Net units / 1-unit stake":float(trades.net_units_per_1_unit.sum())}


st.subheader("The strategy being tested")
st.markdown("""
**Trend Pullback Confirmation**

- **CALL:** price above EMA200; EMA20 above EMA50; price pulls back into the EMA20–EMA50 zone and closes back above EMA20 on a bullish candle; RSI(14) above 50 and rising; ADX(14) at least 20; confirmation candle range no larger than 1.5 ATR.
- **PUT:** exact inverse conditions below EMA200.
- **NO TRADE:** any filter fails, the market is weak/sideways, or the candle has not completed.
""")
st.warning("This is a new test candidate, not a proven profitable system. Yahoo Finance prices are regular-market proxies, not Pocket Option OTC quotes. The expiry backtest is a simplified directional model and cannot reproduce broker pricing, execution latency, ties, or settlement rules exactly.")
st.caption("Signals are calculated from completed candles. A signal enters at the next candle open and expires at the close of the selected expiry candle. Trades on each instrument do not overlap.")

if run_scan:
    tickers = list(ALL_SYMBOLS.values())
    with st.spinner("Downloading candles for all 11 instruments in one request…"):
        try:
            raw = yf.download(tickers=tickers, period=period, interval=interval, group_by="ticker", auto_adjust=False,
                              actions=False, progress=False, threads=True)
            downloaded = flatten_yahoo(raw, tickers)
            data = {name:downloaded[ticker] for name,ticker in ALL_SYMBOLS.items() if ticker in downloaded and len(downloaded[ticker]) >= 230}
        except Exception as exc:
            st.error(f"Market-data download failed: {exc}"); data = {}
    if not data:
        st.error("No instruments returned enough usable candles. Choose a longer history window or another timeframe.")
    else:
        st.session_state["gl_data"] = data
        st.session_state["gl_scan_time"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        st.session_state["gl_period"] = period_label
        st.session_state["gl_interval"] = interval_label

if "gl_data" in st.session_state:
    data = st.session_state["gl_data"]
    st.success(f"Loaded {len(data)} of 11 instruments • {st.session_state['gl_period']} • {st.session_state['gl_interval']} • {st.session_state['gl_scan_time']}")
    missing = [x for x in ALL_SYMBOLS if x not in data]
    if missing: st.info("Not available in this download: " + ", ".join(missing))
    latest_rows, trade_rows, per_symbol = [], [], []
    for name, raw_frame in data.items():
        d = add_indicators(raw_frame)
        sig = generate_signals(d)
        last_sig = int(sig.iloc[-1]) if len(sig) else 0
        latest_rows.append({"Instrument":name,"Signal":"CALL" if last_sig==1 else "PUT" if last_sig==-1 else "NO TRADE",
                            "Close":float(d.Close.iloc[-1]),"EMA20":float(d.EMA20.iloc[-1]),"EMA50":float(d.EMA50.iloc[-1]),
                            "EMA200":float(d.EMA200.iloc[-1]),"RSI14":float(d.RSI14.iloc[-1]),"ADX14":float(d.ADX14.iloc[-1]),
                            "Last completed candle":str(d.index[-1])})
        trades = backtest_expiry(d, sig, int(expiry), float(payout))
        if not trades.empty:
            trades.insert(0,"instrument",name); trade_rows.append(trades)
        per_symbol.append({"Instrument":name, **metrics(trades)})
    st.subheader("Latest signals — all available instruments")
    st.dataframe(pd.DataFrame(latest_rows).sort_values("Instrument"), use_container_width=True, hide_index=True)
    all_trades = pd.concat(trade_rows, ignore_index=True) if trade_rows else pd.DataFrame()
    st.subheader(f"Historical expiry test — {expiry} candle(s), {payout:.0f}% payout assumption")
    summary = metrics(all_trades)
    breakeven = 100/(1+float(payout)/100)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Trades", summary["Trades"]); c2.metric("Win rate", "—" if pd.isna(summary["Win rate %"]) else f"{summary['Win rate %']:.1f}%")
    c3.metric("Break-even win rate", f"{breakeven:.1f}%"); c4.metric("Net units", f"{summary['Net units / 1-unit stake']:.2f}")
    st.caption("Break-even assumes a winning trade earns the selected payout and a losing trade loses the full stake. Ties are excluded from the win-rate denominator and counted as zero units.")
    st.dataframe(pd.DataFrame(per_symbol), use_container_width=True, hide_index=True)
    if not all_trades.empty:
        st.subheader("Historical trade log")
        st.dataframe(all_trades.sort_values("signal_time", ascending=False), use_container_width=True, hide_index=True)
        st.download_button("Download trade log (CSV)", all_trades.to_csv(index=False).encode("utf-8"), "greenlight_trend_pullback_trades.csv", "text/csv")
    else:
        st.info("No historical entries met every rule in this sample. That is a valid result; do not loosen filters just to create trades.")
else:
    st.info("Press **RUN 11-INSTRUMENT SCAN** to test the strategy on the selected markets and timeframe.")

st.divider()
st.caption("Research and alerts only. No trades are placed. Past simulated results do not predict future performance. Do not use the Yahoo feed as a substitute for Pocket Option OTC settlement prices.")
