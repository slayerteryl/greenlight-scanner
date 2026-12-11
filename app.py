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
CRYPTO = {
    "BTC/USD": "BTC-USD", "ETH/USD": "ETH-USD",
    "SOL/USD": "SOL-USD", "XRP/USD": "XRP-USD",
}
ALL_SYMBOLS = {**FX, **CRYPTO}

STRATEGIES = [
    "Bollinger 30/2 + RSI 13 mean reversion",
    "MACD 12/26/9 + EMA200 + S/R retest",
    "Combined confirmation (BB/RSI + MACD/S/R)",
]

st.title("🟢 Greenlight — 11-Instrument / 3-Strategy Scanner")
st.caption("Three strategies scan all 11 instruments together. Regular-market Yahoo data only; research/backtesting only; no orders are placed.")

with st.sidebar:
    st.header("Scan settings")
    interval_label = st.selectbox("Candle timeframe", ["1 minute", "5 minutes", "15 minutes", "1 hour", "1 day"], index=1)
    interval_map = {"1 minute": "1m", "5 minutes": "5m", "15 minutes": "15m", "1 hour": "60m", "1 day": "1d"}
    interval = interval_map[interval_label]
    if interval == "1m":
        period_options = ["7 days"]
    elif interval in ("5m", "15m"):
        period_options = ["60 days"]
    elif interval == "60m":
        period_options = ["60 days", "1 year", "2 years"]
    else:
        period_options = ["1 year", "2 years", "5 years", "10 years"]
    period_label = st.selectbox("Historical data window", period_options, index=len(period_options) - 1)
    period_map = {"7 days": "7d", "60 days": "60d", "1 year": "1y", "2 years": "2y", "5 years": "5y", "10 years": "10y"}
    period = period_map[period_label]
    cost_bps = st.number_input("Estimated round-trip trading cost (basis points)", min_value=0.0, max_value=100.0, value=3.0, step=0.5)
    run_scan = st.button("RUN FULL 11 × 3 SCAN", type="primary", use_container_width=True)
    st.caption("Typical Yahoo Finance history limits: 1m about 7 days, 5m/15m about 60 days, hourly up to about 2 years, daily up to 10 years.")

def flatten_yahoo(raw, tickers):
    result = {}
    if raw is None or raw.empty:
        return result
    if isinstance(raw.columns, pd.MultiIndex):
        lvl0 = set(map(str, raw.columns.get_level_values(0)))
        ohlc = {"Open", "High", "Low", "Close", "Adj Close", "Volume"}
        if lvl0 & ohlc:
            for ticker in tickers:
                cols = [c for c in raw.columns if str(c[1]) == ticker]
                if cols:
                    frame = raw.loc[:, cols].copy()
                    frame.columns = [str(c[0]) for c in cols]
                    result[ticker] = frame
        else:
            for ticker in tickers:
                cols = [c for c in raw.columns if str(c[0]) == ticker]
                if cols:
                    frame = raw.loc[:, cols].copy()
                    frame.columns = [str(c[1]) for c in cols]
                    result[ticker] = frame
    else:
        result[tickers[0]] = raw.copy()
    for ticker, frame in list(result.items()):
        frame = frame.rename(columns=lambda x: str(x).title())
        needed = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in frame.columns]
        if "Close" not in needed or "Open" not in needed:
            result.pop(ticker, None)
            continue
        frame = frame[needed].copy()
        for col in needed:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        if "High" not in frame: frame["High"] = frame["Close"]
        if "Low" not in frame: frame["Low"] = frame["Close"]
        if "Volume" not in frame: frame["Volume"] = 0.0
        frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        result[ticker] = frame
    return result

def approximate_volume_profile(frame, lookback=50, bins=24, value_fraction=0.70):
    """
    Approximate a rolling volume profile by assigning each candle's volume
    to its typical price (H+L+C)/3. OHLCV cannot reproduce true bid/ask
    volume-at-price or order-flow delta.
    """
    n = len(frame)
    poc = np.full(n, np.nan)
    val = np.full(n, np.nan)
    vah = np.full(n, np.nan)
    typical = ((frame["High"] + frame["Low"] + frame["Close"]) / 3).to_numpy(float)
    volume = frame["Volume"].fillna(0).to_numpy(float)

    for i in range(lookback - 1, n):
        lo = i - lookback + 1
        prices = typical[lo:i+1]
        vols = volume[lo:i+1]
        valid = np.isfinite(prices) & np.isfinite(vols) & (vols >= 0)
        prices, vols = prices[valid], vols[valid]
        if len(prices) < max(10, lookback // 2):
            continue
        pmin, pmax = float(np.min(prices)), float(np.max(prices))
        if pmax <= pmin:
            poc[i] = val[i] = vah[i] = pmin
            continue
        hist, edges = np.histogram(prices, bins=bins, range=(pmin, pmax), weights=vols)
        if not np.isfinite(hist).all() or hist.sum() <= 0:
            # Volume unavailable (common with some FX feeds): use a price-only
            # distribution and explicitly label it as a fallback proxy.
            hist, _ = np.histogram(prices, bins=bins, range=(pmin, pmax))
        if hist.sum() <= 0:
            continue
        center = (edges[:-1] + edges[1:]) / 2
        p = int(np.argmax(hist))
        included = {p}
        total = hist[p]
        left, right = p - 1, p + 1
        target = hist.sum() * value_fraction
        while total < target and (left >= 0 or right < bins):
            lv = hist[left] if left >= 0 else -1
            rv = hist[right] if right < bins else -1
            if rv > lv:
                included.add(right); total += hist[right]; right += 1
            elif left >= 0:
                included.add(left); total += hist[left]; left -= 1
            else:
                break
        idx = sorted(included)
        poc[i] = center[p]
        val[i] = edges[idx[0]]
        vah[i] = edges[idx[-1] + 1]
    return pd.DataFrame({"VP_POC": poc, "VP_VAL": val, "VP_VAH": vah}, index=frame.index)

def add_indicators(frame):
    d = frame.copy()
    c = d["Close"]
    d["EMA200"] = c.ewm(span=200, adjust=False).mean()
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d["MACD"] = macd
    d["MACD_SIGNAL"] = macd.ewm(span=9, adjust=False).mean()
    # Bollinger Bands: 30-period simple average, two standard deviations.
    d["BB_MID"] = c.rolling(30).mean()
    bb_std = c.rolling(30).std(ddof=0)
    d["BB_UPPER"] = d["BB_MID"] + 2.0 * bb_std
    d["BB_LOWER"] = d["BB_MID"] - 2.0 * bb_std
    d["BB_WIDTH"] = (d["BB_UPPER"] - d["BB_LOWER"]) / d["BB_MID"].replace(0, np.nan)
    # RSI 13 using Wilder-style exponential smoothing.
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/13, adjust=False, min_periods=13).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/13, adjust=False, min_periods=13).mean()
    rs = gain / loss.replace(0, np.nan)
    d["RSI13"] = 100 - (100 / (1 + rs))
    d.loc[(loss == 0) & (gain > 0), "RSI13"] = 100
    d.loc[(gain == 0) & (loss > 0), "RSI13"] = 0
    d["ATR14"] = (d["High"] - d["Low"]).rolling(14).mean()
    # Prior 20-bar support/resistance excludes the current candle (no look-ahead).
    d["SUPPORT20"] = d["Low"].shift(1).rolling(20).min()
    d["RESISTANCE20"] = d["High"].shift(1).rolling(20).max()
    # A narrow-band squeeze filter: block the lowest 15% of recent BB widths.
    d["BB_WIDTH_FLOOR"] = d["BB_WIDTH"].rolling(100, min_periods=40).quantile(0.15)
    return d

def bollinger_rsi_signals(d):
    """Transcript rules: BB(30,2) excursion plus RSI(13) extreme; avoid tight squeezes."""
    lower = (d["Close"] < d["BB_LOWER"]) & (d["RSI13"] < 25)
    upper = (d["Close"] > d["BB_UPPER"]) & (d["RSI13"] > 75)
    squeeze = d["BB_WIDTH"].notna() & d["BB_WIDTH_FLOOR"].notna() & (d["BB_WIDTH"] <= d["BB_WIDTH_FLOOR"])
    sig = np.select([lower & ~squeeze, upper & ~squeeze], [1, -1], default=0)
    return pd.Series(sig, index=d.index, dtype=int)

def macd_ema_support_resistance_signals(d):
    """Trend-filtered retest: EMA200 direction, 20-bar S/R touch, MACD signal cross."""
    m, signal = d["MACD"], d["MACD_SIGNAL"]
    cross_up = (m.shift(1) <= signal.shift(1)) & (m > signal)
    cross_down = (m.shift(1) >= signal.shift(1)) & (m < signal)
    atr = d["ATR14"]
    tolerance = atr * 0.25
    support_touch = (d["Low"] <= d["SUPPORT20"] + tolerance) & (d["Close"] >= d["SUPPORT20"])
    resistance_touch = (d["High"] >= d["RESISTANCE20"] - tolerance) & (d["Close"] <= d["RESISTANCE20"])
    bullish_candle = d["Close"] > d["Open"]
    bearish_candle = d["Close"] < d["Open"]
    # Require MACD crossover in pullback zone, matching the video's stated rule.
    call = (d["Close"] > d["EMA200"]) & support_touch & bullish_candle & cross_up & (m < 0) & (signal < 0)
    put = (d["Close"] < d["EMA200"]) & resistance_touch & bearish_candle & cross_down & (m > 0) & (signal > 0)
    return pd.Series(np.select([call, put], [1, -1], default=0), index=d.index, dtype=int)

def combined_confirmation_signals(bb_signal, macd_signal):
    """Only issue a direction when both independent strategies agree on this candle."""
    same_long = (bb_signal == 1) & (macd_signal == 1)
    same_short = (bb_signal == -1) & (macd_signal == -1)
    return pd.Series(np.select([same_long, same_short], [1, -1], default=0), index=bb_signal.index, dtype=int)

def make_signals(data):
    enriched = {name: add_indicators(frame) for name, frame in data.items()}
    rows = []
    for name, d in enriched.items():
        bb = bollinger_rsi_signals(d)
        macd_sr = macd_ema_support_resistance_signals(d)
        combined = combined_confirmation_signals(bb, macd_sr)
        x = pd.DataFrame(index=d.index)
        x["instrument"] = name
        x["close"] = d["Close"]
        x[STRATEGIES[0]] = bb
        x[STRATEGIES[1]] = macd_sr
        x[STRATEGIES[2]] = combined
        rows.append(x.reset_index(names="timestamp"))
    return pd.concat(rows, ignore_index=True), enriched

def backtest_macd(frame, signal, cost):
    d = frame
    sig = pd.Series(signal, index=d.index).fillna(0).astype(int)
    entry = d["Open"].shift(-1)
    exit_ = d["Close"].shift(-1)
    gross = ((exit_ / entry) - 1) * sig
    net = gross - cost
    trades = pd.DataFrame({"timestamp":d.index, "direction":sig, "entry":entry, "exit":exit_,
                           "gross_return":gross, "net_return":net})
    trades = trades[(trades.direction != 0) & trades.entry.notna() & trades.exit.notna()].copy()
    trades["result"] = np.where(trades.net_return > 0, "Win", "Loss")
    return trades

def backtest_kmer(frame, signal, stops, targets, cost, max_hold=50):
    """Stop beyond failed-auction extreme; 1.5R target; conservative stop-first tie handling."""
    d = frame
    sig = pd.Series(signal, index=d.index).fillna(0).astype(int)
    stops = pd.Series(stops, index=d.index)
    targets = pd.Series(targets, index=d.index)
    rows = []
    for i in np.where(sig.to_numpy() != 0)[0]:
        if i + 1 >= len(d): 
            continue
        direction = int(sig.iloc[i])
        entry = float(d["Open"].iloc[i+1])
        stop = float(stops.iloc[i]) if pd.notna(stops.iloc[i]) else np.nan
        target = float(targets.iloc[i]) if pd.notna(targets.iloc[i]) else np.nan
        if not np.isfinite(stop) or not np.isfinite(target):
            continue
        if (direction == 1 and not (stop < entry < target)) or (direction == -1 and not (target < entry < stop)):
            continue
        exit_price, exit_time, exit_reason = None, None, "time exit"
        last = min(len(d)-1, i+1+max_hold)
        for k in range(i+1, last+1):
            hi, lo = float(d["High"].iloc[k]), float(d["Low"].iloc[k])
            if direction == 1:
                stop_hit, target_hit = lo <= stop, hi >= target
            else:
                stop_hit, target_hit = hi >= stop, lo <= target
            if stop_hit:
                exit_price, exit_time, exit_reason = stop, d.index[k], "stop"
                break
            if target_hit:
                exit_price, exit_time, exit_reason = target, d.index[k], "1.5R target"
                break
        if exit_price is None:
            exit_price, exit_time = float(d["Close"].iloc[last]), d.index[last]
        gross = ((exit_price / entry) - 1) * direction
        net = gross - cost
        rows.append({"timestamp":d.index[i], "exit_timestamp":exit_time, "direction":direction,
                     "entry":entry, "stop":stop, "target":target, "exit":exit_price,
                     "exit_reason":exit_reason, "gross_return":gross, "net_return":net})
    trades = pd.DataFrame(rows)
    if not trades.empty:
        trades["result"] = np.where(trades.net_return > 0, "Win", "Loss")
    return trades

def summarize(trades):
    if trades.empty:
        return {"Trades":0, "Wins":0, "Losses":0, "Win rate %":np.nan,
                "Net return %":0.0, "Avg trade %":np.nan, "Profit factor":np.nan}
    wins = trades.loc[trades.net_return > 0, "net_return"]
    losses = trades.loc[trades.net_return < 0, "net_return"]
    pf = wins.sum()/abs(losses.sum()) if len(losses) and losses.sum()!=0 else np.inf if len(wins) else np.nan
    return {"Trades":len(trades), "Wins":int((trades.net_return>0).sum()),
            "Losses":int((trades.net_return<=0).sum()), "Win rate %":100*(trades.net_return>0).mean(),
            "Net return %":100*((1+trades.net_return).prod()-1),
            "Avg trade %":100*trades.net_return.mean(), "Profit factor":pf}

def run_backtests(data, enriched, signal_panel, cost):
    rows, all_trades = [], []
    panel = signal_panel.set_index(["instrument", "timestamp"])
    for strat in STRATEGIES:
        strat_trades = []
        for instrument, frame in enriched.items():
            try:
                block = panel.loc[instrument].reindex(frame.index)
                sig = block[strat].fillna(0)
            except KeyError:
                sig = pd.Series(0, index=frame.index)
            trades = backtest_macd(frame, sig, cost)
            if not trades.empty:
                trades["instrument"] = instrument
                trades["strategy"] = strat
                strat_trades.append(trades)
        combined = pd.concat(strat_trades, ignore_index=True) if strat_trades else pd.DataFrame()
        if not combined.empty:
            combined = combined.sort_values("timestamp")
            split_time = combined["timestamp"].quantile(0.70)
            train = combined[combined.timestamp <= split_time]
            test = combined[combined.timestamp > split_time]
        else:
            train, test = pd.DataFrame(), pd.DataFrame()
        row = {"Strategy":strat, "All-history trades":len(combined)}
        row.update({"OOS "+k:v for k,v in summarize(test).items()})
        row["OOS split begins"] = str(test.timestamp.min()) if not test.empty else "Insufficient data"
        row["In-sample trades"] = len(train)
        rows.append(row)
        if not combined.empty:
            all_trades.append(combined)
    return pd.DataFrame(rows), (pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame())

st.markdown("### The three strategies")
st.markdown("""
**1. Bollinger Bands (30, 2) + RSI (13) mean reversion**
- CALL: candle closes below the lower band and RSI is below 25.
- PUT: candle closes above the upper band and RSI is above 75.
- Avoids the tightest Bollinger squeeze conditions. The video's divergence discussion is treated as additional context, not a mandatory entry rule.

**2. MACD (12, 26, 9) + 200 EMA + support/resistance retest**
- CALL: price is above EMA200, retests prior 20-bar support, closes bullish, and MACD crosses upward with both lines below zero.
- PUT: price is below EMA200, retests prior 20-bar resistance, closes bearish, and MACD crosses downward with both lines above zero.

**3. Combined confirmation**
- CALL or PUT only when strategies 1 and 2 produce the same direction on the same completed candle. This will naturally produce fewer signals.
""")
st.warning("The video's claimed win rates are not independently verified. Greenlight tests these rules on Yahoo Finance regular-market FX/crypto data, not Pocket Option OTC quotes. The combined strategy requires exact same-candle agreement and may produce very few trades. Backtests are simplified next-candle tests, not broker-executable simulations; no strategy guarantees a 70% win rate or profits.")
st.caption("All indicators use completed candles. The support/resistance levels use prior candles only to avoid look-ahead. Scanner does not submit orders.")

if run_scan:
    tickers = list(ALL_SYMBOLS.values())
    with st.spinner("Downloading historical candles for all 11 instruments together…"):
        try:
            raw = yf.download(tickers=tickers, period=period, interval=interval,
                              group_by="ticker", auto_adjust=False, actions=False,
                              progress=False, threads=True)
            downloaded = flatten_yahoo(raw, tickers)
            data = {name:downloaded[ticker] for name,ticker in ALL_SYMBOLS.items()
                    if ticker in downloaded and len(downloaded[ticker]) >= 80}
        except Exception as exc:
            st.error(f"Market-data download failed: {exc}")
            data = {}
    if not data:
        st.error("No usable data was returned. Check the data provider or choose a different timeframe/history window.")
    else:
        st.session_state["gl_data"] = data
        st.session_state["gl_download_time"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        st.session_state["gl_interval"] = interval_label
        st.session_state["gl_period"] = period_label

if "gl_data" in st.session_state:
    data = st.session_state["gl_data"]
    st.success(f"Loaded {len(data)} of 11 instruments together • {st.session_state['gl_period']} • {st.session_state['gl_interval']} • {st.session_state['gl_download_time']}")
    missing = [name for name in ALL_SYMBOLS if name not in data]
    if missing:
        st.warning("No usable candles returned for: " + ", ".join(missing))
    signals, enriched = make_signals(data)
    latest = signals.sort_values("timestamp").groupby("instrument", as_index=False).tail(1).copy()
    for strat in STRATEGIES:
        latest[strat] = latest[strat].map({1:"CALL", -1:"PUT", 0:"NO TRADE"})
    st.subheader("Latest signals — all instruments × all three strategies")
    st.dataframe(latest[["instrument"]+STRATEGIES].sort_values("instrument"), use_container_width=True, hide_index=True)

    st.subheader("Strategy agreement")
    agreement = []
    for _, row in latest.iterrows():
        vals = [row[s] for s in STRATEGIES]
        agreement.append({"Instrument":row["instrument"], "CALL strategies":vals.count("CALL"),
                          "PUT strategies":vals.count("PUT"),
                          "Combined view":"CALL consensus" if vals.count("CALL") == 3 else
                                          "PUT consensus" if vals.count("PUT") == 3 else "NO 3-OF-3 CONSENSUS"})
    st.dataframe(pd.DataFrame(agreement).sort_values("Instrument"), use_container_width=True, hide_index=True)

    cost = float(cost_bps)/10000
    with st.spinner("Testing all three strategies across the downloaded history…"):
        perf, trades = run_backtests(data, enriched, signals, cost)
    st.subheader("Historical performance — chronological 70/30 split")
    if not perf.empty:
        st.dataframe(perf, use_container_width=True, hide_index=True)
        st.caption("All three strategies use next-candle open entry and next-candle close exit for a one-candle test. Costs are subtracted from every trade. These are simplified signal tests, not broker-executable simulations.")
        if not trades.empty:
            st.subheader("Per-instrument results")
            per_rows = []
            for (strategy, instrument), group in trades.groupby(["strategy","instrument"]):
                split = group["timestamp"].quantile(0.70)
                oos = group[group.timestamp > split]
                per_rows.append({"Strategy":strategy, "Instrument":instrument, **summarize(oos)})
            if per_rows:
                st.dataframe(pd.DataFrame(per_rows), use_container_width=True, hide_index=True)
            st.subheader("Historical trade log")
            st.dataframe(trades.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
            st.download_button("Download historical trade log (CSV)", trades.to_csv(index=False).encode("utf-8"),
                               "greenlight_historical_trades.csv", "text/csv")
            st.download_button("Download performance summary (CSV)", perf.to_csv(index=False).encode("utf-8"),
                               "greenlight_performance.csv", "text/csv")
    else:
        st.info("No strategy trades were generated from the downloaded history.")
else:
    st.info("Press **RUN FULL 11 × 3 SCAN** to download all 11 instruments together and calculate all three strategies.")

st.divider()
st.caption("Research tool only. It does not place trades or guarantee profitable signals. Backtests are simplified and are not a forecast of future results.")
