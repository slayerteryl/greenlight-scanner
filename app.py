import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timezone

st.set_page_config(page_title="Greenlight Scanner", page_icon="🟢", layout="wide")

# Greenlight: 11 instruments, scanned together, across five strategies including the user's original setup.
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
    "Trend following",
    "Relative-strength momentum",
    "Donchian channel breakout",
    "RSI + Bollinger mean reversion",
    "Greenlight personal: SMA 7/20 + MACD 16/20/7",
]

st.title("🟢 Greenlight — 11-Instrument / 5-Strategy Scanner")
st.caption("Regular-market data • All 11 instruments in one scan • Five strategies including your personal setup • Research/backtesting only; no orders are placed.")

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
    min_history = st.number_input("Minimum out-of-sample trades to flag a strategy", min_value=5, max_value=500, value=30, step=5)
    st.caption("History choices follow typical provider limits: 1m about 7 days, 5m/15m about 60 days, hourly up to about 2 years, daily up to 10 years.")
    run_scan = st.button("RUN FULL 11 × 5 SCAN", type="primary", use_container_width=True)

def flatten_yahoo(raw, tickers):
    """Normalize yfinance's single- and multi-ticker output to {ticker: OHLCV frame}."""
    result = {}
    if raw is None or raw.empty:
        return result
    if isinstance(raw.columns, pd.MultiIndex):
        # yfinance may return (Price, Ticker) or (Ticker, Price).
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
        frame = frame.dropna(subset=["Open", "High", "Low", "Close"])
        frame = frame[~frame.index.duplicated(keep="last")].sort_index()
        result[ticker] = frame
    return result

def rsi(series, length=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/length, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/length, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def indicators(frame):
    d = frame.copy()
    c = d["Close"]
    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()
    d["MOM20"] = c.pct_change(20)
    d["RSI14"] = rsi(c, 14)
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std(ddof=0)
    d["BB_UPPER"] = mid + 2 * sd
    d["BB_LOWER"] = mid - 2 * sd
    d["DON_HIGH"] = d["High"].shift(1).rolling(20).max()
    d["DON_LOW"] = d["Low"].shift(1).rolling(20).min()
    d["PREV_CLOSE"] = c.shift(1)
    # Original Greenlight indicators: SMA 7/20 and MACD 16/20/7.
    d["SMA7"] = c.rolling(7).mean()
    d["SMA20"] = c.rolling(20).mean()
    macd_line = c.ewm(span=16, adjust=False).mean() - c.ewm(span=20, adjust=False).mean()
    d["MACD_LINE"] = macd_line
    d["MACD_SIGNAL"] = macd_line.ewm(span=7, adjust=False).mean()
    return d

def personal_greenlight_signals(d):
    """
    Original sequence: MACD(16,20) crosses its 7-period signal line first;
    later SMA7 crosses SMA20 in the same direction; the immediately following
    completed candle confirms with a matching candle body. Signal is emitted
    at confirmation close. Backtest enters next candle open and exits its close.
    No maximum delay between MACD and SMA crosses was specified.
    """
    out = np.zeros(len(d), dtype=int)
    armed = 0
    sma_wait = 0
    for i in range(1, len(d)):
        pm, ps = d["MACD_LINE"].iloc[i-1], d["MACD_SIGNAL"].iloc[i-1]
        cm, cs = d["MACD_LINE"].iloc[i], d["MACD_SIGNAL"].iloc[i]
        pf, pl = d["SMA7"].iloc[i-1], d["SMA20"].iloc[i-1]
        cf, cl = d["SMA7"].iloc[i], d["SMA20"].iloc[i]
        macd_dir = 0
        if all(pd.notna(v) for v in (pm, ps, cm, cs)):
            if pm <= ps and cm > cs: macd_dir = 1
            elif pm >= ps and cm < cs: macd_dir = -1
        if macd_dir:
            armed, sma_wait = macd_dir, 0
            continue
        if armed and all(pd.notna(v) for v in (pf, pl, cf, cl)):
            sma_dir = 1 if pf <= pl and cf > cl else -1 if pf >= pl and cf < cl else 0
            if sma_dir:
                sma_wait = armed if sma_dir == armed else 0
                if sma_dir != armed: armed = 0
                continue
        if sma_wait:
            o, c = d["Open"].iloc[i], d["Close"].iloc[i]
            if (sma_wait == 1 and c > o) or (sma_wait == -1 and c < o):
                out[i] = sma_wait
            armed, sma_wait = 0, 0
    return pd.Series(out, index=d.index, dtype=int)


def make_signals(data):
    """Return one row per timestamp/instrument with each strategy's direction."""
    enriched = {name: indicators(frame) for name, frame in data.items()}
    # Align 20-bar returns across instruments for cross-sectional relative strength.
    mom = pd.DataFrame({name: frame["MOM20"] for name, frame in enriched.items()}).sort_index()
    rows = []
    for name, d in enriched.items():
        x = pd.DataFrame(index=d.index)
        x["instrument"] = name
        x["close"] = d["Close"]
        x["Trend following"] = np.select(
            [(d["EMA20"] > d["EMA50"]) & (d["Close"] > d["EMA20"]),
             (d["EMA20"] < d["EMA50"]) & (d["Close"] < d["EMA20"])],
            [1, -1], default=0)
        # Relative strength: top/bottom quartile across the same timestamp.
        rank = mom.rank(axis=1, pct=True)
        aligned_rank = rank[name].reindex(d.index)
        aligned_mom = mom[name].reindex(d.index)
        x["Relative-strength momentum"] = np.select(
            [(aligned_rank >= 0.75) & (aligned_mom > 0),
             (aligned_rank <= 0.25) & (aligned_mom < 0)],
            [1, -1], default=0)
        x["Donchian channel breakout"] = np.select(
            [(d["Close"] > d["DON_HIGH"]) & (d["Close"] > d["EMA20"]),
             (d["Close"] < d["DON_LOW"]) & (d["Close"] < d["EMA20"])],
            [1, -1], default=0)
        bullish_reversal = d["Close"] > d["Open"]
        bearish_reversal = d["Close"] < d["Open"]
        x["RSI + Bollinger mean reversion"] = np.select(
            [(d["Close"] < d["BB_LOWER"]) & (d["RSI14"] <= 30) & bullish_reversal,
             (d["Close"] > d["BB_UPPER"]) & (d["RSI14"] >= 70) & bearish_reversal],
            [1, -1], default=0)
        x["Greenlight personal: SMA 7/20 + MACD 16/20/7"] = personal_greenlight_signals(d)
        rows.append(x.reset_index(names="timestamp"))
    return pd.concat(rows, ignore_index=True), enriched

def backtest_one(frame, signal, cost):
    """Signal at candle close; enter next candle open, exit following candle close."""
    d = frame.copy()
    sig = pd.Series(signal, index=d.index).fillna(0).astype(int)
    entry = d["Open"].shift(-1)
    exit_ = d["Close"].shift(-1)
    gross = (exit_ / entry) - 1
    net = gross - cost
    trades = pd.DataFrame({
        "timestamp": d.index,
        "direction": sig,
        "entry": entry,
        "exit": exit_,
        "gross_return": gross,
        "net_return": net * sig,
    })
    trades = trades[(trades["direction"] != 0) & trades["entry"].notna() & trades["exit"].notna()].copy()
    trades["result"] = np.where(trades["net_return"] > 0, "Win", "Loss")
    return trades

def summarize(trades):
    if trades.empty:
        return {"Trades": 0, "Wins": 0, "Losses": 0, "Win rate %": np.nan,
                "Net return %": 0.0, "Avg trade %": np.nan, "Profit factor": np.nan}
    wins = trades.loc[trades.net_return > 0, "net_return"]
    losses = trades.loc[trades.net_return < 0, "net_return"]
    pf = wins.sum() / abs(losses.sum()) if len(losses) and losses.sum() != 0 else np.inf if len(wins) else np.nan
    # Compound individual trade returns; not a portfolio allocation simulation.
    compounded = (1 + trades["net_return"]).prod() - 1
    return {"Trades": len(trades), "Wins": int((trades.net_return > 0).sum()),
            "Losses": int((trades.net_return <= 0).sum()),
            "Win rate %": 100 * (trades.net_return > 0).mean(),
            "Net return %": 100 * compounded,
            "Avg trade %": 100 * trades.net_return.mean(),
            "Profit factor": pf}

def run_backtests(data, enriched, cost):
    all_rows, all_trades = [], []
    # Build the signal panel once across the full universe so relative strength
    # remains genuinely cross-sectional during historical testing.
    signal_panel, _ = make_signals(data)
    signal_panel = signal_panel.set_index(["instrument", "timestamp"])
    for strat in STRATEGIES:
        strategy_trades = []
        for instrument, frame in enriched.items():
            # The signal is evaluated at each bar close. Backtest excludes last unusable entry.
            try:
                sig = signal_panel.loc[instrument][strat].reindex(frame.index).fillna(0)
            except KeyError:
                sig = pd.Series(0, index=frame.index)
            trades = backtest_one(frame, sig, cost)
            if not trades.empty:
                trades["instrument"] = instrument
                trades["strategy"] = strat
                strategy_trades.append(trades)
        combined = pd.concat(strategy_trades, ignore_index=True) if strategy_trades else pd.DataFrame()
        if not combined.empty:
            combined = combined.sort_values("timestamp")
            split_time = combined["timestamp"].quantile(0.70)
            train = combined[combined.timestamp <= split_time]
            test = combined[combined.timestamp > split_time]
        else:
            train, test = pd.DataFrame(), pd.DataFrame()
        row = {"Strategy": strat, "All-history trades": len(combined)}
        row.update({"OOS " + k: v for k, v in summarize(test).items()})
        row["OOS split begins"] = str(test.timestamp.min()) if not test.empty else "Insufficient data"
        row["In-sample trades"] = len(train)
        all_rows.append(row)
        if not combined.empty:
            all_trades.append(combined)
    return pd.DataFrame(all_rows), (pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame())

def pct_fmt(v):
    return "—" if pd.isna(v) else f"{v:.2f}%"

st.markdown("### What this scanner does")
st.write("Downloads the selected historical window for all 11 instruments in one grouped request, then evaluates all five strategies on every instrument. Relative strength compares instruments against one another at matching timestamps.")
st.warning("Historical performance is a research test, not a forecast. Results do not establish future profitability. Yahoo Finance is a third-party regular-market data source; its coverage, timestamps, spreads and fills may differ from your broker, especially Pocket Option OTC.")

if run_scan:
    tickers = list(ALL_SYMBOLS.values())
    with st.spinner("Downloading historical candles for all 11 instruments together…"):
        try:
            raw = yf.download(
                tickers=tickers, period=period, interval=interval,
                group_by="ticker", auto_adjust=False, actions=False,
                progress=False, threads=True
            )
            downloaded = flatten_yahoo(raw, tickers)
            data = {name: downloaded[ticker] for name, ticker in ALL_SYMBOLS.items() if ticker in downloaded and len(downloaded[ticker]) >= 80}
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
        latest[strat] = latest[strat].map({1: "CALL", -1: "PUT", 0: "NO TRADE"})
    st.subheader("Latest signals — all instruments × all five strategies")
    display_cols = ["instrument"] + STRATEGIES
    st.dataframe(latest[display_cols].sort_values("instrument"), use_container_width=True, hide_index=True)
    st.subheader("Strategy agreement by instrument")
    agreement_rows = []
    for _, row in latest.iterrows():
        vals = [row[s] for s in STRATEGIES]
        calls, puts = vals.count("CALL"), vals.count("PUT")
        verdict = "CALL agreement" if calls >= 2 and calls > puts else "PUT agreement" if puts >= 2 and puts > calls else "NO AGREEMENT"
        agreement_rows.append({"Instrument": row["instrument"], "CALL strategies": calls, "PUT strategies": puts, "Combined view": verdict})
    st.dataframe(pd.DataFrame(agreement_rows).sort_values("Instrument"), use_container_width=True, hide_index=True)

    st.subheader("Historical performance — chronological 70/30 split")
    cost = float(cost_bps) / 10000
    with st.spinner("Testing all four strategies across all downloaded history…"):
        perf, trades = run_backtests(data, enriched, cost)
    if not perf.empty:
        st.dataframe(perf, use_container_width=True, hide_index=True)
        st.caption("The final 30% of each strategy's chronological trades is the out-of-sample segment. Net returns subtract the configured round-trip cost. This simplified one-candle test does not model realistic execution, variable spreads, slippage, financing or portfolio risk.")
        st.subheader("Per-instrument out-of-sample results")
        per_rows = []
        if not trades.empty:
            for (strategy, instrument), group in trades.groupby(["strategy", "instrument"]):
                split = group["timestamp"].quantile(0.70)
                oos = group[group.timestamp > split]
                stats = summarize(oos)
                per_rows.append({"Strategy": strategy, "Instrument": instrument, **stats})
        if per_rows:
            st.dataframe(pd.DataFrame(per_rows), use_container_width=True, hide_index=True)
        if not trades.empty:
            st.subheader("Historical trade log")
            st.dataframe(trades.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
            st.download_button("Download complete historical trade log (CSV)", trades.to_csv(index=False).encode("utf-8"), "greenlight_historical_trades.csv", "text/csv")
            st.download_button("Download performance summary (CSV)", perf.to_csv(index=False).encode("utf-8"), "greenlight_performance.csv", "text/csv")
    else:
        st.info("No strategy trades were generated from the downloaded history.")

    st.subheader("The five strategies")
    st.markdown("""
1. **Trend following:** EMA20/EMA50 alignment with price confirmation.
2. **Relative-strength momentum:** ranks 20-candle returns across all available instruments; strongest positive group signals CALL and weakest negative group signals PUT.
3. **Donchian channel breakout:** close breaks the previous 20-candle high/low with EMA20 confirmation.
4. **RSI + Bollinger mean reversion:** price closes outside the 20-period, 2-standard-deviation band, RSI is extreme, and the candle shows a reversal.
5. **Your original Greenlight strategy:** MACD(16,20,7) crossover first, then a later SMA7/SMA20 crossover in the same direction, then confirmation by the immediately following candle. No maximum delay between the first two crosses was specified. Use 1-minute candles for the original one-minute simulated expiry.
""")
else:
    st.info("Press **RUN FULL 11 × 5 SCAN** to download all 11 instruments together and calculate every strategy and historical test.")

st.divider()
st.caption("Research tool only. It does not place trades or guarantee profitable signals. A historical win rate is not a probability that the next signal will win.")
