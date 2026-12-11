from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="GREENLIGHT", page_icon="🟢", layout="wide")

# Fixed strategy set: do not change these without evidence from out-of-sample tests.
FOREX = ["EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD", "USD/CAD", "USD/CHF", "NZD/USD"]
CRYPTO = ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD"]
TIMEFRAMES = {"1 minute": "1min", "5 minutes": "5min", "15 minutes": "15min"}
STRATEGIES = [
    "Time-series momentum / trend following",
    "Cross-sectional momentum / relative strength",
    "Donchian channel breakout",
    "RSI + Bollinger mean reversion",
]

st.title("🟢 GREENLIGHT")
st.caption("Multi-market scanner · four fixed strategy families · historical out-of-sample test · signal journal")
st.warning(
    "Research and alerts only. This app uses regular-market Twelve Data prices, not Pocket Option OTC quotes. "
    "It never places orders. Historical results are not guarantees of future performance."
)

with st.sidebar:
    st.header("Scanner settings")
    market_choice = st.selectbox("Watchlist", ["Forex — 7 pairs", "Crypto — 4 pairs"])
    symbols = FOREX if market_choice.startswith("Forex") else CRYPTO
    timeframe_label = st.selectbox("Candle timeframe", list(TIMEFRAMES.keys()), index=1)
    timeframe = TIMEFRAMES[timeframe_label]
    candle_count = st.select_slider("Historical candles per pair", options=[200, 300, 500], value=500)
    estimated_cost_bps = st.number_input(
        "Estimated round-trip trading cost (basis points)", min_value=0.0, max_value=100.0,
        value=2.0, step=0.5,
        help="A rough assumption for research only. Replace with realistic costs for the actual broker/instrument. It is not fetched from Pocket Option."
    )
    run_scan = st.button("🟢 SCAN ALL PAIRS + ALL FOUR STRATEGIES", type="primary", use_container_width=True)
    st.divider()
    st.caption("One batch request per watchlist. Forex and crypto are separate to stay within the free API credit allowance.")

try:
    API_KEY = st.secrets.get("TWELVE_DATA_API_KEY", "")
except Exception:
    API_KEY = ""


def _symbol_key(payload: dict, symbol: str):
    candidates = [symbol, symbol.replace("/", ""), symbol.replace("/", "_")]
    lower_map = {str(k).lower(): k for k in payload.keys()}
    for candidate in candidates:
        if candidate in payload:
            return payload[candidate]
        actual = lower_map.get(candidate.lower())
        if actual is not None:
            return payload[actual]
    return None


@st.cache_data(ttl=45, show_spinner=False)
def fetch_batch(symbol_list: tuple, interval: str, outputsize: int, key: str) -> Dict[str, pd.DataFrame]:
    if not key:
        raise RuntimeError("Missing TWELVE_DATA_API_KEY in Streamlit Secrets. Add it under Streamlit app Settings → Secrets.")
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": ",".join(symbol_list), "interval": interval,
        "outputsize": outputsize, "apikey": key, "format": "JSON",
    }
    response = requests.get(url, params=params, timeout=35)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise RuntimeError("Twelve Data returned an unexpected response format.")
    # Single-symbol response and batch response are both supported.
    if len(symbol_list) == 1 and "values" in payload:
        payload = {symbol_list[0]: payload}
    frames: Dict[str, pd.DataFrame] = {}
    for symbol in symbol_list:
        item = _symbol_key(payload, symbol)
        if not isinstance(item, dict) or "values" not in item:
            message = item.get("message", "No candle data returned") if isinstance(item, dict) else payload.get("message", "No candle data returned")
            frames[symbol] = pd.DataFrame()
            frames[symbol].attrs["error"] = str(message)
            continue
        frame = pd.DataFrame(item["values"])
        needed = {"datetime", "open", "high", "low", "close"}
        if frame.empty or not needed.issubset(frame.columns):
            frames[symbol] = pd.DataFrame()
            frames[symbol].attrs["error"] = "Response did not contain complete OHLC candle fields."
            continue
        for col in ["open", "high", "low", "close"]:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame["datetime"] = pd.to_datetime(frame["datetime"], errors="coerce", utc=True)
        frame = frame.dropna(subset=["datetime", "open", "high", "low", "close"])
        frame = frame.sort_values("datetime").drop_duplicates("datetime").reset_index(drop=True)
        # API's newest candle can still be forming; do not use it for signals.
        if len(frame) > 1:
            frame = frame.iloc[:-1].copy()
        frames[symbol] = frame.reset_index(drop=True)
    return frames


def add_indicators(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw.copy()
    c = d["close"]
    d["ema20"] = c.ewm(span=20, adjust=False).mean()
    d["ema50"] = c.ewm(span=50, adjust=False).mean()
    d["ret20"] = c.pct_change(20)
    d["rsi14"] = rsi(c, 14)
    mid = c.rolling(20).mean()
    sd = c.rolling(20).std(ddof=0)
    d["bb_mid"] = mid
    d["bb_upper"] = mid + 2 * sd
    d["bb_lower"] = mid - 2 * sd
    d["prior_high20"] = d["high"].shift(1).rolling(20).max()
    d["prior_low20"] = d["low"].shift(1).rolling(20).min()
    return d


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gains = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    losses = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gains / losses.replace(0, np.nan)
    result = 100 - (100 / (1 + rs))
    result = result.mask((losses == 0) & (gains > 0), 100)
    result = result.mask((gains == 0) & (losses > 0), 0)
    return result


def cross_sectional_returns(data: Dict[str, pd.DataFrame]) -> Dict[pd.Timestamp, Dict[str, float]]:
    """Compute each pair's trailing 20-candle return, aligned by timestamp."""
    table = {}
    for symbol, frame in data.items():
        if frame.empty or len(frame) < 22:
            continue
        indexed = frame.set_index("datetime")
        table[symbol] = indexed["close"].pct_change(20)
    if not table:
        return {}
    joined = pd.concat(table, axis=1)
    result: Dict[pd.Timestamp, Dict[str, float]] = {}
    for timestamp, row in joined.iterrows():
        values = row.dropna().to_dict()
        if len(values) >= 4:
            result[timestamp] = {str(k): float(v) for k, v in values.items()}
    return result


def get_signal(d: pd.DataFrame, strategy: str, i: int, relative: Dict[str, float] | None = None, symbol: str | None = None) -> str:
    if i < 55 or i >= len(d):
        return "NO TRADE"
    row = d.iloc[i]
    prev = d.iloc[i - 1]
    required = ["ema20", "ema50", "ret20", "rsi14", "bb_upper", "bb_lower", "prior_high20", "prior_low20"]
    if row[required].isna().any():
        return "NO TRADE"

    if strategy == STRATEGIES[0]:
        # Time-series momentum: price and 20-bar return must agree with EMA trend.
        if row.close > row.ema20 > row.ema50 and row.ret20 > 0:
            return "CALL"
        if row.close < row.ema20 < row.ema50 and row.ret20 < 0:
            return "PUT"

    elif strategy == STRATEGIES[1]:
        # Cross-sectional momentum: rank the watchlist at this timestamp.
        if not relative or symbol not in relative or len(relative) < 4:
            return "NO TRADE"
        ordered = sorted(relative.items(), key=lambda x: x[1])
        bottom = {x[0] for x in ordered[:2]}
        top = {x[0] for x in ordered[-2:]}
        ret = relative[symbol]
        if symbol in top and ret > 0:
            return "CALL"
        if symbol in bottom and ret < 0:
            return "PUT"

    elif strategy == STRATEGIES[2]:
        # Breakout of the prior 20 completed candles, with trend confirmation.
        if row.close > row.prior_high20 and row.close > row.ema20:
            return "CALL"
        if row.close < row.prior_low20 and row.close < row.ema20:
            return "PUT"

    elif strategy == STRATEGIES[3]:
        # Reversal confirmation after an extreme band/RSI excursion.
        if row.close < row.bb_lower and row.rsi14 <= 30 and row.close > row.open:
            return "CALL"
        if row.close > row.bb_upper and row.rsi14 >= 70 and row.close < row.open:
            return "PUT"
    return "NO TRADE"


def build_results(frames: Dict[str, pd.DataFrame], cost_bps: float):
    enriched = {s: add_indicators(f) for s, f in frames.items() if not f.empty}
    relative_by_time = cross_sectional_returns(enriched)
    current_rows, history_rows, data_rows = [], [], []
    for symbol in frames:
        d = enriched.get(symbol)
        if d is None or len(d) < 60:
            message = frames[symbol].attrs.get("error", "Not enough completed candles (need at least 60).")
            data_rows.append({"Pair": symbol, "Data": "UNAVAILABLE", "Details": message})
            for strategy in STRATEGIES:
                current_rows.append({"Pair": symbol, "Strategy": strategy, "Signal": "DATA UNAVAILABLE", "Candle (UTC)": "—"})
            continue
        data_rows.append({"Pair": symbol, "Data": "READY", "Details": f"{len(d)} completed candles"})
        latest_i = len(d) - 1
        for strategy in STRATEGIES:
            ts = d.iloc[latest_i]["datetime"]
            rel = relative_by_time.get(ts, {})
            sig = get_signal(d, strategy, latest_i, rel, symbol)
            current_rows.append({"Pair": symbol, "Strategy": strategy, "Signal": sig,
                                 "Candle (UTC)": ts.strftime("%Y-%m-%d %H:%M")})

        # Chronological 70/30 split. Signals in the final 30% are the out-of-sample test.
        split = int(len(d) * 0.70)
        for i in range(55, len(d) - 1):
            ts = d.iloc[i]["datetime"]
            rel = relative_by_time.get(ts, {})
            for strategy in STRATEGIES:
                sig = get_signal(d, strategy, i, rel, symbol)
                if sig == "NO TRADE":
                    continue
                entry = float(d.iloc[i + 1]["open"])
                exit_price = float(d.iloc[i + 1]["close"])
                if not np.isfinite(entry) or entry <= 0 or not np.isfinite(exit_price):
                    continue
                direction = 1 if sig == "CALL" else -1
                gross_return = direction * (exit_price / entry - 1.0)
                net_return = gross_return - (cost_bps / 10000.0)
                history_rows.append({
                    "Pair": symbol, "Strategy": strategy, "Signal": sig,
                    "Signal candle (UTC)": ts.strftime("%Y-%m-%d %H:%M"),
                    "Entry next open": entry, "Exit next close": exit_price,
                    "Gross return %": gross_return * 100,
                    "Estimated net return %": net_return * 100,
                    "Net positive": bool(net_return > 0),
                    "Sample": "Out-of-sample" if i >= split else "In-sample",
                })
    return pd.DataFrame(current_rows), pd.DataFrame(history_rows), pd.DataFrame(data_rows)


def performance_summary(history: pd.DataFrame, sample: str) -> pd.DataFrame:
    cols = ["Strategy", "Trades", "Net winners", "Net losers", "Win rate %", "Average net return %", "Total net return %", "Profit factor"]
    if history.empty:
        return pd.DataFrame(columns=cols)
    h = history[history["Sample"] == sample].copy()
    if h.empty:
        return pd.DataFrame(columns=cols)
    rows = []
    for strategy, g in h.groupby("Strategy", sort=False):
        wins = g[g["Estimated net return %"] > 0]["Estimated net return %"]
        losses = g[g["Estimated net return %"] < 0]["Estimated net return %"]
        gross_profit = wins.sum()
        gross_loss = abs(losses.sum())
        pf = gross_profit / gross_loss if gross_loss > 0 else (float("inf") if gross_profit > 0 else 0.0)
        rows.append({
            "Strategy": strategy, "Trades": len(g), "Net winners": len(wins),
            "Net losers": len(losses), "Win rate %": round((len(wins) / len(g)) * 100, 1),
            "Average net return %": round(g["Estimated net return %"].mean(), 4),
            "Total net return %": round(g["Estimated net return %"].sum(), 3),
            "Profit factor": round(pf, 2) if np.isfinite(pf) else "∞",
        })
    return pd.DataFrame(rows).sort_values(["Total net return %", "Trades"], ascending=[False, False])


if "gl_journal" not in st.session_state:
    st.session_state.gl_journal = []

if run_scan:
    try:
        with st.spinner(f"Fetching {len(symbols)} instruments and testing all four strategies…"):
            frames = fetch_batch(tuple(symbols), timeframe, int(candle_count), API_KEY)
            current, history, data_status = build_results(frames, float(estimated_cost_bps))
        st.session_state.gl_current = current
        st.session_state.gl_history = history
        st.session_state.gl_data_status = data_status
        st.session_state.gl_last_scan = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        st.session_state.gl_scan_settings = {"market": market_choice, "timeframe": timeframe_label,
                                             "cost_bps": float(estimated_cost_bps), "symbols": list(symbols)}
        if not current.empty:
            candidates = current[current["Signal"].isin(["CALL", "PUT"])]
            for _, row in candidates.iterrows():
                st.session_state.gl_journal.insert(0, {
                    "Scan UTC": st.session_state.gl_last_scan, "Pair": row["Pair"],
                    "Strategy": row["Strategy"], "Signal": row["Signal"], "Timeframe": timeframe_label,
                })
            st.session_state.gl_journal = st.session_state.gl_journal[:250]
    except Exception as exc:
        st.error(f"Scan failed: {exc}")

if "gl_current" not in st.session_state:
    st.info("Choose Forex or Crypto and click SCAN ALL PAIRS + ALL FOUR STRATEGIES. Each selected instrument is evaluated by every strategy in one scan.")
else:
    current = st.session_state.gl_current
    history = st.session_state.get("gl_history", pd.DataFrame())
    status = st.session_state.get("gl_data_status", pd.DataFrame())
    settings = st.session_state.get("gl_scan_settings", {})
    st.caption(f"Last scan: {st.session_state.get('gl_last_scan', '—')} · {settings.get('timeframe', '—')} · {settings.get('market', '—')} · estimated cost: {settings.get('cost_bps', 0)} bps round trip")

    st.subheader("Data connection status")
    st.dataframe(status, use_container_width=True, hide_index=True)

    st.subheader("All pair × strategy signals")
    if not current.empty:
        st.dataframe(current, use_container_width=True, hide_index=True)
        c1, c2, c3 = st.columns(3)
        c1.metric("CALL candidates", int((current.Signal == "CALL").sum()))
        c2.metric("PUT candidates", int((current.Signal == "PUT").sum()))
        c3.metric("NO TRADE / unavailable", int(current.Signal.isin(["NO TRADE", "DATA UNAVAILABLE"]).sum()))

        st.subheader("Pair agreement")
        consensus = []
        for symbol, group in current.groupby("Pair", sort=False):
            calls = int((group.Signal == "CALL").sum())
            puts = int((group.Signal == "PUT").sum())
            if calls >= 2 and calls > puts:
                label = "2+ strategies agree: CALL candidate"
            elif puts >= 2 and puts > calls:
                label = "2+ strategies agree: PUT candidate"
            elif calls or puts:
                label = "Mixed signals — no agreement"
            elif (group.Signal == "DATA UNAVAILABLE").any():
                label = "Data unavailable"
            else:
                label = "No trade"
            consensus.append({"Pair": symbol, "CALL": calls, "PUT": puts, "Result": label})
        st.dataframe(pd.DataFrame(consensus), use_container_width=True, hide_index=True)

    st.subheader("Historical performance — chronological out-of-sample test")
    st.caption("Signals are formed at a completed candle close; simulated entry is the next candle open and exit is that candle's close. Estimated round-trip cost is deducted. This is a simplified one-candle test, not a broker execution simulation; it excludes gaps, variable spreads, slippage, financing, and OTC pricing.")
    if history.empty:
        st.info("No historical candidates were generated in the downloaded sample. This does not prove a strategy is good or bad.")
    else:
        st.markdown("**Out-of-sample results (last 30% of candles)**")
        oos = performance_summary(history, "Out-of-sample")
        if oos.empty:
            st.info("No out-of-sample trades were generated for this scan.")
        else:
            st.dataframe(oos, use_container_width=True, hide_index=True)
            best = oos.iloc[0]
            st.caption(f"Highest observed out-of-sample total return in this sample: {best['Strategy']}. This is a historical ranking only, not a forecast or a recommendation to trade.")
        with st.expander("In-sample results (first 70% of candles)"):
            ins = performance_summary(history, "In-sample")
            st.dataframe(ins, use_container_width=True, hide_index=True)
        with st.expander("Detailed historical trades by pair and strategy"):
            st.dataframe(history, use_container_width=True, hide_index=True)
        st.download_button("Download full historical test CSV", history.to_csv(index=False).encode("utf-8"), "greenlight_backtest.csv", "text/csv")

st.subheader("Signal journal")
if st.session_state.gl_journal:
    journal = pd.DataFrame(st.session_state.gl_journal)
    st.dataframe(journal, use_container_width=True, hide_index=True)
    st.download_button("Download signal journal CSV", journal.to_csv(index=False).encode("utf-8"), "greenlight_signal_journal.csv", "text/csv")
else:
    st.caption("No CALL or PUT candidates have been logged yet. NO TRADE results are not logged as candidates.")

st.divider()
st.subheader("The four fixed strategies")
st.markdown(
    "1. **Time-series momentum / trend following** — takes signals in the direction of an instrument's own trend and trailing momentum.\n"
    "2. **Cross-sectional momentum / relative strength** — compares the selected instruments at the same timestamp; strongest positive performers are CALL candidates and weakest negative performers are PUT candidates. Requires at least four usable instruments.\n"
    "3. **Donchian channel breakout** — looks for a close beyond the previous 20-candle high or low, with EMA trend confirmation.\n"
    "4. **RSI + Bollinger mean reversion** — looks for an extreme move beyond a volatility band plus an RSI extreme and reversal candle."
)
st.markdown(
    "**Operating limits:** all selected pairs are scanned together; every pair is evaluated by all four strategies. Forex and crypto are separate watchlists to respect API credits. A 2+ strategy agreement is not proof of a winning trade. The backtest is a simplified research test, and its ranking can change with timeframe, costs, and market conditions. This app uses regular-market data only, not Pocket Option OTC quotes, and it never places orders."
)
