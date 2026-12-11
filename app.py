import streamlit as st
import pandas as pd
import requests
from datetime import datetime, timezone

st.set_page_config(
    page_title="Greenlight Trading Scanner",
    page_icon="🟢",
    layout="wide",
)

API_URL = "https://api.twelvedata.com/time_series"

FOREX = [
    "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD",
    "USD/CAD", "USD/CHF", "NZD/USD",
]
CRYPTO = ["BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD"]
WATCHLISTS = {
    "Forex — scan all 7 pairs": FOREX,
    "Crypto — scan all 4 coins": CRYPTO,
}
INTERVALS = ["1min", "5min", "15min"]

st.title("🟢 GREENLIGHT")
st.caption("Multi-instrument market scanner · signal journal · historical rule check")
st.warning(
    "This uses regular market data, NOT Pocket Option OTC quotes. "
    "Signals are research candidates, not guaranteed trades. Greenlight never places orders."
)

if "gl_history" not in st.session_state:
    st.session_state.gl_history = []
if "gl_scan_results" not in st.session_state:
    st.session_state.gl_scan_results = []
if "gl_scan_time" not in st.session_state:
    st.session_state.gl_scan_time = None


def parse_symbol_payload(payload, symbol):
    """Normalize Twelve Data's per-symbol batch response."""
    if isinstance(payload, dict) and "values" in payload:
        values = payload["values"]
    elif isinstance(payload, dict) and payload.get("status") == "error":
        raise RuntimeError(payload.get("message", "Provider returned an error"))
    else:
        raise RuntimeError(f"No candle values returned for {symbol}: {payload}")

    df = pd.DataFrame(values)
    required = ["datetime", "open", "high", "low", "close"]
    if any(c not in df.columns for c in required):
        raise RuntimeError(f"Missing candle fields for {symbol}")

    for column in ["open", "high", "low", "close"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce", utc=True)

    df = (
        df.dropna(subset=required)
        .drop_duplicates(subset=["datetime"])
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    if len(df) < 40:
        raise RuntimeError(f"Only {len(df)} usable candles for {symbol}; need at least 40")
    # Provider returns newest first; after sorting, remove the newest possibly-forming candle.
    return df.iloc[:-1].copy().reset_index(drop=True)


@st.cache_data(ttl=45, show_spinner=False)
def get_batch_candles(symbols_tuple, interval):
    key = st.secrets.get("TWELVE_DATA_API_KEY", "")
    if not key:
        raise RuntimeError("Missing TWELVE_DATA_API_KEY in Streamlit Secrets.")

    symbols = list(symbols_tuple)
    response = requests.get(
        API_URL,
        params={
            "symbol": ",".join(symbols),
            "interval": interval,
            "outputsize": 120,
            "apikey": key,
            "timezone": "UTC",
        },
        timeout=35,
    )
    try:
        data = response.json()
    except ValueError:
        raise RuntimeError(f"Provider returned HTTP {response.status_code} with a non-JSON response")

    if not response.ok:
        raise RuntimeError(data.get("message", str(data)) if isinstance(data, dict) else str(data))

    if isinstance(data, dict) and "values" in data:
        if len(symbols) != 1:
            raise RuntimeError("Provider returned a single-symbol response for a multi-symbol request")
        data = {symbols[0]: data}

    if not isinstance(data, dict):
        raise RuntimeError("Unexpected batch response format from market-data provider")

    output, errors = {}, {}
    for symbol in symbols:
        payload = data.get(symbol)
        if payload is None:
            # Try case-insensitive key matching in case provider normalizes a symbol.
            payload = next(
                (v for k, v in data.items() if str(k).upper() == symbol.upper()),
                None,
            )
        if payload is None:
            errors[symbol] = "No response returned for this pair"
            continue
        try:
            output[symbol] = parse_symbol_payload(payload, symbol)
        except Exception as exc:
            errors[symbol] = str(exc)
    return output, errors


def indicators(df):
    out = df.copy()
    out["sma7"] = out["close"].rolling(7).mean()
    out["sma20"] = out["close"].rolling(20).mean()
    fast = out["close"].ewm(span=16, adjust=False).mean()
    slow = out["close"].ewm(span=20, adjust=False).mean()
    out["macd"] = fast - slow
    out["macd_signal"] = out["macd"].ewm(span=7, adjust=False).mean()
    out["histogram"] = out["macd"] - out["macd_signal"]
    return out


def recent_cross(a, b, direction, bars=3):
    start = max(1, len(a) - bars)
    for i in range(start, len(a)):
        pa, pb = a.iloc[i - 1], b.iloc[i - 1]
        ca, cb = a.iloc[i], b.iloc[i]
        if direction == "up" and pa <= pb and ca > cb:
            return True
        if direction == "down" and pa >= pb and ca < cb:
            return True
    return False


def evaluate_signal(completed):
    d = indicators(completed)
    if len(d) < 35:
        return "NO TRADE", "Not enough completed candles", d, 0, 0

    last, prev = d.iloc[-1], d.iloc[-2]
    call = [
        recent_cross(d["sma7"], d["sma20"], "up"),
        recent_cross(d["macd"], d["macd_signal"], "up"),
        last["histogram"] > 0 and last["histogram"] > prev["histogram"],
        last["close"] > last["open"],
        last["sma7"] > prev["sma7"],
        last["macd"] > prev["macd"],
    ]
    put = [
        recent_cross(d["sma7"], d["sma20"], "down"),
        recent_cross(d["macd"], d["macd_signal"], "down"),
        last["histogram"] < 0 and last["histogram"] < prev["histogram"],
        last["close"] < last["open"],
        last["sma7"] < prev["sma7"],
        last["macd"] < prev["macd"],
    ]
    if all(call):
        return "CALL CANDIDATE", "All 6 bullish checks passed", d, sum(call), sum(put)
    if all(put):
        return "PUT CANDIDATE", "All 6 bearish checks passed", d, sum(call), sum(put)
    return "NO TRADE", "Waiting for all 6 confirmations", d, sum(call), sum(put)


def historical_test(completed):
    """Signal at candle i, compare next candle close with signal candle close."""
    rows = []
    for next_i in range(36, len(completed)):
        prefix = completed.iloc[:next_i]
        signal, _, _, _, _ = evaluate_signal(prefix)
        if signal not in ("CALL CANDIDATE", "PUT CANDIDATE"):
            continue
        current = completed.iloc[next_i - 1]
        following = completed.iloc[next_i]
        delta = float(following["close"] - current["close"])
        outcome = (
            "FLAT" if delta == 0 else
            "CORRECT" if (delta > 0 and signal == "CALL CANDIDATE") or
                         (delta < 0 and signal == "PUT CANDIDATE") else
            "WRONG"
        )
        rows.append({"Signal": signal, "Next candle": outcome})
    if not rows:
        return 0, 0, 0, 0
    total = len(rows)
    correct = sum(r["Next candle"] == "CORRECT" for r in rows)
    wrong = sum(r["Next candle"] == "WRONG" for r in rows)
    flat = sum(r["Next candle"] == "FLAT" for r in rows)
    return total, correct, wrong, flat


st.subheader("Watchlist scan")
watchlist_name = st.selectbox("Choose watchlist", list(WATCHLISTS.keys()))
symbols = WATCHLISTS[watchlist_name]
interval = st.selectbox("Candle timeframe", INTERVALS, index=1)

st.write(f"**{len(symbols)} instruments selected:** " + " · ".join(symbols))
st.caption(
    "One batch request scans every instrument in the selected watchlist. "
    "The free Twelve Data Basic plan currently allows 8 API credits per minute "
    "and 800 per day; each symbol uses one credit. This watchlist fits within the per-minute limit."
)

if st.button("SCAN ALL INSTRUMENTS", type="primary", use_container_width=True):
    try:
        with st.spinner(f"Scanning all {len(symbols)} instruments in one batch..."):
            candles_by_symbol, errors = get_batch_candles(tuple(symbols), interval)

        scan_time = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        results = []
        for symbol in symbols:
            if symbol not in candles_by_symbol:
                results.append({
                    "Instrument": symbol,
                    "Signal": "DATA UNAVAILABLE",
                    "Details": errors.get(symbol, "No data returned"),
                    "Close": None,
                    "Historical candidates": "—",
                    "Historical correct": "—",
                    "Historical wrong": "—",
                })
                continue

            candles = candles_by_symbol[symbol]
            signal, details, enriched, call_count, put_count = evaluate_signal(candles)
            total, correct, wrong, flat = historical_test(candles)
            close = float(enriched.iloc[-1]["close"])
            results.append({
                "Instrument": symbol,
                "Signal": signal,
                "Details": f"{details} · CALL {call_count}/6 · PUT {put_count}/6",
                "Close": close,
                "Historical candidates": total,
                "Historical correct": correct,
                "Historical wrong": wrong,
            })

            candle_time = str(enriched.iloc[-1]["datetime"])
            entry_key = (symbol, interval, candle_time)
            seen = {
                (x["Instrument"], x["Timeframe"], x["Candle time"])
                for x in st.session_state.gl_history
            }
            if entry_key not in seen:
                st.session_state.gl_history.insert(0, {
                    "Scan time": scan_time,
                    "Instrument": symbol,
                    "Timeframe": interval,
                    "Candle time": candle_time,
                    "Signal": signal,
                    "Close": close,
                })

        st.session_state.gl_scan_results = results
        st.session_state.gl_scan_time = scan_time
        st.session_state.gl_history = st.session_state.gl_history[:300]
        st.session_state.gl_scan_errors = errors

    except Exception as exc:
        st.error(f"Batch scan failed: {exc}")

if st.session_state.gl_scan_results:
    st.divider()
    st.subheader("All scan results")
    st.caption(f"Last scan: {st.session_state.gl_scan_time}")
    results_df = pd.DataFrame(st.session_state.gl_scan_results)
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    errors = st.session_state.get("gl_scan_errors", {})
    if errors:
        st.warning("Some instruments could not be read:")
        for symbol, message in errors.items():
            st.write(f"- **{symbol}:** {message}")

    candidates = [
        r for r in st.session_state.gl_scan_results
        if r["Signal"] in ("CALL CANDIDATE", "PUT CANDIDATE")
    ]
    if candidates:
        st.success(f"{len(candidates)} candidate signal(s) found. Review each before making any decision.")
    else:
        st.info("No confirmed candidates in this scan. NO TRADE is a valid result.")

    st.subheader("Historical directional check")
    st.caption(
        "For each instrument, past candidates are compared with the next completed "
        "candle's close. This is not a broker win rate and excludes payout, spread, "
        "slippage, execution timing, and OTC pricing."
    )
    history_rows = [
        r for r in st.session_state.gl_scan_results
        if isinstance(r["Historical candidates"], int) and r["Historical candidates"] > 0
    ]
    if history_rows:
        st.dataframe(
            pd.DataFrame(history_rows)[
                ["Instrument", "Historical candidates", "Historical correct", "Historical wrong"]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No historical candidates were found in the downloaded sample.")

st.divider()
st.subheader("Signal journal")
if st.session_state.gl_history:
    st.dataframe(
        pd.DataFrame(st.session_state.gl_history),
        use_container_width=True,
        hide_index=True,
    )
    if st.button("CLEAR JOURNAL"):
        st.session_state.gl_history = []
        st.rerun()
else:
    st.info("The journal will fill automatically after the first watchlist scan.")

st.divider()
st.subheader("Important")
st.write(
    "- The scanner checks all instruments in the chosen watchlist together.\n"
    "- Forex and crypto are separate watchlists so the free API credit limit is respected.\n"
    "- The signal rules are not proven profitable. Historical directional checks are research only.\n"
    "- Regular market prices are not Pocket Option OTC prices.\n"
    "- No automatic trades are placed."
)
