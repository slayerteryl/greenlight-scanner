
import streamlit as st
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timezone

st.set_page_config(
    page_title="Greenlight Trading Scanner",
    page_icon="🟢",
    layout="wide"
)

API_URL = "https://api.twelvedata.com/time_series"

FOREX = [
    "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD",
    "USD/CAD", "USD/CHF", "NZD/USD"
]

CRYPTO = [
    "BTC/USD", "ETH/USD", "SOL/USD", "XRP/USD"
]

st.title("🟢 GREENLIGHT")
st.caption("Free market-data scanner | Research and alerts only")

st.warning(
    "Regular market prices only. These are NOT Pocket Option OTC quotes. "
    "Signals are unproven candidates, not guaranteed trades."
)

if "gl_candles" not in st.session_state:
    st.session_state["gl_candles"] = None

if "gl_scan_info" not in st.session_state:
    st.session_state["gl_scan_info"] = None


@st.cache_data(ttl=45, show_spinner=False)
def get_candles(symbol, interval):
    key = st.secrets["TWELVE_DATA_API_KEY"]

    response = requests.get(
        API_URL,
        params={
            "symbol": symbol,
            "interval": interval,
            "outputsize": 120,
            "apikey": key,
            "timezone": "UTC"
        },
        timeout=25
    )

    data = response.json()

    if not response.ok or "values" not in data:
        message = data.get("message", str(data))
        raise RuntimeError(message)

    df = pd.DataFrame(data["values"])

    for column in ["open", "high", "low", "close"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["datetime"] = pd.to_datetime(
        df["datetime"], errors="coerce", utc=True
    )

    df = (
        df.dropna(subset=["datetime", "open", "high", "low", "close"])
        .sort_values("datetime")
        .reset_index(drop=True)
    )

    if len(df) < 35:
        raise RuntimeError("Not enough candles to calculate indicators.")

    return df


def calculate_indicators(df):
    df = df.copy()

    df["sma7"] = df["close"].rolling(7).mean()
    df["sma20"] = df["close"].rolling(20).mean()

    ema_fast = df["close"].ewm(
        span=16, adjust=False
    ).mean()

    ema_slow = df["close"].ewm(
        span=20, adjust=False
    ).mean()

    df["macd"] = ema_fast - ema_slow

    df["macd_signal"] = df["macd"].ewm(
        span=7, adjust=False
    ).mean()

    df["histogram"] = df["macd"] - df["macd_signal"]

    return df


def find_recent_cross(series_a, series_b, direction, bars=3):
    start = max(1, len(series_a) - bars)

    for i in range(start, len(series_a)):
        previous_a = series_a.iloc[i - 1]
        previous_b = series_b.iloc[i - 1]
        current_a = series_a.iloc[i]
        current_b = series_b.iloc[i]

        if direction == "up":
            if previous_a <= previous_b and current_a > current_b:
                return True

        if direction == "down":
            if previous_a >= previous_b and current_a < current_b:
                return True

    return False


def get_signal(df):
    df = calculate_indicators(df)

    # Use the last completed candle, not the forming candle.
    d = df.iloc[:-1].copy()

    if len(d) < 35:
        return "NO TRADE", "Not enough completed candles.", d

    last = d.iloc[-1]
    previous = d.iloc[-2]

    sma_up = find_recent_cross(
        d["sma7"], d["sma20"], "up"
    )

    sma_down = find_recent_cross(
        d["sma7"], d["sma20"], "down"
    )

    macd_up = find_recent_cross(
        d["macd"], d["macd_signal"], "up"
    )

    macd_down = find_recent_cross(
        d["macd"], d["macd_signal"], "down"
    )

    rising_histogram = (
        last["histogram"] > 0
        and last["histogram"] > previous["histogram"]
    )

    falling_histogram = (
        last["histogram"] < 0
        and last["histogram"] < previous["histogram"]
    )

    bullish_candle = last["close"] > last["open"]
    bearish_candle = last["close"] < last["open"]

    rising_sma = last["sma7"] > previous["sma7"]
    falling_sma = last["sma7"] < previous["sma7"]

    rising_macd = last["macd"] > previous["macd"]
    falling_macd = last["macd"] < previous["macd"]

    call_checks = [
        sma_up,
        macd_up,
        rising_histogram,
        bullish_candle,
        rising_sma,
        rising_macd
    ]

    put_checks = [
        sma_down,
        macd_down,
        falling_histogram,
        bearish_candle,
        falling_sma,
        falling_macd
    ]

    if all(call_checks):
        return (
            "CALL CANDIDATE",
            "All six bullish confirmation checks passed.",
            d
        )

    if all(put_checks):
        return (
            "PUT CANDIDATE",
            "All six bearish confirmation checks passed.",
            d
        )

    passed = max(sum(call_checks), sum(put_checks))

    return (
        "NO TRADE",
        f"Only {passed} of 6 checks aligned. Waiting for confirmation.",
        d
    )


st.subheader("Choose market")

market = st.radio(
    "Market",
    ["Forex", "Crypto"],
    horizontal=True
)

symbols = FOREX if market == "Forex" else CRYPTO

symbol = st.selectbox("Instrument", symbols)

interval = st.selectbox(
    "Candle timeframe",
    ["1min", "5min", "15min"],
    index=1
)

st.caption(
    "Each scan requests one instrument. "
    "The free plan has limited daily and per-minute API credits."
)

if st.button("SCAN SELECTED INSTRUMENT", type="primary"):
    try:
        with st.spinner("Downloading candles and checking conditions..."):
            candles = get_candles(symbol, interval)
            signal, explanation, completed = get_signal(candles)

        st.session_state["gl_candles"] = completed
        st.session_state["gl_scan_info"] = {
            "symbol": symbol,
            "interval": interval,
            "signal": signal,
            "explanation": explanation,
            "time": datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            )
        }

    except KeyError:
        st.error("Missing TWELVE_DATA_API_KEY in Streamlit Secrets.")
    except Exception as error:
        st.error(f"Scan failed: {error}")


info = st.session_state.get("gl_scan_info")
candles = st.session_state.get("gl_candles")

if info and candles is not None:
    st.divider()
    st.subheader("Scanner result")

    st.write(
        f"**{info['symbol']}** · {info['interval']} · "
        f"{info['time']}"
    )

    signal = info["signal"]

    if signal == "CALL CANDIDATE":
        st.success(signal)
    elif signal == "PUT CANDIDATE":
        st.error(signal)
    else:
        st.warning(signal)

    st.write(info["explanation"])

    last = candles.iloc[-1]

    c1, c2, c3 = st.columns(3)
    c1.metric("Last completed close", f"{last['close']:.6f}")
    c2.metric("SMA 7", f"{last['sma7']:.6f}")
    c3.metric("SMA 20", f"{last['sma20']:.6f}")

    st.write("Recent completed candles")
    st.dataframe(
        candles[
            ["datetime", "open", "high", "low", "close",
             "sma7", "sma20", "macd", "macd_signal", "histogram"]
        ].tail(15),
        use_container_width=True,
        hide_index=True
    )

st.divider()
st.subheader("What this scanner does")

st.write(
    "- SMA 7 and SMA 20 trend confirmation\n"
    "- MACD 16 / 20 / 7 crossover confirmation\n"
    "- Histogram direction and momentum check\n"
    "- Completed candle confirmation\n"
    "- CALL, PUT, or NO TRADE output"
)

st.info(
    "A candidate is not a proven profitable trade. "
    "No win-rate or confidence percentage is claimed. "
    "Do not risk money until the rules have been backtested "
    "and forward-tested."
)

st.caption(
    "Greenlight does not connect to your Pocket Option account "
    "or place orders."
)
