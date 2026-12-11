
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime, timezone

st.set_page_config(
    page_title="Greenlight Trading Scanner",
    page_icon="🟢",
    layout="wide"
)

st.title("🟢 GREENLIGHT")
st.subheader("All-Market Trading Scanner")
st.caption("Research and analysis dashboard — signals are not guaranteed outcomes.")

# Approved Pocket Option OTC watchlist
OTC_SYMBOLS = [
    "AUD/CHF OTC", "EUR/CHF OTC", "EUR/RUB OTC",
    "EUR/TRY OTC", "JOD/CNY OTC", "KES/USD OTC",
    "LBP/USD OTC", "NZD/JPY OTC", "NZD/USD OTC",
    "UAH/USD OTC", "USD/CHF OTC", "USD/SGD OTC",
    "USD/VND OTC", "Cardano OTC", "Avalanche OTC",
    "BNB OTC", "Bitcoin OTC"
]

st.sidebar.header("Scanner settings")
market = st.sidebar.selectbox(
    "Market",
    ["Pocket Option OTC", "Forex", "Stocks / ETFs", "Crypto", "Futures"]
)

if market == "Pocket Option OTC":
    symbols = OTC_SYMBOLS
else:
    symbols = []

st.sidebar.write(f"Watchlist instruments: {len(symbols)}")
st.sidebar.info("Live data connection is not configured yet.")

st.warning(
    "NO LIVE TRADING SIGNALS: Greenlight is not connected to a verified "
    "market-data feed. Do not place trades based on this dashboard."
)

col1, col2, col3 = st.columns(3)
col1.metric("Market", market)
col2.metric("Instruments", len(symbols))
col3.metric("Scanner status", "Waiting for data")

st.divider()
st.subheader("Pocket Option OTC watchlist")

if symbols:
    st.dataframe(
        pd.DataFrame({
            "Instrument": symbols,
            "Data status": ["Not connected"] * len(symbols),
            "Payout": ["Unverified"] * len(symbols),
            "Signal": ["NO TRADE"] * len(symbols)
        }),
        use_container_width=True,
        hide_index=True
    )
else:
    st.info("The selected market will appear here when its data connector is configured.")

st.divider()
st.subheader("Analysis engine")
st.write(
    "The planned engine will compare trend continuation, breakout and retest, "
    "liquidity sweep reversal, range mean reversion, and Pocket Auction setups."
)

st.subheader("Risk controls")
st.write(
    "- No automatic order placement\n"
    "- No signal without verified market data\n"
    "- Backtesting and paper-trading validation required\n"
    "- Actual payout, spread, fees, and execution conditions must be checked"
)

st.caption(
    "Updated: " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
)
