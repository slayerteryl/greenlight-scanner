import streamlit as st
import pandas as pd
import research_engine as engine

st.set_page_config(page_title="Greenlight Quant Research", page_icon="📈", layout="wide")
st.title("Greenlight Quant Research Engine")
st.caption("Historical Forex + crypto strategy discovery · Research only · No live orders")

with st.sidebar:
    st.header("Research settings")
    period = st.selectbox("History", ["2y", "5y", "10y", "max"], index=1)
    interval = st.selectbox("Timeframe", ["1d", "1h"], index=0)
    cost_bps = st.number_input("Estimated round-trip costs (basis points)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)
    min_train = st.number_input("Minimum development trades", min_value=5, max_value=500, value=30)
    min_test = st.number_input("Minimum unseen-test trades", min_value=5, max_value=300, value=15)
    run = st.button("Run historical research", type="primary", use_container_width=True)

st.warning("A high historical win rate is not proof of an edge. This prototype uses Yahoo Finance data, approximate costs and a single chronological 70/30 split. Verify any candidate with broker-quality bid/ask data and additional walk-forward tests before risking money.")

if run:
    with st.spinner("Downloading historical data and testing strategy candidates..."):
        tickers = list(engine.FX) + list(engine.CRYPTO)
        data = engine.fetch_data(tickers, period=period, interval=interval)
        results = []
        progress = st.progress(0)
        status = st.empty()
        for i, (ticker, frame) in enumerate(data.items(), start=1):
            status.write(f"Testing {engine.FX.get(ticker, engine.CRYPTO.get(ticker, ticker))} ({len(frame)} bars)")
            results.extend(engine.evaluate_asset(ticker, frame, cost_bps, int(min_train), int(min_test)))
            progress.progress(i / max(1, len(data)))
        progress.empty(); status.empty()
    if not results:
        st.error("No candidates met the minimum trade-count requirements. Try daily data, a longer history, or lower minimum trade counts.")
    else:
        table = pd.DataFrame(results).sort_values(["score", "test_return_pct"], ascending=False)
        st.success(f"Completed {len(results)} candidate tests across {len(data)} instruments.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Candidates retained", len(table))
        c2.metric("Best unseen-test win rate", f"{table.iloc[0]['test_win_rate']:.1f}%")
        c3.metric("Best unseen-test return", f"{table.iloc[0]['test_return_pct']:.2f}%")
        st.subheader("Out-of-sample leaderboard")
        cols = ["name", "strategy", "params", "test_trades", "test_win_rate", "test_return_pct", "profit_factor", "max_drawdown_pct", "score"]
        display = table[cols].rename(columns={"name":"Market", "strategy":"Strategy", "params":"Parameters", "test_trades":"Test trades", "test_win_rate":"Test win rate %", "test_return_pct":"Test return %", "profit_factor":"Profit factor", "max_drawdown_pct":"Max drawdown %", "score":"Research score"})
        st.dataframe(display, use_container_width=True, hide_index=True)
        st.download_button("Download full results CSV", table.to_csv(index=False).encode(), "greenlight_strategy_leaderboard.csv", "text/csv")
        st.caption("The headline metrics above are historical test-set results, not forecasts. The first-ranked result is not automatically approved for live trading.")
else:
    st.subheader("Markets included")
    st.write("**Forex:** EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD, USD/CHF, NZD/USD")
    st.write("**Crypto:** BTC, ETH, SOL, XRP, BNB, ADA (USD pairs)")
    st.subheader("Strategy families tested")
    st.write("EMA trend · EMA pullback · Donchian breakout · RSI mean reversion · Bollinger mean reversion · MACD momentum · ATR breakout")
    st.info("Choose your research settings in the sidebar and click **Run historical research**.")
