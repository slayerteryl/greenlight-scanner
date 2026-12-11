import streamlit as st
import pandas as pd
from research_engine import FX, CRYPTO, run_research

st.set_page_config(page_title="Greenlight Quant Research", page_icon="📈", layout="wide")
st.title("Greenlight Quant Research v2")
st.caption("Forex and crypto historical strategy research. Research only — no live orders.")

st.warning(
    "Backtests are not guarantees. Yahoo Finance prices are not your broker's executable bid/ask prices. "
    "Set realistic costs. Do not trade real money based on this report alone."
)

with st.sidebar:
    st.header("Research settings")
    period=st.selectbox("Historical period",["2y","5y","10y"],index=1)
    interval=st.selectbox("Candle timeframe",["1d","1h"],index=0)
    cost=st.number_input("Estimated round-trip costs (basis points)",0.0,100.0,5.0,1.0,
                         help="Placeholder applied to notional value. Calibrate separately for each market and broker.")
    risk=st.number_input("Equity risk per trade (%)",0.1,2.0,1.0,0.1)
    min_train=st.number_input("Minimum development trades",5,500,30,5)
    min_val=st.number_input("Minimum validation trades",5,300,15,5)
    min_hold=st.number_input("Minimum final holdout trades",5,300,15,5)
    selected=st.multiselect("Markets",options=list(FX)+list(CRYPTO),
                            format_func=lambda t: f"{FX.get(t,CRYPTO.get(t,t))} ({t})",
                            default=list(FX)+list(CRYPTO))
    run=st.button("Run research",type="primary",use_container_width=True)

st.markdown(
    "The engine compares seven strategy families. It separates the historical record into "
    "**50% development, 25% validation and 25% final holdout**. Candidates are ranked using validation only; "
    "the final holdout is reported separately and is not used to choose the winner."
)

if run:
    if not selected:
        st.error("Select at least one market.")
    else:
        progress=st.progress(0)
        status=st.empty()
        def update(i,total,ticker,bars):
            progress.progress(i/total)
            status.write(f"Testing {FX.get(ticker,CRYPTO.get(ticker,ticker))}: {bars:,} candles")
        try:
            with st.spinner("Downloading data and running backtests..."):
                results,data=run_research(
                    period=period,interval=interval,cost_bps=cost,risk_pct=risk,
                    min_train_trades=int(min_train),min_validation_trades=int(min_val),
                    min_holdout_trades=int(min_hold),tickers=selected,progress_callback=update
                )
            st.session_state["results_v2"]=results
            st.session_state["run_info_v2"]={
                "period":period,"interval":interval,"cost":cost,"risk":risk,
                "markets":len(data),"bars":sum(len(v) for v in data.values())
            }
        except Exception as exc:
            st.error(f"Research run failed: {exc}")
        finally:
            progress.empty()
            status.empty()

if "results_v2" in st.session_state:
    r=st.session_state["results_v2"]
    info=st.session_state["run_info_v2"]
    a,b,c,d=st.columns(4)
    a.metric("Markets downloaded",info["markets"])
    b.metric("Candles",f'{info["bars"]:,}')
    c.metric("Candidates passing trade filters",len(r))
    d.metric("Final holdout","Last 25%")
    st.caption(f'{info["period"]} · {info["interval"]} · cost assumption {info["cost"]} bps round-trip · risk {info["risk"]}% per trade')
    if r.empty:
        st.warning("No candidates passed minimum trade counts in all three periods. Try more history, daily candles, or lower minimum trade counts.")
    else:
        st.subheader("Leaderboard — sorted by validation, not holdout")
        cols=[
            "name","strategy","params",
            "validation_trades","validation_win_rate_pct","validation_return_pct",
            "validation_profit_factor","validation_max_drawdown_pct",
            "holdout_trades","holdout_win_rate_pct","holdout_return_pct",
            "holdout_profit_factor","holdout_max_drawdown_pct","validation_score"
        ]
        labels={
            "name":"Market","strategy":"Strategy","params":"Parameters",
            "validation_trades":"Validation trades","validation_win_rate_pct":"Validation win %",
            "validation_return_pct":"Validation return %","validation_profit_factor":"Validation PF",
            "validation_max_drawdown_pct":"Validation max DD %",
            "holdout_trades":"Holdout trades","holdout_win_rate_pct":"Holdout win %",
            "holdout_return_pct":"Holdout return %","holdout_profit_factor":"Holdout PF",
            "holdout_max_drawdown_pct":"Holdout max DD %","validation_score":"Validation score"
        }
        st.dataframe(r[cols].rename(columns=labels),use_container_width=True,hide_index=True)
        st.download_button("Download v2 leaderboard CSV",r.to_csv(index=False).encode(),
                           "greenlight_strategy_leaderboard_v2.csv","text/csv")
        best=r.iloc[0]
        st.subheader("Top validation candidate — not automatically a trading recommendation")
        st.write(
            f'**{best["name"]} / {best["strategy"]} {best["params"]}**'
        )
        x,y,z=st.columns(3)
        x.metric("Validation win rate",f'{best["validation_win_rate_pct"]:.1f}%')
        y.metric("Holdout win rate",f'{best["holdout_win_rate_pct"]:.1f}%')
        z.metric("Holdout return",f'{best["holdout_return_pct"]:.2f}%')
        if best["holdout_return_pct"]<=0 or best["holdout_profit_factor"]<=1:
            st.error("The top validation candidate did not show positive holdout profitability. Do not promote it to the live scanner.")
        else:
            st.info("This candidate passed a first holdout screen, not full validation. It still needs rolling walk-forward tests and broker-specific costs.")
        st.caption("Win rate counts positive net-R trades divided by all trades. Profit factor and drawdown are calculated separately for development, validation and holdout.")
else:
    st.info("Choose markets and settings in the sidebar, then click Run research.")
    st.markdown("### Included strategy families")
    st.write("EMA trend · EMA pullback · Donchian breakout · RSI reversion · Bollinger reversion · MACD momentum · ATR channel breakout")
