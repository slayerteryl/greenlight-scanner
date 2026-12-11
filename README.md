# Greenlight Quant Research v2

## Install in Streamlit Community Cloud
1. Create/use a separate GitHub repository named `greenlight-quant-research`.
2. Upload `app.py`, `research_engine.py`, and `requirements.txt` to the repository root.
3. Commit to the `main` branch.
4. In Streamlit Community Cloud, deploy that repository with `app.py` as the main file.

## What changed in v2
- Reports separate metrics for development, validation, and final holdout.
- Uses chronological 50% development / 25% validation / 25% holdout splits.
- Ranks candidates using validation only; holdout metrics are not included in the score.
- Uses fixed fractional risk accounting (default 1% equity risk per trade) instead of compounding the entire underlying price move as if every trade used 100% equity.
- Charges round-trip cost against notional and converts it into risk units.
- Models gap-through stops at the worse opening price.
- If stop and target both touch in the same OHLC bar, assumes the stop happened first.
- Displays profit factor, return, win rate, and max drawdown for all three periods.

## Important limitations
This is a research prototype, not a promise of profitability. Yahoo Finance data may be incomplete, synthetic, delayed, or not representative of executable broker prices. The cost assumption is a single user-set basis-point estimate, not instrument-specific spread/commission/slippage. FX and crypto contracts differ in leverage, financing, lot sizing, funding, liquidity and execution. The fixed-fractional risk model is simplified and does not implement broker margin or liquidation. The parameter grid is small and repeated strategy testing creates multiple-testing bias. A candidate must still survive rolling walk-forward testing and paper trading before any live use.

## Run locally
`pip install -r requirements.txt`
`streamlit run app.py`

## Command-line run
`python research_engine.py --period 5y --interval 1d --cost-bps 5 --risk-pct 1`

## Included symbols
Forex: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, NZDUSD.
Crypto: BTC, ETH, SOL, XRP, BNB, ADA versus USD.

## Research design
Signals use completed candles; entries occur at the next candle open. The historical series is split chronologically into development, validation and final holdout. The leaderboard is ordered by validation score, never by final holdout performance.
